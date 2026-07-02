"""Sistema de verificacion de uso de EPP por persona.

Motor compartido por los notebooks de validacion y demostracion. A partir de las
detecciones de un modelo YOLO de 6 clases (helmet, vest, gloves, person, head, hands)
produce un veredicto de cumplimiento por persona:

- asociacion de cada EPP/parte a su persona por contencion (IoA), con padding y
  reserva por cercania para extremidades extendidas.
- verificacion de colocacion por solape (casco sobre cabeza, guante sobre mano,
  chaleco sobre torso).
- estado "no verificable" cuando no hay evidencia suficiente, para no generar falsas
  alarmas: un EPP solo se declara FALTA con evidencia positiva de ausencia (cabeza
  visible sin casco, mano desnuda visible). El chaleco no tiene clase de evidencia
  negativa, asi que su ausencia nunca acusa incumplimiento (fallo del detector, no
  del trabajador).
- votacion temporal por identificador de seguimiento, para suavizar la inestabilidad
  del detector frame a frame en video y camara.
"""
from collections import defaultdict, deque

import cv2
import numpy as np

# --- Clases del modelo unificado ---
HELMET, VEST, GLOVES, PERSON, HEAD, HANDS = 0, 1, 2, 3, 4, 5
NOMBRES = {0: 'helmet', 1: 'vest', 2: 'gloves', 3: 'person', 4: 'head', 5: 'hands'}

# --- Confianza: se predice a un umbral bajo y se filtra por clase ---
CONF_BASE = 0.10
CONF_POR_CLASE = {HELMET: 0.35, VEST: 0.25, GLOVES: 0.15, PERSON: 0.25, HEAD: 0.30, HANDS: 0.15}

# --- Umbrales geometricos (valores iniciales, a calibrar) ---
PAD_PERSONA = 0.12       # expansion del box de persona antes de asociar
TAU_IOA_PERSONA = 0.5    # contencion minima item-en-persona (referencia)
TAU_CASCO = 0.25         # IoA casco sobre cabeza
TAU_GUANTE = 0.30        # IoU guante sobre mano
TAU_CHALECO = 0.40       # IoA chaleco sobre persona (torso)
ALTURA_MIN_PERSONA = 0.05  # fraccion minima de la altura de imagen para una persona
MARGEN_BORDE_SUP = 0.02  # si el box de persona arranca dentro del cuadro, su cabeza es visible
FRAC_REGION_CASCO = 0.40 # un casco vale si su centro cae en el 40% superior de la persona

# --- Votacion temporal: fraccion de frames-en-falta para declarar FALTA, por EPP ---
# Solo casco y guantes pueden votarse a FALTA (tienen evidencia negativa: head /
# hands). chaleco no acusa nunca, su umbral queda inerte. 0.5 = mayoria simple.
UMBRAL_FALTA = {'casco': 0.5, 'chaleco': 0.6, 'guantes': 0.5}

# --- Presentacion ---
# El estado neutro se nombra internamente 'indeterminado' pero se MUESTRA como
# "NO VERIFICABLE": el sistema no afirma ni niega, el EPP no se pudo verificar.
COLOR = {'cumple': (0, 170, 0), 'no_cumple': (0, 0, 220), 'indeterminado': (0, 170, 230)}
ETIQUETA_EPP = {'casco': 'CASCO', 'chaleco': 'CHALECO', 'guantes': 'GUANTES'}
ETIQUETA_ESTADO = {'cumple': 'CUMPLE', 'no_cumple': 'NO CUMPLE', 'indeterminado': 'NO VERIFICABLE'}

# Color por clase de objeto detectado (BGR). 'person' no se dibuja aqui: ya lo
# pinta el box de veredicto. El resto se superpone como cajas finas con etiqueta.
COLOR_OBJ = {
    HELMET: (255, 191, 0),    # azul cielo
    VEST:   (0, 140, 255),    # naranja
    GLOVES: (255, 0, 255),    # magenta
    HEAD:   (0, 255, 255),    # amarillo
    HANDS:  (255, 255, 0),    # cian
}
OBJETOS_VISIBLES = (HELMET, VEST, GLOVES, HEAD, HANDS)


# ====================== Geometria ======================
def _inter(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _area(a):
    return max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])


def iou(a, b):
    inter = _inter(a, b)
    union = _area(a) + _area(b) - inter
    return inter / union if union > 0 else 0.0


def ioa(item, cont):
    """Fraccion del area de 'item' contenida en 'cont'."""
    ai = _area(item)
    return _inter(item, cont) / ai if ai > 0 else 0.0


def pad_box(box, frac=PAD_PERSONA):
    w, h = box[2] - box[0], box[3] - box[1]
    dx, dy = w * frac, h * frac
    return np.array([box[0] - dx, box[1] - dy, box[2] + dx, box[3] + dy], dtype=float)


def centro(box):
    return np.array([(box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0])


def diagonal(box):
    return float(np.hypot(box[2] - box[0], box[3] - box[1]))


def _en_region_superior(item, person_box, frac=FRAC_REGION_CASCO):
    """True si el centro del item cae en la franja superior de la persona.
    Confirma que un casco va sobre la cabeza cuando no se detecto head."""
    cy = (item[1] + item[3]) / 2.0
    return cy <= person_box[1] + frac * (person_box[3] - person_box[1])


def _cabeza_visible(person_box, heads, alto):
    """Heuristica de region de cabeza observable: hay head detectada, o el
    borde superior del box de persona esta dentro del cuadro (no recortado arriba).
    Sustituye la deteccion de head para declarar casco faltante, porque la clase
    head tiene recall casi nulo fuera de dominio (medido). Sin contexto de imagen
    (alto=None) no se arriesga falso positivo."""
    if heads:
        return True
    if alto is None:
        return False
    return person_box[1] > MARGEN_BORDE_SUP * alto


# ====================== Asociacion ======================
def asociar_items_a_personas(boxes, clases):
    personas = [i for i, c in enumerate(clases) if c == PERSON]
    asign = {pi: {'helmet': [], 'vest': [], 'gloves': [], 'head': [], 'hands': []} for pi in personas}
    if not personas:
        return asign, personas

    padded = {pi: pad_box(boxes[pi], PAD_PERSONA) for pi in personas}
    nombre_item = {HELMET: 'helmet', VEST: 'vest', GLOVES: 'gloves', HEAD: 'head', HANDS: 'hands'}

    for i, c in enumerate(clases):
        if c == PERSON or c not in nombre_item:
            continue
        item = boxes[i]
        mejor_pi, mejor_ioa = None, 0.0
        for pi in personas:
            v = ioa(item, padded[pi])
            if v > mejor_ioa:
                mejor_ioa, mejor_pi = v, pi
        if mejor_pi is None or mejor_ioa == 0.0:
            # Reserva: persona mas cercana por distancia de centros
            ci = centro(item)
            dist, pi = min((np.linalg.norm(ci - centro(boxes[p])), p) for p in personas)
            if dist <= diagonal(boxes[pi]):
                mejor_pi = pi
        if mejor_pi is not None:
            asign[mejor_pi][nombre_item[c]].append(item)
    return asign, personas


# ====================== Evaluacion por frame ======================
def evaluar_persona(person_box, items, alto=None):
    helmets, vests, gloves = items['helmet'], items['vest'], items['gloves']
    heads, hands = items['head'], items['hands']

    # Casco. FALTA con evidencia positiva (head descubierta sin casco) o, como
    # heuristica documentada, cuando la persona esta encuadrada con su region de cabeza visible y no hay casco. Razon:
    # head/hands tienen recall casi nulo en sujetos fuera de dominio (medido: head
    # ~0, conf max 0.18), asi que exigir head haria imposible demostrar casco
    # faltante en vivo. El casco es el EPP de mejor recall, por lo que su no-deteccion
    # sobre una cabeza visible es informativa. Riesgo: falso FALTA si un casco puesto
    # se le escapa al detector -> mitigado por la votacion temporal (ausencia
    # sostenida). Sin region de cabeza visible (torso recortado arriba): NO VERIFICABLE.
    if helmets:
        if heads:
            casco = 'ok' if any(ioa(h, head) >= TAU_CASCO for h in helmets for head in heads) else 'falta'
        else:
            casco = 'ok' if any(_en_region_superior(h, person_box) for h in helmets) else 'falta'
    elif _cabeza_visible(person_box, heads, alto):
        casco = 'falta'
    else:
        casco = 'indeterminado'

    # Chaleco. No existe clase de evidencia negativa (no hay "torso desnudo"), asi
    # que un chaleco no detectado es un fallo del detector, no del trabajador: no se
    # puede afirmar incumplimiento. Solo se declara 'ok' con evidencia
    # positiva (chaleco solapando el torso), sin ella queda NO VERIFICABLE, nunca FALTA.
    chaleco = 'ok' if any(ioa(v, person_box) >= TAU_CHALECO for v in vests) else 'indeterminado'

    # Guantes (cualquier mano desnuda visible incumple)
    if hands:
        manos_enguantadas = [any(iou(g, mano) >= TAU_GUANTE for g in gloves) for mano in hands]
        guantes = 'ok' if all(manos_enguantadas) else 'falta'
    elif gloves:
        guantes = 'ok'
    else:
        guantes = 'indeterminado'

    return estado_desde_items({'casco': casco, 'chaleco': chaleco, 'guantes': guantes}, person_box)


def estado_desde_items(estado_items, box=None):
    # Color del box por mayoria entre los EPP: rojo si FALTA domina o empata
    # (prioriza seguridad ante un incumplimiento real), amarillo si NO VERIFICABLE
    # domina, verde solo si los tres estan ok. Asi un unico falta ahogado por dos
    # no-verificables no fuerza un box rojo permanente.
    vals = list(estado_items.values())
    n_falta = sum(v == 'falta' for v in vals)
    n_nv = sum(v == 'indeterminado' for v in vals)
    if n_falta == 0 and n_nv == 0:
        estado = 'cumple'
    elif n_falta >= n_nv:
        estado = 'no_cumple'
    else:
        estado = 'indeterminado'
    return {
        'estado': estado,
        'items': estado_items,
        'falta': [k for k, v in estado_items.items() if v == 'falta'],
        'no_verif': [k for k, v in estado_items.items() if v == 'indeterminado'],
        'box': box,
    }


def filtrar_detecciones(boxes, clases, confs, alto):
    keep = []
    for i in range(len(clases)):
        if confs[i] < CONF_POR_CLASE.get(int(clases[i]), CONF_BASE):
            continue
        if clases[i] == PERSON and (boxes[i][3] - boxes[i][1]) < ALTURA_MIN_PERSONA * alto:
            continue
        keep.append(i)
    return keep


def evaluar_resultado(r):
    """Evalua un objeto Results de Ultralytics (de predict o track).

    Devuelve (veredictos, boxes, clases). Cada veredicto incluye 'track_id'
    (int o None si no hay seguimiento)."""
    boxes = r.boxes.xyxy.cpu().numpy()
    clases = r.boxes.cls.cpu().numpy().astype(int)
    confs = r.boxes.conf.cpu().numpy()
    ids = r.boxes.id.cpu().numpy().astype(int) if r.boxes.id is not None else None
    alto = r.orig_shape[0]

    keep = filtrar_detecciones(boxes, clases, confs, alto)
    boxes, clases = boxes[keep], clases[keep]
    ids = ids[keep] if ids is not None else None

    asign, personas = asociar_items_a_personas(boxes, clases)
    veredictos = []
    for k, pi in enumerate(personas):
        v = evaluar_persona(boxes[pi], asign[pi], alto=alto)
        v['track_id'] = int(ids[pi]) if ids is not None else None
        veredictos.append(v)
    return veredictos, boxes, clases


def procesar_frame(modelo, fuente, imgsz=768):
    """Detecta y evalua una imagen (ruta o arreglo BGR). Sin seguimiento."""
    r = modelo.predict(fuente, imgsz=imgsz, conf=CONF_BASE, verbose=False)[0]
    return evaluar_resultado(r)


# ====================== Votacion temporal ======================
class VotadorTemporal:
    """Suaviza el veredicto por persona (track_id) sobre una ventana de frames.

    Por cada EPP se vota solo con los frames que tuvieron evidencia (no
    'indeterminado'), se marca 'falta' si la fraccion de frames en falta alcanza
    'umbral_falta'. Un fallo aislado del detector queda en minoria. Si no hubo
    evidencia en la ventana, el EPP queda 'indeterminado'."""

    def __init__(self, ventana=15, umbral_falta=None):
        self.ventana = ventana
        # umbral_falta: None -> UMBRAL_FALTA por defecto. dict -> sobrescribe por EPP.
        # float -> mismo umbral para los tres EPP (compatibilidad).
        if umbral_falta is None:
            self.umbral = dict(UMBRAL_FALTA)
        elif isinstance(umbral_falta, dict):
            self.umbral = {**UMBRAL_FALTA, **umbral_falta}
        else:
            self.umbral = {e: float(umbral_falta) for e in ('casco', 'chaleco', 'guantes')}
        self.hist = defaultdict(lambda: deque(maxlen=ventana))

    def actualizar(self, track_id, estado_items):
        self.hist[track_id].append(estado_items)

    def veredicto(self, track_id, box=None):
        h = self.hist[track_id]
        items = {}
        for epp in ('casco', 'chaleco', 'guantes'):
            evid = [e[epp] for e in h if e[epp] != 'indeterminado']
            if not evid:
                items[epp] = 'indeterminado'
            else:
                frac_falta = sum(v == 'falta' for v in evid) / len(evid)
                items[epp] = 'falta' if frac_falta >= self.umbral[epp] else 'ok'
        return estado_desde_items(items, box)


# ====================== Salida visual y avisos ======================
def dibujar_veredicto(img_bgr, veredictos):
    """Box por persona coloreado por el estado global (mayoria, ver
    estado_desde_items) y etiqueta en filas independientes: una fila roja con lo que
    FALTA y otra naranja con lo NO VERIFICABLE. El color del box puede
    diferir del de las filas: el box resume la severidad, las filas detallan cada EPP."""
    fuente, escala, grosor = cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
    ROJO, NARANJA = COLOR['no_cumple'], (0, 140, 255)
    out = img_bgr.copy()
    for v in veredictos:
        if v.get('box') is None:
            continue
        x1, y1, x2, y2 = [int(t) for t in v['box']]
        cv2.rectangle(out, (x1, y1), (x2, y2), COLOR[v['estado']], 2)

        prefijo = f"#{v['track_id']} " if v.get('track_id') is not None else ''
        filas = []  # (texto, color_fondo)
        if v['falta']:
            filas.append(('FALTA: ' + ', '.join(ETIQUETA_EPP[k] for k in v['falta']), ROJO))
        if v.get('no_verif'):
            filas.append(('N/V: ' + ', '.join(ETIQUETA_EPP[k] for k in v['no_verif']), NARANJA))
        if not filas:  # cumple
            filas.append((ETIQUETA_ESTADO[v['estado']], COLOR[v['estado']]))
        filas[0] = (prefijo + filas[0][0], filas[0][1])  # #id en la primera fila

        sizes = [cv2.getTextSize(t, fuente, escala, grosor)[0] for t, _ in filas]
        alto_fila = [th + 8 for (_tw, th) in sizes]
        y = max(0, y1 - sum(alto_fila))  # apila las filas por encima del box
        for (t, bg), (tw, _th), h in zip(filas, sizes, alto_fila):
            cv2.rectangle(out, (x1, y), (x1 + tw + 6, y + h), bg, -1)
            cv2.putText(out, t, (x1 + 3, y + h - 5), fuente, escala, (255, 255, 255), grosor, cv2.LINE_AA)
            y += h
    return out


def dibujar_objetos(img_bgr, boxes, clases, mostrar=None):
    """Dibuja las cajas crudas de los objetos detectados (casco, chaleco, guante,
    cabeza, mano) con color y etiqueta por clase. Util para ver QUE detecta el
    modelo, ademas del veredicto por persona. La etiqueta va dentro del borde
    superior de la caja para no chocar con la etiqueta de veredicto de la persona.
    'mostrar' filtra que clases dibujar, si es None usa OBJETOS_VISIBLES."""
    if mostrar is None:
        mostrar = OBJETOS_VISIBLES
    out = img_bgr.copy()
    for box, c in zip(boxes, clases):
        c = int(c)
        if c not in mostrar:
            continue
        x1, y1, x2, y2 = [int(t) for t in box]
        color = COLOR_OBJ.get(c, (200, 200, 200))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 1)
        et = NOMBRES[c]
        (tw, th), _ = cv2.getTextSize(et, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
        cv2.rectangle(out, (x1, y1), (x1 + tw + 4, y1 + th + 5), color, -1)
        cv2.putText(out, et, (x1 + 2, y1 + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (0, 0, 0), 1, cv2.LINE_AA)
    return out


def _contar(veredictos):
    c = {'cumple': 0, 'no_cumple': 0, 'indeterminado': 0}
    for v in veredictos:
        c[v['estado']] += 1
    return c


def dibujar_panel(img_bgr, veredictos, fps=None):
    """Banda superior en dos filas para evitar solapes en cualquier ancho:
    fila 1 = conteo (+ FPS a la derecha), fila 2 = leyenda de color."""
    out = img_bgr.copy()
    h, w = out.shape[:2]
    c = _contar(veredictos)

    fs = float(np.clip(w / 1100.0, 0.45, 0.8))   # escala de fuente segun ancho
    grosor = max(1, int(round(fs * 2)))
    interlinea = int(38 * fs) + 12
    barra = 2 * interlinea + 6
    y1, y2 = interlinea, 2 * interlinea
    cv2.rectangle(out, (0, 0), (w, barra), (35, 35, 35), -1)

    # Fila 1: conteo
    resumen = f"Personas {len(veredictos)}   Cumplen {c['cumple']}   No cumplen {c['no_cumple']}   No verif. {c['indeterminado']}"
    cv2.putText(out, resumen, (10, y1), cv2.FONT_HERSHEY_SIMPLEX, fs,
                (255, 255, 255), grosor, cv2.LINE_AA)
    if fps is not None:
        txt = f"{fps:.1f} FPS"
        (tw, _), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, grosor)
        cv2.putText(out, txt, (w - tw - 12, y1), cv2.FONT_HERSHEY_SIMPLEX, fs,
                    (0, 255, 0), grosor, cv2.LINE_AA)

    # Fila 2: leyenda de color
    fs_ley = fs * 0.85
    x = 10
    for etiqueta, est in (('Cumple', 'cumple'), ('No cumple', 'no_cumple'), ('No verificable', 'indeterminado')):
        cv2.circle(out, (x + 7, y2 - int(5 * fs)), max(4, int(7 * fs)), COLOR[est], -1)
        cv2.putText(out, etiqueta, (x + 20, y2), cv2.FONT_HERSHEY_SIMPLEX, fs_ley,
                    (220, 220, 220), 1, cv2.LINE_AA)
        (tw, _), _ = cv2.getTextSize(etiqueta, cv2.FONT_HERSHEY_SIMPLEX, fs_ley, 1)
        x += 20 + tw + 26
    return out


def anotar(img_bgr, veredictos, panel=True, fps=None, boxes=None, clases=None, objetos=True,
           objetos_mostrar=None):
    """Compone la imagen anotada: (1) cajas crudas de objetos detectados si se
    pasan boxes/clases y objetos=True, (2) box de veredicto por persona encima,
    (3) panel superior con conteo y leyenda. 'objetos_mostrar' restringe que
    clases de objeto dibujar (None = OBJETOS_VISIBLES)."""
    out = img_bgr
    if objetos and boxes is not None and clases is not None:
        out = dibujar_objetos(out, boxes, clases, mostrar=objetos_mostrar)
    out = dibujar_veredicto(out, veredictos)
    if panel:
        out = dibujar_panel(out, veredictos, fps=fps)
    return out


def texto_alertas(veredictos, incluir_no_verif=False):
    """Lineas de aviso por incumplimiento, para log/consola. Con
    incluir_no_verif=True tambien registra que EPP quedo sin verificar (fallo del
    detector, no del trabajador)."""
    lineas = []
    for k, v in enumerate(veredictos, 1):
        ident = f"#{v['track_id']}" if v.get('track_id') is not None else f"persona {k}"
        if v['falta']:
            lineas.append(f"{ident}: falta " + ', '.join(ETIQUETA_EPP[i] for i in v['falta']))
        elif incluir_no_verif and v.get('no_verif'):
            lineas.append(f"{ident}: no verificable " + ', '.join(ETIQUETA_EPP[i] for i in v['no_verif']))
    return lineas
