"""Demostracion interactiva del sistema de deteccion y verificacion de EPP.

Aplicacion con tres modos —imagen, video y camara en vivo— sobre el motor de
cumplimiento (epp_sistema). El veredicto por persona se muestra como CUMPLE /
NO CUMPLE / NO VERIFICABLE, con las cajas de los objetos detectados y un panel
de conteo. En video y camara se aplica votacion temporal para suavizar la
inestabilidad del detector entre fotogramas.

Uso:
    python demo_epp.py
Abre una interfaz local en el navegador.
"""
import subprocess
import warnings
from pathlib import Path

import cv2
import gradio as gr
from ultralytics import YOLO

import epp_sistema as epp

warnings.filterwarnings('ignore')

RAIZ = Path(__file__).resolve().parent
MODELO_PATH = RAIZ / 'runs' / 'detect' / 'yolo26s_ppe' / 'weights' / 'best.pt'
SALIDA_VIDEO = RAIZ / 'Pruebas' / 'demo_video.mp4'
VENTANA_VOTACION = 15
OPCIONES_IMGSZ = [640, 768, 960, 1280]

if not MODELO_PATH.exists():
    raise FileNotFoundError(f'No se encuentra el modelo en {MODELO_PATH}. '
                            'Descarga best.pt a runs/detect/yolo26s_ppe/weights/.')

modelo = YOLO(str(MODELO_PATH))


def _ffmpeg_exe():
    """Ruta a un binario ffmpeg (el que trae imageio-ffmpeg). None si no hay."""
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _a_h264(origen, destino):
    """Transcodifica a H.264 para que el navegador pueda reproducirlo. Devuelve la
    ruta resultante, si no hay ffmpeg, deja el original (mp4v, puede no reproducirse)."""
    ff = _ffmpeg_exe()
    if ff is None:
        return origen, False
    try:
        subprocess.run([ff, '-y', '-i', str(origen), '-c:v', 'libx264',
                        '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(destino)],
                       check=True, capture_output=True)
        return destino, True
    except Exception:
        return origen, False


def _suavizar(veredictos, votador):
    """Aplica la votacion temporal a los veredictos con track_id."""
    suaves = []
    for v in veredictos:
        tid = v.get('track_id')
        if tid is None:
            suaves.append(v)
            continue
        votador.actualizar(tid, v['items'])
        sv = votador.veredicto(tid, v['box'])
        sv['track_id'] = tid
        suaves.append(sv)
    return suaves


def _resumen(veredictos):
    """Texto con el veredicto de CADA persona (incluye las que cumplen). El numero
    #n corresponde a la etiqueta dibujada sobre cada persona en la imagen."""
    if not veredictos:
        return 'No se detectaron personas.'
    lineas = []
    for v in veredictos:
        if v['estado'] == 'cumple':
            detalle = 'CUMPLE'
        else:
            partes = []
            if v['falta']:
                partes.append('FALTA ' + ', '.join(epp.ETIQUETA_EPP[k] for k in v['falta']))
            if v.get('no_verif'):
                partes.append('NO VERIFICABLE ' + ', '.join(epp.ETIQUETA_EPP[k] for k in v['no_verif']))
            detalle = ' | '.join(partes)
        lineas.append(f"Persona #{v['track_id']}: {detalle}")
    return '\n'.join(lineas)


# ---------------------------- Modo imagen ----------------------------
def procesar_imagen(img_rgb, imgsz):
    if img_rgb is None:
        return None, 'Sube una imagen.'
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    veredictos, boxes, clases = epp.procesar_frame(modelo, bgr, imgsz=int(imgsz))
    # numero visible por persona, para que el resumen se corresponda con la imagen
    for i, v in enumerate(veredictos, 1):
        v['track_id'] = i
    anotada = epp.anotar(bgr, veredictos, panel=True, boxes=boxes, clases=clases)
    return cv2.cvtColor(anotada, cv2.COLOR_BGR2RGB), _resumen(veredictos)


# ---------------------------- Modo video ----------------------------
def procesar_video(ruta_video, imgsz, progreso=gr.Progress()):
    if not ruta_video:
        return None, 'Sube un video.'
    cap = cv2.VideoCapture(ruta_video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    SALIDA_VIDEO.parent.mkdir(parents=True, exist_ok=True)
    tmp = SALIDA_VIDEO.with_name('demo_video_tmp.mp4')
    out = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    votador = epp.VotadorTemporal(ventana=VENTANA_VOTACION)

    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        r = modelo.track(frame, imgsz=int(imgsz), conf=epp.CONF_BASE,
                         persist=idx > 0, verbose=False)[0]
        veredictos, boxes, clases = epp.evaluar_resultado(r)
        suaves = _suavizar(veredictos, votador)
        anotada = epp.anotar(frame, suaves, panel=True, boxes=boxes, clases=clases)
        out.write(anotada)
        idx += 1
        if n:
            progreso(idx / n, desc='Procesando video')
    cap.release()
    out.release()

    final, ok_h264 = _a_h264(tmp, SALIDA_VIDEO)
    if ok_h264 and tmp.exists():
        tmp.unlink()
    estado = f'{idx} fotogramas procesados.'
    if not ok_h264:
        estado += ' (sin imageio-ffmpeg: el video puede no reproducirse en el navegador, instala imageio-ffmpeg)'
    return str(final), estado


# ---------------------------- Modo camara ----------------------------
_vivo = {'votador': epp.VotadorTemporal(ventana=VENTANA_VOTACION), 'idx': 0}


def reiniciar_vivo():
    _vivo['votador'] = epp.VotadorTemporal(ventana=VENTANA_VOTACION)
    _vivo['idx'] = 0


def procesar_camara(frame_rgb, imgsz, ancho):
    if frame_rgb is None:
        return None
    try:
        ancho = int(ancho)
        bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        if bgr.shape[1] > ancho:   # reduce para transportar/dibujar mas rapido (menos lag)
            esc = ancho / bgr.shape[1]
            bgr = cv2.resize(bgr, (ancho, int(bgr.shape[0] * esc)))
        r = modelo.track(bgr, imgsz=int(imgsz), conf=epp.CONF_BASE,
                         persist=_vivo['idx'] > 0, verbose=False)[0]
        veredictos, boxes, clases = epp.evaluar_resultado(r)
        suaves = _suavizar(veredictos, _vivo['votador'])
        anotada = epp.anotar(bgr, suaves, panel=True, boxes=boxes, clases=clases)
        _vivo['idx'] += 1
        return cv2.cvtColor(anotada, cv2.COLOR_BGR2RGB)
    except Exception:
        return frame_rgb


# ---------------------------- Interfaz ----------------------------
CSS = 'footer {display: none !important}'   # oculta el pie "Built with Gradio / Use via API"

with gr.Blocks(title='Deteccion de EPP', analytics_enabled=False) as demo:
    gr.Markdown(
        '# Verificacion de uso de EPP en obras de construccion\n'
        'Detecta casco, chaleco y guantes y evalua el cumplimiento por persona '
        '(CUMPLE / NO CUMPLE / NO VERIFICABLE). Elige un modo abajo.'
    )
    imgsz = gr.Dropdown(OPCIONES_IMGSZ, value=768, label='Resolucion de inferencia')

    with gr.Tab('Imagen'):
        with gr.Row():
            img_in = gr.Image(type='numpy', sources=['upload', 'clipboard'], label='Imagen')
            img_out = gr.Image(type='numpy', label='Resultado')
        resumen_img = gr.Textbox(label='Veredicto por persona', lines=6)
        gr.Button('Analizar imagen', variant='primary').click(
            procesar_imagen, inputs=[img_in, imgsz], outputs=[img_out, resumen_img])

    with gr.Tab('Video'):
        vid_in = gr.Video(label='Video', sources=['upload'])
        vid_out = gr.Video(label='Resultado')
        estado_vid = gr.Textbox(label='Estado', lines=1)
        gr.Button('Procesar video', variant='primary').click(
            procesar_video, inputs=[vid_in, imgsz], outputs=[vid_out, estado_vid])

    with gr.Tab('Camara en vivo'):
        gr.Markdown('La deteccion en vivo se procesa en el servidor por cada fotograma, '
                    'asi que va a unos pocos FPS (el video subido se ve fluido). Baja la '
                    'resolucion para mas fluidez. La votacion temporal acumula, usa '
                    '"Reiniciar" para empezar de cero.')
        cam_ancho = gr.Dropdown(
            [('Mas fluido (360p)', 360), ('Equilibrado (480p)', 480), ('Mas detalle (720p)', 720)],
            value=360, label='Resolucion de la camara (fluidez vs detalle)')
        with gr.Row():
            cam_in = gr.Image(type='numpy', sources=['webcam'], streaming=True, label='Camara')
            cam_out = gr.Image(type='numpy', label='Deteccion')
        gr.Button('Reiniciar').click(reiniciar_vivo)
        cam_in.stream(procesar_camara, inputs=[cam_in, imgsz, cam_ancho], outputs=cam_out,
                      stream_every=0.2, concurrency_limit=1)


if __name__ == '__main__':
    demo.queue().launch(css=CSS)
