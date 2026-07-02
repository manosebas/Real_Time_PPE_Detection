# Detección de EPP en obras de construcción con visión computacional

Sistema de visión computacional que detecta en tiempo real si los trabajadores de una obra usan correctamente su Equipo de Protección Personal (EPP): **casco, chaleco y guantes**. A partir de la cámara, el sistema localiza a cada persona, verifica qué EPP lleva puesto y emite un veredicto de cumplimiento por trabajador, señalando qué equipo le falta.

Es un MVP funcional desarrollado como proyecto final de la Maestría en la Universidad San Francisco de Quito (USFQ), curso de Visión Computacional. El modelo es un **YOLO26** con *fine-tuning* sobre un dataset unificado de dominio de construcción.

---

## Cómo funciona

El modelo detecta seis clases: `helmet`, `vest`, `gloves`, `person`, `head` y `hands`. La verificación de cumplimiento no usa estimación de pose: las clases `head` y `hands` se detectan directamente y sirven como evidencia. Una cabeza visible sin casco encima, o una mano visible sin guante, indican incumplimiento; cuando no hay evidencia suficiente el resultado se marca como *no verificable* para no generar avisos falsos.

Cada EPP se asocia a la persona más cercana por contención de cajas, y el veredicto por persona (CUMPLE / NO CUMPLE / NO VERIFICABLE) combina el estado de los tres equipos.

### Pruebas controladas

Grabaciones de interior con cámara cercana, usadas para validar que cada pieza de EPP se detecta y que el veredicto responde a lo que la persona lleva puesto. Las capturas van desde una persona sin ningún EPP hasta una con el equipo completo.

<img src="Pruebas/evidencias/ideal_1_nada.png" width="480" alt="Persona sin EPP">

Persona sin EPP. Como la cabeza es visible y no hay casco, el sistema declara **FALTA: CASCO**; el chaleco y los guantes quedan como **N/V** (no verificable) porque no hay evidencia para acusarlos.

<img src="Pruebas/evidencias/ideal_6_todo.png" width="480" alt="Persona con EPP completo">

La misma persona con casco, chaleco y guantes. El sistema detecta las tres piezas asociadas a la persona y emite el veredicto **CUMPLE**.

Las capturas intermedias muestran cómo el veredicto se va actualizando conforme se añade cada pieza:

| Imagen | Escenario |
|---|---|
| `ideal_1_nada.png`, `ideal_2_nada.png` | Sin EPP → falta casco, resto no verificable |
| `ideal_3_chaleco.png` | Solo chaleco |
| `ideal_4_guantes.png` | Solo guantes |
| `ideal_5_casco.png` | Solo casco |
| `ideal_6_todo.png` | EPP completo → CUMPLE |

### Obra real

El sistema aplicado sobre footage de obra real (Ecuador), que es el escenario objetivo: media-larga distancia, cámara en movimiento y varias personas a la vez.

<img src="Pruebas/evidencias/real_4_multiples.png" width="640" alt="Múltiples trabajadores en obra">

Siete trabajadores simultáneos. Cada persona recibe un identificador de seguimiento y su propio veredicto; la barra superior resume cuántos cumplen, cuántos no y cuántos quedan no verificables. Se observan a la vez cascos, chalecos, cabezas y guantes detectados.

<img src="Pruebas/evidencias/real_5_limite.png" width="640" alt="Caso límite en obra">

Caso límite: trabajadores a distancia y parcialmente ocluidos. Donde no hay evidencia suficiente sobre el chaleco o los guantes, el sistema prefiere marcar **N/V** antes que generar una falsa alarma.

| Imagen | Escenario |
|---|---|
| `real_1_cumple.png`, `real_2_cumple.png`, `real_3_cumple.png` | Trabajadores con EPP correcto → CUMPLE |
| `real_4_multiples.png` | Varias personas simultáneas con seguimiento por ID |
| `real_5_limite.png`, `real_6_limite.png`, `real_7_limite.png` | Casos difíciles (distancia, oclusión, baja resolución) |

En `Pruebas/` también se incluye un video procesado completo (`procesado_casa_raw.mp4`) y dos clips de *highlights* de obra como evidencia en movimiento.

---

## Estructura del repositorio

| Archivo | Contenido |
|---|---|
| `00_Setup.ipynb` | Instalación de dependencias y verificación de entorno/GPU |
| `01_Datasets.ipynb` / `01_Datasets_H200.ipynb` | Exploración y validación de los datasets fuente |
| `02_Preparacion.ipynb` / `02_Preparacion_H200.ipynb` | Unificación de datasets, homologación de clases y estrategia de aumento |
| `03_Entrenamiento_H200.ipynb` | Entrenamiento del modelo en el servidor (produce los pesos) |
| `03_Entrenamiento.ipynb` | Evaluación detallada del modelo entrenado en local |
| `04_Sistema_EPP.ipynb` | Lógica de verificación de cumplimiento por persona |
| `05_Comparacion1v2.ipynb` | Comparación de la versión base contra la versión mejorada |
| `06_Demo_EPP.ipynb` | Generación de las salidas procesadas (videos anotados) |
| `demo_epp.py` | Aplicación de demostración (Gradio): imagen, video o cámara en vivo |
| `epp_sistema.py` | Módulo con el motor de cumplimiento (geometría, asociación, veredicto, avisos) |
| `requirements.txt` | Dependencias del proyecto |
| `.env.example` | Plantilla de variables de entorno |

Los sufijos `_H200` corresponden a las versiones que se ejecutan en el servidor de entrenamiento; las variantes sin sufijo se ejecutan en la máquina local para evaluación y demostración.

---

## Requisitos

- **Python 3.11.9**
- **GPU NVIDIA con CUDA 12.6** (el proyecto se desarrolló con una RTX 4080 Super local y un servidor H200 para el entrenamiento).
- Credenciales de Kaggle (`~/.kaggle/kaggle.json`) para descargar dos de los datasets.
- Una API key de Roboflow para los datasets de guantes.

## Instalación

```bash
# 1. Clonar y entrar al proyecto
git clone <url-del-repositorio>
cd Real_Time_PPE_Detection

# 2. Crear y activar el entorno virtual
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux / macOS

# 3. Instalar dependencias (el index extra trae torch/torchvision con CUDA 12.6)
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu126
```

Luego copiar `.env.example` a `.env` y colocar la API key de Roboflow:

```bash
cp .env.example .env
# editar .env -> ROBOFLOW_API_KEY=tu_api_key
```

---

## Datasets

**El dataset no se incluye en el repositorio.** GitHub no es un repositorio de datos ni de modelos, y las fuentes son demasiado pesadas. Los notebooks los descargan automáticamente en `datasets/` la primera vez que se ejecutan:

| # | Dataset | Fuente | Descarga |
|---|---|---|---|
| D1 | Construction-PPE | Ultralytics | automática (Ultralytics) |
| D2 | Construction Site Safety | Kaggle / Roboflow | `kagglehub` (requiere credenciales de Kaggle) |
| D3 | SH17 | Kaggle | `kagglehub` |
| D4 | Safety Gloves | Roboflow Universe | SDK de Roboflow (requiere `ROBOFLOW_API_KEY`) |
| D5 | gloves-7zhos | Roboflow Universe | SDK de Roboflow |

`02_Preparacion` unifica las cinco fuentes en un dataset de 6 clases (`datasets/unified/`, ~13.000 imágenes) con su `data.yaml`, homologando las clases equivalentes y aplicando limpieza y deduplicación de los datasets de guantes.

Los **pesos entrenados (`*.pt`) tampoco se versionan.** Se regeneran al ejecutar el entrenamiento (quedan en `runs/detect/`), o pueden solicitarse aparte.

---

## Cómo reproducir el experimento

Ejecutar los notebooks en orden:

1. **`00_Setup`** — verifica el entorno y las dependencias.
2. **`01_Datasets`** — descarga y explora los datasets fuente.
3. **`02_Preparacion`** — construye el dataset unificado (`datasets/unified/`) y su `data.yaml`.
4. **`03_Entrenamiento_H200`** — entrena las dos variantes de YOLO26 (nano y small) sobre el dataset unificado. Genera los pesos en `runs/detect/`. Este paso corre en el servidor.
5. **`03_Entrenamiento`** — evalúa los pesos entrenados en el conjunto de test y compara ambas variantes (se ejecuta en local con los `best.pt` descargados del servidor).
6. **`04_Sistema_EPP`** — aplica la lógica de cumplimiento por persona sobre el conjunto de test.
7. **`05_Comparacion1v2`** y **`06_Demo_EPP`** — comparación cualitativa y generación de las salidas procesadas.

Parámetros de entrenamiento: `epochs=50`, `batch=16`, `imgsz=768`, `seed=42`.

### Aplicación de demostración

Para la demo interactiva (subir imagen, subir video o cámara en vivo) con el veredicto en pantalla:

```bash
python demo_epp.py
```

Requiere un modelo entrenado en `runs/detect/yolo26s_ppe/weights/best.pt`.

---

## Modelo y resultados

Se entrenaron dos variantes de YOLO26 con *fine-tuning*: **yolo26n** (nano, orientada a tiempo real) y **yolo26s** (small, para comparar precisión). Sobre el conjunto de test:

| Métrica | yolo26n | yolo26s | Umbral |
|---|---|---|---|
| mAP@50 | 0.812 | **0.848** | ≥ 0.80 |
| Recall | 0.747 | **0.780** | ≥ 0.75 |
| F1 | 0.801 | **0.834** | ≥ 0.75 |
| gloves (recall) | 0.63 | 0.68 | — |
| Velocidad | 82 FPS | 81 FPS | ≥ 25 FPS |

yolo26n no alcanza el umbral de recall, mientras que yolo26s cumple todos los umbrales a prácticamente la misma velocidad. Por eso **el sistema adopta yolo26s como modelo final**. La clase `gloves` es el punto más débil (menor diversidad de origen) y se opera con un umbral de confianza más bajo, dado que en seguridad laboral un guante no detectado es más costoso que un falso positivo.

---

## Autor

Manolo Iñiguez — Maestría, Universidad San Francisco de Quito (USFQ). 
