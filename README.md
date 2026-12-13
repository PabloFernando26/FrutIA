# FrutIA

Aplicación de escritorio para detectar frutas y otros alimentos en fotografías o en la imagen de una cámara web. Incluye dos variantes de interfaz con modelos de Ultralytics.

## Funciones

- Abrir una imagen y ver las detecciones con recuadros.
- Analizar video de una cámara web.
- `main.py`: usa el modelo entrenado incluido en `best.pt`.
- `frutiApp.py`: usa `yolov8s-worldv2.pt` con clases configuradas en el código, control de confianza y filtro visual opcional.

## Ejecutar

Necesitas Python 3, una interfaz gráfica y, para el video, una cámara web. Desde la carpeta del repositorio:

```powershell
git clone https://github.com/PabloFernando26/FrutIA.git
cd FrutIA
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py
```

Para probar la otra variante, ejecuta `python frutiApp.py`. En macOS o Linux, activa el entorno con `source .venv/bin/activate`. Ejecuta los programas desde la raíz del repositorio para que encuentren los archivos `.pt`.

## Tecnologías

Python, CustomTkinter, OpenCV, Pillow y Ultralytics YOLO.

## Alcance

La calidad de las detecciones depende del modelo, la iluminación y la imagen. Es una demostración educativa; no se ha documentado una evaluación formal de precisión.
