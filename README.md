# Prototipo de Inventariado Universitario con OpenCV y Machine Learning

# Integrantes

- Tejada Taco Francys Raúl
- Cordova Alvarez Gonzalo Sebastian
- Levita Zea Albert 


## 1. Problema y propósito
En una universidad, el levantamiento periódico de inventario patrimonial en aulas y laboratorios se realiza de forma manual, lo que genera demoras y errores de conteo. Este prototipo identifica y clasifica automáticamente cuatro categorías de activos a partir de fotografías de escenas completas (cuadrícula 2×4) usando OpenCV y Machine Learning, para agilizar el control de inventario y obtener un conteo estructurado por categoría.

## 2. Clases definidas
Se eligieron cuatro categorías diferenciables por su forma y estructura:
- `escritorio`
- `laptop`
- `proyector`
- `silla`

## 3. Generador propio y captura de imágenes
Se creó un generador propio en HTML y JavaScript (`generador/index.html`) con botones para preparar cinco escenarios distintos (3 de entrenamiento y 2 de prueba), descargar su archivo JSON de referencia individual y activar el **Modo Captura** para fotografiar cada escena con celular sin mostrar etiquetas en la imagen.

A partir de **5 fotografías completas** (`dataset/raw/`), OpenCV rectifica la perspectiva mediante la selección de las 4 esquinas y recorta automáticamente las 8 posiciones (2×4):
- **Entrenamiento (`dataset/train/`):** 3 fotografías (`escena_01.jpg` a `escena_03.jpg`) → **24 recortes** (6 por clase).
- **Prueba (`dataset/test/`):** 2 fotografías (`escena_04.jpg` y `escena_05.jpg`) → **16 recortes** (4 por clase), independientes del entrenamiento.

## 4. Flujo implementado
1. **Preparación (`src/preparar_dataset.py`):** abre cada fotografía de entrenamiento, solicita las 4 esquinas exteriores, aplica transformación de perspectiva con OpenCV y guarda los recortes por clase.
2. **Entrenamiento (`src/entrenar_modelo.py`):** convierte los recortes a escala de grises, los redimensiona a `128×128`, extrae descriptores de forma **HOG** y entrena un clasificador **SVM lineal** (`modelo/modelo_hog_svm.joblib`).
3. **Evaluación e inferencia (`src/evaluar_y_predecir.py`):** rectifica y clasifica las 2 fotografías de prueba sin consultar los JSON; luego compara las predicciones con las referencias, calcula métricas e inventario y guarda las escenas anotadas.
4. **Informe visual (`src/generar_informe_html.py`):** genera `evidencias/informe_evaluacion.html` con el resumen de métricas, matriz de confusión, inventario detectado y galería de escenas anotadas.

## 5. Resultados de la evaluación
- **Accuracy:** 100.00% (16 de 16 posiciones clasificadas correctamente).
- **F1 macro:** 100.0%.
- **Inventario detectado:** `escena_04` (2 de cada clase) y `escena_05` (2 de cada clase) → 4 activos por categoría (16 en total).

### Matriz de confusión (filas = real, columnas = predicha)
| Real \ Predicha | escritorio | laptop | proyector | silla |
|---|---:|---:|---:|---:|
| **escritorio** | 4 | 0 | 0 | 0 |
| **laptop** | 0 | 4 | 0 | 0 |
| **proyector** | 0 | 0 | 4 | 0 |
| **silla** | 0 | 0 | 0 | 4 |

## 6. Interpretación y limitaciones
- **Interpretación:** La combinación de rectificación de perspectiva en OpenCV y descriptores HOG + SVM permitió distinguir con 100% de acierto las cuatro categorías en fotografías tomadas con celular, gracias a que sus siluetas estructurales son bien diferenciadas y el enmarcado de las cuatro esquinas mantuvo una alineación consistente.
- **Limitaciones:** El dataset es pequeño (24 recortes de entrenamiento y 16 de prueba) y las posiciones dentro de una misma fotografía comparten condiciones de captura. Al usar ilustraciones controladas en cuadrícula 2×4, el prototipo valida el flujo técnico pero no demuestra reconocimiento directo sobre fotografías reales de aulas con oclusiones, ángulos extremos o cambios bruscos de iluminación.

## 7. Ejecución
```bash
python -m venv .venv
source .venv/Scripts/activate
python -m pip install -r requirements.txt
python src/preparar_dataset.py
python src/entrenar_modelo.py
python src/evaluar_y_predecir.py
python src/generar_informe_html.py
