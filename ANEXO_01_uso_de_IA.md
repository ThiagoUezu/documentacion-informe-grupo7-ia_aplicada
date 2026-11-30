# Anexo 01 — Declaración de uso de IA y bitácora del desarrollo

**Curso:** Inteligencia Artificial Aplicada 2026-2 · **Tema 17:** Mapa de calor de un jugador de fútbol
**Asistente usado:** Claude (Anthropic), en conversación y con Claude Code para el programa final.

> Este documento resume, en orden cronológico, para qué se usó la IA durante el proyecto, qué decisiones se tomaron y qué errores aparecieron y se corrigieron. Es un resumen de la conversación, no una transcripción literal. Los prompts textuales completos se conservan en el historial de la conversación.

## 1. Alcance de la ayuda de IA

| Aspecto | Uso de IA |
|---|---|
| Código (scripts de extracción, referencia, detección, calibración, mapa de calor) | **Sí.** Generado y corregido con Claude, ejecutado y verificado por el equipo en sus equipos. |
| Programa final (`heatmap_ia/`, interfaz, validación) | **Sí**, desarrollado en Claude Code. |
| Orientación sobre qué contar en el informe | **Sí.** Notas y críticas por apartado, en forma de guion, no como texto de informe. |
| Redacción del informe, diagrama del workflow, imágenes del informe/PPT, póster | **No** debe provenir de IA según la regla del curso. La redacción final la hizo el equipo. |

Regla del curso que se respetó: la IA puede ayudar con código, y su uso se declara en la introducción.

## 2. Cronología de la conversación

### 2.1 Elección del tema y de los datos
- Se revisó la rúbrica y se eligió el tema 17.
- Se buscó una fuente de video profesional de cámara fija y se eligió **SoccerTrack v2** (posiciones BePro, anotaciones GSR en JSON, cámaras panorámicas fijas).
- Se descargó el partido más liviano (128058, segundo tiempo): un JSON de 2,70 GB de anotaciones y el MP4 correspondiente.

### 2.2 Entorno y primeros problemas
- Windows, Python 3.12 en entorno virtual, PyTorch con CUDA 12.6, GPU RTX 3050 Laptop (~4 GB).
- `ffprobe` no reconocido: problema de PATH.
- PyTorch sin CUDA al usar Python 3.15 (no soportado): se pasó a Python 3.12.
- La lectura del JSON gigante se resolvió con lectura incremental (`ijson`).

### 2.3 Alineación video–anotaciones (hallazgo importante)
- Un recorte del video con `-c copy` quedó desalineado (7526 frames; el video empieza en 1,0 s).
- **Decisión:** no recortar nunca el video. Se lee el original en orden y el frame *n* del JSON es el *n*-ésimo frame leído, contando desde 1.
- Se corrigió una afirmación errónea inicial de que el JSON no traía cajas: sí las trae.

### 2.4 Referencia, mapa de calor y distancia
- Las posiciones de BePro están cuantizadas (1,05 × 0,68 m) y sirven solo como referencia de error.
- Suavizado: se comparó gaussiano con Savitzky-Golay; este último inflaba la distancia, así que el gaussiano quedó por defecto. La distancia depende de la ventana de suavizado.
- Mapa de calor: histograma 2D de 1 m, suavizado gaussiano (σ = 3), normalizado. Se corrigió un recorte del rango (x > 52,5) ampliándolo a ±62 × ±42 m.
- Similitud entre mapas: correlación de Pearson e intersección de histogramas.

### 2.5 Detección
- YOLO preentrenado (se probó yolov8s) sobre una banda vertical del panorama, con mosaicos de 1280 px, paso de 960 y NMS propio.
- Evaluación por distancia entre los pies (asignación húngara), no por IoU.
- Se retiró el argumento `half` por estar obsoleto.

### 2.6 Calibración píxel → metros
- Se compararon homografía, homografía + distorsión radial, polinomios, modelo por mitades y modelo físico de cámara, con validación dejando un punto fuera.
- Se marcaron 27 puntos a mano como verdad independiente.
- **Error detectado y corregido:** el script de marcado dividía dos veces entre 4 el clic refinado. Se detectó porque la comparación daba errores absurdos, se quitó la segunda división y se regeneró `landmarks_v2.csv`.
- Los scripts de prueba que sobrescribían archivos reales se reescribieron para usar directorios temporales.

### 2.7 Decisión de diseño: seguir a un solo jugador
- Se decidió seguir a un único jugador, con el método más efectivo y sin exigir un equipo potente.
- Se adoptó la presentación del producto como aplicación/página.

### 2.8 Programa final en Claude Code
- Se desarrolló un sistema más amplio: detección, seguimiento (continuidad física ≤ 8 m/s, apariencia, re-identificación), calibración, mapa con incertidumbre, validación en varios partidos e interfaz de 5 pasos.
- Se midió que en modo automático el 76 % de las muestras erróneas cae sobre un compañero del mismo equipo; por eso se adoptó el **modo asistido** (el usuario corrige con clics cuando la confianza baja).
- Los resultados cuantitativos están en el informe y en `modelos/validacion_*.json`. **No se repiten aquí** para evitar cifras duplicadas.

### 2.9 Redacción del informe
- Se pidió orientación sobre marco teórico, ODS, versión de YOLO y si el título era adecuado.
- Se evaluó críticamente la introducción y el marco teórico (sin reescribirlos).
- Hallazgo: el título "desde cualquier video" sobredimensiona lo validado; se recomendó "video de cámara fija".
- La IA dio orientación sobre qué incluir en *Diseño y Desarrollo* y *Resultados* (puntos por apartado, cifras a citar y críticas a considerar). No redactó el informe: el texto final lo escribió el equipo con sus propias palabras.

## 3. Errores y correcciones (resumen)

| Error | Corrección |
|---|---|
| Fechas de entrega dadas erróneamente por la IA | Se corrigieron al calendario real |
| PyTorch sin CUDA (Python 3.15) | Entorno Python 3.12 + cu126 |
| Clip recortado desalineado | Lectura secuencial del original |
| "El JSON no trae cajas" (falso) | Sí las trae |
| Savitzky-Golay inflaba la distancia | Gaussiano por defecto |
| Rango del mapa recortado | Ampliado a ±62 × ±42 m |
| Doble división por 4 en `04_landmarks.py` | Eliminada |
| Scripts de prueba sobrescribían archivos | Directorios temporales |
| Argumento `half` obsoleto | Retirado |

## 4. Limitaciones conocidas

- La validación usa solo SoccerTrack (cámaras panorámicas fijas). No hay validación con cámara móvil de transmisión.
- La referencia BePro tiene ruido propio (~1 m de mediana) y la calibración comparte origen con ella.
- Pocos jugadores evaluados por partido.
- El modo automático no es fiable en partidos nuevos.

## 5. Responsabilidad

El equipo ejecutó, revisó y verificó el código, tomó las decisiones de diseño y redactó el informe. La IA no es autora de los resultados: las cifras deben contrastarse con los archivos de validación incluidos en el repositorio.
