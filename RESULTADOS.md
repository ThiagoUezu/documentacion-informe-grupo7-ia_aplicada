# Resultados del proyecto: todas las cifras en un solo lugar

Mapa de calor de un jugador a partir de un video de fútbol, con IA.
Este documento ordena las cifras medidas durante el proyecto. Cada una se tomó de `README_SISTEMA.md`, que tiene el detalle de cómo se obtuvo, y de las carpetas de `salidas/` que se indican.

**Cómo leer las tablas**

- **Identidad:** fracción del tiempo en que el sistema sigue al jugador correcto (1.00 = 100%).
- **Error mediano / p90:** distancia entre la posición del sistema y la referencia BePro, en metros. Es la mediana, y el valor bajo el cual queda el 90% de los casos.
- **Mapa corr:** correlación entre el mapa de calor del sistema y el mapa de la referencia (1 = idénticos).
- **Silenciosos:** muestras en las que sigue a otro jugador sin declarar la duda.
- **Clics:** pedidos de ayuda al usuario en 5 minutos (solo en modo asistido).
- **Automático:** sin ayuda del usuario. **Asistido:** el usuario confirma al jugador cuando el sistema duda.

---

## 1. Cifras oficiales (lo que el sistema declara)

| | Modo asistido | Modo automático |
|---|---|---|
| Error declarado, peor caso | **3.5 m** (132831, calibración por puntos) | **14.0 m** (117092, de noche) |
| Identidad en los 5 partidos | 0.95 – 1.00 | 0.29 – 0.99 |
| Recomendación | **Usar con videos nuevos** | Solo confiable en el partido de entrenamiento |

Archivo: `modelos/validacion_*.json`. La lámina del mapa muestra siempre el peor caso.

---

## 2. Validación en 5 partidos (8 jugadores × 5 min cada uno)

### 2.1 Partidos usados

| Partido | Estadio | Condición | Rol | Calibración |
|---|---|---|---|---|
| 128058 | A | día | entrenamiento de la re-id (otros minutos) | cámara física de 118575 |
| 132877 | A | día | partido nuevo | cámara física |
| 118575 | A | día | partido nuevo | cámara física |
| 117092 | B | **noche**, panorama de 2 cámaras | estadio nuevo | puntos marcados (por mitades) |
| 132831 | C | día, otro ángulo | estadio nuevo | puntos marcados (por mitades) |
| 117093 | A | día | solo ajuste de umbrales, nunca validación | puntos marcados |

### 2.2 Resultado por partido (configuración actual, `reid.pt`)

| Partido | Asistido: identidad | Asistido: error mediano | Asistido: clics | Asistido: mapa corr | Asistido: silenciosos | Automático: identidad | Automático: error mediano | Automático: mapa corr |
|---|---|---|---|---|---|---|---|---|
| 128058 | 1.00 | 1.57 m | 15 | 0.93 | 0.0% | 0.99 | 1.57 m | 0.93 |
| 132877 | 0.99 | 1.6 m | 23 | 0.97 | 0.3% | 0.63 | 5.8 m | 0.83 |
| 118575 | 0.96 | 1.8 m | 30 | 0.91 | 2.3% | 0.70 | 5.0 m | 0.82 |
| 117092 (noche) | 0.96 | 1.9 m | 48 | 0.95 | 2.0% | 0.29 | 14.0 m | 0.48 |
| 132831 | 0.95 | 3.52 m | 31 | 0.89 | 3.3% | 0.45 | 12.6 m | 0.65 |

Fuente: `resumen.json` de `salidas/val_varios/b0_128058`, `b0_132877`, `b0_118575`, `sb_117092` y `sb_132831` (verificado 2026-11-29). En 117092, la cifra de silenciosos actual es 2.0%; el 3.3% de la tabla 2.3 corresponde a la corrida anterior a corregir las cajas BePro.

En 132831, con la cámara de SoccerTrack en vez de puntos marcados a mano, el asistido da 0.97 de identidad y 1.79 m.

### 2.3 Detalle de 132831 y 117092 (estadios nuevos)

| 132831 | Identidad | Error mediano | p90 | Mapa | Clics | Silenciosos |
|---|---|---|---|---|---|---|
| Asistido, puntos (por mitades) | 0.95 | 3.52 m | 6.7 m | 0.89 | 31 | 3.3% |
| Asistido, cámara de SoccerTrack | 0.97 | 1.79 m | 3.7 m | 0.93 | 28 | 2.0% |
| Automático, puntos | 0.45 | 12.6 m | 25.0 m | 0.65 | 0 | 0.1% |

| 117092 (noche) | Identidad | Error mediano | p90 | Mapa | Clics | Silenciosos |
|---|---|---|---|---|---|---|
| Asistido | 0.94* | 1.9 m | 3.4 m | 0.95 | 48 | 3.3% |
| Automático | 0.29 | 14.0 m | 28.6 m | 0.48 | 0 | 0.3% |

\*0.96 tras recalcular con las cajas BePro corregidas.

---

## 3. Precisión de la posición

### 3.1 Calibración (en 128058, contra BePro)

| Calibración | Mediana | p90 |
|---|---|---|
| Puntos marcados a mano (`landmarks_v2.csv`) | 3.35 m | 7.66 m |
| Cámara de 132877 | 1.55 m | 2.70 m |
| Cámara de 117093 | 0.77 m | 1.51 m |
| **Cámara de 118575 (adoptada)** | **0.46 m** | **0.93 m** |

### 3.2 Modelos de calibración por puntos en estadios cosidos (error de jugadores con identidad correcta)

| Modelo (65 puntos) | 132831 | 117092 |
|---|---|---|
| **Por mitades (homografía + radial), adoptado** | **2.6 m** | **1.8 m** |
| Por mitades (polinomio 3) | 4.8 m | 4.3 m |
| Polinomio 3 global | 6.3 m | 7.5 m |
| Homografía + radial global | 3.5 m | 2.5 m |

Validación cruzada (LOO) con el modelo por mitades: 117092 pasa de 4.09 a 2.30 m, 132877 de 3.63 a 2.30 m.

### 3.3 Error de la propia referencia BePro

| Partido | BePro vs. pies visibles (mediana) | p90 | Sistema vs. BePro | Sistema vs. pies visibles |
|---|---|---|---|---|
| 128058 | 0.97 m | 3.5 m | 1.17 m | **0.23 m** |
| 132877 | 1.26 m | 4.1 m | 1.41 m | **0.26 m** |
| 118575 | 1.09 m | 3.7 m | 1.53 m | **0.22 m** |

La mayor parte del ~1.5 m medido con la identidad correcta es ruido de la referencia. Las cifras declaradas no se cambiaron: son conservadoras.

### 3.4 ¿El error declarado cubre al real?

| Caso (asistido, identidad correcta) | Real ≤ 2σ antes → con bootstrap | σ mediana |
|---|---|---|
| 132831 (puntos) | 80.1% → **96.8%** | 3.54 → 4.27 m |
| 117092 (puntos) | 95.7% → 96.3% | 2.40 → 2.74 m |
| Cámara física (4 partidos) | 96 – 100% (sin cambios) | — |

### 3.5 Videos sintéticos (verdad exacta, `test_pipeline.py`)

| Caso | Error mediano | Mapa corr | Error estimado cubre al real |
|---|---|---|---|
| Cámara fija | 0.14 m | 0.983 | 93% |
| Cámara móvil (paneo + zoom) | 0.19 m | 0.832 | 88% |

---

## 4. Aporte de cada componente de IA/ML

### 4.1 Re-identificación (red `reid.pt`, ~1 M de parámetros, 10 615 recortes de 28 jugadores)

Prueba aislada: ¿el jugador correcto se parece más a sí mismo que un compañero del mismo equipo?

| Caso | Solo color | Red de re-id |
|---|---|---|
| Jugadores vistos al entrenar (otros minutos) | 59% | **95%** |
| Jugadores no vistos (`reid_sin4.pt`) | 56% | **82%** |
| Partido nuevo 132877 | 56% | **79%** |
| Partido nocturno 117092 | 56% | 59% |

Programa completo, 128058, 8 jugadores:

| Modo | Sin re-id | Con re-id |
|---|---|---|
| Automático | 0.51 identidad, 9.9 m, mapa 0.70 | **0.94**, **2.7 m**, mapa **0.92** |
| Asistido | 0.94, 2.6 m, mapa 0.92 | **0.99**, 2.6 m, mapa 0.93 |

Partido nuevo 132877: automático 0.42 → **0.63** (10.6 → 5.8 m); asistido 0.97 → **0.99**, clics 37 → **23**.

### 4.2 Adaptación por partido + re-adquisición activa (4 jugadores no vistos)

| Modo | Solo re-id | Actual |
|---|---|---|
| Automático | 0.44 identidad, 9.5 m, mapa 0.76 | **0.67**, **6.5 m**, mapa **0.84**, 0% silenciosos |
| Asistido | 0.96, 2.4 m, 36 clics | **0.99**, 2.4 m, **32 clics** |

Con 8 jugadores vistos, el asistido baja de 29 a 15–16 clics.

### 4.3 Usuario simulado y verificación tras encuentros (128058, asistido)

| | Antes | Después |
|---|---|---|
| Identidad | 0.85 ± 0.23 | **0.94 ± 0.06** |
| Error | 5.4 ± 7.7 m | **2.6 ± 0.4 m** |
| Peor jugador | 32% | **87%** |

---

## 5. Pruebas con un usuario real (132831, modo asistido, 5 min)

| | Arquero (track 1) | Jugador de campo (track 3) |
|---|---|---|
| Puntos de cancha marcados | 27 a mano | los mismos |
| Clics de ayuda | 7 | 37 |
| Identidad | **100%** | **94.6%** |
| Errores silenciosos | 0% | 4.3% |
| Posición vs BePro | 0.74 m* | **1.10 m** (p90 4.59 m) |
| Error declarado | 3.3 m* | 3.54 m; real ≤ 2× declarado el 99% del tiempo |
| Mapa corr | 0.98* | **0.958** |

\*Tras bajar a 8 puntos por mitad el mínimo para el modelo por mitades. Antes daba 4.5 m de error y mapa 0.72. Precisión de los clics del usuario: unos 4 px de mediana.

---

## 6. Cámara en movimiento (videos sin posiciones de referencia)

| Video | Medida | Resultado |
|---|---|---|
| Euro 2020 (táctica, 1080p) | Jugadores detectados (YOLO → detector por manchas) | 0 de 22 → ~20 de 22 |
| Euro 2020 | Cobertura / confianza, 2 min automático | 89% → **96%** / 0.49 → 0.58 |
| Euro 2020 | Pedidos de ayuda en 5 min (asistido) | 36 → **~10** |
| Euro 2020 | Cajas tras filtrar con la cancha | 122 → 30 |
| Euro 2020 | Deriva de las líneas, 5 min | mediana **0.32 m**, 74% < 0.5 m, 3% > 2 m |
| Mundial Fem. 2019 (sombra) | Deriva de las líneas, 5 min | 3.28 m → **0.08 m**, 81% < 0.5 m, 6% > 2 m |
| Mundial Fem. 2019 | Seguimiento 2 min, automático | cobertura 95%, confianza 15%, "Calidad baja" |
| Calibración Euro / Mundial | LOO | 0.26 m (17 puntos) / 0.49 m (11 puntos) |

Cámara fija vs. móvil: el ruido de las cámaras fijas llega a 1.9 px; un paneo de TV, a 32 px. El umbral para pasar a "móvil" es 3 px.

---

## 7. Predicción del movimiento

| Horizonte | Error de la predicción | Acierto < 1 m | Sin predecir |
|---|---|---|---|
| 0.2 s | 0.07 – 0.15 m | 100% | 91 – 98% |
| 1 s | 0.5 – 1.0 m | 50 – 77% | 24 – 29% |
| 2 s | 1.4 – 2.6 m | 12 – 34% | 6 – 7% |

---

## 8. ¿Por qué falla el modo automático?

Sobre 18 111 muestras equivocadas (5 partidos × 8 jugadores):

| Sobre quién quedó | Total | 132831 | 117092 | 118575 | 132877 | 128058 |
|---|---|---|---|---|---|---|
| Compañero de equipo | **76%** | 91% | 46% | 89% | 94% | 97% |
| Rival | 14% | 8% | 29% | 5% | 5% | 2% |
| Nadie cerca | 10% | 1% | 24% | 6% | 1% | 1% |

Origen de 87 cambios de jugador: 64% al retomar tras perderlo, 18% por un jugador que el detector no veía.

---

## 9. Experimentos descartados (no adoptados por la regla de no empeorar)

| Experimento | Efecto en validación (automático) | Decisión |
|---|---|---|
| Ajuste de umbrales (`U_APARIENCIA` 0.65 + `P_RECONOCE` 0.7) | 132877 0.63 → 0.55; 118575 0.70 → 0.54; 128058 0.99 → 0.89 | descartado |
| Regla "candidato aislado" | 132877 0.63 → 0.60; 118575 0.70 → 0.62 | descartado |
| Galería de recortes | 118575 0.70 → 0.64 (5.0 → 7.1 m) | descartado |
| "Mirar adelante" al retomar | 132831 +0.07, pero 117092, 118575 y 132877 empeoran | descartado |
| Re-id con datos nocturnos (`reid_N.pt`) | 117092 0.29 → 0.70, pero empeora mapas de día | opcional, no por defecto |
| Re-id con aumento fotométrico | noche +6 pts, día −1 a −3 | descartado |
| Re-id modelo C | empeora en 128058 | descartado |
| "Confianza recuperable" | 43% de errores sin aviso | desactivado |
| Movimiento de cámara solo con césped | empeora Euro y Mundial (Mundial 5.87 m) | descartado |
| Zoom ante la duda | solo cubre 18% de los cambios | no implementado |
| Detección del balón | 3–5 px desde la cámara alta | trabajo futuro |

---

## 10. Rendimiento

| Medida | Resultado |
|---|---|
| Saltar al minuto 40 del video | ~1 min → 0.1 – 0.4 s |
| App de punta a punta, 1 min de video, automático | 83 s de proceso |

---

## 11. Datos verificados para el informe (2026-11-29)

Medidos de nuevo sobre los archivos del proyecto, no copiados del README.

| Dato | Resultado | Cómo se verificó |
|---|---|---|
| Versión de YOLO | **YOLOv8s** (`yolov8s.pt`), preentrenado en COCO, sin reentrenar. No hay pesos de YOLO11 en el proyecto | Archivos `.pt` y valor por defecto en `mapa_calor.py`, `validar_varios.py`, `evaluar_pipeline.py` |
| Cuadros procesados | **5 por segundo**: los videos van a 25 fps y se procesa 1 de cada 5 (`cada=5`). En 5 min (7500 cuadros) son **1500 muestras** por jugador | `pipeline.py` (`cada: int = 5`) y fps leído de los 5 videos (25.000) |
| Desfase del recorte | El clip recortado (`antiguo/clip_5min.mp4`) tiene **7526 cuadros** en vez de 7500: 26 cuadros de más ≈ **1.0 s** a 25 fps. El recorte exacto (`clip_exacto.mp4`) tiene 7500. Por eso se trabaja sobre el video original | Conteo de cuadros con OpenCV y ffprobe. No se pudo reconstruir en qué punto empieza el desfase: la cámara es fija y los cuadros vecinos son casi iguales |
| Minutos de entrenamiento de la re-ID | Cuadros 7501–45317 de 128058 = **minutos 5:00 a 30:13**. La validación usa los cuadros 1–7500 (minutos 0–5) | 25 fps |
| Cuantización de BePro | Las posiciones están en una cuadrícula de **1.05 × 0.68 m** (paso mínimo medido en `tracks_5min.csv`). Error mínimo por cuantización: 0.36 m RMS (√(1.05² + 0.68²) / √12) | Valores únicos de `px`, `py` |
| El detector ve al jugador | **98–99%** de las veces en los cuatro partidos analizados | `README_SISTEMA.md`, diagnóstico del ajuste de umbrales |
| Correlación del mapa | Ver tabla 2.2 (ahora completa en los 5 partidos) | `resumen.json` de cada corrida |

### 11.1 Distancia recorrida frente a BePro (medida nueva)

Para cada jugador se calculó la distancia con las posiciones del sistema y con las de BePro, en los mismos cuadros (solo los válidos del sistema) y con el mismo suavizado gaussiano. Los tramos con más de 1 s sin datos se cortan. Son 5 partidos × 8 jugadores × 2 modos.

| Modo | Ventana de suavizado | Error mediano | Error absoluto medio | p90 del error absoluto |
|---|---|---|---|---|
| Asistido | 1 s | +4.3% | 7.4% | 15.3% |
| **Asistido** | **2 s** | **+1.5%** | **5.2%** | **10.3%** |
| Asistido | 4 s | 0.0% | 4.6% | 9.3% |
| Automático | 2 s | −4.5% | 11.3% | 20.5% |

Asistido, ventana de 2 s, por partido (error absoluto medio): 128058 5.2%, 132877 5.4%, 118575 5.7%, 117092 5.1%, 132831 4.4%. El peor caso es el arquero 6 de 128058 (−20%), el mismo arquero cuya caja BePro está corrida (§3.3). En automático, de noche (117092), el error sube al 27.6%.

**Ojo:**
- La distancia depende de la ventana de suavizado. Con 1 s el sistema sobreestima (+4%), por el ruido de la posición; desde 2 s el sesgo desaparece.
- Se compara solo donde el sistema tiene posición. No incluye lo que se pierde en los huecos.
- **Desde 2026-11-29 el programa la muestra**: es la primera cifra de la lámina ("recorridos mientras se lo localizó, ±10% en validación") y aparece como `distancia_m` en `reporte.json`. Usa suavizado de 2 s y corta los tramos con huecos de más de 1.5 s (`pipeline.distancia_m`). Con esa misma regla, frente a BePro en los mismos cuadros: asistido +1.3% de mediana, 5.0% de error absoluto medio y p90 9.5%; automático −4.1%, 11.1% y p90 20.6%. En los videos sintéticos: 114 m frente a 115 m reales (cámara fija) y 106 m frente a 105 m (cámara móvil).

Datos por jugador: `salidas/distancia_vs_bepro.csv`.

---

## 12. Dónde están los datos de origen

| Qué | Carpeta |
|---|---|
| Corridas de validación (una subcarpeta por corrida, con `auto_t*` / `asis_t*` por jugador, y un `.log` con el resumen) | `salidas/val_varios/` |
| Configuración actual, partidos 118575, 132877 y 128058 | `salidas/val_varios/b0_*` |
| Configuración actual, partidos 132831 y 117092 | `salidas/val_varios/sb_132831`, `sb_117092` (las primeras corridas son `p132831_reid`, `p117092_reid`) |
| Distancia recorrida vs BePro | `salidas/distancia_vs_bepro.csv` |
| Experimento "mirar adelante" (descartado) | `salidas/val_varios/fut_*` |
| Ajuste de umbrales (descartado) | `salidas/val_varios/ajuste_*`, `salidas/ajuste/` |
| Validación v2 de un partido | `salidas/validacion_v2_asistida/`, `salidas/validacion_v2_auto/` |
| Prueba con usuario real (jugador de campo) | `salidas/prueba_campo/` |
| Euro 2020 | `salidas/tv/` |
| Mundial Femenino 2019 | `salidas/wwc/` |
| Capturas de la app | `salidas/app/` |
| Cifras declaradas por el sistema | `modelos/validacion_*.json` |
| Detalle de cada medición | `README_SISTEMA.md` |
