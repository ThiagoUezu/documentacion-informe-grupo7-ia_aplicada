"""Corrige las CAJAS de la referencia BePro cuando su camara esta mal (117092: las cajas de los
jugadores cercanos quedan hasta ~80 px fuera de la persona; sus posiciones en metros si sirven).

En los frames con detecciones en cache, cada jugador de BePro se empareja (Hungaro) con una
deteccion, en METROS (calibracion por puntos; 117092) o en PIXELES (`--costo px`, tolerancia en
alturas de caja; 132831, donde la calibracion tiene 3.4 m de error y en el centro hay jugadores
mas cerca que eso). Se descartan los emparejamientos que se apartan de la mediana movil del
desplazamiento de ese jugador (cambia suave: lo causa el error de la camara de BePro); el desplazamiento caja BePro ->
caja detectada se interpola en el tiempo por jugador y se aplica a TODAS sus filas. Las
posiciones (px, py) no se tocan. Filas sin emparejamientos cercanos en el tiempo -> caja vacia
(evaluar_pipeline.py no las cuenta para la identidad).

Uso: python corregir_cajas_bepro.py --video V --csv REF --landmarks PUNTOS.csv --salida REF_corr.csv
"""
import argparse
import hashlib
import pickle
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from heatmap_ia.calibracion import cargar_calibracion

ap_ = argparse.ArgumentParser()
ap_.add_argument("--video", required=True)
ap_.add_argument("--csv", required=True)
ap_.add_argument("--landmarks", required=True)
ap_.add_argument("--salida", required=True)
ap_.add_argument("--max-m", type=float, default=4.0, help="emparejamiento maximo en metros")
ap_.add_argument("--costo", choices=["m", "px"], default="m")
ap_.add_argument("--max-alturas", type=float, default=2.5, help="con --costo px: maximo en alturas de caja")
ap_.add_argument("--max-hueco", type=int, default=125, help="frames maximos para interpolar (5 s)")
ap_.add_argument("--detectar-cada", type=int, default=0,
                 help="detectar con YOLO 1 de cada N frames que no esten en la cache (0 = solo cache)")
a = ap_.parse_args()

ref = pd.read_csv(a.csv)
cap = cv2.VideoCapture(a.video)
ruta_cache = Path("salidas/cache_det") / f"{Path(a.video).stem}_yolov8s.pkl"
det = None
if a.detectar_cada:
    from heatmap_ia.deteccion import DetectorYOLO
    from evaluar_pipeline import DetectorConCache
    pv = ref.by + ref.bh   # las cajas BePro pueden estar corridas: banda ancha
    det = DetectorConCache(DetectorYOLO("yolov8s.pt", conf=0.2, roi=(max(0, int(pv.min() - 200)),
                                                                  min(int(cap.get(4)), int(pv.max() + 200)))), ruta_cache)
memo = det.memo if det else pickle.loads(ruta_cache.read_bytes())  # cache propia
cal, _ = cargar_calibracion(a.landmarks, int(cap.get(3)), int(cap.get(4)))
off = []   # (frame, track, du1, dv1, du2, dv2): esquinas detectadas - esquinas BePro
for fr in range(1, int(ref.frame.max()) + 1):
    ok, img = cap.read()
    if not ok:
        break
    k = hashlib.md5(np.ascontiguousarray(img[::8, ::8]).tobytes()).hexdigest()
    if k not in memo and det and fr % a.detectar_cada == 1:
        det.detectar(img)
    if k not in memo or not len(memo[k][0]):
        continue
    b, g = memo[k][0], ref[ref.frame == fr]
    Pd = np.c_[(b[:, 0] + b[:, 2]) / 2, b[:, 3]]
    if a.costo == "m":
        D, tope = np.linalg.norm(g[["px", "py"]].to_numpy()[:, None] - cal.a_metros(Pd)[None], axis=2), a.max_m
    else:
        Pb = np.c_[g.bx + g.bw / 2, g.by + g.bh]
        D, tope = np.linalg.norm(Pb[:, None] - Pd[None], axis=2) / g.bh.to_numpy()[:, None], a.max_alturas
    i, j = linear_sum_assignment(np.minimum(D, 99))
    for ii, jj in zip(i, j):
        if D[ii, jj] < tope:
            r = g.iloc[ii]
            off.append((fr, r.track_id, *(b[jj] - [r.bx, r.by, r.bx + r.bw, r.by + r.bh])))
if det:
    det.guardar()
off = pd.DataFrame(off, columns=["frame", "track_id", "d1", "d2", "d3", "d4"])
print(f"emparejados {len(off)} jugador-frames en {off.frame.nunique()} frames con detecciones")

partes = []
for t, g in ref.groupby("track_id"):
    o = off[off.track_id == t].set_index("frame").sort_index()
    pie = np.c_[(o.d1 + o.d3) / 2, o.d4]   # desplazamiento del punto de los pies
    med = pd.DataFrame(pie).rolling(9, center=True, min_periods=3).median().to_numpy()
    o = o[np.linalg.norm(pie - med, axis=1) <= 0.5 * g.bh.median()]   # salto a otra persona
    g = g.copy()
    if len(o) < 2:
        g[["bx", "by", "bw", "bh"]] = np.nan
        partes.append(g)
        continue
    d = np.stack([np.interp(g.frame, o.index, o[c]) for c in ("d1", "d2", "d3", "d4")], 1)
    hueco = np.abs(g.frame.to_numpy()[:, None] - o.index.to_numpy()[None]).min(1)
    x1, y1 = g.bx + d[:, 0], g.by + d[:, 1]
    x2, y2 = g.bx + g.bw + d[:, 2], g.by + g.bh + d[:, 3]
    g["bx"], g["by"], g["bw"], g["bh"] = x1, y1, x2 - x1, y2 - y1
    g.loc[hueco > a.max_hueco, ["bx", "by", "bw", "bh"]] = np.nan
    partes.append(g)
out = pd.concat(partes).sort_values(["frame", "track_id"])
out.to_csv(a.salida, index=False)
print(f"{a.salida}: {out.bx.notna().mean():.1%} de las filas con caja corregida")
