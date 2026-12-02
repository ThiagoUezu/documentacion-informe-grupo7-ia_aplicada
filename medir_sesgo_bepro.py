"""Sesgo de la REFERENCIA (BePro): ¿cuanto se separa el punto que BePro da como "pies" de los
pies que se ven en la imagen?

Para cada jugador-frame (1 de cada 25, mismos frames que procesa el seguidor) se empareja la caja
de BePro con la deteccion de YOLO (cache de validar_varios.py) y se proyectan a metros con la
camara fisica: (a) el punto de BePro (centro-abajo de su caja) y (b) el centro-abajo de la caja
detectada. Su distancia es la parte del "error" que viene de la referencia y no del sistema
(si la deteccion esta bien ajustada a la persona: se revisa en las imagenes de muestra).

Uso: python medir_sesgo_bepro.py   (requiere haber corrido validar_varios.py en cada partido)
"""
import hashlib
import pickle
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from heatmap_ia.calibracion import cargar_calibracion

RAIZ = Path(__file__).resolve().parent
PARTIDOS = [  # nombre, video, csv de validacion, carpeta de camara
    ("128058", "128058_panorama_2nd_half.mp4", "tracks_5min.csv", "118575"),
    ("132877", "Grabación N-132877/132877_panorama_1st_half.mp4", "Grabación N-132877/tracks_132877_val.csv", "Grabación N-132877"),
    ("118575", "118575/118575_panorama_1st_half.mp4", "118575/tracks_118575_val.csv", "118575"),
]


def medir(video, csv, camara, cada=25, max_px=50.0):
    """Filas (frame, track, rol, v_px, dx_px, dy_px, d_m) por jugador-frame emparejado."""
    memo = pickle.loads((RAIZ / "salidas/cache_det" / f"{Path(video).stem}_yolov8s.pkl").read_bytes())  # cache propia
    ref = pd.read_csv(RAIZ / csv)
    ref = ref[ref.role.isin(["player", "goalkeeper"])]
    cap = cv2.VideoCapture(str(RAIZ / video))
    cal, _ = cargar_calibracion(RAIZ / camara, int(cap.get(3)), int(cap.get(4)))
    filas = []
    for fr in range(1, int(ref.frame.max()) + 1):
        if fr % cada != 1:
            cap.grab()
            continue
        ok, img = cap.read()
        k = hashlib.md5(np.ascontiguousarray(img[::8, ::8]).tobytes()).hexdigest()
        if not ok or k not in memo:
            continue
        b = memo[k][0]
        g = ref[ref.frame == fr]
        if not len(b) or not len(g):
            continue
        Pb = np.c_[g.bx + g.bw / 2, g.by + g.bh]
        Pd = np.c_[(b[:, 0] + b[:, 2]) / 2, b[:, 3]]
        D = np.linalg.norm(Pb[:, None] - Pd[None], axis=2)
        i, j = linear_sum_assignment(np.where(D < max_px, D, 1e6))
        i, j = i[D[i, j] < max_px], j[D[i, j] < max_px]
        dm = np.linalg.norm(cal.a_metros(Pd[j]) - cal.a_metros(Pb[i]), axis=1)
        for a, c, m in zip(i, j, dm):
            filas.append((fr, int(g.track_id.iloc[a]), g.role.iloc[a], Pb[a, 1], *(Pd[c] - Pb[a]), m))
    return pd.DataFrame(filas, columns=["frame", "track", "rol", "v_px", "dx_px", "dy_px", "d_m"])


def error_vs_pies(video, csv, camara, carpeta, max_px=50.0):
    """Error del SISTEMA (posicion suavizada, muestras con identidad correcta) medido contra los
    pies VISIBLES del jugador (caja detectada emparejada con la de BePro) y contra BePro."""
    memo = pickle.loads((RAIZ / "salidas/cache_det" / f"{Path(video).stem}_yolov8s.pkl").read_bytes())
    ref = pd.read_csv(RAIZ / csv).set_index(["frame", "track_id"])
    cap = cv2.VideoCapture(str(RAIZ / video))
    cal, _ = cargar_calibracion(RAIZ / camara, int(cap.get(3)), int(cap.get(4)))
    tr = {int(d.name.split("_t")[1]): pd.read_csv(d / "trayectoria.csv").set_index("frame")
          for d in Path(carpeta).glob("asistido_t*") if d.is_dir()}
    e_pies, e_bepro = [], []
    for fr in range(1, int(max(t.index.max() for t in tr.values())) + 1):
        if not any(fr in t.index for t in tr.values()):
            cap.grab()
            continue
        ok, img = cap.read()
        k = hashlib.md5(np.ascontiguousarray(img[::8, ::8]).tobytes()).hexdigest()
        if not ok or k not in memo or not len(memo[k][0]):
            continue
        b = memo[k][0]
        Pd = np.c_[(b[:, 0] + b[:, 2]) / 2, b[:, 3]]
        for t, T in tr.items():
            if fr not in T.index or (fr, t) not in ref.index:
                continue
            s, g = T.loc[fr], ref.loc[(fr, t)]
            pb = np.array([g.bx + g.bw / 2, g.by + g.bh])
            if not (s.valida and np.isfinite(s.u)) or np.hypot(s.u - pb[0], s.v - pb[1]) >= max_px:
                continue                                    # solo identidad correcta
            d = np.linalg.norm(Pd - pb, axis=1)
            if d.min() >= max_px:
                continue
            pie = cal.a_metros(Pd[d.argmin()][None])[0]
            e_pies.append(np.hypot(s.x_suave - pie[0], s.y_suave - pie[1]))
            e_bepro.append(np.hypot(s.x_suave - g.px, s.y_suave - g.py))
    return np.array(e_pies), np.array(e_bepro)


if __name__ == "__main__":
    for nombre, video, csv, camara in PARTIDOS:
        d = medir(video, csv, camara)
        lejos = d.v_px < d.v_px.median()
        print(f"{nombre}: {len(d)} pares | pies detectados - punto BePro: dy mediana {d.dy_px.median():+.1f} px, "
              f"dx {d.dx_px.median():+.1f} px | en metros mediana {d.d_m.median():.2f}, p90 {d.d_m.quantile(.9):.2f} | "
              f"lejos de la camara {d.d_m[lejos].median():.2f} m, cerca {d.d_m[~lejos].median():.2f} m | "
              f"arqueros {d.d_m[d.rol == 'goalkeeper'].median():.2f} m")
    print("\nError del sistema (modo asistido, identidad correcta):")
    for (nombre, video, csv, camara), carpeta in zip(PARTIDOS, ["cam118575_128058", "revision_132877", "p118575_reid"]):
        ep, eb = error_vs_pies(video, csv, camara, RAIZ / "salidas/val_varios" / carpeta)
        print(f"{nombre}: contra BePro mediana {np.median(eb):.2f} m (p90 {np.percentile(eb, 90):.2f}) | "
              f"contra pies visibles mediana {np.median(ep):.2f} m (p90 {np.percentile(ep, 90):.2f}) | n={len(ep)}")
