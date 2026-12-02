"""03 - Prueba de deteccion de jugadores en el panorama 4096x1080.

Compara 3 modos de inferencia con YOLO preentrenado (clase "persona"):
  banda_1920 : banda del campo completa reducida a 1920 px de ancho
  banda_4096 : banda a resolucion nativa (puede agotar la VRAM de 4 GB: se captura)
  mosaicos   : ventanas de 1280 px con solape, bordes de mosaico filtrados + NMS

Evaluacion: la referencia (JSON) es la posicion de los pies de los 22 jugadores.
Un jugador se considera encontrado si hay una deteccion cuyo punto de pies queda a
menos de `umbral` px. Las cajas del JSON no estan centradas en el cuerpo y las
posiciones tienen error de cuantizacion (~0.4 m), asi que el umbral es grueso y
NO se usa IoU. Arbitro y asistentes no estan en la referencia: cuentan como
"extra", no como error del modelo.

Uso:
    python 03_prueba_deteccion.py --video 128058_panorama_2nd_half.mp4 --csv tracks_5min.csv
"""
import argparse
import os
import time
import cv2
import numpy as np
import pandas as pd
import comun as c
from heatmap_ia.deteccion import nms


# ---------- utilidades puras (se pueden probar sin GPU) ----------

def roi_vertical(df, arriba=100, abajo=40, alto=1080):
    """Banda vertical del panorama donde estan los jugadores (descarta gradas y logo)."""
    pies_y = df.by + df.bh
    return max(0, int(pies_y.min() - arriba)), min(alto, int(pies_y.max() + abajo))


def posiciones_mosaicos(ancho, tile, stride):
    xs = list(range(0, max(ancho - tile, 0), stride))
    if not xs or xs[-1] + tile < ancho:
        xs.append(max(ancho - tile, 0))
    return xs


def detectar(predecir, img, roi, tile=None, stride=None, borde=3, imgsz_banda=1920):
    """predecir(imagen, imgsz) -> (boxes xyxy Nx4, scores N) en coordenadas de esa imagen.
    Devuelve cajas en coordenadas del panorama completo."""
    y0, y1 = roi
    banda = img[y0:y1]
    W = banda.shape[1]
    if tile is None:
        b, s = predecir(banda, imgsz_banda)
        b = np.asarray(b, float).reshape(-1, 4).copy()
        b[:, [1, 3]] += y0
        return b, np.asarray(s, float)
    B, S = [], []
    for x0 in posiciones_mosaicos(W, tile, stride):
        b, s = predecir(banda[:, x0:x0 + tile], tile)
        b = np.asarray(b, float).reshape(-1, 4)
        s = np.asarray(s, float)
        keep = np.ones(len(b), bool)
        if x0 > 0:                      # cortada por el borde izquierdo del mosaico
            keep &= b[:, 0] > borde
        if x0 + tile < W:               # cortada por el borde derecho del mosaico
            keep &= b[:, 2] < tile - borde
        b, s = b[keep].copy(), s[keep]
        b[:, [0, 2]] += x0
        b[:, [1, 3]] += y0
        B.append(b)
        S.append(s)
    B, S = np.vstack(B), np.concatenate(S)
    k = nms(B, S, 0.5)
    return B[k], S[k]


def pies(boxes):
    return np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]]


def evaluar(boxes, gt, umbral=50):
    """Asignacion hungara entre pies de referencia y de deteccion."""
    from scipy.optimize import linear_sum_assignment
    ref = np.c_[gt.bx + gt.bw / 2, gt.by + gt.bh]
    if len(boxes) == 0:
        return dict(encontrados=0, total=len(ref), err_mediano_px=np.nan, det_ok=np.array([], int))
    D = np.linalg.norm(ref[:, None] - pies(boxes)[None], axis=2)
    # pares lejanos con el MISMO costo alto: la asignacion maximiza los pares validos (si no,
    # puede sacrificar un par correcto para "ahorrar" distancia en pares que igual no cuentan)
    i, j = linear_sum_assignment(np.where(D < umbral, D, 1e6))
    ok = D[i, j] < umbral
    return dict(encontrados=int(ok.sum()), total=len(ref),
                err_mediano_px=float(np.median(D[i, j][ok])) if ok.any() else np.nan,
                det_ok=j[ok])


def casco_campo(df, margen=60):
    """Funcion dentro(punto)->bool: casco convexo de los pies de referencia (todos los
    frames) ensanchado `margen` px. Aproxima el campo para contar detecciones extra."""
    p = np.c_[df.bx + df.bw / 2, df.by + df.bh][::25].astype(np.float32)
    hull = cv2.convexHull(p)
    return lambda pt: cv2.pointPolygonTest(hull, (float(pt[0]), float(pt[1])), True) >= -margen


# ---------- ejecucion ----------

def guardar_frames(video, frames):
    pend = [f for f in frames if not os.path.exists(f"frame_{f}.png")]
    if not pend:
        return
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"No se pudo abrir {video}")
    for i in range(1, max(pend) + 1):
        if i in pend:
            ok, img = cap.read()
            if not ok:
                raise SystemExit(f"No se pudo leer el frame {i}")
            cv2.imwrite(f"frame_{i}.png", img)
        elif not cap.grab():
            raise SystemExit(f"El video termina antes del frame {i}")
    cap.release()


def main():
    import torch
    from ultralytics import YOLO

    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--csv", default="tracks_5min.csv")
    ap.add_argument("--frames", type=int, nargs="+", default=[1, 7000])
    ap.add_argument("--modelo", default="yolov8s.pt")
    ap.add_argument("--conf", type=float, default=0.2)
    ap.add_argument("--umbral", type=float, default=50)
    a = ap.parse_args()

    gpu = torch.cuda.is_available()
    dev = 0 if gpu else "cpu"
    print("Dispositivo:", torch.cuda.get_device_name(0) if gpu else "CPU (sin GPU: sera muy lento)")
    model = YOLO(a.modelo)
    tag = os.path.splitext(os.path.basename(a.modelo))[0]   # p. ej. "yolov8s": evita sobrescribir resultados

    def predecir(img, imgsz):
        r = model.predict(img, imgsz=imgsz, conf=a.conf, classes=[0], device=dev,
                          verbose=False)[0]
        return r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()

    df = pd.read_csv(a.csv)
    roi = roi_vertical(df)
    dentro = casco_campo(df)
    print(f"Banda vertical usada: y = {roi[0]}..{roi[1]} (de 1080)")
    guardar_frames(a.video, a.frames)

    modos = [("banda_1920", dict()), ("banda_4096", dict(imgsz_banda=4096)),
             ("mosaicos_1280", dict(tile=1280, stride=960))]
    detectar(predecir, cv2.imread(f"frame_{a.frames[0]}.png"), roi, tile=1280, stride=960)  # calentamiento

    filas = []
    for fr in a.frames:
        img = cv2.imread(f"frame_{fr}.png")
        gt = df[df.frame == fr].reset_index(drop=True)
        for nombre, kw in modos:
            try:
                if gpu:
                    torch.cuda.synchronize()
                t0 = time.time()
                boxes, sc = detectar(predecir, img, roi, **kw)
                if gpu:
                    torch.cuda.synchronize()
                seg = time.time() - t0
            except Exception as e:  # p. ej. sin memoria en banda_4096
                print(f"Frame {fr:>5} | {nombre:14s} | FALLO: {type(e).__name__}")
                if gpu:
                    torch.cuda.empty_cache()
                continue
            r = evaluar(boxes, gt, a.umbral)
            extra = sum(1 for k, b in enumerate(boxes)
                        if k not in r["det_ok"] and dentro(pies(boxes[k:k + 1])[0]))
            print(f"Frame {fr:>5} | {nombre:14s} | encontrados {r['encontrados']}/{r['total']} | "
                  f"extra en campo {extra} | detecciones {len(boxes)} | "
                  f"error mediano {r['err_mediano_px']:.1f} px | {seg:.2f} s")
            filas.append(dict(frame=fr, modo=nombre, **{k: v for k, v in r.items() if k != "det_ok"},
                              extra_en_campo=extra, detecciones=len(boxes), segundos=round(seg, 3)))
            vis = img.copy()
            for k, b in enumerate(boxes.astype(int)):
                col = (0, 255, 0) if k in r["det_ok"] else (0, 0, 255)
                cv2.rectangle(vis, tuple(b[:2]), tuple(b[2:]), col, 2)
            for p in np.c_[gt.bx + gt.bw / 2, gt.by + gt.bh].astype(int):
                cv2.circle(vis, tuple(p), 6, (255, 255, 0), 2)  # pies de referencia
            cv2.imwrite(f"det_{fr}_{nombre}_{tag}.png", cv2.resize(vis, (2048, 540)))
    pd.DataFrame(filas).assign(modelo=a.modelo).to_csv(f"resultados_deteccion_{tag}.csv", index=False)
    print(f"\nGuardado: resultados_deteccion_{tag}.csv y det_*_{tag}.png (verde=coincide, rojo=sin pareja, "
          "circulo cian=pies de referencia)")


if __name__ == "__main__":
    main()
