"""ENTRENAMIENTO 2 - Modelo de IA que detecta los puntos de la cancha (YOLO-pose).

Con este modelo el programa se calibra SOLO en cada frame (calibracion.DetectorCancha):
no hace falta marcar puntos a mano y funciona con camaras que se mueven (TV).

Datos: pares imagen + CSV de puntos marcados con 04_landmarks.py, en una carpeta:
    datos/cancha_anotada/partidoA_f1.png  +  partidoA_f1.csv
    datos/cancha_anotada/partidoB_f900.png + partidoB_f900.csv  ...
Cada imagen anotada se multiplica con AUMENTO SINTETICO: recortes con zoom y perspectiva
aleatoria (imitan una camara de TV que se mueve) + cambios de brillo/color. Los puntos se
transforman con la misma homografia, asi que las etiquetas son exactas.
Cuantos mas partidos/estadios distintos se anoten, mejor generaliza (la idea es que
aprenda "como se ve una cancha", no un estadio en particular).

Uso:
  python entrenar_cancha.py --anotadas datos/cancha_anotada --por-imagen 300 --solo-dataset
  python entrenar_cancha.py --anotadas datos/cancha_anotada --por-imagen 300 --epocas 80

Resultado: modelos/cancha_pose.pt  ->  python mapa_calor.py ... --modelo-cancha modelos/cancha_pose.pt
"""
import argparse
import shutil
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

from heatmap_ia import cancha

NOMBRES = cancha.NOMBRES
K = len(NOMBRES)
FLIP = [NOMBRES.index(n.replace("izq", "#").replace("der", "izq").replace("#", "der")) for n in NOMBRES]


def leer_anotacion(csv):
    df = pd.read_csv(csv).dropna(subset=["u", "v"])
    kp = np.full((K, 3), 0.0)
    for r in df.itertuples():
        if r.nombre in NOMBRES:
            kp[NOMBRES.index(r.nombre)] = (r.u, r.v, 2)
    return kp


def vista_aleatoria(img, kp, rng, salida=(1280, 720)):
    """Recorte con zoom + jitter de perspectiva -> imagen de salida y puntos transformados.
    El recorte mantiene la proporcion de la salida (16:9, +-10%): con un panorama muy ancho no
    se aplasta la imagen entera (no se pareceria a una camara de TV ni a lo que ve el modelo
    en la inferencia, que recorre el panorama con ventanas 16:9)."""
    H, W = img.shape[:2]
    asp = salida[0] / salida[1]
    for _ in range(20):
        h = rng.uniform(0.35, 1.0) * min(H, W / asp)
        w = min(W, h * asp * rng.uniform(0.9, 1.1))
        x0, y0 = rng.uniform(0, W - w), rng.uniform(0, H - h)
        src = np.float32([[x0, y0], [x0 + w, y0], [x0 + w, y0 + h], [x0, y0 + h]])
        src += rng.normal(0, 0.04, src.shape).astype(np.float32) * np.float32([w, h])
        dst = np.float32([[0, 0], [salida[0], 0], [salida[0], salida[1]], [0, salida[1]]])
        M = cv2.getPerspectiveTransform(src, dst)
        P = np.c_[kp[:, :2], np.ones(K)] @ M.T
        P = P[:, :2] / P[:, 2:3]
        vis = (kp[:, 2] > 0) & (P[:, 0] >= 0) & (P[:, 0] < salida[0]) & (P[:, 1] >= 0) & (P[:, 1] < salida[1])
        if vis.sum() >= 4:
            out = cv2.warpPerspective(img, M, salida, borderMode=cv2.BORDER_REFLECT)
            hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[..., 0] = (hsv[..., 0] + rng.uniform(-6, 6)) % 180
            hsv[..., 1:] *= rng.uniform(0.75, 1.25, 2)
            out = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
            k2 = np.c_[P, np.where(vis, 2, 0)]
            k2[~vis, :2] = 0
            return out, k2
    return None, None


def linea_yolo(kp, W, H):
    vis = kp[:, 2] > 0
    xs, ys = kp[vis, 0], kp[vis, 1]
    x1, x2 = max(xs.min() - 20, 0), min(xs.max() + 20, W)
    y1, y2 = max(ys.min() - 20, 0), min(ys.max() + 20, H)
    partes = [0, (x1 + x2) / 2 / W, (y1 + y2) / 2 / H, (x2 - x1) / W, (y2 - y1) / H]
    for u, v, s in kp:
        partes += [u / W, v / H, int(s)]
    return " ".join(f"{p:.6f}" if isinstance(p, float) else str(p) for p in partes)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--anotadas", required=True, help="carpeta con pares imagen.png + imagen.csv")
    ap.add_argument("--por-imagen", type=int, default=300, help="vistas sinteticas por imagen anotada")
    ap.add_argument("--dataset", default="datos/cancha_pose")
    ap.add_argument("--solo-dataset", action="store_true")
    ap.add_argument("--base", default="yolov8n-pose.pt", help="modelo pose preentrenado de partida")
    ap.add_argument("--epocas", type=int, default=80)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--semilla", type=int, default=0)
    a = ap.parse_args()

    pares = [(p, p.with_suffix(".csv")) for p in sorted(Path(a.anotadas).glob("*.png"))
             if p.with_suffix(".csv").exists()]
    if not pares:
        raise SystemExit(f"No hay pares imagen.png + imagen.csv en {a.anotadas}")
    # la misma imagen dos veces (p. ej. copias) haria que la "validacion" mida lo ya visto
    import hashlib
    vistos = {}
    for img_p, _ in pares:
        h = hashlib.md5(img_p.read_bytes()).hexdigest()
        if h in vistos:
            raise SystemExit(f"{img_p.name} y {vistos[h]} son la misma imagen: deja solo una")
        vistos[h] = img_p.name
    ds = Path(a.dataset)
    if ds.exists():
        shutil.rmtree(ds)
    rng = np.random.default_rng(a.semilla)
    n = {"train": 0, "val": 0}
    for k, (img_p, csv_p) in enumerate(pares):
        img, kp = cv2.imread(str(img_p)), leer_anotacion(csv_p)
        # si hay varias imagenes, la ultima va entera a validacion (mide generalizacion a otra vista);
        # con una sola, se separa el 20% de las vistas sinteticas
        for i in range(a.por_imagen):
            parte = "val" if (len(pares) > 1 and k == len(pares) - 1) or \
                             (len(pares) == 1 and i >= 0.8 * a.por_imagen) else "train"
            out, k2 = vista_aleatoria(img, kp, rng)
            if out is None:
                continue
            for sub in ("images", "labels"):
                (ds / parte / sub).mkdir(parents=True, exist_ok=True)
            nombre = f"{img_p.stem}_{i:04d}"
            cv2.imwrite(str(ds / parte / "images" / f"{nombre}.jpg"), out, [cv2.IMWRITE_JPEG_QUALITY, 90])
            (ds / parte / "labels" / f"{nombre}.txt").write_text(linea_yolo(k2, out.shape[1], out.shape[0]))
            n[parte] += 1
    yaml = ds / "data.yaml"
    yaml.write_text(f"path: {ds.resolve().as_posix()}\ntrain: train/images\nval: val/images\n"
                    f"kpt_shape: [{K}, 3]\nflip_idx: {FLIP}\nnames:\n  0: cancha\n", encoding="utf-8")
    print(f"{len(pares)} imagenes anotadas -> {n['train']} vistas de entrenamiento, {n['val']} de validacion")
    print(f"Dataset: {yaml}")
    if len(pares) < 5:
        print("[AVISO] con pocas imagenes anotadas el modelo solo aprendera ESE estadio. Anota frames de "
              "varios partidos/estadios para que generalice.")
    if a.solo_dataset:
        return

    from ultralytics import YOLO
    import os
    import torch
    if not Path(a.base).exists() and os.environ.get("YOLO_OFFLINE", "").lower() in ("1", "true"):
        raise SystemExit(f"Falta {a.base} y el modo sin conexion esta activo. Para permitir esta "
                         "descarga: $env:YOLO_OFFLINE = 'false' (PowerShell) y vuelve a correr.")
    r = YOLO(a.base).train(data=str(yaml), epochs=a.epocas, imgsz=1280, batch=a.batch,
                           device=0 if torch.cuda.is_available() else "cpu", project="runs_entreno",
                           name="cancha", exist_ok=True, patience=15, fliplr=0.5, mosaic=0.0, workers=2)
    Path("modelos").mkdir(exist_ok=True)
    shutil.copy(Path(r.save_dir) / "weights" / "best.pt", "modelos/cancha_pose.pt")
    print("Modelo guardado en modelos/cancha_pose.pt")


if __name__ == "__main__":
    main()
