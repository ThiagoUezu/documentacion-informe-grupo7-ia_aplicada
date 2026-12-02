"""ENTRENAMIENTO 1 - Ajuste fino del detector de jugadores (YOLO) con pseudo-etiquetas.

El YOLO preentrenado (COCO) encuentra ~17-18 de 22 jugadores en el panorama (ver
03_prueba_deteccion.py): falla con jugadores lejanos de ~25 px. Aqui se construye un
dataset propio y se re-entrena:

  maestro (YOLO generico, umbral bajo) --> cajas candidatas
     + referencia (si existe, p. ej. SoccerTrack):
         - candidata que coincide con un jugador real     -> etiqueta confirmada
         - jugador real que el maestro NO detecto         -> caja de la referencia,
           corregida con el desplazamiento medio aprendido (las cajas del JSON no
           estan centradas en el cuerpo)
         - candidata segura (conf >= 0.5) dentro del campo -> etiqueta (arbitros, etc.)
     sin referencia (cualquier video): auto-entrenamiento con candidatas conf >= 0.5

Para no contaminar la validacion (evaluar_pipeline.py usa los frames 1-7500), entrena con
OTROS frames: extrae un CSV de mas adelante con 01_extraer_datos.py y usa --desde.

Uso:
  # solo construir el dataset (rapido, sin entrenar)
  python entrenar_detector.py --video 128058_panorama_2nd_half.mp4 --csv tracks_entreno.csv \
      --desde 7501 --hasta 30000 --solo-dataset
  # construir y entrenar (medido en una RTX 3050 de 4 GB: ~1 it/s con batch 4 a 1280 px;
  # con --cada 150 son ~1 600 mosaicos -> ~7 min por epoca -> ~3-4 h con 30 epocas)
  python entrenar_detector.py --video ... --csv tracks_entreno.csv --desde 7501 --epocas 30

Antes, cierra otras apps que usen la GPU (el entrenamiento ocupa ~3.6 de 4 GB). Si se queda
sin memoria, reintenta solo con batch 2.

Resultado: modelos/detector_futbol.pt (mapa_calor.py lo usa automaticamente si existe).
"""
import argparse
import shutil
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from heatmap_ia.video import Video
from heatmap_ia.deteccion import DetectorYOLO, posiciones_mosaicos, pies


def offset_medio(pares):
    """Desplazamiento mediano (dx1, dy1, dx2, dy2) caja_maestro - caja_referencia."""
    if not pares:
        return np.zeros(4)
    return np.median(np.array(pares), axis=0)


def fusionadas(boxes, G, margen=5):
    """Indices de cajas del maestro que contienen los pies de 2+ jugadores de referencia
    (una sola caja para dos jugadores juntos: no sirve como etiqueta)."""
    if not len(boxes) or not len(G):
        return set()
    P = pies(G)
    dentro = ((P[None, :, 0] >= boxes[:, None, 0]) & (P[None, :, 0] <= boxes[:, None, 2]) &
              (P[None, :, 1] >= boxes[:, None, 1]) & (P[None, :, 1] <= boxes[:, None, 3] + margen))
    return set(np.nonzero(dentro.sum(1) >= 2)[0].tolist())


def etiquetar(boxes, scores, gt, umbral_px=40, conf_segura=0.5):
    """Devuelve (cajas_etiqueta, pares_para_offset, n_confirmadas, faltantes_gt).
    Las cajas del maestro que abarcan a dos jugadores se descartan: esos jugadores se
    etiquetan con su caja de referencia corregida (van a 'faltantes')."""
    etiquetas, pares = [], []
    usados, cubiertos = set(), set()     # indices de deteccion / de referencia emparejados
    faltan = []
    if gt is not None and len(gt):
        G = np.c_[gt.bx, gt.by, gt.bx + gt.bw, gt.by + gt.bh].astype(float)
        if len(boxes):
            malas = fusionadas(boxes, G)
            usados |= malas
            D = np.linalg.norm(pies(G)[:, None] - pies(boxes)[None], axis=2)
            # pares imposibles (lejos o caja fusionada) con el MISMO costo alto: asi el emparejamiento
            # maximiza los pares validos y no sacrifica uno correcto por "ahorrar" en pares lejanos
            D[(D >= umbral_px)] = 1e6
            D[:, list(malas)] = 1e6
            for a, b in zip(*linear_sum_assignment(D)):
                if D[a, b] < umbral_px:
                    etiquetas.append(boxes[b])
                    pares.append(boxes[b] - G[a])
                    usados.add(b)
                    cubiertos.add(a)
        faltan = [G[a] for a in range(len(G)) if a not in cubiertos]
    n_conf = len(etiquetas)
    for b in range(len(boxes)):
        if b not in usados and scores[b] >= conf_segura:
            etiquetas.append(boxes[b])
    return etiquetas, pares, n_conf, faltan


def guardar_mosaicos(img, cajas, roi, carpeta, nombre, tile=1280, solape=0.25, min_visible=0.3):
    """Corta la banda del campo en mosaicos (como en la inferencia) y escribe imagen + etiquetas YOLO.
    Una persona cortada por el borde se etiqueta si se ve al menos `min_visible` de su ancho
    (si no se etiqueta, el modelo aprenderia que una persona visible es 'fondo')."""
    y0, y1 = roi
    banda = img[y0:y1]
    H, W = banda.shape[:2]
    cajas = np.asarray(cajas, float).reshape(-1, 4).copy()
    cajas[:, [1, 3]] = np.clip(cajas[:, [1, 3]] - y0, 0, H)     # nunca fuera de la imagen
    cajas = cajas[(cajas[:, 3] - cajas[:, 1]) >= 4]
    for x0 in posiciones_mosaicos(W, tile, int(tile * (1 - solape))):
        t = banda[:, x0:x0 + tile]
        lineas = []
        for x1, yy1, x2, yy2 in cajas:
            cx1, cx2 = max(x1, x0), min(x2, x0 + tile)
            if cx2 - cx1 < min_visible * (x2 - x1):      # casi toda la caja queda fuera
                continue
            cx, cy = ((cx1 + cx2) / 2 - x0) / tile, ((yy1 + yy2) / 2) / H
            lineas.append(f"0 {cx:.6f} {cy:.6f} {(cx2 - cx1) / tile:.6f} {(yy2 - yy1) / H:.6f}")
        cv2.imwrite(str(carpeta / "images" / f"{nombre}_{x0}.jpg"), t, [cv2.IMWRITE_JPEG_QUALITY, 92])
        (carpeta / "labels" / f"{nombre}_{x0}.txt").write_text("\n".join(lineas))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--csv", default=None, help="referencia (opcional): CSV de 01_extraer_datos.py")
    ap.add_argument("--desde", type=int, default=1)
    ap.add_argument("--hasta", type=int, default=None)
    ap.add_argument("--cada", type=int, default=150, help="1 frame de cada N (frames seguidos son casi iguales)")
    ap.add_argument("--maestro", default="yolov8s.pt")
    ap.add_argument("--roi", default=None, help="y0,y1 de la banda del campo (por defecto: de la referencia)")
    ap.add_argument("--dataset", default="datos/detector")
    ap.add_argument("--solo-dataset", action="store_true")
    ap.add_argument("--epocas", type=int, default=30)
    ap.add_argument("--batch", type=int, default=4, help="4 cabe en 4 GB; si falta memoria se reintenta con 2")
    ap.add_argument("--workers", type=int, default=2, help="procesos de carga (en Windows mas no es mas rapido)")
    ap.add_argument("--imgsz", type=int, default=1280)
    a = ap.parse_args()

    vid = Video(a.video)
    ref = None
    if a.csv:
        ref = pd.read_csv(a.csv).dropna(subset=["bx", "by", "bw", "bh"])
        ref = ref[(ref.frame >= a.desde) & ((a.hasta is None) | (ref.frame <= (a.hasta or 10 ** 9)))]
        if ref.empty:
            raise SystemExit("la referencia no tiene frames en el rango pedido")
    if a.roi:
        roi = tuple(int(v) for v in a.roi.split(","))
    elif ref is not None:
        pv = ref.by + ref.bh
        roi = (max(0, int(pv.min() - 100)), min(vid.alto, int(pv.max() + 40)))
    else:
        roi = (0, vid.alto)
    hasta = a.hasta or (int(ref.frame.max()) if ref is not None else vid.n)
    frames = list(range(a.desde, hasta + 1, a.cada))
    corte = frames[int(len(frames) * 0.8)]          # ultimo 20% (en el tiempo) = validacion
    ds = Path(a.dataset)
    if ds.exists():
        shutil.rmtree(ds)
    for parte in ("train", "val"):
        (ds / parte / "images").mkdir(parents=True)
        (ds / parte / "labels").mkdir(parents=True)

    maestro = DetectorYOLO(a.maestro, conf=0.1, roi=roi)
    pares, pendientes, stats = [], [], dict(confirmadas=0, recuperadas=0, extra=0, frames=0)
    print(f"Etiquetando {len(frames)} frames ({a.desde}..{hasta}, 1 de cada {a.cada}), banda y={roi}")
    for fr, img in vid.frames(a.desde, hasta, a.cada):
        boxes, scores = maestro.detectar(img)
        gt = ref[ref.frame == fr] if ref is not None else None
        et, pr, n_conf, faltan = etiquetar(boxes, scores, gt)
        pares += pr
        stats["confirmadas"] += n_conf
        stats["extra"] += len(et) - n_conf
        stats["frames"] += 1
        pendientes.append((fr, img, et, faltan))
        if len(pendientes) >= 50 or fr + a.cada > hasta:   # escribir por lotes (memoria)
            off = offset_medio(pares)
            for f2, im2, et2, falt2 in pendientes:
                recup = [g + off for g in falt2]
                stats["recuperadas"] += len(recup)
                parte = "train" if f2 < corte else "val"
                guardar_mosaicos(im2, et2 + recup, roi, ds / parte, f"f{f2:07d}")
            pendientes = []
    off = offset_medio(pares)
    n_img = sum(1 for _ in (ds / "train" / "images").glob("*.jpg"))
    print(f"Mosaicos de entrenamiento: {n_img} -> ~{n_img / max(a.batch, 1) / 60:.0f} min por epoca "
          f"en una RTX 3050 (1 it/s medido); {a.epocas} epocas ~{n_img / max(a.batch, 1) / 3600 * a.epocas * 1.1:.1f} h")
    print(f"Etiquetas: {stats['confirmadas']} confirmadas por la referencia, {stats['recuperadas']} "
          f"jugadores que el maestro no vio (caja corregida con desplazamiento {np.round(off, 1)} px), "
          f"{stats['extra']} detecciones seguras extra (arbitros, etc.)")
    yaml = ds / "data.yaml"
    yaml.write_text(f"path: {ds.resolve().as_posix()}\ntrain: train/images\nval: val/images\n"
                    f"names:\n  0: persona\n", encoding="utf-8")
    print(f"Dataset listo: {yaml}")
    if a.solo_dataset:
        return

    from ultralytics import YOLO
    import torch
    import json

    def entrenar(batch):
        return YOLO(a.maestro).train(data=str(yaml), epochs=a.epocas, imgsz=a.imgsz, batch=batch,
                                     device=0 if torch.cuda.is_available() else "cpu",
                                     project="runs_entreno", name="detector", exist_ok=True,
                                     patience=8, mosaic=0.5, fliplr=0.5, single_cls=True,
                                     workers=a.workers)
    try:
        r = entrenar(a.batch)
    except torch.cuda.OutOfMemoryError:
        if a.batch <= 2:
            raise
        print("[AVISO] sin memoria de GPU con batch", a.batch, "-> reintento con batch 2")
        torch.cuda.empty_cache()
        r = entrenar(2)
    mejor = Path(r.save_dir) / "weights" / "best.pt"
    Path("modelos").mkdir(exist_ok=True)
    shutil.copy(mejor, "modelos/detector_futbol.pt")
    # de donde salio el modelo: mapa_calor.py y evaluar_pipeline.py lo usan para no mezclar
    # un error validado con otro detector
    Path("modelos/detector_futbol.json").write_text(json.dumps(dict(
        maestro=a.maestro, video=a.video, referencia=a.csv, frames=[a.desde, hasta], cada=a.cada,
        epocas=a.epocas, mosaicos_entreno=n_img,
        aviso="entrenado con frames de ESTE partido/camara: su validacion mide este estadio, "
              "no cualquier video"), indent=2), encoding="utf-8")
    print("Modelo guardado en modelos/detector_futbol.pt. Vuelve a correr 03_prueba_deteccion.py "
          "--modelo modelos/detector_futbol.pt y evaluar_pipeline.py --detector modelos/detector_futbol.pt "
          "para medir la mejora.")


if __name__ == "__main__":
    main()
