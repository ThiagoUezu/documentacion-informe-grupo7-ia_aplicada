"""01 - Extrae del JSON de SoccerTrack v2 los frames 1..N a un CSV liviano y
verifica la alineacion con el video dibujando las cajas del JSON sobre frames reales.

Uso (no recorta ningun video; el frame n del JSON es el n-esimo frame del video):
    python 01_extraer_datos.py --json 128058_2nd.json --video 128058_panorama_2nd_half.mp4 \
        --frames 7500 --track 11

    # datos de ENTRENAMIENTO (frames que no usa la validacion), sin tocar tracks_5min.csv:
    python 01_extraer_datos.py --json 128058_2nd.json --video 128058_panorama_2nd_half.mp4 \
        --desde 7501 --frames 67750 --salida tracks_entreno.csv

Por seguridad no sobrescribe un CSV existente (usa --sobrescribir si es lo que quieres).

Si ya tienes tracks_5min.csv de una corrida anterior, no hace falta repetirlo.
Codigo escrito con ayuda de IA (uso permitido por la rubrica; declarar en el informe).
"""
import argparse
import cv2
import ijson
import numpy as np
import pandas as pd


def leer_info(ruta_json):
    with open(ruta_json, "rb") as f:
        return next(ijson.items(f, "info", use_float=True))


def extraer(ruta_json, n_frames, desde=1):
    filas = []
    with open(ruta_json, "rb") as f:
        try:
            _leer_anotaciones(f, n_frames, desde, filas)
        except ijson.JSONError as e:
            # p. ej. el 128058_2nd.json local tiene ~598 MB de bytes nulos (copia incompleta)
            ultimo = filas[-1]["frame"] if filas else None
            print(f"[AVISO] el JSON esta dañado (byte ~{f.tell():,}): {str(e).splitlines()[0]}. "
                  f"Se conservan las anotaciones leidas hasta el frame {ultimo}. "
                  "Si necesitas el resto, vuelve a descargar el archivo.")
    return pd.DataFrame(filas)


def _leer_anotaciones(f, n_frames, desde, filas):
    """Agrega a `filas` (en el lugar) las anotaciones de objetos del rango pedido."""
    if True:
        for ann in ijson.items(f, "annotations.item", use_float=True):
            if ann.get("supercategory") != "object":
                continue
            fr = int(str(ann["image_id"])[-6:])
            if fr > n_frames:
                break
            if fr < desde:
                continue
            a = ann.get("attributes") or {}
            bi = ann.get("bbox_image") or {}
            bp = ann.get("bbox_pitch") or {}
            filas.append(dict(
                frame=fr, track_id=ann["track_id"], role=a.get("role"),
                jersey=a.get("jersey"), team=a.get("team"),
                bx=bi.get("x"), by=bi.get("y"), bw=bi.get("w"), bh=bi.get("h"),
                px=bp.get("x_bottom_middle"), py=bp.get("y_bottom_middle")))


def validar(df, n_frames, desde=1):
    faltan = sorted(set(range(desde, n_frames + 1)) - set(df.frame))
    if faltan:
        print(f"[AVISO] faltan {len(faltan)} frames en el JSON (primero: {faltan[0]})")
    por_frame = df.groupby("frame").size()
    print("Objetos por frame:", por_frame.value_counts().to_dict())
    if df[["px", "py", "bx", "by"]].isna().any().any():
        print("[AVISO] hay valores vacios en posiciones o cajas")
    dup = df.duplicated(["frame", "track_id"]).sum()
    if dup:
        print(f"[AVISO] {dup} filas duplicadas (frame, track_id)")


def leer_frames(video, indices):
    """Lectura secuencial: exacta (no usa saltos por tiempo ni POS_FRAMES)."""
    indices = set(indices)
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"No se pudo abrir el video: {video}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = {}
    for i in range(1, max(indices) + 1):
        if i in indices:
            ok, img = cap.read()
            if not ok:
                raise SystemExit(f"No se pudo leer el frame {i}")
            out[i] = img
        elif not cap.grab():
            raise SystemExit(f"El video termina antes del frame {i}")
    cap.release()
    return out, total


def dibujar(img, d, track):
    for r in d.itertuples():
        col = (0, 0, 255) if r.track_id == track else \
              ((255, 128, 0) if r.team == "left" else (0, 200, 0))
        cv2.rectangle(img, (int(r.bx), int(r.by)),
                      (int(r.bx + r.bw), int(r.by + r.bh)), col, 2)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--frames", type=int, default=7500, help="ultimo frame a extraer")
    ap.add_argument("--desde", type=int, default=1, help="primer frame a extraer")
    ap.add_argument("--track", type=int, default=11)
    ap.add_argument("--salida", default="tracks_5min.csv")
    ap.add_argument("--sobrescribir", action="store_true", help="permitir reemplazar un CSV existente")
    ap.add_argument("--sin-verificar", action="store_true", help="no dibujar las cajas sobre el video")
    a = ap.parse_args()
    import os
    if os.path.exists(a.salida) and not a.sobrescribir:
        raise SystemExit(f"{a.salida} ya existe y no se sobrescribe (puede ser la referencia de "
                         "validacion). Usa otra --salida o --sobrescribir.")
    if a.desde > a.frames:
        raise SystemExit("--desde debe ser <= --frames")

    info = leer_info(a.json)
    print(f"JSON: {info['name']} | {info['frame_rate']} fps | {info['seq_length']} frames")
    df = extraer(a.json, a.frames, a.desde)
    if df.empty:
        raise SystemExit("no hay anotaciones en ese rango de frames")
    validar(df, a.frames, a.desde)
    df.to_csv(a.salida, index=False)
    print(f"{len(df)} filas -> {a.salida}")

    if a.sin_verificar:
        return
    # verificacion cerca del inicio del rango (leer el video hasta el final seria muy lento)
    ver = sorted({a.desde, min(a.frames, a.desde + 500)})
    imgs, total = leer_frames(a.video, ver)
    if total != info["seq_length"]:
        print(f"[AVISO] el video tiene {total} frames y el JSON {info['seq_length']}: "
              "no coinciden; ¿es el mismo tiempo del partido?")
    for fr, img in imgs.items():
        d = df[df.frame == fr]
        dibujar(img, d, a.track)
        cv2.imwrite(f"verif_frame{fr}.png", cv2.resize(img, (2048, 540)))
        t = d[d.track_id == a.track]
        if t.empty:
            print(f"Frame {fr}: el track {a.track} no aparece; se omite el recorte")
            continue
        t = t.iloc[0]
        cx, cy = int(t.bx + t.bw / 2), int(t.by + t.bh / 2)
        cv2.imwrite(f"recorte_frame{fr}.png",
                    img[max(cy - 150, 0):cy + 150, max(cx - 300, 0):cx + 300])
        cx_img, cy_img = d.bx + d.bw / 2, d.by + d.bh
        print(f"Frame {fr}: corr x={np.corrcoef(cx_img, d.px)[0, 1]:.2f} "
              f"corr y={np.corrcoef(cy_img, d.py)[0, 1]:.2f}")
    print("Revisa verif_frame*.png y recorte_frame*.png: la caja roja debe caer sobre un jugador.")


if __name__ == "__main__":
    main()
