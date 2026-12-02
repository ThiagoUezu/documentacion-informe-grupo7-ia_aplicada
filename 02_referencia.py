"""02 - Referencia: distancia y mapa de calor de un jugador a partir de las
posiciones del dataset (BePro). Es la "hoja de respuestas" contra la que se mide
el sistema propio; NO es un resultado del sistema.

Uso:
    python 02_referencia.py --csv tracks_5min.csv --track 11 --frames 7500

Notas metodologicas:
- Las posiciones estan cuantizadas (1.05 x 0.68 m): sin suavizar, la distancia se
  infla por el ruido de la cuadricula. Se reporta siempre junto con la ventana.
- El mapa se normaliza (suma 1) para poder compararlo con el del sistema.
"""
import argparse
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import comun as c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="tracks_5min.csv")
    ap.add_argument("--track", type=int, default=11)
    ap.add_argument("--frames", type=int, default=7500)
    ap.add_argument("--ventana", type=float, default=2.0, help="ancho de ventana en segundos")
    ap.add_argument("--metodo", default="gauss", choices=["gauss", "savgol"])
    ap.add_argument("--saltar", type=float, default=0.0,
                    help="segundos iniciales a descartar (p. ej. el saque inicial)")
    a = ap.parse_args()

    df = pd.read_csv(a.csv)
    x, y, falt = c.serie_jugador(df, a.track, a.frames)
    if falt:
        print(f"[AVISO] {falt} frames interpolados")
    fila = df[df.track_id == a.track].iloc[0]
    salto = float(np.hypot(np.diff(x), np.diff(y)).max())
    print(f"Paso maximo entre frames consecutivos: {salto:.2f} m "
          f"(una celda en diagonal = {np.hypot(c.CELDA_X, c.CELDA_Y):.2f} m)")
    if salto > 1.4:
        print("[AVISO] salto mayor a una celda: posible cambio de identidad o dato corrupto")
    print(f"Track {a.track} | dorsal {fila.jersey} | equipo {fila.team} | rol {fila.role}")

    print("\nDistancia segun ventana y metodo de suavizado (m):")
    print(f"  {'ventana':>8} {'gauss':>9} {'savgol':>9}")
    resumen = {}
    for w in (0, 0.5, 1, 2, 3):
        fila_r = {}
        for met in ("gauss", "savgol"):
            if w > 0 and met == "savgol" and c.ventana_impar(w) >= len(x):
                continue
            fila_r[met] = round(c.distancia(*c.suavizar(x, y, w, met)), 1)
        resumen[w] = fila_r
        print(f"  {w:>6} s {fila_r.get('gauss', float('nan')):9.1f} {fila_r.get('savgol', float('nan')):9.1f}")

    i0 = int(a.saltar * c.FPS)
    xs, ys = c.suavizar(x, y, a.ventana, a.metodo)
    xs, ys = xs[i0:], ys[i0:]
    dist = c.distancia(xs, ys)
    v = np.hypot(np.diff(xs), np.diff(ys)) * c.FPS
    print(f"\nUsado: ventana {a.ventana} s ({a.metodo}), desde el segundo {a.saltar}")
    print(f"  distancia {dist:.0f} m | velocidad media {v.mean():.2f} m/s | "
          f"maxima {v.max():.2f} m/s")

    H = c.mapa_calor(xs, ys)
    c.figura_mapa(H, f"Referencia: track {a.track} (dorsal {fila.jersey}), "
                     f"frames {1 + i0}-{a.frames}", f"heatmap_referencia_t{a.track}.png")

    # Diagnostico de posicion en el tiempo (p. ej. para explicar focos del mapa)
    t = np.arange(len(xs)) / c.FPS + a.saltar
    fig, ax = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    ax[0].plot(t, xs); ax[0].set_ylabel("x (m)")
    ax[1].plot(t, ys); ax[1].set_ylabel("y (m)")
    ax[2].plot(t[1:], v); ax[2].set_ylabel("velocidad (m/s)"); ax[2].set_xlabel("tiempo (s)")
    plt.savefig(f"serie_temporal_t{a.track}.png", dpi=120, bbox_inches="tight")
    plt.close()

    np.savez(f"referencia_t{a.track}.npz", x=xs, y=ys, H=H, ventana=a.ventana, saltar=a.saltar)
    with open(f"referencia_t{a.track}.json", "w") as f:
        json.dump(dict(track=a.track, dorsal=str(fila.jersey), equipo=fila.team,
                       ventana_s=a.ventana, metodo=a.metodo, distancia_m=round(dist, 1),
                       distancia_segun_ventana=resumen), f, indent=2)
    print("\nGuardado: heatmap, serie temporal, .npz y .json")


if __name__ == "__main__":
    main()
