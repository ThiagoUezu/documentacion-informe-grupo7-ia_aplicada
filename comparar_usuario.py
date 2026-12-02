"""Compara una corrida REAL de mapa_calor.py (trayectoria.csv) con la referencia BePro.
El jugador de referencia se deduce del frame inicial: el track BePro con los pies mas cerca
del jugador que elegiste (el programa nunca usa la referencia).

Uso: python comparar_usuario.py --trayectoria salidas/prueba_usuario/trayectoria.csv \
        --csv 132831/tracks_132831_val_corr.csv
"""
import argparse
import numpy as np
import pandas as pd
from heatmap_ia.mapa import mapa_calor
import comun as c

ap = argparse.ArgumentParser()
ap.add_argument("--trayectoria", required=True)
ap.add_argument("--csv", required=True)
a = ap.parse_args()

t = pd.read_csv(a.trayectoria)
df = pd.read_csv(a.csv)
f0 = int(t.frame.iloc[0])
g0 = df[df.frame == f0].dropna(subset=["bx"])
if g0.empty:
    raise SystemExit(f"la referencia no tiene cajas en el frame inicial {f0} (cubre {df.frame.min()}..{df.frame.max()})")
d0 = np.hypot(g0.bx + g0.bw / 2 - t.u.iloc[0], g0.by + g0.bh - t.v.iloc[0])
track = int(g0.track_id.iloc[int(np.argmin(d0))])
print(f"Jugador elegido = track BePro {track} (a {d0.min():.0f} px de tu clic; camiseta {g0.jersey.iloc[int(np.argmin(d0))]})")

ref = df[df.track_id == track].drop_duplicates("frame").set_index("frame")
m = t.join(ref[["bx", "by", "bw", "bh", "px", "py"]], on="frame")
d_px = np.hypot(m.u - (m.bx + m.bw / 2), m.v - (m.by + m.bh))
juzgable = m.u.notna() & m.bx.notna()
ok = juzgable & (d_px < 50)                       # mismo criterio que evaluar_pipeline.py
v = m[m.valida & m.px.notna()]
e = np.hypot(v.x_suave - v.px, v.y_suave - v.py)
fin = int(t.frame.iloc[-1])
xr, yr, _ = c.serie_jugador(df, track, fin)
xr, yr = c.suavizar(xr, yr, 2.0)
sim = c.similitud_mapas(mapa_calor(xr[f0 - 1:], yr[f0 - 1:]), mapa_calor(v.x_suave, v.y_suave, v.sigma_m, v.confianza))
print(f"Identidad correcta : {ok.sum() / max(juzgable.sum(), 1):.1%} de {juzgable.sum()} muestras juzgables")
print(f"Errores silenciosos: {(juzgable & ~ok & (m.id_conf >= 0.6)).sum() / max(juzgable.sum(), 1):.1%}")
print(f"Posicion vs BePro  : mediana {e.median():.2f} m | p90 {e.quantile(.9):.2f} m ({len(e)} muestras)")
print(f"Error declarado    : mediana {v.sigma_m.median():.2f} m | real <= 2x declarado en {np.mean(e <= 2 * v.sigma_m):.0%}")
print(f"Mapa vs referencia : correlacion {sim['corr']:.3f}")
