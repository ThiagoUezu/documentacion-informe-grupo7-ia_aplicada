"""05 - EXPERIMENTO PRINCIPAL: comparar modelos de mapeo pixel -> cancha (metros).

Calibracion : pares (pies en imagen <-> metros) de TODOS los jugadores menos el objetivo.
Evaluacion 1: el jugador objetivo (no visto al calibrar). Su verdad esta cuantizada
              (~0.37 m RMSE de piso): ningun modelo puede medir por debajo de eso aqui.
Evaluacion 2: puntos de la cancha marcados a mano (04_landmarks.py). Verdad metrica
              independiente de BePro. Es la comparacion que mas pesa.

Uso:
    python 05_comparar_mapeos.py --csv tracks_5min.csv --landmarks landmarks.csv --objetivo 11
"""
import argparse
import numpy as np
import pandas as pd
import comun as c
import mapeo as m


def resumen(nombre, est, ref):
    e = c.error_posicion(est, ref)
    return dict(modelo=nombre, n=len(ref), **{k: round(v, 3) for k, v in e.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="tracks_5min.csv")
    ap.add_argument("--landmarks", default=None)
    ap.add_argument("--objetivo", type=int, default=11)
    ap.add_argument("--max-cal", type=int, default=30000, help="puntos de calibracion (submuestreo)")
    ap.add_argument("--semilla", type=int, default=0)
    a = ap.parse_args()

    df = pd.read_csv(a.csv).dropna(subset=["bx", "by", "bw", "bh", "px", "py"])
    U = np.c_[df.bx + df.bw / 2, df.by + df.bh]          # pies en la imagen
    X = np.c_[df.px, df.py]                              # metros
    es_obj = (df.track_id == a.objetivo).to_numpy()
    if not es_obj.any():
        raise SystemExit(f"track {a.objetivo} no existe en el CSV")
    rng = np.random.default_rng(a.semilla)
    idx = np.flatnonzero(~es_obj)
    if len(idx) > a.max_cal:
        idx = rng.choice(idx, a.max_cal, replace=False)
    Ucal, Xcal = m.normalizar(U[idx]), X[idx]
    Utest, Xtest = U[es_obj], X[es_obj]
    print(f"Calibracion: {len(idx)} pares ({df.track_id.nunique() - 1} jugadores) | "
          f"evaluacion: track {a.objetivo} ({es_obj.sum()} pares)")

    lm = None
    if a.landmarks:
        lm = pd.read_csv(a.landmarks).dropna()
        print(f"Puntos de cancha marcados: {len(lm)}")
        Ulm, Xlm = lm[["u", "v"]].to_numpy(float), lm[["x", "y"]].to_numpy(float)

    filas, modelos = [], {}
    for mod in m.modelos_a_comparar():
        mod.fit(Ucal, Xcal)
        modelos[mod.nombre] = mod
        fila = {"modelo": mod.nombre}
        for tag, (UU, XX) in {"cal": (U[idx], Xcal), "objetivo": (Utest, Xtest)}.items():
            r = resumen(mod.nombre, m.mapear(mod, UU), XX)
            fila.update({f"{tag}_media": r["media"], f"{tag}_p90": r["p90"], f"{tag}_rmse": r["rmse"]})
        if lm is not None:
            r = resumen(mod.nombre, m.mapear(mod, Ulm), Xlm)
            fila.update({"lm_media": r["media"], "lm_p90": r["p90"], "lm_rmse": r["rmse"]})
        filas.append(fila)

    t = pd.DataFrame(filas)
    pd.set_option("display.width", 200)
    print("\nError en metros (media / p90 / rmse) por conjunto:")
    print(t.to_string(index=False))
    t.to_csv("resultados_mapeo.csv", index=False)

    clave = "lm_rmse" if lm is not None else "objetivo_rmse"
    ganador = t.sort_values(clave).iloc[0].modelo
    print(f"\nMejor modelo segun {clave}: {ganador}")
    np.savez("mapeo_ganador.npz", **modelos[ganador].to_arrays())

    if lm is not None:
        pr = m.mapear(modelos[ganador], Ulm)
        d = lm.assign(est_x=pr[:, 0], est_y=pr[:, 1],
                      error_m=np.linalg.norm(pr - Xlm, axis=1)).sort_values("error_m", ascending=False)
        d.to_csv("errores_por_punto.csv", index=False)
        print(f"\nPeores 8 puntos con {ganador} (si solo fallan las esquinas, "
              "revisa si el campo mide realmente 105 x 68 m):")
        print(d[["nombre", "x", "y", "est_x", "est_y", "error_m"]].head(8).round(2).to_string(index=False))
    print("\nGuardado: resultados_mapeo.csv, mapeo_ganador.npz"
          + (", errores_por_punto.csv" if lm is not None else ""))


if __name__ == "__main__":
    main()
