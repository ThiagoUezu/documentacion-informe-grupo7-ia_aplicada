"""LINEA BASE ROBUSTA: valida el programa con VARIOS jugadores y resume media +- desviacion.

Con un solo jugador, una diferencia como 0.92 -> 0.95 de correlacion puede ser ruido. Para
saber si un entrenamiento mejora algo hay que comparar contra esta linea base, con el MISMO
conjunto de jugadores y el MISMO tramo de video.

Corre evaluar_pipeline.py una vez por jugador y modo; las detecciones se guardan en cache
(los frames son los mismos para todos), asi que solo la primera corrida usa YOLO de verdad.

Uso:
  python validar_varios.py --landmarks landmarks_v2.csv                      # linea base
  python validar_varios.py --landmarks landmarks_v2.csv --detector modelos/detector_futbol.pt
  python validar_varios.py ... --guardar   # escribe modelos/validacion_{auto,asistido}.json

Salida: salidas/val_varios/<etiqueta>/resumen.json y resumen.csv
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent
# 2 arqueros, defensores, mediocampistas y delanteros de ambos equipos (ver tracks_5min.csv)
TRACKS = [6, 5, 11, 10, 25, 31, 20, 22]
METRICAS = ["identidad_correcta", "errores_silenciosos", "cobertura", "error_mediano_m", "error_p90_m",
            "error_mediano_identidad_ok_m", "error_estimado_mediano_m", "cobertura_2sigma",
            "mapa_corr", "mapa_interseccion", "ayudas_usuario"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", default="128058_panorama_2nd_half.mp4")
    ap.add_argument("--csv", default="tracks_5min.csv")
    ap.add_argument("--landmarks", default="landmarks_v2.csv")
    ap.add_argument("--detector", default="yolov8s.pt")
    ap.add_argument("--reid", default=None, help="modelo de re-identificacion (entrenar_reid.py)")
    ap.add_argument("--tracks", default=",".join(map(str, TRACKS)))
    ap.add_argument("--modos", default="auto,asistido")
    ap.add_argument("--frames", type=int, default=7500)
    ap.add_argument("--etiqueta", default=None, help="nombre de la carpeta de salida (por defecto, el detector)")
    ap.add_argument("--params", default="", help='umbrales del seguidor a probar, p. ej. "D_ANCLA=0.5,ENC_MARGEN=0.05"')
    ap.add_argument("--guardar", action="store_true",
                    help="escribir el resumen en modelos/validacion_{modo}.json (lo que muestra mapa_calor.py)")
    a = ap.parse_args()
    if a.guardar and a.params:
        raise SystemExit("--guardar con --params no: las cifras oficiales son las de los umbrales del codigo")

    etiqueta = a.etiqueta or Path(a.detector).stem
    base = RAIZ / "salidas" / "val_varios" / etiqueta
    cache = RAIZ / "salidas" / "cache_det" / f"{Path(a.video).stem}_{Path(a.detector).stem}.pkl"
    filas = []
    for modo in a.modos.split(","):
        for t in map(int, a.tracks.split(",")):
            sal = base / f"{modo}_t{t}"
            cmd = [sys.executable, str(RAIZ / "evaluar_pipeline.py"), "--video", a.video, "--csv", a.csv,
                   "--landmarks", a.landmarks, "--track", str(t), "--frames", str(a.frames),
                   "--detector", a.detector, "--salida", str(sal), "--no-guardar-modelo",
                   "--cache-det", str(cache)] + (["--asistido"] if modo == "asistido" else []) \
                + (["--reid", a.reid] if a.reid else [])
            print(f"=== {modo} track {t} ===", flush=True)
            ruta_log = base / f"{modo}_t{t}.log"
            ruta_log.parent.mkdir(parents=True, exist_ok=True)
            js = sal / "validacion.json"
            js.unlink(missing_ok=True)          # no confundir con un resultado anterior
            with open(ruta_log, "w", encoding="utf-8") as log:
                r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=RAIZ,
                                   env=dict(os.environ, SEGUIMIENTO_PARAMS=a.params))
            if r.returncode or not js.exists():
                print(f"  FALLO (ver {ruta_log})")
                filas.append(dict(modo=modo, track=t, fallo=True))
                continue
            v = json.loads(js.read_text(encoding="utf-8"))
            fila = dict(modo=modo, track=t, fallo=False, **{k: v.get(k) for k in METRICAS})
            filas.append(fila)
            print("  " + " | ".join(f"{k}={fila[k]:.3f}" for k in
                                    ("identidad_correcta", "error_mediano_m", "mapa_corr")), flush=True)

    df = pd.DataFrame(filas)
    base.mkdir(parents=True, exist_ok=True)
    df.to_csv(base / "resumen.csv", index=False)
    resumen = {}
    for modo, g in df[~df.fallo].groupby("modo"):
        g = g[METRICAS].astype(float)
        resumen[modo] = dict(n_jugadores=len(g),
                             media={k: round(float(g[k].mean()), 3) for k in METRICAS},
                             desviacion={k: round(float(g[k].std(ddof=1)), 3) if len(g) > 1 else None
                                         for k in METRICAS},
                             mediana={k: round(float(g[k].median()), 3) for k in METRICAS})
    out = dict(video=a.video, landmarks=a.landmarks, detector=a.detector, reid=a.reid, tracks=a.tracks,
               frames=a.frames, params=a.params, fallos=int(df.fallo.sum()), resumen=resumen)
    (base / "resumen.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"\n=== RESUMEN ({etiqueta}) ===")
    for modo, r in resumen.items():
        print(f"{modo} ({r['n_jugadores']} jugadores):")
        for k in METRICAS:
            d = r["desviacion"][k]
            print(f"  {k:30s} {r['media'][k]:8.3f}" + (f" +- {d:.3f}" if d is not None else ""))
    if a.guardar:
        cal = None
        for modo, r in resumen.items():
            # un json "de jugador" de referencia para los datos de calibracion
            una = base / f"{modo}_t{a.tracks.split(',')[0]}" / "validacion.json"
            if una.exists():
                cal = json.loads(una.read_text(encoding="utf-8")).get("calibracion")
            m = r["media"]
            val = dict(video=a.video, detector=a.detector, reid=Path(a.reid).name if a.reid else None,
                       landmarks=a.landmarks,
                       contexto=f"{Path(a.video).stem}, {r['n_jugadores']} jugadores"
                                + (", detector afinado en este mismo partido" if "futbol" in a.detector else ""),
                       error_mediano_m=m["error_mediano_m"], error_p90_m=m["error_p90_m"],
                       identidad_correcta=m["identidad_correcta"], mapa_corr=m["mapa_corr"],
                       cobertura_2sigma=m["cobertura_2sigma"], calibracion=cal,
                       desviacion=r["desviacion"], n_jugadores=r["n_jugadores"])
            ruta = RAIZ / "modelos" / f"validacion_{modo}.json"
            previo = json.loads(ruta.read_text(encoding="utf-8")) if ruta.exists() else {}
            nuevos = previo.get("partidos_nuevos") or [p for p in [previo.get("partido_nuevo")] if p]
            if nuevos and (previo.get("detector"), previo.get("reid")) == (val["detector"], val["reid"]):
                # misma combinacion de modelos: se conservan los partidos nuevos y se muestra el PEOR error
                val["partidos_nuevos"] = nuevos
                if "jugadores_nuevos" in previo:
                    val["jugadores_nuevos"] = previo["jugadores_nuevos"]
                val["error_mediano_m"] = round(max([val["error_mediano_m"]] + [p["error_mediano_m"] for p in nuevos]), 2)
                val["contexto"] += "; partidos NUEVOS: " + ", ".join(
                    f"{p['partido'].split()[0]} {p['error_mediano_m']:.1f} m" for p in nuevos) + " (se muestra el peor)"
            elif nuevos:
                print(f"[AVISO] {ruta.name}: la validacion en partido nuevo era de otros modelos; se descarta")
            ruta.write_text(json.dumps(val, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"guardado {ruta}")
    print(f"Resumen en {base}")


if __name__ == "__main__":
    main()
