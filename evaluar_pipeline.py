"""VALIDACION del programa completo contra la referencia de SoccerTrack (BePro).

El programa (mapa_calor.py) NO usa el JSON/CSV: solo el video, la calibracion por
puntos de cancha (landmarks.csv) y un punto inicial. Aqui la referencia se usa
unicamente para MEDIR el error, separandolo en sus causas:

  1. Identidad   : ¿la caja seguida es el jugador correcto? (en pixeles, sin calibracion)
  2. Calibracion : error de mapear los pies de referencia con NUESTRA calibracion vs. BePro
  3. Total       : posicion estimada vs. posicion BePro, y mapa de calor vs. referencia

El resultado se guarda en modelos/validacion_auto.json (o _asistido con --asistido) y
mapa_calor.py lo muestra junto a cada mapa como "error medido en validacion".

Uso:
    python evaluar_pipeline.py --video 128058_panorama_2nd_half.mp4 --csv tracks_5min.csv \
        --landmarks landmarks.csv --track 11 --frames 7500
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

from heatmap_ia.video import Video
from heatmap_ia.calibracion import Calibracion
from heatmap_ia import pipeline as pl
from heatmap_ia.mapa import mapa_calor
import comun as c

RAIZ = Path(__file__).resolve().parent


class DetectorConCache:
    """Guarda las detecciones por frame en disco. Validar varios jugadores sobre los mismos
    frames no repite YOLO (la clave es un resumen de los pixeles del frame)."""

    def __init__(self, det, ruta):
        import pickle
        self.det, self.ruta, self.nuevos = det, Path(ruta), 0
        self.memo = pickle.loads(self.ruta.read_bytes()) if self.ruta.exists() else {}

    def detectar(self, img):
        import hashlib
        k = hashlib.md5(np.ascontiguousarray(img[::8, ::8]).tobytes()).hexdigest()
        if k not in self.memo:
            self.memo[k] = self.det.detectar(img)
            self.nuevos += 1
        b, s = self.memo[k]
        return b.copy(), s.copy()

    def guardar(self):
        import pickle
        if self.nuevos:
            self.ruta.parent.mkdir(parents=True, exist_ok=True)
            self.ruta.write_bytes(pickle.dumps(self.memo))


def calibrar(a, vid):
    """Calibracion (+ refinamiento con lineas, ~30 s). validar_varios.py corre esto una vez por
    jugador con los mismos datos: se guarda en cache, invalidada si cambian los puntos o el video."""
    import hashlib
    import pickle
    from heatmap_ia.calibracion import cargar_calibracion, refinar_con_lineas
    p = Path(a.landmarks)
    codigo = [RAIZ / "heatmap_ia" / "calibracion.py", RAIZ / "mapeo.py"]   # cambia el codigo -> recalibrar
    firma = [str(p.resolve()), a.video, a.sin_refinar] + [(f.name, f.stat().st_mtime_ns) for f in
                                                           ([p] if p.is_file() else sorted(p.iterdir())) + codigo]
    ruta = Path("salidas/cache_det") / f"cal_{hashlib.md5(repr(firma).encode()).hexdigest()}.pkl"
    if ruta.exists():          # archivo propio, escrito abajo
        print(f"Calibracion en cache: {ruta}")
        return pickle.loads(ruta.read_bytes())
    cal, fisica = cargar_calibracion(a.landmarks, vid.ancho, vid.alto, verbose=True)
    if not a.sin_refinar and not fisica:
        lm = pd.read_csv(a.landmarks).dropna()
        print("Refinando la calibracion con las lineas de la cancha:")
        cal, _ = refinar_con_lineas(cal, vid.frame(1), lm[["u", "v"]].to_numpy(), lm[["x", "y"]].to_numpy(),
                                    verbose=True)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_bytes(pickle.dumps(cal))
    return cal


def elegir_inicio(df, track, fin, sep_px=60):
    """Primer frame (cada 1 s) en que el jugador esta separado de todos los demas: es lo que
    haria un usuario (no elegiria al jugador en medio de un grupo)."""
    d = df.dropna(subset=["bx", "by", "bw", "bh"])
    for fr in range(1, fin, 25):
        g = d[d.frame == fr]
        t = g[g.track_id == track]
        if t.empty:
            continue
        P = np.c_[g.bx + g.bw / 2, g.by + g.bh]
        p = P[(g.track_id == track).to_numpy()][0]
        otros = P[(g.track_id != track).to_numpy()]
        if len(otros) == 0 or np.min(np.linalg.norm(otros - p, axis=1)) > sep_px:
            print(f"Inicio automatico: frame {fr} (jugador separado > {sep_px} px del resto)")
            return fr
    return 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--csv", default="tracks_5min.csv")
    ap.add_argument("--landmarks", default="landmarks.csv")
    ap.add_argument("--track", type=int, default=11)
    ap.add_argument("--inicio", default="auto",
                    help="frame donde se elige al jugador; auto = primer momento en que esta separado")
    ap.add_argument("--frames", type=int, default=7500)
    ap.add_argument("--cada", type=int, default=5)
    ap.add_argument("--detector", default="yolov8s.pt")
    ap.add_argument("--conf", type=float, default=0.2)
    ap.add_argument("--salida", default="salidas/validacion")
    ap.add_argument("--sin-refinar", action="store_true", help="no refinar la calibracion con las lineas")
    ap.add_argument("--asistido", action="store_true",
                    help="simular el modo asistido: un 'usuario' (la referencia) confirma al jugador "
                         "cuando el programa lo pide")
    ap.add_argument("--no-guardar-modelo", action="store_true",
                    help="no escribir modelos/validacion.json")
    ap.add_argument("--reid", default=None, help="modelo de re-identificacion (entrenar_reid.py)")
    ap.add_argument("--cache-det", default=None,
                    help="archivo .pkl para reutilizar detecciones entre corridas (mismos frames)")
    a = ap.parse_args()

    if a.reid:
        from heatmap_ia import apariencia
        info = apariencia.configurar_reid(a.reid)
        print(f"Re-identificacion: {a.reid} (peso {info['peso']:.1f}, excluidos al entrenar: {info.get('excluidos')})")
    df = pd.read_csv(a.csv)
    ref = df[df.track_id == a.track].drop_duplicates("frame").set_index("frame").sort_index()
    if ref.empty:
        raise SystemExit(f"track {a.track} no esta en {a.csv}")
    vid = Video(a.video)
    salida = Path(a.salida)
    salida.mkdir(parents=True, exist_ok=True)

    # --- 2. calibracion aislada ---
    cal = calibrar(a, vid)
    todos = df.dropna(subset=["bx", "by", "bw", "bh", "px", "py"])
    Upies = np.c_[todos.bx + todos.bw / 2, todos.by + todos.bh]
    e_cal = np.hypot(*(cal.a_metros(Upies) - todos[["px", "py"]].to_numpy()).T)
    print(f"Calibracion '{cal.modelo.nombre}' (LOO {cal.error_cv_m:.2f} m) vs BePro, todos los jugadores: "
          f"mediana {np.median(e_cal):.2f} m | p90 {np.percentile(e_cal, 90):.2f} m")
    sesgo = (cal.a_metros(Upies) - todos[["px", "py"]].to_numpy()).mean(0)
    print(f"  sesgo medio (x, y) = ({sesgo[0]:+.2f}, {sesgo[1]:+.2f}) m")

    # --- ejecucion del programa (solo video + calibracion + punto inicial) ---
    a.inicio = elegir_inicio(df, a.track, a.frames) if a.inicio == "auto" else int(a.inicio)
    r0 = ref.loc[a.inicio]
    box0 = np.array([r0.bx, r0.by, r0.bx + r0.bw, r0.by + r0.bh])
    pies_ref = np.c_[todos.bx + todos.bw / 2, todos.by + todos.bh]
    y0 = max(0, int(pies_ref[:, 1].min() - 100))
    y1 = min(vid.alto, int(pies_ref[:, 1].max() + 40))
    from heatmap_ia.deteccion import DetectorYOLO
    det = DetectorYOLO(a.detector, conf=a.conf, roi=(y0, y1))
    if a.cache_det:
        det = DetectorConCache(det, a.cache_det)
    cfg = pl.Config(inicio=a.inicio, fin=a.frames, cada=a.cada, camara="fija")
    print(f"Procesando frames {a.inicio}..{a.frames} (1 de cada {a.cada}), banda y={y0}..{y1}")
    # el punto inicial es lo que haria el usuario con un clic: el centro de la caja del jugador
    punto = ((box0[0] + box0[2]) / 2, (box0[1] + box0[3]) / 2)
    corregir = None
    if a.asistido:
        pies_todos = df.dropna(subset=["bx", "by", "bw", "bh"]).assign(
            fu=lambda t: t.bx + t.bw / 2, fv=lambda t: t.by + t.bh).set_index("frame")

        def corregir(img, boxes, fr, contexto=None):
            """Usuario simulado: hace clic solo si UNA caja es claramente la del jugador (como un
            usuario real, que no adivina cuando esta tapado). Antes aceptaba cualquier caja a
            < 50 px y en el 13% de las ayudas elegia a un vecino."""
            if fr not in ref.index or len(boxes) == 0:
                return None
            r = ref.loc[fr]
            p = np.array([r.bx + r.bw / 2, r.by + r.bh])
            Pb = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]]
            d = np.linalg.norm(Pb - p, axis=1)
            i = int(np.argmin(d))
            otros = pies_todos.loc[[fr]]
            otros = otros[otros.track_id != a.track][["fu", "fv"]].to_numpy()
            d_otro = np.linalg.norm(otros - Pb[i], axis=1).min() if len(otros) else np.inf
            return i if d[i] < min(30.0, 0.6 * d_otro) else None
    res = pl.seguir(vid, det, cal, cfg, punto=punto, corregir=corregir)
    print(f"Ayudas pedidas al usuario: {res.attrs.get('ayudas_usuario', 0)}")
    if a.cache_det:
        det.guardar()
    limpio = pl.limpiar(res, vid.fps, cfg)

    # --- 1. identidad (pixeles) ---
    m = limpio.join(ref[["bx", "by", "bw", "bh", "px", "py"]], on="frame")
    pref = np.c_[m.bx + m.bw / 2, m.by + m.bh]
    d_px = np.hypot(m.u - pref[:, 0], m.v - pref[:, 1])
    tiene = m.u.notna()
    juzgable = tiene & m.bx.notna()         # referencia sin caja (corregir_cajas_bepro.py): no se juzga
    correcto = tiene & (d_px < 50)          # mismo umbral que 03_prueba_deteccion.py
    ident = float(correcto.sum() / max(juzgable.sum(), 1))
    # errores SILENCIOSOS: sobre otro jugador y el programa se declara seguro (id_conf >= 0.6)
    silencio = float((juzgable & ~correcto & (m.id_conf >= 0.6)).sum() / max(juzgable.sum(), 1))
    print(f"\nIdentidad: {correcto.sum()}/{tiene.sum()} muestras con posicion sobre el jugador correcto "
          f"({ident:.1%}); cobertura {tiene.mean():.1%}")

    # --- 3. total ---
    v = m[m.valida]
    e = np.hypot(v.x_suave - v.px, v.y_suave - v.py)
    e_ok = e[(d_px[m.valida] < 50).to_numpy()]
    Hs = mapa_calor(v.x_suave, v.y_suave, v.sigma_m, v.confianza)
    xr, yr, _ = c.serie_jugador(df, a.track, a.frames)
    xr, yr = c.suavizar(xr, yr, 2.0)
    Hr = mapa_calor(xr[a.inicio - 1:], yr[a.inicio - 1:])
    sim = c.similitud_mapas(Hr, Hs)
    cub = float(np.mean(e <= 2 * v.sigma_m))
    print(f"Posicion vs BePro: mediana {e.median():.2f} m | p90 {e.quantile(.9):.2f} m "
          f"(solo identidad correcta: mediana {np.median(e_ok):.2f} m)")
    print(f"Error ESTIMADO por el programa: mediana {v.sigma_m.median():.2f} m | "
          f"real <= 2*estimado en {cub:.0%} de las muestras")
    print(f"Mapa de calor vs referencia: correlacion {sim['corr']:.3f} | interseccion {sim['interseccion']:.3f}")

    met = pl.metricas(limpio, cfg)
    _, _ = pl.generar(limpio, vid.fps, cfg, salida, f"VALIDACION track {a.track} (sistema)")
    c.figura_mapa(Hr, f"Referencia BePro track {a.track}", salida / "mapa_referencia.png")
    out = dict(video=a.video, reid=Path(a.reid).name if a.reid else None, contexto=f"{Path(a.video).stem}, 1 jugador (track {a.track})", track=a.track, frames=[a.inicio, a.frames], cada=a.cada, detector=a.detector,
               calibracion=dict(modelo=cal.modelo.nombre, loo_m=cal.error_cv_m,
                                vs_bepro_mediana_m=float(np.median(e_cal)),
                                vs_bepro_p90_m=float(np.percentile(e_cal, 90)), sesgo_m=sesgo.tolist()),
               identidad_correcta=ident, errores_silenciosos=silencio, cobertura=float(tiene.mean()),
               error_mediano_m=float(e.median()), error_p90_m=float(e.quantile(.9)),
               error_mediano_identidad_ok_m=float(np.median(e_ok)) if len(e_ok) else None,
               error_estimado_mediano_m=float(v.sigma_m.median()), cobertura_2sigma=cub,
               mapa_corr=sim["corr"], mapa_interseccion=sim["interseccion"],
               sigma_pies_frac=cfg.sigma_pies_frac, metricas_programa=met,
               asistido=a.asistido, ayudas_usuario=int(res.attrs.get("ayudas_usuario", 0)))
    (salida / "validacion.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    modo = "asistido" if a.asistido else "auto"
    if not a.no_guardar_modelo:
        Path("modelos").mkdir(exist_ok=True)
        Path(f"modelos/validacion_{modo}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nGuardado en {salida}" + ("" if a.no_guardar_modelo else f" y modelos/validacion_{modo}.json"))


if __name__ == "__main__":
    main()
