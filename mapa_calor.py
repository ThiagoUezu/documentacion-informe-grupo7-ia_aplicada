"""PROGRAMA PRINCIPAL - Mapa de calor de un jugador desde cualquier video de futbol.

No necesita coordenadas externas: detecta personas con IA (YOLO), sigue al jugador
que el usuario elige, convierte pixeles a metros con una calibracion de la cancha y
construye el mapa de calor. El resultado SIEMPRE incluye una estimacion explicita de
su error (posicion, cobertura y confianza de identidad).

Ejemplos:
  # 1) Calibrar marcando puntos de la cancha (una vez por camara) y elegir al jugador con clic
  python mapa_calor.py --video partido.mp4 --calibrar --inicio-s 0 --duracion-s 300

  # 2) Reusar una calibracion y elegir al jugador por coordenadas de pixel (sin ventanas)
  python mapa_calor.py --video 128058_panorama_2nd_half.mp4 --calibracion landmarks.csv \
      --punto 1726,405 --duracion-s 300

  # 3) Camara de TV que se mueve + modelo de IA de puntos de cancha (entrenar_cancha.py)
  python mapa_calor.py --video tv.mp4 --calibrar --camara movil --modelo-cancha modelos/cancha_pose.pt

Salidas en --salida: mapa_calor.png, trayectoria.csv, reporte.json,
verificacion_calibracion.jpg y (con --video-salida) seguimiento.mp4.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path
import cv2

from heatmap_ia.video import Video, guardar_imagen
from heatmap_ia.calibracion import Calibracion
from heatmap_ia import pipeline as pl

RAIZ = Path(__file__).resolve().parent
DETECTOR_AFINADO = RAIZ / "modelos" / "detector_futbol.pt"
REID = RAIZ / "modelos" / "reid.pt"


def parse_par(s, tipo=float):
    a, b = s.split(",")
    return tipo(a), tipo(b)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--salida", default=None)
    ap.add_argument("--inicio-s", type=float, default=0.0, help="segundo del video donde se elige al jugador")
    ap.add_argument("--duracion-s", type=float, default=None, help="segundos a analizar (por defecto, todo)")
    ap.add_argument("--cada", type=int, default=5, help="procesar 1 de cada N frames")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--calibracion", help="CSV de puntos de cancha (formato de 04_landmarks.py) o carpeta "
                                         "con la camara de SoccerTrack (*_camera_intrinsics.npz + *_homography.npy)")
    g.add_argument("--calibrar", action="store_true", help="marcar ahora los puntos sobre el frame inicial")
    ap.add_argument("--orientacion", default="horizontal", choices=["horizontal", "vertical"],
                    help="al marcar: arcos a izquierda/derecha (horizontal) o arriba/abajo (vertical)")
    ap.add_argument("--camara", default="auto", choices=["auto", "fija", "movil"])
    ap.add_argument("--sin-refinar", action="store_true",
                    help="no refinar la calibracion con las lineas blancas de la cancha")
    ap.add_argument("--modelo-cancha", default=None, help="pesos YOLO-pose de puntos de cancha (opcional)")
    ap.add_argument("--detector", default=None, help="pesos YOLO (por defecto: modelos/detector_futbol.pt si existe)")
    ap.add_argument("--conf", type=float, default=0.2)
    ap.add_argument("--reid", default=None,
                    help="modelo de re-identificacion (por defecto: modelos/reid.pt si existe)")
    ap.add_argument("--sin-reid", action="store_true", help="no usar re-identificacion aprendida")
    ap.add_argument("--roi", default=None, help="banda vertical y0,y1 donde esta el campo (opcional)")
    ap.add_argument("--punto", default=None, help="u,v en pixeles del jugador en el frame inicial (sin ventana)")
    ap.add_argument("--caja", default=None, help="x1,y1,x2,y2 del jugador en el frame inicial (aunque la IA no lo detecte; la usa la aplicacion)")
    ap.add_argument("--video-salida", action="store_true", help="guardar video con el seguimiento dibujado")
    ap.add_argument("--asistido", action="store_true",
                    help="cuando el programa dude de la identidad del jugador, pide un clic para "
                         "confirmarlo (recomendado: mucho mas preciso)")
    ap.add_argument("--guardar-reid", action="store_true",
                    help="guardar recortes del jugador confirmado (datos para entrenar re-identificacion)")
    ap.add_argument("--titulo", default=None)
    ap.add_argument("--jugador", default=None, help='nombre o dorsal para la lamina, p. ej. "Dorsal 42"')
    a = ap.parse_args()

    vid = Video(a.video)
    inicio = int(round(a.inicio_s * vid.fps)) + 1
    fin = None if a.duracion_s is None else min(vid.n, inicio + int(a.duracion_s * vid.fps) - 1)
    salida = Path(a.salida or f"salidas/{Path(a.video).stem}_f{inicio}")
    salida.mkdir(parents=True, exist_ok=True)
    print(f"Video {vid.ancho}x{vid.alto} @ {vid.fps:.2f} fps, {vid.n} frames | frames {inicio}..{fin or vid.n} "
          f"(1 de cada {a.cada})")

    # --- calibracion ---
    img0 = vid.frame(inicio)
    ruta_cal = a.calibracion
    if a.calibrar:
        guardar_imagen(salida / "frame_calibracion.png", img0)
        ruta_cal = str(salida / "calibracion.csv")
        print("Marca los puntos de la cancha que veas (s = saltar, q = terminar). Minimo 4; ideal 8+.")
        from heatmap_ia import comando_script
        subprocess.run(comando_script(RAIZ, "04_landmarks.py", "--imagen", salida / "frame_calibracion.png",
                                      "--salida", ruta_cal, "--orientacion", a.orientacion), check=True)
    print("Calibracion (validacion cruzada leave-one-out):")
    from heatmap_ia.calibracion import cargar_calibracion
    cal, fisica = cargar_calibracion(ruta_cal, vid.ancho, vid.alto, verbose=True,
                                     **({} if Path(ruta_cal).is_dir() else dict(solo_homografia=(a.camara == "movil"))))
    if not a.sin_refinar and a.camara != "movil" and not fisica:
        import pandas as pd
        from heatmap_ia.calibracion import refinar_con_lineas
        lm = pd.read_csv(ruta_cal).dropna(subset=["u", "v", "x", "y"])
        print("Refinando con las lineas blancas de la cancha (los puntos marcados son el ancla):")
        cal, info = refinar_con_lineas(cal, img0, lm[["u", "v"]].to_numpy(), lm[["x", "y"]].to_numpy(),
                                       verbose=True)
        if not info.get("refinado"):
            print(f"  sin cambios: {info.get('motivo')}")
    print(f"  -> elegido {cal.modelo.nombre}, error de calibracion ~{cal.error_cv_m:.2f} m ({cal.n_puntos} puntos)")
    guardar_imagen(salida / "verificacion_calibracion.jpg", cal.dibujar(img0))
    print(f"  revisa {salida / 'verificacion_calibracion.jpg'}: las lineas amarillas deben caer sobre las reales")

    # --- modelos de IA ---
    from heatmap_ia.deteccion import DetectorYOLO, elegir_detector
    pesos = a.detector or (str(DETECTOR_AFINADO) if DETECTOR_AFINADO.exists() else str(RAIZ / "yolov8s.pt"))
    if a.roi:
        det, nombre_det = DetectorYOLO(pesos, conf=a.conf, roi=parse_par(a.roi, int)), Path(pesos).name
    else:   # camara cenital/lejana: YOLO no ve jugadores de ~20 px desde arriba -> manchas
        det, nombre_det = elegir_detector(img0, pesos, conf=a.conf)
    print(f"Detector: {pesos if nombre_det != 'manchas' else 'manchas (YOLO no detecto jugadores en el frame inicial)'}")
    ruta_reid = None if a.sin_reid else (a.reid or (str(REID) if REID.exists() else None))
    if ruta_reid:
        from heatmap_ia import apariencia
        info = apariencia.configurar_reid(ruta_reid)
        print(f"Re-identificacion: {ruta_reid} (peso del embedding {info['peso']:.1f})")
    det_cancha = None
    if a.modelo_cancha:
        from heatmap_ia.calibracion import DetectorCancha
        det_cancha = DetectorCancha(a.modelo_cancha)

    cfg = pl.Config(inicio=inicio, fin=fin, cada=a.cada, camara=a.camara, cenital=(nombre_det == "manchas"))
    validacion = RAIZ / "modelos" / f"validacion_{'asistido' if a.asistido else 'auto'}.json"
    if validacion.exists():   # error medido en la validacion (evaluar_pipeline.py)
        val = json.loads(validacion.read_text(encoding="utf-8"))
        det_val = Path(str(val.get("detector", ""))).name
        reid_val = val.get("reid") or None
        reid_act = Path(ruta_reid).name if ruta_reid else None
        if det_val != nombre_det or reid_val != reid_act:
            # la validacion se midio con OTROS modelos: su error no describe a este programa
            print(f"[AVISO] la validacion guardada ({validacion.name}) se midio con detector "
                  f"'{det_val}' y re-identificacion '{reid_val}', no con '{nombre_det}' y "
                  f"'{reid_act}': no se mostrara un error validado. Vuelve a correr validar_varios.py.")
        else:
            cfg.error_validado_m = val.get("error_mediano_m")
            cfg.sigma_pies_frac = val.get("sigma_pies_frac", cfg.sigma_pies_frac)
            cfg.contexto_validacion = val.get("contexto")

    elegir = None
    punto = parse_par(a.punto) if a.punto else None
    if punto is None and a.caja is None:
        from heatmap_ia.seleccion import elegir_por_clic
        elegir = elegir_por_clic

    corregir = None
    if a.asistido:
        from heatmap_ia.seleccion import elegir_por_clic

        def corregir(img, boxes, fr, contexto=None):
            print(f"  frame {fr}: el programa duda de la identidad -> clic en el jugador (q si no se ve)")
            hist = (contexto or {}).get("historial", [])
            anteriores = (lambda: [(vid.frame(f), (u, v)) for f, u, v in hist[::2]]) if hist else None
            return elegir_por_clic(img, boxes, contexto=contexto or {}, anteriores=anteriores)
    caja = [float(c) for c in a.caja.split(",")] if a.caja else None
    df = pl.seguir(vid, det, cal, cfg, punto=punto, box_inicial=caja, elegir=elegir, detector_cancha=det_cancha,
                   video_salida=(salida / "seguimiento.mp4") if a.video_salida else None,
                   corregir=corregir,
                   carpeta_reid=(RAIZ / "datos_reid" / Path(a.video).stem) if a.guardar_reid else None)
    limpio = pl.limpiar(df, vid.fps, cfg)
    mmss = lambda s: f"{int(s // 60)}:{int(s % 60):02d}"
    t0, t1 = (inicio - 1) / vid.fps, df.frame.iloc[-1] / vid.fps
    titulo = a.titulo or f"{a.jugador or 'Jugador elegido'} | Mapa de calor, minutos {mmss(t0)} a {mmss(t1)} | Video {Path(a.video).stem}"
    _, met = pl.generar(limpio, vid.fps, cfg, salida, titulo, recorte=df.attrs.get("recorte"),
                        extra=dict(video=a.video, jugador=a.jugador, calibracion=dict(modelo=cal.modelo.nombre,
                                   error_cv_m=cal.error_cv_m, puntos=cal.n_puntos, tabla=cal.tabla),
                                   detector=nombre_det, camara=df.attrs.get("camara"), reanclajes=df.attrs.get("reanclajes"),
                                   recalibraciones=df.attrs.get("recalibraciones"),
                                   modo="asistido" if a.asistido else "automatico",
                                   ayudas_usuario=df.attrs.get("ayudas_usuario", 0)))
    print("\n=== RESULTADO ===")
    print(pl.mapa.AVISO)
    for k, v in met.items():
        print(f"  {k}: {v}")
    print(f"Archivos en {salida}")


if __name__ == "__main__":
    main()
