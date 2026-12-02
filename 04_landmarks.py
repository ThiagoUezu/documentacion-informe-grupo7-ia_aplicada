"""04 - Marcar a mano puntos de la cancha cuyas coordenadas conocemos por la geometria
reglamentaria. Dan una verdad METRICA independiente del sistema BePro (que esta
cuantizado), y sirven para validar el mapeo pixel -> cancha.

Uso (la camara es fija: basta UN frame, p. ej. el que ya guardaste):
    python 04_landmarks.py --imagen frame_1.png --salida landmarks.csv

Como se usa: aparece el panorama reducido. Lee la columna de la derecha y haz CLIC aproximado en
el punto pedido; se abre un recorte ampliado 4x: haz clic exacto. Teclas: s = saltar
(punto no visible o tapado), q = salir (lo hecho queda guardado; al volver a ejecutar
continua donde quedo). Sugerencia: que DOS personas lo hagan por separado
(--salida landmarks_A.csv / landmarks_B.csv) para estimar el error de marcado.

Convencion: origen en el centro del campo, cancha de 105 x 68 m.
  --orientacion horizontal (arcos a izquierda y derecha, camara al costado): x>0 hacia la
    DERECHA del video, y>0 hacia la parte INFERIOR (banda cercana a la camara).
  --orientacion vertical (arcos arriba y abajo, camara detras de un arco o tactica de TV):
    x>0 hacia el arco de ARRIBA (lejano), y>0 hacia la banda DERECHA del video. Es el video
    girado 90 grados (no espejado): el mapa de calor queda con los arcos a los costados.
Despues de 4 puntos bien repartidos, el programa calcula donde deberia estar cada punto
pedido: si cae fuera de la imagen lo salta solo.
"""
import argparse
import csv
import os
import sys
from pathlib import Path
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from heatmap_ia.cancha import LANDMARKS, segmentos   # los 27 puntos (la misma lista para todo el proyecto)
from heatmap_ia.seleccion import ANCHO_PANEL, panel_lateral


def describir(nombre, x, y, orientacion="horizontal"):
    """Indicacion para el usuario segun como se ve la cancha (sin tildes: la ventana no las dibuja)."""
    if orientacion == "vertical":
        arco = "de ARRIBA (lejano)" if x > 0 else "de ABAJO (cercano)"
        banda = "IZQUIERDA" if y < 0 else "DERECHA"
    else:
        arco = "IZQUIERDO" if x < 0 else "DERECHO"
        banda = "LEJANA (arriba)" if y < 0 else "CERCANA (abajo)"
    tipo = nombre.split("_")[0] + ("_" + nombre.split("_")[1] if nombre.startswith("area") else "")
    sitio = "vertice interior (dentro de la cancha)" if nombre.endswith("_int") else "sobre la linea de fondo"
    return {"esq": f"Esquina del campo: arco {arco}, banda {banda}",
            "medio": f"Linea central tocando la banda {banda}",
            "centro": "Punto central del campo",
            "circ": f"Circulo central cortando la linea central, lado de la banda {banda}",
            "area_gr": f"Area GRANDE del arco {arco}: esquina del lado de la banda {banda}, {sitio}",
            "area_ch": f"Area CHICA del arco {arco}: esquina del lado de la banda {banda}, {sitio}",
            "penal": f"Punto penal del arco {arco}"}[tipo]


def esquema(x, y, orientacion, alto=220):
    """Mini cancha orientada como la camara, con el punto pedido en rojo."""
    vert = orientacion == "vertical"
    W, H = (int(alto * 68 / 105), alto) if vert else (alto, int(alto * 68 / 105))
    m = 10
    def px(X, Y):   # metros -> pixeles del esquema
        if vert:
            return int(m + (Y + 34) / 68 * W), int(m + (52.5 - X) / 105 * H)
        return int(m + (X + 52.5) / 105 * W), int(m + (Y + 34) / 68 * H)
    img = np.full((H + 2 * m, W + 2 * m, 3), (40, 110, 50), np.uint8)
    for seg in segmentos():
        P = [px(*q) for q in seg]
        for a_, b_ in zip(P[:-1], P[1:]):
            cv2.line(img, a_, b_, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.circle(img, px(x, y), 6, (0, 0, 255), -1)
    return img


def prediccion(hechos_uv, hechos_xy, x, y):
    """Pixel donde deberia estar (x, y) segun los puntos ya marcados, o None si aun no se puede
    (menos de 4 puntos o puntos casi en linea: la homografia seria arbitraria)."""
    if len(hechos_xy) < 4:
        return None
    X = np.asarray(hechos_xy, np.float32)
    if cv2.contourArea(cv2.convexHull(X)) < 150:      # m2: puntos casi en linea
        return None
    Hm, _ = cv2.findHomography(X, np.asarray(hechos_uv, np.float32))
    if Hm is None:
        return None
    q = Hm @ [x, y, 1.0]
    return None if q[2] <= 0 else (q[0] / q[2], q[1] / q[2])




def elegir(img, titulo, texto, escala, marcas=(), cruz=None, mini=None, teclas=()):
    """Muestra la imagen escalada con las instrucciones a la DERECHA (antes iban encima y tapaban
    parte de la cancha) y espera un clic. Devuelve ('ok',(u,v)) | ('saltar',) | ('salir',)."""
    interp = cv2.INTER_AREA if escala < 1 else cv2.INTER_CUBIC
    vis = cv2.resize(img, None, fx=escala, fy=escala, interpolation=interp)
    for mu, mv in marcas:
        cv2.circle(vis, (int(mu * escala), int(mv * escala)), 5, (0, 200, 0), -1, cv2.LINE_AA)
    if cruz is not None:
        cv2.drawMarker(vis, (int(cruz[0] * escala), int(cruz[1] * escala)), (0, 0, 255), cv2.MARKER_CROSS, 24, 1)
    alto = max(vis.shape[0], 600)
    lienzo = np.full((alto, vis.shape[1], 3), (229, 235, 230), np.uint8)
    lienzo[:vis.shape[0]] = vis
    leyenda = [((0, 200, 0), f"puntos ya marcados ({len(marcas)})")] if marcas else []
    lienzo = np.hstack([lienzo, panel_lateral(alto, titulo, texto, leyenda, mini, teclas)])
    estado = {}

    def cb(ev, x, y, flags, param):
        if ev == cv2.EVENT_LBUTTONDOWN and x < vis.shape[1] and y < vis.shape[0]:
            estado["pt"] = (x / escala, y / escala)

    cv2.namedWindow("marcar")
    cv2.setMouseCallback("marcar", cb)
    while True:
        cv2.imshow("marcar", lienzo)
        k = cv2.waitKey(20) & 0xFF
        if "pt" in estado:
            return ("ok", estado["pt"])
        if k == ord("s"):
            return ("saltar",)
        if k in (ord("q"), 27):
            return ("salir",)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--imagen", default="frame_1.png")
    ap.add_argument("--salida", default="landmarks.csv")
    ap.add_argument("--ventana", type=int, default=1600, help="ancho en pantalla del panorama")
    ap.add_argument("--orientacion", default="horizontal", choices=["horizontal", "vertical"],
                    help="horizontal: arcos a izquierda y derecha; vertical: arcos arriba y abajo")
    a = ap.parse_args()

    img = cv2.imread(a.imagen)
    if img is None:
        raise SystemExit(f"No se pudo leer la imagen: {a.imagen}")
    H, W = img.shape[:2]
    esc = (a.ventana - ANCHO_PANEL) / W

    hechos, marcas, xy = set(), [], []
    if os.path.exists(a.salida):
        with open(a.salida, newline="") as f:
            for r in csv.DictReader(f):
                hechos.add(r["nombre"])
                marcas.append((float(r["u"]), float(r["v"])))
                xy.append((float(r["x"]), float(r["y"])))
    nuevo = not os.path.exists(a.salida)
    n = len(LANDMARKS)
    with open(a.salida, "a", newline="") as f:
        w = csv.writer(f)
        if nuevo:
            w.writerow(["nombre", "u", "v", "x", "y"])
        for k, (nombre, x, y, _) in enumerate(LANDMARKS, 1):
            if nombre in hechos:
                continue
            hint = describir(nombre, x, y, a.orientacion)
            aprox = prediccion(marcas, xy, x, y)
            if aprox is not None and not (-0.03 * W < aprox[0] < 1.03 * W and -0.03 * H < aprox[1] < 1.03 * H):
                print(f"  [{k}/{n}] {nombre}: fuera de la imagen, se salta")
                continue
            mini = esquema(x, y, a.orientacion)
            r = elegir(img, f"Punto {k} de {n}", hint, esc, marcas, mini=mini,
                       teclas=["Clic: marcar el punto", "s: saltar (no se ve)", "q: terminar"])
            if r[0] == "salir":
                break
            if r[0] == "saltar":
                continue
            u0, v0 = r[1]
            x0 = int(np.clip(u0 - 100, 0, W - 200))
            y0 = int(np.clip(v0 - 100, 0, H - 200))
            r2 = elegir(img[y0:y0 + 200, x0:x0 + 200], "Ahora, exacto",
                        f"{hint}. Haz clic justo sobre el punto en esta vista ampliada.", 3.5,
                        cruz=(u0 - x0, v0 - y0), mini=mini,
                        teclas=["Clic: marcar exacto", "s: dejar el clic anterior", "q: terminar"])
            if r2[0] == "salir":
                break
            # elegir() ya devuelve coordenadas del recorte en pixeles originales (divide por la
            # escala internamente). Antes se dividia por 4 otra vez y cada punto quedaba
            # corrido ~75 px hacia arriba-izquierda (bug corregido 2026-11-25).
            u, v = (x0 + r2[1][0], y0 + r2[1][1]) if r2[0] == "ok" else (u0, v0)
            w.writerow([nombre, round(u, 2), round(v, 2), x, y])
            f.flush()
            marcas.append((u, v))
            xy.append((x, y))
    cv2.destroyAllWindows()
    print(f"Guardado en {a.salida}: {len(marcas)} puntos marcados de {n}.")


if __name__ == "__main__":
    main()
