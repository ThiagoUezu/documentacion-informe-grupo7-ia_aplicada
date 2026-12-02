"""Prueba de extremo a extremo del programa con videos SINTETICOS (verdad exacta conocida).

Se genera un partido falso: cancha con textura y lineas vista en perspectiva, 2 equipos,
el jugador objetivo y un companero de su mismo equipo que se le cruza. El "detector" es
un umbral de color (sin IA) para poder probar sin GPU; todo lo demas (seguimiento,
calibracion, movimiento de camara, incertidumbre, mapa) es el codigo real.

Casos: camara fija y camara que hace paneo + zoom (como una transmision de TV).
Uso:  python test_pipeline.py
"""
import tempfile
from pathlib import Path
import cv2
import numpy as np
from heatmap_ia import cancha, pipeline as pl
from heatmap_ia.calibracion import Calibracion
from heatmap_ia.mapa import mapa_calor
from heatmap_ia.video import Video

W, H, FPS = 1280, 720, 25
rng = np.random.default_rng(7)
T = np.array([[10, 0, 600], [0, 10, 400], [0, 0, 1.0]])   # metros -> pixeles de la textura


def textura():
    img = np.zeros((800, 1200, 3), np.uint8)
    img[:] = (40, 120, 40)
    for i in range(0, 1200, 100):                    # franjas de corte de cesped
        img[:, i:i + 50] = (45, 135, 45)
    ruido = rng.normal(0, 14, img.shape[:2])
    img = np.clip(img + ruido[..., None], 0, 255).astype(np.uint8)
    for seg in cancha.segmentos():
        P = (np.c_[np.asarray(seg), np.ones(len(seg))] @ T.T)[:, :2]
        cv2.polylines(img, [np.int32(P)], False, (240, 240, 240), 2)
    # carteles alrededor (en la realidad: publicidad / gradas) -> rasgos para el flujo optico
    for x in range(30, 1170, 60):
        cv2.rectangle(img, (x, 25), (x + 40, 45), tuple(int(c) for c in rng.integers(0, 255, 3)), -1)
        cv2.rectangle(img, (x, 755), (x + 40, 775), tuple(int(c) for c in rng.integers(0, 255, 3)), -1)
    return img


def camara(t, movil):
    quad = np.float32([[-52.5, -34], [52.5, -34], [52.5, 34], [-52.5, 34]])
    if not movil:
        dst = np.float32([[300, 150], [980, 150], [1250, 650], [30, 650]])
        return cv2.getPerspectiveTransform(quad, dst)
    dst = np.float32([[-120, 70], [1400, 70], [1800, 740], [-520, 740]])   # zoom: se ve ~70% del ancho
    Hc = cv2.getPerspectiveTransform(quad, dst)
    pan = 420 * np.sin(t / 9.0)
    return np.array([[1, 0, pan], [0, 1, 0], [0, 0, 1.0]]) @ Hc


def proyectar(Hc, X):
    P = np.c_[np.atleast_2d(X), np.ones(len(np.atleast_2d(X)))] @ Hc.T
    return P[:, :2] / P[:, 2:3]


def trayectorias(n):
    t = np.arange(n) / FPS
    obj = np.c_[22 * np.sin(t / 6) - 5, 14 * np.sin(t / 4.3)]
    rival_mismo_equipo = np.c_[-22 * np.sin(t / 6) - 5, 14 * np.sin(t / 4.3) + 2.5]   # se cruzan en t~18.8 s
    otros = []
    for k in range(18):
        p0 = rng.uniform([-45, -28], [45, 28])
        a, f = rng.uniform(4, 12, 2), rng.uniform(0.1, 0.3, 2)
        otros.append(np.c_[p0[0] + a[0] * np.sin(f[0] * t + k), p0[1] + a[1] * np.cos(f[1] * t + k)])
    return obj, rival_mismo_equipo, otros


def render(ruta, n, movil):
    tex = textura()
    obj, comp, otros = trayectorias(n)
    jugadores = [(obj, (30, 30, 220)), (comp, (30, 30, 220))] + \
                [(o, (30, 30, 220) if k < 8 else (220, 90, 20)) for k, o in enumerate(otros)]
    vw = cv2.VideoWriter(str(ruta), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for i in range(n):
        Hc = camara(i / FPS, movil)
        img = cv2.warpPerspective(tex, Hc @ np.linalg.inv(T), (W, H), borderValue=(60, 60, 60))
        orden = sorted(jugadores, key=lambda j: j[0][i, 1])          # los lejanos primero
        for tr, col in orden:
            u, v = proyectar(Hc, tr[i])[0]
            esc = np.hypot(*((proyectar(Hc, tr[i] + [0.5, 0]) - proyectar(Hc, tr[i] - [0.5, 0]))[0]))
            h = max(16, 1.9 * esc * 1.8)   # algo exagerado: a 1280 px los jugadores reales miden ~20-60 px
            w = 0.42 * h
            x1, y1 = int(u - w / 2), int(v - h)
            cv2.rectangle(img, (x1, y1), (int(u + w / 2), int(v - 0.45 * h)), col, -1)       # camiseta
            cv2.rectangle(img, (x1, int(v - 0.45 * h)), (int(u + w / 2), int(v)), (8, 8, 8), -1)  # short/piernas
        vw.write(img)
    vw.release()
    return obj


class DetectorColor:
    """Detector sin IA para la prueba: manchas que no son cesped ni lineas blancas."""

    def detectar(self, img):
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        verde = (hsv[..., 0] >= 35) & (hsv[..., 0] <= 85) & (hsv[..., 2] > 40)   # en negro el tono es ruido
        blanco = (hsv[..., 1] < 50) & (hsv[..., 2] > 150)
        mask = (~verde & ~blanco & ((hsv[..., 1] > 120) | (hsv[..., 2] < 75))).astype(np.uint8) * 255
        mask[:, :] = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, _, st, _ = cv2.connectedComponentsWithStats(mask)
        B = []
        for k in range(1, n):
            x, y, w, h, a = st[k]
            if a >= 30 and 1.0 < h / max(w, 1) < 6:   # los carteles son anchos: los descarta el aspecto
                B.append([x, y, x + w, y + h])
        B = np.array(B, float).reshape(-1, 4)
        return B, np.full(len(B), 0.9)


def calibracion_marcada(Hc, solo_hom):
    """Simula al usuario marcando los puntos visibles (error de clic ~1.5 px)."""
    U, X = [], []
    for _, x, y, _ in cancha.LANDMARKS:
        u, v = proyectar(Hc, [x, y])[0]
        if 5 < u < W - 5 and 5 < v < H - 5:
            U.append([u, v] + rng.normal(0, 1.5, 2))
            X.append([x, y])
    return Calibracion.desde_puntos(U, X, W, H, solo_homografia=solo_hom)


def caso(movil, segundos=40):
    n = segundos * FPS
    with tempfile.TemporaryDirectory() as tmp:
        ruta = Path(tmp) / "sintetico.mp4"
        obj = render(ruta, n, movil)
        vid = Video(str(ruta))
        i0 = 4 * FPS   # el usuario elige al jugador en t=4 s, cuando se ve separado del resto
        cal = calibracion_marcada(camara(i0 / FPS, movil), solo_hom=movil)   # calibra ESE frame
        cfg = pl.Config(inicio=i0 + 1, cada=5, camara="auto")
        punto = proyectar(camara(i0 / FPS, movil), obj[i0])[0] - [0, 10]   # "clic" sobre el jugador
        df = pl.seguir(vid, DetectorColor(), cal, cfg, punto=punto, log=lambda *a: None)
        limpio = pl.limpiar(df, FPS, cfg)
        _, met = pl.generar(limpio, FPS, cfg, Path(tmp) / "out", "prueba", recorte=df.attrs["recorte"])
        assert df.attrs["recorte"].size and (Path(tmp) / "out" / "jugador.png").exists()   # foto en la lamina
    v = limpio[limpio.valida]
    verdad = obj[v.frame.to_numpy() - 1]
    err = np.hypot(v.x_suave - verdad[:, 0], v.y_suave - verdad[:, 1])
    Hv = mapa_calor(obj[i0::5, 0], obj[i0::5, 1])
    He = mapa_calor(v.x_suave, v.y_suave, v.sigma_m, v.confianza)
    corr = np.corrcoef(Hv.ravel(), He.ravel())[0, 1]
    inter = np.minimum(Hv, He).sum()
    cubierto = float(np.mean(err <= 2 * v.sigma_m.to_numpy() + 0.5))
    d_real = pl.distancia_m(v.assign(x=verdad[:, 0], y=verdad[:, 1]), cfg.max_hueco_s)   # mismos cuadros, misma regla
    assert abs(met["distancia_m"] - d_real) <= 0.15 * d_real + 5, f"distancia {met['distancia_m']} vs real {d_real:.0f} m"
    print(f"[{'MOVIL' if movil else 'FIJA '}] distancia {met['distancia_m']} m (real {d_real:.0f}) | camara detectada={df.attrs['camara']} | cobertura "
          f"{met['cobertura_pct']}% | error real mediano {np.median(err):.2f} m (p90 {np.percentile(err, 90):.2f}) | "
          f"error ESTIMADO mediano {met['error_mediano_m']} m | real<=2*sigma: {cubierto:.0%} | "
          f"mapa corr {corr:.3f} intersec {inter:.3f} | calidad {met['calidad']}")
    return df.attrs["camara"], met, np.median(err), corr, cubierto


if __name__ == "__main__":
    cam, met, e, corr, cub = caso(movil=False)
    assert cam == "fija", "debe detectar que la camara no se mueve"
    assert met["cobertura_pct"] > 85 and e < 1.0 and corr > 0.9, "camara fija: precision insuficiente"
    assert cub > 0.8, "el error estimado debe cubrir al error real"

    cam, met, e, corr, cub = caso(movil=True)
    assert cam == "movil"
    assert met["cobertura_pct"] > 75 and e < 2.5 and corr > 0.8, "camara movil: precision insuficiente"
    assert cub > 0.7, "el error estimado debe cubrir al error real"
    print("PIPELINE OK")
