"""Funciones compartidas del proyecto "Mapa de calor de un jugador".

Convenciones (verificadas con los datos de SoccerTrack v2, partido 128058):
- frame: entero desde 1 (frame n del JSON = indice n-1 al leer el video en orden).
- Coordenadas de cancha en metros, origen en el centro. x positivo = derecha del
  video; y positivo = parte INFERIOR del video.
- Las posiciones de referencia estan cuantizadas en una cuadricula de
  1.05 x 0.68 m (supuesto: 100 x 100 celdas sobre una cancha de 105 x 68 m).
"""
import numpy as np
from matplotlib.patches import Circle
from scipy.signal import savgol_filter
from scipy.ndimage import gaussian_filter, gaussian_filter1d

FPS = 25
LARGO, ANCHO = 105.0, 68.0
CELDA_X, CELDA_Y = LARGO / 100, ANCHO / 100
XR, YR = 62, 42  # margen del mapa: hay jugadores fuera de la cancha (hasta x=59.9)


def serie_jugador(df, track_id, n_frames):
    """Devuelve (x, y, n_faltantes) del jugador en los frames 1..n_frames.
    Si faltan frames los interpola linealmente y lo informa."""
    g = df[df.track_id == track_id].drop_duplicates("frame").set_index("frame").sort_index()
    if g.empty:
        raise ValueError(f"track_id {track_id} no existe en el CSV")
    faltantes = n_frames - g.index.isin(range(1, n_frames + 1)).sum()
    g = g.reindex(range(1, n_frames + 1))
    xy = g[["px", "py"]].interpolate(limit_direction="both")
    return xy.px.to_numpy(float), xy.py.to_numpy(float), int(faltantes)


def ventana_impar(segundos):
    w = int(round(segundos * FPS))
    return w if w % 2 == 1 else w + 1


def suavizar(x, y, segundos=2.0, metodo="gauss"):
    """Suaviza la trayectoria. segundos = ancho total de la ventana (0 = sin suavizar).
    - "gauss" (por defecto): filtro gaussiano con sigma = segundos/4. Al ser un promedio
      con pesos positivos NUNCA aumenta el largo de la trayectoria, asi que la distancia
      baja de forma monotona al ampliar la ventana.
    - "savgol": Savitzky-Golay de orden 2. Conserva mejor los picos de velocidad, pero
      tiene lobulos negativos y sobre datos en escalera puede inflar la distancia.
    La MISMA ventana y metodo deben usarse en referencia y sistema."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if segundos <= 0:
        return x, y
    if metodo == "gauss":
        sigma = segundos * FPS / 4
        return (gaussian_filter1d(x, sigma, mode="nearest"),
                gaussian_filter1d(y, sigma, mode="nearest"))
    if metodo == "savgol":
        w = ventana_impar(segundos)
        if w >= len(x):
            raise ValueError("ventana mayor que la serie")
        return savgol_filter(x, w, 2), savgol_filter(y, w, 2)
    raise ValueError(f"metodo desconocido: {metodo}")


def distancia(x, y):
    return float(np.hypot(np.diff(x), np.diff(y)).sum())


def mapa_calor(x, y, sigma_m=3.0):
    """Densidad de ocupacion normalizada (suma 1), bins de 1 m, forma (2*XR, 2*YR)."""
    x, y = np.asarray(x), np.asarray(y)
    fuera = float(np.mean((np.abs(x) > XR) | (np.abs(y) > YR)))
    if fuera > 0:
        print(f"  [aviso] {fuera:.2%} de las posiciones quedan fuera del mapa")
    H, _, _ = np.histogram2d(x, y, bins=[2 * XR, 2 * YR], range=[[-XR, XR], [-YR, YR]])
    H = gaussian_filter(H, sigma_m)
    s = H.sum()
    return H / s if s > 0 else H


def similitud_mapas(A, B):
    """corr: correlacion de Pearson. interseccion: sum(min(A,B)), 1 = identicos."""
    return dict(corr=float(np.corrcoef(A.ravel(), B.ravel())[0, 1]),
                interseccion=float(np.minimum(A, B).sum()))


def error_posicion(est, ref):
    """est, ref: arrays (N, 2) en metros. Estadisticos del error euclidiano."""
    d = np.linalg.norm(np.asarray(est) - np.asarray(ref), axis=1)
    return dict(media=float(d.mean()), mediana=float(np.median(d)),
                p90=float(np.percentile(d, 90)), rmse=float(np.sqrt((d ** 2).mean())))


CESPED, CESPED_2, CAL = "#1d5230", "#225c37", "#eef3ea"


def cesped(ax, franjas=12):
    """Fondo de cesped con franjas de corte (solo estetico)."""
    from matplotlib.patches import Rectangle
    ax.set_facecolor("#194a2b")
    w = LARGO / franjas
    for i in range(franjas):
        ax.add_patch(Rectangle((-LARGO / 2 + i * w, -ANCHO / 2), w, ANCHO, lw=0, zorder=0,
                               color=CESPED if i % 2 else CESPED_2))


def dibujar_cancha(ax, color=CAL):
    """Lineas reglamentarias de una cancha de 105 x 68 m."""
    from matplotlib.patches import Arc
    k = dict(color=color, lw=1.3, alpha=0.9, zorder=3)
    ax.plot([-52.5, 52.5, 52.5, -52.5, -52.5], [-34, -34, 34, 34, -34], **k)
    ax.plot([0, 0], [-34, 34], **k)
    ax.add_patch(Circle((0, 0), 9.15, fill=False, **k))
    ax.add_patch(Circle((0, 0), 0.35, color=color, zorder=3))
    for s in (-1, 1):
        ax.plot([s * 52.5, s * 36, s * 36, s * 52.5], [-20.16, -20.16, 20.16, 20.16], **k)
        ax.plot([s * 52.5, s * 47, s * 47, s * 52.5], [-9.16, -9.16, 9.16, 9.16], **k)
        ax.plot([s * 52.5, s * 54.5, s * 54.5, s * 52.5], [-3.66, -3.66, 3.66, 3.66], **k)   # arco
        ax.add_patch(Circle((s * 41.5, 0), 0.35, color=color, zorder=3))                    # penal
        t = 126.87 if s > 0 else -53.13
        ax.add_patch(Arc((s * 41.5, 0), 18.3, 18.3, theta1=t, theta2=t + 106.26, **k))


def calor_cmap():
    """Escala de calor sobre cesped: amarillo palido -> naranja -> rojo -> granate."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("calor", ["#fff1a8", "#ffc145", "#ff7b29", "#e0302b", "#7d0a2a"])


def figura_mapa(H, titulo, ruta=None, ax=None):
    """Mapa de calor sobre la cancha, con la orientacion del video (y positivo hacia abajo).
    Se dibuja la densidad tal cual (bins de 1 m); solo cambia la presentacion."""
    import matplotlib.pyplot as plt
    propia = ax is None
    if propia:
        _, ax = plt.subplots(figsize=(10, 6.5))
    cesped(ax)
    Hn = H.T / H.max() if H.max() > 0 else H.T
    rgba = calor_cmap()(Hn)
    rgba[..., 3] = np.clip(1.6 * Hn, 0, 0.95) ** 0.8   # continuo, sin umbral: la presencia baja tambien se ve
    ax.imshow(rgba, origin="lower", extent=[-XR, XR, -YR, YR], interpolation="bilinear", zorder=2)
    dibujar_cancha(ax)
    ax.set_xlim(-60, 60)
    ax.set_ylim(40, -40)  # invertido: y positivo hacia abajo, como el video
    ax.set_aspect("equal")
    ax.set_xticks([]), ax.set_yticks([])     # el margen sigue siendo cesped (jugadores fuera de la linea)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.plot([-56, -46], [37.8, 37.8], color=CAL, lw=2.5, solid_capstyle="butt", zorder=5)   # escala
    ax.text(-51, 36.9, "10 m", color=CAL, ha="center", va="bottom", fontsize=9, zorder=5)
    ax.set_title(titulo)
    if propia and ruta:
        plt.savefig(ruta, dpi=150, bbox_inches="tight")
        plt.close()
    return ax

