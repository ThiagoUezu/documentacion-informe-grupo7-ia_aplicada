"""Pruebas rapidas (segundos, sin GPU ni video) de las piezas sin otra prueba automatica:
clasificador del partido, modelo fisico de camara, lectura segura del .npz y descriptores."""
import io
import tempfile
import zipfile
from pathlib import Path
import numpy as np

from heatmap_ia.adaptacion import ModeloJugador
from heatmap_ia.apariencia import Descriptor
from heatmap_ia.calibracion import ModeloCamara, Calibracion, _leer_npz_numerico

rng = np.random.default_rng(0)


def desc(centro):
    e = centro + rng.normal(0, 0.3, 128)
    return Descriptor(np.ones(384, np.float32) / 384, (e / np.linalg.norm(e)).astype(np.float32))


# 1) el clasificador separa al jugador de los demas y conserva lo confirmado por el usuario
yo, otro = rng.normal(0, 1, 128), rng.normal(0, 1, 128)
m = ModeloJugador()
for _ in range(8):
    m.agregar(desc(yo), [desc(otro) for _ in range(3)], origen="usuario")
assert m.listo
assert np.mean([m.prob(desc(yo)) for _ in range(20)]) > 0.8
assert np.mean([m.prob(desc(otro)) for _ in range(20)]) < 0.2
m.agregar(desc(otro), [], origen="auto")          # un ejemplo "auto" equivocado...
m.descartar_automaticos()                         # ...se descarta tras una correccion del usuario
assert all(o == "usuario" for _, o in m.pos) and len(m.pos) == 8
print("adaptacion OK")

# 2) camara fisica: metros -> pixeles -> metros vuelve al mismo punto
K = np.array([[1600., 0, 2048], [0, 1800, 540], [0, 0, 1]])
D = np.array([-0.06, 0.03, 0, 0])
Kn = np.array([[510., 0, 1983], [0, 580, 518], [0, 0, 1]])
H = np.array([[5.9, -22.6, 1664.5], [-0.08, -4.1, 412.1], [-8e-5, -0.0114, 1.0]])
cal = Calibracion(ModeloCamara(K, D, Kn, H, 4096, 1084), 4096, 1084, 2.0, 0)
X = np.array([[0.0, 0.0], [-30.0, 20.0], [40.0, -25.0]])
assert np.abs(cal.a_metros(cal.a_pixeles(X)) - X).max() < 0.01
print("camara fisica OK")

# 3) el lector de la camara lee numeros y se niega a des-serializar objetos (pickle)
with tempfile.TemporaryDirectory() as t:
    ruta = Path(t) / "cam.npz"
    with zipfile.ZipFile(ruta, "w") as z:
        for nombre, arr in (("K", K), ("obj", np.array([None, 1], dtype=object))):
            b = io.BytesIO()
            np.save(b, arr, allow_pickle=True)
            z.writestr(nombre + ".npy", b.getvalue())
    assert np.allclose(_leer_npz_numerico(ruta, "K"), K)
    try:
        _leer_npz_numerico(ruta, "obj")
        raise AssertionError("leyo un arreglo de objetos")
    except ValueError:
        pass
print("lectura segura OK")

# 3b) panorama cosido: cada mitad con su propia geometria -> la calibracion elige "por mitades"
U = np.c_[rng.uniform(100, 3740, 80), rng.uniform(600, 1400, 80)]
izq = U[:, 0] < 1920
Xc = np.where(izq[:, None], (U - [1920, 1000]) * [0.03, 0.08], (U - [1920, 1000]) * [0.025, 0.06] + [3, -2])
calp = Calibracion.desde_puntos(U, Xc, 3840, 1906)
assert calp.modelo.nombre.startswith("mitades") and calp.error_cv_m < 0.5, (calp.modelo.nombre, calp.error_cv_m)
sb = calp.sigma_bootstrap([[1000, 1000], [1000, 1880]])   # entre los puntos / extrapolando abajo
assert np.isfinite(sb).all() and sb[1] > sb[0] >= 0, sb
assert not cal.sigma_bootstrap([[2000, 600]]).any()        # camara fisica: sin recalibraciones
print("calibracion por mitades OK")

# 3c) filtro por cancha (camara alta): jugador si; fuera de la cancha, balon y punto central no
from heatmap_ia.deteccion import filtrar_cancha
a_m = lambda U: np.asarray(U, float) / 10 - [60, 40]          # 10 px por metro, cancha centrada en (600, 400)
cajas = np.array([[897, 392, 903, 400],        # jugador de 0.6 x 0.8 m en x=30
                  [597, 0, 603, 8],            # fuera: y=-39.2 m (> 34 + 0.75)
                  [1197, 392, 1203, 400],      # fuera: x=60 m (> 52.5 + 0.75)
                  [899, 398, 901, 400],        # balon: 0.2 m
                  [597, 392, 603, 400]])       # punto central
assert filtrar_cancha(cajas, a_m).tolist() == [True, False, False, False, False]
print("filtro por cancha OK")

# 4) mezclas de descriptores (las que hace el seguidor) conservan la forma
a, b = desc(yo), desc(otro)
c = 0.9 * a + 0.1 * b
assert c.hist.shape == a.hist.shape and c.emb.shape == a.emb.shape
print("TODO OK")
