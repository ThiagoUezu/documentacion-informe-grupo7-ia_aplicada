"""Modelos de mapeo pixel -> cancha (metros) para el panorama de 4096x1080.

Tres familias, de menos a mas flexibles:
  Homografia          : supone camara sin distorsion (8 parametros).
  HomografiaRadial    : corrige distorsion radial (k1, k2) y luego aplica homografia.
  Polinomio(grado)    : ajuste libre; flexible dentro de los datos, puede fallar al
                        extrapolar fuera de la zona de calibracion (bordes del campo).
Todos trabajan con pixeles normalizados a [-1, 1] (ver `normalizar`).
"""
import cv2
import numpy as np
from scipy.optimize import least_squares

ANCHO, ALTO = 4096, 1080


def normalizar(U):
    """Pixeles (N, 2) -> coordenadas normalizadas centradas en la imagen."""
    U = np.asarray(U, float).reshape(-1, 2)
    return np.c_[(U[:, 0] - ANCHO / 2) / (ANCHO / 2), (U[:, 1] - ALTO / 2) / (ALTO / 2)]


class Homografia:
    nombre = "homografia"

    def fit(self, Un, X):
        H, _ = cv2.findHomography(np.asarray(Un, np.float64), np.asarray(X, np.float64), 0)
        if H is None:
            raise ValueError("no se pudo estimar la homografia")
        self.H = H
        return self

    def predict(self, Un):
        P = np.asarray(Un, np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(P, self.H).reshape(-1, 2)

    def to_arrays(self):
        return dict(tipo="homografia", H=self.H)


class HomografiaRadial:
    nombre = "homografia+radial"

    @staticmethod
    def _proy(p, Un):
        k1, k2 = p[0], p[1]
        h = np.r_[p[2:10], 1.0].reshape(3, 3)
        r2 = (Un ** 2).sum(1, keepdims=True)
        Ud = Un * (1 + k1 * r2 + k2 * r2 ** 2)
        P = np.c_[Ud, np.ones(len(Ud))] @ h.T
        return P[:, :2] / P[:, 2:3]

    def fit(self, Un, X):
        Un, X = np.asarray(Un, float), np.asarray(X, float)
        h0 = Homografia().fit(Un, X).H
        h0 = h0 / h0[2, 2]
        p0 = np.r_[0.0, 0.0, h0.ravel()[:8]]
        res = least_squares(lambda p: (self._proy(p, Un) - X).ravel(), p0,
                            loss="soft_l1", f_scale=1.0, x_scale="jac", max_nfev=300)
        self.p = res.x
        return self

    def predict(self, Un):
        return self._proy(self.p, np.asarray(Un, float).reshape(-1, 2))

    def to_arrays(self):
        return dict(tipo="homografia+radial", p=self.p)


class Polinomio:
    def __init__(self, grado=3):
        self.g = grado
        self.nombre = f"polinomio_{grado}"

    def _A(self, Un):
        u, v = Un[:, 0], Un[:, 1]
        return np.stack([u ** i * v ** j for i in range(self.g + 1)
                         for j in range(self.g + 1 - i)], axis=1)

    def fit(self, Un, X):
        self.C, *_ = np.linalg.lstsq(self._A(np.asarray(Un, float)), np.asarray(X, float), rcond=None)
        return self

    def predict(self, Un):
        return self._A(np.asarray(Un, float).reshape(-1, 2)) @ self.C

    def to_arrays(self):
        return dict(tipo=self.nombre, C=self.C, g=self.g)


def cargar_modelo(d):
    """Reconstruye un modelo desde el dict guardado con np.savez (to_arrays)."""
    tipo = str(d["tipo"])
    if tipo == "homografia":
        m = Homografia(); m.H = np.asarray(d["H"]); return m
    if tipo == "homografia+radial":
        m = HomografiaRadial(); m.p = np.asarray(d["p"]); return m
    if tipo.startswith("polinomio_"):
        m = Polinomio(int(d["g"])); m.C = np.asarray(d["C"]); return m
    raise ValueError(f"tipo de modelo desconocido: {tipo}")


def mapear(modelo, pixeles):
    """Pixeles (N, 2) del panorama -> metros de cancha (N, 2)."""
    return modelo.predict(normalizar(pixeles))


def modelos_a_comparar():
    return [Homografia(), HomografiaRadial(), Polinomio(3), Polinomio(4)]
