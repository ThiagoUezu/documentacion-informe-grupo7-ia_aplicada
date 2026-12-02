"""Prueba del experimento de mapeo con una camara sintetica conocida."""
import importlib, subprocess, sys, numpy as np, pandas as pd, cv2
import comun as c, mapeo as m
lm04 = importlib.import_module("04_landmarks")
rng = np.random.default_rng(3)

# Camara verdadera: perspectiva + distorsion de barril
quad_m = np.float32([[-52.5,-34],[52.5,-34],[52.5,34],[-52.5,34]])
quad_px = np.float32([[500,170],[3600,170],[4050,650],[50,650]])
Htrue = cv2.getPerspectiveTransform(quad_m, quad_px)
def proyectar(X, k=0.03):
    ideal = cv2.perspectiveTransform(X.reshape(-1,1,2).astype(np.float32), Htrue).reshape(-1,2).astype(float)
    un = m.normalizar(ideal); r2 = (un**2).sum(1, keepdims=True)
    d = un * (1 + k*r2)
    return np.c_[d[:,0]*2048+2048, d[:,1]*540+540]

# Jugadores: 22 tracks, 300 frames, caminata aleatoria dentro del campo
filas = []
for tr in range(1, 23):
    p = rng.uniform([-45,-28],[45,28]); 
    for f in range(1, 301):
        p = np.clip(p + rng.normal(0, .15, 2), [-52,-33],[52,33])
        u, v = proyectar(p[None])[0] + rng.normal(0, 1, 2)
        filas.append(dict(frame=f, track_id=tr, bx=u-26, by=v-32, bw=52, bh=32,
                          px=round(p[0]/c.CELDA_X)*c.CELDA_X, py=round(p[1]/c.CELDA_Y)*c.CELDA_Y))
pd.DataFrame(filas).to_csv("fake_tracks.csv", index=False)
# Puntos de la cancha marcados con error de clic de 1.5 px
rows = []
for nombre, x, y, _ in lm04.LANDMARKS:
    u, v = proyectar(np.array([[x, y]]))[0] + rng.normal(0, 1.5, 2)
    rows.append((nombre, round(u,2), round(v,2), x, y))
pd.DataFrame(rows, columns=["nombre","u","v","x","y"]).to_csv("fake_landmarks.csv", index=False)
assert len(lm04.LANDMARKS) == 27 and len({n for n,*_ in lm04.LANDMARKS}) == 27

r = subprocess.run([sys.executable, "05_comparar_mapeos.py", "--csv", "fake_tracks.csv",
                    "--landmarks", "fake_landmarks.csv", "--objetivo", "11"], capture_output=True, text=True)
print(r.stdout[-2500:], r.stderr[-1500:])
assert r.returncode == 0
t = pd.read_csv("resultados_mapeo.csv").set_index("modelo")
print(t[["objetivo_rmse","lm_rmse"]])
assert t.loc["homografia+radial","lm_rmse"] < t.loc["homografia","lm_rmse"] * 0.6, "el modelo radial debe corregir la distorsion"
assert t.loc["homografia+radial","lm_rmse"] < 1.0
# guardar/cargar
d = dict(np.load("mapeo_ganador.npz", allow_pickle=True)); mod = m.cargar_modelo(d)
ref = pd.read_csv("fake_landmarks.csv")
pred = m.mapear(mod, ref[["u","v"]].to_numpy())
assert np.abs(pred - ref[["x","y"]].to_numpy()).max() < 3
print("MAPEO OK")

# 04_landmarks: con 4+ puntos repartidos predice donde esta cada punto (para saltar los que no se ven)
Hv = np.array([[0.0, 12.0, 960.0], [-14.0, 0.0, 540.0], [0.0, 0.004, 1.0]])   # camara vertical de prueba
P = lambda x, y: (lambda q: q[:2] / q[2])(Hv @ [x, y, 1.0])
xy4 = [(0, -34), (0, 34), (-36, -20.16), (-36, 20.16)]
pred = lm04.prediccion([P(*q) for q in xy4], xy4, -52.5, 0)
assert pred is not None and np.allclose(pred, P(-52.5, 0), atol=0.5)
assert lm04.prediccion([P(*q) for q in xy4[:3]], xy4[:3], 0, 0) is None              # 3 puntos: no predice
assert "ABAJO" in lm04.describir("penal_izq", -41.5, 0, "vertical") and "IZQUIERDO" in lm04.describir("penal_izq", -41.5, 0)
print("marcado OK")
