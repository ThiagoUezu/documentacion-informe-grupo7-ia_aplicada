"""Pruebas con datos sinteticos (sin GPU ni dataset real)."""
import json, os, subprocess, sys, numpy as np, pandas as pd, cv2
import comun as c
import importlib
m3 = importlib.import_module("03_prueba_deteccion")
rng = np.random.default_rng(0)

# ---- comun.py ----
N = 1500
t = np.arange(N) / c.FPS
xt = 30*np.sin(t/20); yt = 15*np.sin(t/13)           # trayectoria "real" suave
xq = np.round(xt/c.CELDA_X)*c.CELDA_X; yq = np.round(yt/c.CELDA_Y)*c.CELDA_Y
rng2 = np.random.default_rng(1)
xq = np.round((xt + rng2.normal(0, .3, N))/c.CELDA_X)*c.CELDA_X; yq = np.round((yt + rng2.normal(0, .3, N))/c.CELDA_Y)*c.CELDA_Y
dv = {w: c.distancia(*c.suavizar(xq, yq, w)) for w in (0, .5, 1, 2, 3)}
dsg = {w: c.distancia(*c.suavizar(xq, yq, w, "savgol")) for w in (.5, 1, 2, 3)}
print("savgol:", {k: round(v,1) for k,v in dsg.items()})
vals = [dv[w] for w in (0, .5, 1, 2, 3)]
assert all(a >= b - 1e-9 for a, b in zip(vals, vals[1:])), "gauss debe ser monotono"
real = c.distancia(xt, yt)
print("distancia real", round(real,1), "| segun ventana", {k: round(v,1) for k,v in dv.items()})
assert abs(dv[2]-real) < abs(dv[0]-real)
H = c.mapa_calor(xq, yq); assert abs(H.sum()-1) < 1e-9 and H.shape == (124, 84)
s = c.similitud_mapas(H, H); assert abs(s["corr"]-1) < 1e-9 and abs(s["interseccion"]-1) < 1e-9
H2 = c.mapa_calor(xq+10, yq); assert c.similitud_mapas(H, H2)["interseccion"] < 0.95
xq0 = np.round(xt/c.CELDA_X)*c.CELDA_X; yq0 = np.round(yt/c.CELDA_Y)*c.CELDA_Y
e = c.error_posicion(np.c_[xq0, yq0], np.c_[xt, yt]); print("error por cuantizacion pura (m):", {k: round(v,2) for k,v in e.items()})
assert 0.3 < e["rmse"] < 0.45         # coherente con ~0.36 m teorico (celda/sqrt(12))
c.figura_mapa(H, "test", "t_heat.png")
df = pd.DataFrame(dict(frame=np.arange(1, N+1), track_id=11, px=xq, py=yq)).drop(index=[10])
x, y, falt = c.serie_jugador(df, 11, N); assert falt == 1 and len(x) == N and np.isfinite(x).all()
b = np.array([[0,0,10,10],[1,1,11,11],[50,50,60,60]], float)
from heatmap_ia.deteccion import nms
assert list(nms(b, np.array([.9,.8,.7]), .5)) == [0, 2]
print("comun.py OK")

# ---- 03: funciones puras ----
assert m3.posiciones_mosaicos(4096, 1280, 960) == [0, 960, 1920, 2816]
assert m3.posiciones_mosaicos(1000, 1280, 960) == [0]
gt = pd.DataFrame(dict(bx=[200, 1254, 2550, 3900], by=[300, 400, 350, 500], bw=52, bh=32))
gt["frame"] = 1
roi = m3.roi_vertical(gt.assign(by=gt.by - 32), 100, 40); print("roi", roi)
img = np.zeros((1080, 4096, 3), np.uint8)
y0, y1 = roi
def predecir(im, imgsz):
    """Simula YOLO: ve a cada jugador completo si cae entero en la ventana; si el
    mosaico lo corta, devuelve una caja parcial (lo que haria un detector real)."""
    ox = predecir.offset
    H, W = im.shape[:2]; B, S = [], []
    for p in gt.itertuples():
        cx, fy = p.bx + p.bw/2, p.by + p.bh
        x1, x2, yy2, yy1 = cx-12-ox, cx+12-ox, fy-y0, fy-50-y0
        if x2 < 0 or x1 > W: continue
        B.append([max(x1,0), max(yy1,0), min(x2,W), yy2]); S.append(.9)
    return np.array(B).reshape(-1,4), np.array(S)
# adaptador: el mock necesita saber el desplazamiento x del mosaico -> se deduce
def predecir_wrap(im, imgsz):
    if im.shape[1] == 4096: predecir.offset = 0
    return predecir(im, imgsz)
orig = m3.posiciones_mosaicos
# mosaicos: fijamos offset segun orden de llamada
xs = orig(4096, 1280, 960); it = iter(xs)
def predecir_t(im, imgsz):
    predecir.offset = next(it) if im.shape[1] == 1280 else 0
    return predecir(im, imgsz)
boxes, sc = m3.detectar(predecir_t, img, roi, tile=1280, stride=960)
r = m3.evaluar(boxes, gt, 50)
print("mosaicos:", r["encontrados"], "/", r["total"], "| detecciones", len(boxes), "| err px", round(r["err_mediano_px"],1))
assert r["encontrados"] == 4 and len(boxes) == 4, "el filtro de bordes/NMS no elimino duplicados o parciales"
predecir.offset = 0
boxes2, _ = m3.detectar(predecir_wrap, img, roi, imgsz_banda=1920)
assert m3.evaluar(boxes2, gt, 50)["encontrados"] == 4
dentro = m3.casco_campo(pd.concat([gt]*30, ignore_index=True)); assert dentro((1500, 400)) and not dentro((1500, 900))
print("03 funciones OK")

# ---- 01: JSON y video sinteticos ----
NF, W, Hh = 120, 4096, 1080
info = dict(name="TEST", frame_rate=25, seq_length=NF)
anns = []
for f in range(1, NF+1):
    anns.append(dict(id=f"x{f}P", image_id=f"3916{f:06d}", supercategory="pitch", lines={}))
    for k in range(22):
        px = (k-11)*4.0 + f*0.1; py = (k%5-2)*6.0
        anns.append(dict(id=f"{f}{k}", image_id=f"3916{f:06d}", track_id=k+1, supercategory="object",
            attributes=dict(role="player", jersey=str(k), team="left" if k < 11 else "right"),
            bbox_image=dict(x=int(2048+px*35), y=int(300+py*8), w=52, h=32),
            bbox_pitch=dict(x_bottom_middle=px, y_bottom_middle=py)))
json.dump(dict(info=info, images=[dict(image_id=f"3916{f:06d}") for f in range(1, NF+1)], annotations=anns), open("fake.json","w"))
vw = cv2.VideoWriter("fake.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 25, (W, Hh))
for f in range(NF): vw.write(np.full((Hh, W, 3), 60, np.uint8))
vw.release()
res = subprocess.run([sys.executable, "01_extraer_datos.py", "--json", "fake.json", "--video", "fake.mp4",
                      "--frames", str(NF), "--track", "5", "--salida", "fake.csv", "--sobrescribir"], capture_output=True, text=True)
print(res.stdout[-700:], res.stderr[-500:])
assert res.returncode == 0 and os.path.exists("fake.csv") and os.path.exists("recorte_frame1.png")
res = subprocess.run([sys.executable, "02_referencia.py", "--csv", "fake.csv", "--track", "5",
                      "--frames", str(NF), "--ventana", "0.5"], capture_output=True, text=True)
print(res.stdout[-600:], res.stderr[-600:])
assert res.returncode == 0 and os.path.exists("heatmap_referencia_t5.png")
print("TODO OK")
