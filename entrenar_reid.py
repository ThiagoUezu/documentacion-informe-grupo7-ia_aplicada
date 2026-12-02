"""ENTRENAMIENTO 3 - Re-identificacion aprendida (distinguir jugadores, tambien del mismo equipo).

El cuello de botella del programa es la IDENTIDAD: con jugadores de 25-50 px, el histograma
de color separa equipos pero no compañeros (ver validar_varios.py). Aqui se entrena una red
pequeña (heatmap_ia/reid.py) que convierte cada recorte de jugador en un vector; el mismo
jugador queda cerca y jugadores distintos, lejos.

Datos (sin anotar nada a mano): la referencia de SoccerTrack trae el track_id de cada jugador.
Los recortes se toman de las cajas del PROPIO detector (YOLO) emparejadas sin ambigüedad con
la referencia, para que el modelo vea exactamente lo que vera en uso.

Separacion de datos (para medir honestamente):
  - entrenamiento : frames de --csv (p. ej. 7501-45317), salvo el ultimo 15% en el tiempo
  - ajuste        : ese ultimo 15% (elige como mezclar color + embedding; no entrena la red)
  - validacion    : frames de --csv-val (1-7500, los que usa evaluar_pipeline.py): solo medir
  - --excluir     : jugadores que la red NO ve al entrenar -> mide si generaliza a jugadores nuevos

Uso:
  python entrenar_reid.py --csv tracks_entreno.csv --csv-val tracks_5min.csv --excluir 5,10,31,22 \
      --salida modelos/reid_sin4.pt        # experimento: generalizacion a jugadores no vistos
  python entrenar_reid.py --csv tracks_entreno.csv --csv-val tracks_5min.csv --salida modelos/reid.pt

Resultado: modelos/reid.pt (mapa_calor.py lo usa automaticamente si existe; --sin-reid para no).
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from heatmap_ia import reid, apariencia as ap
from heatmap_ia.video import Video
from heatmap_ia.deteccion import DetectorYOLO, pies

RAIZ = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# 1) Recortes etiquetados
# ---------------------------------------------------------------------------

def emparejar(boxes, gt, max_px=20.0):
    """Detecciones que corresponden SIN ambigüedad a un jugador de la referencia.
    Devuelve lista de (indice_deteccion, fila_gt)."""
    if not len(boxes) or gt.empty:
        return []
    G = np.c_[gt.bx + gt.bw / 2, gt.by + gt.bh]
    P = pies(boxes)
    D = np.linalg.norm(G[:, None] - P[None], axis=2)            # (gt, det)
    Dg = np.where(D < max_px, D, 1e6)
    out = []
    for a, b in zip(*linear_sum_assignment(Dg)):
        if D[a, b] >= max_px:
            continue
        col = np.sort(D[:, b])
        if len(col) > 1 and col[1] < max(1.5 * col[0], 15.0):   # otro jugador casi igual de cerca
            continue
        x1, y1, x2, y2 = boxes[b]
        dentro = ((G[:, 0] >= x1) & (G[:, 0] <= x2) & (G[:, 1] >= y1) & (G[:, 1] <= y2 + 5)).sum()
        if dentro >= 2:                                           # caja con dos jugadores
            continue
        out.append((b, gt.iloc[a]))
    return out


def extraer_recortes(video, csv, cada, detector, ruta_cache):
    ruta_cache = Path(ruta_cache)
    if ruta_cache.exists():
        z = np.load(ruta_cache, allow_pickle=False)
        print(f"  (cache) {ruta_cache}: {len(z['ids'])} recortes")
        return {k: z[k] for k in z.files}
    ref = pd.read_csv(csv).dropna(subset=["bx", "by", "bw", "bh"])
    vid = Video(video)
    pv = ref.by + ref.bh
    roi = (max(0, int(pv.min() - 100)), min(vid.alto, int(pv.max() + 40)))
    det = DetectorYOLO(detector, conf=0.2, roi=roi)
    f0, f1 = int(ref.frame.min()), int(ref.frame.max())
    por_frame = dict(tuple(ref.groupby("frame")))
    R, H, ids, team, frames, fu, fv, alto = [], [], [], [], [], [], [], []
    t0 = time.time()
    for n, (fr, img) in enumerate(vid.frames(f0, f1, cada)):
        gt = por_frame.get(fr)
        if gt is None:
            continue
        boxes, _ = det.detectar(img)
        for b, g in emparejar(boxes, gt):
            c = reid.recorte(img, boxes[b])
            h = ap.descriptor(img, boxes[b])
            if c is None or h is None:
                continue
            R.append(c), H.append(h), ids.append(int(g.track_id)), team.append(str(g.team))
            frames.append(fr), fu.append(float(g.bx + g.bw / 2)), fv.append(float(g.by + g.bh))
            alto.append(float(boxes[b, 3] - boxes[b, 1]))
        if n % 100 == 0:
            print(f"  frame {fr} ({n} frames, {len(ids)} recortes, {time.time() - t0:.0f} s)", flush=True)
    d = dict(recortes=np.array(R, np.uint8), hist=np.array(H, np.float32), ids=np.array(ids),
             team=np.array(team), frame=np.array(frames), fu=np.array(fu), fv=np.array(fv),
             alto=np.array(alto, np.float32))
    ruta_cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ruta_cache, **d)
    print(f"  {len(ids)} recortes de {len(set(ids))} jugadores -> {ruta_cache}")
    return d


# ---------------------------------------------------------------------------
# 2) Entrenamiento (perdida de clase + tripletas "batch-hard")
# ---------------------------------------------------------------------------

def aumentar(x):
    """Aumento barato en GPU: espejo, desplazamiento/escala leve, brillo/contraste. (Gamma, color
    por canal y grises se probaron el 2026-11-27 para la noche de 117092: +6 pts de noche, -1 a -3
    de dia; no adoptado, ver README.)"""
    import torch
    import torch.nn.functional as F
    n = x.shape[0]
    flip = torch.rand(n, device=x.device) < 0.5
    x = torch.where(flip[:, None, None, None], torch.flip(x, dims=[3]), x)
    s = 1 + (torch.rand(n, device=x.device) - 0.5) * 0.2
    tx = (torch.rand(n, device=x.device) - 0.5) * 0.15
    ty = (torch.rand(n, device=x.device) - 0.5) * 0.10
    th = torch.zeros(n, 2, 3, device=x.device)
    th[:, 0, 0], th[:, 1, 1], th[:, 0, 2], th[:, 1, 2] = s, s, tx, ty
    x = F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), padding_mode="border",
                      align_corners=False)
    b = (torch.rand(n, 1, 1, 1, device=x.device) - 0.5) * 0.4
    c = 1 + (torch.rand(n, 1, 1, 1, device=x.device) - 0.5) * 0.4
    return x * c + b


def triplete_dificil(e, y, margen=0.3):
    import torch
    e = torch.nn.functional.normalize(e, dim=1)
    D = 1 - e @ e.T
    mismo = y[:, None] == y[None]
    pos = (D * mismo.float()).max(1).values
    neg = (D + mismo.float() * 4).min(1).values
    return torch.relu(pos - neg + margen).mean()


def entrenar(d, sel, epocas, semilla=0):
    import torch
    torch.manual_seed(semilla)
    rng = np.random.default_rng(semilla)
    ids = d["ids"][sel]
    clases = np.unique(ids)
    mapa = {c: i for i, c in enumerate(clases)}
    y_all = np.array([mapa[v] for v in ids])
    X = reid.a_tensor(d["recortes"][sel])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    modelo = reid.red(len(clases)).to(dev)
    modelo.vector_bn = True
    opt = torch.optim.AdamW(modelo.parameters(), lr=1e-3, weight_decay=5e-4)
    P, K, it_ep = min(16, len(clases)), 4, 250
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=epocas * it_ep)
    ce = torch.nn.CrossEntropyLoss(label_smoothing=0.1)
    por_clase = [np.nonzero(y_all == i)[0] for i in range(len(clases))]
    for ep in range(epocas):
        modelo.train()
        tot = 0.0
        for _ in range(it_ep):
            cs = rng.choice(len(clases), P, replace=False)
            idx = np.concatenate([rng.choice(por_clase[c], K, replace=len(por_clase[c]) < K) for c in cs])
            xb = aumentar(X[idx].to(dev))
            yb = torch.as_tensor(y_all[idx], device=dev)
            f = modelo.bn(modelo.emb(modelo.f(xb)))   # tripleta sobre el vector que se usa: sin esto,
            loss = ce(modelo.cls(f), yb) + triplete_dificil(f, yb)   # con 2-3 partidos colapsaba
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        print(f"  epoca {ep + 1}/{epocas}: perdida {tot / it_ep:.3f}", flush=True)
    return modelo, [int(c) for c in clases]


def embeddings(modelo, recortes, lote=512):
    import torch
    dev = next(modelo.parameters()).device
    modelo.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(recortes), lote):
            out.append(reid.vector(modelo, reid.a_tensor(recortes[i:i + lote]).to(dev)).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, reid.DIM), np.float32)


# ---------------------------------------------------------------------------
# 3) Medicion: la decision que toma el seguidor
# ---------------------------------------------------------------------------

def pruebas_vecino(d, max_px=60.0, min_sep_frames=250, semilla=0):
    """Casos (ancla, objetivo, vecino): el objetivo y un vecino a < max_px en el MISMO frame;
    el ancla es otro recorte del objetivo tomado >= 10 s antes o despues. Es la decision del
    seguidor tras un encuentro: ¿cual de los dos se parece mas al jugador elegido?"""
    rng = np.random.default_rng(semilla)
    casos = []
    por_id = {i: np.nonzero(d["ids"] == i)[0] for i in np.unique(d["ids"])}
    for fr in np.unique(d["frame"]):
        k = np.nonzero(d["frame"] == fr)[0]
        P = np.c_[d["fu"][k], d["fv"][k]]
        D = np.linalg.norm(P[:, None] - P[None], axis=2)
        for a in range(len(k)):
            for b in range(len(k)):
                if a == b or D[a, b] >= max_px:
                    continue
                i = d["ids"][k[a]]
                lejos = por_id[i][np.abs(d["frame"][por_id[i]] - fr) >= min_sep_frames]
                if not len(lejos):
                    continue
                casos.append((rng.choice(lejos), k[a], k[b], d["team"][k[a]] == d["team"][k[b]]))
    return casos


def dist_hist(d, i, j):
    return ap.distancia(d["hist"][i], d["hist"][j])


def evaluar(d, E, casos, peso, escala):
    """Acierto (el objetivo mas parecido al ancla que el vecino) para color, embedding y mezcla."""
    res = {}
    for nombre, f in [("color", lambda i, j: dist_hist(d, i, j)),
                      ("embedding", lambda i, j: 1 - float(E[i] @ E[j])),
                      ("mezcla", lambda i, j: (1 - peso) * dist_hist(d, i, j)
                       + peso * min(1.0, escala * (1 - float(E[i] @ E[j]))))]:
        ok = np.array([f(an, t) < f(an, v) for an, t, v, _ in casos])
        mismo = np.array([c[3] for c in casos], bool)
        res[nombre] = dict(total=float(ok.mean()) if len(ok) else None,
                           mismo_equipo=float(ok[mismo].mean()) if mismo.any() else None,
                           otro_equipo=float(ok[~mismo].mean()) if (~mismo).any() else None)
    res["n_casos"] = len(casos)
    res["n_mismo_equipo"] = int(sum(c[3] for c in casos))
    return res


def calibrar_mezcla(d, E, casos):
    """Escala que lleva la distancia del embedding al rango del histograma (mismas medianas
    entre jugadores distintos) y peso de la mezcla que mejor decide en el conjunto de AJUSTE."""
    neg_h = np.median([dist_hist(d, an, v) for an, _, v, _ in casos])
    neg_e = np.median([1 - float(E[an] @ E[v]) for an, _, v, _ in casos])
    escala = float(neg_h / max(neg_e, 1e-6))
    if escala > 5:   # el modelo validado da ~0.8; >5 = vectores amontonados en un cono (visto con 3 partidos)
        print(f"[AVISO] escala {escala:.1f}: la red colapso (distancia entre jugadores distintos "
              f"{neg_e:.3f}); NO usar este modelo")
    mejor = None
    for w in np.linspace(0, 1, 11):
        acc = evaluar(d, E, casos, w, escala)["mezcla"]["total"]
        if mejor is None or acc > mejor[1] + 1e-9:
            mejor = (float(w), acc)
    return mejor[0], escala


def resumen(nombre, r):
    def f(v):
        return "  -  " if v is None else f"{100 * v:5.1f}%"
    print(f"  {nombre} ({r['n_casos']} casos, {r['n_mismo_equipo']} con vecino del mismo equipo):")
    for k in ("color", "embedding", "mezcla"):
        x = r[k]
        print(f"    {k:10s} total {f(x['total'])} | mismo equipo {f(x['mismo_equipo'])} | "
              f"otro equipo {f(x['otro_equipo'])}")


def unir(partes, grupos=None):
    """Une recortes de varias grabaciones. Los track_id y los numeros de frame se repiten entre
    grabaciones: se desplazan (grabacion k -> +k*10^7 en frames; partido g -> +g*1000 en ids) para
    que no se mezclen. Dos tiempos del MISMO partido (mismo grupo) comparten ids."""
    out = {}
    for k, d in enumerate(partes):
        d = dict(d)
        d["ids"] = d["ids"] + 1000 * (k if grupos is None else grupos[k])
        d["frame"] = d["frame"] + 10_000_000 * k
        for c, v in d.items():
            out.setdefault(c, []).append(v)
    return {c: np.concatenate(v) for c, v in out.items()}


def cargar_modelo(ruta):
    x = reid.ExtractorReID(ruta)
    return x.modelo, x.peso, x.escala, x.info


def main():
    ap_ = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap_.add_argument("--video", default="128058_panorama_2nd_half.mp4")
    ap_.add_argument("--csv", default="tracks_entreno.csv")
    ap_.add_argument("--csv-val", default="tracks_5min.csv")
    ap_.add_argument("--partido", nargs=2, action="append", metavar=("VIDEO", "CSV"),
                     help="grabacion de ENTRENAMIENTO (repetible). Si se da, reemplaza --video/--csv. Dos tiempos del mismo partido (mismo prefijo de video) comparten ids: la CSV del 2.o tiempo debe usar los ids del 1.o")
    ap_.add_argument("--val", nargs=3, action="append", metavar=("NOMBRE", "VIDEO", "CSV"),
                     help="partido de VALIDACION (repetible). Si se da, reemplaza --video/--csv-val")
    ap_.add_argument("--evaluar-modelo", default=None,
                     help="no entrenar: solo evaluar este modelo en los partidos de --val")
    ap_.add_argument("--cada", type=int, default=50, help="1 frame de cada N para los recortes")
    ap_.add_argument("--detector", default="yolov8s.pt")
    ap_.add_argument("--excluir", default="", help="track_ids que la red no ve al entrenar (p. ej. 5,10,31,22)")
    ap_.add_argument("--epocas", type=int, default=30)
    ap_.add_argument("--salida", default="modelos/reid.pt")
    a = ap_.parse_args()

    import torch
    datos = RAIZ / "datos" / "reid"
    entreno = a.partido or [(a.video, a.csv)]
    vals = a.val or [(Path(a.video).stem.split("_")[0], a.video, a.csv_val)]

    def recortes(video, csv):
        return extraer_recortes(video, csv, a.cada, a.detector, datos / f"{Path(csv).stem}_c{a.cada}.npz")

    excluir = {int(v) for v in a.excluir.split(",") if v.strip()}
    if a.evaluar_modelo:
        modelo, peso, escala, info = cargar_modelo(a.evaluar_modelo)
        clases = info.get("clases", [])
        print(f"Evaluando {a.evaluar_modelo} (peso {peso:.1f}, escala {escala:.2f}) sin re-entrenar")
    else:
        print("Recortes de entrenamiento:")
        partes = [recortes(v, c) for v, c in entreno]
        claves = [Path(v).name.split("_")[0] for v, _ in entreno]   # p. ej. "118575" en ambos tiempos
        tr = unir(partes, [claves.index(c) for c in claves])
        # ajuste = ultimo 15% (en el tiempo) de CADA partido; no se entrena con el
        aj_m = np.zeros(len(tr["ids"]), bool)
        for k in range(len(partes)):
            en_k = (tr["frame"] // 10_000_000) == k
            aj_m |= en_k & (tr["frame"] >= np.quantile(tr["frame"][en_k], 0.85))
        sel = ~aj_m & ~np.isin(tr["ids"], list(excluir))
        print(f"Entrenando con {sel.sum()} recortes de {len(np.unique(tr['ids'][sel]))} jugadores de "
              f"{len(partes)} partido(s) (excluidos: {sorted(excluir) or 'ninguno'})")
        modelo, clases = entrenar(tr, sel, a.epocas)
        aj = {k: v[aj_m] for k, v in tr.items()}
        E_aj = embeddings(modelo, aj["recortes"])
        peso, escala = calibrar_mezcla(aj, E_aj, pruebas_vecino(aj))
        print(f"Mezcla elegida en el conjunto de ajuste: peso del embedding {peso:.1f}, escala {escala:.2f}")

    res = {}
    for nombre, video, csv in vals:
        print(f"\nRecortes de validacion ({nombre}):")
        va = recortes(video, csv)
        E_va = embeddings(modelo, va["recortes"])
        casos_va = pruebas_vecino(va)
        r_all = evaluar(va, E_va, casos_va, peso, escala)
        print(f"VALIDACION {nombre} (¿el jugador correcto se parece mas a su ancla que el vecino?)")
        resumen("todos los jugadores", r_all)
        res[nombre] = dict(todos=r_all)
        if excluir:
            c_ex = [c for c in casos_va if va["ids"][c[1]] in excluir]
            c_vi = [c for c in casos_va if va["ids"][c[1]] not in excluir]
            res[nombre]["no_vistos"] = evaluar(va, E_va, c_ex, peso, escala)
            res[nombre]["vistos"] = evaluar(va, E_va, c_vi, peso, escala)
            resumen(f"jugadores NO vistos al entrenar {sorted(excluir)}", res[nombre]["no_vistos"])
            resumen("jugadores vistos (en otros minutos)", res[nombre]["vistos"])
    if a.evaluar_modelo:
        return

    Path(a.salida).parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(estado=modelo.state_dict(), escala_distancia=escala, peso_embedding=peso, vector_bn=True,
                    info=dict(clases=clases, excluidos=sorted(excluir), partidos=[c for _, c in entreno],
                              cada=a.cada, detector=a.detector, epocas=a.epocas, validacion=res,
                              aviso="ver la validacion por partido: un partido que no esta en 'partidos' "
                                    "mide la generalizacion a jugadores nuevos")), a.salida)
    Path(a.salida).with_suffix(".json").write_text(json.dumps(dict(peso=peso, escala=escala, **res), indent=2),
                                                   encoding="utf-8")
    print(f"\nModelo guardado en {a.salida}")


if __name__ == "__main__":
    main()
