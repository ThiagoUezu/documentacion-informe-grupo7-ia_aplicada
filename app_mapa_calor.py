"""APLICACION - Mapa de calor de un jugador, con interfaz grafica.

Abrir con doble clic en "Abrir Mapa de Calor.bat" (o: py -3.12 app_mapa_calor.py).
Pasos: 1) elegir el video y el tramo, 2) calibrar la cancha (una vez por camara),
3) elegir al jugador con un clic, 4) el sistema lo sigue, 5) ver y guardar el mapa.

La interfaz no repite la logica: arma y ejecuta mapa_calor.py (el programa validado) y
muestra su avance. Las ventanas de marcar la cancha y de ayuda del modo asistido son
las de ese programa.
"""
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from heatmap_ia import comando_script

RAIZ = Path(__file__).resolve().parent
EMPAQUETADO = getattr(sys, "frozen", False)   # .exe de PyInstaller: los resultados van junto al .exe, no a _internal
SALIDAS = (Path(sys.executable).parent if EMPAQUETADO else RAIZ) / "salidas" / "app"
CALIBS = SALIDAS / "calibraciones"   # una por video y cuadro de inicio (con camara movil solo vale en ese cuadro)
# misma familia que la lamina del mapa (heatmap_ia/mapa.py): la app y su resultado se ven como un solo producto
PAPEL, TINTA, TENUE, BORDE, CESPED, ROJO = "#f3f5f1", "#17251c", "#5d6b61", "#cfd6cf", "#1d5230", "#c0392b"
CESPED_CLARO, LIENZO = "#e4ede5", "#e6ebe5"
AVISO_FONDO, AVISO_BORDE, ERROR_FONDO = "#fbf1d9", "#c98204", "#f8e1de"
PASOS = ["Video", "Cancha", "Jugador", "Proceso", "Resultado"]
DISPLAY = "Bahnschrift"
TEXTO, TEXTO_B, CHICO = ("Segoe UI", 11), ("Segoe UI Semibold", 11), ("Segoe UI", 10)
ETAPAS = [("Calibracion", "Calibrar la cancha"), ("Detector:", "Cargar la inteligencia artificial"),
          ("frame", "Seguir al jugador"), ("=== RESULTADO", "Dibujar el mapa de calor")]


def comando(video, inicio_s, dur_s, salida, caja, cal, jugador="", asistido=True, orientacion="horizontal"):
    """Linea de comandos de mapa_calor.py. caja = x1,y1,x2,y2 del jugador elegido (detectado o marcado a mano).
    cal = ruta de calibracion, o None para marcarla."""
    c = comando_script(RAIZ, "mapa_calor.py", "--video", video, "--inicio-s", f"{inicio_s:.3f}",
                       "--duracion-s", f"{dur_s:.1f}", "--salida", salida, "--caja", ",".join(f"{c:.1f}" for c in caja))
    c += ["--calibrar", "--orientacion", orientacion] if cal is None else ["--calibracion", str(cal)]
    if jugador.strip():
        c += ["--jugador", jugador.strip()]
    return c + (["--asistido"] if asistido else [])


def leer_tiempo(txt):
    """'12', '12:30' o '12.5' (minutos) -> segundos; None si no se entiende."""
    txt = txt.strip().replace(",", ".")
    try:
        if ":" in txt:
            m, s = txt.split(":")
            return None if not 0 <= float(s) < 60 else int(m) * 60 + float(s)
        return float(txt) * 60
    except ValueError:
        return None


def mmss(seg):
    return f"{int(seg // 60)}:{int(seg % 60):02d}"


def fase(linea):
    """Texto para el usuario segun lo que imprime mapa_calor.py (None = sin cambio)."""
    for clave, txt in [("Marca los puntos", "Marca los puntos de la cancha en la ventana que se abrió."),
                       ("Calibracion", "Calibrando la cancha…"), ("Detector:", "Cargando la inteligencia artificial…"),
                       ("duda de la identidad", "Necesita tu ayuda: en la ventana que se abrió, haz clic en tu "
                                               "jugador y pulsa Enter (q si no se ve)."),
                       ("frame", "Siguiendo al jugador…"), ("=== RESULTADO", "Dibujando el mapa de calor…")]:
        if clave in linea:
            return txt
    return None


def etapa(linea):
    """Indice de la etapa del proceso (lista ETAPAS) que empieza con esta linea, o None."""
    if "duda de la identidad" in linea:
        return None
    return next((i for i, (clave, _) in enumerate(ETAPAS) if clave in linea), None)


def avance(linea, f0, f1):
    """Fraccion procesada (0-1) a partir de las lineas 'frame N:' del seguimiento, o None."""
    m = re.search(r"frame (\d+):", linea)
    return None if m is None else min(max((int(m.group(1)) - f0) / max(f1 - f0, 1), 0.0), 1.0)


def mensaje_error(salida_txt):
    """Error de mapa_calor.py explicado en palabras simples."""
    if "No se eligio ningun jugador" in salida_txt:
        return "No se encontró a ningún jugador donde hiciste clic. Vuelve al paso 3 y haz clic sobre su cuerpo."
    if "puntos" in salida_txt.lower() and "calibr" in salida_txt.lower():
        return "La calibración de la cancha falló: hacen falta al menos 4 puntos bien marcados. Vuelve al paso 2."
    if "CUDA out of memory" in salida_txt:
        return "La tarjeta gráfica se quedó sin memoria. Cierra otros programas y vuelve a intentarlo."
    return "El proceso se detuvo por un error. En «Detalles técnicos» está lo que pasó."


def dibujar_cancha(cv, x0, y0, ancho, alto, vertical=False, color="#ffffff"):
    """Mini cancha en un canvas (iconos de orientacion)."""
    cv.create_rectangle(x0, y0, x0 + ancho, y0 + alto, outline=color, width=2)
    if vertical:
        cv.create_line(x0, y0 + alto / 2, x0 + ancho, y0 + alto / 2, fill=color, width=2)
        r = ancho * 0.16
        cv.create_oval(x0 + ancho / 2 - r, y0 + alto / 2 - r, x0 + ancho / 2 + r, y0 + alto / 2 + r, outline=color, width=2)
        for y, s in ((y0, 1), (y0 + alto, -1)):
            cv.create_rectangle(x0 + ancho * 0.22, y, x0 + ancho * 0.78, y + s * alto * 0.16, outline=color, width=2)
    else:
        cv.create_line(x0 + ancho / 2, y0, x0 + ancho / 2, y0 + alto, fill=color, width=2)
        r = alto * 0.16
        cv.create_oval(x0 + ancho / 2 - r, y0 + alto / 2 - r, x0 + ancho / 2 + r, y0 + alto / 2 + r, outline=color, width=2)
        for x, s in ((x0, 1), (x0 + ancho, -1)):
            cv.create_rectangle(x, y0 + alto * 0.22, x + s * ancho * 0.16, y0 + alto * 0.78, outline=color, width=2)


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Mapa de calor de un jugador")
        self.geometry("1400x900")
        self.minsize(1100, 720)
        self.configure(bg=PAPEL)
        self.report_callback_exception = lambda *e: messagebox.showerror("Error inesperado", str(e[1]))
        st = ttk.Style(self)
        st.theme_use("clam")
        st.configure(".", background=PAPEL, foreground=TINTA, font=TEXTO, focuscolor=CESPED)
        st.configure("TButton", padding=(16, 9), background="#ffffff", bordercolor=BORDE, lightcolor="#ffffff",
                     darkcolor=BORDE)
        st.map("TButton", background=[("active", CESPED_CLARO)], bordercolor=[("focus", CESPED)])
        st.configure("Primario.TButton", background=CESPED, foreground="white", font=TEXTO_B, bordercolor=CESPED,
                     lightcolor=CESPED, darkcolor=CESPED, padding=(20, 10))
        st.map("Primario.TButton", background=[("disabled", BORDE), ("active", "#25683d")],
               foreground=[("disabled", "#f7f9f6")], bordercolor=[("focus", TINTA)])
        st.configure("Chico.TButton", padding=(10, 5), font=CHICO)
        st.configure("Tenue.TLabel", foreground=TENUE)
        st.configure("Chico.TLabel", foreground=TENUE, font=CHICO)
        st.configure("Seccion.TLabel", font=TEXTO_B)
        st.configure("TEntry", padding=6, fieldbackground="#ffffff", bordercolor=BORDE)
        st.map("TEntry", bordercolor=[("focus", CESPED)])
        st.configure("TSpinbox", padding=5, fieldbackground="#ffffff", bordercolor=BORDE, arrowsize=14)
        st.configure("TCheckbutton", background=PAPEL, font=TEXTO_B)
        st.map("TCheckbutton", background=[("active", PAPEL)], indicatorcolor=[("selected", CESPED)])
        st.configure("Horizontal.TProgressbar", background=CESPED, troughcolor=BORDE, thickness=16, bordercolor=BORDE)
        st.configure("Horizontal.TScale", background=CESPED, troughcolor=BORDE)

        cab = tk.Frame(self, bg=PAPEL)
        cab.pack(fill="x", padx=32, pady=(16, 10))
        tk.Label(cab, text="Mapa de calor de un jugador", font=(DISPLAY, 17), bg=PAPEL, fg=TINTA).pack(side="left")
        self.cv_pasos = tk.Canvas(cab, width=560, height=54, bg=PAPEL, highlightthickness=0)
        self.cv_pasos.pack(side="right")
        tk.Frame(self, bg=BORDE, height=1).pack(fill="x", padx=32)
        self.cuerpo = tk.Frame(self, bg=PAPEL)
        self.cuerpo.pack(fill="both", expand=True, padx=32, pady=(18, 14))
        tk.Frame(self, bg=BORDE, height=1).pack(fill="x", padx=32)
        self.pie = tk.Frame(self, bg=PAPEL)
        self.pie.pack(fill="x", padx=32, pady=14)
        self.proc = None
        self.protocol("WM_DELETE_WINDOW", self.cerrar)
        self.bind("<Return>", self.enter)
        self.reiniciar()

    def cerrar(self):
        if self.proc is not None and self.proc.poll() is None:
            if not messagebox.askyesno("Salir", "Hay un mapa en proceso. ¿Detenerlo y salir?"):
                return
            self.proc.terminate()
        self.destroy()

    def enter(self, e):
        """Enter = boton principal (los campos que usan Enter lo consumen antes)."""
        b = getattr(self, "b_sig", None)
        if b is not None and b.winfo_exists() and "disabled" not in b.state():
            b.invoke()

    # ---------- navegacion ----------
    def reiniciar(self):
        self.video = self.vid = self.cal = self.cal_modo = None
        self.inicio_s, self.dur_min, self.cajas, self.sel, self.n_sel = 0.0, 5, None, None, None
        self.nombre, self.asistido, self.orient = tk.StringVar(), tk.BooleanVar(value=True), tk.StringVar(value="horizontal")
        self.ir(0)

    def ir(self, paso):
        self.paso, self.b_sig = paso, None
        for w in (*self.cuerpo.winfo_children(), *self.pie.winfo_children()):
            w.destroy()
        self.dibujar_pasos()
        [self.paso_video, self.paso_cancha, self.paso_jugador, self.paso_proceso, self.paso_resultado][paso]()

    def dibujar_pasos(self):
        """Recorrido de los 5 pasos: hechos (relleno con check), actual (relleno con anillo), pendientes (contorno)."""
        cv, n, r = self.cv_pasos, len(PASOS), 12
        cv.delete("all")
        xs = [40 + i * (480 / (n - 1)) for i in range(n)]
        for i in range(n - 1):
            cv.create_line(xs[i] + r, 18, xs[i + 1] - r, 18, width=3, fill=CESPED if i < self.paso else BORDE)
        for i, (x, nombre) in enumerate(zip(xs, PASOS)):
            hecho, actual = i < self.paso, i == self.paso
            if actual:
                cv.create_oval(x - r - 4, 18 - r - 4, x + r + 4, 18 + r + 4, outline=CESPED, width=2)
            cv.create_oval(x - r, 18 - r, x + r, 18 + r, fill=CESPED if hecho or actual else PAPEL,
                           outline=CESPED if hecho or actual else BORDE, width=2)
            cv.create_text(x, 18, text="✓" if hecho else str(i + 1), fill="white" if hecho or actual else TENUE,
                           font=(DISPLAY, 11))
            cv.create_text(x, 45, text=nombre, fill=TINTA if actual else TENUE,
                           font=("Segoe UI Semibold", 10) if actual else CHICO)

    def navegacion(self, siguiente, habilitado=True, texto="Siguiente", atras=True):
        if self.paso > 0 and atras:
            ttk.Button(self.pie, text="Atrás", command=lambda: self.ir(self.paso - 1)).pack(side="left")
        self.b_sig = ttk.Button(self.pie, text=texto, style="Primario.TButton", command=siguiente,
                                state="normal" if habilitado else "disabled")
        self.b_sig.pack(side="right")

    def titulo(self, txt, ayuda):
        tk.Label(self.cuerpo, text=txt, font=(DISPLAY, 24), bg=PAPEL, fg=TINTA).pack(anchor="w")
        tk.Label(self.cuerpo, text=ayuda, font=TEXTO, bg=PAPEL, fg=TENUE, wraplength=900,
                 justify="left").pack(anchor="w", pady=(2, 16))

    def columnas(self, ancho_lado=320):
        """Zona principal + columna lateral fija (guia, opciones del paso)."""
        f = tk.Frame(self.cuerpo, bg=PAPEL)
        f.pack(fill="both", expand=True)
        lado = tk.Frame(f, bg=PAPEL, width=ancho_lado)
        lado.pack(side="right", fill="y", padx=(28, 0))
        lado.pack_propagate(False)
        zona = tk.Frame(f, bg=PAPEL)
        zona.pack(side="left", fill="both", expand=True)
        return zona, lado

    def guia(self, padre, titulo, pasos):
        """Instrucciones numeradas (son una secuencia de acciones)."""
        ttk.Label(padre, text=titulo, style="Seccion.TLabel").pack(anchor="w", pady=(0, 8))
        for i, txt in enumerate(pasos, 1):
            fila = tk.Frame(padre, bg=PAPEL)
            fila.pack(anchor="w", fill="x", pady=3)
            tk.Label(fila, text=str(i), font=(DISPLAY, 11), bg=CESPED_CLARO, fg=CESPED, width=2).pack(side="left", anchor="n")
            tk.Label(fila, text=txt, font=CHICO, bg=PAPEL, fg=TINTA, wraplength=270, justify="left").pack(
                side="left", padx=8, anchor="w")

    def aviso(self, padre, texto="", tipo="aviso", **pack):
        """Recuadro de mensaje: aviso (ambar), error (rojo) o info (cesped claro)."""
        fondo, borde, color = {"aviso": (AVISO_FONDO, AVISO_BORDE, TINTA), "error": (ERROR_FONDO, ROJO, ROJO),
                               "info": (CESPED_CLARO, CESPED, TINTA)}[tipo]
        l = tk.Label(padre, text=texto, font=CHICO, bg=fondo, fg=color, wraplength=pack.pop("wrap", 290),
                     justify="left", anchor="w", padx=12, pady=9, highlightthickness=1, highlightbackground=borde)
        if pack.pop("mostrar", True):
            l.pack(**({"anchor": "w", "fill": "x", "pady": 6} | pack))
        return l

    def estilo_aviso(self, l, tipo):
        fondo, borde, color = {"aviso": (AVISO_FONDO, AVISO_BORDE, TINTA), "error": (ERROR_FONDO, ROJO, ROJO),
                               "info": (CESPED_CLARO, CESPED, TINTA)}[tipo]
        l.config(bg=fondo, fg=color, highlightbackground=borde)

    def tarjeta(self, padre, var, valor, titulo, texto, habilitada=True, icono=None):
        """Opcion como tarjeta clicable (radio grande): borde y fondo cesped si esta elegida."""
        t = tk.Frame(padre, bg="#ffffff", highlightthickness=2, highlightbackground=BORDE, cursor="hand2")
        t.pack(fill="x", pady=5)
        if icono is not None:
            icono(t)
        cuerpo = tk.Frame(t, bg="#ffffff")
        cuerpo.pack(side="left", fill="both", expand=True, padx=14, pady=10)
        lt = tk.Label(cuerpo, text=titulo, font=TEXTO_B, bg="#ffffff", fg=TINTA if habilitada else TENUE, anchor="w")
        lt.pack(fill="x")
        lx = tk.Label(cuerpo, text=texto, font=CHICO, bg="#ffffff", fg=TENUE, wraplength=760, justify="left", anchor="w")
        lx.pack(fill="x")

        def pintar(*_):
            sel = var.get() == valor
            fondo = CESPED_CLARO if sel else "#ffffff"
            t.config(highlightbackground=CESPED if sel else BORDE, bg=fondo)
            for w in (cuerpo, lt, lx, *[c for c in t.winfo_children() if isinstance(c, tk.Canvas)]):
                w.config(bg=fondo)
        if habilitada:
            for w in (t, cuerpo, lt, lx, *t.winfo_children()):
                w.bind("<Button-1>", lambda e: var.set(valor))
            var.trace_add("write", pintar)
        else:
            t.config(cursor="arrow")
        pintar()
        return t

    # ---------- imagen en un canvas, con zoom ----------
    def pintar(self, cv, img, vista=None, cajas=None, sel=None):
        H, W = img.shape[:2]
        x0, y0, x1, y1 = vista or (0, 0, W, H)
        cw, ch = max(cv.winfo_width(), 200), max(cv.winfo_height(), 150)
        esc = min(cw / (x1 - x0), ch / (y1 - y0))
        im = cv2.resize(img[y0:y1, x0:x1], (max(int((x1 - x0) * esc), 1), max(int((y1 - y0) * esc), 1)),
                        interpolation=cv2.INTER_AREA if esc < 1 else cv2.INTER_CUBIC)
        for k, b in enumerate(cajas if cajas is not None else []):
            p1 = (int((b[0] - x0) * esc), int((b[1] - y0) * esc))
            p2 = (int((b[2] - x0) * esc), int((b[3] - y0) * esc))
            cv2.rectangle(im, p1, p2, (40, 40, 224) if k == sel else (90, 220, 255), 3 if k == sel else 1)
        ox, oy = (cw - im.shape[1]) // 2, (ch - im.shape[0]) // 2
        cv.foto = ImageTk.PhotoImage(Image.fromarray(im[..., ::-1]))
        cv.delete("all")
        cv.create_image(ox, oy, anchor="nw", image=cv.foto)
        cv.mapa = (x0, y0, esc, ox, oy)

    def rotulo(self, cv, texto):
        """Indicacion sobre la imagen (esquina superior izquierda)."""
        cv.create_rectangle(12, 12, 24 + 7.2 * len(texto), 42, fill=TINTA, outline="", stipple="")
        cv.create_text(18, 27, text=texto, anchor="w", fill="white", font=CHICO)

    # ---------- 1. video ----------
    def paso_video(self):
        self.titulo("Elige el video del partido",
                    "Sirve cualquier video donde se vea la cancha: cámara fija, panorámica o de TV.")
        zona, lado = self.columnas()
        self.guia(lado, "Qué hacer", ["Elige el archivo del partido (mp4, avi, mov, mkv).",
                                      "Escribe el minuto donde empieza el análisis o mueve la barra. "
                                      "La imagen muestra ese momento.",
                                      "Elige cuántos minutos analizar. 5 minutos tardan unos minutos en procesarse."])
        self.l_rango = self.aviso(lado, "", "info", mostrar=False)
        self.cv_prev = tk.Canvas(zona, bg=LIENZO, highlightthickness=0)
        self.cv_prev.pack(fill="both", expand=True)
        self.controles = tk.Frame(zona, bg=PAPEL)
        self.controles.pack(fill="x", pady=(14, 0))
        self.navegacion(lambda: self.ir(1), self.vid is not None, "Siguiente: la cancha")
        if self.vid is not None:
            self.after(50, self.mostrar_video)
        else:
            self.cv_prev.bind("<Configure>", lambda e: self.vacio())

    def vacio(self):
        """Estado inicial: invitacion a elegir el video, en el centro del area de la imagen."""
        cv = self.cv_prev
        cv.delete("all")
        w, h = cv.winfo_width(), cv.winfo_height()
        dibujar_cancha(cv, w / 2 - 75, h / 2 - 120, 150, 96, color=BORDE)
        cv.create_text(w / 2, h / 2 + 8, text="Todavía no hay un video", font=(DISPLAY, 16), fill=TINTA)
        cv.create_text(w / 2, h / 2 + 36, text="Elige el archivo del partido para empezar.", font=TEXTO, fill=TENUE)
        b = ttk.Button(cv, text="Elegir video…", style="Primario.TButton", command=self.elegir_video)
        cv.create_window(w / 2, h / 2 + 84, window=b)
        b.focus_set()

    def elegir_video(self):
        ruta = filedialog.askopenfilename(title="Elegir video", filetypes=[("Videos", "*.mp4 *.avi *.mov *.mkv *.m4v"),
                                                                           ("Todos", "*.*")])
        if not ruta:
            return
        from heatmap_ia.video import Video
        try:
            vid = Video(ruta)
            assert vid.n > 0 and vid.fps > 0
        except Exception:
            messagebox.showerror("Video no válido", "No se pudo leer ese archivo como video. Prueba con un .mp4.")
            return
        self.video, self.vid, self.inicio_s, self.cajas, self.sel = Path(ruta), vid, 0.0, None, None
        self.dur_min = max(1, min(5, int(vid.n / vid.fps / 60)))
        self.ir(0)

    def mostrar_video(self):
        v = self.vid
        total_min = v.n / v.fps / 60
        for w in self.controles.winfo_children():
            w.destroy()
        # el archivo elegido y sus datos, con opcion de cambiarlo
        fila0 = tk.Frame(self.controles, bg=PAPEL)
        fila0.pack(fill="x", pady=(0, 12))
        tk.Label(fila0, text=self.video.name, font=TEXTO_B, bg=PAPEL, fg=TINTA).pack(side="left")
        for dato in (f"{v.ancho} × {v.alto}", f"{mmss(v.n / v.fps)} de duración", f"{v.fps:.0f} cuadros/s"):
            tk.Label(fila0, text=dato, font=CHICO, bg="#ffffff", fg=TENUE, padx=8, pady=2, highlightthickness=1,
                     highlightbackground=BORDE).pack(side="left", padx=(10, 0))
        ttk.Button(fila0, text="Cambiar video…", command=self.elegir_video).pack(side="right")

        self.max_ini = max(v.n / v.fps - 10, 0)          # al menos 10 s para analizar
        fila1 = tk.Frame(self.controles, bg=PAPEL)
        fila1.pack(fill="x")
        ttk.Label(fila1, text="Empieza en", style="Seccion.TLabel").pack(side="left")
        self.t_ini = tk.StringVar(value=mmss(self.inicio_s))
        e = ttk.Entry(fila1, textvariable=self.t_ini, width=7, font=(DISPLAY, 13), justify="center")
        e.pack(side="left", padx=(10, 6))
        e.bind("<Return>", lambda ev: (self.escribir_inicio(), "break")[1])
        ttk.Button(fila1, text="Ver", style="Chico.TButton", command=self.escribir_inicio).pack(side="left")
        self.barra_ini = ttk.Scale(fila1, from_=0, to=self.max_ini,
                                   command=lambda x: self.t_ini.set(mmss(float(x))))   # al arrastrar: solo el texto
        self.barra_ini.set(self.inicio_s)
        self.barra_ini.pack(side="left", padx=18, fill="x", expand=True)
        self.barra_ini.bind("<ButtonRelease-1>", lambda ev: self.fijar_inicio(float(self.barra_ini.get())))
        ttk.Label(fila1, text="Analizar", style="Seccion.TLabel").pack(side="left")
        self.dur = tk.IntVar(value=self.dur_min)
        self.sp_dur = ttk.Spinbox(fila1, from_=1, to=max(int(total_min), 1), width=4, textvariable=self.dur,
                                  font=(DISPLAY, 13), justify="center",
                                  command=lambda: setattr(self, "dur_min", self.dur.get()))
        self.sp_dur.pack(side="left", padx=(10, 6))
        ttk.Label(fila1, text="min").pack(side="left")
        self.fijar_inicio(self.inicio_s)

    def escribir_inicio(self):
        s = leer_tiempo(self.t_ini.get())
        if s is None or not 0 <= s <= self.max_ini:
            self.estilo_aviso(self.l_rango, "error")
            self.l_rango.config(text=f"«{self.t_ini.get()}» no es un minuto válido. "
                                     f"Escribe, por ejemplo, 12:30, entre 0:00 y {mmss(self.max_ini)}.")
            self.l_rango.pack(anchor="w", fill="x", pady=(18, 0))
            return
        self.barra_ini.set(s)
        self.fijar_inicio(s)

    def fijar_inicio(self, s):
        """Nuevo inicio: texto, rango de minutos y vista previa (un solo cuadro, no uno por movimiento)."""
        self.inicio_s = s
        self.t_ini.set(mmss(s))
        resto = (self.vid.n / self.vid.fps - s) / 60
        self.sp_dur.config(to=max(int(resto), 1))
        self.estilo_aviso(self.l_rango, "info")
        self.l_rango.config(text=f"El video dura {mmss(self.vid.n / self.vid.fps)}. Puedes empezar entre 0:00 y "
                                 f"{mmss(self.max_ini)}. Desde {mmss(s)} quedan {resto:.0f} min.")
        self.l_rango.pack(anchor="w", fill="x", pady=(18, 0))
        self.cv_prev.delete("all")
        self.cv_prev.create_text(self.cv_prev.winfo_width() // 2, self.cv_prev.winfo_height() // 2,
                                 text="Cargando el cuadro…", fill=TENUE, font=TEXTO)

        def mostrar():
            if self.inicio_s == s:
                self.pintar(self.cv_prev, self.frame_inicial())
                self.rotulo(self.cv_prev, f"Minuto {mmss(s)}: aquí empieza el análisis")
        self.after(30, mostrar)

    def n_inicial(self):
        return int(round(self.inicio_s * self.vid.fps)) + 1   # mismo frame que usa mapa_calor.py

    def frame_inicial(self):
        return self.vid.frame(self.n_inicial())

    # ---------- 2. cancha ----------
    def paso_cancha(self):
        try:
            resto = (self.vid.n / self.vid.fps - self.inicio_s) / 60
            self.dur_min = max(1, min(int(self.dur.get()), int(resto) or 1))
        except (AttributeError, tk.TclError, ValueError):
            pass
        self.titulo("Calibra la cancha",
                    "Para pasar de píxeles a metros, el programa necesita saber dónde están las líneas de la cancha. "
                    "Se hace una sola vez por cámara: después se recuerda.")
        zona, lado = self.columnas()
        guardada = self.ruta_guardada()
        modo = self.cal_modo if self.cal_modo != "guardada" or guardada.exists() else None
        self.modo = tk.StringVar(value=modo or ("guardada" if guardada.exists() else "marcar"))
        ttk.Label(zona, text="¿Cómo quieres calibrarla?", style="Seccion.TLabel").pack(anchor="w", pady=(0, 4))
        self.tarjeta(zona, self.modo, "guardada", "Usar la calibración guardada para este momento del video",
                     "Ya marcaste la cancha en este mismo cuadro." if guardada.exists() else
                     "No disponible: todavía no marcaste la cancha en este cuadro del video.", guardada.exists())
        self.tarjeta(zona, self.modo, "marcar", "Marcar los puntos de la cancha ahora (unos 5 minutos)",
                     "Al pulsar el botón de abajo se abrirá una ventana: haz clic en cada punto que se pide, primero "
                     "aproximado y luego exacto en el recorte ampliado. s salta un punto que no se ve, q termina. "
                     "Los puntos que no se vean se saltan solos después de los primeros 4. "
                     "Mínimo 4 puntos; mejor 8 o más, repartidos por la imagen.")
        self.tarjeta(zona, self.modo, "archivo", "Usar un archivo de calibración (.csv)",
                     "Por ejemplo, uno hecho con 04_landmarks.py.")

        ttk.Label(zona, text="En este video, los arcos se ven…", style="Seccion.TLabel").pack(anchor="w", pady=(22, 0))
        ttk.Label(zona, text="Así las indicaciones para marcar coinciden con lo que ves.", style="Chico.TLabel").pack(
            anchor="w", pady=(0, 4))
        fo = tk.Frame(zona, bg=PAPEL)
        fo.pack(anchor="w", fill="x")
        for val, txt, vert, cuando in [("horizontal", "a la izquierda y a la derecha", False, "Cámara al costado de la cancha."),
                                       ("vertical", "arriba y abajo", True, "Cámara detrás de un arco o muy alta (TV).")]:
            col = tk.Frame(fo, bg=PAPEL)
            col.pack(side="left", fill="x", expand=True, padx=(0, 10))

            def icono(t, vert=vert):
                cv = tk.Canvas(t, width=104, height=78, bg="#ffffff", highlightthickness=0)
                cv.pack(side="left", padx=(14, 0), pady=8)
                cv.create_rectangle(0, 0, 104, 78, fill=CESPED, outline="")
                dibujar_cancha(cv, 32, 6, 40, 66, vertical=True) if vert else dibujar_cancha(cv, 8, 14, 88, 50)
            self.tarjeta(col, self.orient, val, txt, cuando, icono=icono)
        self.aviso(zona, "Con cámara que se mueve, los puntos se marcan en el momento de inicio: si se ve poca cancha, "
                         "vuelve al paso 1 y elige un momento en que se vean más líneas.", "aviso", wrap=900, pady=(14, 0))
        self.guia(lado, "Qué hacer", ["Elige cómo calibrar. Si ya marcaste la cancha en este mismo momento, "
                                      "usa la guardada.",
                                      "Indica cómo se ven los arcos en el video.",
                                      "Pulsa el botón de abajo. Si eliges marcar, se abre una ventana aparte."])
        ttk.Label(lado, text="Cancha de 105 × 68 m (tamaño reglamentario).", style="Chico.TLabel").pack(anchor="w", pady=(14, 0))
        self.l_arch = self.aviso(lado, str(self.cal or ""), "info", mostrar=bool(self.cal))
        self.navegacion(self.confirmar_cancha, texto="Siguiente: elegir al jugador")
        self.modo.trace_add("write", lambda *_: self.b_sig.config(
            text="Marcar la cancha" if self.modo.get() == "marcar" else "Siguiente: elegir al jugador"))
        self.modo.set(self.modo.get())

    def confirmar_cancha(self):
        m = self.modo.get()
        if m == "archivo":
            ruta = filedialog.askopenfilename(title="Archivo de calibración", filetypes=[("CSV", "*.csv")])
            if not ruta:
                return
            self.cal = Path(ruta)
        elif m == "guardada":
            self.cal = self.ruta_guardada()
        else:   # marcar ahora, en este paso: asi el paso 3 ya sabe donde esta la cancha
            self.marcar_cancha()
            return
        self.cal_modo = m
        self.ir(2)

    def ruta_guardada(self):
        return CALIBS / f"{self.video.stem}_f{self.n_inicial()}.csv"

    def marcar_cancha(self):
        ruta = self.ruta_guardada()
        CALIBS.mkdir(parents=True, exist_ok=True)
        ruta.unlink(missing_ok=True)              # marcar de nuevo = empezar de cero
        img = ruta.with_suffix(".png")
        cv2.imwrite(str(img), self.frame_inicial())
        self.b_sig.config(state="disabled")
        self.estilo_aviso(self.l_arch, "aviso")
        self.l_arch.config(text="Marca los puntos en la ventana que se abrió (puede quedar detrás de esta). "
                                "Cuando termines o pulses q, sigue el paso 3.")
        self.l_arch.pack(anchor="w", fill="x", pady=6)
        p = subprocess.Popen(comando_script(RAIZ, "04_landmarks.py", "--imagen", img, "--salida",
                                            ruta, "--orientacion", self.orient.get()), cwd=RAIZ)

        def esperar():
            if p.poll() is None:
                self.after(300, esperar)
                return
            n = sum(1 for _ in open(ruta, encoding="utf-8")) - 1 if ruta.exists() else 0
            if n < 4:
                self.estilo_aviso(self.l_arch, "error")
                self.l_arch.config(text=f"Se marcaron {max(n, 0)} puntos y hacen falta al menos 4. Vuelve a intentarlo.")
                self.b_sig.config(state="normal")
                return
            self.cal, self.cal_modo = ruta, "guardada"
            self.ir(2)
        esperar()

    # ---------- 3. jugador ----------
    def paso_jugador(self):
        self.titulo("Elige al jugador",
                    "Los recuadros amarillos son las personas que detectó la inteligencia artificial dentro de la "
                    "cancha. Si tu jugador no tiene recuadro, haz clic sobre él igual.")
        zona, lado = self.columnas()
        self.cv_jug = tk.Canvas(zona, bg=LIENZO, highlightthickness=0, cursor="crosshair")
        self.cv_jug.pack(fill="both", expand=True)
        barra = tk.Frame(zona, bg=PAPEL)
        barra.pack(fill="x", pady=(10, 0))
        ttk.Button(barra, text="Ver todo el cuadro", command=lambda: self.pintar_jugador(None)).pack(side="left")
        for color, txt in (("#ffdc5a", "detectado"), ("#e02828", "elegido")):
            tk.Frame(barra, bg=color, width=14, height=14).pack(side="left", padx=(18, 6))
            ttk.Label(barra, text=txt, style="Chico.TLabel").pack(side="left")

        self.l_estado = self.aviso(lado, "", "info")
        self.esperando = ttk.Progressbar(lado, mode="indeterminate")
        ttk.Label(lado, text="Jugador elegido", style="Seccion.TLabel").pack(anchor="w", pady=(10, 6))
        self.l_foto = tk.Label(lado, bg=LIENZO, text="Aún no elegiste a nadie", font=CHICO, fg=TENUE,
                               width=30, height=8)
        self.l_foto.pack(anchor="w", fill="x")
        ttk.Label(lado, text="Nombre o dorsal (opcional)", style="Seccion.TLabel").pack(anchor="w", pady=(18, 4))
        ttk.Entry(lado, textvariable=self.nombre).pack(anchor="w", fill="x")
        ttk.Label(lado, text="Aparece como título del mapa.", style="Chico.TLabel").pack(anchor="w", pady=(2, 0))
        ttk.Checkbutton(lado, text="Modo asistido (recomendado)", variable=self.asistido).pack(anchor="w", pady=(18, 2))
        ttk.Label(lado, text="Si el sistema duda de quién es el jugador, te pedirá un clic para confirmarlo. "
                             "Es mucho más preciso: 95% de identidad correcta frente a 30-70% sin ayuda.",
                  style="Chico.TLabel", wraplength=300).pack(anchor="w")
        self.navegacion(lambda: self.ir(3), self.sel is not None, "Generar mapa de calor")
        self.img0, self.vista = self.frame_inicial(), None
        self.cv_jug.bind("<Button-1>", self.clic_jugador)
        self.cv_jug.bind("<Configure>", lambda e: self.pintar_jugador(self.vista))
        if self.cajas is None or self.n_sel != self.n_inicial():
            self.cajas, self.sel, self.n_sel, self.manual = None, None, self.n_inicial(), False
            self.esperando.pack(anchor="w", fill="x", pady=(0, 6), after=self.l_estado)
            self.esperando.start(12)
            self.t_det = time.time()
            threading.Thread(target=self.detectar, daemon=True).start()
            self.esperar_deteccion()
        else:
            self.after(50, self.mostrar_eleccion)

    def detectar(self):
        """En otro proceso: cargar la IA no bloquea la ventana (en este proceso la congelaba)."""
        try:
            r = subprocess.run(comando_script(RAIZ, "app_mapa_calor.py", "--detectar", self.video,
                                              self.n_inicial(), self.cal), cwd=RAIZ, capture_output=True, text=True, timeout=600,
                               env=dict(os.environ, YOLO_OFFLINE="true"),
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            self._cajas_nuevas = np.array(json.loads(r.stdout.strip().splitlines()[-1]), float).reshape(-1, 4)
        except Exception:   # sin detector igual se puede elegir con un clic
            self._cajas_nuevas = np.zeros((0, 4))

    def esperar_deteccion(self):
        if self.paso != 2:
            return
        if not hasattr(self, "_cajas_nuevas"):
            self.l_estado.config(text="Detectando a los jugadores con inteligencia artificial…\n"
                                      f"La primera vez puede tardar hasta un minuto ({time.time() - self.t_det:.0f} s).")
            self.after(500, self.esperar_deteccion)
            return
        self.esperando.stop()
        self.esperando.pack_forget()
        self.cajas = self.__dict__.pop("_cajas_nuevas")
        n = len(self.cajas)
        self.l_estado.config(text=f"{n} personas detectadas. Haz clic en tu jugador (si no tiene recuadro, también)."
                             if n else "La IA no detectó personas en este cuadro. Igual puedes hacer clic sobre tu jugador.")
        self.pintar_jugador(None)

    def pintar_jugador(self, vista):
        self.vista = vista
        if hasattr(self, "img0"):
            self.pintar(self.cv_jug, self.img0, vista, self.cajas, self.sel)
            if self.cajas is not None:
                self.rotulo(self.cv_jug, "Clic en la zona del jugador para acercarte" if vista is None and
                            self.cv_jug.mapa[2] < 0.7 else "Clic sobre el jugador para elegirlo")

    def clic_jugador(self, e):
        if self.cajas is None or not hasattr(self.cv_jug, "mapa"):
            return
        x0, y0, esc, ox, oy = self.cv_jug.mapa
        u, v = x0 + (e.x - ox) / esc, y0 + (e.y - oy) / esc
        H, W = self.img0.shape[:2]
        if self.vista is None and esc < 0.7:      # jugadores chicos: primero se acerca
            w = max(W / 3.5, 500)
            h = min(w * self.cv_jug.winfo_height() / max(self.cv_jug.winfo_width(), 1), H)
            cx, cy = min(max(u, w / 2), W - w / 2), min(max(v, h / 2), H - h / 2)
            self.pintar_jugador((int(cx - w / 2), int(cy - h / 2), int(cx + w / 2), int(cy + h / 2)))
            return
        from heatmap_ia.seleccion import caja_mas_cercana
        if self.manual:                       # la caja a mano anterior se reemplaza
            self.cajas, self.manual = self.cajas[:-1], False
        k = caja_mas_cercana(self.cajas, (u, v), max_dist=40 / esc + 20) if len(self.cajas) else None
        if k is None:   # la IA no lo detecto: caja del tamano tipico de las detecciones, centrada en el clic
            h = float(np.percentile(self.cajas[:, 3] - self.cajas[:, 1], 75)) if len(self.cajas) else 40.0   # p75: las falsas son chicas
            self.cajas = np.vstack([self.cajas, [u - 0.22 * h, v - 0.5 * h, u + 0.22 * h, v + 0.5 * h]])
            k, self.manual = len(self.cajas) - 1, True
        self.sel = k
        self.mostrar_eleccion()

    def mostrar_eleccion(self):
        self.pintar_jugador(self.vista)
        if self.sel is None:
            return
        x0, y0, x1, y1 = [int(c) for c in self.cajas[self.sel]]
        m = int(0.35 * (y1 - y0))
        rec = self.img0[max(y0 - m, 0):y1 + m, max(x0 - m, 0):x1 + m]
        esc = 170 / max(rec.shape[0], 1)
        rec = cv2.resize(rec, (max(int(rec.shape[1] * esc), 1), 170), interpolation=cv2.INTER_CUBIC)
        self.l_foto.foto = ImageTk.PhotoImage(Image.fromarray(rec[..., ::-1]))
        self.l_foto.config(image=self.l_foto.foto, width=0, height=0, text="")
        self.estilo_aviso(self.l_estado, "aviso" if self.manual else "info")
        self.l_estado.config(text="Jugador elegido a mano: la IA no lo había detectado, así que puede perderlo más "
                                  "seguido (el modo asistido ayuda). Si no es él, haz clic en otro." if self.manual else
                                  "Jugador elegido. Si no es él, haz clic en otro.")
        self.b_sig.config(state="normal")

    # ---------- 4. proceso ----------
    def paso_proceso(self):
        self.titulo("Generando el mapa de calor",
                    "El sistema sigue al jugador cuadro a cuadro. Puedes dejarlo trabajar; si necesita ayuda, "
                    "se abrirá una ventana y te lo diremos aquí.")
        zona, lado = self.columnas()
        fila = tk.Frame(zona, bg=PAPEL)
        fila.pack(fill="x")
        self.l_pct = tk.Label(fila, text="0%", font=(DISPLAY, 44), bg=PAPEL, fg=CESPED)
        self.l_pct.pack(side="left")
        textos = tk.Frame(fila, bg=PAPEL)
        textos.pack(side="left", padx=18, anchor="s", pady=(0, 10))
        self.l_fase = tk.Label(textos, text="Preparando…", font=("Segoe UI Semibold", 13), bg=PAPEL, fg=TINTA,
                               anchor="w", justify="left", wraplength=700)
        self.l_fase.pack(anchor="w")
        self.l_tiempo = ttk.Label(textos, text="del tramo elegido", style="Tenue.TLabel")
        self.l_tiempo.pack(anchor="w")
        self.barra = ttk.Progressbar(zona, maximum=1.0)
        self.barra.pack(fill="x", pady=(6, 0))
        self.l_ayuda = self.aviso(zona, "", "aviso", wrap=900, mostrar=False)

        self.b_detalles = ttk.Button(zona, text="Ver detalles técnicos", command=self.alternar_detalles)
        self.b_detalles.pack(anchor="w", pady=(18, 6))
        self.log = tk.Text(zona, height=14, bg="#e9eee8", fg=TINTA, relief="flat", font=("Consolas", 9),
                           padx=10, pady=8)

        ttk.Label(lado, text="Etapas", style="Seccion.TLabel").pack(anchor="w", pady=(0, 8))
        self.etapa_actual, self.l_etapas = -1, []
        for _, nombre in ETAPAS:
            f = tk.Frame(lado, bg=PAPEL)
            f.pack(anchor="w", fill="x", pady=4)
            marca = tk.Label(f, text="○", font=(DISPLAY, 13), bg=PAPEL, fg=BORDE, width=2)
            marca.pack(side="left")
            texto = tk.Label(f, text=nombre, font=CHICO, bg=PAPEL, fg=TENUE)
            texto.pack(side="left", padx=6)
            self.l_etapas.append((marca, texto))
        ttk.Label(lado, text=f"Jugador: {self.nombre.get().strip() or 'sin nombre'}\n"
                             f"Tramo: {mmss(self.inicio_s)} a {mmss(self.inicio_s + self.dur_min * 60)}\n"
                             f"Modo asistido: {'sí' if self.asistido.get() else 'no'}",
                  style="Chico.TLabel", justify="left").pack(anchor="w", pady=(22, 0))
        ttk.Button(self.pie, text="Cancelar", command=self.cancelar).pack(side="left")

        self.salida = SALIDAS / f"{self.video.stem}_{datetime.now():%Y%m%d_%H%M%S}"
        cmd = comando(self.video, self.inicio_s, self.dur_min * 60, self.salida, self.cajas[self.sel], self.cal,
                      self.nombre.get(), self.asistido.get(), self.orient.get())
        self.f0 = self.n_inicial()
        self.f1 = min(self.vid.n, self.f0 + int(self.dur_min * 60 * self.vid.fps))
        env = dict(os.environ, YOLO_OFFLINE="true", PYTHONIOENCODING="utf-8")
        self.proc = subprocess.Popen(cmd, cwd=RAIZ, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     text=True, encoding="utf-8", errors="replace",
                                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.lineas, self.cola, self.t0 = [], queue.Queue(), time.time()
        threading.Thread(target=lambda: [self.cola.put(l) for l in self.proc.stdout] and None, daemon=True).start()
        self.after(200, self.leer_proceso)

    def alternar_detalles(self):
        if self.log.winfo_ismapped():
            self.log.pack_forget()
            self.b_detalles.config(text="Ver detalles técnicos")
        else:
            self.log.pack(fill="both", expand=True)
            self.b_detalles.config(text="Ocultar detalles técnicos")

    def marcar_etapa(self, i):
        """Etapas anteriores hechas, la i en curso."""
        self.etapa_actual = max(self.etapa_actual, i)
        for j, (marca, texto) in enumerate(self.l_etapas):
            hecho, actual = j < self.etapa_actual, j == self.etapa_actual
            marca.config(text="✓" if hecho else "●" if actual else "○", fg=CESPED if hecho or actual else BORDE)
            texto.config(fg=TINTA if actual else TENUE, font=TEXTO_B if actual else CHICO)

    def leer_proceso(self):
        if self.paso != 3:
            return
        while not self.cola.empty():
            l = self.cola.get()
            self.lineas.append(l)
            self.log.insert("end", l)
            self.log.see("end")
            if (f := fase(l)) is not None:
                ayuda = "ayuda" in f or "Marca los puntos" in l
                if ayuda:
                    self.l_ayuda.config(text=f)
                    self.l_ayuda.pack(anchor="w", fill="x", pady=(12, 0), after=self.barra)
                else:
                    self.l_ayuda.pack_forget()
                    self.l_fase.config(text=f)
            if (i := etapa(l)) is not None:
                self.marcar_etapa(i)
            if (a := avance(l, self.f0, self.f1)) is not None:
                self.barra["value"] = a
                self.l_pct.config(text=f"{a:.0%}")
                if a > 0.02:
                    resta = (time.time() - self.t0) * (1 - a) / a
                    self.l_tiempo.config(text=f"del tramo elegido   Faltan unos {resta / 60:.0f} min")
        if self.proc.poll() is None or not self.cola.empty():
            self.after(300, self.leer_proceso)
            return
        if self.proc.returncode == 0 and (self.salida / "mapa_calor.png").exists():
            self.ir(4)
        else:
            self.l_fase.config(text="El proceso se detuvo", fg=ROJO)
            self.l_ayuda.config(text=mensaje_error("".join(self.lineas)))
            self.estilo_aviso(self.l_ayuda, "error")
            self.l_ayuda.pack(anchor="w", fill="x", pady=(12, 0), after=self.barra)
            if not self.log.winfo_ismapped():
                self.alternar_detalles()
            for w in self.pie.winfo_children():
                w.destroy()
            ttk.Button(self.pie, text="Volver a elegir jugador", command=lambda: self.ir(2)).pack(side="left")
            ttk.Button(self.pie, text="Empezar de nuevo", style="Primario.TButton", command=self.reiniciar).pack(side="right")

    def cancelar(self):
        if messagebox.askyesno("Cancelar", "¿Detener el proceso? Se perderá lo avanzado de este mapa."):
            self.proc.terminate()
            self.ir(2)

    # ---------- 5. resultado ----------
    def paso_resultado(self):
        self.titulo("Mapa de calor listo",
                    "Lee el aviso de la imagen: indica cuánto error puede tener.")
        zona, lado = self.columnas(300)
        self.cv_res = tk.Canvas(zona, bg=LIENZO, highlightthickness=0, cursor="hand2")
        self.cv_res.pack(fill="both", expand=True)
        img = cv2.imread(str(self.salida / "mapa_calor.png"))
        self.cv_res.bind("<Configure>", lambda e: self.pintar(self.cv_res, img))
        self.cv_res.bind("<Double-Button-1>", lambda e: os.startfile(self.salida / "mapa_calor.png"))
        ttk.Label(zona, text="Doble clic en el mapa para verlo en tamaño completo.", style="Chico.TLabel").pack(
            anchor="w", pady=(8, 0))

        ttk.Label(lado, text="Guardar", style="Seccion.TLabel").pack(anchor="w", pady=(0, 4))
        ttk.Label(lado, text="Guárdalo en alta calidad (PNG, unos 3350 × 2080 px) o como PDF para documentos.",
                  style="Chico.TLabel", wraplength=290).pack(anchor="w", pady=(0, 10))
        self.b_sig = ttk.Button(lado, text="Guardar mapa…", style="Primario.TButton", command=self.guardar)
        self.b_sig.pack(anchor="w", fill="x")
        ttk.Label(lado, text="Revisar", style="Seccion.TLabel").pack(anchor="w", pady=(26, 6))
        ttk.Button(lado, text="Abrir carpeta de resultados", command=lambda: os.startfile(self.salida)).pack(
            anchor="w", fill="x", pady=3)
        ttk.Button(lado, text="Revisar la calibración",
                   command=lambda: os.startfile(self.salida / "verificacion_calibracion.jpg")).pack(anchor="w", fill="x", pady=3)
        ttk.Label(lado, text="La calibración está bien si las líneas amarillas caen sobre las de la cancha.",
                  style="Chico.TLabel", wraplength=290).pack(anchor="w", pady=(2, 0))
        ttk.Button(self.pie, text="Generar otro mapa", command=self.reiniciar).pack(side="left")
        ttk.Label(self.pie, text="Vuelve al paso 1 para elegir otro video o jugador.", style="Chico.TLabel").pack(
            side="left", padx=14)

    def guardar(self):
        nombre = re.sub(r"[^\w-]+", "_", self.nombre.get().strip()) or "jugador"
        ruta = filedialog.asksaveasfilename(title="Guardar mapa de calor", initialfile=f"mapa_calor_{nombre}.png",
                                            defaultextension=".png", filetypes=[("Imagen PNG", "*.png"), ("PDF", "*.pdf")])
        if ruta:
            ext = ".pdf" if ruta.lower().endswith(".pdf") else ".png"
            shutil.copy(self.salida / f"mapa_calor{ext}", ruta)
            messagebox.showinfo("Guardado", f"Mapa guardado en:\n{ruta}")


def detectar_cli(video, n, cal=None):
    """Modo --detectar: imprime en JSON las cajas de las personas del cuadro n (la usa la ventana).
    Con la calibracion de ese cuadro, solo las que pueden ser jugadores (dentro de la cancha, tamano de persona)."""
    from heatmap_ia.calibracion import cargar_calibracion
    from heatmap_ia.deteccion import elegir_detector, filtrar_cancha
    from heatmap_ia.video import Video
    v = Video(video)
    img = v.frame(int(n))
    afinado = RAIZ / "modelos" / "detector_futbol.pt"   # misma eleccion que mapa_calor.py
    det, _ = elegir_detector(img, str(afinado if afinado.exists() else RAIZ / "yolov8s.pt"))
    B = np.asarray(det.detectar(img)[0], float).reshape(-1, 4)
    if cal and Path(cal).exists():
        B = B[filtrar_cancha(B, cargar_calibracion(cal, v.ancho, v.alto)[0].a_metros, img)]
    print(json.dumps(B.round(1).tolist()))


def correr_script(nombre, args):
    """Modo --script del .exe: corre otro script del proyecto (incluido como fuente) con este mismo ejecutable.
    Un .exe sin consola arranca con sys.stdout = None: se reabre la salida que entrega la ventana (tuberia)."""
    import runpy
    if sys.stdout is None:
        try:
            sys.stdout = sys.stderr = open(1, "w", encoding="utf-8", buffering=1, closefd=False)
        except OSError:
            sys.stdout = sys.stderr = open(os.devnull, "w")
    sys.argv = [nombre, *args]
    try:
        runpy.run_path(str(RAIZ / nombre), run_name="__main__")
    except Exception:   # sin esto, el .exe sin consola abre un dialogo oculto y el proceso queda esperando
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--script"]:
        correr_script(sys.argv[2], sys.argv[3:])
    elif sys.argv[1:2] == ["--detectar"]:
        detectar_cli(*sys.argv[2:5])
    else:
        App().mainloop()
