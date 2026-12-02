"""Prueba rapida (sin ventanas) de la logica de la aplicacion: comando, avance y mensajes."""
from pathlib import Path
from app_mapa_calor import avance, comando, fase, leer_tiempo, mensaje_error

c = comando("v.mp4", 12.5, 300, Path("out"), (90, 180, 110.5, 220), None, " Dorsal 42 ", True)
assert c[c.index("--caja") + 1] == "90.0,180.0,110.5,220.0" and "--calibrar" in c and "--calibracion" not in c
assert c[c.index("--orientacion") + 1] == "horizontal"
assert c[c.index("--jugador") + 1] == "Dorsal 42" and c[-1] == "--asistido" and c[c.index("--inicio-s") + 1] == "12.500"
c = comando("v.mp4", 0, 60, Path("out"), (1, 2, 3, 4), Path("cal.csv"), "", False)
assert c[c.index("--calibracion") + 1] == "cal.csv" and "--jugador" not in c and "--asistido" not in c
assert avance("  frame 151: ok   conf 0.9", 1, 301) == 0.5 and avance("Detector: x", 1, 301) is None
assert avance("  frame 999: ok", 1, 301) == 1.0
assert "ayuda" in fase("  frame 40: el programa duda de la identidad -> clic") and fase("hola") is None
assert "clic" in mensaje_error("SystemExit: No se eligio ningun jugador (o no hay deteccion cerca del punto).")
c = comando("v.mp4", 0, 60, Path("o"), (1, 2, 3, 4), None, "", True, "vertical")
assert c[c.index("--orientacion") + 1] == "vertical"
assert leer_tiempo("12:30") == 750 and leer_tiempo("2") == 120 and leer_tiempo("1,5") == 90
assert leer_tiempo("abc") is None and leer_tiempo("3:75") is None
print("APP OK")
