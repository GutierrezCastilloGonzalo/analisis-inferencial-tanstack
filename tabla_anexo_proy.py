r"""Escribe las filas de la tabla del anexo del PROY: los 100 issues con horas
hasta el cierre, horas hasta la primera respuesta y comentarios.

Las filas se pegan dentro del tabular de cuerpo.tex (un \input dentro de un
tabular rompe la regla final de la tabla).

    uv run --system-certs python tabla_anexo_proy.py <salida.tex>
"""
import sys
from pathlib import Path

import analisis as A
import analisis_proy as P


def num(x):
    return f"${x:,.2f}$".replace(",", "X").replace(".", "{,}").replace("X", "")


issues = sorted(P.cargar_muestra_proy()["issues"], key=lambda i: i["number"])
filas = []
for i in issues:
    h1 = i["horas_primera_respuesta"]
    filas.append((str(i["number"]) + ("" if h1 is not None else "$^{*}$"),
                  num(A.horas_resolucion(i)), num(h1) if h1 is not None else "--",
                  str(i["comments"])))
k = 34
cols = [filas[j:j + k] for j in range(0, len(filas), k)]
out = []
for r in range(k):
    celdas = []
    for c in cols:
        celdas += list(c[r]) if r < len(c) else ["", "", "", ""]
    out.append(" & ".join(celdas) + r" \\")
Path(sys.argv[1]).write_text("\n".join(out) + "\n", encoding="utf8")
