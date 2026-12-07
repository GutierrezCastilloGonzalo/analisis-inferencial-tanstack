#!/usr/bin/env python3
"""Figuras del PROY, en PDF vectorial y PNG (para la presentacion).

Se dibujan al ancho del texto del informe (16 cm = 6,3 pulgadas), de modo que
el tamanio de letra que se fija aca es el que se lee impreso.
"""
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

import analisis as A
import analisis_proy as P

IMG = Path(__file__).parent / "img"
IMG.mkdir(exist_ok=True)
ROJO, TINTA, GRIS = "#B50D30", "#1F1B1C", "#8C8C8C"
ANCHO = 6.3
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 9,
                     "axes.titlesize": 9, "axes.labelsize": 9,
                     "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
                     "legend.fontsize": 8.5})


def _limpio(ax):
    ax.spines[["top", "right"]].set_visible(False)


def _guardar(fig, nombre):
    fig.tight_layout()
    fig.savefig(IMG / f"{nombre}.pdf")
    fig.savefig(IMG / f"{nombre}.png", dpi=200)
    plt.close(fig)


def dispersion(y, x1, x2):
    """Cada predictor contra ln(horas), con su recta de regresion simple."""
    fig, axs = plt.subplots(1, 2, figsize=(ANCHO, 2.9), sharey=True)
    for ax, x, etq in ((axs[0], x1, "ln(horas hasta la primera respuesta)"),
                       (axs[1], x2, "ln(1 + comentarios)")):
        lr = stats.linregress(x, y)
        ax.scatter(x, y, s=12, color=TINTA, alpha=0.8)
        xs = np.linspace(x.min(), x.max(), 50)
        ax.plot(xs, lr.intercept + lr.slope * xs, color=ROJO, lw=1.5)
        ax.set_xlabel(etq)
        signo = "+" if lr.slope >= 0 else "−"
        ax.set_title(f"ŷ = {lr.intercept:.2f} {signo} {abs(lr.slope):.2f}x   (r = {lr.rvalue:.3f})"
                     .replace(".", ","))
        _limpio(ax)
    axs[0].set_ylabel("ln(horas hasta el cierre)")
    _guardar(fig, "proy-dispersion")


def residuos(r, y, x1, x2, con):
    X = P.matriz_x(x1, x2)
    b = np.array(r["modelo"]["b"])
    aj = X @ b
    e = y - aj
    fig, axs = plt.subplots(1, 3, figsize=(ANCHO, 2.5))
    a = axs[0]
    a.scatter(aj, e, s=10, color=TINTA, alpha=0.8)
    a.axhline(0, color=ROJO, lw=1)
    a.set_xlabel("Valor ajustado ŷ")
    a.set_ylabel("Residuo e = y − ŷ")
    a.set_title("Residuos vs. ajustados")
    a = axs[1]
    (teo, obs), (pend, orden, _) = stats.probplot(e / e.std(ddof=3), dist="norm")
    a.scatter(teo, obs, s=10, color=TINTA)
    a.plot(teo, teo, color=ROJO, lw=1)
    a.set_xlabel("Cuantil normal teórico")
    a.set_ylabel("Residuo estandarizado")
    a.set_title("Q-Q normal")
    a = axs[2]
    orden_c = sorted(range(len(con)), key=lambda j: con[j]["created_at"])
    a.plot(range(1, len(e) + 1), e[orden_c], color=TINTA, lw=0.8, marker="o", ms=2.5)
    a.axhline(0, color=ROJO, lw=1)
    a.set_xlabel("Orden de creación")
    a.set_ylabel("Residuo")
    a.set_title("Residuos en el tiempo")
    for a in axs:
        _limpio(a)
    _guardar(fig, "proy-residuos")


def prediccion(r, y, x1, x2):
    """Mediana predicha, IC de la media e intervalo de prediccion, en horas,
    para un issue con 3 comentarios segun la demora de la primera respuesta."""
    from analisis_proy import cargar_muestra_proy, variables, matriz_x, mco, intervalos_en
    con, *_ = variables(cargar_muestra_proy()["issues"])
    m = mco(matriz_x(x1, x2), y)
    hs = np.exp(np.linspace(math.log(0.1), math.log(2000), 80))
    pts = [intervalos_en(m, h, P.X0_COMENTARIOS) for h in hs]
    med = [p["mediana_horas"] for p in pts]
    fig, ax = plt.subplots(figsize=(ANCHO, 3.0))
    ax.fill_between(hs, [p["ip_horas"][0] for p in pts], [p["ip_horas"][1] for p in pts],
                    color=GRIS, alpha=0.25, lw=0, label="Intervalo de predicción 95 % (un issue)")
    ax.fill_between(hs, [p["ic_media_horas"][0] for p in pts],
                    [p["ic_media_horas"][1] for p in pts],
                    color=ROJO, alpha=0.25, lw=0, label="IC 95 % de la respuesta media")
    ax.plot(hs, med, color=ROJO, lw=1.6, label="Mediana predicha (3 comentarios)")
    sel = np.array([i["comments"] == P.X0_COMENTARIOS for i in con])
    ax.scatter(np.exp(x1[sel]), np.exp(y[sel]), s=14, color=TINTA, zorder=3,
               label="Issues de la muestra con 3 comentarios")
    ax.axhline(A.UMBRAL_H, color=TINTA, lw=0.9, ls="--")
    ax.text(0.11, A.UMBRAL_H * 1.25, "168 h (una semana)", fontsize=8.5)
    p0 = r["punto"]
    ax.plot([p0["horas_1ra"]] * 2, p0["ic_media_horas"], color=ROJO, lw=3)
    ax.annotate("punto x₀: 24 h", xy=(p0["horas_1ra"], p0["ic_media_horas"][0]),
                xytext=(p0["horas_1ra"] * 1.6, 12), fontsize=8.5,
                arrowprops={"arrowstyle": "-", "color": ROJO, "lw": 0.8})
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Horas hasta la primera respuesta (escala log)")
    ax.set_ylabel("Horas hasta el cierre (escala log)")
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    ax.set_ylim(0.5, 1e5)
    _limpio(ax)
    _guardar(fig, "proy-prediccion")


if __name__ == "__main__":
    r = P.informe()
    con, y, x1, x2 = P.variables(P.cargar_muestra_proy()["issues"])
    dispersion(y, x1, x2)
    residuos(r, y, x1, x2, con)
    prediccion(r, y, x1, x2)
    print("figuras escritas en", IMG)
