#!/usr/bin/env python3
"""Analisis del Proyecto Final (PROY): regresion lineal multiple sobre la MISMA
muestra del APF1 y el APF2, ampliada con el tiempo hasta la primera respuesta.

Modelo (unidad 4 del curso):

    ln(horas_cierre) = b0 + b1 * ln(horas_primera_respuesta) + b2 * ln(1 + comentarios)

Todo se calcula a mano con numpy, con las formulas matriciales del curso:
b = (X'X)^-1 X'y, la tabla ANOVA, las t de cada coeficiente, el IC de la
respuesta media y el intervalo de prediccion. scipy solo aporta los valores de
tabla (t, F, chi cuadrado, normal) y, en test_proy.py, los controles.

Todas las cifras del informe salen de resultados_proy.json.
"""
import json
import math
import statistics
from pathlib import Path

import numpy as np
from scipy import stats

import analisis as A
import analisis_apf2 as B

ALFA = 0.05
PISO_H = 0.01               # horas acotadas por abajo antes del logaritmo (APF1)
MUESTRA_PROY = Path(__file__).parent / "datos" / "muestra_proy.json"

# Punto de prediccion: un issue que recibe su primera respuesta al dia (24 h)
# y acumula 3 comentarios, valores tipicos de la muestra (ver "descriptivos").
X0_HORAS_1RA = 24.0
X0_COMENTARIOS = 3

# Escenarios para traducir el modelo a una meta de primera respuesta.
ESCENARIOS_1RA = [2.0, 24.0, 72.0, 168.0]

# Durbin-Watson, alfa = 0,05, k' = 2 regresores. Tabla de Savin y White (1977),
# fila n = 85, la mas cercana a n = 84 (la tabla salta de 5 en 5).
DW_TABLA_N = 85
DW_DL = 1.600
DW_DU = 1.696

# Umbral para el analisis de sensibilidad: la "primera respuesta" que llega en
# el ultimo 1 % de la vida del issue, o despues, es en la practica el
# comentario con que se cierra y amarra mecanicamente x1 con y.
UMBRAL_CIERRE_CON_COMENTARIO = 0.99


# --------------------------------------------------------------------------
# datos
# --------------------------------------------------------------------------
def cargar_muestra_proy(ruta=MUESTRA_PROY):
    return json.loads(Path(ruta).read_text(encoding="utf8"))


def ln_h(x):
    return math.log(max(x, PISO_H))


def variables(issues):
    """Vectores y, x1, x2 de los issues que recibieron primera respuesta."""
    con = [i for i in issues if i["horas_primera_respuesta"] is not None]
    y = np.array([ln_h(A.horas_resolucion(i)) for i in con])
    x1 = np.array([ln_h(i["horas_primera_respuesta"]) for i in con])
    x2 = np.array([math.log(1 + i["comments"]) for i in con])
    return con, y, x1, x2


def resumen(v):
    v = sorted(v)
    q1, _, q3 = statistics.quantiles(v, n=4, method="inclusive")
    return {"n": len(v), "media": statistics.mean(v), "mediana": statistics.median(v),
            "desv": statistics.stdev(v), "q1": q1, "q3": q3,
            "minimo": v[0], "maximo": v[-1]}


# --------------------------------------------------------------------------
# correlacion (semana 14): r de Pearson y prueba t de rho = 0
# --------------------------------------------------------------------------
def pearson(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    da, db = a - a.mean(), b - b.mean()
    return float((da @ db) / math.sqrt((da @ da) * (db @ db)))


def prueba_rho(a, b):
    """H0: rho = 0 frente a H1: rho != 0. t = r sqrt(n-2) / sqrt(1-r^2)."""
    n = len(a)
    r = pearson(a, b)
    gl = n - 2
    t = r * math.sqrt(gl) / math.sqrt(1 - r ** 2)
    critico = float(stats.t.ppf(1 - ALFA / 2, gl))
    return {"r": r, "r2": r ** 2, "n": n, "gl": gl, "t": t, "t_critico": critico,
            "p_valor": float(2 * stats.t.sf(abs(t), gl)),
            "rechaza_h0": bool(abs(t) > critico)}


# --------------------------------------------------------------------------
# regresion por teoria matricial (semanas 15 y 16)
# --------------------------------------------------------------------------
def mco(X, y):
    """Minimos cuadrados con las matrices del curso. Devuelve todo lo intermedio."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    n, p = X.shape
    xtx = X.T @ X
    xty = X.T @ y
    xtx_inv = np.linalg.inv(xtx)
    b = xtx_inv @ xty
    ajustados = X @ b
    e = y - ajustados
    sce = float(e @ e)                                   # suma de cuadrados del error
    sct = float((y - y.mean()) @ (y - y.mean()))         # total
    scr = sct - sce                                      # de la regresion
    k = p - 1
    gl_r, gl_e, gl_t = k, n - p, n - 1
    cmr, cme = scr / gl_r, sce / gl_e
    f = cmr / cme
    s = math.sqrt(cme)
    ee = np.sqrt(np.diag(cme * xtx_inv))
    t = b / ee
    t_crit = float(stats.t.ppf(1 - ALFA / 2, gl_e))
    r2 = scr / sct
    return {
        "n": n, "p": p, "k": k,
        "xtx": xtx.tolist(), "xty": xty.tolist(), "xtx_inv": xtx_inv.tolist(),
        "b": b.tolist(),
        "anova": {"scr": scr, "sce": sce, "sct": sct, "gl_r": gl_r, "gl_e": gl_e,
                  "gl_t": gl_t, "cmr": cmr, "cme": cme, "f": f,
                  "f_critico": float(stats.f.ppf(1 - ALFA, gl_r, gl_e)),
                  "p_valor": float(stats.f.sf(f, gl_r, gl_e)),
                  "rechaza_h0": bool(f > stats.f.ppf(1 - ALFA, gl_r, gl_e))},
        "r2": r2,
        "r2_ajustado": 1 - (sce / gl_e) / (sct / gl_t),
        "r_multiple": math.sqrt(r2),
        "s": s,
        "coeficientes": [
            {"b": float(b[j]), "ee": float(ee[j]), "t": float(t[j]),
             "t_critico": t_crit, "p_valor": float(2 * stats.t.sf(abs(t[j]), gl_e)),
             "rechaza_h0": bool(abs(t[j]) > t_crit),
             "ic_li": float(b[j] - t_crit * ee[j]), "ic_ls": float(b[j] + t_crit * ee[j])}
            for j in range(p)],
        "_e": e, "_ajustados": ajustados, "_xtx_inv": xtx_inv, "_b": b,
    }


def publico(m):
    """Quita los arreglos internos (los que empiezan con _) antes de serializar."""
    return {k: v for k, v in m.items() if not k.startswith("_")}


def matriz_x(x1, x2):
    return np.column_stack([np.ones(len(x1)), x1, x2])


# --------------------------------------------------------------------------
# IC de la respuesta media e intervalo de prediccion (semana 16)
# --------------------------------------------------------------------------
def intervalos_en(m, horas_1ra, comentarios):
    x0 = np.array([1.0, ln_h(horas_1ra), math.log(1 + comentarios)])
    h00 = float(x0 @ m["_xtx_inv"] @ x0)
    y0 = float(x0 @ m["_b"])
    s = m["s"]
    gl = m["anova"]["gl_e"]
    t = float(stats.t.ppf(1 - ALFA / 2, gl))
    ee_media = s * math.sqrt(h00)
    ee_pred = s * math.sqrt(1 + h00)
    ic = (y0 - t * ee_media, y0 + t * ee_media)
    ip = (y0 - t * ee_pred, y0 + t * ee_pred)
    # P(T > 168 h | x0): el nuevo ln(T) se distribuye como y0 + ee_pred * t(gl)
    t_168 = (math.log(A.UMBRAL_H) - y0) / ee_pred
    return {
        "horas_1ra": horas_1ra, "comentarios": comentarios, "x0": x0.tolist(),
        "h00": h00, "y0": y0, "t": t, "gl": gl, "s": s,
        "ee_media": ee_media, "ee_pred": ee_pred,
        "ic_media_log": list(ic), "ip_log": list(ip),
        # exp de la media del logaritmo es la MEDIANA de las horas, no la media
        "mediana_horas": math.exp(y0),
        "ic_media_horas": [math.exp(v) for v in ic],
        "ip_horas": [math.exp(v) for v in ip],
        "media_lognormal_horas": math.exp(y0 + s ** 2 / 2),
        "t_168": t_168,
        "p_mas_de_168": float(stats.t.sf(t_168, gl)),
    }


# --------------------------------------------------------------------------
# supuestos
# --------------------------------------------------------------------------
def breusch_pagan(X, e):
    """Version de Koenker: e^2 contra los regresores; LM = n R^2 ~ chi2(k)."""
    X = np.asarray(X, float)
    u = e ** 2
    aux = mco(X, u)
    n, k = len(e), X.shape[1] - 1
    lm = n * aux["r2"]
    critico = float(stats.chi2.ppf(1 - ALFA, k))
    return {"r2_auxiliar": aux["r2"], "n": n, "gl": k, "lm": lm,
            "chi2_critico": critico, "p_valor": float(stats.chi2.sf(lm, k)),
            "rechaza_h0": bool(lm > critico),
            "b_auxiliar": aux["b"],
            "t_auxiliar": [c["t"] for c in aux["coeficientes"]]}


def errores_robustos_hc3(m, X):
    """Errores estandar de White en la variante HC3 (Long y Ervin, 2000).

    V = (X'X)^-1 X' diag(e_i^2 / (1 - h_ii)^2) X (X'X)^-1. No supone varianza
    constante: es el remedio cuando Breusch-Pagan la rechaza.
    """
    X = np.asarray(X, float)
    inv = m["_xtx_inv"]
    e = m["_e"]
    hii = np.einsum("ij,jk,ik->i", X, inv, X)
    w = e ** 2 / (1 - hii) ** 2
    v = inv @ (X.T * w) @ X @ inv
    ee = np.sqrt(np.diag(v))
    gl = m["anova"]["gl_e"]
    t_crit = float(stats.t.ppf(1 - ALFA / 2, gl))
    t = m["_b"] / ee
    return [{"ee_hc3": float(ee[j]), "t_hc3": float(t[j]),
             "p_valor_hc3": float(2 * stats.t.sf(abs(t[j]), gl)),
             "ic_li_hc3": float(m["_b"][j] - t_crit * ee[j]),
             "ic_ls_hc3": float(m["_b"][j] + t_crit * ee[j])} for j in range(len(ee))]


def desv_residuos_por_tercio(e, x):
    """Desviacion de los residuos en cada tercio de x: muestra hacia donde se
    abre o se cierra la nube cuando la varianza no es constante."""
    q = np.quantile(x, [1 / 3, 2 / 3])
    grupos = [x < q[0], (x >= q[0]) & (x < q[1]), x >= q[1]]
    return [{"n": int(g.sum()), "desv": float(e[g].std(ddof=1))} for g in grupos]


def durbin_watson(e_en_orden):
    e = np.asarray(e_en_orden, float)
    d = float(np.sum(np.diff(e) ** 2) / np.sum(e ** 2))
    if d < DW_DL:
        dec = "autocorrelacion positiva"
    elif d > 4 - DW_DL:
        dec = "autocorrelacion negativa"
    elif DW_DU <= d <= 4 - DW_DU:
        dec = "no se rechaza H0"
    else:
        dec = "zona no concluyente"
    return {"d": d, "dl": DW_DL, "du": DW_DU, "n_tabla": DW_TABLA_N,
            "cuatro_menos_du": 4 - DW_DU, "decision": dec,
            "rechaza_h0": dec.startswith("autocorrelacion"),
            "rho_estimado": float(1 - d / 2)}


def durbin_watson_simulado(X, d_obs, replicas=20000, semilla=20260907):
    """p-valor bilateral de d por simulacion bajo H0 (errores normales iid).

    Control independiente de la tabla: los residuos simulados salen de la misma
    matriz X, asi que la distribucion de d es la exacta para estos datos.
    """
    X = np.asarray(X, float)
    rng = np.random.default_rng(semilla)
    m = np.eye(len(X)) - X @ np.linalg.inv(X.T @ X) @ X.T
    z = rng.standard_normal((replicas, len(X)))
    r = z @ m.T
    d = np.sum(np.diff(r, axis=1) ** 2, axis=1) / np.sum(r ** 2, axis=1)
    cola = min(np.mean(d <= d_obs), np.mean(d >= d_obs))
    return {"replicas": replicas, "p_valor": float(min(1.0, 2 * cola)),
            "media_d_bajo_h0": float(d.mean())}


def rachas_residuos(e_en_orden):
    """Rachas de signo de los residuos en orden de creacion (como en el APF2)."""
    signos = ["+" if v > 0 else "-" for v in e_en_orden if v != 0]
    n1, n2 = signos.count("+"), signos.count("-")
    g = 1 + sum(1 for a, b in zip(signos, signos[1:]) if a != b)
    mu = 2 * n1 * n2 / (n1 + n2) + 1
    var = (2 * n1 * n2 * (2 * n1 * n2 - n1 - n2)) / ((n1 + n2) ** 2 * (n1 + n2 - 1))
    z = (g - mu) / math.sqrt(var)
    return {"n1": n1, "n2": n2, "rachas": g, "mu_g": mu, "sigma_g": math.sqrt(var),
            "z": z, "p_valor": float(2 * stats.norm.sf(abs(z))),
            "rechaza_h0": bool(abs(z) > B.Z_ALFA_BI)}


def supuestos(m, X, con):
    e = m["_e"]
    orden = sorted(range(len(con)), key=lambda j: con[j]["created_at"])
    e_ord = e[orden]
    hii = np.einsum("ij,jk,ik->i", X, m["_xtx_inv"], X)
    estud = e / (m["s"] * np.sqrt(1 - hii))          # residuos estudentizados internos
    dw = durbin_watson(e_ord)
    return {
        "shapiro": B.shapiro_wilk(e),
        "ks": B.kolmogorov_smirnov(list(e)),
        "breusch_pagan": breusch_pagan(X, e),
        "desv_residuos_por_tercio_x1": desv_residuos_por_tercio(e, X[:, 1]),
        "errores_robustos_hc3": errores_robustos_hc3(m, X),
        "durbin_watson": {**dw, "simulado": durbin_watson_simulado(X, dw["d"])},
        "rachas": rachas_residuos(e_ord),
        "residuos_estudentizados": {
            "max_abs": float(np.max(np.abs(estud))),
            "n_mayor_2": int(np.sum(np.abs(estud) > 2)),
            "n_mayor_3": int(np.sum(np.abs(estud) > 3)),
            "issues_mayor_2": [con[j]["number"] for j in range(len(con)) if abs(estud[j]) > 2],
        },
        "apalancamiento_max": float(hii.max()),
        "apalancamiento_max_issue": con[int(np.argmax(hii))]["number"],
        # distancia de Cook: cuanto se mueve b si se quita la observacion i
        "cook_max": float(np.max(e ** 2 / (X.shape[1] * m["anova"]["cme"])
                                 * hii / (1 - hii) ** 2)),
        "cook_max_issue": con[int(np.argmax(e ** 2 * hii / (1 - hii) ** 2))]["number"],
        "apalancamiento_umbral_2p_n": 2 * X.shape[1] / len(X),
    }


# --------------------------------------------------------------------------
# seleccion de predictores: cada candidato se agrega al modelo de dos variables
# --------------------------------------------------------------------------
def candidatos(con, y, x1, x2):
    f = lambda k: np.array([i[k] for i in con], float)
    lista = {
        "ln(1 + reacciones)": np.log1p(f("reactions")),
        "ln(1 + comentaristas)": np.log1p(f("comentaristas")),
        "etiquetas": f("labels"),
        "ln(1 + largo del texto)": np.log1p(f("body_len")),
        "autor con vinculo (contributor o member)":
            np.array([i["author_association"] != "NONE" for i in con], float),
    }
    out = []
    base = matriz_x(x1, x2)
    for nombre, v in lista.items():
        m = mco(np.column_stack([base, v]), y)
        c = m["coeficientes"][-1]
        out.append({"variable": nombre, "r_con_y": pearson(v, y),
                    "r_con_x1": pearson(v, x1), "r_con_x2": pearson(v, x2),
                    "t_al_agregarla": c["t"], "p_al_agregarla": c["p_valor"],
                    "r2_con_ella": m["r2"]})
    # alternativa directa: reacciones EN LUGAR de comentarios
    alt = mco(matriz_x(x1, np.log1p(f("reactions"))), y)
    return {"agregados": out, "r2_x1_y_reacciones": alt["r2"]}


# --------------------------------------------------------------------------
# los 16 sin respuesta: ¿son distintos? (U de Mann-Whitney, como en el APF2)
# --------------------------------------------------------------------------
def sin_respuesta(issues):
    g1 = [A.horas_resolucion(i) for i in issues if i["horas_primera_respuesta"] is not None]
    g2 = [A.horas_resolucion(i) for i in issues if i["horas_primera_respuesta"] is None]
    n1, n2 = len(g1), len(g2)
    r = B.rangos(g1 + g2)
    r1, r2 = sum(r[:n1]), sum(r[n1:])
    u1 = n1 * n2 + n1 * (n1 + 1) / 2 - r1
    u2 = n1 * n2 + n2 * (n2 + 1) / 2 - r2
    u = min(u1, u2)
    mu = n1 * n2 / 2
    sigma = math.sqrt(n1 * n2 * (n1 + n2 + 1) / 12)
    z = (u - mu) / sigma
    sin = [i for i in issues if i["horas_primera_respuesta"] is None]
    return {"n_con": n1, "n_sin": n2, "mediana_con": statistics.median(g1),
            "mediana_sin": statistics.median(g2), "r1": r1, "r2": r2,
            "u1": u1, "u2": u2, "u": u, "mu_u": mu, "sigma_u": sigma, "z": z,
            "p_valor": float(2 * stats.norm.sf(abs(z))),
            "rechaza_h0": bool(abs(z) > B.Z_ALFA_BI),
            "comentarios_max_sin": max(i["comments"] for i in sin),
            "cerrados_por_el_autor_o_sin_comentario_ajeno": n2,
            "numeros_sin": sorted(i["number"] for i in sin)}


# --------------------------------------------------------------------------
# probabilidades con la Poisson semanal del APF2
# --------------------------------------------------------------------------
def probabilidades_poisson(censo, umbrales=(25, 34)):
    x = B.semanas_del_anio(censo)
    lam = statistics.mean(x)
    out = []
    for k in umbrales:
        p = float(stats.poisson.sf(k - 1, lam))          # P(X >= k)
        # a mano: 1 - sum_{j<k} e^-l l^j / j!
        mano = 1 - sum(math.exp(-lam) * lam ** j / math.factorial(j) for j in range(k))
        obs = sum(1 for v in x if v >= k)
        out.append({"k": k, "p_mayor_igual": mano, "control_scipy": p,
                    "semanas_esperadas": len(x) * mano, "semanas_observadas": obs})
    return {"lambda": lam, "semanas": len(x), "varianza": statistics.variance(x),
            "umbrales": out}


# --------------------------------------------------------------------------
def informe():
    datos = cargar_muestra_proy()
    issues = datos["issues"]
    censo = A.cargar_censo()
    muestra_apf1 = {i["number"] for i in A.extraer_muestra(censo)}
    con, y, x1, x2 = variables(issues)
    X = matriz_x(x1, x2)
    m = mco(X, y)
    simple = mco(matriz_x(x1, x2)[:, :2], y)
    hh = np.array([A.horas_resolucion(i) for i in con])
    h1 = np.array([i["horas_primera_respuesta"] for i in con])
    mask = h1 < UMBRAL_CIERRE_CON_COMENTARIO * hh
    sens = mco(matriz_x(x1[mask], x2[mask]), y[mask])
    r12 = pearson(x1, x2)
    coef = m["coeficientes"]
    r = {
        "datos": {
            "descargado_el": datos["descargado_el"],
            "n_muestra": len(issues),
            "n_modelo": len(con),
            "n_sin_respuesta": len(issues) - len(con),
            "misma_muestra_que_apf1": {i["number"] for i in issues} == muestra_apf1,
            "piso_horas": PISO_H,
            "n_con_piso": int(sum(1 for i in con
                                  if A.horas_resolucion(i) < PISO_H
                                  or i["horas_primera_respuesta"] < PISO_H)),
            "primera_respuesta_por": dict(sorted(
                {a: sum(1 for i in con if i["primera_respuesta_assoc"] == a)
                 for a in {i["primera_respuesta_assoc"] for i in con}}.items())),
        },
        "descriptivos": {
            "horas_cierre": resumen(hh),
            "horas_primera_respuesta": resumen(h1),
            "comentarios": resumen([i["comments"] for i in con]),
            "y_ln_horas": resumen(y),
            "x1_ln_primera": resumen(x1),
            "x2_ln_1_mas_com": resumen(x2),
            "pct_primera_en_24h": float(np.mean(h1 <= 24)),
        },
        "correlaciones": {
            "y_x1": prueba_rho(y, x1),
            "y_x2": prueba_rho(y, x2),
            "x1_x2": prueba_rho(x1, x2),
        },
        "vif": 1 / (1 - r12 ** 2),
        "simple": publico(simple),
        "modelo": publico(m),
        "elasticidades": {
            "b1_mas_10pct": 1.1 ** coef[1]["b"] - 1,
            "b1_doble": 2 ** coef[1]["b"] - 1,
            "b2_mas_10pct": 1.1 ** coef[2]["b"] - 1,
            "b2_doble": 2 ** coef[2]["b"] - 1,
        },
        "punto": intervalos_en(m, X0_HORAS_1RA, X0_COMENTARIOS),
        "escenarios": [intervalos_en(m, h, X0_COMENTARIOS) for h in ESCENARIOS_1RA],
        "supuestos": supuestos(m, X, con),
        "candidatos": candidatos(con, y, x1, x2),
        "sin_respuesta": sin_respuesta(issues),
        "sensibilidad": {
            "umbral": UMBRAL_CIERRE_CON_COMENTARIO,
            "n_excluidos": int((~mask).sum()),
            "n_excluidos_estrictos": int(np.sum(h1 >= hh)),
            "issues_excluidos": sorted(con[j]["number"] for j in range(len(con)) if not mask[j]),
            "modelo": {k: v for k, v in publico(sens).items()
                       if k in ("n", "b", "r2", "r2_ajustado", "coeficientes", "anova")},
        },
        "poisson": probabilidades_poisson(censo),
    }
    r["controles"] = {
        "b_contra_lstsq": bool(np.allclose(m["_b"], np.linalg.lstsq(X, y, rcond=None)[0])),
        "anova_cierra": bool(abs(m["anova"]["scr"] + m["anova"]["sce"] - m["anova"]["sct"]) < 1e-9),
        "simple_r2_es_r_al_cuadrado": bool(abs(simple["r2"] - r["correlaciones"]["y_x1"]["r2"]) < 1e-12),
        "ks_residuos_coincide": bool(abs(r["supuestos"]["ks"]["d"]
                                        - r["supuestos"]["ks"]["control_scipy_d"]) < 1e-9),
        "poisson_coincide": all(abs(u["p_mayor_igual"] - u["control_scipy"]) < 1e-9
                                for u in r["poisson"]["umbrales"]),
    }
    return r


if __name__ == "__main__":
    r = informe()
    salida = Path(__file__).parent / "resultados_proy.json"
    salida.write_text(json.dumps(r, indent=2, ensure_ascii=False, default=float),
                      encoding="utf8")
    print(json.dumps(r, indent=1, ensure_ascii=False, default=float))
    print(f"\nescrito en {salida}")
