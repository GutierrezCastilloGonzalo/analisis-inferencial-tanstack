"""Tests del PROY: las cuentas matriciales a mano deben coincidir con
numpy.linalg.lstsq y con scipy, y los datos deben ser la misma muestra."""
import math

import numpy as np
import pytest
from scipy import stats

import analisis as A
import analisis_proy as P


@pytest.fixture(scope="module")
def r():
    return P.informe()


@pytest.fixture(scope="module")
def datos():
    issues = P.cargar_muestra_proy()["issues"]
    con, y, x1, x2 = P.variables(issues)
    return issues, con, y, x1, x2, P.matriz_x(x1, x2)


# --- los datos -----------------------------------------------------------
def test_misma_muestra_que_apf1_y_apf2(r):
    assert r["datos"]["misma_muestra_que_apf1"]
    assert r["datos"]["n_muestra"] == 100


def test_cierre_coincide_con_el_censo(datos):
    issues = datos[0]
    censo = {i["number"]: i for i in A.cargar_censo()}
    for i in issues:
        assert i["closed_at"] == censo[i["number"]]["closed_at"]


def test_84_con_respuesta_y_16_sin(r):
    assert r["datos"]["n_modelo"] == 84
    assert r["datos"]["n_sin_respuesta"] == 16
    assert len(r["sin_respuesta"]["numeros_sin"]) == 16


def test_controles_internos(r):
    assert all(r["controles"].values()), r["controles"]


# --- estimacion matricial ------------------------------------------------
def test_b_matricial_contra_lstsq(r, datos):
    *_, y, x1, x2, X = datos
    b_ls = np.linalg.lstsq(X, y, rcond=None)[0]
    assert np.allclose(r["modelo"]["b"], b_ls, atol=1e-10)


def test_inversa_por_producto(r):
    xtx = np.array(r["modelo"]["xtx"])
    inv = np.array(r["modelo"]["xtx_inv"])
    assert np.allclose(xtx @ inv, np.eye(3), atol=1e-10)


def test_cifras_de_la_exploracion(r):
    m = r["modelo"]
    assert m["b"] == pytest.approx([1.037, 0.591, 1.749], abs=5e-4)
    assert m["r2"] == pytest.approx(0.516, abs=5e-4)
    assert m["r2_ajustado"] == pytest.approx(0.504, abs=5e-4)
    assert [c["t"] for c in m["coeficientes"]] == pytest.approx([1.90, 8.09, 5.35], abs=5e-3)


def test_regresion_simple_contra_linregress(r, datos):
    *_, y, x1, x2, X = datos
    lr = stats.linregress(x1, y)
    s = r["simple"]
    assert s["b"] == pytest.approx([lr.intercept, lr.slope])
    assert s["coeficientes"][1]["ee"] == pytest.approx(lr.stderr)
    assert s["coeficientes"][1]["p_valor"] == pytest.approx(lr.pvalue, rel=1e-6)


# --- correlacion ---------------------------------------------------------
@pytest.mark.parametrize("par", ["y_x1", "y_x2", "x1_x2"])
def test_prueba_rho_contra_pearsonr(r, datos, par):
    *_, y, x1, x2, X = datos
    v = {"y": y, "x1": x1, "x2": x2}
    a, b = par.split("_")
    pr = stats.pearsonr(v[a], v[b])
    c = r["correlaciones"][par]
    assert c["r"] == pytest.approx(pr.statistic)
    assert c["p_valor"] == pytest.approx(pr.pvalue, rel=1e-6)


def test_r_multiple_es_correlacion_y_ajustados(r, datos):
    *_, y, x1, x2, X = datos
    ajust = X @ np.array(r["modelo"]["b"])
    assert r["modelo"]["r_multiple"] == pytest.approx(np.corrcoef(y, ajust)[0, 1])


# --- ANOVA y t -----------------------------------------------------------
def test_anova(r):
    a = r["modelo"]["anova"]
    assert a["scr"] + a["sce"] == pytest.approx(a["sct"])
    assert a["gl_r"] + a["gl_e"] == a["gl_t"] == 83
    assert a["f"] == pytest.approx((a["scr"] / 2) / (a["sce"] / 81))
    assert a["p_valor"] == pytest.approx(stats.f.sf(a["f"], 2, 81))
    assert r["modelo"]["r2"] == pytest.approx(a["scr"] / a["sct"])


def test_t_de_b2_al_cuadrado_es_f_parcial(r, datos):
    """t^2 de b2 = F parcial de agregar x2 al modelo con solo x1."""
    a = r["modelo"]["anova"]
    sce_simple = r["simple"]["anova"]["sce"]
    f_parcial = (sce_simple - a["sce"]) / (a["sce"] / a["gl_e"])
    assert r["modelo"]["coeficientes"][2]["t"] ** 2 == pytest.approx(f_parcial)


def test_vif_dos_predictores(r):
    rr = r["correlaciones"]["x1_x2"]["r"]
    assert r["vif"] == pytest.approx(1 / (1 - rr ** 2))
    assert r["vif"] < 1.05


# --- IC de la media e intervalo de prediccion -----------------------------
def test_intervalos_con_proyeccion_independiente(r, datos):
    """Recalcula h00 y los intervalos con lstsq, sin la inversa del analisis."""
    *_, y, x1, x2, X = datos
    p = r["punto"]
    x0 = np.array([1, math.log(24), math.log(4)])
    b, res, *_ = np.linalg.lstsq(X, y, rcond=None)
    s2 = res[0] / (len(y) - 3)
    # h00 = x0' (X'X)^-1 x0 = ||z||^2 con X'X z = x0  -> z por lstsq sobre la raiz
    q, rr = np.linalg.qr(X)
    w = np.linalg.solve(rr.T, x0)
    h00 = float(w @ w)
    t = stats.t.ppf(0.975, len(y) - 3)
    y0 = float(x0 @ b)
    assert p["h00"] == pytest.approx(h00)
    assert p["y0"] == pytest.approx(y0)
    assert p["ic_media_log"] == pytest.approx([y0 - t * math.sqrt(s2 * h00),
                                               y0 + t * math.sqrt(s2 * h00)])
    assert p["ip_log"] == pytest.approx([y0 - t * math.sqrt(s2 * (1 + h00)),
                                         y0 + t * math.sqrt(s2 * (1 + h00))])


def test_ip_contiene_al_ic(r):
    p = r["punto"]
    assert p["ip_horas"][0] < p["ic_media_horas"][0] < p["mediana_horas"]
    assert p["mediana_horas"] < p["ic_media_horas"][1] < p["ip_horas"][1]


def test_retransformacion_es_mediana(r):
    p = r["punto"]
    assert p["mediana_horas"] == pytest.approx(math.exp(p["y0"]))
    assert p["media_lognormal_horas"] > p["mediana_horas"]


def test_probabilidad_168_es_complemento_de_la_t(r):
    p = r["punto"]
    z = (math.log(168) - p["y0"]) / p["ee_pred"]
    assert p["p_mas_de_168"] == pytest.approx(1 - stats.t.cdf(z, p["gl"]))


def test_escenarios_crecen_con_la_demora(r):
    med = [e["mediana_horas"] for e in r["escenarios"]]
    assert med == sorted(med)


# --- supuestos -----------------------------------------------------------
def test_shapiro_contra_scipy(r, datos):
    *_, y, x1, x2, X = datos
    e = y - X @ np.array(r["modelo"]["b"])
    assert r["supuestos"]["shapiro"]["w"] == pytest.approx(stats.shapiro(e).statistic)


def test_breusch_pagan_contra_regresion_auxiliar_lstsq(r, datos):
    *_, y, x1, x2, X = datos
    e = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    u = e ** 2
    g = np.linalg.lstsq(X, u, rcond=None)[0]
    r2 = 1 - np.sum((u - X @ g) ** 2) / np.sum((u - u.mean()) ** 2)
    assert r["supuestos"]["breusch_pagan"]["lm"] == pytest.approx(len(u) * r2)


def test_hc3_contra_formula_por_observacion(r, datos):
    *_, y, x1, x2, X = datos
    inv = np.linalg.inv(X.T @ X)
    e = y - X @ (inv @ X.T @ y)
    meat = np.zeros((3, 3))
    for xi, ei in zip(X, e):
        hii = xi @ inv @ xi
        meat += np.outer(xi, xi) * ei ** 2 / (1 - hii) ** 2
    ee = np.sqrt(np.diag(inv @ meat @ inv))
    got = [c["ee_hc3"] for c in r["supuestos"]["errores_robustos_hc3"]]
    assert got == pytest.approx(ee)


def test_durbin_watson_formula(r, datos):
    issues, con, y, x1, x2, X = datos
    e = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    orden = np.argsort([i["created_at"] for i in con], kind="stable")
    eo = e[orden]
    d = np.sum((eo[1:] - eo[:-1]) ** 2) / np.sum(eo ** 2)
    assert r["supuestos"]["durbin_watson"]["d"] == pytest.approx(d)


def test_durbin_watson_simulado_centrado_en_dos(r):
    sim = r["supuestos"]["durbin_watson"]["simulado"]
    assert sim["media_d_bajo_h0"] == pytest.approx(2, abs=0.05)


# --- apoyo ---------------------------------------------------------------
def test_mann_whitney_sin_respuesta_contra_scipy(r, datos):
    issues = datos[0]
    g1 = [A.horas_resolucion(i) for i in issues if i["horas_primera_respuesta"] is not None]
    g2 = [A.horas_resolucion(i) for i in issues if i["horas_primera_respuesta"] is None]
    c = stats.mannwhitneyu(g1, g2, alternative="two-sided", method="asymptotic",
                           use_continuity=False)
    assert r["sin_respuesta"]["p_valor"] == pytest.approx(c.pvalue)


def test_sensibilidad_excluye_cierres_con_comentario(r):
    s = r["sensibilidad"]
    assert s["n_excluidos"] >= s["n_excluidos_estrictos"]
    assert s["modelo"]["n"] == 84 - s["n_excluidos"]
    assert s["modelo"]["coeficientes"][1]["rechaza_h0"]
