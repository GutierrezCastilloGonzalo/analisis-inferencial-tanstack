# analisis-inferencial-tanstack

Análisis estadístico de la gestión de defectos del repositorio `TanStack/router`,
para el curso de Estadística Inferencial de la UTP.

**Vive en su propio repositorio a propósito.** El repo del periodo no aloja
subproyectos ni datasets: el ciclo anterior creció a 12,14 GB por eso. Allá queda
un puntero `.repo.yaml` de cuatro líneas.

Sirve a las tres entregas del mismo caso: el APF1 (intervalos de confianza), el
APF2 (pruebas de hipótesis) y el proyecto final (regresión).

## Correr

    uv run --system-certs python descargar_censo.py    # una sola vez
    uv run --system-certs --with scipy --with numpy python analisis.py
    uv run --system-certs --with matplotlib --with scipy --with numpy python graficos.py

APF2 (pruebas de hipotesis sobre la misma muestra):

    uv run --system-certs --with scipy --with numpy python analisis_apf2.py
    uv run --system-certs --with matplotlib --with scipy --with numpy python graficos_apf2.py
    uv run --system-certs python tabla_anexo_apf2.py <salida.tex>

Proyecto final (regresion lineal multiple sobre la misma muestra, ampliada con
el tiempo hasta la primera respuesta en `datos/muestra_proy.json`):

    uv run --system-certs python descargar_muestra_proy.py     # ya corrido: se niega a repetir
    uv run --system-certs --with scipy --with numpy python analisis_proy.py
    uv run --system-certs --with matplotlib --with scipy --with numpy python graficos_proy.py
    uv run --system-certs --with scipy --with numpy python tabla_anexo_proy.py <salida.tex>

`analisis_proy.py` estima `ln(horas_cierre) = b0 + b1 ln(horas_1ra_respuesta) +
b2 ln(1 + comentarios)` con las matrices del curso (`b = (X'X)^-1 X'y`), la
tabla ANOVA, las t, el IC de la respuesta media, el intervalo de prediccion y
los supuestos (Shapiro-Wilk, K-S, Breusch-Pagan, Durbin-Watson, rachas), todo
a mano con numpy. Escribe `resultados_proy.json`; `test_proy.py` lo controla
contra `numpy.linalg.lstsq` y scipy.

## Tests

    uv run --system-certs --with pytest --with scipy --with numpy python -m pytest -v

## El censo

`datos/censo.json` es una **proyección congelada** a los cinco campos que el
análisis usa. La respuesta cruda de la API (11 MB) queda gitignorada. Se congela
porque el censo cambia con el tiempo: rebajarlo dentro de un mes daría otro `N` y
los números del informe dejarían de reproducirse.
