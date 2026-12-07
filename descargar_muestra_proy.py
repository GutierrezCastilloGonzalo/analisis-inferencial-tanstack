"""Amplia los 100 issues de la muestra con los campos que necesita la regresion.

El censo congelado (datos/censo.json) solo guarda cinco campos. El proyecto
final necesita predictores que no estan ahi: reacciones, etiquetas,
author_association y el tiempo hasta la primera respuesta. Se bajan SOLO para
la muestra (la misma del APF1 y el APF2, semilla 20260907), con dos llamadas
por issue, y se congelan en datos/muestra_proy.json.

Correr una sola vez:
    uv run --system-certs python descargar_muestra_proy.py
"""
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from analisis import cargar_censo, extraer_muestra

REPO = "TanStack/router"
SALIDA = Path(__file__).parent / "datos" / "muestra_proy.json"


def api(ruta):
    r = subprocess.run(["gh", "api", ruta], capture_output=True, text=True, encoding="utf-8")
    if r.returncode:
        sys.exit(f"fallo la API en {ruta}: {r.stderr[:300]}")
    return json.loads(r.stdout)


def fecha(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def ampliar(issue):
    n = issue["number"]
    det = api(f"repos/{REPO}/issues/{n}")
    comentarios = api(f"repos/{REPO}/issues/{n}/comments?per_page=100")
    autor = det["user"]["login"]
    ajenos = [c for c in comentarios if c["user"]["login"] != autor]
    primera = ajenos[0] if ajenos else None
    creado = fecha(det["created_at"])
    return {
        **issue,
        "reactions": det["reactions"]["total_count"],
        "labels": len(det["labels"]),
        "author_association": det["author_association"],
        "body_len": len(det["body"] or ""),
        "comentaristas": len({c["user"]["login"] for c in comentarios}),
        "primera_respuesta_at": primera["created_at"] if primera else None,
        "primera_respuesta_assoc": primera["author_association"] if primera else None,
        "horas_primera_respuesta": (
            (fecha(primera["created_at"]) - creado).total_seconds() / 3600 if primera else None
        ),
    }


def main():
    if SALIDA.exists():
        sys.exit(f"{SALIDA} ya existe: esta congelado, no se vuelve a bajar.")
    muestra = extraer_muestra(cargar_censo())
    filas = []
    for i, issue in enumerate(muestra, 1):
        filas.append(ampliar(issue))
        print(f"{i:3d}/100  #{issue['number']}", flush=True)
    SALIDA.write_text(
        json.dumps(
            {
                "descargado_el": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "repo": REPO,
                "nota": "Muestra del APF1 (semilla 20260907, n = 100) ampliada para la regresion del PROY.",
                "issues": filas,
            },
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    print(f"ok: {SALIDA}")


if __name__ == "__main__":
    main()
