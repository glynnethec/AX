"""
AX_Fit/router.py — Endpoints aislados para distribuir glynne-ax-fit vía pipx
y servir el manifiesto de modelos para análisis local de hardware.
"""

import io
import os
import tarfile
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Request
from fastapi.responses import PlainTextResponse, Response

from core.rate_limit import check_rate_limit
from AX_Fit.package.glynne_ax_fit.catalog_data import EMBEDDED_CATALOG

router = APIRouter(prefix="/api/fit", tags=["AX_Fit"])

_PACKAGE_DIR = Path(__file__).resolve().parent / "package"
_CACHED_TAR_BYTES: Optional[bytes] = None


def _client_key(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _build_tar_gz_bytes() -> bytes:
    """Empaqueta AX_Fit/package en un .tar.gz compatible con `pipx install`."""
    global _CACHED_TAR_BYTES
    if _CACHED_TAR_BYTES is not None:
        return _CACHED_TAR_BYTES

    buf = io.BytesIO()
    prefix = "glynne-ax-fit-0.1.0"
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for root, dirs, files in os.walk(_PACKAGE_DIR):
            # Excluir caches o artefactos locales si existieran
            dirs[:] = [d for d in dirs if d not in ("__pycache__", ".egg-info", "build", "dist") and not d.endswith(".egg-info")]
            for fname in sorted(files):
                if fname.endswith((".pyc", ".pyo")) or fname == ".DS_Store":
                    continue
                full_path = Path(root) / fname
                rel_path = full_path.relative_to(_PACKAGE_DIR).as_posix()
                tar.add(full_path, arcname=f"{prefix}/{rel_path}")

    _CACHED_TAR_BYTES = buf.getvalue()
    return _CACHED_TAR_BYTES


@router.get("/glynne-ax-fit.tar.gz")
async def download_fit_package(request: Request):
    """Sirve el paquete fuente empaquetado para `pipx install` o `pipx run`."""
    check_rate_limit(f"fit_pkg:{_client_key(request)}", limit=30, window_seconds=60)
    data = _build_tar_gz_bytes()
    return Response(
        content=data,
        media_type="application/gzip",
        headers={"Content-Disposition": 'attachment; filename="glynne-ax-fit-0.1.0.tar.gz"'},
    )


@router.get("/manifest")
async def get_fit_manifest(request: Request):
    """Devuelve el catálogo de modelos y sus cuantizaciones para cálculo local."""
    check_rate_limit(f"fit_manifest:{_client_key(request)}", limit=60, window_seconds=60)
    return {
        "status": "success",
        "version": "0.1.0",
        "models": EMBEDDED_CATALOG,
    }


@router.get("", response_class=PlainTextResponse)
@router.get("/install.sh", response_class=PlainTextResponse)
async def install_script_unix(request: Request):
    """Script instalador rápido para macOS / Linux."""
    check_rate_limit(f"fit_sh:{_client_key(request)}", limit=30, window_seconds=60)
    base_url = str(request.base_url).rstrip("/")
    pkg_url = f"{base_url}/api/fit/glynne-ax-fit.tar.gz"
    return (
        "#!/usr/bin/env sh\n"
        "set -e\n"
        "if command -v pipx >/dev/null 2>&1; then\n"
        f"  pipx install --force \"{pkg_url}\"\n"
        "  echo '\\nInstalado. Ejecuta: glynne-ax-fit'\n"
        "  exec glynne-ax-fit\n"
        "else\n"
        "  echo 'pipx no detectado. Instálalo con: python3 -m pip install --user pipx && pipx ensurepath'\n"
        f"  echo 'Luego ejecuta: pipx install {pkg_url}'\n"
        "  exit 1\n"
        "fi\n"
    )


@router.get("/win", response_class=PlainTextResponse)
async def install_script_win(request: Request):
    """Script instalador rápido para Windows PowerShell."""
    check_rate_limit(f"fit_ps1:{_client_key(request)}", limit=30, window_seconds=60)
    base_url = str(request.base_url).rstrip("/")
    pkg_url = f"{base_url}/api/fit/glynne-ax-fit.tar.gz"
    return (
        f"$pkg = \"{pkg_url}\"\n"
        "if (Get-Command pipx -ErrorAction SilentlyContinue) {\n"
        "  pipx install --force $pkg\n"
        "  glynne-ax-fit\n"
        "} else {\n"
        "  Write-Host 'pipx no detectado. Instálalo con: py -m pip install --user pipx; py -m pipx ensurepath'\n"
        "}\n"
    )
