#!/usr/bin/env bash
set -euo pipefail

# Make sure every configured cache directory exists, including when /cache is
# replaced by a fresh named volume or a host bind mount.
for var in \
  MIMI_CACHE_ROOT \
  TORCHINDUCTOR_CACHE_DIR \
  TRITON_CACHE_DIR \
  TORCH_EXTENSIONS_DIR \
  CUDA_CACHE_PATH \
  MIOPEN_USER_DB_PATH \
  MIOPEN_CUSTOM_CACHE_DIR \
  CCACHE_DIR
do
  value="${!var:-}"
  if [[ -n "${value}" ]]; then
    mkdir -p "${value}" 2>/dev/null || true
  fi
done

if [[ "${MIMI_BANNER:-1}" != "0" ]]; then
  python3 - <<'PY' >&2 || true
import importlib.metadata
import platform

try:
    import torch

    backend = "rocm" if getattr(torch.version, "rocm", None) else ("cuda" if torch.version.cuda else "cpu")
    triton_package = "triton-rocm" if backend == "rocm" else "triton"
    try:
        triton_version = importlib.metadata.version(triton_package)
    except importlib.metadata.PackageNotFoundError:
        triton_version = "missing"
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU visible"
    print(
        f"[mimi] backend={backend} python={platform.python_version()} "
        f"torch={torch.__version__} triton={triton_version} gpu={gpu}"
    )
except Exception as exc:  # pragma: no cover - informational banner only
    print(f"[mimi] environment banner unavailable: {exc}")
PY
fi

if [[ "${MIMI_VALIDATE_ON_START:-0}" == "1" ]]; then
  python3 /opt/mimi/scripts/validate_numerics.py
fi

if [[ "$#" -eq 0 ]]; then
  set -- bash
fi

case "$1" in
  -*) set -- bash "$@" ;;
esac

exec "$@"
