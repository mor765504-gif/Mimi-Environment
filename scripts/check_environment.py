#!/usr/bin/env python3
"""Validate a Mimi-Environment image: versions, tools, caches and GPU support.

Third-party imports are deliberately lazy so that ``--help`` and the unit
tests work on a host that does not have PyTorch installed. In the real image
this script is the build-time and runtime acceptance gate.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import importlib.util
import inspect
import json
import os
import platform
import re
import shutil
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent

CACHE_ENV: dict[str, list[str]] = {
    "common": [
        "MIMI_CACHE_ROOT",
        "TORCHINDUCTOR_CACHE_DIR",
        "TRITON_CACHE_DIR",
        "TORCH_EXTENSIONS_DIR",
        "CCACHE_DIR",
    ],
    "cuda": ["CUDA_CACHE_PATH"],
    "rocm": ["MIOPEN_USER_DB_PATH", "MIOPEN_CUSTOM_CACHE_DIR"],
}

REQUIRED_TOOLS: dict[str, list[str]] = {
    "common": [
        "python3",
        "git",
        "gcc",
        "g++",
        "cmake",
        "ninja",
        "ccache",
        "ffmpeg",
        "py-spy",
    ],
    "cuda": ["nvcc", "nsys", "ncu"],
    "rocm": ["hipcc", "rocprofv3"],
}

OPTIONAL_TOOLS: dict[str, list[str]] = {
    "common": [],
    "cuda": ["nvidia-smi"],
    "rocm": ["rocm-smi", "rocminfo", "rocprof"],
}

REQUIRED_MODULES = [
    "torch",
    "triton",
    "torch.profiler",
    "transformers",
    "peft",
    "accelerate",
    "numpy",
    "scipy",
    "soundfile",
    "librosa",
    "soxr",
    "safetensors",
    "tensorboard",
    "pytest",
]


@dataclass
class CheckContext:
    errors: list[str]
    warnings: list[str]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend",
        choices=["auto", "cuda", "rocm"],
        default=None,
        help="Expected backend. Defaults to $MIMI_BACKEND, then auto-detection.",
    )
    parser.add_argument(
        "--no-gpu",
        action="store_true",
        help="Skip GPU detection and compatibility checks (used during image builds).",
    )
    parser.add_argument(
        "--require-gpu",
        action="store_true",
        help="Fail when no GPU is visible to PyTorch.",
    )
    parser.add_argument("--json", action="store_true", help="Print the JSON report to stdout.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Also write the JSON report to this path.",
    )
    return parser.parse_args(argv)


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def normalize_distribution_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def parse_requirements(path: Path) -> dict[str, str]:
    """Return ``{normalized_name: pinned_version}`` for ``name==version`` lines."""
    pins: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        line = line.split(";", 1)[0].strip()
        name, separator, version = line.partition("==")
        if separator and name.strip() and version.strip():
            pins[normalize_distribution_name(name.strip())] = version.strip()
    return pins


def version_prefix_match(actual: str | None, expected: str) -> bool:
    if not actual:
        return False
    return actual == expected or actual.startswith(expected + ".")


def parse_cuda_arch(arch: str) -> tuple[str, int, int] | None:
    """Parse ``sm_86``/``compute_89`` into ``(kind, major, minor)``."""
    match = re.fullmatch(r"(sm|compute)_(\d+)([a-z]?)", arch.strip().lower())
    if not match:
        return None
    digits = match.group(2)
    if len(digits) < 2:
        return None
    return match.group(1), int(digits[:-1]), int(digits[-1])


def cuda_binary_compatible(
    device_major: int,
    device_minor: int,
    compiled_arches: list[str],
) -> dict[str, Any]:
    """Apply CUDA's same-major, same-or-higher-minor binary compatibility rule."""
    compiled: list[tuple[int, int, str]] = []
    for arch in compiled_arches:
        parsed = parse_cuda_arch(arch)
        if parsed is not None:
            compiled.append((parsed[1], parsed[2], arch))

    matches = [item for item in compiled if item[0] == device_major and item[1] <= device_minor]
    if matches:
        best = max(matches, key=lambda item: item[1])
        return {
            "compatible": True,
            "served_by": best[2],
            "exact": best[1] == device_minor,
            "compiled_arches": compiled_arches,
        }
    return {
        "compatible": False,
        "served_by": None,
        "exact": False,
        "compiled_arches": compiled_arches,
    }


def normalize_gfx(arch: str | None) -> str | None:
    if not arch:
        return None
    match = re.search(r"(?i)\b(gfx[0-9a-f]+)", arch)
    return match.group(1).lower() if match else None


def _metadata_version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def collect_tools(backend: str, context: CheckContext) -> dict[str, Any]:
    tools: dict[str, Any] = {}
    required_groups = ["common"] + ([backend] if backend in ("cuda", "rocm") else [])
    for group in required_groups:
        for name in REQUIRED_TOOLS[group]:
            path = shutil.which(name)
            tools[name] = {"required": True, "path": path, "ok": path is not None}
            if path is None:
                context.errors.append(f"required tool not found in PATH: {name}")

    for name in OPTIONAL_TOOLS["common"] + (
        OPTIONAL_TOOLS.get(backend, []) if backend in ("cuda", "rocm") else []
    ):
        if name in tools:
            continue
        path = shutil.which(name)
        tools[name] = {"required": False, "path": path, "ok": path is not None}
    return tools


def collect_cache(backend: str, context: CheckContext) -> dict[str, Any]:
    variables = CACHE_ENV["common"] + (
        CACHE_ENV.get(backend, []) if backend in ("cuda", "rocm") else []
    )
    cache: dict[str, Any] = {}
    for variable in variables:
        value = os.environ.get(variable)
        entry: dict[str, Any] = {"set": bool(value), "path": value}
        if not value:
            context.warnings.append(f"{variable} is not set; its cache will not be persistent")
        else:
            path = Path(value)
            entry["exists"] = path.is_dir()
            entry["writable"] = os.access(path, os.W_OK)
            if not entry["exists"]:
                context.warnings.append(f"{variable} points to a missing directory: {value}")
            elif not entry["writable"]:
                context.warnings.append(f"{variable} is not writable: {value}")
        cache[variable] = entry
    return cache


def collect_software(
    expected_backend: str,
    versions: dict[str, Any],
    pins: dict[str, str],
    context: CheckContext,
) -> tuple[dict[str, Any], str | None]:
    software: dict[str, Any] = {}

    python_version = platform.python_version()
    python_ok = version_prefix_match(python_version, versions["python"])
    software["python"] = {
        "version": python_version,
        "expected": versions["python"],
        "ok": python_ok,
    }
    if not python_ok:
        context.errors.append(
            f"Python {versions['python']} required, found {python_version}"
        )

    try:
        import torch
    except Exception as exc:  # noqa: BLE001 - report every import problem
        context.errors.append(f"cannot import torch: {type(exc).__name__}: {exc}")
        software["torch"] = {"ok": False, "error": str(exc)}
        return software, None

    cuda_version = getattr(torch.version, "cuda", None)
    rocm_version = getattr(torch.version, "rocm", None)
    hip_version = getattr(torch.version, "hip", None)
    if rocm_version or hip_version:
        detected_backend = "rocm"
    elif cuda_version:
        detected_backend = "cuda"
    else:
        detected_backend = "cpu"

    if expected_backend not in ("auto", detected_backend):
        context.errors.append(
            f"expected backend {expected_backend!r}, but torch reports {detected_backend!r}"
        )

    torch_base_version = torch.__version__.split("+", 1)[0]
    torch_ok = torch_base_version == versions["torch"]
    software["torch"] = {
        "version": torch.__version__,
        "expected": versions["torch"],
        "ok": torch_ok,
        "backend": detected_backend,
        "cuda": cuda_version,
        "rocm": rocm_version,
        "hip": hip_version,
    }
    if not torch_ok:
        context.errors.append(
            f"torch {versions['torch']} required, found {torch.__version__}"
        )

    if detected_backend == "cuda":
        cuda_ok = version_prefix_match(cuda_version, versions["cuda"])
        cudnn_version = None
        cudnn_major = None
        try:
            cudnn_version = torch.backends.cudnn.version()
            if isinstance(cudnn_version, int):
                cudnn_major = cudnn_version // 10000
        except Exception as exc:  # noqa: BLE001
            context.warnings.append(f"could not read cuDNN version: {exc}")
        cudnn_ok = cudnn_major == versions["cudnn_major"]
        software["torch"].update(
            {
                "cuda_ok": cuda_ok,
                "cudnn_version": cudnn_version,
                "cudnn_major": cudnn_major,
                "cudnn_ok": cudnn_ok,
            }
        )
        if not cuda_ok:
            context.errors.append(
                f"CUDA {versions['cuda']} required, found {cuda_version}"
            )
        if not cudnn_ok:
            context.errors.append(
                f"cuDNN {versions['cudnn_major']} required, found {cudnn_version}"
            )
    elif detected_backend == "rocm":
        rocm_distribution_version = _metadata_version("rocm")
        rocm_ok = version_prefix_match(rocm_version, versions["rocm"]) or version_prefix_match(
            rocm_distribution_version, versions["rocm"]
        )
        software["torch"].update(
            {
                "rocm_ok": rocm_ok,
                "rocm_distribution": rocm_distribution_version,
            }
        )
        if not rocm_ok:
            context.errors.append(
                f"ROCm {versions['rocm']} required, found "
                f"torch.version.rocm={rocm_version!r}, rocm package={rocm_distribution_version!r}"
            )
    else:
        context.errors.append("torch is not a CUDA or ROCm build")

    triton_distribution = versions["triton_distributions"].get(
        detected_backend, "triton"
    )
    triton_version = _metadata_version(triton_distribution)
    triton_ok = triton_version is not None and triton_version.split("+", 1)[0] == versions["triton"]
    software["triton"] = {
        "distribution": triton_distribution,
        "version": triton_version,
        "expected": versions["triton"],
        "ok": triton_ok,
    }
    if not triton_ok:
        context.errors.append(
            f"{triton_distribution} {versions['triton']} required, found {triton_version}"
        )

    capabilities: dict[str, bool] = {}
    try:
        capabilities["torch_compile"] = callable(getattr(torch, "compile", None))
    except Exception:  # noqa: BLE001
        capabilities["torch_compile"] = False
    try:
        capabilities["sdpa"] = hasattr(
            torch.nn.functional, "scaled_dot_product_attention"
        )
    except Exception:  # noqa: BLE001
        capabilities["sdpa"] = False
    try:
        capabilities["fused_adamw"] = (
            "fused" in inspect.signature(torch.optim.AdamW).parameters
        )
    except Exception:  # noqa: BLE001
        capabilities["fused_adamw"] = False
    try:
        capabilities["torch_profiler"] = (
            importlib.util.find_spec("torch.profiler") is not None
        )
    except Exception:  # noqa: BLE001
        capabilities["torch_profiler"] = False

    software["capabilities"] = capabilities
    for capability, available in capabilities.items():
        if not available:
            context.errors.append(f"required torch capability missing: {capability}")

    imports: dict[str, Any] = {}
    for module_name in REQUIRED_MODULES:
        try:
            importlib.import_module(module_name)
            imports[module_name] = {"ok": True, "error": None}
        except Exception as exc:  # noqa: BLE001
            imports[module_name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            context.errors.append(f"cannot import {module_name}: {type(exc).__name__}: {exc}")
    software["imports"] = imports

    packages: dict[str, Any] = {}
    for distribution, expected_version in pins.items():
        installed_version = _metadata_version(distribution)
        package_ok = installed_version == expected_version
        packages[distribution] = {
            "version": installed_version,
            "expected": expected_version,
            "ok": package_ok,
        }
        if installed_version is None:
            context.errors.append(f"pinned Python package is missing: {distribution}")
        elif not package_ok:
            context.errors.append(
                f"{distribution} {expected_version} required, found {installed_version}"
            )
    software["packages"] = packages

    return software, detected_backend


def collect_gpu(
    torch: Any,
    backend: str,
    compatibility: dict[str, Any],
    require_gpu: bool,
    context: CheckContext,
) -> dict[str, Any]:
    gpu: dict[str, Any] = {"available": False, "device_count": 0, "devices": []}

    try:
        available = bool(torch.cuda.is_available())
    except Exception as exc:  # noqa: BLE001
        context.warnings.append(f"torch.cuda.is_available() failed: {exc}")
        available = False

    if not available:
        if require_gpu:
            context.errors.append(
                "no GPU is visible to PyTorch; check the kernel driver and container flags"
            )
        return gpu

    gpu["available"] = True
    try:
        device_count = torch.cuda.device_count()
    except Exception as exc:  # noqa: BLE001
        context.errors.append(f"could not enumerate GPUs: {exc}")
        return gpu

    gpu["device_count"] = device_count
    if device_count == 0:
        if require_gpu:
            context.errors.append("no GPU is visible to PyTorch")
        return gpu

    try:
        gpu["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
    except Exception:  # noqa: BLE001
        gpu["bf16_supported"] = None

    compiled_arches: list[str] = []
    try:
        compiled_arches = list(torch.cuda.get_arch_list())
    except Exception as exc:  # noqa: BLE001
        context.warnings.append(f"torch.cuda.get_arch_list() failed: {exc}")

    if backend == "cuda":
        fallback_arches = list(compatibility["cuda"]["compiled_sm_targets"])
        effective_arches = compiled_arches or fallback_arches
        gpu["compiled_targets"] = effective_arches
        gpu["compiled_targets_source"] = (
            "torch.cuda.get_arch_list()" if compiled_arches else "compat/gpu_support.json"
        )
        requested = {
            item["compute_capability"]: item
            for item in compatibility["cuda"]["requested_targets"]
        }
        for index in range(device_count):
            properties = torch.cuda.get_device_properties(index)
            major, minor = torch.cuda.get_device_capability(index)
            compatibility_info = cuda_binary_compatible(
                major, minor, effective_arches
            )
            device_info: dict[str, Any] = {
                "index": index,
                "name": properties.name,
                "compute_capability": f"{major}.{minor}",
                "memory_gib": round(properties.total_memory / (1024**3), 2),
                "compatibility": compatibility_info,
            }
            requested_target = requested.get(f"{major}.{minor}")
            if requested_target is not None:
                device_info["requested_target"] = requested_target
            gpu["devices"].append(device_info)
            if not compatibility_info["compatible"]:
                context.errors.append(
                    f"GPU {index} ({properties.name}, sm_{major}{minor}) has no "
                    f"compatible compiled kernel in {effective_arches}"
                )
    elif backend == "rocm":
        fallback_arches = list(compatibility["rocm"]["compiled_gfx_targets"])
        normalized_runtime = sorted(
            {
                normalized
                for arch in compiled_arches
                if (normalized := normalize_gfx(arch)) is not None
            }
        )
        effective_arches = normalized_runtime or fallback_arches
        gpu["compiled_targets"] = effective_arches
        gpu["compiled_targets_source"] = (
            "torch.cuda.get_arch_list()" if normalized_runtime else "compat/gpu_support.json"
        )

        for index in range(device_count):
            properties = torch.cuda.get_device_properties(index)
            gfx_arch = normalize_gfx(getattr(properties, "gcnArchName", None))
            device_info = {
                "index": index,
                "name": properties.name,
                "gfx_arch": gfx_arch,
                "memory_gib": round(properties.total_memory / (1024**3), 2),
            }
            if gfx_arch is None:
                context.warnings.append(
                    f"GPU {index} ({properties.name}) did not expose a gfx arch name"
                )
            else:
                compatible = gfx_arch in effective_arches
                device_info["compatibility"] = {
                    "compatible": compatible,
                    "compiled_arches": effective_arches,
                }
                if not compatible:
                    context.errors.append(
                        f"GPU {index} ({properties.name}, {gfx_arch}) is not in the "
                        f"compiled gfx targets {effective_arches}"
                    )
                device_package = f"rocm-sdk-device-{gfx_arch}"
                device_package_version = _metadata_version(device_package)
                device_info["device_package"] = {
                    "name": device_package,
                    "version": device_package_version,
                    "ok": device_package_version is not None,
                }
                if device_package_version is None:
                    context.warnings.append(
                        f"{device_package} is not installed; the pip ROCm runtime may be incomplete"
                    )
            gpu["devices"].append(device_info)
    else:
        context.errors.append(
            f"cannot check CUDA/ROCm compatibility for backend {backend!r}"
        )

    return gpu


def print_human(report: dict[str, Any]) -> None:
    status = "OK" if report["ok"] else "FAILED"
    print(f"Mimi-Environment check: {status}")
    print(
        f"  backend: detected={report.get('backend')} "
        f"expected={report.get('backend_expected')}"
    )

    software = report.get("software", {})
    python_info = software.get("python")
    if python_info:
        print(
            f"  python: {python_info['version']} "
            f"({'OK' if python_info['ok'] else 'MISMATCH'})"
        )
    torch_info = software.get("torch")
    if torch_info and "version" in torch_info:
        details = []
        if torch_info.get("cuda"):
            details.append(f"CUDA {torch_info['cuda']}")
        if torch_info.get("rocm"):
            details.append(f"ROCm {torch_info['rocm']}")
        if torch_info.get("cudnn_version"):
            details.append(f"cuDNN {torch_info['cudnn_version']}")
        suffix = f" ({', '.join(details)})" if details else ""
        print(
            f"  torch: {torch_info['version']}"
            f"{suffix} ({'OK' if torch_info['ok'] else 'MISMATCH'})"
        )
    triton_info = software.get("triton")
    if triton_info:
        print(
            f"  triton: {triton_info['version']} "
            f"[{triton_info['distribution']}] "
            f"({'OK' if triton_info['ok'] else 'MISMATCH'})"
        )
    packages = software.get("packages", {})
    if packages:
        good = sum(1 for item in packages.values() if item["ok"])
        print(f"  pinned packages: {good}/{len(packages)} OK")
    capabilities = software.get("capabilities")
    if capabilities:
        rendered = ", ".join(
            f"{name}={'yes' if available else 'no'}"
            for name, available in capabilities.items()
        )
        print(f"  torch capabilities: {rendered}")

    tools = report.get("tools", {})
    if tools:
        missing = [name for name, info in tools.items() if info["required"] and not info["ok"]]
        print(f"  required tools: {'OK' if not missing else 'MISSING ' + ', '.join(missing)}")

    cache = report.get("cache", {})
    if cache:
        bad = [
            name
            for name, info in cache.items()
            if info.get("set") and not info.get("writable")
        ]
        print(f"  compile cache: {'OK' if not bad else 'UNWRITABLE ' + ', '.join(bad)}")

    gpu = report.get("gpu")
    if gpu is not None:
        if gpu.get("skipped"):
            print("  gpu: skipped (--no-gpu)")
        elif not gpu.get("available"):
            print("  gpu: not visible")
        else:
            print(f"  gpu: {gpu['device_count']} device(s) visible")
            for device in gpu.get("devices", []):
                arch = device.get("gfx_arch") or device.get("compute_capability")
                info = device.get("compatibility", {})
                verdict = (
                    "OK"
                    if info.get("compatible")
                    else ("UNKNOWN" if "compatible" not in info else "INCOMPATIBLE")
                )
                print(f"    - [{device['index']}] {device['name']} ({arch}) {verdict}")

    for warning in report["warnings"]:
        print(f"  warning: {warning}")
    for error in report["errors"]:
        print(f"  error: {error}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.no_gpu and args.require_gpu:
        print("--no-gpu and --require-gpu cannot be combined", file=sys.stderr)
        return 2

    versions = load_json(REPO_ROOT / "versions.json")
    compatibility = load_json(REPO_ROOT / "compat" / "gpu_support.json")
    pins = parse_requirements(REPO_ROOT / "requirements" / "common.txt")
    context = CheckContext(errors=[], warnings=[])

    if args.backend:
        expected_backend = args.backend
    else:
        expected_backend = os.environ.get("MIMI_BACKEND", "auto") or "auto"
    if expected_backend not in ("auto", "cuda", "rocm"):
        context.errors.append(f"invalid MIMI_BACKEND value: {expected_backend!r}")
        expected_backend = "auto"

    software, detected_backend = collect_software(
        expected_backend, versions, pins, context
    )
    backend = detected_backend or (
        expected_backend if expected_backend in ("cuda", "rocm") else "unknown"
    )
    tools = collect_tools(backend, context)
    cache = collect_cache(backend, context)

    gpu: dict[str, Any] | None
    if args.no_gpu:
        gpu = {"available": None, "device_count": 0, "devices": [], "skipped": True}
    else:
        torch = sys.modules.get("torch")
        if torch is None:
            gpu = {"available": False, "device_count": 0, "devices": []}
            if args.require_gpu:
                context.errors.append("no GPU can be checked because torch is unavailable")
        elif backend not in ("cuda", "rocm"):
            gpu = {"available": False, "device_count": 0, "devices": []}
            context.errors.append(
                f"GPU compatibility for backend {backend!r} is not defined"
            )
        else:
            gpu = collect_gpu(
                torch, backend, compatibility, args.require_gpu, context
            )

    report: dict[str, Any] = {
        "schema": 1,
        "timestamp": datetime.now(UTC).isoformat(),
        "ok": not context.errors,
        "backend": detected_backend,
        "backend_expected": expected_backend,
        "python": platform.python_version(),
        "software": software,
        "tools": tools,
        "cache": cache,
        "gpu": gpu,
        "warnings": context.warnings,
        "errors": context.errors,
    }

    if args.json:
        rendered = json.dumps(report, indent=2) + "\n"
        sys.stdout.write(rendered)
    else:
        print_human(report)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
