import json
import os
import re
import subprocess
import sys
from pathlib import Path

import check_environment as check_env
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _read(relative: str) -> str:
    return (ROOT / relative).read_text(encoding="utf-8")


def _versions() -> dict:
    return json.loads(_read("versions.json"))


def _pins(relative: str) -> dict[str, str]:
    pins: dict[str, str] = {}
    for raw in _read(relative).splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        name, separator, version = line.partition("==")
        if separator:
            pins[name.strip()] = version.strip()
    return pins


def test_versions_json_is_complete() -> None:
    versions = _versions()
    assert versions["python"] == "3.12"
    assert versions["torch"] == "2.16.0"
    assert versions["triton"] == "3.9.0"
    assert versions["cuda"] == "13.2"
    assert versions["rocm"] == "10.1"
    assert versions["cudnn_major"] == 9
    for backend in ("cuda", "rocm"):
        image = versions["base_images"][backend]
        assert re.search(r"@sha256:[0-9a-f]{64}$", image), image


def test_dockerfiles_use_the_pinned_base_images() -> None:
    versions = _versions()
    for backend, dockerfile in (
        ("cuda", "docker/Dockerfile.cuda"),
        ("rocm", "docker/Dockerfile.rocm"),
    ):
        text = _read(dockerfile)
        assert f"ARG BASE_IMAGE={versions['base_images'][backend]}" in text
        assert "FROM ${BASE_IMAGE}" in text
        assert "COPY docker/entrypoint.sh /usr/local/bin/mimi-entrypoint" in text
        assert "check_environment.py" in text
        assert "ENTRYPOINT [\"/usr/local/bin/mimi-entrypoint\"]" in text


@pytest.mark.parametrize(
    ("dockerfile", "backend"),
    [
        ("docker/Dockerfile.cuda", "cuda"),
        ("docker/Dockerfile.rocm", "rocm"),
    ],
)
def test_dockerfiles_install_shared_tooling(dockerfile: str, backend: str) -> None:
    text = _read(dockerfile)
    for package in (
        "build-essential",
        "ccache",
        "cmake",
        "ffmpeg",
        "libsndfile1",
        "libsndfile1-dev",
        "libsoxr0",
        "libsoxr-dev",
        "ninja-build",
    ):
        assert package in text, f"{package} missing from {dockerfile}"
    assert "TORCHINDUCTOR_CACHE_DIR=/cache/torchinductor" in text
    assert "TRITON_CACHE_DIR=/cache/triton" in text
    assert "TORCH_EXTENSIONS_DIR=/cache/torch-extensions" in text
    assert "CCACHE_DIR=/cache/ccache" in text
    if backend == "cuda":
        assert "CUDA_CACHE_PATH=/cache/cuda-jit" in text
    else:
        assert "MIOPEN_USER_DB_PATH=/cache/miopen/user-db" in text
        assert "MIOPEN_CUSTOM_CACHE_DIR=/cache/miopen/kernel-cache" in text


def test_common_requirements_are_exactly_pinned() -> None:
    for raw in _read("requirements/common.txt").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        assert "==" in line, f"unpinned requirement: {line}"
    pins = _pins("requirements/common.txt")
    required = {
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
        "py-spy",
        "pytest",
    }
    assert required <= set(pins)
    assert all(re.search(r"^\d", version) for version in pins.values())
    assert pins["librosa"] == "1.0.0", "librosa 1.1+ requires Python 3.13"


def test_rocm_requirements_pin_the_official_wheel() -> None:
    text = _read("requirements/rocm.txt")
    assert "--extra-index-url https://download.pytorch.org/whl/rocm10.1" in text
    pins = _pins("requirements/rocm.txt")
    versions = _versions()
    assert pins["torch"] == "2.16.0+rocm10.1"
    assert pins["triton-rocm"] == versions["triton"]
    assert pins["rocm[device-all,libraries]"] == "10.1.0"
    assert versions["triton_distributions"]["rocm"] == "triton-rocm"
    assert versions["triton_distributions"]["cuda"] == "triton"


def test_compatibility_data_matches_pytorch_2_16_builds() -> None:
    compatibility = json.loads(_read("compat/gpu_support.json"))
    cuda = compatibility["cuda"]
    rocm = compatibility["rocm"]
    assert cuda["compiled_sm_targets"] == [
        "sm_75",
        "sm_80",
        "sm_86",
        "sm_90",
        "sm_100",
        "sm_120",
    ]
    assert rocm["compiled_gfx_targets"] == [
        "gfx908",
        "gfx90a",
        "gfx942",
        "gfx950",
        "gfx1030",
        "gfx1100",
        "gfx1101",
        "gfx1102",
        "gfx1103",
        "gfx1150",
        "gfx1151",
        "gfx1200",
        "gfx1201",
        "gfx1250",
    ]
    assert set(rocm["compiled_gfx_targets"]) <= set(rocm["device_package_targets"])
    assert "gfx1031" in rocm["device_package_targets"]
    assert "gfx1031" not in rocm["compiled_gfx_targets"]
    requested = {item["compute_capability"] for item in cuda["requested_targets"]}
    assert requested == {"8.6", "8.9"}
    assert cuda["verified_on_hardware"] is False
    assert rocm["verified_on_hardware"] is False


@pytest.mark.parametrize(
    "arch",
    ["sm_86", "compute_89", "sm_100", "sm_120"],
)
def test_parse_cuda_arch_tokens(arch: str) -> None:
    parsed = check_env.parse_cuda_arch(arch)
    assert parsed is not None
    kind, major, minor = parsed
    assert kind in ("sm", "compute")
    assert major > 0
    assert 0 <= minor <= 9


@pytest.mark.parametrize(
    ("arch", "expected"),
    [
        ("sm_75", ("sm", 7, 5)),
        ("sm_86", ("sm", 8, 6)),
        ("compute_89", ("compute", 8, 9)),
        ("sm_100", ("sm", 10, 0)),
        ("sm_120", ("sm", 12, 0)),
    ],
)
def test_parse_cuda_arch_values(arch: str, expected: tuple[str, int, int]) -> None:
    assert check_env.parse_cuda_arch(arch) == expected


def test_cuda_binary_compatibility_handles_ada() -> None:
    compiled = ["sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120"]
    ada = check_env.cuda_binary_compatible(8, 9, compiled)
    assert ada["compatible"] is True
    assert ada["served_by"] == "sm_86"
    assert ada["exact"] is False

    ampere = check_env.cuda_binary_compatible(8, 6, compiled)
    assert ampere["compatible"] is True
    assert ampere["exact"] is True

    unsupported = check_env.cuda_binary_compatible(8, 9, ["sm_75", "sm_90"])
    assert unsupported["compatible"] is False
    assert unsupported["served_by"] is None

    turing = check_env.cuda_binary_compatible(7, 5, compiled)
    assert turing["compatible"] is True


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("gfx1100", "gfx1100"),
        ("gfx1100:sramecc+:xnack-", "gfx1100"),
        ("gfx90a", "gfx90a"),
        ("GFX1201", "gfx1201"),
        ("not-a-gpu", None),
        (None, None),
    ],
)
def test_normalize_gfx(raw: str | None, expected: str | None) -> None:
    assert check_env.normalize_gfx(raw) == expected


@pytest.mark.parametrize(
    ("actual", "expected", "result"),
    [
        ("3.12.12", "3.12", True),
        ("3.12", "3.12", True),
        ("3.11.9", "3.12", False),
        ("13.2", "13.2", True),
        ("13.2.1", "13.2", True),
        (None, "10.1", False),
        ("10.1.0", "10.1", True),
        ("10.2.0", "10.1", False),
    ],
)
def test_version_prefix_match(actual: str | None, expected: str, result: bool) -> None:
    assert check_env.version_prefix_match(actual, expected) is result


@pytest.mark.parametrize(
    "script",
    [
        "scripts/check_environment.py",
        "scripts/validate_numerics.py",
        "scripts/profile_smoke.py",
    ],
)
def test_script_help_works_without_torch(script: str) -> None:
    result = subprocess.run(
        [sys.executable, str(ROOT / script), "--help"],
        capture_output=True,
        check=False,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout.lower()


def test_scripts_compile() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "compileall",
            "-q",
            str(ROOT / "scripts"),
            str(ROOT / "tests"),
        ],
        capture_output=True,
        check=False,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_entrypoint_is_executable_and_valid_bash() -> None:
    entrypoint = ROOT / "docker" / "entrypoint.sh"
    assert os.access(entrypoint, os.X_OK)
    result = subprocess.run(
        ["bash", "-n", str(entrypoint)],
        capture_output=True,
        check=False,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr


def test_no_model_weight_or_corpus_artifacts_are_committed() -> None:
    forbidden_patterns = (
        "*.safetensors",
        "*.ckpt",
        "*.pth",
        "*.pt",
        "*.bin",
        "*.wav",
        "*.flac",
        "*.mp3",
        "*.ogg",
        "*.m4a",
        "*.parquet",
        "*.arrow",
        "*.jsonl",
    )
    matches = []
    ignored_directories = {
        ".git",
        ".venv",
        ".pytest_cache",
        "__pycache__",
        "node_modules",
    }
    for pattern in forbidden_patterns:
        for path in ROOT.rglob(pattern):
            if ignored_directories.intersection(path.parts):
                continue
            matches.append(str(path.relative_to(ROOT)))
    assert matches == []
