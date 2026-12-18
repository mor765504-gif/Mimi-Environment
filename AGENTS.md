# AGENTS.md

This repository builds development containers for Mimi. Keep the contract
small and verifiable.

## Scope

- In scope: NVIDIA CUDA and AMD ROCm development images, their toolchains,
  Python dependencies, compile-cache layout, hardware detection and numeric
  validation.
- Out of scope: model weights, checkpoints, corpora, datasets, training jobs
  and serving applications. Do not add these to the repository or images.

## Change rules

- Source versions and install methods from official upstream projects
  (PyTorch, NVIDIA, AMD/TheRock, PyPI). Record links and hashes in
  `docs/PROVENANCE.md`.
- Keep `versions.json`, the `ARG BASE_IMAGE=` lines in both Dockerfiles,
  `requirements/`, and `docs/PROVENANCE.md` aligned.
- Pin base images by digest and top-level Python packages by exact version.
- Update `compat/gpu_support.json` when PyTorch's compiled CUDA/ROCm targets
  change.
- Do not publish images to GHCR unless the user explicitly asks. The manual
  build workflow defaults to `push: false`.

## Verification

- Run `make check` (or `python3 -m pytest -q tests` plus the compile and
  `bash -n` checks) before committing.
- In an image, run:
  - `python3 /opt/mimi/scripts/check_environment.py --json`
  - `python3 /opt/mimi/scripts/validate_numerics.py --json`
- If a real GPU is used, report the device, driver, exact commands and JSON
  evidence. Do not describe an image as hardware-verified without that
  evidence.
