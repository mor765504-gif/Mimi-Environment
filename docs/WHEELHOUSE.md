# Shared Linux CPython 3.12 wheels

On the x86-64 Ubuntu 24.04 builder, run these commands from the repository root.
The host Python needs requests and packaging. Use a dedicated directory outside Git.

```bash
root="$HOME/mimi-wheelhouse"
python3 tools/wheelhouse.py "$root/common"
python3 tools/rocm_wheels.py "$root/rocm"
bash tools/seed-wheelhouse.sh "$root"
```

The common downloader uses eight workers and starts with USTC. Pass Simple API
URLs after the directory to override mirror priority. It walks default
dependencies as a prefetch optimization. pip resolves the final requirements,
including extras, during the build. The CUDA base supplies torch and Triton.
The ROCm downloader reads the two SHA-256 pins from PROVENANCE.md. The AMD
runtime packages and system packages can still require network access.

Use the same BuildKit builder for seeding and building. Both Dockerfiles read
the common cache with pip --no-index first, then allow online fallback on a
miss. Only the ROCm Dockerfile reads the separate ROCm cache. Local wheels
are mounted during installation and are not copied into the image. Re-seed
after builder garbage collection. Run make build-cuda or make build-rocm as
usual. A job already running from an earlier commit retains its own Dockerfile.

## 4060 measurement, 2026-12-18 UTC

Concurrent requests to four mirrors used identical grpcio 1.86.1 CPython 3.12
x86-64 wheel URLs across the host and a Docker build based on the pinned CUDA
image. Each complete response contained 7,389,901 bytes with SHA-256 prefix
9c0c24336610. Times include connection setup. These are samples, not guarantees.

| PyPI mirror | Host MB/s | Build MB/s |
|---|---:|---:|
| USTC | 8.540 | 0.243 |
| Tsinghua | 6.493 | 0.243 |
| Tencent | 5.928 | 0.243 |
| Huawei | 4.387 | 0.244 |

Host requests used no explicit HTTP proxy. BuildKit inherited HTTP and HTTPS
proxies with no exception for these mirrors. Bypassing those variables alone
left synthetic DNS answers in the build network. The host gateway also
forwards traffic, so host measurements do not establish a proxy-free WAN path.

The initial common cache contained 36 reused wheels and 36 fetched from USTC.
With networking disabled the CUDA base installed common requirements and
passed pip check in 18.8 s. The ROCm base installed all 72 wheels to an
isolated target with --no-deps in 23.1 s. This verifies wheel compatibility
only. Full ROCm dependency resolution and GPU testing are separate.
