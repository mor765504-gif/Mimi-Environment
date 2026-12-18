# Mimi-Environment

**Mimi 的 CUDA 13.2 / ROCm 10.1 双后端开发环境。**  
Python 3.12 · PyTorch 2.16.0 · Triton 3.9.0

> English: build configuration for reproducible NVIDIA CUDA 13.2 and AMD
> ROCm 10.1 development containers for PyTorch 2.16.0. Environment only — see
> [Scope](#scope). No models, weights, corpora, checkpoints or training jobs.

## 当前状态

- 这是**构建配置 + 验证工具**仓库；目前**尚未构建或发布镜像**。
- 两张基础镜像已核对存在，并按 digest 固定，见[基础镜像](#基础镜像)。
- PyTorch 2.16.0 的 CUDA/ROCm wheel、Triton 3.9.0 版本和源码构建目标已核对，
  见 [docs/PROVENANCE.md](docs/PROVENANCE.md)。
- 还没在真实 GPU 上运行运行时验证。`compat/gpu_support.json` 中的
  `verified_on_hardware` 保持为 `false`；镜像构建后请运行
  [check_environment.py](scripts/check_environment.py) 和
  [validate_numerics.py](scripts/validate_numerics.py)，并把结果留作证据。

## 配置矩阵

| 组件 | NVIDIA | AMD |
|---|---|---|
| Python | 3.12 | 3.12 |
| PyTorch | 2.16.0 | 2.16.0 |
| 计算后端 | CUDA 13.2 | ROCm 10.1 |
| cuDNN | 9 | 不适用 |
| Triton | 3.9.0（官方配套） | 3.9.0（`triton-rocm`，官方配套） |
| 系统 | Linux x86-64 | Ubuntu 24.04 |
| 环境类型 | 完整开发版 | 完整开发版 |

## 基础镜像

| 后端 | 基础镜像 | 用途 |
|---|---|---|
| NVIDIA | `pytorch/pytorch:2.16.0-cuda13.2-cudnn9-devel@sha256:3e83c99a7e9bc9dc7c7c6f48212cb7889368df98f14df72e171ffffec1254fbe` | 自带 Python 3.12、PyTorch 2.16.0+cu132、Triton、CUDA 13.2、cuDNN 9、Nsight |
| AMD | `rocm/dev-ubuntu-24.04:10.1.0-full@sha256:5ed1362ea542a928651e4c710b44024ebe98870f74159cb70f0265aec8ef0abe` | Ubuntu 24.04、HIP/ROCm 10.1、hipcc、rocprofv3；Python 与 PyTorch wheel 在 Dockerfile 中安装 |

NVIDIA 镜像中的 PyTorch/Triton 由基础镜像提供，不重复安装；AMD 镜像从
`https://download.pytorch.org/whl/rocm10.1` 安装
`torch==2.16.0+rocm10.1`、`triton-rocm==3.9.0` 和
`rocm[device-all,libraries]==10.1.0`。这些包的版本会在构建末尾由
`check_environment.py` 强制校验，失配会让构建失败。

## 镜像内容

| 需求 | 实现 |
|---|---|
| TorchInductor、Triton、SDPA、Fused AdamW | PyTorch 2.16.0 + Triton 3.9.0；`validate_numerics.py` 逐项验证 |
| CUDA / HIP / C++ 编译工具链 | 基础镜像的 `nvcc` / `hipcc`、`gcc` / `g++`、`cmake`、`ninja`、`ccache` |
| 性能分析工具 | `torch.profiler`、TensorBoard、`py-spy`、`nsys` / `ncu`（NVIDIA）、`rocprofv3`（AMD） |
| Transformers、PEFT、Accelerate | 5.27.1 / 0.22.0 / 1.16.0 |
| NumPy、SciPy、SoundFile、Librosa、FFmpeg、SoXR | 2.5.5 / 1.18.1 / 0.14.0 / 1.0.0 / FFmpeg / `soxr==1.2.0` |
| 持久化编译缓存 | `/cache` 下的 TorchInductor、Triton、torch extensions、CUDA JIT、MIOpen、ccache |
| 硬件检测 | `scripts/check_environment.py` |
| 数值验证 | `scripts/validate_numerics.py` |

Librosa 固定为 1.0.0：1.1.0 要求 Python ≥ 3.13，而本环境是 Python 3.12。

## 构建

基础镜像只有 `linux/amd64` 平台；请在 Linux x86-64 上构建。Apple Silicon 上
可以加 `--platform linux/amd64` 走模拟，但会非常慢，且不推荐作为日常构建方式。
构建本身不需要 GPU。

```bash
make build-cuda
make build-rocm

# 等价的显式命令
docker build --platform linux/amd64 \
  -f docker/Dockerfile.cuda \
  -t mimi-environment:cuda13.2 .

docker build --platform linux/amd64 \
  -f docker/Dockerfile.rocm \
  -t mimi-environment:rocm10.1 .
```

两张基础镜像和解压后的 ROCm/PyTorch 依赖都很大，请预留足够的磁盘空间
（CUDA 基础镜像约 14.7 GB，ROCm 基础镜像约 8.8 GB，最终镜像会更大）。

## 本地静态校验

不需要 Docker、GPU 或 PyTorch：

```bash
python3 -m pip install pytest==9.2.0
make check
```

也可以使用 `uv run --no-project --with pytest==9.2.0 python -m pytest -q tests`。
CI 做同样的静态校验，并额外运行 ShellCheck 和 CLI help 检查。

## 运行

### NVIDIA

宿主机需要可用的 NVIDIA 驱动和 NVIDIA Container Toolkit。

```bash
docker run --rm -it \
  --gpus all \
  -v "$PWD":/workspace \
  -w /workspace \
  -v mimi-cuda-cache:/cache \
  mimi-environment:cuda13.2 bash
```

### AMD

宿主机需要 amdgpu 内核驱动和 ROCm 兼容设备节点。

```bash
docker run --rm -it \
  --device=/dev/kfd \
  --device=/dev/dri \
  --group-add video \
  --group-add render \
  --ipc=host \
  --cap-add=SYS_PTRACE \
  --security-opt seccomp=unconfined \
  -v "$PWD":/workspace \
  -w /workspace \
  -v mimi-rocm-cache:/cache \
  mimi-environment:rocm10.1 bash
```

也可以使用 [docker-compose.yml](docker-compose.yml)：

```bash
docker compose run --rm cuda   # 或 make shell-cuda
docker compose run --rm rocm   # 或 make shell-rocm
```

## 环境内验证

```bash
# 版本、依赖、工具链、缓存目录和 GPU 兼容性
python3 /opt/mimi/scripts/check_environment.py --require-gpu --json \
  --output /workspace/environment.json

# fp32 matmul、SDPA（causal/非 causal）、Inductor、Triton、fused AdamW
python3 /opt/mimi/scripts/validate_numerics.py --json \
  --output /workspace/numerics.json

# 验证 torch.profiler 并导出 Chrome/Perfetto trace
python3 /opt/mimi/scripts/profile_smoke.py \
  --output /workspace/mimi-profile.json
```

`check_environment.py` 不带 `--require-gpu` 时只报告 GPU 缺失，不把它算作失败；
`validate_numerics.py` 必须看到 GPU，否则退出码为 2。

容器入口会：

- 设置 `MIMI_BANNER=0` 可关闭一次性环境 banner（输出在 stderr）；
- 设置 `MIMI_VALIDATE_ON_START=1` 可在容器启动时先跑数值验证；
- 自动创建 `/cache` 下配置的持久化编译缓存目录。

验证脚本的结果才是硬件验证证据；目前尚未在真实 GPU 上运行。

## GPU 兼容性

### NVIDIA

PyTorch 2.16.0 的 CUDA 13.2 Linux x86-64 wheel 编译目标为：

```text
sm_75  sm_80  sm_86  sm_90  sm_100  sm_120
```

没有单独的 `sm_89` 目标：Ada（RTX 4060、4080 Super）由 `sm_86` SASS 通过
同主版本、次版本兼容规则覆盖；RTX 3080 Ti 是原生 `sm_86`。NVIDIA CUDA 13
的最低计算能力为 7.5（Turing），更老的 Maxwell/Pascal/Volta 不在支持范围内。
`check_environment.py` 会用 `torch.cuda.get_arch_list()` 实现同样的判定，并在
`sm_86` 覆盖 `sm_89` 时说明其来源。`compat/gpu_support.json` 列出了本项目特别
关注的三张卡。

### AMD

PyTorch 2.16.0 的 ROCm 10.1 wheel 自身只编译了以下 gfx 目标：

```text
gfx908  gfx90a  gfx942  gfx950  gfx1030
gfx1100  gfx1101  gfx1102  gfx1103
gfx1150  gfx1151
gfx1200  gfx1201  gfx1250
```

wheel 依赖的 `rocm[device-all,libraries]` 会安装更多设备包（例如 gfx1031、
gfx1032、gfx1152、gfx1153、gfx1010–gfx1012），但**设备包存在不等于 PyTorch
编译了对应内核**。这些不在上面目标列表中的 GPU 不在本镜像的 PyTorch 支持范围内，除非后续
重新编译 wheel 或得到上游支持。`check_environment.py` 在运行时对比
`torch.cuda.get_arch_list()` 与 GPU 的 `gcnArchName`，并报告不兼容项。

### 判定方法

- 先看 `check_environment.py --require-gpu` 的输出和退出码；
- 再运行 `validate_numerics.py`，它实际执行 Inductor/Triton/SDPA/AdamW；
- 最后才把结果记录为硬件验证。`compat/gpu_support.json` 的
  `verified_on_hardware` 目前是 `false`。

## 持久化编译缓存

容器内默认目录如下，全部位于 `/cache`，通过 `-v 名称:/cache` 或 Compose volume
持久化：

| 环境变量 | 默认路径 | 用途 |
|---|---|---|
| `MIMI_CACHE_ROOT` | `/cache` | 缓存根目录 |
| `TORCHINDUCTOR_CACHE_DIR` | `/cache/torchinductor` | TorchInductor 生成的代码 |
| `TRITON_CACHE_DIR` | `/cache/triton` | Triton 内核缓存 |
| `TORCH_EXTENSIONS_DIR` | `/cache/torch-extensions` | `torch.utils.cpp_extension` 构建产物 |
| `CUDA_CACHE_PATH` | `/cache/cuda-jit` | NVIDIA CUDA JIT 缓存 |
| `MIOPEN_USER_DB_PATH` | `/cache/miopen/user-db` | AMD MIOpen 调优数据库 |
| `MIOPEN_CUSTOM_CACHE_DIR` | `/cache/miopen/kernel-cache` | AMD MIOpen 内核缓存 |
| `CCACHE_DIR` | `/cache/ccache` | C/C++ 编译缓存 |

缓存只保存编译产物，不包含模型权重或语料。不同后端的缓存建议分别挂载
（Compose 已使用两个独立 volume）。

## Scope

Included: development images, compilers, Python libraries, profiling,
persistent compile caches, hardware detection and numeric validation.

Excluded: model files, weights, checkpoints, corpora, datasets, training jobs,
serving applications and experiment outputs. Do not commit them to this
repository or bake them into an image.

## CI 与发布

- [.github/workflows/ci.yml](.github/workflows/ci.yml)：在 GitHub-hosted
  Ubuntu runner 上做静态校验（Python 语法、Bash 语法、契约测试、仓库边界
  检查），不依赖 GPU，也不拉取基础镜像。
- [.github/workflows/build-images.yml](.github/workflows/build-images.yml)：
  手动触发的镜像构建，需要已注册且带 `mimi-build` 标签的自托管 Linux x86-64
  runner（Docker + 足够磁盘；CUDA 验收需要宿主 GPU 和 NVIDIA Container
  Toolkit）。它使用宿主 Docker daemon 构建，先验证 NVIDIA 镜像，再按需推送；
  默认 **不推送**，只有显式勾选 `push` 才会推送到 GHCR。当前没有已发布的镜像。

## 上游来源

完整来源、日期、digest、wheel SHA256 和文档链接见
[docs/PROVENANCE.md](docs/PROVENANCE.md)。主要来源：

- PyTorch 2.16.0 CUDA 13.2 索引：<https://download.pytorch.org/whl/cu132/>
- PyTorch 2.16.0 ROCm 10.1 索引：<https://download.pytorch.org/whl/rocm10.1/>
- PyTorch 2.16 Release Blog：<https://pytorch.org/blog/pytorch-2-16-release-blog/>
- ROCm/TheRock：<https://github.com/ROCm/TheRock>
- PyTorch v2.16.0 的轮子构建目标：
  [build_env_setup.py](https://github.com/pytorch/pytorch/blob/v2.16.0/.ci/wheel/linux/build_env_setup.py)、
  [manywheel/build.sh](https://github.com/pytorch/pytorch/blob/v2.16.0/.ci/docker/manywheel/build.sh)

## 许可证

本仓库为 MIT，见 [LICENSE](LICENSE)。镜像内各上游组件（PyTorch、CUDA、ROCm、
FFmpeg、音频库等）适用其各自许可证和再分发条款；发布镜像前请自行复核。
