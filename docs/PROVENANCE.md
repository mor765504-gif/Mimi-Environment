# Provenance / 来源核验

核对日期：**2026-12-18**（UTC）。

本仓库只固定配置和安装路径，不复制上游源码。以下记录用于说明为什么选择这些
tag、digest、wheel 和 GPU 目标。

## 1. 基础镜像

| 后端 | 镜像 | Tag digest（用于 Dockerfile 固定） |
|---|---|---|
| NVIDIA | `pytorch/pytorch:2.16.0-cuda13.2-cudnn9-devel` | `sha256:3e83c99a7e9bc9dc7c7c6f48212cb7889368df98f14df72e171ffffec1254fbe` |
| AMD | `rocm/dev-ubuntu-24.04:10.1.0-full` | `sha256:5ed1362ea542a928651e4c710b44024ebe98870f74159cb70f0265aec8ef0abe` |

核对方式：

```bash
docker manifest inspect \
  pytorch/pytorch:2.16.0-cuda13.2-cudnn9-devel
docker manifest inspect rocm/dev-ubuntu-24.04:10.1.0-full
```

`docker buildx imagetools inspect` 也可以用于读取 digest。两个镜像目前只提供
`linux/amd64`。

核验到的镜像元数据：

- NVIDIA 基础镜像：Ubuntu 24.04、Python 3.12、`PYTORCH_VERSION=2.16.0`、CUDA
  toolkit 13.2、cuDNN 9；构建历史通过 `/torch_pip_args.sh` 安装锁定版本的
  PyTorch 和 Triton。Nsight Systems/Compute 由
  `cuda-toolkit-13-2` 的 `cuda-visual-tools` 依赖带入。
- AMD 基础镜像：Ubuntu 24.04，`ROCM_PATH=/opt/rocm`，默认 `PATH` 包含
  `/opt/rocm/bin`；由 TheRock 的 ROCm runtime Dockerfile 构建，安装
  `amdrocm10.1` 和 `amdrocm-core-sdk10.1` 一类的包。Python 与 PyTorch 在本仓库
  的 Dockerfile 中安装。

基础镜像来源：

- <https://github.com/pytorch/pytorch/tree/v2.16.0/.ci/docker>
- <https://hub.docker.com/r/pytorch/pytorch>
- <https://github.com/ROCm/TheRock/tree/main/dockerfiles>
- <https://hub.docker.com/r/rocm/dev-ubuntu-24.04>

## 2. PyTorch 与 Triton wheels

核对对象是 `x86_64` + `cp312`：

| 包 | 文件名 | SHA256（官方索引） |
|---|---|---|
| torch CUDA | `torch-2.16.0+cu132-cp312-cp312-manylinux_2_28_x86_64.whl` | `1c5c9113f63258c0924db0dddaae8086df8e1bccfbec0bb1b8e67d14641f4872` |
| torch ROCm | `torch-2.16.0+rocm10.1-cp312-cp312-manylinux_2_28_x86_64.whl` | `5667b7212c0a7e5cf4058cd9d525a4bd9b8ef9fe1d088e28cbaa4ae8fa42c010` |
| Triton CUDA | `triton-3.9.0-cp312-abi3-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl` | `5e52ab4e2f1d64f0ac494c9aa723697b793f81a91c4cae4c36608ca0bc4267bf` |
| Triton ROCm | `triton_rocm-3.9.0-cp312-abi3-linux_x86_64.whl` | `94e4c228ea90a4d6c79edc5063832993dceb35d82202d1c891e8ec8e2bf543c3` |

索引：

- <https://download.pytorch.org/whl/cu132/>
- <https://download.pytorch.org/whl/rocm10.1/>
- <https://download.pytorch.org/whl/rocm10.1/torch/>
- <https://download.pytorch.org/whl/rocm10.1/triton-rocm/>

wheel 元数据：

- `torch-2.16.0+cu132` 依赖 `triton~=3.9.0`、CUDA 13.2 运行时和
  `nvidia-cudnn-cu13==9.28.1.4`。
- `torch-2.16.0+rocm10.1` 依赖 `rocm[device-all,libraries]==10.1.*` 和
  `triton-rocm~=3.9.0`。

NVIDIA 基础镜像已经包含配套的 torch/Triton；AMD 镜像通过
`requirements/rocm.txt` 安装，并显式固定 `rocm[device-all,libraries]==10.1.0`。
`check_environment.py` 在构建末尾验证实际版本。

## 3. GPU 编译目标

这些列表来自 PyTorch v2.16.0 的官方构建配置，不是根据 GPU 名称猜的：

| 后端 | 官方来源 | 目标 |
|---|---|---|
| CUDA x86_64 | `.ci/wheel/linux/build_env_setup.py` 的 `TORCH_CUDA_ARCH_LIST_TABLE["13.2"]["x86_64"]` | 75, 80, 86, 90, 100, 120 |
| ROCm | `.ci/docker/manywheel/build.sh` 的 `PYTORCH_ROCM_ARCH` | gfx908, gfx90a, gfx942, gfx950, gfx1030, gfx1100, gfx1101, gfx1102, gfx1103, gfx1150, gfx1151, gfx1200, gfx1201, gfx1250 |

链接：

- <https://github.com/pytorch/pytorch/blob/v2.16.0/.ci/wheel/linux/build_env_setup.py>
- <https://github.com/pytorch/pytorch/blob/v2.16.0/.ci/docker/manywheel/build.sh>
- CUDA Support Matrix RFC：<https://github.com/pytorch/pytorch/issues/204834>

NVIDIA 的 `sm_89` 不在列表里，Ada 由同一主版本的较小次版本编译产物覆盖。
参考 NVIDIA 的 Ada 兼容性说明：

- <https://docs.nvidia.com/cuda/ada-compatibility-guide/index.html>

ROCm 的 `rocm[device-all,libraries]` 依赖会安装更完整的设备包列表
（`compat/gpu_support.json` 中的 `device_package_targets`，可在 PyTorch 的
rocm10.1 索引中看到）。设备包列表宽于 PyTorch 的编译目标，不能据此判断
PyTorch 支持某张卡。

## 4. Python 依赖

顶层版本在 2026-12-18 对 Python 3.12 / x86_64 manylinux 做了依赖解析核对：

| 包 | 版本 |
|---|---|
| transformers | 5.27.1 |
| peft | 0.22.0 |
| accelerate | 1.16.0 |
| safetensors | 0.8.0 |
| numpy | 2.5.5 |
| scipy | 1.18.1 |
| soundfile | 0.14.0 |
| librosa | 1.0.0 |
| soxr | 1.2.0 |
| tensorboard | 2.22.0 |
| py-spy | 0.4.4 |
| pytest | 9.2.0 |
| packaging | 26.4 |
| typing-extensions | 4.16.0 |

Librosa 1.1.0 的 `Requires-Python` 是 `>=3.13`，因此 Python 3.12 使用 1.0.0。

## 5. 运行时/性能工具

- PyTorch Profiler：`torch.profiler`，由镜像内的 PyTorch 提供。
- CUDA：Nsight Systems（`nsys`）和 Nsight Compute（`ncu`），由 CUDA toolkit
  的 `cuda-nsight-systems-13-2` / `cuda-nsight-compute-13-2` 提供。
- AMD：`rocprofv3`，由 ROCm SDK 和 `rocm-sdk-core` Python 包提供。
- Python 侧：TensorBoard 2.22.0、py-spy 0.4.4。
- 音频：FFmpeg、libsndfile、libsoxr 由 Ubuntu 24.04 仓库安装；Python 侧为
  soundfile、librosa、soxr。

## 6. 未验证事项

这份记录**不代表**镜像已成功构建，也不代表已经在物理 GPU 上验证：

- 本次没有执行 `docker build`；
- 没有在 RTX 4060、RTX 3080 Ti、RTX 4080 Super 或 AMD GPU 上运行；
- `compat/gpu_support.json` 的 `verified_on_hardware` 为 `false`。

构建完成后的验收命令：

```bash
docker run --rm --gpus all \
  -v "$PWD":/workspace -w /workspace \
  mimi-environment:cuda13.2 \
  python3 /opt/mimi/scripts/check_environment.py --require-gpu --json \
    --output /workspace/environment.json

docker run --rm --gpus all \
  -v "$PWD":/workspace -w /workspace \
  mimi-environment:cuda13.2 \
  python3 /opt/mimi/scripts/validate_numerics.py --json \
    --output /workspace/numerics.json
```

AMD 容器把 `--gpus all` 替换为 README 中 AMD 运行示例的 `/dev/kfd`、`/dev/dri`
等参数。
