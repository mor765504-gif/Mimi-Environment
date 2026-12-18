SHELL := /bin/bash

IMAGE_REPO ?= mimi-environment
CUDA_TAG ?= cuda13.2
ROCM_TAG ?= rocm10.1
PLATFORM ?= linux/amd64
PYTHON ?= python3

.PHONY: help check build-cuda build-rocm shell-cuda shell-rocm

help:
	@printf '%s\n' \
	  'make check       - run local static checks and tests' \
	  'make build-cuda  - build the CUDA 13.2 image' \
	  'make build-rocm  - build the ROCm 10.1 image' \
	  'make shell-cuda  - start an interactive CUDA container' \
	  'make shell-rocm  - start an interactive ROCm container'

check:
	$(PYTHON) -m compileall -q scripts tests
	bash -n docker/entrypoint.sh
	$(PYTHON) -m pytest -q tests

build-cuda:
	docker build --platform $(PLATFORM) -f docker/Dockerfile.cuda -t $(IMAGE_REPO):$(CUDA_TAG) .

build-rocm:
	docker build --platform $(PLATFORM) -f docker/Dockerfile.rocm -t $(IMAGE_REPO):$(ROCM_TAG) .

shell-cuda:
	docker run --rm -it \
	  --gpus all \
	  -v "$$PWD":/workspace \
	  -w /workspace \
	  -v mimi-cuda-cache:/cache \
	  $(IMAGE_REPO):$(CUDA_TAG) bash

shell-rocm:
	docker run --rm -it \
	  --device=/dev/kfd \
	  --device=/dev/dri \
	  --group-add video \
	  --group-add render \
	  --ipc=host \
	  --cap-add=SYS_PTRACE \
	  --security-opt seccomp=unconfined \
	  -v "$$PWD":/workspace \
	  -w /workspace \
	  -v mimi-rocm-cache:/cache \
	  $(IMAGE_REPO):$(ROCM_TAG) bash
