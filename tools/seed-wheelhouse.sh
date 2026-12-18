#!/usr/bin/env bash
# Run on the same Docker builder as the image jobs.
set -euo pipefail
root=${1:?Pass the directory containing common/ and optionally rocm/}
for group in common rocm; do
    compgen -G "$root/$group/*.whl" >/dev/null || continue
    docker build --no-cache --progress=plain --output=type=cacheonly -f - "$root/$group" <<DOCKER
FROM pytorch/pytorch:2.16.0-cuda13.2-cudnn9-devel@sha256:3e83c99a7e9bc9dc7c7c6f48212cb7889368df98f14df72e171ffffec1254fbe
RUN --network=none --mount=type=bind,target=/src --mount=type=cache,id=mimi-$group-cp312-v1,target=/w,sharing=locked cp --update=none /src/*.whl /w/
DOCKER
done
