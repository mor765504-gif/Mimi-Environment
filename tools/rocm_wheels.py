"""Fetch pinned ROCm wheels on the build host, separately from common wheels."""
import concurrent.futures
import hashlib
from pathlib import Path
import re
import sys
from urllib.parse import unquote, urljoin

import requests


def download(row):
    name, digest = re.findall(r'`([^`]+)`', row)[:2]
    target = Path(sys.argv[1]) / name
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        with target.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() == digest:
                return
    package = name.split("-")[0].replace("_", "-")
    for index in ("https://mirror.sjtu.edu.cn/pytorch-wheels/rocm10.1/",
                  "https://download.pytorch.org/whl/rocm10.1/"):
        try:
            page = requests.get(index + package + "/", timeout=20)
            page.raise_for_status()
            link = next(urljoin(page.url, v) for v in re.findall('href="([^"]+)"', page.text)
                        if unquote(v.split("#")[0]).endswith(name))
            tmp = target.with_suffix(".part")
            sha = hashlib.sha256()
            with requests.get(link, stream=True, timeout=60) as response:
                response.raise_for_status()
                with tmp.open("wb") as f:
                    for chunk in response.iter_content(1048576):
                        sha.update(chunk)
                        f.write(chunk)
            if sha.hexdigest() != digest:
                raise ValueError("Unexpected ROCm wheel digest")
            tmp.replace(target)
            print(name, index, flush=True)
            return
        except (StopIteration, ValueError, requests.RequestException) as exc:
            print(index, name, type(exc).__name__, flush=True)
    raise RuntimeError(name)


if __name__ == "__main__":
    rows = [line for line in Path("docs/PROVENANCE.md").read_text().splitlines()
            if line.startswith(("| torch ROCm |", "| Triton ROCm |"))]
    if len(rows) != 2:
        sys.exit("Missing ROCm wheel pins")
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        list(pool.map(download, rows))
