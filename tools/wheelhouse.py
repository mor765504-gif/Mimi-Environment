"""Populate a native Linux CPython 3.12 wheelhouse, excluding GPU runtimes."""
import concurrent.futures as cf
import email
import hashlib
import html
from pathlib import Path
import re
import sys
import urllib.parse as url
import zipfile

import requests
from packaging.requirements import Requirement
from packaging.tags import sys_tags
from packaging.utils import canonicalize_name as norm, parse_wheel_filename

if len(sys.argv) < 2:
    sys.exit("Usage: wheelhouse.py COMMON_DIR [SIMPLE_INDEX ...]")
ROOT = Path(sys.argv[1])
ROOT.mkdir(parents=True, exist_ok=True)
SOURCES = sys.argv[2:] or [
    "https://mirrors.ustc.edu.cn/pypi/simple/",
    "https://pypi.tuna.tsinghua.edu.cn/simple/",
    "https://repo.huaweicloud.com/repository/pypi/simple/",
    "https://mirrors.cloud.tencent.com/pypi/simple/",
]
TAGS = set(sys_tags())


def fetch(item):
    name, specs = item
    with requests.Session() as session:
        session.trust_env = False
        session.headers["User-Agent"] = "pip/26.3.1"
        for base in SOURCES:
            try:
                index = session.get(base.rstrip("/") + "/" + name + "/", timeout=12)
                index.raise_for_status()
                candidates = []
                for href in re.findall(r"""href=["']([^"']+)""", index.text):
                    uri = url.urljoin(index.url, html.unescape(href))
                    parsed = url.urlsplit(uri)
                    filename = url.unquote(parsed.path.split("/")[-1])
                    if not filename.endswith(".whl") or "/" in filename or parsed.scheme != "https":
                        continue
                    try:
                        pkg, version, _, tags = parse_wheel_filename(filename)
                    except ValueError:
                        continue
                    if pkg != name or not TAGS.intersection(tags) or version.is_prerelease:
                        continue
                    if all(version in s for s in specs) and parsed.fragment.startswith("sha256="):
                        candidates.append((version, filename, uri, parsed.fragment[7:]))
                _, wheel, uri, digest = max(candidates)
                response = session.get(uri, timeout=35)
                response.raise_for_status()
                if hashlib.sha256(response.content).hexdigest() != digest:
                    raise ValueError("mirror digest mismatch")
                tmp = ROOT / (wheel + ".part")
                tmp.write_bytes(response.content)
                tmp.replace(ROOT / wheel)
                print(wheel, base, flush=True)
                return
            except (ValueError, requests.RequestException) as exc:
                print(name, base, type(exc).__name__, flush=True)
    raise RuntimeError("No compatible wheel for " + name)


def missing():
    needs = {}
    have = {}

    def require(line):
        req = Requirement(line)
        name = norm(req.name)
        if name in ("torch", "triton", "triton-rocm", "rocm") or name.startswith("nvidia-"):
            return
        if not req.marker or req.marker.evaluate():
            needs.setdefault(name, []).append(req.specifier)

    for line in Path("requirements/common.txt").read_text().splitlines():
        if line and not line.startswith("#"):
            require(line)
    for f in ROOT.glob("*.whl"):
        name, version, _, tags = parse_wheel_filename(f.name)
        if not TAGS.intersection(tags):
            continue
        have.setdefault(name, set()).add(version)
        with zipfile.ZipFile(f) as z:
            meta = email.message_from_bytes(z.read(next(n for n in z.namelist() if n.endswith(".dist-info/METADATA"))))
        for req in meta.get_all("Requires-Dist", []):
            require(req)
    return [(k, v) for k, v in needs.items() if k not in have or not any(
        all(ver in spec for spec in v) for ver in have[k])]


if __name__ == "__main__":
    if sys.version_info[:2] != (3, 12) or sys.platform != "linux":
        sys.exit("Run on the Linux Python 3.12 build host")
    with cf.ThreadPoolExecutor(max_workers=8) as pool:
        for _ in range(20):
            todo = missing()
            if not todo:
                break
            list(pool.map(fetch, todo))
        else:
            sys.exit("Dependency selection did not converge")
