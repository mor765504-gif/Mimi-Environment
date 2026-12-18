#!/usr/bin/env python3
"""GPU numeric smoke validation for Mimi-Environment.

The checks cover the features that are easy to silently break when CUDA/ROCm,
PyTorch, TorchInductor, Triton, SDPA or the fused optimizers drift:

* fp32 matmul against a CPU float64 reference
* SDPA (non-causal and causal) against a manual softmax reference
* TorchInductor compilation against eager execution
* a direct Triton vector-add kernel
* fused AdamW against the non-fused AdamW path

This script needs a visible CUDA/ROCm device. It exits 2 when no GPU is
available and 1 when any numeric check fails.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import traceback
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device-index",
        type=int,
        default=0,
        help="GPU ordinal visible to PyTorch (default: 0).",
    )
    parser.add_argument("--json", action="store_true", help="Print the JSON report to stdout.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Also write the JSON report to this path.",
    )
    return parser.parse_args(argv)


def _sync(torch: Any) -> None:
    torch.cuda.synchronize()


def _relative_frobenius(actual: Any, expected: Any) -> float:
    actual_cpu = actual.cpu().to(expected.cpu().dtype)
    expected_cpu = expected.cpu()
    numerator = (actual_cpu - expected_cpu).double().norm(item=2).item()
    denominator = expected_cpu.double().norm(item=2).item()
    return numerator / max(denominator, 1e-12)


def test_matmul_fp32(torch: Any, device: Any) -> dict[str, Any]:
    torch.manual_seed(0)
    a = torch.randn(1024, 1024, device=device, dtype=torch.float32)
    b = torch.randn(1024, 1024, device=device, dtype=torch.float32)
    with torch.no_grad():
        actual = a @ b
    _sync(torch)
    expected = a.cpu().double() @ b.cpu().double()
    relative_error = _relative_frobenius(actual, expected)
    max_abs_error = (actual.cpu().double() - expected).abs().max().item()
    if relative_error > 1e-4:
        raise AssertionError(
            f"matmul relative Frobenius error {relative_error:.3e} exceeds 1e-4"
        )
    return {
        "shape": [1024, 1024],
        "relative_frobenius_error": relative_error,
        "max_abs_error": max_abs_error,
    }


def _manual_attention(torch: Any, q: Any, k: Any, v: Any, causal: bool) -> Any:
    scale = 1.0 / math.sqrt(q.shape[-1])
    scores = (q.float() @ k.float().transpose(-2, -1)) * scale
    if causal:
        length = q.shape[-2]
        row = torch.arange(length, device=q.device).unsqueeze(1)
        column = torch.arange(length, device=q.device).unsqueeze(0)
        mask = column > row
        scores = scores.masked_fill(mask, float("-inf"))
    probabilities = torch.softmax(scores, dim=-1)
    return probabilities @ v.float()


def test_sdpa_fp16(torch: Any, device: Any) -> dict[str, Any]:
    torch.manual_seed(1)
    batch, heads, length, head_dim = 2, 8, 256, 64
    q = torch.randn(batch, heads, length, head_dim, device=device, dtype=torch.float16)
    k = torch.randn(batch, heads, length, head_dim, device=device, dtype=torch.float16)
    v = torch.randn(batch, heads, length, head_dim, device=device, dtype=torch.float16)
    metrics: dict[str, Any] = {}
    for name, causal in (("non_causal", False), ("causal", True)):
        with torch.no_grad():
            actual = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, is_causal=causal
            )
        _sync(torch)
        expected = _manual_attention(torch, q, k, v, causal)
        difference = (actual.float().cpu() - expected.cpu()).abs()
        max_abs_error = difference.max().item()
        mean_abs_error = difference.mean().item()
        metrics[name] = {
            "max_abs_error": max_abs_error,
            "mean_abs_error": mean_abs_error,
        }
        if max_abs_error > 2e-2:
            raise AssertionError(
                f"SDPA {name} max abs error {max_abs_error:.3e} exceeds 2e-2"
            )
    return {
        "shape": [batch, heads, length, head_dim],
        "dtype": "float16",
        "cases": metrics,
    }


def test_inductor(torch: Any, device: Any) -> dict[str, Any]:
    import torch._dynamo

    torch.manual_seed(2)
    x = torch.randn(64, 256, device=device, dtype=torch.float32)
    weight = torch.randn(256, 512, device=device, dtype=torch.float32)
    bias = torch.randn(512, device=device, dtype=torch.float32)

    def function(value: Any, w: Any, b: Any) -> Any:
        hidden = torch.nn.functional.gelu(value @ w + b)
        return (hidden * hidden).sum(dim=-1)

    with torch.no_grad():
        eager = function(x, weight, bias)
        torch._dynamo.reset()
        compiled = torch.compile(function, backend="inductor", fullgraph=True)
        actual = compiled(x, weight, bias)
    _sync(torch)
    relative_error = _relative_frobenius(actual, eager)
    max_abs_error = (actual.cpu() - eager.cpu()).abs().max().item()
    torch._dynamo.reset()
    if relative_error > 1e-4:
        raise AssertionError(
            f"Inductor relative Frobenius error {relative_error:.3e} exceeds 1e-4"
        )
    return {
        "relative_frobenius_error": relative_error,
        "max_abs_error": max_abs_error,
    }


def test_triton(torch: Any, device: Any) -> dict[str, Any]:
    import triton
    import triton.language as tl

    @triton.jit
    def add_kernel(
        x_ptr,
        y_ptr,
        output_ptr,
        n_elements,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(axis=0)
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask)
        y = tl.load(y_ptr + offsets, mask=mask)
        tl.store(output_ptr + offsets, x + y, mask=mask)

    n_elements = 1 << 20
    block_size = 1024
    x = torch.randn(n_elements, device=device, dtype=torch.float32)
    y = torch.randn(n_elements, device=device, dtype=torch.float32)
    output = torch.empty_like(x)
    grid = ((n_elements + block_size - 1) // block_size,)
    add_kernel[grid](x, y, output, n_elements, BLOCK_SIZE=block_size)
    _sync(torch)
    max_abs_error = (output - (x + y)).abs().max().item()
    if max_abs_error != 0.0:
        raise AssertionError(f"Triton vector add max abs error {max_abs_error:.3e}")
    return {
        "n_elements": n_elements,
        "max_abs_error": max_abs_error,
        "triton_version": getattr(triton, "__version__", "unknown"),
    }


def test_fused_adamw(torch: Any, device: Any) -> dict[str, Any]:
    torch.manual_seed(3)
    initial = torch.randn(4096, device=device, dtype=torch.float32)
    gradients = [
        torch.randn(4096, device=device, dtype=torch.float32) for _ in range(3)
    ]

    def run(fused: bool) -> Any:
        parameter = torch.nn.Parameter(initial.clone())
        optimizer = torch.optim.AdamW([parameter], lr=1e-2, fused=fused)
        for gradient in gradients:
            optimizer.zero_grad(set_to_none=True)
            parameter.grad = gradient.clone()
            optimizer.step()
        return parameter.detach()

    fused_result = run(True)
    regular_result = run(False)
    _sync(torch)
    max_abs_error = (fused_result - regular_result).abs().max().item()
    if max_abs_error > 1e-5:
        raise AssertionError(
            f"fused AdamW differs from non-fused AdamW by {max_abs_error:.3e}"
        )
    return {
        "steps": len(gradients),
        "numel": initial.numel(),
        "max_abs_error": max_abs_error,
    }


def _run_check(
    name: str,
    function: Callable[[Any, Any], dict[str, Any]],
    torch: Any,
    device: Any,
) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        detail = function(torch, device)
        return {
            "name": name,
            "ok": True,
            "duration_s": round(time.perf_counter() - started, 3),
            "detail": detail,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "name": name,
            "ok": False,
            "duration_s": round(time.perf_counter() - started, 3),
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(limit=8),
        }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: cannot import torch: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    if not torch.cuda.is_available():
        print(
            "ERROR: no GPU is visible to PyTorch. Check the host driver and, for "
            "containers, the NVIDIA/AMD device flags.",
            file=sys.stderr,
        )
        return 2

    device_count = torch.cuda.device_count()
    if args.device_index < 0 or args.device_index >= device_count:
        print(
            f"ERROR: device index {args.device_index} is outside 0..{device_count - 1}",
            file=sys.stderr,
        )
        return 2

    device = torch.device(f"cuda:{args.device_index}")
    torch.cuda.set_device(device)
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
    except Exception as exc:  # noqa: BLE001
        print(
            f"WARNING: could not pin fp32 matmul precision: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )

    backend = "rocm" if getattr(torch.version, "rocm", None) else "cuda"
    properties = torch.cuda.get_device_properties(args.device_index)
    platform_info = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "backend": backend,
        "cuda": getattr(torch.version, "cuda", None),
        "rocm": getattr(torch.version, "rocm", None),
        "hip": getattr(torch.version, "hip", None),
        "device_index": args.device_index,
        "device_name": properties.name,
        "gfx_arch": getattr(properties, "gcnArchName", None),
    }

    checks = [
        ("matmul_fp32", test_matmul_fp32),
        ("sdpa_fp16", test_sdpa_fp16),
        ("inductor", test_inductor),
        ("triton", test_triton),
        ("fused_adamw", test_fused_adamw),
    ]
    results = [_run_check(name, function, torch, device) for name, function in checks]

    report = {
        "schema": 1,
        "timestamp": datetime.now(UTC).isoformat(),
        "ok": all(result["ok"] for result in results),
        "platform": platform_info,
        "results": results,
    }

    if args.json:
        sys.stdout.write(json.dumps(report, indent=2) + "\n")
    else:
        print(
            f"Mimi-Environment numeric validation: "
            f"{'OK' if report['ok'] else 'FAILED'}"
        )
        print(
            f"  platform: backend={backend} torch={torch.__version__} "
            f"device=[{args.device_index}] {properties.name}"
        )
        for result in results:
            verdict = "OK" if result["ok"] else "FAILED"
            print(f"  {result['name']}: {verdict} ({result['duration_s']}s)")
            if not result["ok"]:
                print(f"    {result['error']}")
                for line in result.get("traceback", "").splitlines()[-4:]:
                    print(f"    {line}")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
