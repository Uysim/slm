"""GPU sanity check. Exit 0 only if CUDA works on this machine (RTX 5070 Ti = sm_120)."""

from __future__ import annotations

import sys


def main() -> int:
    try:
        import torch
    except ImportError:
        print("FAIL: torch is not installed")
        return 1

    print(f"torch {torch.__version__}, CUDA build {torch.version.cuda}")
    if not torch.cuda.is_available():
        print("FAIL: torch.cuda.is_available() is False (CPU-only wheel or driver problem)")
        return 1

    name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    print(f"GPU: {name}, compute capability {cap}")
    if cap != (12, 0):
        print("WARN: expected (12, 0) for an RTX 50-series card; continuing")

    try:
        a = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
        torch.cuda.synchronize()
        assert torch.isfinite((a @ b)).all().item()
    except Exception as exc:  # "no kernel image" lands here on old wheels
        print(f"FAIL: bf16 matmul on GPU failed: {exc}")
        print("Upgrade to a PyTorch wheel built for CUDA 12.8 or newer.")
        return 1

    free, total = torch.cuda.mem_get_info()
    print(f"VRAM free {free / 2**30:.1f} GiB of {total / 2**30:.1f} GiB")
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
