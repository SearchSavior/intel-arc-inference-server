"""The device a reference runs its fp32 math on: `cpu` (the default) or a GPU torch supports (`xpu`, `xpu:1`).

On a GPU the reference stays fp32: torch's fp32 matmul precision is set to "highest" and oneDNN's fp32 math mode
to "ieee" (no TF32 / bf16 down-conversion), then checked by one product against float64 - a TF32 or bf16 GEMM is
off by ~1e-3 relative, IEEE fp32 by ~1e-6 (B70: 3.1e-6 at K = 4096 against 3.1e-7 on the CPU; the order of the
sums differs, the precision does not). The check refuses to run when the product is off by more than 3e-5.

A GPU run does not take the CPU reference lock (cpu_lock.py): it uses a few host threads, not the cores, so it may
run beside a CPU queue job. Under tools/gpu_lock.sh the card is the process's only one: `xpu` names it.
"""
import os

import torch

MAX_REL_ERR = 3e-5    # IEEE fp32 at K = 4096: ~3e-6 (B70) / ~3e-7 (CPU); TF32 ~1e-3, bf16 ~1e-2
HOST_THREADS = 4      # a GPU run's host threads (mmap reads, the dequant's index work): leave the cores to the CPU queue


def setup(spec: str) -> torch.device:
    """torch.device(spec), with fp32 math pinned and checked on a GPU."""
    dev = torch.device(spec)
    if dev.type == "cpu":
        return dev
    torch.set_float32_matmul_precision("highest")
    mk = getattr(torch.backends, "mkldnn", None)
    if mk is not None and hasattr(mk, "fp32_precision"):
        mk.fp32_precision = "ieee"
        mk.matmul.fp32_precision = "ieee"
    torch.set_num_threads(int(os.environ.get("ORACLE_HOST_THREADS", HOST_THREADS)))
    g = torch.Generator().manual_seed(0)
    a, b = torch.randn(256, 4096, generator=g), torch.randn(4096, 256, generator=g)
    ref = a.double() @ b.double()
    got = (a.to(dev) @ b.to(dev)).cpu().double()
    rel = float((got - ref).abs().max() / ref.abs().max())
    if not rel <= MAX_REL_ERR:
        raise SystemExit(f"{spec}: an fp32 matmul is off by {rel:.3g} relative to float64 (> {MAX_REL_ERR:g}): "
                         f"reduced-precision math is on - not an fp32 reference")
    name = torch.xpu.get_device_name(dev) if dev.type == "xpu" else dev.type
    print(f"device {spec} ({name}): fp32 matmul precision {torch.get_float32_matmul_precision()}, "
          f"checked {rel:.2g} relative to float64 at K = 4096; {torch.get_num_threads()} host threads", flush=True)
    return dev


def describe(dev: torch.device) -> str:
    """The metadata string of a reference's device."""
    if dev.type == "xpu":
        return f"xpu ({torch.xpu.get_device_name(dev)}, torch {torch.__version__})"
    return dev.type
