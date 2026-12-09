"""Import before torch: switches on the fast attention kernels (AOTriton flash / memory-efficient SDPA) that PyTorch
on ROCm keeps experimental for RDNA3 cards (gfx110x, RX 7800 XT). Without it scaled_dot_product_attention falls back
to the math path, which took ~60% of the object world model's GPU time (planner rollouts 2x slower).

Also: one torch.compile thread (no idle worker pool), and glibc serves allocations from 64 KB up with their own memory mappings, so freed memory goes straight back to
the OS: loading the training data file by file onto the GPU otherwise left the freed host buffers in glibc's heap
(process RSS ~ the data size, 11 GB for all data; measured 0.85 -> 0.06 GB per 60 files with this)."""
import ctypes
import os

os.environ.setdefault('TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL', '1')
# torch.compile forks a pool of ~16 compile workers per process that stay alive (measured 2026-12-10: 34 workers of
# two plays held 2.4 GB of real memory); compile in the process itself instead (slower first compile only)
os.environ.setdefault('TORCHINDUCTOR_COMPILE_THREADS', '1')
try:
    ctypes.CDLL('libc.so.6').mallopt(-3, 65536)  # M_MMAP_THRESHOLD = 64 KB (also stops its dynamic growth)
except (OSError, AttributeError):
    pass
