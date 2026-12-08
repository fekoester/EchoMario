"""Import before torch: switches on the fast attention kernels (AOTriton flash / memory-efficient SDPA) that PyTorch
on ROCm keeps experimental for RDNA3 cards (gfx110x, RX 7800 XT). Without it scaled_dot_product_attention falls back
to the math path, which took ~60% of the object world model's GPU time (planner rollouts 2x slower)."""
import os

os.environ.setdefault('TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL', '1')
