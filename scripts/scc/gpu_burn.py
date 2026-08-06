"""Sustained GPU matmul load for a fixed duration. Kept in-repo (not /tmp) because /tmp does
not survive between SGE jobs -- a /tmp copy silently vanished and a 'running' burn was not."""
import os, time, torch
assert torch.cuda.is_available(), "no CUDA"
dev = torch.device("cuda")
print(f"device: {torch.cuda.get_device_name(0)}", flush=True)
N = int(os.environ.get("MATRIX_N", "8192"))
DURATION = float(os.environ.get("DURATION", "300"))
a = torch.randn(N, N, device=dev); b = torch.randn(N, N, device=dev)
t0 = time.time(); n = 0; last = t0
while time.time() - t0 < DURATION:
    c = a @ b
    a = c / (c.abs().mean() + 1e-6)
    n += 1
    if time.time() - last >= 60:
        torch.cuda.synchronize(); el = time.time() - t0
        print(f"  {el:5.0f}s  {n} matmuls  {n*2*N**3/el/1e12:.1f} TFLOP/s", flush=True)
        last = time.time()
torch.cuda.synchronize(); el = time.time() - t0
print(f"done: {n} matmuls of {N}x{N} in {el:.1f}s ({n*2*N**3/el/1e12:.1f} TFLOP/s sustained)", flush=True)
