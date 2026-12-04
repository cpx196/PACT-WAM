import ctypes, os, subprocess, tempfile, time, json
from pathlib import Path
import numpy as np
from PIL import Image
from skimage.filters import gaussian
from wand.api import library as _wand_library
from wand.image import Image as WandImage
from libero.libero.envs.env_wrapper import motion_blur, zoom_blur, glass_blur, MotionImage

# 1. Compile tiny C helper for glass_blur pixel swap loop
c_src = r"""
#include <stdint.h>
void glass_swap(uint8_t *x, int H, int W, int C, int max_delta, int iters, const int32_t *dxy) {
    int idx = 0;
    for (int it = 0; it < iters; ++it) {
        for (int h = H - max_delta; h > max_delta; --h) {
            for (int w = W - max_delta; w > max_delta; --w) {
                int dx = dxy[idx++];
                int dy = dxy[idx++];
                int hp = h + dy;
                int wp = w + dx;
                uint8_t *p1 = x + (h * W + w) * C;
                uint8_t *p2 = x + (hp * W + wp) * C;
                for (int c = 0; c < C; ++c) {
                    p1[c] = p2[c];
                }
            }
        }
    }
}
"""
so_path = Path("/data/pxchen/PACT-WAM/evaluate_results/clean_eager_v5_q90_ood34_20261203/libglass_swap.so")
c_path = so_path.with_suffix(".c")
c_path.write_text(c_src)
subprocess.check_call(["gcc", "-O3", "-shared", "-fPIC", str(c_path), "-o", str(so_path)])
lib = ctypes.CDLL(str(so_path))
lib.glass_swap.argtypes = [
    ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_void_p
]

def glass_blur_fast(x, severity=1):
    c = [(0.5, 1, 3), (0.7, 1, 3), (0.9, 2, 3), (1.0, 2, 2), (1.1, 3, 2),
         (1.3, 3, 2), (1.5, 4, 2), (1.8, 4, 2), (2.2, 5, 1), (2.5, 5, 1)][severity - 1]
    arr = np.ascontiguousarray(np.uint8(gaussian(np.array(x) / 255., sigma=c[0], channel_axis=-1) * 255))
    H, W, C = arr.shape
    nh = H - 2 * c[1]
    nw = W - 2 * c[1]
    dxy = np.ascontiguousarray(np.random.randint(-c[1], c[1], size=(c[2] * nh * nw * 2,)), dtype=np.int32)
    lib.glass_swap(arr.ctypes.data, H, W, C, c[1], c[2], dxy.ctypes.data)
    return np.clip(gaussian(arr / 255., sigma=c[0], channel_axis=-1), 0, 1) * 255

def motion_blur_fast(x, severity=1):
    c = [(5, 2), (8, 3), (10, 4), (12, 5), (15, 6),
         (18, 8), (20, 10), (25, 12), (30, 15), (35, 20)][severity - 1]
    arr = np.asarray(x, dtype=np.uint8)
    with MotionImage.from_array(arr) as img:
        img.motion_blur(radius=c[0], sigma=c[1], angle=np.random.uniform(-45, 45))
        out = np.array(img, dtype=np.uint8)
    if out.ndim == 3 and out.shape[2] == 4:
        out = out[..., :3]
    elif out.ndim == 2:
        out = np.stack([out, out, out], axis=-1)
    return np.clip(out, 0, 255)

rng = np.random.RandomState(123)
img = Image.fromarray(rng.randint(0, 256, (256, 256, 3), dtype=np.uint8))

print("=== 1. VERIFY glass_blur (C swap vs Python loop) ===")
for sev in [1, 2, 5, 10]:
    np.random.seed(42)
    t0 = time.perf_counter()
    ref = glass_blur(img, severity=sev)
    dt_ref = (time.perf_counter() - t0) * 1000
    r_ref = np.random.rand()

    np.random.seed(42)
    t0 = time.perf_counter()
    fast = glass_blur_fast(img, severity=sev)
    dt_fast = (time.perf_counter() - t0) * 1000
    r_fast = np.random.rand()

    max_diff = float(np.max(np.abs(ref - fast)))
    print("  sev=%2d: ref=%7.1fms  fast=%6.1fms (%.1fx)  max_diff=%.6f  rng_exact=%s" % (
        sev, dt_ref, dt_fast, dt_ref/dt_fast, max_diff, (r_ref == r_fast)
    ))

print("\n=== 2. VERIFY motion_blur (from_array vs PNG roundtrip) ===")
for sev in [1, 5, 10]:
    np.random.seed(42)
    t0 = time.perf_counter()
    ref = motion_blur(img, severity=sev)
    dt_ref = (time.perf_counter() - t0) * 1000
    r_ref = np.random.rand()

    np.random.seed(42)
    t0 = time.perf_counter()
    fast = motion_blur_fast(img, severity=sev)
    dt_fast = (time.perf_counter() - t0) * 1000
    r_fast = np.random.rand()

    max_diff = float(np.max(np.abs(ref.astype(np.float32) - fast.astype(np.float32))))
    print("  sev=%2d: ref=%7.1fms  fast=%6.1fms (%.2fx)  max_diff=%.6f  rng_exact=%s" % (
        sev, dt_ref, dt_fast, dt_ref/dt_fast, max_diff, (r_ref == r_fast)
    ))

print("\n=== 3. LIVE ROBOTINIT393 PROGRESS ===")
st = json.loads(Path("/data/pxchen/PACT-WAM/evaluate_results/clean_eager_v5_q90_ood34_20261203/supervisor_robotinit_status.json").read_text())
print("  supervisor time=%s" % st["time"])
for nm, info in st["arms"].items():
    print("  %-28s gpu=%s done=%s/%s succ=%s sr=%s trig=%s restarts=%s" % (
        nm, info["gpu"], info["completed"], info["total"],
        info.get("successes"), info.get("success_rate"), info.get("trigger_rate"), info["restarts"]
    ))
