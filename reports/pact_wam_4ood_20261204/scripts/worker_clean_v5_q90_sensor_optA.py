"""Compiled FastWAM + Compiled ARPredictor + Dual-Stream Overlap + Plan A Zero-OOD-Calibration Worker."""
import os
os.environ.pop("MUJOCO_EGL_DEVICE_ID", None)
from wand.api import library as _wand_library  # noqa: F401
import fcntl
import inspect
import json
import re
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from hydra import compose, initialize_config_dir

ROOT = Path("/data/pxchen/PACT-WAM")
BASE = Path(os.environ["CP_BASE"])
OUT = Path(os.environ["CP_OUT"])
MAN_PATH = Path(os.environ["CP_MANIFEST"])
MODE = os.environ["CP_MODE"]  # "baseline" | "planA_compiled"
GPU_IDX = int(os.environ.get("CP_GPU", "0"))
SMOKE_LIMIT = int(os.environ.get("CP_SMOKE_LIMIT", "0"))
sys.path.insert(0, str(BASE))

from fastwam_ar2_eval import ARRanker, RawAdapter
from experiments.libero import eval_libero_single as native
from experiments.libero.libero_utils import get_libero_dummy_action, get_libero_env
from experiments.libero.text_context_cache import load_cache

# Option A Sensor Noise Acceleration (runtime monkey-patch only; LIBERO-plus repo untouched)
import ctypes as _ctypes
from skimage.filters import gaussian as _sk_gaussian
from libero.libero.envs import env_wrapper as _libero_ew

_GLASS_LIB = _ctypes.CDLL(str(BASE / "libglass_swap.so"))
_GLASS_LIB.glass_swap.argtypes = [
    _ctypes.c_void_p, _ctypes.c_int, _ctypes.c_int, _ctypes.c_int,
    _ctypes.c_int, _ctypes.c_int, _ctypes.c_void_p,
]

def _glass_blur_fast(x, severity=1):
    c = [(0.5, 1, 3), (0.7, 1, 3), (0.9, 2, 3), (1.0, 2, 2), (1.1, 3, 2),
         (1.3, 3, 2), (1.5, 4, 2), (1.8, 4, 2), (2.2, 5, 1), (2.5, 5, 1)][severity - 1]
    arr = np.ascontiguousarray(np.uint8(_sk_gaussian(np.array(x) / 255., sigma=c[0], channel_axis=-1) * 255))
    H, W, C = arr.shape
    nh, nw = H - 2 * c[1], W - 2 * c[1]
    dxy = np.ascontiguousarray(np.random.randint(-c[1], c[1], size=(c[2] * nh * nw * 2,)), dtype=np.int32)
    _GLASS_LIB.glass_swap(arr.ctypes.data, H, W, C, c[1], c[2], dxy.ctypes.data)
    return np.clip(_sk_gaussian(arr / 255., sigma=c[0], channel_axis=-1), 0, 1) * 255

def _zoom_blur_fast(x, severity=1):
    c = [np.arange(1, 1.11, 0.01), np.arange(1, 1.16, 0.01), np.arange(1, 1.21, 0.02),
         np.arange(1, 1.26, 0.02), np.arange(1, 1.31, 0.03), np.arange(1, 1.36, 0.01),
         np.arange(1, 1.41, 0.01), np.arange(1, 1.46, 0.02), np.arange(1, 1.51, 0.02),
         np.arange(1, 1.56, 0.03)][severity - 1]
    arr = (np.array(x) / 255.).astype(np.float32)
    h = arr.shape[0]
    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    out = t.clone()
    for zf in c:
        ch = int(np.ceil(h / float(zf)))
        top = (h - ch) // 2
        crop = t[:, :, top:top+ch, top:top+ch]
        zh = int(round(ch * float(zf)))
        zoomed = F.interpolate(crop, size=(zh, zh), mode="bilinear", align_corners=True)
        trim = (zh - h) // 2
        out += zoomed[:, :, trim:trim+h, trim:trim+h]
    out = out / (len(c) + 1)
    return np.clip(out.squeeze(0).permute(1, 2, 0).numpy(), 0, 1) * 255

def _motion_blur_fast(x, severity=1):
    c = [(5, 2), (8, 3), (10, 4), (12, 5), (15, 6),
         (18, 8), (20, 10), (25, 12), (30, 15), (35, 20)][severity - 1]
    arr = np.asarray(x, dtype=np.uint8)
    with _libero_ew.MotionImage.from_array(arr) as img:
        img.motion_blur(radius=c[0], sigma=c[1], angle=np.random.uniform(-45, 45))
        out = np.array(img, dtype=np.uint8)
    if out.ndim == 3 and out.shape[2] == 4:
        out = out[..., :3]
    elif out.ndim == 2:
        out = np.stack([out, out, out], axis=-1)
    return np.clip(out, 0, 255)

_libero_ew.glass_blur = _glass_blur_fast
_libero_ew.zoom_blur = _zoom_blur_fast
_libero_ew.motion_blur = _motion_blur_fast


MAN = json.loads(MAN_PATH.read_text())
CASES = MAN["cases"][:SMOKE_LIMIT] if SMOKE_LIMIT > 0 else MAN["cases"]
SEED = int(MAN["seed"])

# Plan A Zero-OOD-Calibration Gate parameters
STALL_EEF3_MM = 10.0
STALL_GRIP_DELTA = 0.015
ONLINE_WIN = 400
ONLINE_MIN = 50
ONLINE_MOVE_MM = 20.0
ONLINE_Q_HI = 0.90
ONLINE_Q_LO = 0.10

# M5 + M6 + Margin Verify parameters
POST_K = 15
POST_LR = 0.04
POST_RADIUS = 0.35
POST_BT_TRIES = 3
MARGIN_REL_DROP = 0.05
MARGIN_COS_DELTA = 0.0


def save_json(name, obj):
    p = OUT / name
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(p)


def status(stage, **extra):
    d = dict(stage=stage, mode=MODE, gpu=GPU_IDX, pid=os.getpid(), time=time.strftime("%F %T"))
    d.update(extra)
    save_json("status.json", d)


def clean_ood_description(desc):
    s = str(desc).strip()
    s = re.sub(r"\s+view(?:\s+[-+]?(?:\d+(?:\.\d*)?|\.\d+)){5}\s+initstate\s+\d+(?:\s+noise\s+\d+)?\s*$", "", s, flags=re.I)
    s = re.sub(r"\s+(?:light|table|tb)\s+\d+\s*$", "", s, flags=re.I)
    return s.strip()


def load_cached_t5(*args, **kw):
    t5_man = json.loads(Path(MAN["t5_cache_manifest"]).read_text())
    full_prompts = sorted(set(t5_man["reused_prompts"] + t5_man["new_gpu_prompts"]))
    cache, _ = load_cache(Path(t5_man["path"]), t5_man["identity"], full_prompts, t5_man["sha256"])
    return cache


def gpu_memory(device):
    if device.type != "cuda":
        return {}
    return dict(
        device=str(device),
        allocated_mib=round(torch.cuda.memory_allocated(device) / 1048576.0, 1),
        reserved_mib=round(torch.cuda.memory_reserved(device) / 1048576.0, 1),
        max_allocated_mib=round(torch.cuda.max_memory_allocated(device) / 1048576.0, 1),
    )


def denorm_to_env_action(norm_a, processor):
    ea = native._denormalize_action(norm_a, processor)
    ea[..., -1] = -(ea[..., -1] * 2.0 - 1.0)
    ea[..., -1] = np.sign(ea[..., -1])
    return ea


@torch.no_grad()
def predict_ar2(pred_fn, stats, curr_rep, state8, actions_np, device):
    am, ast = stats["action"]
    sm, sst = stats["state"]
    a_t = (torch.as_tensor(actions_np, device=device, dtype=torch.float32) - am) / ast
    s_t = (torch.as_tensor(state8, device=device, dtype=torch.float32)[None].expand(len(actions_np), -1) - sm) / sst
    z0 = curr_rep.to(device=device, dtype=torch.float32).expand(len(actions_np), -1, -1)
    with torch.autocast("cuda", enabled=False):
        p1 = pred_fn(z0, a_t[:, :4], s_t, 0)
        p2 = pred_fn(p1, a_t[:, 4:8], s_t, 1)
    return torch.stack([p1, p2], dim=1).float()


@torch.no_grad()
def compute_cf_mask_top20(pred_fn, stats, curr_rep, state8, act0_env, device):
    probes = []
    for ax in range(3):
        for sgn in (+1.0, -1.0):
            p = act0_env.copy()
            p[:, ax] = np.clip(p[:, ax] + sgn * 0.35, -1.0, 1.0)
            probes.append(p)
    preds = predict_ar2(pred_fn, stats, curr_rep, state8, np.stack(probes, axis=0), device)
    var_tok = preds.var(dim=0, unbiased=False).mean(dim=-1)
    q80 = torch.quantile(var_tok, 0.80, dim=-1, keepdim=True)
    w_top = torch.where(var_tok >= q80, var_tok, torch.zeros_like(var_tok))
    w_top = w_top / w_top.mean(dim=-1, keepdim=True).clamp_min(1e-8)
    return w_top.detach()


def plan_step(
    obs, raw_desc, model, processor, ac_ranker, pred_fn, ac_adapter, cfg,
    action_horizon, input_w, input_h, device, seed,
    eef_travel_3rp_mm, grip_changed_3rp, b_streak,
    norm_scale, norm_offset, vid_sig, act_sig, num_video_frames,
    online_buf_e, online_buf_c, aux_stream
):
    clean = clean_ood_description(raw_desc)
    prompt = native.DEFAULT_PROMPT.format(task=clean)
    cached_context, cached_mask = model._libero_prompt_context_cache[prompt]
    image, proprio, imgs = native._obs_to_model_input(
        obs, cfg=cfg, processor=processor, width=input_w, height=input_h, device=str(device), dtype=model.torch_dtype
    )
    infer_kwargs = dict(
        input_image=image, action_horizon=action_horizon, negative_prompt="", text_cfg_scale=1.0,
        num_inference_steps=10, proprio=proprio, sigma_shift=None, video_sigma_shift=1.0, action_sigma_shift=1.0,
        seed=int(seed), rand_device="cpu", tiled=False,
        context=cached_context.to(device=device, dtype=model.torch_dtype, non_blocking=True),
        context_mask=cached_mask.to(device=device, dtype=torch.bool, non_blocking=True),
        prompt=None, num_video_frames=num_video_frames,
    )

    with torch.no_grad():
        pred = model.infer_video(
            **{k: v for k, v in infer_kwargs.items() if k in vid_sig},
            compile_video_infer=False, decode_video=False,
        )
        vlat = pred["video_latents"]
        ak1 = {k: v for k, v in infer_kwargs.items() if k in act_sig}
        ak1["num_action_candidates"] = 1
        if "action_infer_mode" in act_sig:
            ak1["action_infer_mode"] = "idm"

        act_pred1 = model.infer_action_from_video(video_latents=vlat, **ak1, compile_action_infer=False)
        norm_a0 = act_pred1["action"].detach().cpu().float()
        if norm_a0.ndim == 2:
            norm_a0 = norm_a0[None]
        c0_8 = denorm_to_env_action(norm_a0, processor)[0][:8].astype(np.float32)

        if MODE == "baseline":
            return c0_8, 0, dict(
                stalled=False, gate_b_raw=False, b_streak=0, triggered=False, rolled_back=False,
                e_rel_mean=None, cos_t8=None, pred_rel_drop=0.0, pred_cos_delta=0.0,
                steps_accepted=0, thr_e=None, thr_c=None,
            )

        # Sequential single-stream decode + BF16 JEPA encoder AFTER ActionDiT (zero stream race with FastWAM)
        curr_img = native._agentview_for_jepa(imgs, processor)
        state8 = ac_adapter.state_from_observation(obs)
        dec = model.decode_video_latents(vlat, tiled=False, compile_vae_decode=False)
        pfs = native._select_predicted_future_frames(dec, cfg)
        with torch.autocast("cuda", enabled=False):
            curr_rep = ac_ranker.encoder(ac_ranker.pixels(curr_img)[None].to(device, torch.bfloat16)).float()
            pairs = [[pfs[0], pfs[1]], [pfs[1], pfs[2]], [pfs[0], pfs[0]]]
            pb = torch.stack([torch.stack([ac_ranker.pixels(f) for f in pr]) for pr in pairs]).to(device, torch.bfloat16)
            preps = ac_ranker.encoder.encode_pair(pb).reshape(3, 576, 1024).float()
        z_wam, z_wam0 = preps[:2], preps[2]
        dwam = z_wam - z_wam0.unsqueeze(0)

        a_zero = np.zeros((1, 8, 7), dtype=np.float32)
        a_zero[0, :, 6] = c0_8[:, 6]
        p_base = predict_ar2(pred_fn, ac_ranker.stats, curr_rep, state8, np.concatenate([c0_8[None], a_zero], axis=0), device)
        p0, pz = p_base[0], p_base[1]
        dp0 = p0 - pz

        m_wam = dwam.flatten(1).norm(dim=-1)
        e_rel_mean = float(((dp0 - dwam).flatten(1).norm(dim=-1) / m_wam.clamp_min(1e-6)).mean().item())
        cos_t8 = float(F.cosine_similarity(dp0[1].flatten(0), dwam[1].flatten(0), dim=0).item())

        # Plan A Unified Zero-OOD-Calibration Gate:
        # 1) Moving (not stalled): requires 2 consecutive replan-8 hits of online q95/q05
        # 2) Stalled (tr3 < 10mm & !grip_changed): immediate 1-step trigger ONLY if online q95/q05 also fires
        is_stalled = (not grip_changed_3rp) and (eef_travel_3rp_mm < STALL_EEF3_MM)
        thr_e = thr_c = None
        if len(online_buf_e) >= ONLINE_MIN:
            thr_e = float(np.quantile(online_buf_e[-ONLINE_WIN:], ONLINE_Q_HI))
            thr_c = float(np.quantile(online_buf_c[-ONLINE_WIN:], ONLINE_Q_LO))
            gate_b_raw = (e_rel_mean > thr_e) and (cos_t8 < thr_c)
        else:
            gate_b_raw = False

        # Update unlabeled sliding window ONLY on normal moving steps (20mm <= tr3 < 900mm)
        if eef_travel_3rp_mm >= ONLINE_MOVE_MM and eef_travel_3rp_mm < 900.0 and e_rel_mean < 1.0 and cos_t8 > 0.0:
            online_buf_e.append(round(e_rel_mean, 5))
            online_buf_c.append(round(cos_t8, 5))
            if len(online_buf_e) > ONLINE_WIN * 2:
                del online_buf_e[:-ONLINE_WIN]
                del online_buf_c[:-ONLINE_WIN]

        new_streak = (b_streak + 1) if gate_b_raw else 0
        triggered = gate_b_raw if is_stalled else (new_streak >= 2)

    meta = dict(
        stalled=bool(is_stalled), gate_b_raw=bool(gate_b_raw), b_streak=int(new_streak),
        triggered=bool(triggered), rolled_back=False,
        e_rel_mean=round(e_rel_mean, 4), cos_t8=round(cos_t8, 4),
        pred_rel_drop=0.0, pred_cos_delta=0.0, steps_accepted=0,
        thr_e=(None if thr_e is None else round(thr_e, 4)),
        thr_c=(None if thr_c is None else round(thr_c, 4)),
    )
    if not triggered:
        return c0_8, new_streak, meta

    # M5 (cf_mask_top20) + M6 (6D post_k15_r035_bt with compiled FP32 ARPredictor, no CPU offload) + Margin Verify
    w_top20 = compute_cf_mask_top20(pred_fn, ac_ranker.stats, curr_rep, state8, c0_8, device)
    am, ast = ac_ranker.stats["action"]
    sm, sst = ac_ranker.stats["state"]
    sn_t = (torch.as_tensor(state8, device=device, dtype=torch.float32)[None] - sm) / sst
    z0_const = curr_rep.to(device=device, dtype=torch.float32).detach()
    pz_const = pz.detach()
    dwam_const = dwam.detach()
    g_t = torch.as_tensor(c0_8[None, :, 6:7], device=device, dtype=torch.float32)

    def energy_m5(clean_na):
        denorm = (clean_na[:, :8] - norm_offset) / norm_scale
        exec_a = torch.cat((denorm[..., :6], g_t), dim=-1)
        an = (exec_a - am) / ast
        with torch.autocast("cuda", enabled=False):
            p1 = pred_fn(z0_const, an[:, :4], sn_t, 0)
            p2 = pred_fn(p1, an[:, 4:8], sn_t, 1)
            p = torch.stack([p1, p2], dim=1)[0].float()
            dp = p - pz_const
            err = (dp - dwam_const).square().mean(dim=-1) * w_top20
            return err.mean()

    base_na = norm_a0[:, :8].to(device=device, dtype=torch.float32).clone()
    cur_na = base_na.clone()
    steps_acc = 0
    with torch.no_grad():
        base_loss_m = float(energy_m5(base_na).item())
        cur_loss = base_loss_m
    cur_lr = POST_LR
    for _ in range(POST_K):
        x = cur_na.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            l_val = energy_m5(x)
            g = torch.autograd.grad(l_val, x, only_inputs=True)[0]
        g_sub = g[:, :8, :6]
        g_rms = g_sub.square().mean().sqrt().clamp_min(1e-8)
        accepted_step = False
        for _bt in range(POST_BT_TRIES):
            cand = cur_na.clone()
            cand[:, :8, :6] = cand[:, :8, :6] - cur_lr * (g_sub / g_rms)
            delta = cand[:, :8, :6] - base_na[:, :8, :6]
            d_rms = delta.square().mean().sqrt()
            if float(d_rms) > POST_RADIUS:
                cand[:, :8, :6] = base_na[:, :8, :6] + delta * (POST_RADIUS / d_rms)
            den = ((cand[:, :8] - norm_offset) / norm_scale).clamp(-1.0, 1.0)
            cand[:, :8, :6] = den[:, :, :6] * norm_scale[:6] + norm_offset[:6]
            with torch.no_grad():
                cand_loss = float(energy_m5(cand).item())
            if cand_loss < cur_loss:
                cur_na = cand
                cur_loss = cand_loss
                steps_acc += 1
                accepted_step = True
                break
            else:
                cur_lr *= 0.5
        if not accepted_step:
            break

    opt_env = denorm_to_env_action(cur_na.detach().cpu(), processor)[0][:8].astype(np.float32)
    with torch.no_grad():
        p_opt = predict_ar2(pred_fn, ac_ranker.stats, curr_rep, state8, opt_env[None], device)[0]
        dp_opt = p_opt - pz_const
        opt_loss_m = float((((dp_opt - dwam_const) ** 2).mean(dim=-1) * w_top20).mean().item())
        opt_cos_t8 = float(F.cosine_similarity(dp_opt[1].flatten(0), dwam_const[1].flatten(0), dim=0).item())

    rel_drop = (base_loss_m - opt_loss_m) / max(base_loss_m, 1e-12)
    cos_delta = opt_cos_t8 - cos_t8
    meta["pred_rel_drop"] = round(rel_drop, 5)
    meta["pred_cos_delta"] = round(cos_delta, 5)
    meta["steps_accepted"] = int(steps_acc)

    if rel_drop >= MARGIN_REL_DROP and cos_delta > MARGIN_COS_DELTA:
        return opt_env, new_streak, meta
    else:
        meta["rolled_back"] = True
        return c0_8, new_streak, meta


def run_sweep(**kw):
    cfg, model, processor, ac_ranker, ac_adapter = (
        kw["cfg"], kw["model"], kw["processor"], kw["ac_ranker"], kw["ac_adapter"]
    )
    device = torch.device("cuda:%d" % GPU_IDX)
    torch.cuda.set_device(device)
    egl_map = json.loads((BASE / "egl_map.json").read_text())
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(egl_map[str(GPU_IDX)])
    model.to(device)
    model.device = device
    ac_ranker.device = device

    if MODE == "baseline":
        ac_ranker.encoder.to("cpu")
        ac_ranker.predictor.to("cpu")
        pred_fn = ac_ranker.predictor
    else:
        ac_ranker.encoder.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
        ac_ranker.predictor.to(device=device, dtype=torch.float32).eval().requires_grad_(False)
        ac_ranker.stats = {
            k: (m.to(device=device, dtype=torch.float32), s.to(device=device, dtype=torch.float32))
            for k, (m, s) in ac_ranker.stats.items()
        }
        pred_fn = torch.compile(ac_ranker.predictor, mode="default", dynamic=True)

    action_key = processor.shape_meta["action"][0]["key"]
    normalizer = processor.normalizer.normalizers["action"][action_key]
    norm_scale = normalizer.scale.to(device=device, dtype=torch.float32)
    norm_offset = normalizer.offset.to(device=device, dtype=torch.float32)

    action_horizon, input_w, input_h = int(kw["action_horizon"]), int(kw["input_w"]), int(kw["input_h"])
    num_video_frames = native._get_num_video_frames(cfg)
    vid_sig = set(inspect.signature(model.infer_video).parameters)
    act_sig = set(inspect.signature(model.infer_action).parameters)
    aux_stream = torch.cuda.Stream(device=device)

    from libero.libero import benchmark
    suite = benchmark.get_benchmark_dict()["libero_10"]()
    (OUT / "per_task").mkdir(parents=True, exist_ok=True)

    # Warmup compiled VideoDiT + ActionDiT on main thread ONCE so TorchDynamo never races across threads
    status("WARMING_UP_COMPILE", egl=egl_map[str(GPU_IDX)], **gpu_memory(device))
    t_warm = time.monotonic()
    first_tid = int(CASES[0]["task"])
    w_env, w_desc = get_libero_env(suite.get_task(first_tid), resolution=256, seed=SEED)
    w_inits = suite.get_task_init_states(first_tid)
    w_env.seed(SEED)
    w_env.reset()
    w_obs = w_env.set_init_state(w_inits[0])
    w_obs, _, _, _ = w_env.step(get_libero_dummy_action())
    w_clean = clean_ood_description(w_desc)
    w_prompt = native.DEFAULT_PROMPT.format(task=w_clean)
    w_ctx, w_msk = model._libero_prompt_context_cache[w_prompt]
    w_img, w_prop, _ = native._obs_to_model_input(
        w_obs, cfg=cfg, processor=processor, width=input_w, height=input_h, device=str(device), dtype=model.torch_dtype
    )
    w_kw = dict(
        input_image=w_img, action_horizon=action_horizon, negative_prompt="", text_cfg_scale=1.0,
        num_inference_steps=10, proprio=w_prop, sigma_shift=None, video_sigma_shift=1.0, action_sigma_shift=1.0,
        seed=SEED, rand_device="cpu", tiled=False,
        context=w_ctx.to(device=device, dtype=model.torch_dtype, non_blocking=True),
        context_mask=w_msk.to(device=device, dtype=torch.bool, non_blocking=True),
        prompt=None, num_video_frames=num_video_frames,
    )
    with torch.no_grad():
        w_ak = {k: v for k, v in w_kw.items() if k in act_sig}
        w_ak["num_action_candidates"] = 1
        if "action_infer_mode" in act_sig:
            w_ak["action_infer_mode"] = "idm"
        for _ in range(2):
            w_vlat = model.infer_video(
                **{k: v for k, v in w_kw.items() if k in vid_sig},
                compile_video_infer=False, decode_video=False,
            )["video_latents"]
            _ = model.infer_action_from_video(video_latents=w_vlat, **w_ak, compile_action_infer=False)
    torch.cuda.synchronize()
    w_env.close()
    warmup_s = round(time.monotonic() - t_warm, 1)
    status("GPU_MODELS_READY", egl=egl_map[str(GPU_IDX)], warmup_s=warmup_s, **gpu_memory(device))
    print("WARMUP_DONE mode=%s gpu=%d warmup_s=%.1f vram=%.1fMiB" % (
        MODE, GPU_IDX, warmup_s, torch.cuda.max_memory_allocated(device) / 1048576.0), flush=True)

    # Lossless resume of online sliding-window buffer
    online_buf_e, online_buf_c = [], []
    buf_path = OUT / "online_buf.json"
    if MODE != "baseline" and buf_path.exists():
        bd = json.loads(buf_path.read_text())
        online_buf_e = list(bd.get("e", []))
        online_buf_c = list(bd.get("c", []))

    started_all = time.monotonic()

    def load_all_rows():
        rows_by_tid = {}
        for p in sorted((OUT / "per_task").glob("task*_seed7.json")):
            try:
                rec = json.loads(p.read_text())
                rows_by_tid[int(rec["task"])] = rec
            except Exception:
                pass
        return [rows_by_tid[int(c["task"])] for c in CASES if int(c["task"]) in rows_by_tid]

    def write_progress(cur_task=None):
        rows = load_all_rows()
        n = len(rows)
        succ = sum(1 for r in rows if r["success"])
        tot_rp = sum(r["replans"] for r in rows)
        tot_tr = sum(r["trigger_count"] for r in rows)
        tot_acc = sum(r["accepted_count"] for r in rows)
        tot_rb = sum(r["rollback_count"] for r in rows)
        tot_sec = sum(r["seconds"] for r in rows)
        online_info = {}
        if MODE != "baseline" and len(online_buf_e) >= ONLINE_MIN:
            online_info = dict(
                n_buf=len(online_buf_e[-ONLINE_WIN:]),
                q_hi_e=round(float(np.quantile(online_buf_e[-ONLINE_WIN:], ONLINE_Q_HI)), 4),
                q_lo_c=round(float(np.quantile(online_buf_c[-ONLINE_WIN:], ONLINE_Q_LO)), 4),
            )
        prog = dict(
            mode=MODE, gpu=GPU_IDX, manifest=str(MAN_PATH), seed=SEED,
            completed=n, total=len(CASES), current_task=cur_task,
            successes=succ, success_rate=round(succ / max(n, 1), 4),
            trigger_rate=round(tot_tr / max(tot_rp, 1), 4),
            accepted_total=tot_acc, rollback_total=tot_rb,
            avg_sec_per_ep=round(tot_sec / max(n, 1), 1),
            online_thr=online_info,
            elapsed_s=round(time.monotonic() - started_all, 1),
            gpu_memory=gpu_memory(device),
        )
        save_json("progress.json", prog)
        return prog

    for idx, c in enumerate(CASES):
        tid = int(c["task"])
        per_p = OUT / "per_task" / ("task%d_seed%d.json" % (tid, SEED))
        if per_p.exists():
            continue

        status("RUNNING", idx=idx, completed=len(load_all_rows()), total=len(CASES), task=tid, **gpu_memory(device))
        write_progress(cur_task=tid)

        task = suite.get_task(tid)
        env, raw_desc = get_libero_env(task, resolution=256, seed=SEED)
        inits = suite.get_task_init_states(tid)
        cfg.seed = SEED
        native.set_global_seed(SEED, get_worker_init_fn=False)
        env.seed(SEED)
        env.reset()
        obs = env.set_init_state(inits[0])
        saved_noise = getattr(env, "noise", 0)
        for wi in range(30):
            if hasattr(env, "noise"):
                env.noise = saved_noise if wi == 29 else 0
            obs, _, _, _ = env.step(get_libero_dummy_action())
        if hasattr(env, "noise"):
            env.noise = saved_noise

        eef_hist, grip_hist = [], []
        done = False
        steps = replans = trig_n = stall_trig_n = mov_trig_n = acc_n = rb_n = 0
        b_streak = 0
        trig_trace = []
        t0 = time.monotonic()

        while steps < 700 and not done:
            eef_now = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
            grip_now = float(np.mean(np.abs(obs["robot0_gripper_qpos"])))
            eef_hist.append(eef_now.copy())
            grip_hist.append(grip_now)
            tr3 = float(np.linalg.norm(eef_now - eef_hist[-4]) * 1000.0) if len(eef_hist) >= 4 else 999.0
            g_chg = (abs(grip_now - grip_hist[-4]) >= STALL_GRIP_DELTA) if len(grip_hist) >= 4 else True

            act_chunk, b_streak, meta = plan_step(
                obs, raw_desc, model, processor, ac_ranker, pred_fn, ac_adapter, cfg,
                action_horizon, input_w, input_h, device, SEED,
                tr3, g_chg, b_streak, norm_scale, norm_offset, vid_sig, act_sig, num_video_frames,
                online_buf_e, online_buf_c, aux_stream,
            )
            replans += 1
            if meta["triggered"]:
                trig_n += 1
                if meta["stalled"]:
                    stall_trig_n += 1
                else:
                    mov_trig_n += 1
                if meta["rolled_back"]:
                    rb_n += 1
                else:
                    acc_n += 1
                trig_trace.append(dict(
                    rp=replans, step=steps, st=int(meta["stalled"]), stk=int(meta["b_streak"]),
                    tr3=round(tr3, 2), e_rel=meta["e_rel_mean"], cos8=meta["cos_t8"],
                    te=meta["thr_e"], tc=meta["thr_c"],
                    drop=meta["pred_rel_drop"], dcos=meta["pred_cos_delta"],
                    acc=int(not meta["rolled_back"]), k=meta["steps_accepted"],
                ))

            n_act = len(act_chunk)
            for ai, a in enumerate(act_chunk):
                if hasattr(env, "noise"):
                    env.noise = saved_noise if (ai == n_act - 1 or steps + 1 >= 700) else 0
                obs, _, done, _ = env.step(a.tolist())
                steps += 1
                if done or steps >= 700:
                    break
            if hasattr(env, "noise"):
                env.noise = saved_noise

        sec = round(time.monotonic() - t0, 2)
        env.close()
        rec = dict(
            task=tid, base_task=c.get("base_task", ""),
            success=bool(done), steps=int(steps), replans=int(replans),
            trigger_count=int(trig_n), trigger_rate=round(trig_n / max(replans, 1), 4),
            stall_trig_count=int(stall_trig_n), mov_trig_count=int(mov_trig_n),
            accepted_count=int(acc_n), rollback_count=int(rb_n),
            seconds=sec, trig_trace=trig_trace, gpu_memory=gpu_memory(device),
        )
        save_json("per_task/task%d_seed%d.json" % (tid, SEED), rec)
        if MODE != "baseline":
            save_json("online_buf.json", dict(
                e=online_buf_e[-ONLINE_WIN:], c=online_buf_c[-ONLINE_WIN:], last_task=tid,
            ))
        prog = write_progress(cur_task=None)
        print("[%s gpu=%d] %d/%d task=%d succ=%s steps=%d trig=%d(st=%d/mv=%d acc=%d rb=%d) %.1fs | SR=%.2f%% thr=%s" % (
            MODE, GPU_IDX, prog["completed"], prog["total"], tid, done, steps,
            trig_n, stall_trig_n, mov_trig_n, acc_n, rb_n, sec,
            100.0 * prog["success_rate"], prog["online_thr"],
        ), flush=True)

    rows = load_all_rows()
    final = write_progress(cur_task=None)
    final["records"] = rows
    save_json("summary.json", final)
    status("COMPLETE", completed=final["completed"], total=final["total"],
           successes=final["successes"], sr=final["success_rate"], elapsed_s=final["elapsed_s"])
    return None, dict(successes=final["successes"], duration=final["elapsed_s"])


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if SMOKE_LIMIT == 0 and (OUT / "summary.json").exists():
        print("ALREADY_COMPLETE_SKIP", flush=True)
        sys.exit(0)
    _lock_fh = (OUT / "worker.lock").open("w")
    try:
        fcntl.flock(_lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("ALREADY_RUNNING_ELSEWHERE_SKIP", flush=True)
        sys.exit(0)
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        native.clean_libero_task_description = clean_ood_description
        native.VJEPA2ACRanker = ARRanker
        native.LiberoACAdapter = RawAdapter
        native._resolve_eval_device = lambda cfg: "cpu"
        native._evaluation_task_keys = lambda cfg: [("libero_10", int(CASES[0]["task"]))]
        native._preencode_prompt_contexts = load_cached_t5
        native._run_task_to_file = run_sweep
        with initialize_config_dir(version_base="1.3", config_dir=str(ROOT / "configs")):
            cfg = compose(config_name="sim_libero", overrides=sys.argv[1:])
        status("CPU_LOADING")
        native.eval_single_process.__wrapped__(cfg)
    except BaseException:
        save_json("failure.json", dict(traceback=traceback.format_exc(), time=time.strftime("%F %T")))
        status("FAILED")
        raise
