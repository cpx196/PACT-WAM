"""ARPredictor16 (2x8 = 16-step, action_shift=1) ranker & adapter for closed-loop FastWAM eval."""
import json, sys, types
from pathlib import Path
from types import SimpleNamespace
from wand.api import library as _wand_library  # noqa: F401
import numpy as np
import torch
from PIL import Image

ROOT = Path("/data/pxchen/PACT-WAM")
CACHE16 = ROOT / "artifacts/fastwam_predictor21_ar2_16step_stride20_20261204"
CF16_CKPT = ROOT / "artifacts/ar2_16step_counterfactual_20261204/train_cf16_2gpu/ar2_16step_cf_best.pt"
sys.path[:0] = [str(ROOT), str(CACHE16), str(ROOT / "artifacts/predictor2.1ac1009"), "/data/pxchen/vjepa2"]

from prepare_fastwam_ar2_16step import ARPredictor16
from vectorized_ac_attention import enable_vectorized


class RawAdapter16:
    def __init__(self, low_level_steps_per_ac_step=8, **kwargs):
        self.low_level_steps_per_ac_step = int(low_level_steps_per_ac_step)

    def state_from_observation(self, obs):
        from experiments.libero.libero_utils import quat2axisangle
        state = np.concatenate(
            (obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])
        ).astype(np.float32)
        assert state.shape == (8,)
        return state

    def convert_torch(self, actions, state):
        assert actions.shape[1:] == (16, 7) and state.shape == (8,)
        return SimpleNamespace(actions=actions, states=state[None].expand(len(actions), -1))


class ARRanker16:
    def __init__(self, checkpoint_path=None, device="cpu", dtype=torch.float32, compile_predictor=False,
                 encoder_image_rotation_degrees=0, **kwargs):
        assert dtype == torch.float32 and not compile_predictor
        assert encoder_image_rotation_degrees == 0
        self.device = torch.device(device)
        self.dtype = dtype
        self.encoder_image_rotation_degrees = 0
        self.last_timing = {}
        for package in ["prismatic", "prismatic.models", "prismatic.models.backbones", "prismatic.models.backbones.vision"]:
            if package not in sys.modules:
                module = types.ModuleType(package)
                module.__path__ = ["/data/pxchen/JEPA_WAM/" + package.replace(".", "/")]
                sys.modules[package] = module
        from prismatic.models.backbones.vision.vjepa_vit import VJEPA21ViTBackbone
        enc = ROOT / "checkpoints/jepa_wam_assets_20261009/vjepa2/vjepa2_1_vitl_dist_vitG_384.pt"
        self.encoder = VJEPA21ViTBackbone("vjepa2_1-vit-l-384px", "resize-naive", checkpoint_path=str(enc))
        self.encoder.to(device=self.device, dtype=dtype).eval().requires_grad_(False)

        ckpt = Path(checkpoint_path) if (checkpoint_path and Path(checkpoint_path).name == CF16_CKPT.name) else CF16_CKPT
        self.predictor = ARPredictor16()
        payload = torch.load(ckpt, map_location="cpu", weights_only=False)
        assert int(payload.get("step", -1)) == 1200, "Expected Stage 4 step=1200 ckpt, got %s" % payload.get("step")
        self.predictor.load_state_dict(payload["model"], strict=True)
        del payload
        self.predictor.to(device=self.device, dtype=dtype).eval().requires_grad_(False)
        enable_vectorized(self.predictor)

        stats = json.loads((CACHE16 / "train_only_stats.json").read_text())
        assert int(stats.get("action_shift", -1)) == 1, "Expected action_shift=1 stats!"
        self.stats = {
            k: (
                torch.tensor(stats[k]["mean"], device=self.device, dtype=dtype),
                torch.tensor(stats[k]["std"], device=self.device, dtype=dtype).clamp_min(1e-6),
            )
            for k in ("action", "state")
        }
        self.calls = 0

    def pixels(self, image):
        pil = image if isinstance(image, Image.Image) else Image.fromarray(np.asarray(image, dtype=np.uint8))
        if pil.width == 2 * pil.height:
            pil = pil.crop((0, 0, pil.height, pil.height))
        assert pil.width == pil.height, "Expected square primary-camera frame, got %dx%d" % (pil.width, pil.height)
        return self.encoder.image_transform(pil.convert("RGB"))

    def encode_observations(self, images):
        x = torch.stack([self.pixels(img) for img in images]).to(device=self.device, dtype=self.dtype)
        with torch.no_grad():
            return self.encoder(x).float()

    def encode_frame_pairs(self, frame_pairs):
        x = torch.stack([torch.stack([self.pixels(a), self.pixels(b)]) for a, b in frame_pairs]).to(device=self.device, dtype=self.dtype)
        with torch.no_grad():
            return self.encoder.encode_pair(x).reshape(len(frame_pairs), 576, 1024).float()
