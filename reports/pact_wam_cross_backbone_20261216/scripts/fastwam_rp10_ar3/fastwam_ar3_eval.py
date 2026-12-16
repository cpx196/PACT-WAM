"""AR3Predictor (3x4 = 12-step fine-grained predictor: t+4, t+8, t+12) + AR3Ranker."""
import json, sys, types
from pathlib import Path
from types import SimpleNamespace
from wand.api import library as _wand_library  # noqa: F401
import numpy as np
import torch
from PIL import Image

ROOT = Path("/data/pxchen/PACT-WAM")
CACHE = ROOT / "artifacts/fastwam_predictor21_ar2_stride20_20261014"
sys.path[:0] = [str(ROOT), str(ROOT / "artifacts/predictor2.1ac1009"), "/data/pxchen/vjepa2"]

from smoke_joint_predictor import JointPredictor
from vectorized_ac_attention import enable_vectorized


class AR3Predictor(JointPredictor):
    def __init__(self):
        super().__init__()
        self.action_steps = 4
        self.action_position = torch.nn.Parameter(self.action_position[:, :4].detach().clone())
        self.phase = torch.nn.Embedding(3, 1024)
        torch.nn.init.trunc_normal_(self.phase.weight, std=0.02)

    def forward(self, z, a, s, phase):
        return super().forward(z + self.phase.weight[phase][None, None], a, s)


def load_ar3_warmstart_from_ar2(ar2_ckpt_path):
    model = AR3Predictor()
    state = torch.load(ar2_ckpt_path, map_location="cpu", weights_only=False)
    sd = dict(state["model"])
    old_phase = sd.pop("phase.weight")
    assert old_phase.shape == (2, 1024), old_phase.shape
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert missing == ["phase.weight"] and not unexpected, (missing, unexpected)
    with torch.no_grad():
        model.phase.weight[:2].copy_(old_phase)
        model.phase.weight[2].copy_(old_phase[1])
    return model


class AR3Ranker:
    def __init__(self, checkpoint_path, device="cpu", dtype=torch.float32, compile_predictor=False,
                 encoder_image_rotation_degrees=0, **kwargs):
        assert dtype == torch.float32 and not compile_predictor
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

        self.predictor = AR3Predictor()
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        self.predictor.load_state_dict(payload["model"], strict=True)
        del payload
        self.predictor.to(device=self.device, dtype=dtype).eval().requires_grad_(False)
        enable_vectorized(self.predictor)

        stats = json.loads((CACHE / "train_only_stats.json").read_text())
        self.stats = {
            k: (
                torch.tensor(stats[k]["mean"], device=self.device, dtype=dtype),
                torch.tensor(stats[k]["std"], device=self.device, dtype=dtype).clamp_min(1e-6),
            )
            for k in ("action", "state")
        }

    def pixels(self, image):
        pil = image if isinstance(image, Image.Image) else Image.fromarray(np.asarray(image, dtype=np.uint8))
        if pil.width == 2 * pil.height:
            pil = pil.crop((0, 0, pil.height, pil.height))
        assert pil.width == pil.height
        return self.encoder.image_transform(pil.convert("RGB"))
