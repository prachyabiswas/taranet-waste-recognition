"""Single-image inference used by the web app and the API.

    predictor = TaraNetPredictor.from_dir("app/artifacts")
    result = predictor.predict(Image.open("bottle.jpg"), with_cam=True)
    result["decision"]  # "accept" | "review" | "reject"

The predictor bundles everything fitted after training: the network, the
temperature, the class prototypes, the unknown threshold and the
accept / reject thresholds, so the app makes exactly the decisions that
were evaluated in ``results.md``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from matplotlib import colormaps  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

from .calibration import DECISIONS, Calibrator  # noqa: E402
from .data.dataset import eval_transform, to_tensor  # noqa: E402
from .data.label_space import LabelSpace  # noqa: E402
from .models import build_model  # noqa: E402
from .utils import load_json  # noqa: E402


class TaraNetPredictor:
    def __init__(self, model, label_space: LabelSpace, calibrator: Calibrator, img_size: int, device="cpu",
                 meta: dict | None = None):
        self.model = model.to(device).eval()
        self.label_space = label_space
        self.cal = calibrator
        self.img_size = img_size
        self.device = torch.device(device)
        self.transform = eval_transform(img_size)
        self.meta = meta or {}

    @classmethod
    def from_dir(cls, path: str | Path, device: str = "cpu") -> "TaraNetPredictor":
        path = Path(path)
        ckpt = torch.load(path / "model.pt", map_location="cpu", weights_only=False)
        label_space = LabelSpace.from_dict(ckpt["label_space"])
        model = build_model(dict(ckpt["model_cfg"], pretrained=False), label_space.num_outputs, len(ckpt["domains"]))
        model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ckpt["model_state"].items()})
        cal = Calibrator.from_dict(load_json(path / "calibration.json"))
        meta = load_json(path / "model_card.json") if (path / "model_card.json").exists() else {}
        return cls(model, label_space, cal, ckpt["img_size"], device, meta)

    # ----------------------------------------------------------------- core
    def preprocess(self, image: Image.Image) -> tuple[torch.Tensor, np.ndarray]:
        img = ImageOps.exif_transpose(image).convert("RGB")
        arr = np.array(self.transform(img), dtype=np.uint8)
        return to_tensor(arr).unsqueeze(0).to(self.device), arr

    def _forward(self, x: torch.Tensor, with_cam: bool):
        if not with_cam:
            with torch.no_grad():
                return self.model(x), {}
        layers = self.model.cam_layers() if hasattr(self.model, "cam_layers") else {}
        acts: dict[str, torch.Tensor] = {}
        hooks = [layer.register_forward_hook(lambda m, i, o, n=name: acts.__setitem__(n, o)) for name, layer in layers.items()]
        try:
            with torch.enable_grad():
                out = self.model(x)
                cams = {}
                if acts:
                    target = int(torch.argmax(out["logits"][0]))
                    grads = torch.autograd.grad(out["logits"][0, target], list(acts.values()))
                    for (name, a), g in zip(acts.items(), grads):
                        w = g.mean(dim=(2, 3), keepdim=True)
                        cam = F.relu((w * a).sum(dim=1, keepdim=True))
                        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
                        cam = cam - cam.min()
                        cams[name] = (cam / (cam.max() + 1e-8)).detach().cpu().numpy()
        finally:
            for h in hooks:
                h.remove()
        return {k: v.detach() for k, v in out.items()}, cams

    def predict(self, image: Image.Image, with_cam: bool = False, top_k: int = 6) -> dict:
        x, arr = self.preprocess(image)
        out, cams = self._forward(x, with_cam)
        logits = out["logits"].float().cpu().numpy()
        feats = out["features"].float().cpu().numpy()
        p = self.cal.predict(logits, feats)
        probs = p["probs"][0]
        classes = self.label_space.coarse_classes
        k = int(p["pred"][0])
        conf = float(p["confidence"][0])
        decision = DECISIONS[int(p["decision"][0])]
        unknown = bool(p["is_unknown"][0])
        score = float(p["open_set_score"][0])
        result = {
            "decision": decision,
            "label": classes[k],
            "confidence": conf,
            "probabilities": {c: float(probs[i]) for i, c in enumerate(classes)},
            "is_unknown": unknown,
            "open_set_score": score,
            "reason": self.explain(decision, unknown, conf, score),
            "thresholds": {"accept": self.cal.tau_accept, "reject": self.cal.tau_reject,
                           "unknown": self.cal.unknown_threshold, "temperature": self.cal.temperature},
        }
        if "gate" in out:
            result["material_reliance"] = float(out["gate"][0])
        if cams:
            result["cams"] = {name: overlay(arr, cam) for name, cam in cams.items()}
        return result

    def explain(self, decision: str, unknown: bool, conf: float, score: float) -> str:
        c = self.cal
        if decision == "reject" and unknown:
            return (f"Does not match any known waste class (open-set score {score:.2f} > threshold "
                    f"{c.unknown_threshold:.2f}). Possibly an item outside the taxonomy such as a battery, "
                    "electronics, textile or footwear. Route to manual inspection.")
        if decision == "reject":
            return (f"Confidence {conf:.0%} is at or below the reject level {c.tau_reject:.0%}: on validation data "
                    "the model is more often wrong than right at this level.")
        if decision == "accept":
            return (f"Confidence {conf:.0%} is above the accept threshold {c.tau_accept:.0%}, chosen so that "
                    f"at most {c.target_risk:.0%} of accepted validation images were wrong.")
        return (f"Confidence {conf:.0%} is below the accept threshold {c.tau_accept:.0%}. "
                "A person should confirm this one.")


def overlay(image: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    heat = (colormaps["inferno"](cam)[..., :3] * 255).astype(np.float32)
    return np.clip(image.astype(np.float32) * (1 - alpha) + heat * alpha, 0, 255).astype(np.uint8)
