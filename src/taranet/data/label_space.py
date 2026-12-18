"""Output label space of the classifier.

``unified`` (default, the TaraNet setting): the model predicts the coarse
unified classes directly.

``raw`` (ablation "TaraNet without unified taxonomy mapping"): the model is
trained on dataset-specific labels (``trashnet::cardboard``,
``taco::corrugated_carton``, ...) exactly as the datasets ship them. To
score it against the same ground truth, raw-class probabilities are summed
into coarse classes with the matrix ``M`` (num_outputs x num_coarse).

Everything downstream (calibration, open-set scoring, evaluation, the app)
works on ``coarse_probs = softmax(logits / T) @ M``, so both modes are
evaluated identically.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from .taxonomy import KNOWN_CLASSES


class LabelSpace:
    def __init__(self, mode: str, outputs: list[str], output_to_coarse: list[str]):
        if mode not in ("unified", "raw"):
            raise ValueError(f"label_space mode must be 'unified' or 'raw', got {mode!r}")
        self.mode = mode
        self.coarse_classes = list(KNOWN_CLASSES)
        self.outputs = list(outputs)
        self.output_to_coarse = list(output_to_coarse)
        self._out_index = {name: i for i, name in enumerate(self.outputs)}
        self._coarse_index = {name: i for i, name in enumerate(self.coarse_classes)}

    # ------------------------------------------------------------------ build
    @classmethod
    def build(cls, manifest: pd.DataFrame, mode: str = "unified") -> "LabelSpace":
        if mode == "unified":
            return cls("unified", list(KNOWN_CLASSES), list(KNOWN_CLASSES))
        train = manifest[(manifest["usage"] == "train")]
        keys = sorted({cls.raw_key(r.dataset, r.source_label_norm) for r in train.itertuples()})
        coarse_of = {}
        for r in train.itertuples():
            coarse_of[cls.raw_key(r.dataset, r.source_label_norm)] = r.coarse
        return cls("raw", keys, [coarse_of[k] for k in keys])

    @staticmethod
    def raw_key(dataset: str, label_norm: str) -> str:
        return f"{dataset}::{label_norm}"

    # --------------------------------------------------------------- queries
    @property
    def num_outputs(self) -> int:
        return len(self.outputs)

    @property
    def num_coarse(self) -> int:
        return len(self.coarse_classes)

    def coarse_index(self, coarse: str) -> int:
        return self._coarse_index.get(coarse, -1)

    def target_index(self, dataset: str, label_norm: str, coarse: str) -> int:
        """Index in the model's output space, or -1 if this sample has no output class."""
        if self.mode == "unified":
            return self._coarse_index.get(coarse, -1)
        return self._out_index.get(self.raw_key(dataset, label_norm), -1)

    def matrix(self) -> np.ndarray:
        m = np.zeros((self.num_outputs, self.num_coarse), dtype=np.float32)
        for i, coarse in enumerate(self.output_to_coarse):
            m[i, self._coarse_index[coarse]] = 1.0
        return m

    def matrix_tensor(self, device=None) -> torch.Tensor:
        return torch.from_numpy(self.matrix()).to(device) if device else torch.from_numpy(self.matrix())

    # ----------------------------------------------------------- persistence
    def to_dict(self) -> dict:
        return {"mode": self.mode, "outputs": self.outputs, "output_to_coarse": self.output_to_coarse,
                "coarse_classes": self.coarse_classes}

    @classmethod
    def from_dict(cls, d: dict) -> "LabelSpace":
        return cls(d["mode"], d["outputs"], d["output_to_coarse"])
