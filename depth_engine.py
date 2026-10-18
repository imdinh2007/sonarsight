"""Monocular depth estimation for SonarSight (MiDaS_small via torch.hub)."""

from __future__ import annotations

import logging
import os
import ssl
from typing import Optional

import certifi

# SSL fix — must precede torch / torch.hub / urllib imports.
os.environ.setdefault("SSL_CERT_FILE", certifi.where())
os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())
ssl._create_default_https_context = lambda: ssl.create_default_context(
    cafile=certifi.where()
)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

logger = logging.getLogger(__name__)


class DepthEstimator:
    MODEL_NAME = "MiDaS_small"
    HUB_REPO = "intel-isl/MiDaS"

    def __init__(
        self,
        device: Optional[str] = None,
        smoothing: float = 0.5,
        low_percentile: float = 2.0,
        high_percentile: float = 98.0,
    ) -> None:
        if not 0.0 <= smoothing < 1.0:
            raise ValueError("smoothing must be in [0.0, 1.0)")
        if not 0.0 <= low_percentile < high_percentile <= 100.0:
            raise ValueError(
                "Require 0 <= low_percentile < high_percentile <= 100"
            )

        self.device = self._resolve_device(device)
        self.smoothing = float(smoothing)
        self.low_percentile = float(low_percentile)
        self.high_percentile = float(high_percentile)

        logger.info("Loading %s on %s ...", self.MODEL_NAME, self.device)
        self.model = torch.hub.load(
            self.HUB_REPO, self.MODEL_NAME, trust_repo=True
        )
        self.model.to(self.device).eval()

        transforms = torch.hub.load(
            self.HUB_REPO, "transforms", trust_repo=True
        )
        self.transform = transforms.small_transform

        self._prev_depth: Optional[np.ndarray] = None
        self.last_scene_structure: float = 1.0
        self.last_raw_depth: Optional[np.ndarray] = None
        # Same EMA as the normalized map, but on raw output; this is what the
        # metric conversion uses so metres do not flicker frame to frame.
        self.last_raw_smoothed: Optional[np.ndarray] = None
        self._prev_raw: Optional[np.ndarray] = None

    def estimate_depth(self, frame: np.ndarray) -> np.ndarray:
        if frame is None or frame.size == 0:
            raise ValueError("Cannot estimate depth of an empty frame.")
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(
                f"Expected BGR (H,W,3), got {frame.shape}"
            )

        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        input_batch = self.transform(rgb).to(self.device)

        with torch.inference_mode():
            prediction = self.model(input_batch)
            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1),
                size=(h, w),
                mode="bicubic",
                align_corners=False,
            )

        raw = prediction.squeeze(1)[0].float().cpu().numpy()
        self.last_raw_depth = raw.astype(np.float32, copy=False)

        if self._prev_raw is not None and self.smoothing > 0.0:
            raw_s = (
                self.smoothing * self._prev_raw
                + (1.0 - self.smoothing) * self.last_raw_depth
            )
        else:
            raw_s = self.last_raw_depth
        self._prev_raw = raw_s
        self.last_raw_smoothed = raw_s.astype(np.float32, copy=False)

        raw_p2 = float(np.percentile(raw, 2.0))
        raw_p98 = float(np.percentile(raw, 98.0))
        self.last_scene_structure = raw_p98 / max(raw_p2, 1e-3)

        depth = self._normalize(raw)
        if self._prev_depth is not None and self.smoothing > 0.0:
            depth = (
                self.smoothing * self._prev_depth
                + (1.0 - self.smoothing) * depth
            )
        self._prev_depth = depth
        return depth.astype(np.float32, copy=False)

    def get_last_raw(self) -> Optional[np.ndarray]:
        """Return the most recent raw (un-normalized) MiDaS output.

        Used by calibration anchor capture (see calibration.capture_anchor).
        """
        return self.last_raw_depth

    @staticmethod
    def _resolve_device(device: Optional[str]) -> torch.device:
        if device is not None:
            return torch.device(device)
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    def _normalize(self, raw_depth: np.ndarray) -> np.ndarray:
        d_min = float(np.percentile(raw_depth, self.low_percentile))
        d_max = float(np.percentile(raw_depth, self.high_percentile))
        if d_max - d_min < 1e-6:
            return np.zeros_like(raw_depth, dtype=np.float32)
        normalized = (raw_depth - d_min) / (d_max - d_min)
        return np.clip(normalized, 0.0, 1.0).astype(
            np.float32, copy=False
        )