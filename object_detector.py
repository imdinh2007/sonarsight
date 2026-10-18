"""Lightweight object detection for hazard prioritization (SSDLite-MobileNetV3)."""

from __future__ import annotations

import logging
import os
import ssl
import threading
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import certifi

# SSL fix — must precede torch / torchvision imports.
os.environ.setdefault("SSL_CERT_FILE", certifi.where())
os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())
ssl._create_default_https_context = lambda: ssl.create_default_context(
    cafile=certifi.where()
)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torchvision.models.detection import (  # noqa: E402
    SSDLite320_MobileNet_V3_Large_Weights,
    ssdlite320_mobilenet_v3_large,
)

logger = logging.getLogger(__name__)

# COCO class id -> priority multiplier. Tuned for a walking blind user.
# High tier (2.0x): moving people / vehicles.
# Mid tier (1.4-1.8x): path-adjacent objects.
PRIORITY_CLASSES: dict[int, float] = {
    1: 2.0,   # person
    2: 1.8,   # bicycle
    3: 2.0,   # car
    4: 2.0,   # motorcycle
    6: 2.0,   # bus
    7: 2.0,   # train
    8: 2.0,   # truck
    10: 1.5,  # traffic light
    11: 1.5,  # fire hydrant
    13: 1.5,  # stop sign
    15: 1.4,  # bench
    18: 1.4,  # dog
    62: 1.4,  # chair
    63: 1.5,  # couch
    67: 1.4,  # dining table
}


@dataclass
class Detection:
    class_id: int
    class_name: str
    confidence: float
    box: Tuple[int, int, int, int]  # x0, y0, x1, y1 in input-frame pixels
    priority: float


class ObjectDetector:
    def __init__(
        self,
        device: Optional[str] = None,
        score_threshold: float = 0.35,
        min_priority: float = 1.0,
    ) -> None:
        self.device = self._resolve_device(device)
        weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
        self.categories = weights.meta["categories"]
        self.model = (
            ssdlite320_mobilenet_v3_large(weights=weights)
            .to(self.device)
            .eval()
        )
        self.score_threshold = float(score_threshold)
        self.min_priority = float(min_priority)
        logger.info("ObjectDetector ready on %s", self.device)

    def detect(self, frame: np.ndarray) -> List[Detection]:
        if frame is None or frame.size == 0:
            return []
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        tensor = (
            torch.from_numpy(rgb)
            .permute(2, 0, 1)
            .float()
            .div(255.0)
            .to(self.device)
        )
        with torch.inference_mode():
            out = self.model([tensor])[0]

        dets: List[Detection] = []
        for box, label, score in zip(
            out["boxes"], out["labels"], out["scores"]
        ):
            conf = float(score)
            if conf < self.score_threshold:
                continue
            cid = int(label)
            prio = PRIORITY_CLASSES.get(cid, 0.0)
            if prio < self.min_priority:
                continue
            x0, y0, x1, y1 = (int(v) for v in box.tolist())
            x0 = max(0, min(x0, w - 1))
            x1 = max(x0 + 1, min(x1, w))
            y0 = max(0, min(y0, h - 1))
            y1 = max(y0 + 1, min(y1, h))
            dets.append(
                Detection(
                    class_id=cid,
                    class_name=self.categories[cid],
                    confidence=conf,
                    box=(x0, y0, x1, y1),
                    priority=prio,
                )
            )
        return dets

    @staticmethod
    def _resolve_device(device: Optional[str]) -> torch.device:
        if device is not None:
            return torch.device(device)
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")


class AsyncObjectDetector:
    """Runs a detector on a background thread so inference never stalls the
    main loop.

    The main loop calls submit(frame) every N frames (non-blocking; if the
    worker is still busy, the new frame replaces any frame still waiting) and
    get() every frame to fetch the newest finished result.

    Results come from a slightly older frame than the one being displayed;
    at ~100-200 ms detector latency that is acceptable for coarse zone boosts.
    Detections older than max_age_s are dropped so a stale person box cannot
    keep boosting a zone after the detector has stalled or crashed.
    """

    def __init__(self, detector: ObjectDetector, max_age_s: float = 1.0) -> None:
        self._detector = detector
        self._max_age_s = float(max_age_s)
        self._cond = threading.Condition()
        self._pending: Optional[np.ndarray] = None
        self._result: List[Detection] = []
        self._result_t: float = 0.0
        self._running = True
        self._thread = threading.Thread(
            target=self._worker, name="object-detector", daemon=True
        )
        self._thread.start()

    def submit(self, frame: np.ndarray) -> None:
        """Queue a frame for detection. Never blocks on inference."""
        with self._cond:
            self._pending = frame.copy()
            self._cond.notify()

    def get(self) -> List[Detection]:
        """Return the latest detections, or [] if they are stale."""
        with self._cond:
            if (
                self._result
                and time.monotonic() - self._result_t > self._max_age_s
            ):
                self._result = []
            return list(self._result)

    def stop(self) -> None:
        with self._cond:
            self._running = False
            self._cond.notify_all()
        self._thread.join(timeout=2.0)

    def _worker(self) -> None:
        while True:
            with self._cond:
                while self._running and self._pending is None:
                    self._cond.wait()
                if not self._running:
                    return
                frame, self._pending = self._pending, None
            try:
                dets = self._detector.detect(frame)
            except Exception as exc:
                logger.debug("Detector failed: %s", exc)
                dets = []
            with self._cond:
                self._result = dets
                self._result_t = time.monotonic()