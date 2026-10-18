"""Metric depth calibration for SonarSight.

MiDaS predicts relative *inverse* depth: for a pixel at true distance z,

    raw  ~=  a / z + b

where the scale a and shift b are unknown. This module recovers them from one
or two anchor measurements (a flat surface at a known distance) and converts
raw MiDaS output to approximate metres.

    one anchor  -> assumes b = 0 (raw is proportional to 1/z). Simple, but
                   the error grows away from the anchor distance if the true
                   shift is not zero.
    two anchors -> solves for both a and b. Use one near (~1 m) and one far
                   (~3 m) anchor; this is noticeably more accurate.

Limitations (worth stating in the report):
    * MiDaS_small is affine-invariant per frame, so a and b drift between
      frames and scenes. A fixed calibration is approximate, not metrology.
    * Calibration is tied to the camera and mounting angle used to capture it.
    * Accuracy degrades on textureless surfaces, glass and mirrors.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple, Union

import numpy as np

logger = logging.getLogger(__name__)

MAX_METRES = 20.0
_EPS = 1e-6
FORMAT_VERSION = 1


@dataclass(frozen=True)
class DepthCalibration:
    scale: float  # a in raw = a / z + b
    shift: float  # b in raw = a / z + b
    anchors: Tuple[Tuple[float, float], ...]  # (distance_m, raw_value)

    @property
    def n_points(self) -> int:
        return len(self.anchors)

    # ----- fitting ---------------------------------------------------------

    @classmethod
    def fit_single(cls, raw_value: float, distance_m: float) -> "DepthCalibration":
        if distance_m <= 0:
            raise ValueError("distance must be positive")
        if raw_value <= _EPS:
            raise ValueError(
                "raw depth at the anchor is not positive; aim the box at a "
                "textured surface and try again"
            )
        return cls(
            scale=float(raw_value * distance_m),
            shift=0.0,
            anchors=((float(distance_m), float(raw_value)),),
        )

    @classmethod
    def fit_two(
        cls,
        raw1: float,
        dist1: float,
        raw2: float,
        dist2: float,
    ) -> "DepthCalibration":
        if dist1 <= 0 or dist2 <= 0:
            raise ValueError("distances must be positive")
        if abs(dist1 - dist2) < 0.25:
            raise ValueError(
                "anchor distances must differ by at least 0.25 m "
                "(1 m and 3 m work well)"
            )
        (d_near, r_near), (d_far, r_far) = sorted(
            [(float(dist1), float(raw1)), (float(dist2), float(raw2))]
        )
        if r_near <= r_far:
            raise ValueError(
                "the nearer anchor did not read closer than the far one "
                f"(raw {r_near:.1f} at {d_near} m vs {r_far:.1f} at {d_far} m); "
                "recapture both"
            )
        scale = (r_near - r_far) / (1.0 / d_near - 1.0 / d_far)
        shift = r_near - scale / d_near
        return cls(
            scale=float(scale),
            shift=float(shift),
            anchors=((d_near, r_near), (d_far, r_far)),
        )

    # ----- conversion ------------------------------------------------------

    def to_metres(self, raw: np.ndarray) -> np.ndarray:
        """Convert raw MiDaS output to approximate metres, capped at 20 m."""
        denom = np.maximum(
            np.asarray(raw, dtype=np.float32) - np.float32(self.shift),
            np.float32(self.scale / MAX_METRES),
        )
        return (np.float32(self.scale) / denom).astype(np.float32, copy=False)

    # ----- persistence -----------------------------------------------------

    def save(self, path: Union[str, Path]) -> None:
        payload = {
            "version": FORMAT_VERSION,
            "scale": self.scale,
            "shift": self.shift,
            "anchors": [list(a) for a in self.anchors],
            "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Union[str, Path]) -> Optional["DepthCalibration"]:
        """Return the saved calibration, or None if the file does not exist.

        Raises ValueError if the file exists but is unusable.
        """
        p = Path(path)
        if not p.exists():
            return None
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            scale = float(data["scale"])
            shift = float(data["shift"])
            anchors = tuple(
                (float(d), float(r)) for d, r in data["anchors"]
            )
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"Unusable calibration file {p}: {exc}") from exc
        if not (np.isfinite(scale) and np.isfinite(shift)) or scale <= 0:
            raise ValueError(f"Unusable calibration file {p}: bad scale/shift")
        if not 1 <= len(anchors) <= 2:
            raise ValueError(f"Unusable calibration file {p}: need 1-2 anchors")
        return cls(scale=scale, shift=shift, anchors=anchors)


# ---------------------------------------------------------------------------
# Metres <-> hazard level
# ---------------------------------------------------------------------------


def _check_range(near_m: float, far_m: float) -> None:
    if not 0.0 < near_m < far_m:
        raise ValueError("Require 0 < near < far")


def metres_to_hazard(
    metres: np.ndarray, near_m: float = 0.5, far_m: float = 4.0
) -> np.ndarray:
    """Map distance to a [0, 1] hazard level (1 = at/inside near, 0 = at/beyond far).

    Linear in distance, so the existing arbiter thresholds acquire a physical
    meaning: with the defaults, path_clear_threshold 0.45 is ~2.4 m and
    side_critical_threshold 0.80 is ~1.2 m.
    """
    _check_range(near_m, far_m)
    h = (far_m - np.asarray(metres, dtype=np.float32)) / np.float32(
        far_m - near_m
    )
    return np.clip(h, 0.0, 1.0).astype(np.float32, copy=False)


def hazard_to_metres(
    level: float, near_m: float = 0.5, far_m: float = 4.0
) -> float:
    """Inverse of metres_to_hazard for a single level (for HUD and logging)."""
    _check_range(near_m, far_m)
    level = min(1.0, max(0.0, float(level)))
    return far_m - level * (far_m - near_m)


# ---------------------------------------------------------------------------
# Anchor capture (GUI-free so it can be tested)
# ---------------------------------------------------------------------------


def anchor_box(h: int, w: int, frac: float = 0.4) -> Tuple[int, int, int, int]:
    """Central box (y0, y1, x0, x1) the user aims at the reference surface."""
    bh, bw = max(1, int(h * frac)), max(1, int(w * frac))
    y0, x0 = (h - bh) // 2, (w - bw) // 2
    return y0, y0 + bh, x0, x0 + bw


def capture_anchor(
    read_frame: Callable[[], Optional[np.ndarray]],
    estimator: object,
    n_frames: int = 30,
    box_frac: float = 0.4,
    mirror: bool = False,
    sleep_s: float = 0.03,
) -> Tuple[float, float]:
    """Median raw depth inside the anchor box over n_frames frames.

    Returns (median_raw, relative_spread). relative_spread is the median
    absolute deviation divided by the median; above ~0.10 the reading was
    unstable (moving camera, textureless or reflective surface).

    `estimator` needs estimate_depth(frame) and a last_raw_depth attribute
    (DepthEstimator provides both).
    """
    samples: List[float] = []
    for _ in range(n_frames * 10):
        if len(samples) >= n_frames:
            break
        frame = read_frame()
        if frame is None:
            time.sleep(sleep_s)
            continue
        if mirror:
            frame = np.ascontiguousarray(frame[:, ::-1])
        estimator.estimate_depth(frame)  # type: ignore[attr-defined]
        raw = getattr(estimator, "last_raw_depth", None)
        if raw is None:
            continue
        y0, y1, x0, x1 = anchor_box(*raw.shape[:2], frac=box_frac)
        samples.append(float(np.median(raw[y0:y1, x0:x1])))
        time.sleep(sleep_s)

    if len(samples) < max(5, n_frames // 2):
        raise RuntimeError(
            f"Only captured {len(samples)}/{n_frames} frames for calibration"
        )
    arr = np.asarray(samples, dtype=np.float64)
    med = float(np.median(arr))
    spread = float(np.median(np.abs(arr - med)) / max(abs(med), _EPS))
    return med, spread


def fit_from_anchors(
    anchors: Sequence[Tuple[float, float]],
) -> DepthCalibration:
    """anchors: sequence of (distance_m, raw_value), length 1 or 2."""
    if len(anchors) == 1:
        d, r = anchors[0]
        return DepthCalibration.fit_single(r, d)
    if len(anchors) == 2:
        (d1, r1), (d2, r2) = anchors
        return DepthCalibration.fit_two(r1, d1, r2, d2)
    raise ValueError("Provide one or two anchors")