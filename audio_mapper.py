"""Binaural audio synthesis + hazard arbitration for SonarSight."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np
import sounddevice as sd

logger = logging.getLogger(__name__)
_TWO_PI = 2.0 * np.pi


# ---------------------------------------------------------------------------
# Arbiter
# ---------------------------------------------------------------------------


@dataclass
class HazardArbiterConfig:
    path_clear_threshold: float = 0.45
    hysteresis: float = 0.05
    side_critical_threshold: float = 0.80
    side_attenuation: float = 0.70


class HazardArbiter:
    """Walking-corridor model: gates zone warnings based on center-path state."""

    def __init__(self, config: Optional[HazardArbiterConfig] = None) -> None:
        self.config = config or HazardArbiterConfig()
        self._path_clear: Optional[bool] = None

    @property
    def path_clear(self) -> bool:
        return bool(self._path_clear)

    def arbitrate(
        self,
        left: float,
        center: float,
        right: float,
        bypass: Optional[Sequence[bool]] = None,
    ) -> Tuple[float, float, float]:
        """Gate zone levels by corridor state.

        bypass is an optional (left, center, right) mask of zones backed by a
        confirmed priority-class detection (person, vehicle, ...). Those zones
        skip the path-clear gate, because the gate exists to suppress
        depth-only false alarms from walls and furniture, which a detected
        object is not. Path-clear/blocked state is still computed from the
        (already amplified) center value, with hysteresis.
        """
        cfg = self.config
        if self._path_clear is None:
            self._path_clear = center < cfg.path_clear_threshold
        elif center > cfg.path_clear_threshold + cfg.hysteresis:
            self._path_clear = False
        elif center < cfg.path_clear_threshold - cfg.hysteresis:
            self._path_clear = True

        if not self._path_clear:
            return left, center, right

        b = tuple(bypass) if bypass is not None else (False, False, False)
        return (
            left if b[0] else self._gate_side(left),
            center if b[1] else 0.0,
            right if b[2] else self._gate_side(right),
        )

    def _gate_side(self, side_val: float) -> float:
        cfg = self.config
        if side_val <= cfg.side_critical_threshold:
            return 0.0
        excess = (side_val - cfg.side_critical_threshold) / (
            1.0 - cfg.side_critical_threshold
        )
        return excess * cfg.side_attenuation


# ---------------------------------------------------------------------------
# Temporal persistence
# ---------------------------------------------------------------------------


class TemporalPersistence:
    """Smooths dropouts and rewards sustained hazards.

    - A hazard stays reported for ~decay_ms after its level drops.
    - A hazard sustained above sustain_threshold for boost_after_ms gets a
      one-shot multiplier that sticks until it clears.
    Operates on gated hazard levels (post-arbiter).
    """

    def __init__(
        self,
        decay_ms: float = 250.0,
        sustain_threshold: float = 0.50,
        boost_after_ms: float = 500.0,
        boost_factor: float = 1.15,
    ) -> None:
        if decay_ms <= 0 or boost_after_ms < 0:
            raise ValueError("Invalid persistence timings")
        if boost_factor < 1.0:
            raise ValueError("boost_factor must be >= 1.0")
        self.decay_ms = float(decay_ms)
        self.sustain_threshold = float(sustain_threshold)
        self.boost_after_ms = float(boost_after_ms)
        self.boost_factor = float(boost_factor)

        self._values = np.zeros(3, dtype=np.float64)
        self._high_since: list[Optional[float]] = [None, None, None]
        self._boost_applied = [False, False, False]
        self._last_t: Optional[float] = None

    def apply(
        self,
        levels: Tuple[float, float, float],
        now_ms: Optional[float] = None,
    ) -> Tuple[float, float, float]:
        now = (
            time.monotonic() * 1000.0
            if now_ms is None
            else float(now_ms)
        )
        dt = (
            0.0
            if self._last_t is None
            else max(0.0, now - self._last_t)
        )
        self._last_t = now

        decay = float(np.exp(-dt / max(1e-3, self.decay_ms)))
        out: list[float] = []
        for z in range(3):
            base = max(float(levels[z]), self._values[z] * decay)
            # Store the unboosted level so the boost never compounds.
            self._values[z] = base

            if base >= self.sustain_threshold:
                if self._high_since[z] is None:
                    self._high_since[z] = now
                    self._boost_applied[z] = False
                elif now - self._high_since[z] >= self.boost_after_ms:
                    self._boost_applied[z] = True
            else:
                self._high_since[z] = None
                self._boost_applied[z] = False

            level = (
                base * self.boost_factor if self._boost_applied[z] else base
            )
            out.append(min(1.0, level))

        return (out[0], out[1], out[2])


# ---------------------------------------------------------------------------
# Audio synthesizer
# ---------------------------------------------------------------------------


class SpatialAudioSynthesizer:
    ZONE_LEFT, ZONE_CENTER, ZONE_RIGHT = 0, 1, 2

    def __init__(
        self,
        sample_rate: int = 44100,
        block_size: int = 256,
        min_freq: float = 220.0,
        max_freq: float = 880.0,
        max_amplitude: float = 0.25,
        hazard_threshold: float = 0.15,
        freq_smoothing_s: float = 0.02,
        amp_smoothing_s: float = 0.01,
    ) -> None:
        if not 0.0 <= hazard_threshold < 1.0:
            raise ValueError(
                "hazard_threshold must be in [0.0, 1.0)"
            )
        if not 0.0 < min_freq < max_freq:
            raise ValueError("Require 0 < min_freq < max_freq")

        self.sample_rate = int(sample_rate)
        self.block_size = int(block_size)
        self.min_freq = float(min_freq)
        self.max_freq = float(max_freq)
        self.max_amplitude = float(max_amplitude)
        self.hazard_threshold = float(hazard_threshold)
        self.freq_smoothing_s = float(freq_smoothing_s)
        self.amp_smoothing_s = float(amp_smoothing_s)

        self._pan = np.array(
            [
                [1.0, 0.0],
                [0.70710678, 0.70710678],
                [0.0, 1.0],
            ],
            dtype=np.float64,
        )

        self._targets = np.zeros(3, dtype=np.float64)
        self._lock = threading.Lock()
        self._freq_state = np.full(3, self.min_freq, dtype=np.float64)
        self._amp_state = np.zeros(3, dtype=np.float64)
        self._phase_state = np.zeros(3, dtype=np.float64)
        self._stream: Optional[sd.OutputStream] = None

    def update_hazard_levels(
        self, left_val: float, center_val: float, right_val: float
    ) -> None:
        values = np.clip(
            [left_val, center_val, right_val], 0.0, 1.0
        ).astype(np.float64)
        with self._lock:
            self._targets[:] = values

    def start(self) -> None:
        if self._stream is not None:
            return
        self._stream = sd.OutputStream(
            samplerate=self.sample_rate,
            blocksize=self.block_size,
            channels=2,
            dtype="float32",
            latency="low",
            callback=self._callback,
        )
        self._stream.start()
        logger.info("Audio stream started.")

    def stop(self) -> None:
        stream, self._stream = self._stream, None
        if stream is None:
            return
        try:
            stream.stop()
            stream.close()
        except Exception:
            logger.exception("Error closing audio stream")
        logger.info("Audio stream stopped.")

    @property
    def is_running(self) -> bool:
        return self._stream is not None and self._stream.active

    def __enter__(self) -> "SpatialAudioSynthesizer":
        self.start()
        return self

    def __exit__(self, *args: object) -> None:
        self.stop()

    def __del__(self) -> None:
        try:
            self.stop()
        except Exception:
            pass

    def _callback(
        self,
        outdata: np.ndarray,
        frames: int,
        time_info: object,
        status: object,
    ) -> None:
        if status:
            logger.warning("Audio status: %s", status)
        try:
            with self._lock:
                targets = self._targets.copy()
            span = max(1e-6, 1.0 - self.hazard_threshold)
            effective = np.clip(
                (targets - self.hazard_threshold) / span, 0.0, 1.0
            )
            target_freq = self.min_freq + effective * (
                self.max_freq - self.min_freq
            )
            target_amp = effective * self.max_amplitude

            n = np.arange(frames, dtype=np.float64)
            decay_freq = np.exp(
                -n / max(
                    1e-4, self.freq_smoothing_s * self.sample_rate
                )
            )
            decay_amp = np.exp(
                -n / max(
                    1e-4, self.amp_smoothing_s * self.sample_rate
                )
            )

            mixed = np.zeros((frames, 2), dtype=np.float64)
            for zone in range(3):
                freq_curve = target_freq[zone] + (
                    self._freq_state[zone] - target_freq[zone]
                ) * decay_freq
                amp_curve = target_amp[zone] + (
                    self._amp_state[zone] - target_amp[zone]
                ) * decay_amp
                phase = self._phase_state[zone] + (
                    _TWO_PI / self.sample_rate
                ) * np.cumsum(freq_curve)
                wave = amp_curve * np.sin(phase)
                mixed[:, 0] += wave * self._pan[zone, 0]
                mixed[:, 1] += wave * self._pan[zone, 1]
                self._freq_state[zone] = float(freq_curve[-1])
                self._amp_state[zone] = float(amp_curve[-1])
                self._phase_state[zone] = float(phase[-1] % _TWO_PI)

            np.clip(mixed, -1.0, 1.0, out=mixed)
            outdata[:] = mixed.astype(np.float32, copy=False)
        except Exception:
            logger.exception("Audio callback failed")
            outdata.fill(0.0)