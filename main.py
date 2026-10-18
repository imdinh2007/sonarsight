"""SonarSight pipeline orchestrator.

Pipeline:
    frame -> MiDaS depth -> zone extraction -> object amplification
          -> arbiter -> temporal persistence -> binaural audio synthesis

Two depth modes:
    relative  (default, no calibration): zone values are per-frame
              min-max-normalized [0,1] depths.
    metric    (after --calibrate, or when calibration.json exists): raw
              MiDaS output is converted to approximate metres, then mapped to
              a [0,1] hazard level (1 = within --near, 0 = beyond --far).
In both modes all arbiter thresholds are hazard levels; in metric mode they
correspond to fixed distances, which are logged at startup.
"""

from __future__ import annotations

import argparse
import logging
import threading
import time
from typing import List, Optional, Tuple, Union

import cv2
import numpy as np
import requests

from audio_mapper import (
    HazardArbiter,
    HazardArbiterConfig,
    SpatialAudioSynthesizer,
    TemporalPersistence,
)
from calibration import (
    DepthCalibration,
    anchor_box,
    capture_anchor,
    fit_from_anchors,
    hazard_to_metres,
    metres_to_hazard,
)
from depth_engine import DepthEstimator
from object_detector import AsyncObjectDetector, Detection, ObjectDetector

logger = logging.getLogger("sonarsight")

ZONE_NAMES: Tuple[str, str, str] = ("LEFT", "CENTER", "RIGHT")
ZONE_COLORS: Tuple[Tuple[int, int, int], ...] = (
    (255, 128, 0),
    (0, 255, 0),
    (0, 128, 255),
)
ROI_BOTTOM_FRAC = 0.5
ZONE_PERCENTILE = 90.0


# ---------------------------------------------------------------------------
# MJPEG reader
# ---------------------------------------------------------------------------


class MJPEGStreamReader:
    """Robust HTTP MJPEG reader bypassing OpenCV's FFmpeg parser."""

    def __init__(self, url: str, timeout: float = 5.0) -> None:
        self.url = url
        self._frame: Optional[np.ndarray] = None
        self._lock = threading.Lock()
        self._running = True
        self._timeout = timeout
        self._thread = threading.Thread(target=self._update, daemon=True)
        self._thread.start()

    def _update(self) -> None:
        try:
            with requests.get(
                self.url, stream=True, timeout=self._timeout
            ) as r:
                if r.status_code != 200:
                    logger.error("MJPEG HTTP %d", r.status_code)
                    return
                buffer = b""
                for chunk in r.iter_content(chunk_size=4096):
                    if not self._running:
                        break
                    buffer += chunk
                    while True:
                        start = buffer.find(b"\xff\xd8")
                        end = (
                            buffer.find(b"\xff\xd9", start + 2)
                            if start >= 0
                            else -1
                        )
                        if start < 0 or end < 0:
                            break
                        jpg = buffer[start : end + 2]
                        buffer = buffer[end + 2 :]
                        frame = cv2.imdecode(
                            np.frombuffer(jpg, dtype=np.uint8),
                            cv2.IMREAD_COLOR,
                        )
                        if frame is not None:
                            with self._lock:
                                self._frame = frame
                    if len(buffer) > 2_000_000:
                        buffer = buffer[-4096:]
        except Exception as exc:
            logger.warning("MJPEG stream ended: %s", exc)

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        with self._lock:
            if self._frame is None:
                return False, None
            return True, self._frame.copy()

    def release(self) -> None:
        self._running = False

    def isOpened(self) -> bool:  # noqa: N802
        return self._running


# ---------------------------------------------------------------------------
# Zone extraction
# ---------------------------------------------------------------------------


def extract_upper_zones(
    depth: np.ndarray,
    percentile: float = ZONE_PERCENTILE,
    roi_bottom_frac: float = ROI_BOTTOM_FRAC,
) -> Tuple[float, float, float]:
    h, w = depth.shape[:2]
    y_end = max(1, int(h * roi_bottom_frac))
    edges = np.linspace(0, w, 4).astype(int)
    levels: List[float] = []
    for i in range(3):
        region = depth[:y_end, edges[i] : edges[i + 1]]
        levels.append(float(np.percentile(region, percentile)))
    return (levels[0], levels[1], levels[2])


# ---------------------------------------------------------------------------
# Object-aware amplification
# ---------------------------------------------------------------------------


def amplify_with_detections(
    raw_levels: Tuple[float, float, float],
    depth_map: np.ndarray,
    detections: List[Detection],
    frame_w: int,
    frame_h: int,
    roi_bottom_frac: float = ROI_BOTTOM_FRAC,
) -> Tuple[Tuple[float, float, float], List[bool]]:
    """Boost zone values where priority-class objects overlap the ROI."""
    amplified: List[float] = list(raw_levels)
    boosted: List[bool] = [False, False, False]
    if not detections:
        return (amplified[0], amplified[1], amplified[2]), boosted

    roi_y_end = max(1, int(frame_h * roi_bottom_frac))
    zone_edges = np.linspace(0, frame_w, 4).astype(int)

    for det in detections:
        x0, y0, x1, y1 = det.box
        if y0 >= roi_y_end:
            continue
        y1 = min(y1, roi_y_end)
        if y1 - y0 < 8:
            continue

        for z in range(3):
            zx0, zx1 = int(zone_edges[z]), int(zone_edges[z + 1])
            ox0, ox1 = max(x0, zx0), min(x1, zx1)
            if ox1 - ox0 < 10:
                continue
            patch = depth_map[y0:y1, ox0:ox1]
            if patch.size == 0:
                continue
            local_depth = float(np.percentile(patch, 75))
            if local_depth < 0.25:
                continue
            amplified[z] = max(
                amplified[z], min(1.0, local_depth * det.priority)
            )
            boosted[z] = True

    return (amplified[0], amplified[1], amplified[2]), boosted


# ---------------------------------------------------------------------------
# HUD
# ---------------------------------------------------------------------------


def draw_detections(
    frame: np.ndarray, detections: List[Detection]
) -> None:
    for det in detections:
        x0, y0, x1, y1 = det.box
        color = (0, 255, 255) if det.priority >= 1.8 else (0, 200, 200)
        cv2.rectangle(frame, (x0, y0), (x1, y1), color, 1)
        label = f"{det.class_name} {det.confidence:.2f} x{det.priority:.1f}"
        cv2.putText(
            frame,
            label,
            (x0, max(14, y0 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            color,
            1,
            cv2.LINE_AA,
        )


def draw_hazard_zones(
    frame: np.ndarray,
    raw_levels: Tuple[float, float, float],
    final_levels: Tuple[float, float, float],
    path_clear: bool,
    boosted_mask: Optional[List[bool]] = None,
    roi_bottom_frac: float = ROI_BOTTOM_FRAC,
    zone_metres: Optional[Tuple[float, float, float]] = None,
    mode_label: str = "RELATIVE",
) -> None:
    h, w = frame.shape[:2]
    y_end = int(h * roi_bottom_frac)
    edges = np.linspace(0, w, 4).astype(int)
    for i, (name, color) in enumerate(zip(ZONE_NAMES, ZONE_COLORS)):
        x0, x1 = int(edges[i]), int(edges[i + 1])
        raw, final = raw_levels[i], final_levels[i]
        border = color if final > 0.01 else (90, 90, 90)
        cv2.rectangle(frame, (x0, 0), (x1, y_end), border, 2)
        cv2.putText(
            frame,
            f"{name}: {raw:.2f} -> {final:.2f}",
            (x0 + 8, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            border,
            2,
            cv2.LINE_AA,
        )
        if zone_metres is not None:
            # Nearest-surface distance estimate, for checking against a tape.
            cv2.putText(
                frame,
                f"~{zone_metres[i]:.1f} m",
                (x0 + 8, y_end - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                border,
                2,
                cv2.LINE_AA,
            )
        if boosted_mask and boosted_mask[i]:
            cv2.putText(
                frame,
                "+OBJ",
                (x0 + 8, 46),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )
    cv2.putText(
        frame,
        mode_label,
        (w - 220, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.line(frame, (0, y_end), (w, y_end), (200, 200, 200), 1)
    banner = "PATH: CLEAR" if path_clear else "PATH: BLOCKED"
    banner_color = (0, 200, 0) if path_clear else (0, 0, 255)
    cv2.putText(
        frame,
        banner,
        (w - 220, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        banner_color,
        2,
        cv2.LINE_AA,
    )


def draw_fps(frame: np.ndarray, fps: float) -> None:
    text = f"FPS: {fps:5.1f}"
    cv2.rectangle(
        frame,
        (0, frame.shape[0] - 30),
        (170, frame.shape[0]),
        (0, 0, 0),
        -1,
    )
    cv2.putText(
        frame,
        text,
        (8, frame.shape[0] - 9),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


# ---------------------------------------------------------------------------
# Metric calibration
# ---------------------------------------------------------------------------

CALIB_WINDOW = "SonarSight - Calibration"
CALIB_SPREAD_WARN = 0.10


def parse_distances(text: str) -> List[float]:
    """'1.0' or '1.0,3.0' -> list of one or two positive distances in metres."""
    try:
        vals = [float(t) for t in text.split(",") if t.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError(f"bad distance list: {text!r}")
    if not 1 <= len(vals) <= 2 or any(v <= 0 for v in vals):
        raise argparse.ArgumentTypeError(
            "give one or two positive distances in metres, e.g. 2.0 or 1.0,3.0"
        )
    return vals


def run_calibration(
    cap: Union[cv2.VideoCapture, MJPEGStreamReader],
    estimator: DepthEstimator,
    distances: List[float],
    mirror: bool,
    path: str,
) -> Optional[DepthCalibration]:
    """Guided calibration: aim the yellow box at a flat, textured surface at
    each known distance and press SPACE. ESC cancels. Saves to `path`."""

    def read_frame() -> Optional[np.ndarray]:
        ok, f = cap.read()
        return f if ok and f is not None else None

    anchors: List[Tuple[float, float]] = []
    try:
        for dist in distances:
            logger.info(
                "Calibration: aim the box at a flat surface %.2f m away, "
                "then press SPACE (ESC cancels).",
                dist,
            )
            while True:
                key = cv2.waitKey(1) & 0xFF
                if key == 27:
                    logger.info("Calibration cancelled.")
                    return None
                frame = read_frame()
                if frame is None:
                    time.sleep(0.02)
                    continue
                if mirror:
                    frame = cv2.flip(frame, 1)
                view = frame.copy()
                y0, y1, x0, x1 = anchor_box(*view.shape[:2])
                cv2.rectangle(view, (x0, y0), (x1, y1), (0, 255, 255), 2)
                cv2.putText(
                    view,
                    f"Aim box at flat surface {dist:.2f} m away. "
                    "SPACE=capture ESC=cancel",
                    (8, 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow(CALIB_WINDOW, view)
                if key == 32:
                    break

            try:
                raw, spread = capture_anchor(
                    read_frame, estimator, mirror=mirror
                )
            except RuntimeError as exc:
                logger.error("Calibration failed: %s", exc)
                return None
            if spread > CALIB_SPREAD_WARN:
                logger.warning(
                    "Reading at %.2f m was unstable (spread %.0f%%). Hold the "
                    "camera still and aim at a textured, non-reflective "
                    "surface; consider recalibrating.",
                    dist,
                    spread * 100,
                )
            logger.info(
                "Anchor %.2f m -> raw %.2f (spread %.1f%%)",
                dist,
                raw,
                spread * 100,
            )
            anchors.append((dist, raw))

        try:
            calib = fit_from_anchors(anchors)
        except ValueError as exc:
            logger.error("Calibration failed: %s", exc)
            return None
        calib.save(path)
        logger.info(
            "Calibration saved to %s (%d-point, scale=%.2f, shift=%.2f).",
            path,
            calib.n_points,
            calib.scale,
            calib.shift,
        )
        return calib
    finally:
        cv2.destroyWindow(CALIB_WINDOW)


def load_calibration(path: str) -> Optional[DepthCalibration]:
    try:
        calib = DepthCalibration.load(path)
    except ValueError as exc:
        logger.warning("%s; running in relative mode.", exc)
        return None
    if calib is not None:
        logger.info(
            "Loaded %d-point calibration from %s.", calib.n_points, path
        )
    return calib


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--source", default="0")
    p.add_argument("--mirror", action="store_true")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument(
        "--no-objects",
        action="store_true",
        help="Disable object-aware hazard prioritization",
    )
    p.add_argument(
        "--detect-every",
        type=int,
        default=3,
        help="Run object detector every N frames (default 3)",
    )
    p.add_argument(
        "--calibrate",
        type=parse_distances,
        metavar="D1[,D2]",
        help="Run guided metric calibration at startup using one or two "
        "known distances in metres (e.g. 2.0 or 1.0,3.0; two is more "
        "accurate), then save to --calib-file",
    )
    p.add_argument(
        "--calib-file",
        default="calibration.json",
        help="Calibration file to load/save (default calibration.json)",
    )
    p.add_argument(
        "--no-metric",
        action="store_true",
        help="Ignore any calibration and use relative depth",
    )
    p.add_argument(
        "--near",
        type=float,
        default=0.5,
        help="Metric mode: distance (m) at or inside which hazard = 1.0",
    )
    p.add_argument(
        "--far",
        type=float,
        default=4.0,
        help="Metric mode: distance (m) at or beyond which hazard = 0.0",
    )
    args = p.parse_args()
    if not 0.0 < args.near < args.far:
        p.error("--near must be positive and smaller than --far")
    return args


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args()
    source: Union[int, str] = (
        int(args.source) if args.source.isdigit() else args.source
    )

    cap: Union[cv2.VideoCapture, MJPEGStreamReader]
    if isinstance(source, str) and source.startswith(
        ("http://", "https://")
    ):
        logger.info("MJPEG: %s", source)
        cap = MJPEGStreamReader(source)
    else:
        cap = cv2.VideoCapture(source)
        if isinstance(source, int):
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        if not cap.isOpened():
            raise SystemExit(f"Could not open {source!r}")

    estimator = DepthEstimator()
    synth = SpatialAudioSynthesizer()
    arbiter = HazardArbiter(HazardArbiterConfig())
    persistence = TemporalPersistence()

    calibration: Optional[DepthCalibration] = None
    if not args.no_metric:
        if args.calibrate:
            calibration = run_calibration(
                cap, estimator, args.calibrate, args.mirror, args.calib_file
            )
            if calibration is None:
                logger.warning(
                    "Calibration unavailable; running in relative mode."
                )
        else:
            calibration = load_calibration(args.calib_file)
    if calibration is not None:
        cfg = arbiter.config
        logger.info(
            "Metric mode: hazard 1.0 within %.1f m, 0.0 beyond %.1f m. "
            "Path counts as clear beyond ~%.1f m; side warnings inside "
            "~%.1f m.",
            args.near,
            args.far,
            hazard_to_metres(cfg.path_clear_threshold, args.near, args.far),
            hazard_to_metres(
                cfg.side_critical_threshold, args.near, args.far
            ),
        )
    mode_label = (
        f"METRIC ({calibration.n_points}-pt)"
        if calibration is not None
        else "RELATIVE"
    )

    detector: Optional[AsyncObjectDetector] = None
    if not args.no_objects:
        try:
            detector = AsyncObjectDetector(ObjectDetector())
        except Exception as exc:
            logger.warning(
                "Object detector unavailable, depth-only: %s", exc
            )

    audio_ok = True
    try:
        synth.start()
    except Exception as exc:
        logger.warning("Audio unavailable, visual-only: %s", exc)
        audio_ok = False

    logger.info("Running. Press 'q' to quit.")
    fps_ema: Optional[float] = None
    last_time = time.perf_counter()
    last_debug_log = 0.0
    frame_idx = 0
    last_detections: List[Detection] = []

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                if isinstance(cap, MJPEGStreamReader):
                    time.sleep(0.02)
                    continue
                logger.info("End of stream.")
                break

            if args.mirror:
                frame = cv2.flip(frame, 1)

            frame_idx += 1
            depth_map = estimator.estimate_depth(frame)
            if (
                calibration is not None
                and estimator.last_raw_smoothed is not None
            ):
                hazard_map = metres_to_hazard(
                    calibration.to_metres(estimator.last_raw_smoothed),
                    args.near,
                    args.far,
                )
            else:
                hazard_map = depth_map
            raw_levels = extract_upper_zones(hazard_map)
            zone_metres = (
                tuple(
                    hazard_to_metres(lv, args.near, args.far)
                    for lv in raw_levels
                )
                if calibration is not None
                else None
            )

            if detector is not None:
                # Non-blocking: queue a frame every N, read newest result.
                if frame_idx % max(1, args.detect_every) == 0:
                    detector.submit(frame)
                last_detections = detector.get()

            amplified_levels, boosted_mask = amplify_with_detections(
                raw_levels,
                hazard_map,
                last_detections,
                frame.shape[1],
                frame.shape[0],
            )
            # Object-backed zones bypass the path-clear side gate.
            gated_levels = arbiter.arbitrate(
                *amplified_levels, bypass=boosted_mask
            )
            final_levels = persistence.apply(gated_levels)
            synth.update_hazard_levels(*final_levels)

            now = time.perf_counter()
            if now - last_debug_log > 1.0:
                logger.debug(
                    "raw=%s amp=%s gated=%s final=%s "
                    "path_clear=%s scene=%.2f",
                    raw_levels,
                    amplified_levels,
                    gated_levels,
                    final_levels,
                    arbiter.path_clear,
                    estimator.last_scene_structure,
                )
                last_debug_log = now

            dt = now - last_time
            last_time = now
            if dt > 0:
                instant_fps = 1.0 / dt
                fps_ema = (
                    instant_fps
                    if fps_ema is None
                    else 0.9 * fps_ema + 0.1 * instant_fps
                )

            annotated = frame.copy()
            draw_detections(annotated, last_detections)
            draw_hazard_zones(
                annotated,
                raw_levels,
                final_levels,
                arbiter.path_clear,
                boosted_mask,
                zone_metres=zone_metres,
                mode_label=mode_label,
            )
            draw_fps(annotated, fps_ema or 0.0)

            depth_u8 = np.clip(
                depth_map * 255.0, 0, 255
            ).astype(np.uint8)
            depth_vis = cv2.applyColorMap(
                depth_u8, cv2.COLORMAP_MAGMA
            )
            cv2.putText(
                depth_vis,
                "Depth (bright = near)",
                (8, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

            cv2.imshow("SonarSight - Camera", annotated)
            cv2.imshow("SonarSight - Depth", depth_vis)

            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                logger.info("Quit.")
                break

    except KeyboardInterrupt:
        logger.info("Interrupted.")
    finally:
        if detector is not None:
            detector.stop()
        synth.stop()
        cap.release()
        cv2.destroyAllWindows()
        logger.info("Shutdown. audio_active=%s", audio_ok)


if __name__ == "__main__":
    main()