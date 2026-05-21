#!/usr/bin/env python3
"""
ClipAI Reframer — Universal 16:9 → 9:16 Video Reframing Engine

Five-stage pipeline:
  1. PERCEIVE  — Extract faces, scenes, motion signals
  2. CLASSIFY  — Route each scene to the best strategy
  3. DECIDE    — Generate keyframed crop positions (RenderPlan)
  4. SMOOTH    — Velocity clamp, deadzone, face integrity
  5. RENDER    — Export via FFmpeg pipe (guaranteed preview/export parity)

Strategies:
  S1: Single Focus Track     S2: Speaker Switch (Cut)
  S3: Dynamic Pan            S4: Split / PIP
  S5: Center Crop            S6: Artistic / Beat-Sync

Usage:
  CLI:  python clipai_reframer.py input.mp4 -o output_9x16.mp4
  GUI:  python clipai_reframer.py --gui
  Lib:  from clipai_reframer import ReframeEngine; engine = ReframeEngine("input.mp4")

Requirements:
  pip install opencv-python-headless numpy pillow
  ffmpeg on PATH
"""

import cv2
import numpy as np
import json
import subprocess
import threading
import os
import sys
import math
import argparse
import logging
import time as _time
from datetime import datetime, timedelta
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Tuple, Callable, Dict
from pathlib import Path


# ═══════════════════════════════════════════════════════════════════════════
#  LOGGING — Structured log output for every pipeline stage
# ═══════════════════════════════════════════════════════════════════════════

class ReframeLogger:
    """
    Structured logger that writes to both console and a per-session log file.
    Log files go to ./logs/ with timestamp-based names.
    """

    def __init__(self, log_dir: str = None):
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        if log_dir:
            self.log_dir = log_dir
        else:
            try:
                self.log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
            except NameError:
                self.log_dir = os.path.join(os.getcwd(), "logs")
        os.makedirs(self.log_dir, exist_ok=True)
        self.log_path = os.path.join(self.log_dir, f"reframe_{self.session_id}.log")
        self.entries: List[dict] = []
        self._timers: Dict[str, float] = {}

        # Python logger
        self.logger = logging.getLogger(f"clipai_reframer_{self.session_id}")
        self.logger.setLevel(logging.DEBUG)
        self.logger.handlers.clear()

        # File handler — full detail
        fh = logging.FileHandler(self.log_path, encoding='utf-8')
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(logging.Formatter(
            '%(asctime)s [%(levelname)-5s] %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        ))
        self.logger.addHandler(fh)

        # Console handler — info and above
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        ch.setFormatter(logging.Formatter('[%(levelname)-5s] %(message)s'))
        self.logger.addHandler(ch)

        self.logger.info(f"Session started: {self.session_id}")
        self.logger.info(f"Log file: {self.log_path}")

    def start_timer(self, name: str):
        self._timers[name] = _time.monotonic()
        self.logger.debug(f"Timer started: {name}")

    def stop_timer(self, name: str) -> float:
        if name not in self._timers:
            return 0
        elapsed = _time.monotonic() - self._timers[name]
        self.logger.info(f"Timer [{name}]: {elapsed:.2f}s")
        return elapsed

    def log_stage(self, stage: str, msg: str, **data):
        entry = {
            'timestamp': datetime.now().isoformat(),
            'stage': stage,
            'message': msg,
            **data
        }
        self.entries.append(entry)
        self.logger.info(f"[{stage}] {msg}")
        for k, v in data.items():
            self.logger.debug(f"  {k}: {v}")

    def log_error(self, stage: str, msg: str, exc: Exception = None):
        self.logger.error(f"[{stage}] {msg}")
        if exc:
            self.logger.error(f"  Exception: {exc}", exc_info=True)

    def log_metric(self, name: str, value, unit: str = ""):
        self.logger.info(f"  {name}: {value}{' ' + unit if unit else ''}")

    def get_summary(self) -> dict:
        """Return a summary dict of all timers and key metrics."""
        summary = {
            'session_id': self.session_id,
            'log_path': self.log_path,
            'timers': {},
            'entries': self.entries,
        }
        return summary

    def save_summary(self, path: str = None):
        """Save a JSON summary alongside the log file."""
        path = path or self.log_path.replace('.log', '_summary.json')
        with open(path, 'w') as f:
            json.dump(self.get_summary(), f, indent=2, default=str)
        self.logger.info(f"Summary saved: {path}")
        return path


# Global logger instance — set per session
_logger: Optional[ReframeLogger] = None

def get_logger(log_dir: str = None) -> ReframeLogger:
    global _logger
    if _logger is None:
        _logger = ReframeLogger(log_dir)
    return _logger

def reset_logger(log_dir: str = None) -> ReframeLogger:
    global _logger
    _logger = ReframeLogger(log_dir)
    return _logger


# ═══════════════════════════════════════════════════════════════════════════
#  RENDERPLAN IR — The single source of truth consumed by preview + export
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class RenderPlan:
    version: str = "2.0"
    source_width: int = 1920
    source_height: int = 1080
    target_width: int = 1080
    target_height: int = 1920
    fps: float = 30.0
    duration_ms: int = 0
    crop_w: int = 608
    crop_h: int = 1080
    crop_y: int = 0
    keyframes: List[dict] = field(default_factory=list)
    scenes: List[dict] = field(default_factory=list)
    strategy_log: List[dict] = field(default_factory=list)

    def save(self, path: str):
        with open(path, 'w') as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, path: str) -> 'RenderPlan':
        with open(path) as f:
            d = json.load(f)
        p = cls()
        for k, v in d.items():
            if hasattr(p, k):
                setattr(p, k, v)
        return p

    @property
    def max_x(self) -> int:
        return max(0, self.source_width - self.crop_w)


# ═══════════════════════════════════════════════════════════════════════════
#  INTERPOLATION — The shared contract. Both preview and export call this.
# ═══════════════════════════════════════════════════════════════════════════

def interpolate_x(keyframes: List[dict], time_ms: float) -> int:
    """
    Canonical crop-x resolver. Returns integer pixel position.
    BOTH the preview canvas AND the FFmpeg export pipe call this function.
    """
    if not keyframes:
        return 0

    n = len(keyframes)
    # Before first keyframe
    if time_ms <= keyframes[0]['time_ms']:
        return keyframes[0]['x']
    # After last keyframe
    if time_ms >= keyframes[-1]['time_ms']:
        return keyframes[-1]['x']

    # Find bracketing keyframes
    prev_idx = 0
    for i in range(n):
        if keyframes[i]['time_ms'] <= time_ms:
            prev_idx = i

    prev_kf = keyframes[prev_idx]
    next_idx = prev_idx + 1
    if next_idx >= n:
        return prev_kf['x']
    next_kf = keyframes[next_idx]

    # CUT transition: hold prev value until exact next time
    if next_kf.get('transition', 'cut') == 'cut':
        return prev_kf['x'] if time_ms < next_kf['time_ms'] else next_kf['x']

    # Eased/linear transitions
    trans_ms = next_kf.get('transition_ms', 300)
    t_start = next_kf['time_ms'] - trans_ms
    t_end = next_kf['time_ms']

    if time_ms <= t_start:
        return prev_kf['x']
    if time_ms >= t_end:
        return next_kf['x']

    dur = t_end - t_start
    if dur <= 0:
        return next_kf['x']

    p = (time_ms - t_start) / dur

    if next_kf['transition'] == 'linear':
        eased = p
    elif next_kf['transition'] == 'ease_in_out':
        eased = 4*p*p*p if p < 0.5 else 1 - (-2*p + 2)**3 / 2
    else:
        eased = p

    return round(prev_kf['x'] + (next_kf['x'] - prev_kf['x']) * eased)


def clamp_x(x: int, max_x: int) -> int:
    return max(0, min(x, max_x))


def _face_overlaps_person(face: dict, persons: list, margin: int = 50) -> bool:
    """Check if a face center is inside any person bounding box.

    In live-action content, real human faces overlap with YOLO person
    detections. Faces on figurines, artwork, logos do NOT overlap.
    If no persons detected at this time, accept all faces (fallback).
    """
    if not persons:
        return True
    fcx = face.get('cx', 0)
    fcy = face.get('cy', 0)
    for p in persons:
        px, py = p.get('x', 0), p.get('y', 0)
        pw, ph = p.get('w', 0), p.get('h', 0)
        if (px - margin <= fcx <= px + pw + margin and
                py - margin <= fcy <= py + ph + margin):
            return True
    return False


# ═══════════════════════════════════════════════════════════════════════════
#  TACT — Temporal Coverage Ledger
# ═══════════════════════════════════════════════════════════════════════════
#
#  The coverage ledger is a millisecond-resolution record of every audio
#  frame and what is known about it. Every bin is positively labeled:
#  speech, silence, music, noise — all accounted for, never silently dropped.
#
#  Status values:
#    covered_speech  — ASR produced text with confidence > threshold
#    covered_silence — confirmed silence (VAD says no voice, ASR agrees)
#    covered_event   — non-speech audio event (music, applause, laughter, etc.)
#    low_confidence  — ASR produced text but confidence is low
#    quarantined     — hallucination detected (repetition, boilerplate, etc.)
#    uncovered       — no pass has claimed this bin yet
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class LedgerBin:
    """One bin of the Temporal Coverage Ledger."""
    status: str = 'uncovered'        # covered_speech | covered_silence | covered_event |
                                     # low_confidence | quarantined | uncovered
    text: Optional[str] = None       # word content (speech), event tag (event), None (silence)
    source: str = ''                 # 'whisper_primary' | 'gap_fill' | 'event_classifier'
    confidence: float = 0.0          # 0.0 – 1.0, from ASR model
    speaker_id: Optional[str] = None # from diarization: "SPEAKER_00", etc.
    event_type: Optional[str] = None # 'music' | 'applause' | 'laughter' | 'silence' |
                                     # 'noise' | 'crowd' | None


@dataclass
class CoverageLedger:
    """Millisecond-resolution temporal coverage for audio intelligence.

    The ledger ensures every second of audio is accounted for — speech,
    silence, music, noise — rather than silently dropped. It is the
    reframer's primary audio intelligence signal, driving speaker lock
    confidence, event-aware strategy selection, and hallucination gating.
    """
    bins: Dict[int, LedgerBin] = field(default_factory=dict)  # time_ms → bin
    bin_width_ms: int = 20
    duration_ms: int = 0

    @property
    def coverage_ratio(self) -> float:
        """Fraction of bins that are NOT uncovered (0.0–1.0)."""
        if not self.bins:
            return 0.0
        covered = sum(1 for b in self.bins.values() if b.status != 'uncovered')
        return covered / len(self.bins)

    def query_status(self, start_ms: int, end_ms: int,
                     statuses: set) -> List[Tuple[int, int]]:
        """Return contiguous intervals matching any of the given statuses."""
        intervals = []
        interval_start = None
        for t in range(start_ms, end_ms, self.bin_width_ms):
            b = self.bins.get(t)
            if b and b.status in statuses:
                if interval_start is None:
                    interval_start = t
            else:
                if interval_start is not None:
                    intervals.append((interval_start, t))
                    interval_start = None
        if interval_start is not None:
            intervals.append((interval_start, end_ms))
        return intervals

    def coverage_report(self) -> dict:
        """Compute per-status histogram and overall coverage."""
        counts = {}
        for b in self.bins.values():
            counts[b.status] = counts.get(b.status, 0) + 1
        total = max(1, len(self.bins))
        return {
            'total_bins': total,
            'coverage_ratio': self.coverage_ratio,
            'status_pct': {k: round(v / total * 100, 1) for k, v in counts.items()},
        }


# ═══════════════════════════════════════════════════════════════════════════
#  STAGE 1 — PERCEIVE  (signal extraction at sample_fps)
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class PerceptionResult:
    """All signals extracted from a video, consumed by the planner."""
    src_w: int = 0
    src_h: int = 0
    fps: float = 30.0
    duration_ms: int = 0
    total_frames: int = 0

    # time_ms → list of face bboxes [{x,y,w,h,cx,cy}]
    face_timeline: Dict[int, list] = field(default_factory=dict)

    # Scene cut timestamps
    scene_cuts: List[int] = field(default_factory=list)

    # time_ms → motion magnitude (0-inf, typically 0-20)
    motion_timeline: Dict[int, float] = field(default_factory=dict)

    # time_ms → motion hotspot {cx, cy, intensity} for faceless content
    # This is where the most movement is happening in the frame
    motion_hotspot: Dict[int, dict] = field(default_factory=dict)

    # Speaker diarization: time_ms → speaker_id (from audio analysis)
    # Maps each moment to which speaker is active (e.g. "SPEAKER_00", "SPEAKER_01")
    speaker_timeline: Dict[int, str] = field(default_factory=dict)

    # Track-to-speaker mapping: track_id → speaker_id
    # Links face tracks to audio speakers via spatial/temporal correlation
    track_speaker_map: Dict[int, str] = field(default_factory=dict)

    # Speech activity: time_ms → bool (True = someone is speaking)
    # From Whisper transcription timestamps — more accurate than motion heuristics
    speech_active: Dict[int, bool] = field(default_factory=dict)

    # Transcription segments: [{start_sec, end_sec, text}]
    # Full transcript with timestamps, used for subtitle generation and context
    transcript_segments: List[dict] = field(default_factory=list)

    # Detected language (from Whisper auto-detect)
    detected_language: str = ""

    # Per-100ms audio RMS energy (from WAV extraction)
    # Used for audio-visual correlation to identify speakers without pyannote
    audio_rms: Dict[int, float] = field(default_factory=dict)

    # ── TACT Coverage Ledger ──
    # Replaces speech_active for TACT-enabled runs. Provides per-bin status,
    # confidence, speaker attribution, and event type for every millisecond.
    # When None, the pipeline falls back to boolean speech_active.
    coverage_ledger: Optional[CoverageLedger] = None

    # Non-speech audio event timeline: time_ms → event_type
    # Populated by acoustic event classifier (or inferred from Whisper no_speech_prob)
    # Values: 'music', 'applause', 'laughter', 'silence', 'noise', 'crowd'
    audio_events: Dict[int, str] = field(default_factory=dict)

    # ── Universal Subject Tracking (non-face signals) ──
    # YOLO person detections: time_ms → [{x, y, w, h, cx, cy, area}]
    # For non-face content (anime, sports, gaming), YOLO persons become
    # the primary tracked subject when no face detections are available.
    person_timeline: Dict[int, list] = field(default_factory=dict)

    # Saliency hotspot: time_ms → {cx, cy, intensity}
    # Spectral residual saliency for non-face/non-person frames.
    # Identifies the most visually important region regardless of motion.
    saliency_hotspot: Dict[int, dict] = field(default_factory=dict)

    @property
    def is_live_action(self) -> bool:
        """Detect if this is live-action content with real human faces.

        Live-action content (interviews, podcasts, battles, vlogs, TV shows)
        has: high percentage of frames with faces, persistent face tracks,
        and real human features. Animated/gaming/sports content does NOT.

        When True, the planner uses aggressive face-centering behavior:
        the camera should ALWAYS have a human face centered in frame."""
        if not self.face_timeline:
            return False
        total = len(self.face_timeline)
        with_faces = sum(1 for v in self.face_timeline.values() if v)
        face_pct = with_faces / max(1, total)

        # Live-action: ≥70% of samples have faces
        # (anime/gaming typically <30%, sports <10%)
        return face_pct >= 0.70


# ═══════════════════════════════════════════════════════════════════════════
#  SIGNAL-DERIVED ADAPTIVE PARAMETERS — Universal reframing without genres
# ═══════════════════════════════════════════════════════════════════════════
#
#  Instead of classifying content into genres and applying preset rules,
#  measure continuous signal properties and derive parameters from them.
#  The same measurements naturally produce different behavior:
#    - Podcast: high face persistence, high speech, low motion
#              → large deadzone, cut on speaker change, strong anchoring
#    - Gaming: low face density, high motion, low speech
#              → tiny deadzone, follow motion hotspot, fast transitions
#    - TV drama: variable faces, medium motion, dialogue-driven
#              → medium deadzone, ease transitions, speaker-follows
#    - Sports: no faces, extreme motion, high cut rate
#              → follow action, minimal deadzone, linear tracking
#
#  No genre labels needed — parameters derive from signal measurements.
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class SceneSignals:
    """Continuous measurements of a scene's visual/audio characteristics.
    These are MEASURED from the perception data, not assumed from genre."""
    face_density: float = 0.0          # avg faces per sample (0-10+)
    face_persistence: float = 0.0      # avg fraction of scene each track is visible (0-1)
    spatial_spread: float = 0.0        # max face spread / crop_w (0-2+; >1 = can't fit both)
    motion_energy: float = 0.0         # avg frame-to-frame motion magnitude (0-inf)
    speech_density: float = 0.0        # fraction of samples with speech (0-1)
    speaker_alternation: float = 0.0   # how often the dominant mouth-mover switches (0-1)
    face_area_ratio: float = 0.0       # avg face area / frame area (0-1)
    cut_rate_per_min: float = 0.0      # source scene cuts per minute
    motion_concentration: float = 0.0  # how spatially concentrated motion is (0-1)
    dominant_track_share: float = 0.0  # fraction of scene the most-seen track is visible (0-1)

    # ── TACT-derived signals (populated when coverage ledger is available) ──
    music_density: float = 0.0         # fraction of scene with music event (0-1)
    silence_density: float = 0.0       # fraction of scene with confirmed silence (0-1)
    crowd_density: float = 0.0         # fraction with applause/crowd/laughter (0-1)
    confidence_mean: float = 1.0       # mean ASR confidence across speech bins (0-1)
    quarantine_ratio: float = 0.0      # fraction of quarantined (hallucination) bins (0-1)

    # ── Universal subject signals ──
    person_density: float = 0.0        # fraction of samples with YOLO person detections (0-1)
    saliency_strength: float = 0.0     # mean saliency hotspot intensity (0-1)


@dataclass
class AdaptiveParams:
    """Continuous parameters controlling reframe behavior.
    Derived from SceneSignals, not from genre classification."""
    deadzone_px: int = 30              # min movement to trigger crop update
    hold_ms: int = 500                 # min time to hold on a target before switching
    transition_ms: int = 200           # default transition duration
    use_cut: bool = False              # True = hard cut on target switch, False = ease
    speaker_weight: float = 0.5        # mouth/speech weight vs area/motion (0-1)
    anchor_blend: float = 0.5          # 0 = follow live face, 1 = lock to home position
    responsiveness: float = 0.5        # how quickly to react to new targets (0-1)
    motion_weight: float = 0.3         # how much to follow motion signals when no face (0-1)
    strategy_label: str = 'adaptive'   # for logging only — NOT used for behavior branching


class FaceDetector:
    """
    Tiered face detector — prioritizes ACTUAL face detectors over person detectors.

    Tier 1: OpenCV DNN ResNet-10 SSD — real face detector, high accuracy
            Auto-downloads ~5MB model on first run
    Tier 2: YOLO-assisted DNN — uses YOLO to find people, then runs DNN
            face detection within each person region (catches angled faces)
    Tier 3: Haar cascade + skin/eye validation — always available fallback

    IMPORTANT: YOLO detects PERSONS not faces. Using person bboxes as face
    bboxes produced oversized boxes covering hats/shoulders/mics. YOLO is
    now only used as a region hint for the real face detector.
    """

    def __init__(self, model_dir: str = None, confidence: float = 0.30):
        self.confidence = confidence
        self.tier = 'none'
        self._yolo_model = None
        self._dnn_net = None
        self._haar_face = None
        self._haar_eye = None
        # Spatial cache: remembered nonhuman-subject positions.
        # When YOLO detects a toy/character/robot, we cache its bbox.
        # In subsequent frames where YOLO doesn't detect it (intermittent
        # detection is normal), the cache still rejects faces at that
        # position.  Cleared on scene cuts via clear_nonhuman_cache().
        self._nonhuman_cache = []       # list of (x1, y1, x2, y2)

        if model_dir is None:
            try:
                model_dir = os.path.dirname(os.path.abspath(__file__))
            except NameError:
                model_dir = os.getcwd()
        self.model_dir = os.path.join(model_dir, "models")
        os.makedirs(self.model_dir, exist_ok=True)

        log = get_logger()

        # ── Tier 1: OpenCV YuNet face detector (330KB ONNX, built into OpenCV) ──
        self._yunet = None
        yunet_path = os.path.join(self.model_dir, "face_detection_yunet_2023mar.onnx")
        try:
            if not os.path.exists(yunet_path) or os.path.getsize(yunet_path) < 50000:
                log.log_stage('PERCEIVE', 'Downloading YuNet face model (330KB)...')
                import urllib.request
                yunet_urls = [
                    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
                    "https://raw.githubusercontent.com/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
                    "https://github.com/opencv/opencv_zoo/raw/refs/heads/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
                ]
                for url in yunet_urls:
                    try:
                        req = urllib.request.Request(url, headers={'User-Agent': 'ClipAI-Reframer/1.0'})
                        with urllib.request.urlopen(req, timeout=30) as resp:
                            data = resp.read()
                            if len(data) > 50000:
                                with open(yunet_path, 'wb') as f:
                                    f.write(data)
                                log.log_stage('PERCEIVE', f'YuNet downloaded: {len(data)//1024}KB')
                                break
                    except Exception:
                        continue

            if os.path.exists(yunet_path) and os.path.getsize(yunet_path) > 50000:
                self._yunet = cv2.FaceDetectorYN.create(yunet_path, '', (640, 360),
                                                         score_threshold=self.confidence)
                self.tier = 'yunet'
                log.log_stage('PERCEIVE', 'Face detector: YuNet (primary)')
            else:
                raise ValueError("YuNet model download failed")
        except Exception as e:
            log.log_stage('PERCEIVE', f'YuNet unavailable: {str(e)[:80]}')

        # ── Try loading YOLO-World as scene-aware subject detector ──
        # YOLO-World detects ANY object by text prompt — not just "person".
        # This handles anime characters with helmets, mecha, vehicles,
        # explosions, animals, and any other subject a human editor would
        # recognize as "the thing to keep in frame."
        _saved_cuda_visible = os.environ.get('CUDA_VISIBLE_DEVICES')
        try:
            from ultralytics import YOLO

            # Prefer YOLO-World (open-vocabulary) over yolov8n (person-only)
            world_path = os.path.join(self.model_dir, "yolov8s-worldv2.pt")
            if not os.path.exists(world_path):
                world_path = "yolov8s-worldv2.pt"
            # Fallback to yolov8n if World model not available
            if not os.path.exists(world_path):
                world_path = os.path.join(self.model_dir, "yolov8n.pt")
                if not os.path.exists(world_path):
                    world_path = "yolov8n.pt"

            # Hide GPU from YOLO to prevent torchvision::nms CUDA backend error
            os.environ['CUDA_VISIBLE_DEVICES'] = ''
            self._yolo_model = YOLO(world_path)

            # Set broad scene-understanding classes for YOLO-World
            # These cover anime, live-action, sports, and general content.
            # The model detects whichever classes are present — no penalty
            # for including classes that aren't in the frame.
            is_world_model = 'world' in str(world_path).lower()
            if is_world_model and hasattr(self._yolo_model, 'set_classes'):
                self._yolo_classes = [
                    # Priority 1: People and faces (highest value for reframing)
                    "person", "head", "face", "character",
                    # Priority 2: Action subjects (anime/gaming/sci-fi)
                    "robot", "mecha", "vehicle", "car",
                    # Priority 3: Other subjects
                    "animal", "bird",
                    # Priority 4: Background surfaces with face-like content
                    # (suppresses false face detections on artwork/posters)
                    "painting", "poster", "picture", "screen",
                ]
                try:
                    self._yolo_model.set_classes(self._yolo_classes)
                    log.log_stage('PERCEIVE',
                        f'YOLO-World loaded with {len(self._yolo_classes)} classes: '
                        f'{", ".join(self._yolo_classes[:6])}...')
                except Exception as e:
                    log.log_stage('PERCEIVE',
                        f'YOLO-World set_classes failed: {e}. Using default COCO classes.')
                    is_world_model = False
            else:
                is_world_model = False

            # Test inference
            test = np.zeros((64, 64, 3), dtype=np.uint8)
            self._yolo_model.predict(test, verbose=False, device='cpu')

            if is_world_model:
                log.log_stage('PERCEIVE',
                    'YOLO-World v2 loaded as scene-aware subject detector (CPU)')
            elif self.tier == 'yunet':
                log.log_stage('PERCEIVE',
                    'YOLO loaded as person-detection helper for YuNet (CPU)')
            else:
                self.tier = 'yolo_only'
                log.log_stage('PERCEIVE',
                    'Face detector: YOLO + Haar combined (CPU)')
        except Exception as e:
            log.log_stage('PERCEIVE', f'YOLO unavailable: {str(e)[:100]}')
        finally:
            # Restore CUDA_VISIBLE_DEVICES so Whisper can still use GPU
            if _saved_cuda_visible is not None:
                os.environ['CUDA_VISIBLE_DEVICES'] = _saved_cuda_visible
            else:
                os.environ.pop('CUDA_VISIBLE_DEVICES', None)

        # ── Haar fallback (always works) ──
        if self.tier == 'none':
            self.tier = 'haar'
            log.log_stage('PERCEIVE', 'Face detector: Haar cascade (fallback)')
        self._haar_face = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_alt2.xml')
        self._haar_eye = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_eye.xml')

        # ── SFace face recognizer (37MB ONNX, for track identity matching) ──
        # Used by track consolidation to match faces across scene cuts and
        # detection dropouts by appearance (embedding similarity) rather than
        # just spatial position. Ships with OpenCV >= 4.5.4.
        self._sface = None
        sface_path = os.path.join(self.model_dir, "face_recognition_sface_2021dec.onnx")
        try:
            if not os.path.exists(sface_path) or os.path.getsize(sface_path) < 100000:
                log.log_stage('PERCEIVE', 'Downloading SFace recognition model (37MB)...')
                import urllib.request
                sface_urls = [
                    "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
                    "https://github.com/opencv/opencv_zoo/raw/refs/heads/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
                ]
                for url in sface_urls:
                    try:
                        req = urllib.request.Request(url, headers={'User-Agent': 'ClipAI-Reframer/1.0'})
                        with urllib.request.urlopen(req, timeout=60) as resp:
                            data = resp.read()
                            if len(data) > 100000:
                                with open(sface_path, 'wb') as f:
                                    f.write(data)
                                log.log_stage('PERCEIVE', f'SFace downloaded: {len(data)//1024}KB')
                                break
                    except Exception:
                        continue

            if os.path.exists(sface_path) and os.path.getsize(sface_path) > 100000:
                self._sface = cv2.FaceRecognizerSF.create(sface_path, '')
                log.log_stage('PERCEIVE', 'SFace face recognizer loaded')
        except Exception as e:
            log.log_stage('PERCEIVE', f'SFace unavailable (track identity disabled): {str(e)[:80]}')

    def compute_embedding(self, frame_bgr, face_dict: dict) -> Optional[np.ndarray]:
        """Compute a 128-dim face embedding for identity matching.

        Uses SFace (FaceRecognizerSF) with YuNet-format detection array
        for face alignment. Returns None if SFace is unavailable or the
        face region is too small for reliable embedding."""
        if self._sface is None:
            return None

        try:
            fx, fy, fw, fh = face_dict['x'], face_dict['y'], face_dict['w'], face_dict['h']

            # Need minimum face size for reliable embedding
            if fw < 20 or fh < 20:
                return None

            # Build YuNet-format detection array for alignCrop:
            # [x, y, w, h, right_eye_x, right_eye_y, left_eye_x, left_eye_y,
            #  nose_x, nose_y, right_mouth_x, right_mouth_y,
            #  left_mouth_x, left_mouth_y, confidence]
            rm = face_dict.get('right_mouth', (fx + fw * 3 // 4, fy + fh * 4 // 5))
            lm = face_dict.get('left_mouth', (fx + fw // 4, fy + fh * 4 // 5))
            nose = face_dict.get('nose', (fx + fw // 2, fy + fh * 2 // 3))

            det_array = np.array([[
                fx, fy, fw, fh,
                fx + fw * 3 // 10, fy + fh * 3 // 10,  # right eye estimate
                fx + fw * 7 // 10, fy + fh * 3 // 10,  # left eye estimate
                nose[0], nose[1],
                rm[0], rm[1],
                lm[0], lm[1],
                face_dict.get('confidence', 0.9)
            ]], dtype=np.float32)

            aligned = self._sface.alignCrop(frame_bgr, det_array[0])
            embedding = self._sface.feature(aligned)
            return embedding.flatten()  # (1,128) → (128,)
        except Exception:
            return None

    def detect(self, frame_bgr, min_confidence: float = None) -> List[dict]:
        """Detect faces by unioning every available detector.

        No early-stop — full-frame YuNet finds large/lit faces; YOLO-assisted
        YuNet recovers small/occluded faces; tiled YuNet picks up faces in
        wide group shots. Results are merged and deduplicated. Better recall
        on panel/group shots at the cost of extra detection passes per frame.
        """
        conf = min_confidence or self.confidence
        try:
            if self.tier == 'yunet':
                # ── Single YOLO inference, split by class ──
                # person_bboxes  → positive gate (keep faces on humans)
                # nonhuman_bboxes → negative gate (reject faces on toys/figurines)
                if self._yolo_model is not None:
                    person_bboxes, nonhuman_bboxes_raw = \
                        self._get_split_subject_bboxes(frame_bgr)
                    # Update spatial cache and get effective nonhuman zones
                    # (current detection + cache from recent frames where
                    # YOLO detected the toy but not this frame)
                    self._update_nonhuman_cache(nonhuman_bboxes_raw)
                    nonhuman_bboxes = self._get_effective_nonhuman_bboxes(
                        nonhuman_bboxes_raw)
                else:
                    person_bboxes, nonhuman_bboxes = [], []

                all_faces = []
                # 1. Full-frame YuNet (cheapest, best for prominent faces)
                all_faces.extend(self._detect_yunet(frame_bgr, conf))
                # 2. YOLO-assisted YuNet (only inside person bboxes)
                if person_bboxes:
                    all_faces.extend(
                        self._detect_yolo_assisted_yunet(frame_bgr, conf, person_bboxes))
                # 3. Tiled YuNet (recovers faces in wide group shots)
                all_faces.extend(self._detect_yunet_tiled(frame_bgr, conf))

                # ── 4a. Positive gate: keep faces inside person bboxes ──
                if person_bboxes:
                    all_faces = self._gate_by_person_bboxes(all_faces, person_bboxes)
                elif nonhuman_bboxes and all_faces:
                    # YOLO found non-human subjects (toy, character) but
                    # NO persons.  Every face in this frame is very likely
                    # on the figurine/toy — reject them all rather than
                    # risk tracking a non-human.
                    all_faces = []

                # ── 4b. Negative gate: reject faces on non-human subjects ──
                # Belt-and-suspenders: even if a face survived the positive
                # gate (e.g. YOLO misclassified the figurine as "person"),
                # reject it if it's also inside a toy/character bbox.
                if nonhuman_bboxes and all_faces:
                    all_faces = self._reject_nonhuman_faces(
                        all_faces, nonhuman_bboxes)

                # ── 4c. Live-action face validation ──
                # Landmark geometry + skin/sharpness liveness check.
                # Catches false positives on background artwork, posters,
                # logos, and framed photos that survived YOLO gating.
                if all_faces:
                    all_faces = self._validate_live_action_faces(
                        all_faces, frame_bgr, person_bboxes)

                # 5. Haar fallback — but NOT if we explicitly rejected
                #    faces due to nonhuman subjects (would re-find them)
                if not all_faces and not nonhuman_bboxes:
                    return self._detect_haar(frame_bgr)
                return self._dedupe_faces(all_faces) if all_faces else []
            elif self.tier == 'dnn':
                faces = self._detect_dnn(frame_bgr, conf)
                if not faces and self._yolo_model is not None:
                    faces = self._detect_yolo_assisted_dnn(frame_bgr, conf)
                if not faces:
                    faces = self._detect_haar(frame_bgr)
                return faces
            elif self.tier == 'yolo_only':
                # No DNN, no YuNet — but YOLO is available. Union YOLO-assisted
                # Haar with plain Haar so we don't lose hits from either path.
                all_faces = []
                all_faces.extend(self._detect_haar(frame_bgr))
                if self._yolo_model is not None:
                    all_faces.extend(self._detect_yolo_assisted_haar(frame_bgr, conf))
                if not all_faces:
                    return self._detect_haar_relaxed(frame_bgr)
                return self._dedupe_faces(all_faces)
            else:
                # Pure Haar fallback — no DNN, no YuNet, no YOLO
                faces = self._detect_haar(frame_bgr)
                if faces:
                    return faces
                return self._detect_haar_relaxed(frame_bgr)
        except Exception:
            return self._detect_haar(frame_bgr)

    def _detect_yunet(self, frame_bgr, conf) -> List[dict]:
        """YuNet face detection — fast, accurate, handles all angles."""
        h, w = frame_bgr.shape[:2]
        self._yunet.setInputSize((w, h))
        self._yunet.setScoreThreshold(conf)
        _, raw = self._yunet.detect(frame_bgr)

        if raw is None:
            return []

        faces = []
        for det in raw:
            fx, fy, fw, fh = int(det[0]), int(det[1]), int(det[2]), int(det[3])
            score = float(det[-1])

            # Loose size floor — keep small faces from panel shots, group framings,
            # and distant subjects. Absolute minimum 18px on the longer side, plus
            # 1.5% of frame width to scale with resolution.
            min_dim = max(18, int(w * 0.015))
            if fw < min_dim or fh < min_dim:
                continue
            # Aspect ratio sanity (kept generous for tilted/profile heads)
            aspect = fw / max(1, fh)
            if aspect < 0.4 or aspect > 2.5:
                continue

            faces.append({
                'x': max(0, fx), 'y': max(0, fy),
                'w': fw, 'h': fh,
                'cx': fx + fw // 2, 'cy': fy + fh // 2,
                'area': fw * fh,
                'confidence': round(score, 3),
                'source': 'yunet',
                # YuNet landmarks — eyes + nose + mouth for validation & MAR
                'right_eye': (int(det[4]), int(det[5])),
                'left_eye': (int(det[6]), int(det[7])),
                'right_mouth': (int(det[10]), int(det[11])),
                'left_mouth': (int(det[12]), int(det[13])),
                'nose': (int(det[8]), int(det[9])),
            })
        return faces

    # Classes that represent actual human bodies — only these validate
    # face detections in the person-overlap gate.  Everything else
    # (character, toy, microphone, robot …) is tracked for subject
    # display but must NOT let cartoon/figurine faces pass the gate.
    _HUMAN_BODY_CLASSES = {"person", "head", "child"}

    # Classes whose bounding boxes should SUPPRESS face detections.
    # If YuNet finds a "face" inside a toy/character/robot bbox, that
    # face is almost certainly non-human (figurine, artwork, mascot).
    _NONHUMAN_FACE_CLASSES = {
        "toy", "character", "robot", "mecha",
        "animal", "bird", "dog", "cat",
        # Background surfaces that can trigger false face detections
        "painting", "poster", "picture", "screen",
        "frame", "artwork", "display",
    }

    def clear_nonhuman_cache(self):
        """Reset the spatial cache of nonhuman subject positions.

        Called by the analyzer on scene cuts — a nonhuman subject in scene A
        probably isn't in the same position in scene B."""
        self._nonhuman_cache = []

    def _update_nonhuman_cache(self, nonhuman_bboxes):
        """Merge new YOLO detections into the spatial cache.

        When YOLO detects a toy/figurine this frame, update the cache.
        The cache persists until the next scene cut (clear_nonhuman_cache)
        because static props like figurines don't disappear between frames.
        No frame-count expiry — YOLO only detects "toy" ~50% of the time,
        but the toy is there 100% of the time within a scene."""
        if nonhuman_bboxes:
            for nb in nonhuman_bboxes:
                nx = (nb[0] + nb[2]) // 2
                ny = (nb[1] + nb[3]) // 2
                # Check if near an existing cached entry (YOLO jitter ~few px)
                merged = False
                for i, cb in enumerate(self._nonhuman_cache):
                    cx_c = (cb[0] + cb[2]) // 2
                    cy_c = (cb[1] + cb[3]) // 2
                    if abs(nx - cx_c) < 80 and abs(ny - cy_c) < 80:
                        self._nonhuman_cache[i] = nb  # update with latest
                        merged = True
                        break
                if not merged:
                    self._nonhuman_cache.append(nb)

    def _get_effective_nonhuman_bboxes(self, nonhuman_bboxes):
        """Return ALL known nonhuman zones: current detection + cache.

        Always returns the union so that even if YOLO only detects the
        toy in this frame, we also suppress faces at cached positions
        from earlier frames (and vice versa)."""
        if nonhuman_bboxes and self._nonhuman_cache:
            # Union of current + cache (cache may already include current
            # via _update_nonhuman_cache, but duplicates don't matter
            # for the negative gate — it just checks containment)
            return list(nonhuman_bboxes) + list(self._nonhuman_cache)
        return nonhuman_bboxes if nonhuman_bboxes else \
            (list(self._nonhuman_cache) if self._nonhuman_cache else [])

    def _get_split_subject_bboxes(self, frame_bgr):
        """Run YOLO once, return (person_bboxes, nonhuman_bboxes).

        Single inference, two lists:
          person_bboxes   – classes in _HUMAN_BODY_CLASSES  (for positive gate)
          nonhuman_bboxes – classes in _NONHUMAN_FACE_CLASSES (for negative gate)

        Avoids double inference that separate person_only=True / False calls
        would incur.
        """
        if self._yolo_model is None:
            return [], []
        try:
            has_world_classes = hasattr(self, '_yolo_classes') and self._yolo_classes
            kwargs = dict(verbose=False, conf=0.3, max_det=15, device='cpu')
            if not has_world_classes:
                kwargs['classes'] = [0]  # person only for standard YOLO
            results = self._yolo_model.predict(frame_bgr, **kwargs)
        except Exception:
            return [], []
        person_boxes = []
        nonhuman_boxes = []
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                if x2 - x1 < 30 or y2 - y1 < 30:
                    continue
                if has_world_classes:
                    cls_id = int(box.cls[0])
                    cls_name = (self._yolo_classes[cls_id]
                                if cls_id < len(self._yolo_classes) else "")
                    if cls_name in self._HUMAN_BODY_CLASSES:
                        person_boxes.append((x1, y1, x2, y2))
                    elif cls_name in self._NONHUMAN_FACE_CLASSES:
                        nonhuman_boxes.append((x1, y1, x2, y2))
                    # other classes (microphone, book, …) → neither list
                else:
                    # Standard YOLO (class 0 = person)
                    person_boxes.append((x1, y1, x2, y2))
        return person_boxes, nonhuman_boxes

    def _get_person_bboxes(self, frame_bgr,
                           person_only: bool = False) -> List[Tuple[int, int, int, int]]:
        """Run YOLO/YOLO-World and return subject bboxes as (x1, y1, x2, y2).

        With YOLO-World: detects all set classes (person, character, robot, etc.)
        With yolov8n: detects person only (class 0)

        Parameters
        ----------
        person_only : bool
            When True, return only bboxes whose YOLO-World class is in
            _HUMAN_BODY_CLASSES (person, head).  Used by the face gate so
            that cartoon figurines / toys / characters detected by
            YOLO-World don't accidentally validate YuNet face hits on
            non-human objects.  When False (default), return all detected
            subject bboxes (used for subject tracking and display).
        """
        if self._yolo_model is None:
            return []
        try:
            # YOLO-World: detect all set classes (no class filter)
            # yolov8n: detect person only (class 0)
            has_world_classes = hasattr(self, '_yolo_classes') and self._yolo_classes
            kwargs = dict(verbose=False, conf=0.3, max_det=15, device='cpu')
            if not has_world_classes:
                kwargs['classes'] = [0]  # person only for standard YOLO
            results = self._yolo_model.predict(frame_bgr, **kwargs)
        except Exception:
            return []
        boxes = []
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                if x2 - x1 < 30 or y2 - y1 < 30:
                    continue
                # When person_only is requested and we have YOLO-World
                # class names, skip non-human classes (toy, character, etc.)
                if person_only and has_world_classes:
                    cls_id = int(box.cls[0])
                    cls_name = (self._yolo_classes[cls_id]
                                if cls_id < len(self._yolo_classes) else "")
                    if cls_name not in self._HUMAN_BODY_CLASSES:
                        continue
                boxes.append((x1, y1, x2, y2))
        return boxes

    def _gate_by_person_bboxes(self, faces: List[dict],
                                person_bboxes: List[Tuple[int, int, int, int]]) -> List[dict]:
        """Keep only faces that look like heads attached to bodies.

        A real human head sits in the UPPER portion of a person bbox — roughly
        the top 35% from a slightly-extended top edge. A toy/figurine that
        happens to sit beside a person (e.g. on a table next to a seated
        guest) might fall *inside* the person's bbox at chest or knee level
        but won't be in the head zone.

        Gate logic per face:
          1. Face center must be horizontally inside the person bbox.
          2. Face center must vertically fall in the head zone:
             from 10% above the bbox top (slack for under-framed heads)
             to 35% down from the bbox top.
          3. Face area must be plausible relative to the person bbox —
             no more than 40% of the bbox area (rejects detections where
             the entire bbox is treated as one giant face).

        If YOLO found no persons, we keep all faces (the caller skips the
        gate in that case)."""
        if not person_bboxes:
            return faces
        kept = []
        for f in faces:
            cx, cy = f['cx'], f['cy']
            face_area = f.get('area', f['w'] * f['h'])
            for px1, py1, px2, py2 in person_bboxes:
                ph = py2 - py1
                pw = px2 - px1
                # Horizontal: center inside the bbox
                if not (px1 <= cx <= px2):
                    continue
                # Vertical: head zone is upper ~35% of bbox, with 10% slack on top
                top_slack = int(ph * 0.10)
                head_zone_top = py1 - top_slack
                head_zone_bottom = py1 + int(ph * 0.35)
                if not (head_zone_top <= cy <= head_zone_bottom):
                    continue
                # Sanity: face must not be too large relative to person bbox
                # (rejects bbox-sized phantom detections)
                bbox_area = max(1, pw * ph)
                if face_area > bbox_area * 0.40:
                    continue
                kept.append(f)
                break
        return kept

    def _reject_nonhuman_faces(self, faces: List[dict],
                                nonhuman_bboxes: List[Tuple[int, int, int, int]]) -> List[dict]:
        """Negative gate: remove faces whose center falls inside a non-human
        subject bbox (toy, figurine, character, robot, animal).

        This is the complement to _gate_by_person_bboxes (positive gate).
        The positive gate keeps faces that ARE inside person bboxes.
        This negative gate removes faces that ARE inside non-human bboxes.

        Together they handle all failure modes:
          - Positive gate alone fails when YOLO misses the person → all
            faces pass, including figurine faces.
          - Negative gate catches figurine faces even when positive gate
            was skipped (no person detected).
          - When YOLO misclassifies a figurine as "person", the positive
            gate passes the figurine face, but the negative gate catches
            it because the figurine is ALSO detected as "toy"/"character".

        Uses a generous margin (25% of bbox width/height) because YOLO
        bboxes don't always tightly wrap the subject."""
        if not nonhuman_bboxes or not faces:
            return faces
        kept = []
        for f in faces:
            fcx, fcy = f['cx'], f['cy']
            in_nonhuman = False
            for nx1, ny1, nx2, ny2 in nonhuman_bboxes:
                # Generous margin — YOLO bboxes are approximate
                nw, nh = nx2 - nx1, ny2 - ny1
                mx = int(nw * 0.25)
                my = int(nh * 0.25)
                if (nx1 - mx <= fcx <= nx2 + mx and
                        ny1 - my <= fcy <= ny2 + my):
                    in_nonhuman = True
                    break
            if not in_nonhuman:
                kept.append(f)
        return kept

    # ── Live-action face validation ──
    # Background artwork, posters, logos, and framed photos can trigger
    # YuNet false positives.  These methods use geometric and photometric
    # cues to distinguish real 3D human faces from flat images.

    def _validate_face_landmarks(self, face: dict) -> float:
        """Score landmark geometry plausibility (0.0 = implausible, 1.0 = perfect).

        Real human faces have specific geometric relationships between
        landmarks.  Faces on flat artwork viewed at an angle, logos, or
        other non-face patterns produce distorted landmark geometry that
        this function penalizes.

        Returns a 0-1 plausibility score.  Faces without landmarks get 1.0
        (benefit of the doubt — Haar/DNN detections have no landmarks)."""
        if 'right_eye' not in face or 'left_eye' not in face:
            return 1.0  # no landmarks to validate

        try:
            re = face['right_eye']
            le = face['left_eye']
            nose = face.get('nose')
            rm = face.get('right_mouth')
            lm = face.get('left_mouth')
            fx, fy, fw, fh = face['x'], face['y'], face['w'], face['h']

            if fw < 10 or fh < 10:
                return 0.5  # too small to validate

            score = 1.0

            # ── Check 1: Inter-eye distance proportional to face width ──
            # Real faces: IED is typically 30-70% of face width.
            # Distorted artwork/logos often produce very wide or very narrow IED.
            ied = math.sqrt((re[0] - le[0])**2 + (re[1] - le[1])**2)
            ied_ratio = ied / max(1, fw)
            if ied_ratio < 0.15 or ied_ratio > 0.85:
                score -= 0.4  # major distortion
            elif ied_ratio < 0.25 or ied_ratio > 0.75:
                score -= 0.15

            # ── Check 2: Eyes roughly horizontal ──
            # Real faces can be tilted but eyes should not differ by > 40% of face height.
            eye_dy = abs(re[1] - le[1])
            if eye_dy > fh * 0.40:
                score -= 0.3
            elif eye_dy > fh * 0.25:
                score -= 0.1

            # ── Check 3: Eyes in upper portion of face bbox ──
            # Eyes should be in the top 55% of the face (above midpoint).
            eye_avg_y = (re[1] + le[1]) / 2
            eye_rel_y = (eye_avg_y - fy) / max(1, fh)
            if eye_rel_y > 0.60 or eye_rel_y < 0.05:
                score -= 0.3  # eyes too low or above face bbox
            elif eye_rel_y > 0.50:
                score -= 0.1

            # ── Check 4: Nose below eyes, above mouth ──
            if nose:
                nose_y = nose[1]
                if nose_y < eye_avg_y:
                    score -= 0.25  # nose above eyes = implausible
                if rm and lm:
                    mouth_avg_y = (rm[1] + lm[1]) / 2
                    if nose_y > mouth_avg_y:
                        score -= 0.2  # nose below mouth = implausible

            # ── Check 5: Landmarks inside face bounding box ──
            # All landmarks should be within or very near the bbox.
            # Flat artwork viewed at angles produces out-of-bbox landmarks.
            margin_x = int(fw * 0.15)
            margin_y = int(fh * 0.15)
            for lm_name in ['right_eye', 'left_eye', 'nose', 'right_mouth', 'left_mouth']:
                pt = face.get(lm_name)
                if pt is None:
                    continue
                if (pt[0] < fx - margin_x or pt[0] > fx + fw + margin_x or
                        pt[1] < fy - margin_y or pt[1] > fy + fh + margin_y):
                    score -= 0.15

            # ── Check 6: Mouth width proportional to face ──
            if rm and lm:
                mouth_w = math.sqrt((rm[0] - lm[0])**2 + (rm[1] - lm[1])**2)
                mouth_ratio = mouth_w / max(1, fw)
                if mouth_ratio > 0.95 or mouth_ratio < 0.10:
                    score -= 0.2

            return max(0.0, min(1.0, score))
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            return 0.8  # error → mild penalty

    def _face_liveness_check(self, frame_bgr, face: dict) -> float:
        """Photometric liveness score for a face detection (0.0 = fake, 1.0 = real).

        Distinguishes real 3D human faces from flat images (posters, logos,
        framed photos, artwork) using:
          1. Skin-tone presence (YCrCb range check)
          2. Laplacian variance (sharpness diversity — real faces have both
             smooth skin and textured features; flat prints may differ)
          3. Color variance (natural faces have gradual hue/saturation
             gradients; artificial images may have flat or extreme colors)

        Returns a 0-1 score.  Called only for faces that survived other gates."""
        try:
            fx, fy, fw, fh = face['x'], face['y'], face['w'], face['h']
            h, w = frame_bgr.shape[:2]

            # Extract face ROI with slight padding
            pad = max(2, int(min(fw, fh) * 0.05))
            y1 = max(0, fy - pad)
            y2 = min(h, fy + fh + pad)
            x1 = max(0, fx - pad)
            x2 = min(w, fx + fw + pad)
            roi = frame_bgr[y1:y2, x1:x2]

            if roi.size == 0 or roi.shape[0] < 8 or roi.shape[1] < 8:
                return 0.8  # too small to analyze

            score = 1.0

            # ── Skin tone check ──
            ycrcb = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
            # Expanded skin range to handle diverse skin tones and lighting
            lower_skin = np.array([0, 125, 65], dtype=np.uint8)
            upper_skin = np.array([255, 195, 145], dtype=np.uint8)
            skin_mask = cv2.inRange(ycrcb, lower_skin, upper_skin)
            skin_pct = np.count_nonzero(skin_mask) / max(1, skin_mask.size)

            if skin_pct < 0.05:
                score -= 0.5  # no skin tones at all → likely not a real face
            elif skin_pct < 0.10:
                score -= 0.25

            # ── Laplacian variance (focus/depth cue) ──
            gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            # Resize to consistent analysis size to normalize variance
            analyze_size = (64, 64)
            gray_n = cv2.resize(gray_roi, analyze_size, interpolation=cv2.INTER_LINEAR)
            laplacian = cv2.Laplacian(gray_n, cv2.CV_64F)
            lap_var = float(laplacian.var())

            # Real faces typically have Laplacian variance between 50-2000.
            # Flat printed faces may have very low (blurry poster) or very high
            # (halftone/sharp edge pattern) variance.  Extremely low suggests
            # an out-of-focus background surface.
            if lap_var < 15:
                score -= 0.3  # very blurry → likely background
            elif lap_var < 30:
                score -= 0.15

            # ── Color uniformity check ──
            # Real faces have natural color variation (cheeks, lips, forehead).
            # Logos and artwork may be very uniform or very saturated.
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            sat_mean = float(np.mean(hsv[:, :, 1]))
            sat_std = float(np.std(hsv[:, :, 1]))
            val_std = float(np.std(hsv[:, :, 2]))

            # Very low saturation std → flat color (logo, graphic)
            if sat_std < 8 and sat_mean > 100:
                score -= 0.2

            # Very low brightness variance → uniform flat surface
            if val_std < 10:
                score -= 0.2

            return max(0.0, min(1.0, score))
        except Exception:
            return 0.8  # error → mild penalty

    def _validate_live_action_faces(self, faces: List[dict], frame_bgr,
                                      person_bboxes: List[Tuple[int, int, int, int]]) -> List[dict]:
        """Apply live-action validation to face detections.

        Faces that fail landmark geometry or liveness checks get their
        confidence reduced.  Faces below a minimum confidence after
        penalties are removed.

        This is the final quality gate for live-action content — it catches
        false positives that survived YOLO person gating (e.g. faces on
        background artwork that happen to be inside a large person bbox,
        or faces detected when no person bboxes were found).

        Faces that ARE inside a person bbox head zone get a lighter check
        (they're already validated by body proximity).  Faces that are NOT
        inside any person bbox get the full check battery."""
        if not faces:
            return faces

        # Determine which faces are person-gated (inside a person bbox head zone)
        person_gated = set()
        if person_bboxes:
            for i, f in enumerate(faces):
                cx, cy = f['cx'], f['cy']
                for px1, py1, px2, py2 in person_bboxes:
                    ph = py2 - py1
                    top_slack = int(ph * 0.10)
                    head_zone_top = py1 - top_slack
                    head_zone_bottom = py1 + int(ph * 0.40)
                    if px1 <= cx <= px2 and head_zone_top <= cy <= head_zone_bottom:
                        person_gated.add(i)
                        break

        # Compute median face area of person-gated faces for size consistency
        gated_areas = [faces[i].get('area', 0) for i in person_gated]
        median_area = sorted(gated_areas)[len(gated_areas) // 2] if gated_areas else 0

        validated = []
        for i, face in enumerate(faces):
            is_gated = i in person_gated
            conf = face.get('confidence', 0.5)

            # ── Landmark geometry check ──
            landmark_score = self._validate_face_landmarks(face)
            if landmark_score < 0.3:
                # Very implausible geometry → reject outright
                continue
            elif landmark_score < 0.6:
                # Moderate implausibility → penalize confidence
                conf *= (0.4 + landmark_score * 0.6)

            # ── Liveness check (heavier for ungated faces) ──
            if not is_gated:
                liveness = self._face_liveness_check(frame_bgr, face)
                if liveness < 0.3:
                    # Almost certainly not a real face → reject
                    continue
                elif liveness < 0.6:
                    conf *= (0.3 + liveness * 0.7)

                # ── Size consistency check ──
                # Ungated faces much smaller than gated faces are likely
                # on background surfaces (posters, artwork at distance).
                if median_area > 0:
                    face_area = face.get('area', 0)
                    size_ratio = face_area / max(1, median_area)
                    if size_ratio < 0.15:
                        # Tiny compared to real faces → very likely background
                        conf *= 0.3
                    elif size_ratio < 0.30:
                        conf *= 0.6
            else:
                # Person-gated faces: lighter liveness check (skin only)
                liveness = self._face_liveness_check(frame_bgr, face)
                if liveness < 0.2:
                    conf *= 0.5

            # Apply updated confidence
            face = dict(face)  # don't mutate original
            face['confidence'] = round(max(0.01, conf), 3)

            # Minimum confidence threshold after validation
            if face['confidence'] >= 0.12:
                validated.append(face)

        return validated

    def _detect_yolo_assisted_yunet(self, frame_bgr, conf,
                                     person_bboxes: Optional[List] = None) -> List[dict]:
        """Use YOLO person bboxes to run YuNet on each person crop.
        Recall booster for panel/group shots where YuNet at full scale misses
        small or partially-occluded faces. The full-frame YuNet pass catches
        big, well-lit faces; this catches the rest.

        person_bboxes can be passed in to avoid redundant YOLO inference;
        otherwise it's computed here."""
        if self._yunet is None:
            return []
        if person_bboxes is None:
            person_bboxes = self._get_person_bboxes(frame_bgr, person_only=True)
        if not person_bboxes:
            return []
        h, w = frame_bgr.shape[:2]

        faces = []
        # Per-crop threshold: the person crop already constrains where a face
        # can plausibly be, so we tolerate slightly weaker scores than full
        # frame — but not so low that we hallucinate faces in clothing/hands.
        crop_thresh = max(0.25, conf - 0.05)

        for px1, py1, px2, py2 in person_bboxes:
            pw, ph = px2 - px1, py2 - py1

            # Crop the person region with a 10% margin for context.
            margin = int(max(pw, ph) * 0.1)
            rx1 = max(0, px1 - margin)
            ry1 = max(0, py1 - margin)
            rx2 = min(w, px2 + margin)
            ry2 = min(h, py2 + margin)
            person_crop = frame_bgr[ry1:ry2, rx1:rx2]
            if person_crop.size == 0:
                continue
            ch, cw = person_crop.shape[:2]

            # Upscale small crops so YuNet has enough pixels to work with.
            scale = 1.0
            if max(cw, ch) < 320:
                scale = 320 / max(cw, ch)
                person_crop = cv2.resize(
                    person_crop, (int(cw * scale), int(ch * scale)),
                    interpolation=cv2.INTER_LINEAR)
                ch, cw = person_crop.shape[:2]

            try:
                self._yunet.setInputSize((cw, ch))
                self._yunet.setScoreThreshold(crop_thresh)
                _, raw = self._yunet.detect(person_crop)
            except Exception:
                continue

            if raw is None:
                continue

            for det in raw:
                fx, fy, fw, fh = int(det[0]), int(det[1]), int(det[2]), int(det[3])
                score = float(det[-1])
                # Map back to full-frame coordinates, accounting for upscale
                inv = 1.0 / scale
                abs_x = rx1 + int(fx * inv)
                abs_y = ry1 + int(fy * inv)
                abs_w = int(fw * inv)
                abs_h = int(fh * inv)
                if abs_w < 12 or abs_h < 12:
                    continue
                aspect = abs_w / max(1, abs_h)
                if aspect < 0.4 or aspect > 2.5:
                    continue
                faces.append({
                    'x': max(0, abs_x), 'y': max(0, abs_y),
                    'w': abs_w, 'h': abs_h,
                    'cx': abs_x + abs_w // 2,
                    'cy': abs_y + abs_h // 2,
                    'area': abs_w * abs_h,
                    'confidence': round(score, 3),
                    'source': 'yunet_yolo',
                    # Map landmarks back to full-frame coords
                    'right_eye': (rx1 + int(det[4] * inv), ry1 + int(det[5] * inv)),
                    'left_eye': (rx1 + int(det[6] * inv), ry1 + int(det[7] * inv)),
                    'right_mouth': (rx1 + int(det[10] * inv), ry1 + int(det[11] * inv)),
                    'left_mouth': (rx1 + int(det[12] * inv), ry1 + int(det[13] * inv)),
                    'nose': (rx1 + int(det[8] * inv), ry1 + int(det[9] * inv)),
                })

        return faces

    def _detect_yunet_tiled(self, frame_bgr, conf) -> List[dict]:
        """Tile the frame into overlapping quadrants and run YuNet on each.
        Increases effective resolution per-tile so small faces in wide shots
        are detected. Tiles overlap by 20% so faces near tile boundaries
        aren't cut. Skipped on small frames where it would add no benefit."""
        if self._yunet is None:
            return []
        h, w = frame_bgr.shape[:2]
        # Tile only when there are enough pixels to gain anything. At small
        # detection resolutions a tile would be lower-res than the full frame.
        if w < 960 or h < 540:
            return []

        # 2x2 tile grid with 20% overlap
        tw = int(w * 0.6)
        th = int(h * 0.6)
        # tile origins for 2x2 layout
        origins = [
            (0, 0),
            (w - tw, 0),
            (0, h - th),
            (w - tw, h - th),
        ]

        # Tiled threshold: tile edges produce odd patterns that can match
        # face features at low scores. Stay above the full-frame threshold.
        tile_thresh = max(0.32, conf + 0.02)

        faces = []
        for ox, oy in origins:
            tile = frame_bgr[oy:oy + th, ox:ox + tw]
            if tile.size == 0:
                continue
            try:
                self._yunet.setInputSize((tw, th))
                self._yunet.setScoreThreshold(tile_thresh)
                _, raw = self._yunet.detect(tile)
            except Exception:
                continue
            if raw is None:
                continue
            min_dim = max(15, int(w * 0.012))
            for det in raw:
                fx, fy, fw, fh = int(det[0]), int(det[1]), int(det[2]), int(det[3])
                score = float(det[-1])
                if fw < min_dim or fh < min_dim:
                    continue
                aspect = fw / max(1, fh)
                if aspect < 0.4 or aspect > 2.5:
                    continue
                abs_x = ox + fx
                abs_y = oy + fy
                faces.append({
                    'x': max(0, abs_x), 'y': max(0, abs_y),
                    'w': fw, 'h': fh,
                    'cx': abs_x + fw // 2, 'cy': abs_y + fh // 2,
                    'area': fw * fh,
                    'confidence': round(score, 3),
                    'source': 'yunet_tile',
                    # Map landmarks to full-frame coords
                    'right_eye': (ox + int(det[4]), oy + int(det[5])),
                    'left_eye': (ox + int(det[6]), oy + int(det[7])),
                    'right_mouth': (ox + int(det[10]), oy + int(det[11])),
                    'left_mouth': (ox + int(det[12]), oy + int(det[13])),
                    'nose': (ox + int(det[8]), oy + int(det[9])),
                })

        return faces

    def _detect_dnn(self, frame_bgr, conf) -> List[dict]:
        """DNN SSD face detection — the primary detector."""
        h, w = frame_bgr.shape[:2]
        blob = cv2.dnn.blobFromImage(
            frame_bgr, 1.0, (300, 300), (104.0, 177.0, 123.0), False, False)
        self._dnn_net.setInput(blob)
        detections = self._dnn_net.forward()

        faces = []
        for i in range(detections.shape[2]):
            confidence = float(detections[0, 0, i, 2])
            if confidence < conf:
                continue
            x1 = max(0, int(detections[0, 0, i, 3] * w))
            y1 = max(0, int(detections[0, 0, i, 4] * h))
            x2 = min(w, int(detections[0, 0, i, 5] * w))
            y2 = min(h, int(detections[0, 0, i, 6] * h))
            fw, fh = x2 - x1, y2 - y1
            if fw < w * 0.03 or fh < h * 0.03:
                continue
            aspect = fw / max(1, fh)
            if aspect < 0.5 or aspect > 2.0:
                continue
            faces.append({
                'x': x1, 'y': y1, 'w': fw, 'h': fh,
                'cx': x1 + fw // 2, 'cy': y1 + fh // 2,
                'area': fw * fh, 'confidence': round(confidence, 3),
            })
        return faces

    def _detect_yolo_assisted_dnn(self, frame_bgr, conf) -> List[dict]:
        """Use YOLO to find people, then run DNN face detector on each person region.
        Catches faces that DNN misses at full-frame scale (angled, small, occluded)."""
        h, w = frame_bgr.shape[:2]
        results = self._yolo_model.predict(
            frame_bgr, verbose=False, conf=0.4, classes=[0], max_det=10,
            device='cpu')

        faces = []
        for r in results:
            for box in r.boxes:
                px1, py1, px2, py2 = map(int, box.xyxy[0].tolist())
                pw, ph = px2 - px1, py2 - py1
                if pw < 30 or ph < 30:
                    continue

                # Expand person region slightly for DNN context
                margin = int(max(pw, ph) * 0.1)
                rx1 = max(0, px1 - margin)
                ry1 = max(0, py1 - margin)
                rx2 = min(w, px2 + margin)
                ry2 = min(h, py2 + margin)

                person_crop = frame_bgr[ry1:ry2, rx1:rx2]
                if person_crop.size == 0:
                    continue

                # Run DNN on the person crop
                blob = cv2.dnn.blobFromImage(
                    person_crop, 1.0, (300, 300), (104.0, 177.0, 123.0), False, False)
                self._dnn_net.setInput(blob)
                detections = self._dnn_net.forward()

                ch, cw = person_crop.shape[:2]
                for i in range(detections.shape[2]):
                    confidence = float(detections[0, 0, i, 2])
                    if confidence < conf:
                        continue
                    fx1 = max(0, int(detections[0, 0, i, 3] * cw))
                    fy1 = max(0, int(detections[0, 0, i, 4] * ch))
                    fx2 = min(cw, int(detections[0, 0, i, 5] * cw))
                    fy2 = min(ch, int(detections[0, 0, i, 6] * ch))
                    fw, fh = fx2 - fx1, fy2 - fy1
                    if fw < 15 or fh < 15:
                        continue

                    # Map back to full frame coordinates
                    abs_x = rx1 + fx1
                    abs_y = ry1 + fy1
                    faces.append({
                        'x': abs_x, 'y': abs_y, 'w': fw, 'h': fh,
                        'cx': abs_x + fw // 2, 'cy': abs_y + fh // 2,
                        'area': fw * fh, 'confidence': round(confidence, 3),
                    })

        return self._dedupe_faces(faces)

    def _detect_yolo_assisted_haar(self, frame_bgr, conf) -> List[dict]:
        """Use YOLO to find people, then run relaxed Haar inside each person's head region."""
        h, w = frame_bgr.shape[:2]
        results = self._yolo_model.predict(
            frame_bgr, verbose=False, conf=0.3, classes=[0], max_det=10,
            device='cpu')

        all_faces = []
        for r in results:
            for box in r.boxes:
                px1, py1, px2, py2 = map(int, box.xyxy[0].tolist())
                pw, ph = px2 - px1, py2 - py1
                if pw < 30 or ph < 30:
                    continue

                # Search for face in upper 50% of person bbox (not 40%)
                # and expand horizontally for people at angles
                margin_x = int(pw * 0.15)
                head_x1 = max(0, px1 - margin_x)
                head_x2 = min(w, px2 + margin_x)
                head_y1 = max(0, py1)
                head_y2 = min(h, py1 + int(ph * 0.50))

                head_region = frame_bgr[head_y1:head_y2, head_x1:head_x2]
                if head_region.size == 0:
                    continue

                gray = cv2.cvtColor(head_region, cv2.COLOR_BGR2GRAY)
                eq = cv2.equalizeHist(gray)
                min_face = max(12, int(pw * 0.15))

                # Relaxed params: scaleFactor=1.15 (finer scan), minNeighbors=3 (more detections)
                raw = self._haar_face.detectMultiScale(
                    eq, scaleFactor=1.15, minNeighbors=3,
                    minSize=(min_face, min_face))

                for (fx, fy, fw, fh) in (raw if len(raw) > 0 else []):
                    abs_x = head_x1 + fx
                    abs_y = head_y1 + fy

                    # Basic skin check on the detected region
                    roi = frame_bgr[abs_y:abs_y+fh, abs_x:abs_x+fw]
                    if roi.size > 0 and not self._has_skin_region(roi):
                        continue

                    all_faces.append({
                        'x': abs_x, 'y': abs_y, 'w': int(fw), 'h': int(fh),
                        'cx': abs_x + fw // 2, 'cy': abs_y + fh // 2,
                        'area': int(fw * fh), 'confidence': 0.6,
                    })

        return all_faces

    def _detect_haar_relaxed(self, frame_bgr) -> List[dict]:
        """Full-frame Haar with relaxed parameters — catches more faces at the
        cost of slightly more false positives. Skin check filters the worst."""
        h, w = frame_bgr.shape[:2]
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        eq = cv2.equalizeHist(gray)

        min_face = max(25, int(w * 0.05))
        max_face = int(w * 0.80)

        # More permissive: scaleFactor=1.15, minNeighbors=3
        raw = self._haar_face.detectMultiScale(
            eq, scaleFactor=1.15, minNeighbors=3,
            minSize=(min_face, min_face), maxSize=(max_face, max_face),
            flags=cv2.CASCADE_SCALE_IMAGE)

        faces = []
        for (fx, fy, fw, fh) in (raw if len(raw) > 0 else []):
            aspect = fw / max(1, fh)
            if aspect < 0.6 or aspect > 1.5:
                continue
            # Skip watermark zone
            if fy + fh > h * 0.90 and fh < h * 0.15:
                continue
            # Skin check
            roi = frame_bgr[fy:fy+fh, fx:fx+fw]
            if roi.size > 0 and not self._has_skin_region(roi):
                continue

            faces.append({
                'x': int(fx), 'y': int(fy), 'w': int(fw), 'h': int(fh),
                'cx': int(fx + fw // 2), 'cy': int(fy + fh // 2),
                'area': int(fw * fh), 'confidence': 0.45,
            })
        return faces

    def _detect_haar(self, frame_bgr) -> List[dict]:
        """Haar cascade with skin tone validation. Eye check is advisory, not mandatory."""
        h, w = frame_bgr.shape[:2]
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        eq = cv2.equalizeHist(gray)

        min_face = max(30, int(w * 0.06))
        max_face = int(w * 0.80)

        raw = self._haar_face.detectMultiScale(
            eq, scaleFactor=1.15, minNeighbors=4,
            minSize=(min_face, min_face), maxSize=(max_face, max_face),
            flags=cv2.CASCADE_SCALE_IMAGE)

        faces = []
        for (fx, fy, fw, fh) in (raw if len(raw) > 0 else []):
            aspect = fw / max(1, fh)
            if aspect < 0.6 or aspect > 1.5:
                continue
            if fy + fh > h * 0.90 and fh < h * 0.15:
                continue
            # Skin tone is mandatory
            roi = frame_bgr[fy:fy+fh, fx:fx+fw]
            if roi.size > 0 and not self._has_skin_region(roi):
                continue

            # Eye check: if eyes found → higher confidence, if not → still accept
            conf = 0.5
            if fw > min_face * 1.3:
                eye_roi = gray[fy:fy + int(fh * 0.6), fx:fx + fw]
                if eye_roi.size > 0:
                    eyes = self._haar_eye.detectMultiScale(
                        eye_roi, scaleFactor=1.15, minNeighbors=2,
                        minSize=(int(fw * 0.08), int(fw * 0.08)),
                        maxSize=(int(fw * 0.45), int(fw * 0.45)))
                    conf = 0.7 if len(eyes) >= 1 else 0.4

            faces.append({
                'x': int(fx), 'y': int(fy), 'w': int(fw), 'h': int(fh),
                'cx': int(fx + fw // 2), 'cy': int(fy + fh // 2),
                'area': int(fw * fh), 'confidence': conf,
            })
        return faces

    def _has_skin_region(self, roi_bgr) -> bool:
        """Check if a region contains skin-like colors."""
        try:
            ycrcb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2YCrCb)
            lower = np.array([0, 130, 70], dtype=np.uint8)
            upper = np.array([255, 180, 135], dtype=np.uint8)
            mask = cv2.inRange(ycrcb, lower, upper)
            return np.count_nonzero(mask) / max(1, mask.size) > 0.10
        except Exception:
            return True

    def _write_embedded_prototxt(self, path):
        """Try multiple sources for the ResNet-10 SSD deploy.prototxt.
        This config file must match the caffemodel layer names exactly."""
        log = get_logger()
        import urllib.request

        urls = [
            "https://raw.githubusercontent.com/sr6033/face-detection-with-OpenCV-and-DNN/master/deploy.prototxt.txt",
            "https://raw.githubusercontent.com/keyurr2/face-detection/master/deploy.prototxt",
            "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt",
            "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/dnn/face_detector/deploy.prototxt",
            "https://raw.githubusercontent.com/LZQthePlane/Face-detection-base-on-ResnetSSD/master/deploy.prototxt",
            "https://raw.githubusercontent.com/thegopieffect/computer_vision/master/CAFFE_DNN/deploy.prototxt.txt",
        ]

        for url in urls:
            try:
                req = urllib.request.Request(url, headers={
                    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'})
                resp = urllib.request.urlopen(req, timeout=10)
                data = resp.read()
                # Validate: must contain Caffe layer definitions
                if len(data) > 5000 and b'Convolution' in data and b'detection_out' in data:
                    with open(path, 'wb') as f:
                        f.write(data)
                    log.log_stage('PERCEIVE', f'Prototxt downloaded from {url.split("/")[4]}')
                    return True
            except Exception:
                continue

        log.log_stage('PERCEIVE', 'All prototxt download URLs failed — DNN tier unavailable')
        return False

    def _dedupe_faces(self, faces: List[dict]) -> List[dict]:
        """Remove overlapping face detections, keeping highest confidence.

        Source priority for tie-breaking: full-frame YuNet > tiled YuNet >
        YOLO-assisted YuNet. Full-frame is the most reliable; the other two
        are recall boosters that occasionally hallucinate.

        Corroboration boost: when full-frame YuNet AND another detector
        agree on the same face, that's strong evidence — bump confidence.
        When tiled YuNet and YOLO-assisted YuNet agree without full-frame,
        DON'T boost — both share the small-face/edge-effect failure mode
        and can produce correlated false positives in busy backgrounds."""
        if len(faces) <= 1:
            return faces
        source_priority = {
            'yunet': 3,        # full-frame, primary
            'yunet_tile': 2,   # tiled
            'yunet_yolo': 1,   # person-cropped
        }

        def sort_key(f):
            return (f.get('confidence', 0),
                    source_priority.get(f.get('source', ''), 0))
        faces = sorted(faces, key=sort_key, reverse=True)

        keep = []
        for f in faces:
            is_dup = False
            for k in keep:
                # Intersection-over-min-area
                ox = max(0, min(f['x']+f['w'], k['x']+k['w']) - max(f['x'], k['x']))
                oy = max(0, min(f['y']+f['h'], k['y']+k['h']) - max(f['y'], k['y']))
                overlap = ox * oy
                min_area = min(f['area'], k['area'])
                # Tightened from 0.30 → 0.25: more aggressive merging cuts
                # down on near-duplicate ghosts that survived previous dedupe
                if min_area > 0 and overlap / min_area > 0.25:
                    is_dup = True
                    # Only boost confidence when full-frame YuNet corroborates.
                    # tile+yolo agreement alone can be a shared hallucination.
                    if (f.get('source') != k.get('source')
                            and (f.get('source') == 'yunet'
                                 or k.get('source') == 'yunet')):
                        k['confidence'] = round(min(0.99, k['confidence'] + 0.05), 3)
                    break
            if not is_dup:
                keep.append(f)
        return keep


class AudioIntelligence:
    """
    Whisper-based audio analysis for reframing intelligence.

    Model selection (speed vs accuracy tradeoff):
      - 'base'           : ~10x realtime on CPU, ~50x on GPU. Good enough for speech detection.
      - 'small'           : ~5x realtime on CPU, ~30x on GPU. Better accuracy.
      - 'large-v3-turbo'  : ~1x realtime on CPU, ~10x on GPU. Best accuracy, slowest.

    Default is 'small' — good balance of speed and accuracy for reframing.
    The model is cached between runs to avoid re-downloading.

    Requires: pip install faster-whisper
    """

    # Class-level model cache — survives across Perceiver instances
    _cached_engine = None
    _cached_model_name = None
    _cached_device = None

    def __init__(self, model_name: str = 'small'):
        self.available = False
        self.engine = None
        self.model_name = model_name
        self.device_used = 'unknown'

    def try_load(self) -> bool:
        """Load faster-whisper with GPU → CPU fallback.
        Uses cached model if same model was already loaded."""
        log = get_logger()

        try:
            from faster_whisper import WhisperModel
            log.log_stage('AUDIO', 'faster-whisper imported OK')
        except ImportError:
            log.log_stage('AUDIO',
                'faster-whisper not installed. Run: pip install faster-whisper')
            return False

        # Check if we already have this model loaded (skip re-download)
        if (AudioIntelligence._cached_engine is not None
                and AudioIntelligence._cached_model_name == self.model_name):
            self.engine = AudioIntelligence._cached_engine
            self.device_used = AudioIntelligence._cached_device
            self.available = True
            log.log_stage('AUDIO',
                f'Whisper {self.model_name} already loaded ({self.device_used}) — using cached')
            return True

        # ── Diagnose CUDA ──
        cuda_available = False
        cuda_reason = "unknown"

        try:
            import torch
            torch_cuda = torch.cuda.is_available()
            torch_build = 'CUDA' if torch_cuda else 'CPU-ONLY'
            log.log_stage('AUDIO', f'PyTorch {torch.__version__} ({torch_build})')
            if torch_cuda:
                gpu_name = torch.cuda.get_device_name(0)
                vram_gb = torch.cuda.get_device_properties(0).total_mem / 1073741824
                log.log_stage('AUDIO', f'GPU: {gpu_name} ({vram_gb:.1f} GB)')
            else:
                log.log_stage('AUDIO',
                    '*** PyTorch is CPU-only. Batched transcription will fail. ***\n'
                    '  FIX: pip install torch --index-url https://download.pytorch.org/whl/cu121')
        except Exception:
            pass

        try:
            import ctranslate2
            try:
                cuda_types = ctranslate2.get_supported_compute_types('cuda')
                if cuda_types:
                    cuda_available = True
                    cuda_reason = "ctranslate2 CUDA OK"
                    log.log_stage('AUDIO', f'CTranslate2 CUDA: {cuda_types}')
                else:
                    cuda_reason = "ctranslate2 no CUDA"
                    log.log_stage('AUDIO',
                        'CTranslate2 has no CUDA support. Fix: pip install ctranslate2 --force-reinstall')
            except Exception as e:
                cuda_reason = f"ctranslate2 error: {e}"
                log.log_stage('AUDIO', f'CTranslate2 CUDA check failed: {e}')
        except ImportError:
            try:
                import torch
                if torch.cuda.is_available():
                    cuda_available = True
                    cuda_reason = "torch CUDA"
            except Exception:
                pass

        log.log_stage('AUDIO', f'CUDA: available={cuda_available}, reason={cuda_reason}')

        # ── Try loading (CUDA float16 → CUDA int8 → CPU int8) ──
        for tier, device, compute in [
            ('CUDA fp16', 'cuda', 'float16'),
            ('CUDA int8', 'cuda', 'int8'),
            ('CPU int8', 'cpu', 'int8'),
        ]:
            if device == 'cuda' and not cuda_available:
                continue
            try:
                log.log_stage('AUDIO', f'Loading {self.model_name} on {tier}...')
                self.engine = WhisperModel(
                    self.model_name, device=device, compute_type=compute)
                self.available = True
                self.device_used = f'{device}_{compute}'
                # Cache for reuse
                AudioIntelligence._cached_engine = self.engine
                AudioIntelligence._cached_model_name = self.model_name
                AudioIntelligence._cached_device = self.device_used
                log.log_stage('AUDIO', f'Whisper ready: {tier}')
                return True
            except Exception as e:
                log.log_stage('AUDIO', f'{tier} FAILED: {type(e).__name__}: {str(e)[:150]}')

        # Last resort: try 'base' model on CPU
        if self.model_name != 'base':
            try:
                log.log_stage('AUDIO', 'Trying base model on CPU...')
                self.engine = WhisperModel('base', device='cpu', compute_type='int8')
                self.available = True
                self.model_name = 'base'
                self.device_used = 'cpu_int8_base'
                AudioIntelligence._cached_engine = self.engine
                AudioIntelligence._cached_model_name = 'base'
                AudioIntelligence._cached_device = self.device_used
                log.log_stage('AUDIO', 'Whisper ready: CPU int8 base (lowest quality)')
                return True
            except Exception as e:
                log.log_stage('AUDIO', f'Base model FAILED: {e}')

        log.log_stage('AUDIO', 'ALL Whisper tiers failed')
        return False

    def transcribe(self, video_path: str, duration_ms: int,
                    language: str = 'auto',
                    on_progress: Callable = None) -> dict:
        """Transcribe the video's audio track.
        Optimized for speed: beam_size=1 (greedy), larger batch_size."""
        if not self.available:
            return {'speech_active': {}, 'segments': [], 'language': ''}

        log = get_logger()
        log.start_timer('transcribe')

        whisper_lang = None if language in ('auto', '', None) else language

        try:
            import tempfile
            audio_path = tempfile.mktemp(suffix='.wav')
            log.log_stage('AUDIO', f'Extracting audio from {os.path.basename(video_path)}...')
            result = subprocess.run([
                'ffmpeg', '-y', '-i', video_path,
                '-vn', '-ac', '1', '-ar', '16000', '-c:a', 'pcm_s16le',
                audio_path
            ], capture_output=True, timeout=120)

            if not os.path.exists(audio_path):
                log.log_error('AUDIO', f'Audio extraction failed (exit={result.returncode})')
                return {'speech_active': {}, 'segments': [], 'language': ''}

            audio_size = os.path.getsize(audio_path)
            log.log_stage('AUDIO', f'Audio extracted: {audio_size/1048576:.1f} MB')
            log.log_stage('AUDIO', f'Transcribing with {self.model_name} ({self.device_used})...'
                           f' language={whisper_lang or "auto"}')

            # Transcription parameters:
            #   beam_size=5 (better accuracy — captures ~5-8% more words than greedy)
            #   batch_size=16 (reduced from 24 to compensate for beam memory)
            #   vad min_silence=300ms (catches brief pauses within sentences)
            #   no_speech_threshold=0.5 (lower = less likely to skip quiet speech)
            #   condition_on_previous_text=True (improves coherence across segments)
            #   word_timestamps=True (per-word timing for subtitle + reframing)
            try:
                from faster_whisper import BatchedInferencePipeline
                batched = BatchedInferencePipeline(model=self.engine)
                segments_iter, info = batched.transcribe(
                    audio_path, batch_size=16,
                    language=whisper_lang,
                    beam_size=5, vad_filter=True,
                    vad_parameters={
                        "min_silence_duration_ms": 300,
                        "speech_pad_ms": 200,
                    },
                    word_timestamps=True,
                    condition_on_previous_text=True,
                    no_speech_threshold=0.5,
                )
                log.log_stage('AUDIO', 'Using batched inference (batch=16, beam=5)')
            except Exception as e:
                err_str = str(e)
                log.log_stage('AUDIO', f'Batched inference failed: {err_str[:120]}')
                if 'cublas' in err_str.lower() or 'cuda' in err_str.lower():
                    log.log_stage('AUDIO',
                        'FIX: Install CUDA PyTorch for 4x faster transcription:\n'
                        '  pip install torch --index-url https://download.pytorch.org/whl/cu121\n'
                        '  (Your PyTorch is CPU-only but CTranslate2 has CUDA)')
                log.log_stage('AUDIO', 'Falling back to sequential transcription (slower)')
                segments_iter, info = self.engine.transcribe(
                    audio_path, language=whisper_lang,
                    beam_size=5, vad_filter=True,
                    vad_parameters={
                        "min_silence_duration_ms": 300,
                        "speech_pad_ms": 200,
                    },
                    word_timestamps=True,
                    condition_on_previous_text=True,
                    no_speech_threshold=0.5,
                )

            duration_sec = float(getattr(info, 'duration', 0)) or duration_ms / 1000
            language = getattr(info, 'language', 'unknown')

            segments = []
            speech_active = {}
            last_log_pct = 0
            transcribe_start = _time.monotonic()

            # ── TACT: Hallucination detection constants ──
            _BOILERPLATE = {
                'thank you for watching', 'thanks for watching',
                'please subscribe', 'like and subscribe',
                "don't forget to subscribe", 'see you in the next video',
                'bye bye', 'thanks for listening', 'music playing',
                'music', 'applause', 'subtitles by', 'captions by',
                'thank you', 'thanks', 'the end',
            }

            for seg in segments_iter:
                start_ms = int(seg.start * 1000)
                end_ms = int(seg.end * 1000)

                text = seg.text.strip()
                no_speech_prob = getattr(seg, 'no_speech_prob', 0.0) or 0.0

                # ── TACT: Hallucination filter ──
                is_hallucination = False

                # 1. Boilerplate blocklist
                if text.lower().rstrip('.!,') in _BOILERPLATE:
                    is_hallucination = True

                # 2. High no_speech_prob + text present → likely hallucination
                if no_speech_prob > 0.7 and text:
                    is_hallucination = True

                # 3. Repetition detection: same phrase repeating 3+ times
                if text and len(text) > 20:
                    words_list = text.lower().split()
                    if len(words_list) >= 6:
                        # Check for repeating patterns of 2-4 words
                        for plen in range(2, 5):
                            if len(words_list) >= plen * 3:
                                pattern = tuple(words_list[:plen])
                                repeats = 0
                                for i in range(0, len(words_list) - plen + 1, plen):
                                    if tuple(words_list[i:i + plen]) == pattern:
                                        repeats += 1
                                if repeats >= 3:
                                    is_hallucination = True
                                    break

                # Extract word-level timestamps if available
                words = []
                if hasattr(seg, 'words') and seg.words:
                    for w in seg.words:
                        word_conf = getattr(w, 'probability', None)
                        if word_conf is None:
                            word_conf = getattr(w, 'confidence', 1.0) or 1.0
                        words.append({
                            'word': w.word.strip() if hasattr(w, 'word') else str(w).strip(),
                            'start': round(getattr(w, 'start', seg.start), 3),
                            'end': round(getattr(w, 'end', seg.end), 3),
                            'confidence': round(float(word_conf), 3),
                        })

                seg_entry = {
                    'start_sec': round(seg.start, 3),
                    'end_sec': round(seg.end, 3),
                    'text': text,
                    'words': words,
                    'is_hallucination': is_hallucination,
                    'no_speech_prob': round(no_speech_prob, 3),
                }
                segments.append(seg_entry)

                # Align to 100ms grid for speech_active (backwards compat)
                if not is_hallucination:
                    aligned_start = (start_ms // 100) * 100
                    aligned_end = end_ms + 100
                    for t in range(aligned_start, aligned_end, 100):
                        speech_active[t] = True

                if on_progress and duration_sec > 0:
                    on_progress(min(1.0, seg.end / duration_sec))

                if duration_sec > 0:
                    pct = int(seg.end / duration_sec * 100)
                    if pct >= last_log_pct + 25:
                        elapsed_so_far = _time.monotonic() - transcribe_start
                        remaining = (elapsed_so_far / max(0.01, seg.end / duration_sec)) - elapsed_so_far
                        log.log_stage('AUDIO',
                            f'  Transcribing {pct}% — {len(segments)} segments, '
                            f'{elapsed_so_far:.1f}s elapsed, ~{remaining:.0f}s remaining')
                        last_log_pct = pct

            # ── TACT: Build Coverage Ledger ──
            ledger = CoverageLedger(bin_width_ms=20, duration_ms=int(duration_sec * 1000))

            # Initialize all bins as uncovered
            for t in range(0, int(duration_sec * 1000), 20):
                ledger.bins[t] = LedgerBin(status='uncovered')

            # Claim bins from segments
            hallucinated_count = 0
            low_conf_count = 0
            for seg_entry in segments:
                seg_start = int(seg_entry['start_sec'] * 1000)
                seg_end = int(seg_entry['end_sec'] * 1000)

                if seg_entry.get('is_hallucination'):
                    # Quarantine hallucinated bins
                    hallucinated_count += 1
                    for t in range(seg_start, seg_end, 20):
                        if t in ledger.bins:
                            ledger.bins[t] = LedgerBin(
                                status='quarantined',
                                text=seg_entry['text'][:30],
                                source='whisper_primary',
                                confidence=0.0,
                            )
                    continue

                # Word-level bin claiming (more precise)
                if seg_entry.get('words'):
                    for w in seg_entry['words']:
                        w_start = int(w['start'] * 1000)
                        w_end = int(w['end'] * 1000)
                        conf = w.get('confidence', 1.0)
                        status = 'covered_speech' if conf >= 0.4 else 'low_confidence'
                        if conf < 0.4:
                            low_conf_count += 1
                        for t in range(w_start, w_end, 20):
                            if t in ledger.bins:
                                ledger.bins[t] = LedgerBin(
                                    status=status,
                                    text=w.get('word', ''),
                                    source='whisper_primary',
                                    confidence=conf,
                                )
                else:
                    # Segment-level claiming (no word timestamps)
                    for t in range(seg_start, seg_end, 20):
                        if t in ledger.bins:
                            ledger.bins[t] = LedgerBin(
                                status='covered_speech',
                                text=seg_entry['text'][:20],
                                source='whisper_primary',
                                confidence=0.7,
                            )

            # Label remaining uncovered bins as silence
            silence_count = 0
            for t, b in ledger.bins.items():
                if b.status == 'uncovered':
                    ledger.bins[t] = LedgerBin(
                        status='covered_silence',
                        source='inferred',
                        confidence=0.8,
                        event_type='silence',
                    )
                    silence_count += 1

            # Build audio_events from high no_speech_prob segments
            # (lightweight event inference — YAMNet integration is Phase 4)
            audio_events = {}
            for seg_entry in segments:
                if seg_entry.get('no_speech_prob', 0) > 0.6 and not seg_entry.get('is_hallucination'):
                    seg_start = int(seg_entry['start_sec'] * 1000)
                    seg_end = int(seg_entry['end_sec'] * 1000)
                    for t in range(seg_start, seg_end, 100):
                        audio_events[t] = 'noise'
                        # Update ledger bin event_type
                        bin_key = (t // 20) * 20
                        if bin_key in ledger.bins:
                            ledger.bins[bin_key].event_type = 'noise'

            report = ledger.coverage_report()

            try:
                os.remove(audio_path)
            except Exception:
                pass

            elapsed = log.stop_timer('transcribe')
            speed_ratio = duration_sec / max(0.01, elapsed)

            # Filter hallucinations from the segment list for downstream consumers
            clean_segments = [s for s in segments if not s.get('is_hallucination')]

            log.log_stage('AUDIO',
                f'Transcription complete: {len(clean_segments)} segments '
                f'({hallucinated_count} hallucinations quarantined, '
                f'{low_conf_count} low-confidence words), '
                f'language={language}, {elapsed:.1f}s ({speed_ratio:.1f}x realtime)',
                speech_seconds=round(len(speech_active) * 0.1, 1),
                coverage=f'{report["coverage_ratio"]:.1%}')

            if on_progress:
                on_progress(1.0)

            return {
                'speech_active': speech_active,
                'segments': clean_segments,
                'language': language,
                'coverage_ledger': ledger,
                'audio_events': audio_events,
            }

        except Exception as e:
            log.log_error('AUDIO', f'Transcription failed: {e}')
            return {'speech_active': {}, 'segments': [], 'language': ''}

    def whisper_translate(self, video_path: str, source_lang: str = None,
                          on_progress=None) -> List[dict]:
        """Direct audio→English translation using Whisper's native translate task.

        This bypasses the two-step error amplification problem:
          BAD:  ja audio → Whisper(ja text) → Google(en text)  [errors × errors]
          GOOD: ja audio → Whisper(en text directly)           [single step]

        Whisper's translate task is trained on multilingual audio→English pairs.
        It handles proper nouns better because it hears the audio directly
        rather than trying to transcribe Japanese text first (where names
        like ゼクス become "Z/X" and then Google translates that literally).

        Returns: [{start_sec, end_sec, text, words}] in English
        """
        log = get_logger()

        if not self.engine:
            log.log_stage('TRANSLATE',
                'Whisper not loaded — cannot use native translate')
            return []

        # Extract audio
        import subprocess as _sp
        import tempfile as _tf
        audio_path = os.path.join(_tf.gettempdir(), 'clipai_translate_audio.wav')
        try:
            _sp.run(['ffmpeg', '-y', '-i', video_path,
                     '-vn', '-acodec', 'pcm_s16le', '-ar', '16000', '-ac', '1',
                     audio_path],
                    capture_output=True, timeout=120)
        except Exception as e:
            log.log_error('TRANSLATE', f'Audio extraction failed: {e}')
            return []

        log.log_stage('TRANSLATE',
            f'Whisper native translate: {source_lang or "auto"} → en '
            f'(direct audio→English, single-step)')

        try:
            # Use the same model but with task="translate"
            whisper_lang = source_lang if source_lang and source_lang != 'auto' else None

            try:
                from faster_whisper import BatchedInferencePipeline
                batched = BatchedInferencePipeline(model=self.engine)
                segments_iter, info = batched.transcribe(
                    audio_path, batch_size=16,
                    language=whisper_lang,
                    task='translate',  # ← the key difference
                    beam_size=5, vad_filter=True,
                    vad_parameters={
                        "min_silence_duration_ms": 300,
                        "speech_pad_ms": 200,
                    },
                    word_timestamps=True,
                    condition_on_previous_text=True,
                    no_speech_threshold=0.5,
                )
            except Exception:
                # Fallback to sequential
                segments_iter, info = self.engine.transcribe(
                    audio_path, language=whisper_lang,
                    task='translate',
                    beam_size=5, vad_filter=True,
                    word_timestamps=True,
                    condition_on_previous_text=True,
                )

            segments = []
            for seg in segments_iter:
                words = []
                if hasattr(seg, 'words') and seg.words:
                    for w in seg.words:
                        words.append({
                            'word': w.word.strip() if hasattr(w, 'word') else str(w).strip(),
                            'start': round(getattr(w, 'start', seg.start), 3),
                            'end': round(getattr(w, 'end', seg.end), 3),
                        })
                segments.append({
                    'start_sec': round(seg.start, 3),
                    'end_sec': round(seg.end, 3),
                    'text': seg.text.strip(),
                    'words': words,
                })

                if on_progress and info.duration > 0:
                    on_progress(min(1.0, seg.end / info.duration))

            log.log_stage('TRANSLATE',
                f'Whisper translate complete: {len(segments)} segments '
                f'(direct {source_lang or "auto"} → en)')

            return segments

        except Exception as e:
            log.log_error('TRANSLATE', f'Whisper translate failed: {e}')
            return []
        finally:
            try:
                os.remove(audio_path)
            except Exception:
                pass


class SpeakerDiarizer:
    """
    Audio-based speaker diarization using pyannote.audio.

    Extracts the audio track from the video, runs speaker segmentation,
    and produces a timeline of who is speaking when (SPEAKER_00, SPEAKER_01, etc.)

    Requires: pip install pyannote.audio torch torchaudio
    Falls back gracefully if unavailable — the reframer still works,
    just without audio-driven speaker identification.
    """

    def __init__(self):
        self.available = False
        self.pipeline = None

    def try_load(self) -> bool:
        """Attempt to load the diarization pipeline."""
        log = get_logger()
        try:
            from pyannote.audio import Pipeline as PyannotePipeline
            import torch

            # Use the pretrained pipeline (requires accepting HF terms)
            # Falls back to a simpler approach if HF token isn't set
            hf_token = os.environ.get('HF_TOKEN') or os.environ.get('HUGGINGFACE_TOKEN')
            if hf_token:
                self.pipeline = PyannotePipeline.from_pretrained(
                    "pyannote/speaker-diarization-3.1",
                    use_auth_token=hf_token)
                if torch.cuda.is_available():
                    self.pipeline.to(torch.device("cuda"))
                self.available = True
                log.log_stage('PERCEIVE', 'Speaker diarization: pyannote 3.1 loaded (GPU)'
                              if torch.cuda.is_available()
                              else 'Speaker diarization: pyannote 3.1 loaded (CPU)')
            else:
                log.log_stage('PERCEIVE',
                    'Speaker diarization: HF_TOKEN not set. '
                    'Set HF_TOKEN env var with a Hugging Face token that has '
                    'accepted pyannote/speaker-diarization-3.1 terms. '
                    'Falling back to mouth-motion heuristic.')
                return False

        except ImportError:
            log.log_stage('PERCEIVE',
                'Speaker diarization unavailable (pip install pyannote.audio). '
                'Using mouth-motion heuristic instead.')
        except Exception as e:
            log.log_stage('PERCEIVE', f'Speaker diarization failed to load: {str(e)[:150]}')
        return self.available

    def diarize(self, video_path: str, duration_ms: int) -> Dict[int, str]:
        """Run diarization on the video's audio track.
        Returns {time_ms: speaker_id} at 200ms resolution."""
        if not self.available:
            return {}

        log = get_logger()
        log.start_timer('diarize')

        try:
            # Extract audio to temp WAV
            import tempfile
            audio_path = tempfile.mktemp(suffix='.wav')
            subprocess.run([
                'ffmpeg', '-y', '-i', video_path,
                '-vn', '-acodec', 'pcm_s16le', '-ar', '16000', '-ac', '1',
                audio_path
            ], capture_output=True, timeout=120)

            if not os.path.exists(audio_path):
                log.log_error('PERCEIVE', 'Audio extraction failed')
                return {}

            # Run diarization
            diarization = self.pipeline(audio_path)

            # Convert to timeline at 200ms resolution
            timeline = {}
            for turn, _, speaker in diarization.itertracks(yield_label=True):
                start_ms = int(turn.start * 1000)
                end_ms = int(turn.end * 1000)
                for t in range(start_ms, end_ms, 200):
                    timeline[t] = speaker

            # Cleanup
            try:
                os.remove(audio_path)
            except Exception:
                pass

            elapsed = log.stop_timer('diarize')
            n_speakers = len(set(timeline.values()))
            log.log_stage('PERCEIVE', f'Diarization complete: {n_speakers} speakers found',
                           elapsed_sec=round(elapsed, 2),
                           segments=len(timeline))
            return timeline

        except Exception as e:
            log.log_error('PERCEIVE', f'Diarization failed: {e}')
            return {}


class Perceiver:
    """
    Stage 1: Extract faces, scenes, motion from video.

    Face detection: DNN ResNet-10 SSD (auto-downloaded, ~50x more accurate
    than Haar cascades). Falls back to Haar if model download fails.

    Performance:
      - SEEK to sample frames (skip non-analyzed frames)
      - Downscale to 640px for detection, scale coords back
      - Frame differencing for motion + spatial hotspot
      - Temporal smoothing + persistent track IDs
    """

    def __init__(self, video_path: str, sample_fps: float = 5.0,
                 source_language: str = 'auto'):
        self.path = video_path
        self.sample_fps = sample_fps
        self.source_language = source_language
        self.cancelled = False

        # Tiered face detector: YOLO → DNN → Haar
        self.face_detector = FaceDetector()

        # Audio intelligence: Whisper transcription for speech detection
        self.audio_intel = AudioIntelligence()

        # Speaker diarization (optional — needs pyannote + HF token)
        self.diarizer = SpeakerDiarizer()

        # Track state
        self._next_track_id = 0
        self._active_tracks: List[dict] = []
        self._prev_gray_for_motion = None
        self._prev_frame_for_face_motion = None

    def run(self, on_progress: Callable = None) -> PerceptionResult:
        log = get_logger()
        log.start_timer('perceive')
        log.log_stage('PERCEIVE', f'Starting analysis: {self.path}',
                       sample_fps=self.sample_fps)

        cap = cv2.VideoCapture(self.path)
        if not cap.isOpened():
            log.log_error('PERCEIVE', f'Cannot open: {self.path}')
            raise FileNotFoundError(f"Cannot open: {self.path}")

        r = PerceptionResult()
        r.fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        r.src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        r.src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        r.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        r.duration_ms = int(r.total_frames / r.fps * 1000)

        log.log_stage('PERCEIVE', f'Source: {r.src_w}x{r.src_h} @ {r.fps:.1f}fps, '
                       f'{r.total_frames} frames, {r.duration_ms/1000:.1f}s')
        log.log_stage('PERCEIVE', f'Face detector: {self.face_detector.tier}')

        # Detection resolution: scale down for speed, but keep enough pixels
        # to resolve small faces on high-res sources. 720p/1080p → 640px wide,
        # 1440p+ → 960px wide, 4K+ → 1280px wide. The extra pixels matter
        # most for tiled and YOLO-assisted YuNet passes.
        if r.src_w >= 3840:
            target_det_w = 1280
        elif r.src_w >= 2560:
            target_det_w = 960
        else:
            target_det_w = 640
        det_scale = min(1.0, float(target_det_w) / r.src_w)
        det_w = int(r.src_w * det_scale)
        det_h = int(r.src_h * det_scale)
        log.log_stage('PERCEIVE', f'Detection resolution: {det_w}x{det_h} '
                       f'(scale {det_scale:.2f}x)')

        # Min/max face sizes at detection resolution
        min_face = max(20, int(det_w * 0.04))
        max_face = int(det_w * 0.80)

        # Compute which frames to sample (seek directly to them)
        sample_interval_ms = 1000.0 / self.sample_fps
        sample_times_ms = []
        t = 0.0
        while t < r.duration_ms:
            sample_times_ms.append(int(t))
            t += sample_interval_ms
        total_samples = len(sample_times_ms)
        log.log_stage('PERCEIVE', f'Will analyze {total_samples} samples '
                       f'({self.sample_fps} fps, every {sample_interval_ms:.0f}ms)')

        prev_gray_small = None
        prev_hist = None
        recent_raw: List[List[dict]] = []
        self._prev_hotspot_cx = None
        self._prev_hotspot_cy = None

        # ════════════════════════════════════════════════════════════════
        #  YOLO-World Auto-Discovery Pass
        #  Sample a few frames, run YOLO-World with a broad vocabulary,
        #  identify what's actually in the video, then narrow the vocab
        #  to just those classes for the full analysis.
        #
        #  Like a human editor watching 30 seconds to understand:
        #  "this is about marbles" or "this is a mecha anime"
        # ════════════════════════════════════════════════════════════════
        if (self.face_detector._yolo_model is not None
                and hasattr(self.face_detector, '_yolo_classes')
                and self.face_detector._yolo_classes):

            # Broad discovery vocabulary — covers all common subjects
            _DISCOVERY_VOCAB = [
                # People
                "person", "head", "face", "character", "child",
                # Vehicles
                "car", "truck", "bus", "motorcycle", "bicycle",
                "boat", "airplane", "train", "spacecraft",
                # Animals
                "dog", "cat", "bird", "horse", "fish", "animal",
                # Objects
                "ball", "marble", "toy", "bottle", "cup", "phone",
                "book", "bag", "box", "food",
                # Equipment / tech
                "camera", "microphone", "instrument", "computer", "screen",
                # Anime / gaming
                "robot", "mecha", "weapon", "sword", "gun", "armor", "helmet",
                # Nature / structures
                "tree", "flower", "building", "sign",
                # Sports
                "goal", "net", "racket",
                # Background surfaces with face-like content (false positive suppression)
                "painting", "poster", "picture", "frame", "artwork", "display",
            ]

            try:
                # Sample 8 evenly-spaced frames for discovery
                discovery_times = []
                for di in range(8):
                    dt = int(r.duration_ms * (di + 1) / 9)
                    discovery_times.append(dt)

                # Set broad vocab for discovery
                self.face_detector._yolo_model.set_classes(_DISCOVERY_VOCAB)

                class_counts = {}
                class_confs = {}

                # Save and hide CUDA for YOLO CPU inference
                _disco_cuda = os.environ.get('CUDA_VISIBLE_DEVICES')
                os.environ['CUDA_VISIBLE_DEVICES'] = ''

                for dt in discovery_times:
                    cap.set(cv2.CAP_PROP_POS_MSEC, dt)
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        continue

                    # Resize for speed
                    if frame.shape[1] > 640:
                        scale = 640 / frame.shape[1]
                        frame = cv2.resize(frame, (640, int(frame.shape[0] * scale)))

                    try:
                        os.environ['CUDA_VISIBLE_DEVICES'] = ''
                        results = self.face_detector._yolo_model.predict(
                            frame, verbose=False, conf=0.25, max_det=20, device='cpu')
                        for r_det in results:
                            if r_det.boxes is not None:
                                for box in r_det.boxes:
                                    cls_id = int(box.cls[0])
                                    conf_val = float(box.conf[0])
                                    if cls_id < len(_DISCOVERY_VOCAB):
                                        cls_name = _DISCOVERY_VOCAB[cls_id]
                                        class_counts[cls_name] = class_counts.get(cls_name, 0) + 1
                                        class_confs[cls_name] = max(
                                            class_confs.get(cls_name, 0), conf_val)
                    except Exception:
                        pass

                # Restore CUDA for other tools
                if _disco_cuda is not None:
                    os.environ['CUDA_VISIBLE_DEVICES'] = _disco_cuda
                elif 'CUDA_VISIBLE_DEVICES' in os.environ:
                    del os.environ['CUDA_VISIBLE_DEVICES']

                # Build final vocab: always include "person" + "head",
                # plus any class detected 2+ times with decent confidence
                final_classes = ["person", "head", "face"]
                for cls_name, count in sorted(class_counts.items(),
                                              key=lambda x: -x[1]):
                    if cls_name in final_classes:
                        continue
                    if count >= 2 or class_confs.get(cls_name, 0) > 0.5:
                        final_classes.append(cls_name)
                    if len(final_classes) >= 15:
                        break

                # Set the narrowed vocab for the full analysis
                self.face_detector._yolo_model.set_classes(final_classes)
                self.face_detector._yolo_classes = final_classes

                discovered = [f"{c}({class_counts.get(c, 0)})"
                             for c in final_classes if c in class_counts]
                log.log_stage('PERCEIVE',
                    f'YOLO-World auto-discovery: found {len(class_counts)} object types '
                    f'in 8 sample frames → tracking: {", ".join(discovered) or "person, head, face (defaults)"}')

                # Reset video position
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

            except Exception as e:
                log.log_stage('PERCEIVE',
                    f'Auto-discovery failed: {e}. Using default classes.')
                # Reset video position
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        for i, time_ms in enumerate(sample_times_ms):
            if self.cancelled:
                break

            # Smart frame reading: sequential read when samples are close together,
            # seek only when jumping more than 5 frames ahead
            target_frame = int(time_ms / 1000.0 * r.fps)
            current_pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
            gap = target_frame - current_pos

            if gap < 0 or gap > 5:
                # Need to seek — we're behind or too far ahead
                cap.set(cv2.CAP_PROP_POS_FRAMES, min(target_frame, r.total_frames - 1))
            elif gap > 1:
                # Skip a few frames by grabbing without decoding
                for _ in range(gap - 1):
                    cap.grab()

            ret, frame = cap.read()
            if not ret:
                continue

            # Downscale ONCE — INTER_LINEAR is 2x faster than INTER_AREA
            # and visually identical at this scale ratio
            small_bgr = cv2.resize(frame, (det_w, det_h), interpolation=cv2.INTER_LINEAR)
            gray_small = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)

            # ── Face detection at low res ──
            raw_faces = self._detect_faces_fast(
                gray_small, small_bgr, min_face, max_face, det_w, det_h, det_scale)

            # Temporal smoothing
            recent_raw.append(raw_faces)
            if len(recent_raw) > 4:
                recent_raw.pop(0)
            confirmed = self._temporal_filter(recent_raw)

            # Track assignment
            tracked = self._assign_tracks(confirmed, time_ms)
            r.face_timeline[time_ms] = tracked

            # ── Scene cuts (histogram at low res — very fast) ──
            hist = cv2.calcHist([gray_small], [0], None, [32], [0, 256])
            cv2.normalize(hist, hist)
            if prev_hist is not None:
                diff = cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA)
                if diff > 0.35:
                    r.scene_cuts.append(time_ms)
                    # Nonhuman subject positions from the previous scene
                    # don't apply after a cut — reset the spatial cache.
                    self.face_detector.clear_nonhuman_cache()
            prev_hist = hist.copy()

            # ── Motion (vectorized frame diff + hotspot + weighted centroid) ──
            if prev_gray_small is not None:
                diff_frame = cv2.absdiff(prev_gray_small, gray_small)
                motion_mag = float(np.mean(diff_frame)) / 255.0 * 10.0
                r.motion_timeline[time_ms] = motion_mag

                # Vectorized motion hotspot: reshape into grid, sum each cell
                grid_rows, grid_cols = 3, 6
                cell_h = det_h // grid_rows
                cell_w = det_w // grid_cols
                # Crop to exact grid size
                cropped_diff = diff_frame[:cell_h * grid_rows, :cell_w * grid_cols]
                # Reshape into (grid_rows, cell_h, grid_cols, cell_w) and mean over cells
                grid = cropped_diff.reshape(grid_rows, cell_h, grid_cols, cell_w)
                cell_means = grid.mean(axis=(1, 3))  # (grid_rows, grid_cols)
                best_idx = np.argmax(cell_means)
                best_gy, best_gx = divmod(best_idx, grid_cols)
                best_intensity = float(cell_means[best_gy, best_gx])

                # Weighted centroid — center of mass of all motion, not just argmax.
                # More stable than argmax for distributed motion (e.g. camera pan).
                total_motion = float(cell_means.sum())
                if total_motion > 0.1:
                    gy_indices, gx_indices = np.mgrid[0:grid_rows, 0:grid_cols]
                    centroid_gx = float(np.sum(gx_indices * cell_means)) / total_motion
                    centroid_gy = float(np.sum(gy_indices * cell_means)) / total_motion
                    centroid_cx = int((centroid_gx + 0.5) * cell_w / det_scale)
                    centroid_cy = int((centroid_gy + 0.5) * cell_h / det_scale)
                else:
                    centroid_cx = int((best_gx + 0.5) * cell_w / det_scale)
                    centroid_cy = int((best_gy + 0.5) * cell_h / det_scale)

                # EMA smooth the hotspot to prevent frame-to-frame jumping
                # Dynamic alpha: high motion = more responsive tracking
                raw_cx = centroid_cx
                raw_cy = centroid_cy
                motion_intensity = best_intensity / 255.0
                alpha_hs = min(0.7, 0.25 + motion_intensity * 0.8)  # 0.25–0.70
                if hasattr(self, '_prev_hotspot_cx') and self._prev_hotspot_cx is not None:
                    raw_cx = int(alpha_hs * centroid_cx + (1 - alpha_hs) * self._prev_hotspot_cx)
                    raw_cy = int(alpha_hs * centroid_cy + (1 - alpha_hs) * self._prev_hotspot_cy)
                self._prev_hotspot_cx = raw_cx
                self._prev_hotspot_cy = raw_cy

                r.motion_hotspot[time_ms] = {
                    'cx': raw_cx,
                    'cy': raw_cy,
                    'intensity': round(best_intensity / 255.0, 4),
                }

            # ── Non-face subject tracking (YOLO-World + saliency) ──
            # When no face is detected, use YOLO-World for subject detection.
            # Throttled to every 4th sample (1.25fps) because YOLO-World on
            # CPU is ~3x slower than yolov8n. Between samples, reuse the last
            # known person detections (subjects don't teleport in 800ms).
            has_faces = bool(tracked)

            if not has_faces:
                # Run YOLO-World every 4th sample, reuse last result between
                run_yolo_this_frame = (i % 4 == 0) or not hasattr(self, '_last_person_bboxes')
                if run_yolo_this_frame and self.face_detector._yolo_model is not None:
                    person_bboxes = self.face_detector._get_person_bboxes(small_bgr)
                    self._last_person_bboxes = person_bboxes
                    self._last_person_time = time_ms
                else:
                    # Reuse last detection if recent (< 1 second old)
                    person_bboxes = getattr(self, '_last_person_bboxes', [])
                    last_t = getattr(self, '_last_person_time', 0)
                    if time_ms - last_t > 1000:
                        person_bboxes = []  # too old, don't reuse
                if person_bboxes:
                    persons = []
                    for px1, py1, px2, py2 in person_bboxes:
                        pw, ph = px2 - px1, py2 - py1
                        # Scale back to source resolution
                        sx1 = int(px1 / det_scale)
                        sy1 = int(py1 / det_scale)
                        sw = int(pw / det_scale)
                        sh = int(ph / det_scale)
                        persons.append({
                            'x': sx1, 'y': sy1, 'w': sw, 'h': sh,
                            'cx': sx1 + sw // 2, 'cy': sy1 + sh // 2,
                            'area': sw * sh,
                        })
                    r.person_timeline[time_ms] = persons

                # Spectral residual saliency (pure numpy, ~2ms per frame)
                # Finds the most "visually unexpected" region — works for any
                # content type without genre-specific tuning.
                if not person_bboxes:
                    try:
                        # Spectral residual: FFT → log amplitude → smooth → residual → IFFT
                        sal_size = 128  # higher res = better object localization
                        sal_gray = cv2.resize(gray_small, (sal_size, sal_size))
                        sal_f = np.fft.fft2(sal_gray.astype(np.float32))
                        log_amp = np.log(np.abs(sal_f) + 1e-5)
                        phase = np.angle(sal_f)
                        # Smooth the log amplitude spectrum
                        kernel = np.ones((3, 3)) / 9.0
                        smooth_amp = cv2.filter2D(log_amp, -1, kernel)
                        # Spectral residual = original - smoothed
                        residual = log_amp - smooth_amp
                        # Reconstruct saliency map from residual
                        sal_complex = np.exp(residual + 1j * phase)
                        sal_map = np.abs(np.fft.ifft2(sal_complex)) ** 2
                        sal_map = cv2.GaussianBlur(sal_map.astype(np.float32), (7, 7), 3.0)
                        # Normalize
                        sal_max = sal_map.max()
                        if sal_max > 0:
                            sal_map /= sal_max
                        # ── Text/watermark saliency suppression ──
                        # Bottom 15%: subtitles, watermarks, channel logos
                        # Top 5%: letterbox bars, UI chrome
                        # Text has high edge energy that attracts the saliency
                        # detector, but a camera op ignores it.
                        sh = sal_map.shape[0]
                        sal_map[int(sh * 0.85):, :] *= 0.1   # bottom 15%
                        sal_map[:int(sh * 0.05), :] *= 0.3   # top 5%
                        # Find peak saliency location
                        peak_idx = np.argmax(sal_map)
                        peak_y, peak_x = divmod(peak_idx, sal_size)
                        # Scale to source resolution
                        sal_cx = int(peak_x / sal_size * r.src_w)
                        sal_cy = int(peak_y / sal_size * r.src_h)
                        sal_intensity = float(sal_map[peak_y, peak_x])

                        if sal_intensity > 0.10:
                            r.saliency_hotspot[time_ms] = {
                                'cx': sal_cx, 'cy': sal_cy,
                                'intensity': round(sal_intensity, 4),
                            }
                    except Exception:
                        pass  # Saliency is optional — never crash the pipeline

            prev_gray_small = gray_small  # cvtColor creates new array each iteration

            if on_progress and i % 20 == 0:
                on_progress(i / total_samples)

            # Periodic progress log every 25%
            if i > 0 and total_samples > 20 and i % (total_samples // 4) == 0:
                pct = int(i / total_samples * 100)
                faces_so_far = sum(1 for t2 in list(r.face_timeline.keys())[:i+1]
                                   if r.face_timeline.get(t2))
                log.log_stage('PERCEIVE',
                    f'  Face detection {pct}%: {faces_so_far} samples with faces '
                    f'({i+1}/{total_samples} processed)')

        cap.release()
        if on_progress:
            on_progress(1.0)

        # Face detection summary
        total_face_samples = sum(1 for faces in r.face_timeline.values() if faces)
        total_faces_detected = sum(len(faces) for faces in r.face_timeline.values())
        unique_tracks = set()
        track_sample_counts = {}
        for faces in r.face_timeline.values():
            for f in faces:
                tid = f.get('track_id', -1)
                if tid >= 0:
                    unique_tracks.add(tid)
                    track_sample_counts[tid] = track_sample_counts.get(tid, 0) + 1

        log.log_stage('PERCEIVE',
            f'Face detection complete:\n'
            f'  Total samples: {len(r.face_timeline)}\n'
            f'  Samples with faces: {total_face_samples} '
            f'({total_face_samples*100//max(1,len(r.face_timeline))}%)\n'
            f'  Total detections: {total_faces_detected}\n'
            f'  Unique tracks: {len(unique_tracks)}\n'
            f'  Scene cuts: {len(r.scene_cuts)}\n'
            f'  Detector tier: {self.face_detector.tier}')

        # Log each track's stats
        if track_sample_counts:
            for tid in sorted(track_sample_counts.keys()):
                count = track_sample_counts[tid]
                log.log_stage('PERCEIVE',
                    f'  Track {tid}: {count} samples '
                    f'({count*100//max(1,len(r.face_timeline))}% of video)')

        # ── Track consolidation across scene cuts ──
        # Merge fragmented tracks that are clearly the same person
        self._consolidate_tracks_across_cuts(r)

        # ── Audio intelligence (Whisper transcription) ──
        if self.audio_intel.try_load():
            audio_result = self.audio_intel.transcribe(
                self.path, r.duration_ms,
                language=self.source_language,
                on_progress=on_progress)
            r.speech_active = audio_result.get('speech_active', {})
            r.transcript_segments = audio_result.get('segments', [])
            r.detected_language = audio_result.get('language', '')
            r.coverage_ledger = audio_result.get('coverage_ledger')
            r.audio_events = audio_result.get('audio_events', {})

        # ── Speaker diarization (audio-based) ──
        if self.diarizer.try_load():
            r.speaker_timeline = self.diarizer.diarize(self.path, r.duration_ms)

            # Link tracks to speakers: for each tracked face, find which speaker
            # is active at the times when that face has the most mouth motion
            if r.speaker_timeline:
                self._link_tracks_to_speakers(r)

        # ── Spatial pseudo-diarization (fallback when pyannote unavailable) ──
        # If real diarization didn't produce results, cluster tracks by spatial
        # position to build a pseudo track_speaker_map for speaker lock
        if not r.track_speaker_map:
            self._build_spatial_speakers(r)

        # ── Audio-visual correlation for speaker identification ──
        # Extract per-100ms RMS energy from the audio track, then correlate
        # each face track's mouth-motion time series with the audio energy.
        # The track with the highest Pearson correlation IS the active speaker.
        # This works without pyannote, without HF tokens — just numpy.
        if r.speech_active and not r.track_speaker_map:
            self._extract_audio_rms(r)
            if r.audio_rms:
                self._correlate_audio_visual(r)

        elapsed = log.stop_timer('perceive')
        total_faces = sum(1 for faces in r.face_timeline.values() if faces)
        log.log_stage('PERCEIVE', 'Analysis complete',
                       elapsed_sec=round(elapsed, 2),
                       face_samples=len(r.face_timeline),
                       samples_with_faces=total_faces,
                       scene_cuts=len(r.scene_cuts),
                       motion_samples=len(r.motion_timeline),
                       source_resolution=f'{r.src_w}x{r.src_h}',
                       detection_resolution=f'{det_w}x{det_h}',
                       source_fps=r.fps,
                       duration_sec=round(r.duration_ms / 1000, 2))

        return r

    def _detect_faces_fast(self, gray, frame_bgr, min_face, max_face,
                       det_w, det_h, scale) -> List[dict]:
        """Detect faces at detection resolution (BGR input, no conversion needed).
        Computes mouth motion from YuNet landmarks (MAR) when available,
        with pixel-diff fallback for non-YuNet detections."""
        raw_faces = self.face_detector.detect(frame_bgr)

        validated = []
        for face in raw_faces:
            fx, fy, fw, fh = face['x'], face['y'], face['w'], face['h']

            if fy + fh > det_h * 0.92 and fh < det_h * 0.12:
                continue

            motion_score = 0.0
            mouth_motion = 0.0

            # ── Landmark-based MAR (Mouth Aspect Ratio) ──
            # YuNet gives us mouth corner coordinates. By tracking how the
            # mouth width and nose-to-mouth distance change frame-to-frame,
            # we get a direct speech signal instead of a noisy pixel-diff
            # proxy. This is scale-invariant and lighting-invariant.
            has_landmarks = 'right_mouth' in face and 'left_mouth' in face and 'nose' in face
            used_landmark_mar = False

            if has_landmarks and self._prev_frame_for_face_motion is not None:
                try:
                    rm = face['right_mouth']
                    lm = face['left_mouth']
                    nose = face['nose']
                    mouth_w = math.sqrt((rm[0]-lm[0])**2 + (rm[1]-lm[1])**2)
                    mouth_mid = ((rm[0]+lm[0])/2, (rm[1]+lm[1])/2)
                    nose_mouth_dist = math.sqrt((nose[0]-mouth_mid[0])**2 +
                                                 (nose[1]-mouth_mid[1])**2)
                    # Normalize by face width for scale invariance
                    norm_mouth_w = mouth_w / max(1, fw)
                    norm_nose_mouth = nose_mouth_dist / max(1, fh)

                    # Compare with previous frame's landmarks for this face region
                    face_key = (fx // max(1, fw // 2), fy // max(1, fh // 2))  # spatial bucket
                    if hasattr(self, '_prev_landmarks') and face_key in self._prev_landmarks:
                        prev_mw, prev_nm = self._prev_landmarks[face_key]
                        # MAR delta: change in mouth width + change in mouth opening
                        mar_delta = abs(norm_mouth_w - prev_mw) + abs(norm_nose_mouth - prev_nm)
                        # Scale to 0-1 range comparable to pixel-diff values
                        # Typical speaking MAR delta is 0.02-0.15
                        mouth_motion = min(1.0, mar_delta * 5.0)
                        used_landmark_mar = True

                    # Store for next frame
                    if not hasattr(self, '_prev_landmarks'):
                        self._prev_landmarks = {}
                    self._prev_landmarks[face_key] = (norm_mouth_w, norm_nose_mouth)
                except (IndexError, ValueError, TypeError):
                    pass

            if self._prev_frame_for_face_motion is not None:
                prev_g = self._prev_frame_for_face_motion
                try:
                    cur_roi = gray[fy:fy+fh, fx:fx+fw]
                    prev_roi = prev_g[fy:fy+fh, fx:fx+fw]
                    if cur_roi.shape == prev_roi.shape and cur_roi.size > 0:
                        target = (96, 96)
                        cur_n = cv2.resize(cur_roi, target,
                                           interpolation=cv2.INTER_LINEAR)
                        prev_n = cv2.resize(prev_roi, target,
                                            interpolation=cv2.INTER_LINEAR)
                        diff = cv2.absdiff(cur_n, prev_n)
                        motion_score = float(np.mean(diff)) / 255.0

                    # Pixel-diff mouth fallback when landmarks unavailable
                    if not used_landmark_mar:
                        mouth_y = fy + int(fh * 0.6)
                        cur_m = gray[mouth_y:fy+fh, fx:fx+fw]
                        prev_m = prev_g[mouth_y:fy+fh, fx:fx+fw]
                        if cur_m.shape == prev_m.shape and cur_m.size > 0:
                            target_m = (64, 24)
                            cur_mn = cv2.resize(cur_m, target_m,
                                                interpolation=cv2.INTER_LINEAR)
                            prev_mn = cv2.resize(prev_m, target_m,
                                                 interpolation=cv2.INTER_LINEAR)
                            diff_m = cv2.absdiff(cur_mn, prev_mn)
                            mouth_motion = float(np.mean(diff_m)) / 255.0
                except (IndexError, ValueError, cv2.error):
                    pass

            self._prev_frame_for_face_motion = gray  # reuse, don't copy

            inv_scale = 1.0 / scale
            src_x = int(fx * inv_scale)
            src_y = int(fy * inv_scale)
            src_w = int(fw * inv_scale)
            src_h = int(fh * inv_scale)

            area_score = (src_w * src_h) / max(1, (det_w * det_h) * inv_scale * inv_scale)
            raw_saliency = area_score * 0.3 + motion_score * 0.3 + mouth_motion * 0.4
            # Weight saliency by detection confidence — faces with reduced
            # confidence (background artwork, failed liveness) get lower saliency
            # throughout the pipeline.
            det_conf = face.get('confidence', 0.5)
            saliency = raw_saliency * max(0.2, det_conf)

            # Compute SFace embedding for track identity matching.
            # Uses detection-resolution coordinates and frame.
            embedding = None
            if hasattr(self, '_embedding_counter'):
                self._embedding_counter += 1
            else:
                self._embedding_counter = 0
            # Sample 1 in 3 faces for embedding (balances speed vs coverage)
            if self._embedding_counter % 3 == 0:
                embedding = self.face_detector.compute_embedding(frame_bgr, face)

            result = {
                'x': src_x, 'y': src_y,
                'w': src_w, 'h': src_h,
                'cx': src_x + src_w // 2,
                'cy': src_y + src_h // 2,
                'area': src_w * src_h,
                'confidence': face.get('confidence', 0.5),
                'motion': round(motion_score, 4),
                'mouth_motion': round(mouth_motion, 4),
                'saliency': round(saliency, 4),
            }
            if embedding is not None:
                result['embedding'] = embedding
            validated.append(result)

        return validated

    def _temporal_filter(self, recent_raw: List[List[dict]]) -> List[dict]:
        """Confirm faces by requiring persistence across multiple recent samples.

        A face is kept only if it has a near-position match in at least one
        of the last few samples. The current sample is the candidate set;
        we look back over recent_raw[:-1] for confirmation.

        Critical: when the previous sample is empty (e.g. right after a
        scene cut), we DO NOT auto-accept the current sample's faces —
        that previously let ghost detections through unfiltered. Instead
        we look further back to find ANY recent confirmation.
        """
        if not recent_raw:
            return []
        current = recent_raw[-1]
        if not current:
            return []

        # Look back at the last 3 samples for confirmation. With 5 fps
        # sampling that's a 600ms window — enough to bridge a single
        # missed detection without letting ghosts through.
        history = recent_raw[-4:-1] if len(recent_raw) >= 4 else recent_raw[:-1]
        prev_pool = []
        for sample in history:
            prev_pool.extend(sample)

        # If we have no history at all (literally the first sample of a
        # video), accept current — there's nothing to compare against.
        if not prev_pool and len(recent_raw) <= 1:
            return current

        # If history exists but is empty (scene cut just happened),
        # require the current sample to have multiple coherent faces
        # before accepting any. Single-face detections after an empty
        # window are the highest-risk false positives.
        if not prev_pool:
            if len(current) < 2:
                return []
            return current

        confirmed = []
        for face in current:
            for pf in prev_pool:
                # Manhattan distance is faster than sqrt and good enough
                dist = abs(face['cx'] - pf['cx']) + abs(face['cy'] - pf['cy'])
                # Slightly tighter linking (was 3.0 face widths) — at
                # 5 fps a face shouldn't move more than ~2 widths between
                # samples unless it's a scene cut, and scene cuts get
                # handled by the no-history branch above.
                if dist < face['w'] * 2.5:
                    confirmed.append(face)
                    break

        return confirmed

    def _assign_tracks(self, faces: List[dict], time_ms: int) -> List[dict]:
        """Assign persistent track IDs via position proximity.
        Uses wider linking and longer gap tolerance to avoid track fragmentation."""
        max_gap_ms = 5000    # 5 seconds before a track expires (was 3s)
        max_link_dist_ratio = 4.0  # 4x face width linking distance (was 2.5x)

        self._active_tracks = [
            t for t in self._active_tracks
            if time_ms - t['last_seen_ms'] < max_gap_ms
        ]

        result = []
        used_tracks = set()

        for face in faces:
            best_track = None
            best_dist = float('inf')
            for track in self._active_tracks:
                if track['id'] in used_tracks:
                    continue
                dist = math.sqrt(
                    (face['cx'] - track['cx'])**2 + (face['cy'] - track['cy'])**2)
                max_dist = max(face['w'], track['w']) * max_link_dist_ratio
                if dist < max_dist and dist < best_dist:
                    best_dist = dist
                    best_track = track

            if best_track:
                track_id = best_track['id']
                # Smooth track position with exponential moving average
                # This prevents the track from jumping on noisy detections
                alpha = 0.6  # 60% new position, 40% old
                best_track.update({
                    'cx': int(face['cx'] * alpha + best_track['cx'] * (1 - alpha)),
                    'cy': int(face['cy'] * alpha + best_track['cy'] * (1 - alpha)),
                    'w': int(face['w'] * alpha + best_track['w'] * (1 - alpha)),
                    'h': int(face['h'] * alpha + best_track['h'] * (1 - alpha)),
                    'last_seen_ms': time_ms,
                })
                used_tracks.add(track_id)
            else:
                track_id = self._next_track_id
                self._next_track_id += 1
                self._active_tracks.append({
                    'id': track_id, 'cx': face['cx'], 'cy': face['cy'],
                    'w': face['w'], 'h': face['h'],
                    'last_seen_ms': time_ms,
                })

            result.append({**face, 'track_id': track_id})

        return result

    def _consolidate_tracks_across_cuts(self, r: PerceptionResult):
        """Merge face tracks that are clearly the same person.

        The tracker creates new track IDs whenever it loses a face for a few
        frames (occlusion, head turn, detection dropout) or when faces are
        close enough to confuse. A 2-person podcast generates 74 tracks
        instead of 2-3.

        Strategy: merge tracks that are spatially close AND never appear in
        the same frame simultaneously. If two tracks occupy the same position
        but are never on screen at the same time, they're the same person
        with fragmented tracking. If they DO appear simultaneously, they're
        definitely different people.

        This replaces the scene-cut-based approach which failed because
        tracks don't actually break at scene cuts — they break from tracker
        confusion between nearby faces."""
        log = get_logger()
        sorted_times = sorted(r.face_timeline.keys())
        if not sorted_times:
            return

        # Build per-track info
        track_info = {}
        track_active_times = {}  # track_id → set of times
        for t in sorted_times:
            for f in r.face_timeline[t]:
                tid = f.get('track_id', -1)
                if tid < 0:
                    continue
                if tid not in track_info:
                    track_info[tid] = {'cxs': [], 'cys': [], 'ws': [], 'count': 0}
                info = track_info[tid]
                info['cxs'].append(f['cx'])
                info['cys'].append(f['cy'])
                info['ws'].append(f['w'])
                info['count'] += 1
                track_active_times.setdefault(tid, set()).add(t)

        if len(track_info) < 2:
            return

        # Compute medians
        for tid, info in track_info.items():
            info['median_cx'] = int(np.median(info['cxs']))
            info['median_cy'] = int(np.median(info['cys']))
            info['median_w'] = int(np.median(info['ws']))

        # Collect per-track SFace embeddings for identity matching
        track_embeddings = {}  # track_id → list of embedding arrays
        for t in sorted_times:
            for f in r.face_timeline[t]:
                tid = f.get('track_id', -1)
                emb = f.get('embedding')
                if tid >= 0 and emb is not None:
                    track_embeddings.setdefault(tid, []).append(emb)

        # Compute representative embedding per track (mean of up to 10 samples)
        track_rep_embedding = {}
        sface_available = False
        for tid, embs in track_embeddings.items():
            if len(embs) >= 2:
                # Use up to 10 embeddings for a robust representative
                sampled = embs[:10]
                rep = np.mean(sampled, axis=0)
                # L2 normalize
                norm = np.linalg.norm(rep)
                if norm > 0:
                    track_rep_embedding[tid] = rep / norm
                    sface_available = True

        if sface_available:
            log.log_stage('PERCEIVE',
                f'SFace embeddings: {len(track_rep_embedding)} tracks with identity vectors')

        # Sort tracks by sample count (descending) — merge small into large
        sorted_tids = sorted(track_info.keys(),
                             key=lambda t: track_info[t]['count'], reverse=True)

        # Greedy merge: for each track, try to merge it into a larger track
        # that has a similar position and no temporal overlap
        merge_map = {}  # small_tid → large_tid

        for i, small_tid in enumerate(sorted_tids):
            if small_tid in merge_map:
                continue
            small = track_info[small_tid]
            small_times = track_active_times[small_tid]

            for large_tid in sorted_tids[:i]:  # only larger tracks
                if large_tid in merge_map:
                    # Chase to canonical
                    canon = large_tid
                    seen = set()
                    while canon in merge_map and canon not in seen:
                        seen.add(canon)
                        canon = merge_map[canon]
                    large_tid = canon

                large = track_info.get(large_tid, None)
                if large is None:
                    continue
                large_times = track_active_times.get(large_tid, set())

                # Check spatial proximity OR embedding similarity
                # SFace embedding match is the primary check — it works even
                # when camera angles change (same person, different position).
                # Spatial proximity is the fallback when embeddings unavailable.
                identity_match = False

                if small_tid in track_rep_embedding and large_tid in track_rep_embedding:
                    # Cosine similarity between representative embeddings
                    sim = float(np.dot(track_rep_embedding[small_tid],
                                       track_rep_embedding[large_tid]))
                    if sim > 0.50:  # same person threshold (0.30 was too loose)
                        identity_match = True

                if not identity_match:
                    # Fall back to spatial proximity: within 3x face width
                    dx = abs(small['median_cx'] - large['median_cx'])
                    dy = abs(small['median_cy'] - large['median_cy'])
                    dist = math.sqrt(dx*dx + dy*dy)
                    avg_w = (small['median_w'] + large['median_w']) / 2
                    if dist > avg_w * 3.0:
                        continue  # too far apart spatially and no embedding match

                # ── Spatial consistency guard ──
                # Even if SFace says "same person," reject the merge if it would
                # create a track with positions spread across the frame. Real
                # people sit in one spot; a track jumping from cx=800 to cx=3000
                # means two different people got merged.
                combined_cxs = list(track_info[small_tid]['cxs'])
                # Include the large track's positions (already in track_info)
                large_info = track_info.get(large_tid)
                if large_info:
                    combined_cxs.extend(large_info['cxs'])
                if len(combined_cxs) >= 5:
                    cx_std = float(np.std(combined_cxs))
                    if cx_std > r.src_w * 0.25:
                        continue

                # Check temporal overlap: do they EVER appear simultaneously?
                overlap = small_times & large_times
                overlap_ratio = len(overlap) / max(1, min(len(small_times), len(large_times)))

                # Allow up to 5% overlap (detection noise can put both tracks
                # in the same frame briefly). Strict zero overlap is too rigid.
                if overlap_ratio > 0.05:
                    continue  # they appear together → different people

                # Merge small into large
                merge_map[small_tid] = large_tid
                # Merge the active times so subsequent comparisons see the
                # combined temporal footprint
                track_active_times.setdefault(large_tid, set()).update(small_times)
                break

        if not merge_map:
            log.log_stage('PERCEIVE',
                f'Track consolidation: {len(track_info)} tracks, 0 merges '
                f'(all tracks are temporally overlapping or spatially distant)')
            return

        # Chase merge chains to canonical roots
        def canonical(tid):
            seen = set()
            while tid in merge_map and tid not in seen:
                seen.add(tid)
                tid = merge_map[tid]
            return tid

        # Apply
        reassigned = 0
        for t in sorted_times:
            for f in r.face_timeline[t]:
                old_tid = f.get('track_id', -1)
                if old_tid >= 0 and old_tid in merge_map:
                    f['track_id'] = canonical(old_tid)
                    reassigned += 1

        # Count unique tracks after consolidation
        post_tracks = set()
        for t in sorted_times:
            for f in r.face_timeline[t]:
                tid = f.get('track_id', -1)
                if tid >= 0:
                    post_tracks.add(tid)

        pre_count = len(track_info)
        post_count = len(post_tracks)
        log.log_stage('PERCEIVE',
            f'Track consolidation: {pre_count} → {post_count} tracks '
            f'({len(merge_map)} merges, {reassigned} face records reassigned)')

        # ── Static-face filter ──
        # A figurine, poster, or mannequin produces a face track whose
        # per-scene positional variance is near-zero (only detector jitter).
        # A real human — even seated — has head micro-movements, expression
        # changes, and breathing that create measurably higher variance.
        # This filter catches non-human faces that slipped past the YOLO
        # gates (e.g. YOLO misclassified the figurine as "person").
        self._filter_static_face_tracks(r)

    def _filter_static_face_tracks(self, r: PerceptionResult):
        """Remove face tracks whose per-scene positional variance is
        near-zero, indicating a static object (figurine, poster, mask)
        rather than a living person.

        Strategy:
          - Group each track's detections by scene (between scene cuts)
          - For each scene segment with ≥10 samples, compute cx variance
          - If a track's MEDIAN per-scene cx-variance is below threshold,
            it's static — remove it from the face_timeline

        Threshold rationale (at detection resolution 1280×720):
          - YuNet jitter on a static object: σ ≈ 2-4px → var ≈ 4-16
          - Seated human micro-movements:    σ ≈ 8-20px → var ≈ 64-400
          - Threshold of 30 sits between jitter (16) and movement (64)
        """
        import numpy as np
        log = get_logger()

        STATIC_VAR_THRESHOLD = 30  # px² at detection resolution

        # Build scene boundaries
        scene_bounds = sorted(set([0] + r.scene_cuts + [r.duration_ms]))

        # Collect per-track, per-scene face positions
        track_scene_cxs = {}  # {track_id: {scene_idx: [cx, cx, ...]}}
        for t_ms, faces in r.face_timeline.items():
            # Find which scene this timestamp belongs to
            scene_idx = 0
            for i in range(len(scene_bounds) - 1):
                if scene_bounds[i] <= t_ms < scene_bounds[i + 1]:
                    scene_idx = i
                    break
            for f in faces:
                tid = f.get('track_id', -1)
                if tid < 0:
                    continue
                track_scene_cxs.setdefault(tid, {}).setdefault(
                    scene_idx, []).append(f['cx'])

        # Evaluate each track
        static_tracks = set()
        for tid, scene_data in track_scene_cxs.items():
            # Compute per-scene variance (only scenes with ≥10 samples)
            scene_vars = []
            for scene_idx, cxs in scene_data.items():
                if len(cxs) >= 10:
                    scene_vars.append(float(np.var(cxs)))

            if not scene_vars:
                continue  # not enough data to judge

            median_var = float(np.median(scene_vars))
            if median_var < STATIC_VAR_THRESHOLD:
                static_tracks.add(tid)

        if not static_tracks:
            return

        # Remove static tracks from face_timeline
        removed = 0
        for t_ms in list(r.face_timeline.keys()):
            orig = r.face_timeline[t_ms]
            filtered = [f for f in orig if f.get('track_id', -1)
                        not in static_tracks]
            if len(filtered) < len(orig):
                removed += len(orig) - len(filtered)
                if filtered:
                    r.face_timeline[t_ms] = filtered
                else:
                    del r.face_timeline[t_ms]

        if removed:
            log.log_stage('PERCEIVE',
                f'Static-face filter: removed {len(static_tracks)} static '
                f'tracks ({removed} face records) — likely figurines/posters')

    def _build_spatial_speakers(self, r: PerceptionResult):
        """Build pseudo-diarization from spatial clustering when pyannote is unavailable.

        For multi-person content (especially 2-person podcasts), the face tracks
        cluster into spatial groups — left seat, right seat. By assigning each
        cluster a pseudo-speaker ID and linking tracks to their cluster, we get
        a track_speaker_map that the speaker lock and S2 can use.

        Only activates when:
          - No pyannote diarization produced any results
          - There are 2+ real tracks with clear spatial separation
        """
        log = get_logger()
        if r.track_speaker_map:
            return  # real diarization already ran

        # Build per-track median positions using only tracks with enough samples
        sorted_times = sorted(r.face_timeline.keys())
        track_positions = {}
        for t in sorted_times:
            for f in r.face_timeline[t]:
                tid = f.get('track_id', -1)
                if tid >= 0:
                    track_positions.setdefault(tid, []).append(f['cx'])

        # Filter to tracks with ≥25 samples (real tracks)
        real_tracks = {tid: cxs for tid, cxs in track_positions.items()
                       if len(cxs) >= 25}
        if len(real_tracks) < 2:
            return

        # Compute median x for each real track
        track_medians = {tid: int(np.median(cxs)) for tid, cxs in real_tracks.items()}

        # Simple 2-cluster split: sort tracks by median_cx, split at the largest gap
        sorted_tids = sorted(track_medians.keys(), key=lambda t: track_medians[t])
        sorted_cxs = [track_medians[t] for t in sorted_tids]

        # Find the largest gap between consecutive track medians
        if len(sorted_cxs) < 2:
            return
        gaps = [(sorted_cxs[i+1] - sorted_cxs[i], i)
                for i in range(len(sorted_cxs) - 1)]
        max_gap, split_idx = max(gaps, key=lambda g: g[0])

        # Require meaningful spatial separation (at least 8% of source width).
        # Lowered from 15% — podcast guests on a couch can be quite close
        # (492px gap on 3840px = 12.8%, which was rejected at 15%).
        if max_gap < r.src_w * 0.08:
            log.log_stage('PERCEIVE',
                f'Spatial speakers: gap too small ({max_gap}px), skipping')
            return

        # Assign pseudo-speaker IDs
        left_tids = set(sorted_tids[:split_idx + 1])
        right_tids = set(sorted_tids[split_idx + 1:])

        for tid in left_tids:
            r.track_speaker_map[tid] = 'SPEAKER_LEFT'
        for tid in right_tids:
            r.track_speaker_map[tid] = 'SPEAKER_RIGHT'

        # Build speaker_timeline from mouth motion: at each sample, the
        # track with the most mouth motion determines the active speaker
        for t in sorted_times:
            faces = r.face_timeline.get(t, [])
            best_mouth = 0.0
            best_speaker = None
            for f in faces:
                tid = f.get('track_id', -1)
                if tid in r.track_speaker_map:
                    mm = f.get('mouth_motion', 0)
                    if mm > best_mouth:
                        best_mouth = mm
                        best_speaker = r.track_speaker_map[tid]
            if best_speaker and best_mouth > 0.005:
                r.speaker_timeline[t] = best_speaker

        log.log_stage('PERCEIVE',
            f'Spatial speakers: {len(left_tids)} left tracks, '
            f'{len(right_tids)} right tracks, '
            f'{len(r.speaker_timeline)} timeline entries '
            f'(gap={max_gap}px)')

    def _extract_audio_rms(self, r: PerceptionResult):
        """Extract per-100ms RMS audio energy from the video's audio track.
        Used for audio-visual correlation — no external dependencies, just numpy."""
        log = get_logger()
        try:
            import tempfile, wave, struct
            audio_path = tempfile.mktemp(suffix='.wav')
            result = subprocess.run([
                'ffmpeg', '-y', '-i', self.path,
                '-vn', '-ac', '1', '-ar', '16000', '-c:a', 'pcm_s16le',
                audio_path
            ], capture_output=True, timeout=120)

            if not os.path.exists(audio_path):
                return

            with wave.open(audio_path, 'rb') as wf:
                n_frames = wf.getnframes()
                sample_rate = wf.getframerate()
                raw_data = wf.readframes(n_frames)

            try:
                os.remove(audio_path)
            except Exception:
                pass

            # Convert to numpy float array
            samples = np.frombuffer(raw_data, dtype=np.int16).astype(np.float32) / 32768.0

            # Compute RMS per 100ms window
            window_samples = int(sample_rate * 0.1)
            for i in range(0, len(samples) - window_samples, window_samples):
                time_ms = int(i / sample_rate * 1000)
                chunk = samples[i:i + window_samples]
                rms = float(np.sqrt(np.mean(chunk ** 2)))
                r.audio_rms[time_ms] = rms

            log.log_stage('PERCEIVE',
                f'Audio RMS: {len(r.audio_rms)} windows extracted')
        except Exception as e:
            log.log_stage('PERCEIVE', f'Audio RMS extraction skipped: {str(e)[:80]}')

    def _correlate_audio_visual(self, r: PerceptionResult):
        """Identify speakers by correlating audio RMS with per-track mouth motion.

        For each face track, build a time series of mouth-motion values. Then
        compute Pearson correlation between that series and the audio RMS series.
        The track with the highest correlation is the one whose mouth moves in
        sync with the audio — i.e., the speaker.

        This replaces pyannote for speaker identification using only numpy.
        Works because a speaking person's mouth motion is temporally correlated
        with audio energy; a listener's mouth motion has near-zero correlation.
        """
        log = get_logger()
        sorted_times = sorted(r.face_timeline.keys())

        # Build per-track mouth motion time series aligned with audio RMS
        track_mouth_series = {}
        common_times = sorted(set(sorted_times) & set(r.audio_rms.keys()))

        if len(common_times) < 20:  # not enough data for meaningful correlation
            return

        # Build aligned audio array
        audio_arr = np.array([r.audio_rms.get(t, 0) for t in common_times])

        # Build per-track arrays
        track_cxs = {}
        for t in common_times:
            for f in r.face_timeline.get(t, []):
                tid = f.get('track_id', -1)
                if tid >= 0:
                    track_mouth_series.setdefault(tid, {})[t] = f.get('mouth_motion', 0)
                    track_cxs.setdefault(tid, []).append(f['cx'])

        # Compute Pearson correlation for each track
        track_correlations = {}
        for tid, mouth_dict in track_mouth_series.items():
            if len(mouth_dict) < 20:
                continue
            mouth_arr = np.array([mouth_dict.get(t, 0) for t in common_times])
            # Pearson correlation
            if np.std(audio_arr) > 0 and np.std(mouth_arr) > 0:
                corr = float(np.corrcoef(audio_arr, mouth_arr)[0, 1])
                track_correlations[tid] = corr

        if not track_correlations:
            return

        # Sort tracks by correlation
        sorted_tracks = sorted(track_correlations.items(), key=lambda x: x[1], reverse=True)

        # Build track_speaker_map: tracks with positive correlation are speakers
        # Cluster by spatial position (left vs right)
        speaker_tracks = [(tid, corr) for tid, corr in sorted_tracks if corr > 0.05]
        if not speaker_tracks:
            return

        # Assign speaker labels by spatial position
        for tid, corr in speaker_tracks:
            if tid in track_cxs:
                median_cx = int(np.median(track_cxs[tid]))
                if median_cx < r.src_w * 0.5:
                    r.track_speaker_map[tid] = 'SPEAKER_LEFT'
                else:
                    r.track_speaker_map[tid] = 'SPEAKER_RIGHT'

        # Build speaker timeline from correlations
        for t in sorted_times:
            faces = r.face_timeline.get(t, [])
            best_corr = -1
            best_speaker = None
            for f in faces:
                tid = f.get('track_id', -1)
                if tid in track_correlations and tid in r.track_speaker_map:
                    corr = track_correlations[tid]
                    mouth = f.get('mouth_motion', 0)
                    # Weight by both correlation strength and current mouth motion
                    score = corr * 0.5 + mouth * 0.5
                    if score > best_corr:
                        best_corr = score
                        best_speaker = r.track_speaker_map[tid]
            if best_speaker and best_corr > 0:
                r.speaker_timeline[t] = best_speaker

        log.log_stage('PERCEIVE',
            f'Audio-visual correlation: {len(speaker_tracks)} speaker tracks identified, '
            f'{len(r.speaker_timeline)} timeline entries, '
            f'top correlation={sorted_tracks[0][1]:.3f}')

    def _link_tracks_to_speakers(self, r: PerceptionResult):
        """Link face tracks to audio speakers.
        For each track, find which speaker is most often active when that
        track's face has high mouth motion (= that face is speaking)."""
        track_speaker_votes = {}  # track_id → {speaker_id: vote_count}

        for time_ms, faces in r.face_timeline.items():
            # Find nearest speaker label (within 200ms)
            speaker = None
            for offset in [0, -200, 200, -400, 400]:
                t = time_ms + offset
                if t in r.speaker_timeline:
                    speaker = r.speaker_timeline[t]
                    break
            if not speaker:
                continue

            # Vote: the face with most mouth motion at this time gets the speaker label
            speaking_faces = [f for f in faces if f.get('mouth_motion', 0) > 0.01]
            if speaking_faces:
                best = max(speaking_faces, key=lambda f: f.get('mouth_motion', 0))
                tid = best.get('track_id', -1)
                if tid >= 0:
                    track_speaker_votes.setdefault(tid, {})
                    track_speaker_votes[tid][speaker] = track_speaker_votes[tid].get(speaker, 0) + 1

        # Assign each track to its most-voted speaker
        for tid, votes in track_speaker_votes.items():
            if votes:
                best_speaker = max(votes, key=votes.get)
                r.track_speaker_map[tid] = best_speaker

        log = get_logger()
        log.log_stage('PERCEIVE', f'Track-speaker links: {len(r.track_speaker_map)} tracks mapped',
                       mapping={str(k): v for k, v in r.track_speaker_map.items()})


# ═══════════════════════════════════════════════════════════════════════════
#  STAGE 2+3 — CLASSIFY + DECIDE  (scene → strategy → keyframes)
# ═══════════════════════════════════════════════════════════════════════════

class Planner:
    """Route scenes to strategies, emit keyframed RenderPlan."""

    def __init__(self, perc: PerceptionResult, ar_w: int = 9, ar_h: int = 16):
        self.p = perc
        self.ar_w = ar_w
        self.ar_h = ar_h

        # Compute crop dimensions from aspect ratio
        # Key insight: we're cropping FROM a 16:9 source.
        # For any target ratio narrower than source: crop width (full height)
        # For any target ratio wider/equal to source: crop height (full width)
        src_ratio = perc.src_w / perc.src_h  # e.g. 1.778 for 16:9
        target_ratio = ar_w / ar_h

        if target_ratio < src_ratio:
            # Target is narrower/taller than source → crop width, keep full height
            self.crop_h = perc.src_h
            self.crop_w = round(perc.src_h * ar_w / ar_h)
            self.crop_y = 0
        else:
            # Target is wider/same as source → crop height, keep full width
            self.crop_w = perc.src_w
            self.crop_h = round(perc.src_w * ar_h / ar_w)
            self.crop_y = max(0, (perc.src_h - self.crop_h) // 2)

        self.crop_w = min(self.crop_w, perc.src_w)
        self.crop_h = min(self.crop_h, perc.src_h)
        self.max_x = max(0, perc.src_w - self.crop_w)
        self.is_live_action = perc.is_live_action

        # Target output resolution (scale to common sizes)
        if ar_h >= ar_w:
            self.target_h = 1920
            self.target_w = round(1920 * ar_w / ar_h)
        else:
            self.target_w = 1920
            self.target_h = round(1920 * ar_h / ar_w)

        self.sample_times = sorted(perc.face_timeline.keys())

    def generate(self) -> RenderPlan:
        log = get_logger()
        log.start_timer('plan')
        log.log_stage('CLASSIFY', 'Segmenting scenes and routing strategies',
                       crop_w=self.crop_w, crop_h=self.crop_h,
                       crop_y=self.crop_y, max_x=self.max_x,
                       target=f'{self.target_w}x{self.target_h}',
                       aspect=f'{self.ar_w}:{self.ar_h}')

        plan = RenderPlan(
            source_width=self.p.src_w,
            source_height=self.p.src_h,
            target_width=self.target_w,
            target_height=self.target_h,
            fps=self.p.fps,
            duration_ms=self.p.duration_ms,
            crop_w=self.crop_w,
            crop_h=self.crop_h,
            crop_y=self.crop_y,
        )

        scenes = self._segment_scenes()
        log.log_stage('CLASSIFY', f'Segmented into {len(scenes)} scenes')

        # Log what audio intelligence data is available for reframing
        n_speech = len(self.p.speech_active)
        n_transcript = len(self.p.transcript_segments)
        n_speaker_map = len(self.p.track_speaker_map)
        if n_speech > 0:
            log.log_stage('CLASSIFY',
                f'Using Whisper speech data for reframing: '
                f'{n_speech} speech timestamps, {n_transcript} segments, '
                f'{n_speaker_map} track-speaker links')
        else:
            log.log_stage('CLASSIFY',
                'No audio data available — reframing uses visual-only face scoring')

        # ── REAL TRACKS FILTER ──
        # A "real" track is one that has accumulated enough samples across the
        # whole video to be plausibly a person, not a phantom. With 5 fps
        # sampling and many short-lived ghost tracks, anything under ~25
        # samples (5 seconds of cumulative screen time) is almost certainly
        # noise — toys, posters, art, edge artifacts, or briefly-glimpsed
        # background figures. Both the classifier and the safety pass use
        # this gate so phantom tracks don't drive strategy or corrective cuts.
        global_track_counts = {}
        for faces in self.p.face_timeline.values():
            seen_tracks = set()
            for f in faces:
                tid = f.get('track_id', -1)
                if tid >= 0:
                    seen_tracks.add(tid)
            for tid in seen_tracks:
                global_track_counts[tid] = global_track_counts.get(tid, 0) + 1
        self._real_tracks = {tid for tid, n in global_track_counts.items() if n >= 25}
        log.log_stage('CLASSIFY',
            f'Real-track filter: {len(self._real_tracks)}/{len(global_track_counts)} '
            f'tracks have ≥25 samples (≥5s of screen time)')

        # ── SPEAKER LOCK ──
        # Use Whisper transcript segments as natural utterance boundaries.
        # For each segment, find the real track with the most mouth motion
        # during that segment — that's the active speaker. Build a map
        # of (segment_start_ms, segment_end_ms) → locked_track_id.
        # Both S1 and S2 consult this map and snap the crop to the locked
        # track for the duration of the segment, producing crisp
        # speaker-locked cuts instead of frame-by-frame drift.
        self._speaker_lock = self._build_speaker_lock()
        # Count words that have timestamps
        total_words = sum(len(seg.get('words', [])) for seg in self.p.transcript_segments)
        log.log_stage('CLASSIFY',
            f'Speaker lock: {len(self._speaker_lock)} locks '
            f'({"word-level" if total_words > 0 else "segment-level"}, '
            f'{total_words} words, {len(self.p.transcript_segments)} segments)')

        all_kf = []
        # Measure global content signals once for parameter derivation context
        global_signals = self._measure_global_signals()
        log.log_stage('CLASSIFY',
            f'Global signals: face_density={global_signals.face_density:.2f}, '
            f'motion_energy={global_signals.motion_energy:.2f}, '
            f'speech_density={global_signals.speech_density:.2f}, '
            f'face_persistence={global_signals.face_persistence:.2f}')
        log.log_stage('CLASSIFY',
            f'Content type: {"LIVE-ACTION (face-priority mode)" if self.is_live_action else "animated/other (standard mode)"}')

        # ── TACT: Log coverage ledger report ──
        if self.p.coverage_ledger:
            report = self.p.coverage_ledger.coverage_report()
            status_str = ', '.join(f'{k}: {v}%' for k, v in report['status_pct'].items())
            log.log_stage('CLASSIFY',
                f'TACT coverage: {report["coverage_ratio"]:.1%} '
                f'({report["total_bins"]} bins) — {status_str}')
            if global_signals.quarantine_ratio > 0:
                log.log_stage('CLASSIFY',
                    f'TACT events: music={global_signals.music_density:.1%}, '
                    f'crowd={global_signals.crowd_density:.1%}, '
                    f'silence={global_signals.silence_density:.1%}, '
                    f'quarantined={global_signals.quarantine_ratio:.1%}, '
                    f'confidence_mean={global_signals.confidence_mean:.2f}')

        for i, (s_start, s_end) in enumerate(scenes):
            signals = self._measure_scene_signals(s_start, s_end, global_signals)
            params = self._derive_params(signals)
            kfs = self._decide_adaptive(s_start, s_end, params)
            all_kf.extend(kfs)
            plan.strategy_log.append({
                'time_range': [s_start, s_end],
                'strategy': params.strategy_label,
            })
            plan.scenes.append({
                'start_ms': s_start, 'end_ms': s_end, 'strategy': params.strategy_label
            })
            dur_sec = (s_end - s_start) / 1000
            log.log_stage('DECIDE',
                f'Scene {i+1}/{len(scenes)}: '
                f'{s_start/1000:.1f}-{s_end/1000:.1f}s ({dur_sec:.1f}s) → '
                f'{params.strategy_label} ({len(kfs)} keyframes)')

        # Sort and deduplicate by time
        all_kf.sort(key=lambda k: k['time_ms'])
        deduped = []
        seen = set()
        for kf in all_kf:
            if kf['time_ms'] not in seen:
                seen.add(kf['time_ms'])
                deduped.append(kf)
        plan.keyframes = deduped

        # ── SPEAKER LOCK APPLICATION ──
        # Walk the keyframes and override positions inside speaker-locked
        # utterance segments. For each lock, we:
        #   1. Insert a hard-cut keyframe at the lock's start_ms snapping to
        #      the locked anchor_x (the median position of the active speaker
        #      during this utterance).
        #   2. Replace the x-position of every existing keyframe inside the
        #      lock window with the locked anchor_x.
        #   3. Remove keyframes that would jitter the position within the lock.
        #
        # The result: the crop sits on the active speaker for the duration
        # of their utterance, then cuts cleanly to the next speaker on the
        # next lock boundary. No drift, no per-sample reactions to fidgety
        # listeners.
        if self._speaker_lock:
            locked_count = 0
            inserted_anchors = 0

            # Build a fast lookup: for each kf, find which lock (if any) covers it
            new_kfs = []
            for kf in plan.keyframes:
                t = kf['time_ms']
                lock = self._get_speaker_lock_at(t)
                if lock is not None:
                    # Override the kf's x position with the speaker anchor.
                    # Keep its time and transition style so we don't mess up
                    # transition timing across non-locked → locked boundaries.
                    if kf['x'] != lock['anchor_x']:
                        kf = {**kf, 'x': lock['anchor_x']}
                        locked_count += 1
                new_kfs.append(kf)

            # Insert a hard-cut anchor at the start of each speaker lock that
            # doesn't already have a keyframe within ±50ms. This guarantees
            # the lock activates cleanly.
            existing_times = {kf['time_ms'] for kf in new_kfs}
            for lock in self._speaker_lock:
                anchor_t = lock['start_ms']
                # Skip if a kf already exists very near this time
                if any(abs(t - anchor_t) < 50 for t in existing_times):
                    continue
                new_kfs.append({
                    'time_ms': anchor_t,
                    'x': lock['anchor_x'],
                    'transition': 'cut',
                    'transition_ms': 0,
                })
                existing_times.add(anchor_t)
                inserted_anchors += 1

            new_kfs.sort(key=lambda k: k['time_ms'])
            plan.keyframes = new_kfs

            log.log_stage('DECIDE',
                f'Speaker lock applied: {locked_count} keyframes overridden, '
                f'{inserted_anchors} segment-start anchors inserted')

        # ── FINAL SAFETY: Scan every sample, insert corrections where faces are missed ──
        # The strategies may leave gaps where the interpolated crop doesn't cover faces.
        # This pass walks every sample time, checks the interpolated crop, and inserts
        # a correction keyframe whenever a face is detected but not in the crop.
        # Only acts on real tracks (precomputed above) — phantoms are ignored.
        corrected = 0
        inserted = 0

        def _real_faces_at(t):
            """Return only faces from real tracks at time t."""
            return [f for f in self.p.face_timeline.get(t, [])
                    if f.get('track_id', -1) in self._real_tracks]

        # Pass 1: Fix existing keyframes
        for kf in plan.keyframes:
            t = kf['time_ms']
            x = kf['x']

            # Speaker-locked keyframes: only correct if face is completely
            # outside the crop (HIGH severity). Don't correct off-center
            # positioning within speaker locks — the lock knows who to show.
            is_speaker_locked = self._get_speaker_lock_at(t) is not None

            best_face = None
            best_score = -1
            speech_at_t = self.p.speech_active.get(t, False)
            if not speech_at_t:
                for dt2 in [-100, 100, -200, 200]:
                    if self.p.speech_active.get(t + dt2, False):
                        speech_at_t = True
                        break

            for dt in [0, -100, 100, -200, 200]:
                faces = _real_faces_at(t + dt)
                for f in faces:
                    conf_w = max(0.15, f.get('confidence', 0.5))
                    if speech_at_t:
                        # Hybrid (Option B): mouth-first, motion as tiebreaker
                        score = (f.get('mouth_motion', 0) * 15.0 +
                                 f.get('motion', 0) * 2.0 +
                                 f.get('area', 0) * 0.0001) * conf_w
                    else:
                        score = (f.get('saliency', 0) +
                                 f.get('mouth_motion', 0) * 2 +
                                 f.get('area', 0) * 0.0001) * conf_w
                    if score > best_score:
                        best_score = score
                        best_face = f

            if best_face is None:
                continue

            face_cx = best_face['cx']
            # Check if face is in the crop at all
            if not (x <= face_cx <= x + self.crop_w):
                # Face completely outside crop — always correct, even speaker-locked
                new_x = clamp_x(face_cx - self.crop_w // 2, self.max_x)
                kf['x'] = new_x
                corrected += 1
            elif not is_speaker_locked:
                # Check centering (center half) — only for non-locked keyframes
                center_left = x + self.crop_w // 4
                center_right = x + (3 * self.crop_w) // 4
                if not (center_left <= face_cx <= center_right):
                    kf['x'] = clamp_x(face_cx - self.crop_w // 2, self.max_x)
                    corrected += 1

        # Pass 2: Check interpolated positions at every sample time
        # and insert new keyframes where faces are missed.
        # Only consider real-track faces here too — phantom detections
        # shouldn't trigger corrective cuts.
        existing_times = {kf['time_ms'] for kf in plan.keyframes}
        new_kfs = []

        for t in self.sample_times:
            if t in existing_times:
                continue  # already has a keyframe

            faces = _real_faces_at(t)
            if not faces:
                continue

            # What would the interpolated crop position be at this time?
            interp_x = clamp_x(interpolate_x(plan.keyframes, t), self.max_x)

            # Is the best face in the interpolated crop?
            speech_at_t = self.p.speech_active.get(t, False)
            if speech_at_t:
                # Hybrid (Option B): mouth-first, motion as tiebreaker
                best_face = max(faces, key=lambda f: (
                    f.get('mouth_motion', 0) * 15.0 +
                    f.get('motion', 0) * 2.0 +
                    f.get('area', 0) * 0.0001
                ) * max(0.15, f.get('confidence', 0.5)))
            else:
                best_face = max(faces, key=lambda f: (
                    f.get('saliency', 0) + f.get('mouth_motion', 0) * 2 +
                    f.get('area', 0) * 0.0001
                ) * max(0.15, f.get('confidence', 0.5)))
            face_cx = best_face['cx']

            if not (interp_x <= face_cx <= interp_x + self.crop_w):
                # Face completely outside the interpolated crop — insert correction
                new_x = clamp_x(face_cx - self.crop_w // 2, self.max_x)
                new_kfs.append({
                    'time_ms': t, 'x': new_x,
                    'transition': 'cut', 'transition_ms': 0
                })
                inserted += 1

        if new_kfs:
            plan.keyframes.extend(new_kfs)
            plan.keyframes.sort(key=lambda k: k['time_ms'])
            # Dedupe
            seen = set()
            deduped2 = []
            for kf in plan.keyframes:
                if kf['time_ms'] not in seen:
                    seen.add(kf['time_ms'])
                    deduped2.append(kf)
            plan.keyframes = deduped2

        if corrected > 0 or inserted > 0:
            log.log_stage('DECIDE',
                f'Safety pass: corrected {corrected} keyframes, '
                f'inserted {inserted} new corrections '
                f'(total: {len(plan.keyframes)} keyframes)')

        elapsed = log.stop_timer('plan')
        log.log_stage('DECIDE', f'RenderPlan complete: {len(deduped)} keyframes, '
                       f'{len(plan.scenes)} scenes in {elapsed:.2f}s',
                       strategies=[s['strategy'] for s in plan.strategy_log])

        return plan

    # ── Scene segmentation ──

    def _segment_scenes(self) -> List[Tuple[int, int]]:
        """Segment based on visual cuts only — NOT face count changes.
        Face count changes are too noisy for real content (detections flicker)."""
        raw_cuts = sorted(set([0] + self.p.scene_cuts + [self.p.duration_ms]))

        # Deduplicate cuts within 1 second
        deduped = [raw_cuts[0]]
        for c in raw_cuts[1:]:
            if c - deduped[-1] >= 1000:
                deduped.append(c)
        if deduped[-1] != self.p.duration_ms:
            deduped.append(self.p.duration_ms)

        scenes = []
        for i in range(len(deduped) - 1):
            if deduped[i+1] - deduped[i] >= 500:
                scenes.append((deduped[i], deduped[i+1]))

        if not scenes:
            scenes = [(0, self.p.duration_ms)]

        # Merge tiny scenes (< 3s) into neighbors — real podcast scenes are longer
        merged = [scenes[0]]
        for i in range(1, len(scenes)):
            s, e = scenes[i]
            if e - s < 3000 and merged:
                merged[-1] = (merged[-1][0], e)
            else:
                merged.append((s, e))

        return merged if merged else [(0, self.p.duration_ms)]

    def _build_speaker_lock(self) -> List[dict]:
        """Build speaker-locked segments using word-level timestamps.

        Instead of one lock per transcript segment (which can span 30+
        seconds), this uses per-word timing to identify speaker changes
        mid-sentence. For each word's time window, the track with the most
        mouth motion is the speaker. Consecutive words with the same speaker
        are grouped into a single lock.

        This means if speaker A talks for 5 seconds then speaker B
        interrupts, the lock switches to B within 200ms of the interruption
        — not after 30 seconds when the segment ends.

        When word-level data isn't available, falls back to segment-level
        locks (same as before).
        """
        if not self.p.transcript_segments:
            return []

        real_tracks = getattr(self, '_real_tracks', set())
        log = get_logger()

        # Collect all words across all segments
        all_words = []
        for seg in self.p.transcript_segments:
            if seg.get('words'):
                for w in seg['words']:
                    all_words.append(w)

        if all_words:
            return self._build_word_level_locks(all_words, real_tracks, log)
        else:
            return self._build_segment_level_locks(real_tracks)

    def _build_word_level_locks(self, all_words, real_tracks, log) -> List[dict]:
        """Build locks from word-level timestamps — sub-second speaker tracking.

        TACT enhancements:
          - Quarantined words (hallucinations) are skipped entirely
          - Mouth motion is weighted by word confidence (high conf = strong signal)
          - Speaker switches require minimum confidence (prevents noisy switches)
        """
        locks = []
        ledger = self.p.coverage_ledger  # may be None for non-TACT runs

        # For each word, find which track has the most mouth motion during
        # that word's time window. This identifies the speaker per word.
        word_speakers = []  # [{start, end, track_id, anchor_cx, confidence}, ...]
        quarantined_skipped = 0

        for w in all_words:
            w_start_ms = int(w['start'] * 1000)
            w_end_ms = int(w['end'] * 1000)
            if w_end_ms - w_start_ms < 50:
                w_end_ms = w_start_ms + 200  # minimum 200ms window

            # ── TACT: Skip quarantined words (hallucinations) ──
            if ledger:
                bin_key = (w_start_ms // ledger.bin_width_ms) * ledger.bin_width_ms
                b = ledger.bins.get(bin_key)
                if b and b.status == 'quarantined':
                    quarantined_skipped += 1
                    continue

            # ── TACT: Get word confidence for weighting ──
            word_confidence = w.get('confidence', 1.0)
            if ledger:
                bin_key = (w_start_ms // ledger.bin_width_ms) * ledger.bin_width_ms
                b = ledger.bins.get(bin_key)
                if b and b.confidence > 0:
                    word_confidence = b.confidence

            # Find track with most mouth motion during this word,
            # weighted by word confidence
            track_mouth = {}
            track_cx = {}
            for t in self.sample_times:
                if t < w_start_ms - 100 or t > w_end_ms + 100:
                    continue
                for f in self.p.face_timeline.get(t, []):
                    tid = f.get('track_id', -1)
                    if tid < 0 or (real_tracks and tid not in real_tracks):
                        continue
                    # Weight mouth motion by word confidence
                    weighted_motion = f.get('mouth_motion', 0) * word_confidence
                    track_mouth[tid] = track_mouth.get(tid, 0) + weighted_motion
                    track_cx.setdefault(tid, []).append(f['cx'])

            if not track_mouth:
                continue

            best_tid = max(track_mouth, key=track_mouth.get)
            if track_cx.get(best_tid):
                # Use position clustering for the anchor
                cxs = track_cx[best_tid]
                if len(cxs) >= 2:
                    bucket_size = max(100, self.crop_w // 3)
                    buckets = {}
                    for cx in cxs:
                        buckets.setdefault(cx // bucket_size, []).append(cx)
                    best_bucket = max(buckets.values(), key=len)
                    anchor_cx = int(np.median(best_bucket))
                else:
                    anchor_cx = cxs[0]
            else:
                continue

            word_speakers.append({
                'start': w['start'],
                'end': w['end'],
                'track_id': best_tid,
                'anchor_cx': anchor_cx,
                'confidence': word_confidence,
                'mouth_score': track_mouth.get(best_tid, 0),
            })

        if not word_speakers:
            return []

        # Pre-compute scene cut set for fast lookup
        scene_cuts_set = set(self.p.scene_cuts)

        # ── Majority-vote smoothing: 3-word sliding window ──
        # Instead of trusting per-word speaker attribution (noisy),
        # take the majority track over a 3-word window. This prevents
        # single-frame mouth-motion spikes from switching the speaker.
        if len(word_speakers) >= 3:
            smoothed = []
            for i in range(len(word_speakers)):
                window_start = max(0, i - 1)
                window_end = min(len(word_speakers), i + 2)
                window = word_speakers[window_start:window_end]
                # Count track_id votes in the window
                vote_counts = {}
                for ws in window:
                    tid = ws['track_id']
                    vote_counts[tid] = vote_counts.get(tid, 0) + 1
                majority_tid = max(vote_counts, key=vote_counts.get)
                ws_copy = dict(word_speakers[i])
                ws_copy['track_id'] = majority_tid
                smoothed.append(ws_copy)
            word_speakers = smoothed

        # Group consecutive words with the same speaker into locks
        # Each lock accumulates evidence: mouth scores, confidences, word count
        current_lock = {
            'start_ms': int(word_speakers[0]['start'] * 1000),
            'end_ms': int(word_speakers[0]['end'] * 1000),
            'track_id': word_speakers[0]['track_id'],
            'anchor_cxs': [word_speakers[0]['anchor_cx']],
            'mouth_scores': [word_speakers[0].get('mouth_score', 0)],
            'confidences': [word_speakers[0].get('confidence', 1.0)],
            'word_count': 1,
        }

        for ws in word_speakers[1:]:
            ws_start = int(ws['start'] * 1000)
            ws_end = int(ws['end'] * 1000)

            # ── Scene-cut awareness: break locks at shot boundaries ──
            # A scene cut means a new camera angle — the speaker lock from
            # the previous shot shouldn't carry over because face positions
            # change completely. Check if any scene cut falls between the
            # current lock's end and this word's start.
            crosses_cut = False
            for cut_ms in scene_cuts_set:
                if current_lock['end_ms'] < cut_ms <= ws_start:
                    crosses_cut = True
                    break

            # Same speaker, close in time, no scene cut → extend current lock
            if (ws['track_id'] == current_lock['track_id']
                    and ws_start - current_lock['end_ms'] < 1000
                    and not crosses_cut):
                current_lock['end_ms'] = ws_end
                current_lock['anchor_cxs'].append(ws['anchor_cx'])
                current_lock['mouth_scores'].append(ws.get('mouth_score', 0))
                current_lock['confidences'].append(ws.get('confidence', 1.0))
                current_lock['word_count'] += 1
            else:
                # ── TACT: Require minimum confidence for speaker switches ──
                # Low-confidence words shouldn't trigger camera jumps
                if ws.get('confidence', 1.0) < 0.6 and not crosses_cut:
                    # Extend current lock instead of switching
                    current_lock['end_ms'] = ws_end
                    current_lock['word_count'] += 1
                    continue

                # Speaker changed (or scene cut) → finalize and switch
                self._finalize_lock(current_lock, locks)
                current_lock = {
                    'start_ms': ws_start,
                    'end_ms': ws_end,
                    'track_id': ws['track_id'],
                    'anchor_cxs': [ws['anchor_cx']],
                    'mouth_scores': [ws.get('mouth_score', 0)],
                    'confidences': [ws.get('confidence', 1.0)],
                    'word_count': 1,
                }

        self._finalize_lock(current_lock, locks)

        log.log_stage('CLASSIFY',
            f'Word-level speaker lock: {len(locks)} locks from '
            f'{len(word_speakers)} word-speaker pairs'
            + (f' ({quarantined_skipped} hallucinated words skipped)'
               if quarantined_skipped > 0 else ''))

        return locks

    def _finalize_lock(self, current_lock, locks):
        """Convert a raw lock dict into a finalized speaker lock entry.

        Evidence-based validation — a lock is valid when the accumulated
        evidence proves this face IS the active speaker, regardless of how
        long they appear on screen. A speaker on camera for 100ms with clear
        mouth motion during a high-confidence word is a legitimate lock.
        A face visible for 3 seconds with zero mouth motion is noise.

        Evidence score = accumulated_mouth_motion × mean_confidence × word_count_factor
          - mouth_motion: sum of per-word mouth motion scores (from face timeline)
          - confidence: mean TACT word confidence (0–1)
          - word_count_factor: log(1 + word_count) — one word can be enough,
            but more words increase confidence
        """
        duration_ms = current_lock['end_ms'] - current_lock['start_ms']
        mouth_scores = current_lock.get('mouth_scores', [])
        confidences = current_lock.get('confidences', [])
        word_count = current_lock.get('word_count', len(mouth_scores))

        # Compute evidence score
        total_mouth = sum(mouth_scores) if mouth_scores else 0
        mean_conf = float(np.mean(confidences)) if confidences else 0.5
        word_factor = float(np.log1p(word_count))  # log(1 + n): 1 word → 0.69, 3 → 1.39, 10 → 2.4

        evidence = total_mouth * mean_conf * word_factor

        # Minimum evidence threshold:
        #   - 1 word with strong mouth motion (0.5) and high confidence (0.9):
        #     evidence = 0.5 * 0.9 * 0.69 = 0.31 → VALID
        #   - 1 word with weak mouth motion (0.05) and low confidence (0.3):
        #     evidence = 0.05 * 0.3 * 0.69 = 0.01 → INVALID (noise)
        #   - 5 words with moderate mouth motion (0.2 each) and decent confidence (0.7):
        #     evidence = 1.0 * 0.7 * 1.79 = 1.25 → VALID
        min_evidence = 0.15

        if evidence < min_evidence:
            return  # insufficient evidence — this lock is noise

        # Use clustered position for the anchor
        cxs = current_lock['anchor_cxs']
        if len(cxs) >= 2:
            bucket_size = max(100, self.crop_w // 3)
            buckets = {}
            for cx in cxs:
                buckets.setdefault(cx // bucket_size, []).append(cx)
            best_bucket = max(buckets.values(), key=len)
            anchor_cx = int(np.median(best_bucket))
        else:
            anchor_cx = cxs[0]

        locks.append({
            'start_ms': current_lock['start_ms'],
            'end_ms': current_lock['end_ms'],
            'track_id': current_lock['track_id'],
            'anchor_x': clamp_x(anchor_cx - self.crop_w // 2, self.max_x),
            'mouth_score': round(evidence, 3),
            'word_count': word_count,
        })

    def _build_segment_level_locks(self, real_tracks) -> List[dict]:
        """Fallback: segment-level locks when word timestamps unavailable."""
        locks = []
        for seg in self.p.transcript_segments:
            seg_start_ms = int(seg['start_sec'] * 1000)
            seg_end_ms = int(seg['end_sec'] * 1000)
            if seg_end_ms - seg_start_ms < 300:
                continue

            track_mouth_total = {}
            track_positions = {}
            for t in self.sample_times:
                if t < seg_start_ms or t > seg_end_ms:
                    continue
                for f in self.p.face_timeline.get(t, []):
                    tid = f.get('track_id', -1)
                    if tid < 0 or (real_tracks and tid not in real_tracks):
                        continue
                    track_mouth_total[tid] = (
                        track_mouth_total.get(tid, 0) + f.get('mouth_motion', 0))
                    track_positions.setdefault(tid, []).append(f['cx'])

            if not track_mouth_total:
                continue

            speaker_tid = max(track_mouth_total, key=track_mouth_total.get)
            speaker_score = track_mouth_total[speaker_tid]
            seg_dur_sec = (seg_end_ms - seg_start_ms) / 1000.0
            if speaker_score < 0.02 * max(1.0, seg_dur_sec):
                continue

            if speaker_tid in track_positions and track_positions[speaker_tid]:
                cxs = track_positions[speaker_tid]
                if len(cxs) >= 3:
                    bucket_size = max(100, self.crop_w // 3)
                    buckets = {}
                    for cx in cxs:
                        buckets.setdefault(cx // bucket_size, []).append(cx)
                    best_bucket = max(buckets.values(), key=len)
                    anchor_cx = int(np.median(best_bucket))
                else:
                    anchor_cx = int(np.median(cxs))
                anchor_x = clamp_x(anchor_cx - self.crop_w // 2, self.max_x)
            else:
                anchor_x = self.max_x // 2

            locks.append({
                'start_ms': seg_start_ms,
                'end_ms': seg_end_ms,
                'track_id': speaker_tid,
                'anchor_x': anchor_x,
                'mouth_score': round(speaker_score, 4),
            })

        return locks

    def _get_speaker_lock_at(self, time_ms: int) -> Optional[dict]:
        """Return the speaker lock active at time_ms, or None."""
        for lock in self._speaker_lock:
            if lock['start_ms'] <= time_ms <= lock['end_ms']:
                return lock
        return None

    # ═══════════════════════════════════════════════════════════════════════
    #  SIGNAL MEASUREMENT — Content tells us how to reframe it
    # ═══════════════════════════════════════════════════════════════════════

    def _is_speech_active(self, t: int) -> bool:
        """Check if speech is active at time t.
        Uses TACT coverage ledger when available (confidence-gated),
        falls back to boolean speech_active with ±200ms tolerance."""
        if self.p.coverage_ledger:
            ledger = self.p.coverage_ledger
            bin_key = (t // ledger.bin_width_ms) * ledger.bin_width_ms
            b = ledger.bins.get(bin_key)
            if b:
                return b.status == 'covered_speech' and b.confidence > 0.4
            return False
        # Fallback: existing boolean speech_active (±200ms tolerance)
        if self.p.speech_active.get(t, False):
            return True
        for dt in [-100, 100, -200, 200]:
            if self.p.speech_active.get(t + dt, False):
                return True
        return False

    def _speech_confidence_at(self, t: int) -> float:
        """Return ASR confidence at time t (0.0–1.0).
        Returns 1.0 for non-TACT runs where speech is active, 0.0 otherwise."""
        if self.p.coverage_ledger:
            ledger = self.p.coverage_ledger
            bin_key = (t // ledger.bin_width_ms) * ledger.bin_width_ms
            b = ledger.bins.get(bin_key)
            if b and b.status in ('covered_speech', 'low_confidence'):
                return b.confidence
            return 0.0
        return 1.0 if self._is_speech_active(t) else 0.0

    def _audio_event_at(self, t: int) -> Optional[str]:
        """Return the audio event type at time t (music/applause/laughter/etc).
        Returns None if no event or TACT not available."""
        if self.p.coverage_ledger:
            ledger = self.p.coverage_ledger
            bin_key = (t // ledger.bin_width_ms) * ledger.bin_width_ms
            b = ledger.bins.get(bin_key)
            if b and b.event_type:
                return b.event_type
        return self.p.audio_events.get(t)

    def _is_quarantined_at(self, t: int) -> bool:
        """Check if audio at time t is quarantined (hallucination)."""
        if self.p.coverage_ledger:
            ledger = self.p.coverage_ledger
            bin_key = (t // ledger.bin_width_ms) * ledger.bin_width_ms
            b = ledger.bins.get(bin_key)
            if b:
                return b.status == 'quarantined'
        return False

    def _measure_global_signals(self) -> SceneSignals:
        """Measure content-wide signal characteristics."""
        s = SceneSignals()
        total = len(self.sample_times) or 1

        face_counts = [len(self.p.face_timeline.get(t, [])) for t in self.sample_times]
        s.face_density = float(np.mean(face_counts)) if face_counts else 0

        track_counts = {}
        for t in self.sample_times:
            for f in self.p.face_timeline.get(t, []):
                tid = f.get('track_id', -1)
                if tid >= 0 and tid in self._real_tracks:
                    track_counts[tid] = track_counts.get(tid, 0) + 1
        if track_counts:
            s.face_persistence = float(np.mean([c / total for c in track_counts.values()]))
            s.dominant_track_share = max(track_counts.values()) / total
        else:
            s.face_persistence = 0
            s.dominant_track_share = 0

        motions = [self.p.motion_timeline.get(t, 0) for t in self.sample_times]
        s.motion_energy = float(np.mean(motions)) if motions else 0

        speech_count = sum(1 for t in self.sample_times if self._is_speech_active(t))
        s.speech_density = speech_count / total

        # ── TACT: Populate event-based signal densities ──
        if self.p.coverage_ledger:
            ledger = self.p.coverage_ledger
            all_bins = list(ledger.bins.values())
            n_bins = max(1, len(all_bins))
            s.music_density = sum(1 for b in all_bins
                                  if b.event_type == 'music') / n_bins
            s.silence_density = sum(1 for b in all_bins
                                    if b.status == 'covered_silence') / n_bins
            s.crowd_density = sum(1 for b in all_bins
                                  if b.event_type in ('applause', 'crowd', 'laughter')) / n_bins
            speech_bins = [b for b in all_bins if b.status == 'covered_speech']
            s.confidence_mean = (float(np.mean([b.confidence for b in speech_bins]))
                                 if speech_bins else 0.0)
            s.quarantine_ratio = sum(1 for b in all_bins
                                     if b.status == 'quarantined') / n_bins

        areas = []
        frame_area = max(1, self.p.src_w * self.p.src_h)
        for t in self.sample_times:
            for f in self.p.face_timeline.get(t, []):
                areas.append(f.get('area', 0) / frame_area)
        s.face_area_ratio = float(np.mean(areas)) if areas else 0

        dur_min = max(0.01, self.p.duration_ms / 60000.0)
        s.cut_rate_per_min = len(self.p.scene_cuts) / dur_min

        # ── Universal subject signals ──
        person_count = sum(1 for t in self.sample_times
                          if self.p.person_timeline.get(t))
        s.person_density = person_count / total

        sal_intensities = [self.p.saliency_hotspot[t]['intensity']
                          for t in self.sample_times
                          if t in self.p.saliency_hotspot]
        s.saliency_strength = float(np.mean(sal_intensities)) if sal_intensities else 0

        return s

    def _measure_scene_signals(self, start: int, end: int,
                                global_sig: SceneSignals) -> SceneSignals:
        """Measure signal characteristics for a specific scene."""
        s = SceneSignals()
        samples = [t for t in self.sample_times if start <= t < end]
        n = len(samples) or 1

        face_counts = [len(self.p.face_timeline.get(t, [])) for t in samples]
        s.face_density = float(np.mean(face_counts)) if face_counts else 0

        scene_tracks = {}
        for t in samples:
            for f in self.p.face_timeline.get(t, []):
                tid = f.get('track_id', -1)
                if tid >= 0 and tid in self._real_tracks:
                    scene_tracks[tid] = scene_tracks.get(tid, 0) + 1
        if scene_tracks:
            s.face_persistence = float(np.mean([c / n for c in scene_tracks.values()]))
            s.dominant_track_share = max(scene_tracks.values()) / n
        else:
            s.face_persistence = 0
            s.dominant_track_share = 0

        # Spatial spread
        if len(scene_tracks) >= 2:
            track_medians = {}
            for t in samples:
                for f in self.p.face_timeline.get(t, []):
                    tid = f.get('track_id', -1)
                    if tid in scene_tracks:
                        track_medians.setdefault(tid, []).append(f['cx'])
            if len(track_medians) >= 2:
                medians = [int(np.median(cxs)) for cxs in track_medians.values()]
                s.spatial_spread = (max(medians) - min(medians)) / max(1, self.crop_w)

        motions = [self.p.motion_timeline.get(t, 0) for t in samples]
        s.motion_energy = float(np.mean(motions)) if motions else 0

        speech_count = sum(1 for t in samples if self._is_speech_active(t))
        s.speech_density = speech_count / n

        # ── TACT: Populate event-based signal densities for this scene ──
        if self.p.coverage_ledger:
            ledger = self.p.coverage_ledger
            scene_bins = [ledger.bins.get((t // ledger.bin_width_ms) * ledger.bin_width_ms)
                          for t in samples]
            scene_bins = [b for b in scene_bins if b is not None]
            n_bins = max(1, len(scene_bins))
            s.music_density = sum(1 for b in scene_bins
                                  if b.event_type == 'music') / n_bins
            s.silence_density = sum(1 for b in scene_bins
                                    if b.status == 'covered_silence') / n_bins
            s.crowd_density = sum(1 for b in scene_bins
                                  if b.event_type in ('applause', 'crowd', 'laughter')) / n_bins
            speech_bins = [b for b in scene_bins if b.status == 'covered_speech']
            s.confidence_mean = (float(np.mean([b.confidence for b in speech_bins]))
                                 if speech_bins else 0.0)
            s.quarantine_ratio = sum(1 for b in scene_bins
                                     if b.status == 'quarantined') / n_bins

        # Speaker alternation
        if len(scene_tracks) >= 2 and speech_count > 0:
            prev_best = None
            switches = 0
            for t in samples:
                if not self._is_speech_active(t):
                    continue
                best_tid = None
                best_mouth = 0.0
                for f in self.p.face_timeline.get(t, []):
                    tid = f.get('track_id', -1)
                    if tid in scene_tracks:
                        m = f.get('mouth_motion', 0)
                        if m > best_mouth:
                            best_mouth = m
                            best_tid = tid
                if best_tid is not None and best_mouth > 0.005:
                    if prev_best is not None and best_tid != prev_best:
                        switches += 1
                    prev_best = best_tid
            s.speaker_alternation = switches / max(1, speech_count)

        areas = []
        frame_area = max(1, self.p.src_w * self.p.src_h)
        for t in samples:
            for f in self.p.face_timeline.get(t, []):
                areas.append(f.get('area', 0) / frame_area)
        s.face_area_ratio = float(np.mean(areas)) if areas else 0

        hotspots = [self.p.motion_hotspot.get(t) for t in samples]
        active_hs = [h for h in hotspots if h and h['intensity'] > 0.02]
        if len(active_hs) >= 2:
            hxs = [h['cx'] for h in active_hs]
            spread = max(hxs) - min(hxs)
            s.motion_concentration = 1.0 - min(1.0, spread / max(1, self.p.src_w))
        else:
            s.motion_concentration = 0.5

        scene_cuts = [c for c in self.p.scene_cuts if start <= c <= end]
        scene_dur_min = max(0.01, (end - start) / 60000.0)
        s.cut_rate_per_min = len(scene_cuts) / scene_dur_min

        # ── Universal subject signals ──
        person_count = sum(1 for t in samples if self.p.person_timeline.get(t))
        s.person_density = person_count / n

        sal_intensities = [self.p.saliency_hotspot[t]['intensity']
                          for t in samples if t in self.p.saliency_hotspot]
        s.saliency_strength = float(np.mean(sal_intensities)) if sal_intensities else 0

        return s

    def _derive_params(self, s: SceneSignals) -> AdaptiveParams:
        """Derive continuous adaptive parameters from measured signals.

        NO genre labels, NO strategy strings. Just continuous functions
        mapping signal measurements to behavior parameters.

        stability_demand = how much the content wants the crop to hold still
        speaker_demand = how much the content is speech-driven
        action_demand = how much the content wants responsive tracking
        """
        p = AdaptiveParams()

        inv_motion = 1.0 - min(1.0, s.motion_energy / 5.0)
        stability_demand = (s.face_persistence * 0.35
                            + s.speech_density * 0.35
                            + inv_motion * 0.30)

        speaker_demand = (s.speech_density * 0.40
                          + s.speaker_alternation * 0.35
                          + min(1.0, s.spatial_spread) * 0.25)

        inv_face = 1.0 - min(1.0, s.face_density / 3.0)
        action_demand = (min(1.0, s.motion_energy / 5.0) * 0.50
                         + inv_face * 0.25
                         + min(1.0, s.cut_rate_per_min / 30.0) * 0.25)

        # Deadzone
        # Deadzone — minimum movement to trigger a crop update.
        # PROPORTIONAL to crop width so it works on all resolutions:
        #   640px source (crop_w=202): deadzone = 6–16px (3–8%)
        #   3840px source (crop_w=1215): deadzone = 36–97px (3–8%)
        base_dz = 0.03 + stability_demand * 0.04 - action_demand * 0.02
        base_dz = max(0.03, min(0.08, base_dz))
        p.deadzone_px = max(8, int(self.crop_w * base_dz))

        # Hold time
        p.hold_ms = int(200 + stability_demand * 600 - action_demand * 200)
        p.hold_ms = max(100, min(1000, p.hold_ms))

        # ── Fast-cut damper ──
        # When the source has rapid cuts (>10/min), increase hold time and
        # deadzone so the camera doesn't chase every split-second appearance.
        # Proportional to crop width so it works on all resolutions.
        if s.cut_rate_per_min > 10:
            cut_damper = min(1.0, (s.cut_rate_per_min - 10) / 20.0)
            p.hold_ms = max(p.hold_ms, int(400 + cut_damper * 400))
            p.deadzone_px = max(p.deadzone_px, int(self.crop_w * (0.03 + cut_damper * 0.03)))

        # Transition style
        if speaker_demand > 0.4 and s.spatial_spread > 0.3:
            p.use_cut = True
            p.transition_ms = 0
        elif action_demand > 0.6:
            p.use_cut = False
            p.transition_ms = int(100 + (1.0 - action_demand) * 300)
        else:
            p.use_cut = False
            p.transition_ms = int(150 + stability_demand * 200)

        # Speaker weight
        p.speaker_weight = min(1.0, s.speech_density * 0.8 + s.speaker_alternation * 0.4)

        # Anchor blend (0=live, 1=home) — keep moderate to follow face
        # through camera angle changes within a scene. Deadzone handles
        # frame-to-frame noise; anchor_blend just adds gentle stabilization.
        # After SFace consolidation, tracks can span multiple camera angles,
        # so high anchor_blend would fight the face's actual position.
        p.anchor_blend = min(0.40, stability_demand * 0.35 + speaker_demand * 0.15)

        # Responsiveness
        p.responsiveness = max(0.2, min(1.0, 0.3 + action_demand * 0.5 +
                                         (1.0 - stability_demand) * 0.3))

        # ── Universal subject tracking: motion_weight ──
        # How much to trust motion/saliency signals when no face is detected.
        # Derived from signal measurements, not genre labels.
        #   High motion + low faces → follow motion strongly
        #   High person density → follow persons (YOLO), less motion chasing
        #   High saliency → stable anchor on visually important region
        #   Low everything → hold center / last good position
        if s.face_density < 0.1:
            # No faces: signal-derive the motion weight
            motion_factor = min(1.0, s.motion_energy / 5.0)
            # Persons (YOLO) reduce motion_weight because we have a better signal
            person_dampening = s.person_density * 0.4
            p.motion_weight = max(0.1, min(0.9,
                motion_factor * 0.6 + (1.0 - s.motion_concentration) * 0.2
                - person_dampening))
        else:
            # Faces present: motion is barely used (face scoring dominates)
            p.motion_weight = 0.1

        # Label for logging only
        if s.face_density < 0.1 and s.person_density > 0.3:
            p.strategy_label = 'adaptive_person'
        elif s.face_density < 0.1 and action_demand > 0.5:
            p.strategy_label = 'adaptive_motion'
        elif s.face_density < 0.1 and s.saliency_strength > 0.3:
            p.strategy_label = 'adaptive_saliency'
        elif speaker_demand > 0.4 and s.spatial_spread > 0.3:
            p.strategy_label = 'adaptive_speaker'
        elif s.face_density > 0.05:
            p.strategy_label = 'adaptive_face'
        else:
            p.strategy_label = 'adaptive_center'

        # ── TACT: Event-aware strategy modifiers ──
        # Override strategy when the coverage ledger reveals non-speech events.
        # These modifiers only activate when the ledger provides event data.

        # MUSIC SCENE: de-prioritize mouth-motion, follow movement/saliency
        if s.music_density > 0.5:
            p.speaker_weight = min(p.speaker_weight, 0.1)
            p.responsiveness = max(p.responsiveness, 0.6)
            p.strategy_label = 'tact_music_follow'

        # CROWD/APPLAUSE: hold steady, don't chase individual faces
        elif s.crowd_density > 0.4:
            p.speaker_weight = 0.0
            p.deadzone_px = max(p.deadzone_px, int(self.crop_w * 0.12))
            p.hold_ms = max(p.hold_ms, 800)
            p.strategy_label = 'tact_crowd_hold'

        # HIGH-CONFIDENCE DIALOGUE: trust speaker lock fully
        elif s.speech_density > 0.6 and s.confidence_mean > 0.8:
            p.speaker_weight = min(1.0, s.speech_density * 0.9 +
                                    s.speaker_alternation * 0.4)
            p.strategy_label = 'tact_speaker_high_conf'

        # LOW-CONFIDENCE SPEECH: blend speaker lock with face heuristics
        elif s.speech_density > 0.3 and s.confidence_mean < 0.5:
            p.speaker_weight = min(0.6, s.speech_density * 0.4)
            p.strategy_label = 'tact_speaker_low_conf'

        # QUARANTINE-HEAVY: this scene has hallucination issues
        # Discount speaker lock to avoid ghost-lock camera snaps
        if s.quarantine_ratio > 0.15:
            p.speaker_weight *= 0.3
            if 'tact' not in p.strategy_label:
                p.strategy_label = 'tact_quarantine_discount'

        return p

    # ═══════════════════════════════════════════════════════════════════════
    #  UNIVERSAL DECIDE — One function for all content types
    # ═══════════════════════════════════════════════════════════════════════

    def _decide_adaptive(self, start: int, end: int, params: AdaptiveParams) -> List[dict]:
        """Universal keyframe generator — snappy, locked on the active subject.

        Core behavior:
          - LOCK: crop dead-centers on the active face at all times
          - SNAP: when the active subject changes, hard cut instantly
          - HOLD: resist switching targets for hold_ms to prevent flicker
          - ANCHOR: while holding on a target, blend toward home position
                    for stability (no drift from small head movements)
          - PROTECT: ensure face edges aren't clipped at crop boundaries
        """
        samples = [t for t in self.sample_times if start <= t < end]
        if not samples:
            x = clamp_x(self.max_x // 2, self.max_x)
            return [{'time_ms': start, 'x': x, 'transition': 'cut', 'transition_ms': 0}]

        # Reset EMA target at scene boundary (each scene starts fresh)
        if hasattr(self, '_ema_target'):
            del self._ema_target

        # Build per-track home positions (median cx → crop position)
        track_cxs = {}
        track_widths = {}
        for t in samples:
            for f in self.p.face_timeline.get(t, []):
                tid = f.get('track_id', -1)
                if tid >= 0 and (not self._real_tracks or tid in self._real_tracks):
                    track_cxs.setdefault(tid, []).append(f['cx'])
                    track_widths.setdefault(tid, []).append(f.get('w', 0))

        track_homes = {}
        for tid, cxs in track_cxs.items():
            # Cluster positions to avoid averaging across camera angles
            if len(cxs) >= 3:
                bucket_size = max(100, self.crop_w // 3)
                buckets = {}
                for cx in cxs:
                    key = cx // bucket_size
                    buckets.setdefault(key, []).append(cx)
                best_bucket = max(buckets.values(), key=len)
                home_cx = int(np.median(best_bucket))
            else:
                home_cx = int(np.median(cxs))
            track_homes[tid] = clamp_x(home_cx - self.crop_w // 2, self.max_x)

        kfs = []
        prev_x = None
        prev_target_tid = None
        last_switch_ms = start
        last_face_x = self.max_x // 2
        last_face_seen_ms = start - 10000  # long ago (no face seen yet)
        samples_holding = 0  # how many consecutive samples the camera has held position
        # ── Margin-based hysteresis state ──
        challenger_tid = None
        challenger_wins = 0

        # ── Temporal mouth motion accumulator ──
        # Track accumulated mouth motion per track over a sliding window.
        # This separates "has been speaking for the last second" (sustained
        # high mouth motion) from "smiled once" (single-frame spike).
        # At 5fps, window_size=5 = 1 second lookback.
        window_size = 5
        # Pre-build per-track mouth motion history for the entire scene
        track_mouth_history: Dict[int, List[float]] = {}
        for t in samples:
            for f in self.p.face_timeline.get(t, []):
                tid = f.get('track_id', -1)
                if tid >= 0 and (not self._real_tracks or tid in self._real_tracks):
                    track_mouth_history.setdefault(tid, []).append(
                        f.get('mouth_motion', 0))

        # Pre-compute per-sample accumulated mouth motion for each track
        # accumulated_mouth[sample_index] = {track_id: accumulated_value}
        accumulated_mouth: List[Dict[int, float]] = []
        for si, t in enumerate(samples):
            acc = {}
            for f in self.p.face_timeline.get(t, []):
                tid = f.get('track_id', -1)
                if tid < 0 or (self._real_tracks and tid not in self._real_tracks):
                    continue
                # Look back up to window_size samples for this track
                history = track_mouth_history.get(tid, [])
                if not history:
                    acc[tid] = f.get('mouth_motion', 0)
                    continue
                # Find how far into this track's history we are
                # Count how many times this track has appeared up to sample si
                count = 0
                for prev_si in range(max(0, si - window_size), si + 1):
                    prev_t = samples[prev_si]
                    for pf in self.p.face_timeline.get(prev_t, []):
                        if pf.get('track_id', -1) == tid:
                            count += 1
                            acc[tid] = acc.get(tid, 0) + pf.get('mouth_motion', 0)
                            break
                # Normalize by window count so the value is an average, not a sum
                if tid in acc and count > 0:
                    acc[tid] = acc[tid] / count
            accumulated_mouth.append(acc)

        for si, t in enumerate(samples):
            faces = self.p.face_timeline.get(t, [])
            real_faces = [f for f in faces
                          if f.get('track_id', -1) >= 0
                          and (not self._real_tracks
                               or f.get('track_id', -1) in self._real_tracks)]

            # Filter out non-human faces (figurines, artwork, logos)
            # by requiring overlap with a YOLO person detection
            persons_at_t = self.p.person_timeline.get(t, [])
            if persons_at_t and real_faces:
                human_faces = [f for f in real_faces
                               if _face_overlaps_person(f, persons_at_t)]
                if human_faces:  # only filter if we'd keep at least one
                    real_faces = human_faces

            speech_active = self._is_speech_active(t)
            switching = False
            subject_source = None  # reset each sample

            if real_faces:
                # Score faces using ACCUMULATED mouth motion (who's BEEN speaking)
                # instead of instantaneous mouth motion (who moved their mouth THIS frame)
                sw = params.speaker_weight if speech_active else params.speaker_weight * 0.2
                acc_mouth = accumulated_mouth[si] if si < len(accumulated_mouth) else {}

                # Compute mouth motion dominance: what fraction of total mouth
                # motion does each face have? If one face has 90% of the
                # accumulated mouth motion, it's clearly the speaker.
                total_acc_mouth = sum(acc_mouth.get(f.get('track_id', -1), 0)
                                     for f in real_faces) or 0.001

                # When speech is not active: face AREA is the primary signal.
                # The bigger face (closer to camera) is the subject to frame.
                # Without this, two similar-sized faces produce near-equal scores
                # and the camera sits between them, framing neither.
                area_weight = 8.0 if not speech_active else 2.0

                def face_score(f):
                    tid = f.get('track_id', -1)
                    # Use accumulated mouth motion (sustained speaking signal)
                    mouth_acc = acc_mouth.get(tid, f.get('mouth_motion', 0))
                    # Also keep instantaneous for responsiveness
                    mouth_inst = f.get('mouth_motion', 0)
                    # Blend: 70% accumulated (stability), 30% instantaneous (responsiveness)
                    mouth = mouth_acc * 0.7 + mouth_inst * 0.3

                    # Dominance bonus: if this face has most of the mouth motion,
                    # boost it further. This is the "who's the speaker" signal.
                    dominance = acc_mouth.get(tid, 0) / total_acc_mouth
                    dominance_bonus = dominance * 8.0  # strong bonus for dominant speaker

                    motion = f.get('motion', 0)
                    area_norm = f.get('area', 0) * 0.0001
                    saliency = f.get('saliency', 0)
                    speech_s = mouth * 20.0 + dominance_bonus
                    visual_s = motion * 3.0 + area_norm * area_weight + saliency
                    raw_score = sw * speech_s + (1 - sw) * visual_s
                    # Weight by detection confidence — validated false positives
                    # (background artwork, posters) have reduced confidence and
                    # should not compete with real human faces.
                    conf_weight = max(0.15, f.get('confidence', 0.5))
                    return raw_score * conf_weight

                # Score all faces
                scored = [(f, face_score(f)) for f in real_faces]
                scored.sort(key=lambda x: -x[1])
                best_face, best_score = scored[0]
                best_tid = best_face.get('track_id', -1)

                # ── Margin-based hysteresis ──
                # When speech is active, a small margin is enough to switch
                # (speaker changes are meaningful). When speech is NOT active,
                # require a much larger margin — visual-only differences between
                # similar faces are noise, not a reason to move the camera.
                margin_threshold = 5.0 if speech_active else 12.0

                if best_tid != prev_target_tid and prev_target_tid is not None:
                    # Check if the current target is still visible
                    incumbent_faces = [(f, s) for f, s in scored
                                       if f.get('track_id', -1) == prev_target_tid]

                    if not incumbent_faces:
                        # Current target LEFT THE FRAME → switch immediately
                        challenger_tid = None
                        challenger_wins = 0
                        # Allow the switch to proceed
                    else:
                        incumbent_score = incumbent_faces[0][1]
                        margin = best_score - incumbent_score

                        if margin > margin_threshold:
                            # LARGE margin → clear change, switch NOW
                            challenger_tid = None
                            challenger_wins = 0
                        else:
                            # SMALL margin → ambiguous, require confirmation
                            if best_tid == challenger_tid:
                                challenger_wins += 1
                            else:
                                challenger_tid = best_tid
                                challenger_wins = 1

                            if challenger_wins < 2:
                                # Not enough confirmation — keep incumbent
                                best_face = incumbent_faces[0][0]
                                best_tid = prev_target_tid
                                best_score = incumbent_score
                else:
                    # Same target as before — reset challenger
                    challenger_tid = None
                    challenger_wins = 0

                face_w = best_face.get('w', 0)
                face_h = best_face.get('h', 0)

                # ── True-center targeting with full-face containment ──
                # Goal: the ENTIRE face (plus breathing room) must be inside
                # the crop. Not just the face center — the full bounding box
                # including forehead and chin.
                #
                # Edge margin = half the face width + 15% padding. This ensures
                # the face is never clipped by the crop boundary, even when the
                # face is near the edge of the source frame.
                edge_margin = max(20, int(face_w * 0.65))

                # Start by centering the crop on the face center
                center_x = clamp_x(best_face['cx'] - self.crop_w // 2, self.max_x)

                # Compute face edges in source coordinates
                face_left = best_face['cx'] - face_w // 2
                face_right = best_face['cx'] + face_w // 2
                crop_left = center_x
                crop_right = center_x + self.crop_w

                # Full-face containment: if the face bbox + margin extends
                # beyond the crop boundary, shift the crop to contain it.
                if face_left < crop_left + edge_margin:
                    # Face is being clipped on the left side of the crop
                    center_x = clamp_x(face_left - edge_margin, self.max_x)
                elif face_right > crop_right - edge_margin:
                    # Face is being clipped on the right side of the crop
                    center_x = clamp_x(face_right + edge_margin - self.crop_w, self.max_x)

                # ── Hold enforcement ──
                if best_tid != prev_target_tid:
                    if (prev_x is not None
                            and t - last_switch_ms < params.hold_ms
                            and prev_target_tid is not None):
                        # Still in hold period — keep previous position
                        target_x = prev_x
                    else:
                        # Hold expired — SWITCH to new target with hard cut
                        switching = True
                        last_switch_ms = t
                        prev_target_tid = best_tid
                        # On switch: go directly to face center (no blending)
                        target_x = center_x
                else:
                    # Same target as before — blend home vs live
                    ab = params.anchor_blend * 0.5  # moderate reduction
                    if best_tid in track_homes:
                        home_x = track_homes[best_tid]
                        target_x = clamp_x(int(home_x * ab + center_x * (1 - ab)),
                                           self.max_x)
                    else:
                        target_x = center_x

                    # ── Post-blend face containment check ──
                    # The anchor_blend can pull the crop away from the face.
                    # Re-verify the face is fully inside the crop after blending.
                    blended_left = target_x
                    blended_right = target_x + self.crop_w
                    if face_left < blended_left + edge_margin:
                        target_x = clamp_x(face_left - edge_margin, self.max_x)
                    elif face_right > blended_right - edge_margin:
                        target_x = clamp_x(face_right + edge_margin - self.crop_w,
                                           self.max_x)

                last_face_x = target_x
                last_face_seen_ms = t  # remember when we last had a face
            else:
                # ── UNIVERSAL SUBJECT TRACKING (no face detected) ──
                subject_x = None
                subject_source = None

                # 1. YOLO person detection — best non-face signal.
                #    Only used when no face signal is available.
                persons = self.p.person_timeline.get(t, [])
                if subject_x is None and persons:
                    # ── Face proxy: if faces are visible, use the face
                    # position instead of person-box centroid ──
                    # Person boxes cover head-to-toe, so their cx may be
                    # offset from the face by 40-80px in dynamic poses.
                    all_faces_here = self.p.face_timeline.get(t, [])
                    high_conf = [f for f in all_faces_here
                                 if f.get('confidence', 0) >= 0.5
                                 and f.get('area', 0) > 400]
                    # Filter non-human faces using person overlap
                    if high_conf and persons:
                        human_hc = [f for f in high_conf
                                    if _face_overlaps_person(f, persons)]
                        if human_hc:
                            high_conf = human_hc
                    if high_conf:
                        # Use face position as proxy for person centering
                        proxy_face = max(high_conf, key=lambda f: f.get('area', 0))
                        person_cx = proxy_face['cx']
                    else:
                        # No face visible — use largest/most central person box
                        def person_score(p):
                            center_dist = abs(p['cx'] - self.p.src_w / 2) / max(1, self.p.src_w)
                            area_norm = p['area'] / max(1, self.p.src_w * self.p.src_h)
                            return area_norm * 3.0 + (1.0 - center_dist) * 1.0
                        best_person = max(persons, key=person_score)
                        person_cx = best_person['cx']

                    raw_x = clamp_x(person_cx - self.crop_w // 2, self.max_x)

                    # Person containment (only when using person box, not face proxy)
                    if not high_conf:
                        person_margin = max(20, int(best_person['w'] * 0.3))
                        person_left = best_person['x']
                        person_right = best_person['x'] + best_person['w']
                        if person_left < raw_x + person_margin:
                            raw_x = clamp_x(person_left - person_margin, self.max_x)
                        elif person_right > raw_x + self.crop_w - person_margin:
                            raw_x = clamp_x(person_right + person_margin - self.crop_w,
                                           self.max_x)

                    subject_x = raw_x
                    subject_source = 'person'

                # 2. Spectral saliency — finds visually important regions.
                #    Handles: static anime shots, text overlays, game HUDs,
                #    bright subjects on dark backgrounds.
                if subject_x is None:
                    sal = self.p.saliency_hotspot.get(t)
                    if sal and sal['intensity'] > 0.15:
                        subject_x = clamp_x(sal['cx'] - self.crop_w // 2, self.max_x)
                        subject_source = 'saliency'

                # 3. Motion centroid — follows where the action is.
                #    Handles: racing, sports wide shots, anime fights,
                #    explosions, any fast-moving content.
                if subject_x is None:
                    hs = self.p.motion_hotspot.get(t)
                    if hs and hs['intensity'] > 0.02:
                        # Blend with hold position using motion_weight
                        mw = params.motion_weight
                        hotspot_x = clamp_x(hs['cx'] - self.crop_w // 2, self.max_x)
                        hold_x = prev_x if prev_x is not None else last_face_x
                        subject_x = clamp_x(int(mw * hotspot_x + (1 - mw) * hold_x),
                                           self.max_x)
                        subject_source = 'motion'

                # 4. Brightness/contrast center — when nothing else works,
                #    center on the brightest region of the frame.
                #    Handles: dark scenes with one bright element, explosions,
                #    energy beams, UI elements, any content where the "subject"
                #    is simply what stands out visually.
                if subject_x is None:
                    # Use the motion hotspot as a proxy for brightness center
                    # (the motion grid's cell_means correlate with visual activity)
                    hs = self.p.motion_hotspot.get(t)
                    sal = self.p.saliency_hotspot.get(t)
                    if sal and sal['intensity'] > 0.08:
                        subject_x = clamp_x(sal['cx'] - self.crop_w // 2, self.max_x)
                        subject_source = 'brightness'
                    elif hs:
                        subject_x = clamp_x(hs['cx'] - self.crop_w // 2, self.max_x)
                        subject_source = 'brightness'

                # 5. Hold — absolute last resort
                if subject_x is None:
                    subject_x = prev_x if prev_x is not None else last_face_x
                    subject_source = 'hold'

                # ═══════════════════════════════════════════════════════
                # FACE ALWAYS WINS: even when the strategy is non-face
                # (adaptive_saliency, adaptive_person, adaptive_motion),
                # if a face is clearly visible RIGHT NOW, center on it.
                # A camera operator ALWAYS frames the face — saliency,
                # person boxes, and motion are fallbacks for faceless frames.
                # ═══════════════════════════════════════════════════════
                all_faces_at_t = self.p.face_timeline.get(t, [])
                high_conf_faces = [f for f in all_faces_at_t
                                   if f.get('confidence', 0) >= 0.5
                                   and f.get('area', 0) > 400]
                # Filter non-human faces using YOLO person overlap
                if high_conf_faces and persons_at_t:
                    human_hc = [f for f in high_conf_faces
                                if _face_overlaps_person(f, persons_at_t)]
                    if human_hc:
                        high_conf_faces = human_hc
                if high_conf_faces:
                    # PICK ONE: largest face (most prominent in frame)
                    winner = max(high_conf_faces, key=lambda f: f.get('area', 0))
                    face_cx = winner['cx']
                    face_w = winner.get('w', 0)
                    # Center crop on this face with containment
                    override_x = clamp_x(face_cx - self.crop_w // 2, self.max_x)
                    # Containment check
                    face_left = face_cx - face_w // 2
                    face_right = face_cx + face_w // 2
                    edge_m = max(15, int(face_w * 0.5))
                    if face_left < override_x + edge_m:
                        override_x = clamp_x(face_left - edge_m, self.max_x)
                    elif face_right > override_x + self.crop_w - edge_m:
                        override_x = clamp_x(face_right + edge_m - self.crop_w,
                                            self.max_x)
                    subject_x = override_x
                    subject_source = 'face_override'
                    last_face_x = override_x
                    last_face_seen_ms = t  # face override counts as face seen

                target_x = subject_x

            # ════════════════════════════════════════════════════════════════
            #  SNAP-OR-LOCK: the camera either moves decisively or holds
            #  perfectly still. No micro-adjustments, no gradual drift.
            #
            #  This is how professional editors work:
            #    - Small difference from current position → LOCK (hold still)
            #    - Large difference → SNAP (move decisively with eased transition)
            #    - Speaker switch → CUT (instant snap, intentional)
            #
            #  Thresholds are proportional to crop width:
            #    Lock zone:  < 8% of crop width → hold completely still
            #    Snap zone:  > 8% of crop width → move to target with ease
            #    Cut zone:   > 30% of crop width → hard cut (scene change)
            # ════════════════════════════════════════════════════════════════

            # ── Human-editor-style thresholds ──
            # Live-action: smaller lock zone so face corrections are applied.
            # Animated: wider lock zone for stability (less critical to center faces).
            if self.is_live_action:
                lock_threshold = max(12, int(self.crop_w * 0.15))   # 15% = hold unless face moves significantly
            else:
                lock_threshold = max(12, int(self.crop_w * 0.20))   # 20% = stable for non-face

            # ── Low-pass EMA on target position ──
            if not switching:
                if not hasattr(self, '_ema_target'):
                    self._ema_target = target_x
                else:
                    # Live-action: faster EMA to track face movement.
                    # Animated: slower EMA for smooth panning.
                    ema_alpha = 0.30 if self.is_live_action else 0.25
                    self._ema_target = clamp_x(
                        int(ema_alpha * target_x + (1 - ema_alpha) * self._ema_target),
                        self.max_x)
                target_x = self._ema_target
            else:
                # On speaker switch: reset EMA to snap immediately
                self._ema_target = target_x

            # ═══════════════════════════════════════════════════════
            # POST-EMA CENTERING CONSTRAINT
            # If the best face is outside the center 60% of the crop,
            # pull the crop toward the face. This prevents the EMA
            # from leaving faces at the edge of frame.
            # ═══════════════════════════════════════════════════════
            if real_faces:
                face_cx_now = best_face['cx']
                crop_center = target_x + self.crop_w // 2
                face_offset = abs(face_cx_now - crop_center)
                # Live-action: tighter centering (face must be within center 50%).
                # Animated: looser centering (face can be at edge 60%).
                max_offset_pct = 0.28 if self.is_live_action else 0.30
                max_offset = int(self.crop_w * max_offset_pct)

                if face_offset > max_offset:
                    centered_x = clamp_x(face_cx_now - self.crop_w // 2, self.max_x)
                    # Live-action: stronger pull toward face (80% vs 70%)
                    blend = 0.80 if self.is_live_action else 0.70
                    target_x = clamp_x(
                        int(blend * centered_x + (1 - blend) * target_x), self.max_x)
                    self._ema_target = target_x

            if prev_x is None:
                # First keyframe — just set it
                kfs.append({'time_ms': t, 'x': target_x,
                            'transition': 'cut', 'transition_ms': 0})
                prev_x = target_x
            elif switching:
                # Speaker switch — always a deliberate hard cut
                kfs.append({'time_ms': t, 'x': target_x,
                            'transition': 'cut', 'transition_ms': 0})
                prev_x = target_x
            else:
                delta = abs(target_x - prev_x)

                if delta <= lock_threshold:
                    # ── LOCK: hold completely still ──
                    # The target is close enough. Don't move at all.
                    pass  # prev_x stays exactly where it is

                else:
                    # ── PAN or CUT: distance-based transition ──
                    dist_ratio = delta / max(1, self.crop_w)

                    # Live-action: large movements should be CUTS, not eases.
                    # A human editor either holds still or cuts decisively.
                    # Slowly drifting across the frame looks indecisive.
                    if self.is_live_action and dist_ratio > 0.20:
                        kfs.append({'time_ms': t, 'x': target_x,
                                    'transition': 'cut', 'transition_ms': 0})
                        prev_x = target_x
                    else:
                        # Small/medium moves: smooth cubic bezier ease.
                        # Duration scales with distance.
                        if dist_ratio < 0.15:
                            trans_ms = 300
                        elif dist_ratio < 0.30:
                            trans_ms = 500
                        elif dist_ratio < 0.50:
                            trans_ms = 700
                        else:
                            trans_ms = 800

                        kfs.append({'time_ms': t, 'x': target_x,
                                    'transition': 'ease_in_out',
                                    'transition_ms': trans_ms})
                        prev_x = target_x

        if not kfs:
            if track_homes:
                best_tid = max(track_cxs.keys(), key=lambda t: len(track_cxs[t]))
                x = track_homes[best_tid]
            else:
                x = clamp_x(self.max_x // 2, self.max_x)
            kfs.append({'time_ms': start, 'x': x,
                        'transition': 'cut', 'transition_ms': 0})

        kfs = self._validate_face_in_crop(kfs, start, end)
        return kfs


    def _validate_face_in_crop(self, kfs: List[dict], start: int, end: int) -> List[dict]:
        """Safety net: ensure faces are FULLY inside the crop, not clipped.

        Two-level check:
          Level 1: If a face CENTER is completely outside the crop → snap to it
          Level 2: If a face is IN the crop but its edges are CLIPPED by the
                   crop boundary → shift the crop to contain the full face

        This catches:
          - Faces that drifted outside due to EMA smoothing or anchor blending
          - Faces partially clipped at the crop edge (forehead or chin cut off)
          - New faces that appeared after the keyframe was generated
        """
        if not kfs:
            return kfs

        for kf in kfs:
            t = kf['time_ms']
            x = kf['x']

            # Find faces near this keyframe time
            nearby_faces = []
            for sample_t in self.sample_times:
                if abs(sample_t - t) <= 400:
                    faces = self.p.face_timeline.get(sample_t, [])
                    nearby_faces.extend(faces)

            if not nearby_faces:
                continue

            crop_left = x
            crop_right = x + self.crop_w

            # Level 1: Check if ANY face center is inside the crop
            faces_in_crop = [f for f in nearby_faces
                            if crop_left <= f['cx'] <= crop_right]

            if not faces_in_crop:
                # No face in crop at all — snap to the best face
                best_face = max(nearby_faces,
                                key=lambda f: (f.get('mouth_motion', 0) * 10.0 +
                                               f.get('area', 0) * 0.0001
                                              ) * max(0.15, f.get('confidence', 0.5)))
                face_w = best_face.get('w', 0)
                margin = max(20, int(face_w * 0.65))
                new_x = clamp_x(best_face['cx'] - self.crop_w // 2, self.max_x)
                # Containment check
                face_left = best_face['cx'] - face_w // 2
                face_right = best_face['cx'] + face_w // 2
                if face_left < new_x + margin:
                    new_x = clamp_x(face_left - margin, self.max_x)
                elif face_right > new_x + self.crop_w - margin:
                    new_x = clamp_x(face_right + margin - self.crop_w, self.max_x)
                kf['x'] = new_x
                continue

            # Level 2: Check if any face in the crop is partially clipped
            # Find the most important face in the crop (highest score)
            best_in_crop = max(faces_in_crop,
                              key=lambda f: (f.get('mouth_motion', 0) * 10.0 +
                                             f.get('area', 0) * 0.0001))
            face_w = best_in_crop.get('w', 0)
            if face_w < 10:
                continue  # Too small to worry about clipping

            margin = max(20, int(face_w * 0.5))
            face_left = best_in_crop['cx'] - face_w // 2
            face_right = best_in_crop['cx'] + face_w // 2

            # Is the face clipped on either side?
            needs_shift = False
            new_x = x

            if face_left < crop_left + margin:
                # Face clipped on the left — shift crop left
                new_x = clamp_x(face_left - margin, self.max_x)
                needs_shift = True
            elif face_right > crop_right - margin:
                # Face clipped on the right — shift crop right
                new_x = clamp_x(face_right + margin - self.crop_w, self.max_x)
                needs_shift = True

            if needs_shift:
                # Only shift if the correction is small (< 15% of crop width)
                # Large corrections likely mean a different scene — don't fight
                if abs(new_x - x) < self.crop_w * 0.15:
                    kf['x'] = new_x

        return kfs

class Smoother:
    """Post-process keyframes for smooth, natural-feeling output."""

    def __init__(self, max_vel_px_per_sec: float = 2000):
        self.max_vel = max_vel_px_per_sec

    def smooth(self, plan: RenderPlan) -> RenderPlan:
        log = get_logger()
        kfs = plan.keyframes
        if len(kfs) < 2:
            log.log_stage('SMOOTH', f'Skipped (only {len(kfs)} keyframe)')
            return plan

        # Pass 1: Remove temporal duplicates and clamp velocity
        smoothed = [kfs[0]]
        clamped_count = 0
        removed_count = 0
        for i in range(1, len(kfs)):
            kf = dict(kfs[i])
            prev = smoothed[-1]
            dt = (kf['time_ms'] - prev['time_ms']) / 1000.0
            if dt <= 0.001:
                removed_count += 1
                continue

            if kf['transition'] != 'cut':
                dx = abs(kf['x'] - prev['x'])
                vel = dx / dt
                if vel > self.max_vel:
                    max_dx = int(self.max_vel * dt)
                    sign = 1 if kf['x'] > prev['x'] else -1
                    kf['x'] = clamp_x(prev['x'] + sign * max_dx, plan.max_x)
                    clamped_count += 1

            smoothed.append(kf)

        # Pass 2: Remove jitter — if A→B→A pattern within 1 second, remove B
        # This is the most common cause of Stability=0
        dejittered = [smoothed[0]]
        jitter_count = 0
        for i in range(1, len(smoothed)):
            if i >= 2:
                prev2 = dejittered[-2] if len(dejittered) >= 2 else None
                prev1 = dejittered[-1]
                curr = smoothed[i]

                if prev2 is not None:
                    # Check for A→B→A pattern (oscillation)
                    dt_total = (curr['time_ms'] - prev2['time_ms']) / 1000.0
                    dx_back = abs(curr['x'] - prev2['x'])
                    dx_out = abs(prev1['x'] - prev2['x'])

                    # If we bounced back to near where we were within 2.0s
                    if (dt_total < 2.0 and dx_back < plan.crop_w * 0.15
                            and dx_out > plan.crop_w * 0.05):
                        # Remove the middle keyframe (the bounce)
                        dejittered.pop()
                        jitter_count += 1

            dejittered.append(smoothed[i])

        # Pass 2.5: Hold enforcement — after a cut, suppress movement for 800ms.
        # This prevents the "snap then immediately drift" pattern that looks jumpy.
        held = [dejittered[0]]
        hold_enforced = 0
        for i in range(1, len(dejittered)):
            kf = dejittered[i]
            # Find the most recent cut before this keyframe
            last_cut_t = None
            for j in range(len(held) - 1, -1, -1):
                if held[j].get('transition') == 'cut':
                    last_cut_t = held[j]['time_ms']
                    break

            if (last_cut_t is not None
                    and kf.get('transition') != 'cut'
                    and kf['time_ms'] - last_cut_t < 800):
                # Within hold period after cut — suppress this movement
                hold_enforced += 1
                continue

            held.append(kf)

        # Pass 3: Merge keyframes that are very close in both time and position
        merged = [held[0]]
        merge_count = 0

        for i in range(1, len(held)):
            kf = held[i]
            prev = merged[-1]
            dt = (kf['time_ms'] - prev['time_ms']) / 1000.0
            dx = abs(kf['x'] - prev['x'])

            # If less than 500ms apart and less than 50px movement, merge
            if dt < 0.5 and dx < 50:
                merge_count += 1
                continue

            merged.append(kf)

        # Pass 4: Pan consolidation — merge consecutive same-direction
        # moves within 1.5s into a single smooth arc.
        #
        # Before: A→B(+20) → C(+15) → D(+25) in 1.2s = 3 stuttery pans
        # After:  A → D(+60) in 1.2s = 1 smooth cinematic pan
        #
        # Only consolidates ease_in_out transitions (not cuts — those are
        # intentional speaker switches).
        consolidated = [merged[0]]
        consol_count = 0
        i = 1
        while i < len(merged):
            kf = merged[i]
            prev = consolidated[-1]

            # Only consolidate eased moves (cuts are intentional)
            if kf.get('transition') != 'ease_in_out':
                consolidated.append(kf)
                i += 1
                continue

            # Look ahead for consecutive same-direction eased moves
            direction = 1 if kf['x'] > prev['x'] else -1 if kf['x'] < prev['x'] else 0
            if direction == 0:
                consolidated.append(kf)
                i += 1
                continue

            # Collect run of same-direction eased moves within 2.5s
            run_end = i
            for j in range(i + 1, len(merged)):
                nxt = merged[j]
                dt_total = (nxt['time_ms'] - prev['time_ms']) / 1000.0
                if dt_total > 2.5:
                    break
                if nxt.get('transition') != 'ease_in_out':
                    break
                nxt_dir = 1 if nxt['x'] > merged[j-1]['x'] else -1 if nxt['x'] < merged[j-1]['x'] else 0
                if nxt_dir != direction:
                    break
                run_end = j

            if run_end > i:
                # Consolidate: skip intermediate keyframes, go directly
                # to the final position with distance-scaled duration
                final = merged[run_end]
                total_dist = abs(final['x'] - prev['x'])
                dist_ratio = total_dist / max(1, plan.crop_w)
                if dist_ratio < 0.15:
                    trans_ms = 350
                elif dist_ratio < 0.30:
                    trans_ms = 550
                elif dist_ratio < 0.50:
                    trans_ms = 750
                else:
                    trans_ms = 900

                consolidated.append({
                    'time_ms': final['time_ms'],
                    'x': final['x'],
                    'transition': 'ease_in_out',
                    'transition_ms': trans_ms,
                })
                consol_count += (run_end - i)
                i = run_end + 1
            else:
                consolidated.append(kf)
                i += 1

        # Pass 5: Micro-drift suppression — remove eased moves smaller than
        # 5% of crop width. These are too small for the viewer to notice but
        # they add perceived jitter and hurt the stability score. A human editor
        # would never make a 30-pixel adjustment — they'd either hold or
        # make a real move.
        drift_threshold = max(20, int(plan.crop_w * 0.12))
        stabilized = [consolidated[0]]
        drift_suppressed = 0
        for i in range(1, len(consolidated)):
            kf = consolidated[i]
            prev = stabilized[-1]
            # Only suppress eased moves (cuts are intentional)
            if kf.get('transition') == 'ease_in_out':
                dx = abs(kf['x'] - prev['x'])
                if dx < drift_threshold:
                    drift_suppressed += 1
                    continue
            stabilized.append(kf)

        plan.keyframes = stabilized
        log.log_stage('SMOOTH',
            f'Smoothed {len(kfs)} → {len(stabilized)} keyframes '
            f'(clamped {clamped_count} vel, removed {removed_count} dupes, '
            f'dejittered {jitter_count}, merged {merge_count}, '
            f'consolidated {consol_count} pans, hold-enforced {hold_enforced}, '
            f'drift-suppressed {drift_suppressed})')
        return plan


# ═══════════════════════════════════════════════════════════════════════════
#  STAGE 5 — RENDER  (FFmpeg pipe — guaranteed parity with preview)
# ═══════════════════════════════════════════════════════════════════════════

class Exporter:
    """
    Export 9:16 video via FFmpeg.

    GPU acceleration strategy (auto-detected):
      1. NVENC encode (h264_nvenc) — 5-10x faster than libx264
      2. NVDEC decode (hwaccel cuda) — offloads decode to GPU
      3. GPU scaling (scale_cuda) — when full hw pipeline available
      4. Falls back to CPU gracefully if GPU unavailable

    Export methods (tried in order):
      A. Full GPU: hwaccel cuda decode → crop → scale_cuda → h264_nvenc
      B. GPU encode only: CPU decode → crop/scale → h264_nvenc
      C. CPU sendcmd: FFmpeg native crop → libx264
      D. CPU pipe: Python crop → FFmpeg libx264 (slowest, always works)
    """

    def __init__(self, video_path: str, plan: RenderPlan, output_path: str):
        self.video_path = video_path
        self.plan = plan
        self.output_path = output_path
        self.cancelled = False
        self._gpu_caps = None

    def _detect_gpu(self) -> dict:
        """Probe FFmpeg for NVIDIA GPU capabilities."""
        if self._gpu_caps is not None:
            return self._gpu_caps

        caps = {'nvenc': False, 'nvdec': False, 'scale_cuda': False}
        log = get_logger()

        try:
            # Check for h264_nvenc encoder
            result = subprocess.run(
                ['ffmpeg', '-hide_banner', '-encoders'],
                capture_output=True, text=True, timeout=10
            )
            if 'h264_nvenc' in result.stdout:
                caps['nvenc'] = True

            # Check for CUDA hwaccel
            result = subprocess.run(
                ['ffmpeg', '-hide_banner', '-hwaccels'],
                capture_output=True, text=True, timeout=10
            )
            if 'cuda' in result.stdout:
                caps['nvdec'] = True

            # Check for scale_cuda filter
            result = subprocess.run(
                ['ffmpeg', '-hide_banner', '-filters'],
                capture_output=True, text=True, timeout=10
            )
            if 'scale_cuda' in result.stdout or 'scale_npp' in result.stdout:
                caps['scale_cuda'] = True

        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass

        self._gpu_caps = caps
        log.log_stage('RENDER', 'GPU detection',
                       nvenc=caps['nvenc'], nvdec=caps['nvdec'],
                       scale_cuda=caps['scale_cuda'])
        return caps

    def export(self, on_progress: Callable = None) -> bool:
        """Try export methods in order of speed until one succeeds."""
        log = get_logger()
        log.start_timer('export')
        caps = self._detect_gpu()

        tw = self.plan.target_width
        th = self.plan.target_height
        total_frames = int(self.plan.duration_ms / 1000.0 * self.plan.fps)
        log.log_stage('RENDER', f'Export: {tw}x{th}, {total_frames} frames')

        # ── Sanitize keyframes before export ──
        # Ensure sorted, integer x values, within bounds
        self.plan.keyframes.sort(key=lambda k: k['time_ms'])
        for kf in self.plan.keyframes:
            kf['x'] = max(0, min(int(kf['x']), self.plan.max_x))

        # ── Pre-export keyframe reduction ──
        # FFmpeg's expression parser crashes at ~100-200 nesting levels.
        # Reduce keyframes by merging those that are close together and
        # similar in position. This preserves visual behavior while
        # enabling the fast expression-based export methods.
        MAX_EXPORT_KFS = 110  # comfortably under FFmpeg's nesting limit
        export_kfs = list(self.plan.keyframes)

        if len(export_kfs) > MAX_EXPORT_KFS:
            log.log_stage('RENDER',
                f'Reducing {len(export_kfs)} keyframes for FFmpeg expression safety')

            # Progressive merge: increase min_gap until we're under the limit.
            # Start by removing micro-movements, then widen the gap.
            for min_gap_ms in [200, 500, 1000, 2000, 4000]:
                if len(export_kfs) <= MAX_EXPORT_KFS:
                    break
                reduced = [export_kfs[0]]
                for kf in export_kfs[1:]:
                    dt = kf['time_ms'] - reduced[-1]['time_ms']
                    dx = abs(kf['x'] - reduced[-1]['x'])
                    # Keep keyframe if: large time gap, OR significant position change
                    if dt >= min_gap_ms or dx > 40:
                        reduced.append(kf)
                export_kfs = reduced

            # Always keep the last keyframe
            if export_kfs[-1] != self.plan.keyframes[-1]:
                export_kfs.append(self.plan.keyframes[-1])

            log.log_stage('RENDER',
                f'Reduced to {len(export_kfs)} export keyframes')

        # Use reduced keyframes for export (original plan keyframes unchanged)
        original_kfs = self.plan.keyframes
        self.plan.keyframes = export_kfs

        # Build the crop-x FFmpeg expression from keyframes
        x_expr = self._build_crop_expression()

        # Check if expression is safe for FFmpeg
        # Two limits: (1) char length for command line, (2) nesting depth
        # for FFmpeg's expression parser (crashes around 100-200 levels)
        expr_ok = len(x_expr) < 6000 and len(self.plan.keyframes) <= 120
        log.log_stage('RENDER', f'Crop expression: {len(x_expr)} chars, '
                       f'{len(self.plan.keyframes)} keyframes, '
                       f'{"OK" if expr_ok else "TOO LONG/DEEP — will use pipe"}')

        # ── Method A: GPU expression crop (fastest) ──
        if caps['nvenc'] and expr_ok:
            log.log_stage('RENDER', '[Method A] Trying NVENC + expression crop')
            ok = self._export_gpu(x_expr, caps, on_progress)
            if ok:
                self.plan.keyframes = original_kfs  # restore
                self._log_success(log)
                return True
            log.log_stage('RENDER', '[Method A] GPU export failed')

        # ── Method B: CPU expression crop (fast, reliable) ──
        if expr_ok:
            log.log_stage('RENDER', '[Method B] Trying CPU expression crop (libx264)')
            ok = self._export_expression(x_expr, on_progress)
            if ok:
                self.plan.keyframes = original_kfs  # restore
                self._log_success(log)
                return True
            log.log_stage('RENDER', '[Method B] Expression crop failed')

        # ── Method C: Python pipe (always works) ──
        # Restore original (unreduced) keyframes for best interpolation quality
        self.plan.keyframes = original_kfs
        log.log_stage('RENDER', '[Method C] Using Python pipe export (slowest, always works)')
        ok = self._export_pipe(caps.get('nvenc', False), on_progress)
        if ok:
            self._log_success(log)
            return True

        log.log_error('RENDER', 'All export methods failed')
        return False

    def _build_crop_expression(self) -> str:
        """Build an FFmpeg expression for dynamic crop x position.
        Uses simple step values at keyframe times (no interpolation in FFmpeg).
        Interpolation happens at the keyframe level in the planner — FFmpeg
        just needs to step between the computed x positions."""
        kfs = self.plan.keyframes
        max_x = self.plan.max_x

        if not kfs:
            return str(max_x // 2)

        if len(kfs) == 1:
            return str(max(0, min(kfs[0]['x'], max_x)))

        # Build simple nested if(lt(t,T),X,...) — no interpolation, just steps
        # This is much more reliable than trying to do easing in FFmpeg expressions
        parts = []
        for i in range(len(kfs) - 1):
            x = max(0, min(kfs[i]['x'], max_x))
            next_t = kfs[i + 1]['time_ms'] / 1000.0
            parts.append(f"if(lt(t,{next_t:.3f}),{x},")

        # Last value
        last_x = max(0, min(kfs[-1]['x'], max_x))
        parts.append(str(last_x))

        # Close all parentheses
        expr = ''.join(parts) + ')' * (len(kfs) - 1)
        return expr

    def _export_gpu(self, x_expr: str, caps: dict, on_progress) -> bool:
        """Export using NVIDIA GPU: hwaccel decode + crop + NVENC encode."""
        crop_w = self.plan.crop_w
        crop_h = self.plan.crop_h
        crop_y = self.plan.crop_y
        tw = self.plan.target_width
        th = self.plan.target_height

        cmd = ['ffmpeg', '-y']

        if caps.get('nvdec'):
            cmd.extend(['-hwaccel', 'cuda', '-hwaccel_output_format', 'cuda'])

        cmd.extend(['-i', self.video_path])

        if caps.get('nvdec') and caps.get('scale_cuda'):
            # Full GPU pipeline: decode on GPU → download to CPU for crop →
            # upload back → scale on GPU → encode with NVENC
            vf = (f"hwdownload,format=nv12,"
                  f"crop={crop_w}:{crop_h}:'{x_expr}':{crop_y},"
                  f"format=yuv420p,hwupload_cuda,"
                  f"scale_cuda={tw}:{th}")
        else:
            # CPU crop + scale (NVENC still used for encoding if available)
            vf = f"crop={crop_w}:{crop_h}:'{x_expr}':{crop_y},scale={tw}:{th}:flags=lanczos"

        cmd.extend(['-vf', vf])

        # NVENC encoder — high quality settings
        cmd.extend([
            '-c:v', 'h264_nvenc',
            '-preset', 'p4',          # balanced speed/quality
            '-tune', 'hq',            # high quality tuning
            '-rc', 'vbr',             # variable bitrate
            '-cq', '20',              # quality level (lower = better, 18-23 good range)
            '-b:v', '0',              # let CQ drive quality
            '-maxrate', '20M',        # cap bitrate for large files
            '-bufsize', '40M',
            '-pix_fmt', 'yuv420p',
            '-c:a', 'aac', '-b:a', '192k',
            '-movflags', '+faststart',
            self.output_path
        ])

        return self._run_ffmpeg(cmd, on_progress)

    def _export_expression(self, x_expr: str, on_progress) -> bool:
        """Export using FFmpeg expression-based crop + libx264 (CPU).
        Wraps the expression in single quotes so FFmpeg doesn't split on commas."""
        crop_w = self.plan.crop_w
        crop_h = self.plan.crop_h
        crop_y = self.plan.crop_y
        tw = self.plan.target_width
        th = self.plan.target_height

        # Single quotes around the expression protect commas from FFmpeg filter parser
        vf = f"crop={crop_w}:{crop_h}:'{x_expr}':{crop_y},scale={tw}:{th}:flags=lanczos"

        cmd = [
            'ffmpeg', '-y', '-i', self.video_path,
            '-vf', vf,
            '-c:v', 'libx264', '-preset', 'medium', '-crf', '18',
            '-pix_fmt', 'yuv420p',
            '-c:a', 'aac', '-b:a', '192k',
            '-movflags', '+faststart',
            self.output_path
        ]

        return self._run_ffmpeg(cmd, on_progress)

    def _export_pipe(self, use_nvenc: bool, on_progress) -> bool:
        """Fallback: Python crops frames, pipes to FFmpeg."""
        log = get_logger()
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            return False

        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or self.plan.fps
        tw = self.plan.target_width
        th = self.plan.target_height
        crop_w = self.plan.crop_w
        crop_h = self.plan.crop_h
        crop_y = self.plan.crop_y
        max_x = self.plan.max_x

        # Use frame-rate fraction for precision (avoids 23.976... float issues)
        fps_num, fps_den = fps.as_integer_ratio() if isinstance(fps, float) else (int(fps), 1)
        # Simplify large fractions
        if fps_den > 10000:
            fps_str = f'{fps:.6f}'
        else:
            fps_str = f'{fps_num}/{fps_den}'

        cmd = [
            'ffmpeg', '-y',
            '-f', 'rawvideo', '-pix_fmt', 'bgr24',
            '-s', f'{tw}x{th}', '-r', fps_str, '-i', '-',
            '-i', self.video_path,
            '-map', '0:v:0', '-map', '1:a:0?',
        ]

        if use_nvenc:
            cmd.extend(['-c:v', 'h264_nvenc', '-preset', 'p4', '-cq', '20',
                        '-b:v', '0'])
        else:
            cmd.extend(['-c:v', 'libx264', '-preset', 'fast', '-crf', '20'])

        cmd.extend([
            '-pix_fmt', 'yuv420p',
            '-c:a', 'aac', '-b:a', '192k',
            '-movflags', '+faststart',
            self.output_path
        ])

        try:
            # ── CRITICAL FIX: stderr=DEVNULL prevents pipe deadlock ──
            # Previous code used stderr=PIPE but never read it during the
            # frame loop. When FFmpeg filled the stderr pipe buffer (~64KB),
            # it blocked on stderr → stdin blocked → Python blocked → deadlock.
            # For progress tracking we rely on frame count instead.
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                                     stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL)
        except FileNotFoundError:
            cap.release()
            return False

        frame_idx = 0
        export_start = _time.monotonic()

        while True:
            if self.cancelled:
                proc.stdin.close()
                proc.terminate()
                cap.release()
                return False

            ret, frame = cap.read()
            if not ret:
                break

            time_ms = (frame_idx / fps) * 1000
            x = clamp_x(interpolate_x(self.plan.keyframes, time_ms), max_x)

            cropped = frame[crop_y:crop_y + crop_h, x:x + crop_w]
            scaled = cv2.resize(cropped, (tw, th), interpolation=cv2.INTER_LINEAR)

            try:
                proc.stdin.write(scaled.tobytes())
            except BrokenPipeError:
                break

            frame_idx += 1
            if frame_idx % 30 == 0 and on_progress:
                progress = frame_idx / total
                elapsed = _time.monotonic() - export_start
                remaining = (elapsed / max(0.01, progress)) - elapsed if progress > 0.01 else 0
                fps_actual = frame_idx / max(0.001, elapsed)
                on_progress(progress, elapsed, remaining, fps_actual)

        if proc.stdin and not proc.stdin.closed:
            try:
                proc.stdin.close()
            except Exception:
                pass
        proc.wait()
        cap.release()
        return proc.returncode == 0

    def _run_ffmpeg(self, cmd: list, on_progress) -> bool:
        """Run an FFmpeg command, parse progress, return success."""
        import re
        export_start = _time.monotonic()
        duration_sec = self.plan.duration_ms / 1000.0

        try:
            proc = subprocess.Popen(
                cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                universal_newlines=True
            )
        except FileNotFoundError:
            return False

        time_pattern = re.compile(r'time=(\d+):(\d+):(\d+)\.(\d+)')

        while True:
            if self.cancelled:
                proc.terminate()
                return False

            line = proc.stderr.readline()
            if not line:
                break

            match = time_pattern.search(line)
            if match and on_progress:
                h, m, s, cs = (int(match.group(1)), int(match.group(2)),
                               int(match.group(3)), int(match.group(4)))
                current_sec = h * 3600 + m * 60 + s + cs / 100.0
                progress = min(1.0, current_sec / max(0.1, duration_sec))
                elapsed = _time.monotonic() - export_start
                if progress > 0.01:
                    remaining = (elapsed / progress) - elapsed
                    enc_fps = (current_sec * self.plan.fps) / max(0.001, elapsed)
                else:
                    remaining, enc_fps = 0, 0
                on_progress(progress, elapsed, remaining, enc_fps)

        proc.wait()

        if proc.returncode != 0:
            return False

        if on_progress:
            elapsed = _time.monotonic() - export_start
            on_progress(1.0, elapsed, 0, 0)
        return True

    def _log_success(self, log):
        elapsed = log.stop_timer('export')
        output_size = os.path.getsize(self.output_path) if os.path.exists(self.output_path) else 0
        log.log_stage('RENDER', 'Export complete',
                       elapsed_sec=round(elapsed, 2),
                       output_path=self.output_path,
                       output_size_mb=round(output_size / 1048576, 2))


# ═══════════════════════════════════════════════════════════════════════════
#  REFRAME ENGINE — High-level API for ClipAI integration
# ═══════════════════════════════════════════════════════════════════════════

class ReframeEngine:
    """
    Single entry point for the full pipeline.
    Use this in ClipAI container code.

    Example:
        engine = ReframeEngine("input.mp4")
        engine.analyze(on_progress=print)
        engine.plan.save("renderplan.json")
        engine.export("output_9x16.mp4", on_progress=print)

    Supported aspect ratios: '9:16', '1:1', '4:5', '4:3', '3:4', '16:9'
    """

    ASPECT_RATIOS = {
        '9:16': (9, 16),
        '1:1': (1, 1),
        '4:5': (4, 5),
        '4:3': (4, 3),
        '3:4': (3, 4),
        '16:9': (16, 9),
    }

    def __init__(self, video_path: str, sample_fps: float = 5.0,
                 log_dir: str = None, aspect_ratio: str = '9:16',
                 source_language: str = 'auto'):
        self.video_path = video_path
        self.sample_fps = sample_fps
        self.aspect_ratio = aspect_ratio
        self.source_language = source_language
        self.perception: Optional[PerceptionResult] = None
        self.plan: Optional[RenderPlan] = None
        self.log = reset_logger(log_dir)

        # Parse aspect ratio
        if aspect_ratio in self.ASPECT_RATIOS:
            self.ar_w, self.ar_h = self.ASPECT_RATIOS[aspect_ratio]
        else:
            # Try parsing "W:H" format
            try:
                parts = aspect_ratio.split(':')
                self.ar_w, self.ar_h = int(parts[0]), int(parts[1])
            except (ValueError, IndexError):
                self.ar_w, self.ar_h = 9, 16

    def analyze(self, on_progress: Callable = None) -> RenderPlan:
        """Run stages 1-4: perceive → classify → decide → smooth."""
        self.log.log_stage('ENGINE', f'Pipeline start: {os.path.basename(self.video_path)}',
                           aspect_ratio=f'{self.ar_w}:{self.ar_h}',
                           sample_fps=self.sample_fps,
                           source_language=self.source_language)
        self.log.start_timer('total_pipeline')

        # Stage 1: Perception (faces + audio + motion)
        self.log.log_stage('ENGINE', '═══ STAGE 1: PERCEIVE (faces, audio, motion) ═══')
        perceiver = Perceiver(self.video_path, self.sample_fps,
                              source_language=self.source_language)
        self.perception = perceiver.run(on_progress=on_progress)

        # Store audio device info for GUI display
        if hasattr(perceiver, 'audio_intel') and perceiver.audio_intel.available:
            self._perceiver_audio_device = getattr(
                perceiver.audio_intel, 'device_used', 'unknown')

        # Stage 2+3: Classify + Decide
        self.log.log_stage('ENGINE', '═══ STAGE 2+3: CLASSIFY + DECIDE ═══')
        planner = Planner(self.perception, self.ar_w, self.ar_h)
        self.plan = planner.generate()

        # Stage 3.5: Gradient centering for stuck title-card scenes
        self._fix_gradient_centering()

        # Stage 3.6: Predictive anchoring — collapse jittery keyframes
        self._stabilize_keyframes()

        # Stage 4: Smooth
        self.log.log_stage('ENGINE', '═══ STAGE 4: SMOOTH ═══')
        self.log.start_timer('smooth')
        smoother = Smoother()
        self.plan = smoother.smooth(self.plan)
        self.log.stop_timer('smooth')

        # Stage 4.5: Live-action face enforcement
        # In live-action content, EVERY keyframe must have a face in crop.
        # This is the hard constraint that distinguishes live-action behavior.
        if self.perception.is_live_action:
            self._enforce_live_action_faces()

        total_elapsed = self.log.stop_timer('total_pipeline')

        # Final summary
        perc = self.perception
        n_faces = sum(1 for v in perc.face_timeline.values() if v) if perc else 0
        n_segs = len(perc.transcript_segments) if perc else 0
        lang = perc.detected_language if perc else ''
        self.log.log_stage('ENGINE',
            f'═══ PIPELINE COMPLETE ({total_elapsed:.1f}s) ═══\n'
            f'  Face samples with detections: {n_faces}\n'
            f'  Transcript segments: {n_segs} (lang={lang})\n'
            f'  Scenes: {len(self.plan.scenes)}\n'
            f'  Keyframes: {len(self.plan.keyframes)}\n'
            f'  Strategies: {[s["strategy"] for s in self.plan.strategy_log]}')

        return self.plan

    def _final_face_centering(self):
        """Final pass: correct keyframes where the best face is not in crop or off-center.

        This runs AFTER the post-pass and smoother, on the FINAL keyframes.
        It only adjusts x positions — no new keyframes are added, so stability
        is preserved. This catches issues where the predictive anchoring or
        smoother removed safety corrections that were keeping faces in frame.
        """
        if not self.perception or not self.plan:
            return

        log = self.log
        crop_w = self.plan.crop_w
        max_x = self.plan.max_x

        # Build real-track set (tracks with ≥25 samples = ≥5s screen time)
        track_counts = {}
        for faces in self.perception.face_timeline.values():
            for f in faces:
                tid = f.get('track_id', -1)
                if tid >= 0:
                    track_counts[tid] = track_counts.get(tid, 0) + 1
        real_tracks = {tid for tid, cnt in track_counts.items() if cnt >= 25}

        corrected = 0
        for kf in self.plan.keyframes:
            t = kf['time_ms']
            x = kf['x']

            # Find best face at this time (±200ms window)
            best_face = None
            best_score = 0
            for dt in [0, -200, 200, -400, 400]:
                faces = self.perception.face_timeline.get(t + dt, [])
                for f in faces:
                    if f.get('track_id', -1) not in real_tracks:
                        continue
                    # Match evaluator: saliency + mouth_motion, weighted by confidence
                    score = (f.get('saliency', 0) + f.get('mouth_motion', 0)
                            ) * max(0.15, f.get('confidence', 0.5))
                    if score > best_score:
                        best_score = score
                        best_face = f

            if best_face is None:
                continue

            face_cx = best_face['cx']

            # Check 1: face completely outside crop → hard correction
            if face_cx < x or face_cx > x + crop_w:
                kf['x'] = max(0, min(max_x, face_cx - crop_w // 2))
                corrected += 1
                continue

            # Check 2: face in crop but off-center (outside center 50%)
            crop_center = x + crop_w // 2
            offset = abs(face_cx - crop_center)
            if offset > crop_w * 0.25:
                # Blend 75% toward centered — aggressive correction
                centered_x = max(0, min(max_x, face_cx - crop_w // 2))
                kf['x'] = max(0, min(max_x, int(0.75 * centered_x + 0.25 * x)))
                corrected += 1

        if corrected > 0:
            log.log_stage('SMOOTH',
                f'Final face-centering: corrected {corrected} keyframes')

    def _enforce_live_action_faces(self):
        """Hard constraint: in live-action content, ensure every keyframe
        interval has a face in the crop.

        Unlike the predictive anchoring's face inclusion check (which runs
        before smoothing and gets its corrections smoothed away), this runs
        AFTER smoothing as a final guarantee. It checks every 500ms of the
        video, and if the interpolated crop position has no face, it inserts
        a correction keyframe.

        This is what makes live-action reframing behave like a human camera
        operator who ALWAYS keeps a face in frame."""
        if not self.perception or not self.plan:
            return

        log = self.log
        crop_w = self.plan.crop_w
        max_x = self.plan.max_x
        kfs = self.plan.keyframes

        if len(kfs) < 2:
            return

        # Build real-track set
        track_counts = {}
        for faces in self.perception.face_timeline.values():
            for f in faces:
                tid = f.get('track_id', -1)
                if tid >= 0:
                    track_counts[tid] = track_counts.get(tid, 0) + 1
        real_tracks = {tid for tid, cnt in track_counts.items() if cnt >= 25}

        # Sample times from face_timeline
        sample_times = sorted(self.perception.face_timeline.keys())

        def interpolate_x(t_ms):
            """Interpolate crop x at time t_ms from keyframes."""
            if t_ms <= kfs[0]['time_ms']:
                return kfs[0]['x']
            if t_ms >= kfs[-1]['time_ms']:
                return kfs[-1]['x']
            for i in range(len(kfs) - 1):
                if kfs[i]['time_ms'] <= t_ms <= kfs[i + 1]['time_ms']:
                    t0, t1 = kfs[i]['time_ms'], kfs[i + 1]['time_ms']
                    if t1 == t0:
                        return kfs[i]['x']
                    frac = (t_ms - t0) / (t1 - t0)
                    return int(kfs[i]['x'] + frac * (kfs[i + 1]['x'] - kfs[i]['x']))
            return kfs[-1]['x']

        corrections = []
        last_correction_t = -2000  # prevent corrections too close together

        for st in sample_times:
            faces = self.perception.face_timeline.get(st, [])
            real_faces = [f for f in faces
                          if f.get('track_id', -1) >= 0
                          and (not real_tracks
                               or f.get('track_id', -1) in real_tracks)]
            if not real_faces:
                continue

            crop_x = interpolate_x(st)
            crop_left = crop_x
            crop_right = crop_x + crop_w

            # Check if ANY face center is in crop
            any_in_crop = any(crop_left <= f['cx'] <= crop_right for f in real_faces)

            if not any_in_crop and (st - last_correction_t) >= 800:
                # No face in crop — snap to the best face
                best = max(real_faces, key=lambda f: (
                    f.get('mouth_motion', 0) * 10.0 + f.get('area', 0) * 0.0001
                ) * max(0.15, f.get('confidence', 0.5)))
                new_x = clamp_x(best['cx'] - crop_w // 2, max_x)

                # Use cut for large corrections (>20% crop_w) — decisive, not drifty
                dx = abs(new_x - crop_x)
                if dx > crop_w * 0.20:
                    trans_type = 'cut'
                    trans_ms = 0
                else:
                    trans_type = 'ease_in_out'
                    trans_ms = 350

                corrections.append({
                    'time_ms': st,
                    'x': new_x,
                    'transition': trans_type,
                    'transition_ms': trans_ms,
                })
                last_correction_t = st

        if corrections:
            self.plan.keyframes.extend(corrections)
            self.plan.keyframes.sort(key=lambda k: k['time_ms'])
            log.log_stage('SMOOTH',
                f'Live-action face enforcement: inserted {len(corrections)} corrections')

    def _fix_gradient_centering(self):
        """Post-pass: fix stuck-at-left scenes using Sobel gradient centering.

        Title cards, logos, and text overlays often have no face/person detections,
        so the planner's EMA tracker starts near x=0 and never finds the content.
        This pass detects scenes where all keyframes are stuck at the far left
        and uses pixel-level gradient analysis to find where the visual content
        actually is, then recenters the keyframes.

        Conditions (ALL must be true for a scene to be fixed):
          1. Strategy is adaptive_saliency or adaptive_motion (non-face scenes)
          2. Scene has zero face detections from real tracks
          3. Scene has zero YOLO person detections
          4. Maximum keyframe x in the scene is < max_x * 0.30 (stuck at left)
        """
        if not self.plan or not self.perception or not self.video_path:
            return

        log = get_logger()
        max_x = self.plan.max_x
        if max_x <= 0:
            return

        # Threshold: if all keyframes are below this x, the scene is "stuck"
        stuck_threshold = int(max_x * 0.30)
        crop_w = self.plan.crop_w

        # Build real-track set (same logic as Planner)
        global_track_counts = {}
        for faces in self.perception.face_timeline.values():
            seen = set()
            for f in faces:
                tid = f.get('track_id', -1)
                if tid >= 0:
                    seen.add(tid)
            for tid in seen:
                global_track_counts[tid] = global_track_counts.get(tid, 0) + 1
        real_tracks = {tid for tid, n in global_track_counts.items() if n >= 25}

        fixed_scenes = []
        cap = None

        try:
            for scene in self.plan.scenes:
                strategy = scene.get('strategy', '')
                if strategy not in ('adaptive_saliency', 'adaptive_motion'):
                    continue

                s_start = scene['start_ms']
                s_end = scene['end_ms']

                # Check: does this scene have any real face detections?
                scene_has_faces = False
                for t_ms, faces in self.perception.face_timeline.items():
                    if s_start <= t_ms < s_end:
                        for f in faces:
                            tid = f.get('track_id', -1)
                            if tid >= 0 and (not real_tracks or tid in real_tracks):
                                scene_has_faces = True
                                break
                    if scene_has_faces:
                        break

                if scene_has_faces:
                    continue

                # Check: does this scene have YOLO person detections?
                scene_has_persons = False
                for t_ms, persons in self.perception.person_timeline.items():
                    if s_start <= t_ms < s_end and persons:
                        scene_has_persons = True
                        break

                if scene_has_persons:
                    continue

                # Find keyframes in this scene
                scene_kf_indices = []
                for idx, kf in enumerate(self.plan.keyframes):
                    if s_start <= kf['time_ms'] < s_end:
                        scene_kf_indices.append(idx)

                if not scene_kf_indices:
                    continue

                # Check if keyframes are stuck at far left
                kf_max_x = max(self.plan.keyframes[i]['x'] for i in scene_kf_indices)
                if kf_max_x > stuck_threshold:
                    continue

                # ── This scene qualifies for gradient centering ──
                # Read a frame from the middle of the scene
                mid_ms = (s_start + s_end) / 2
                mid_frame_num = int(mid_ms / 1000.0 * self.perception.fps)

                if cap is None:
                    cap = cv2.VideoCapture(self.video_path)
                    if not cap.isOpened():
                        log.log_stage('SMOOTH',
                            '[GRADIENT] Cannot open video for gradient centering')
                        return

                cap.set(cv2.CAP_PROP_POS_FRAMES, mid_frame_num)
                ret, frame = cap.read()
                if not ret or frame is None:
                    continue

                # Compute Sobel gradient magnitude per column
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                h, w = gray.shape

                # ── Corner exclusion: mask out edges where watermarks/ads live ──
                # Typical watermark locations: corners, top/bottom strips.
                # Zero out a margin around the frame edges so gradient energy
                # from TV station logos, social handles, and ad text doesn't
                # pull the centroid to the wrong position.
                edge_margin_x = max(30, int(w * 0.12))   # ~12% horizontal edges
                edge_margin_y = max(20, int(h * 0.15))   # ~15% vertical edges
                mask = np.ones_like(gray, dtype=np.float64)
                # Top-left, top-right corners
                mask[:edge_margin_y, :edge_margin_x] = 0
                mask[:edge_margin_y, w - edge_margin_x:] = 0
                # Bottom-left, bottom-right corners
                mask[h - edge_margin_y:, :edge_margin_x] = 0
                mask[h - edge_margin_y:, w - edge_margin_x:] = 0

                # Horizontal and vertical Sobel
                sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
                sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
                magnitude = np.sqrt(sobel_x**2 + sobel_y**2) * mask

                # Sum gradient magnitude per column → 1D energy profile
                col_energy = magnitude.sum(axis=0)  # shape: (width,)

                # Find energy-weighted centroid (center of visual content)
                total_energy = col_energy.sum()
                if total_energy < 1.0:
                    continue  # blank or uniform frame

                cols = np.arange(len(col_energy))
                centroid_x = int(np.sum(cols * col_energy) / total_energy)

                # Convert centroid to crop position (center crop on centroid)
                gradient_crop_x = clamp_x(centroid_x - crop_w // 2, max_x)

                # Override all keyframes in this scene
                for idx in scene_kf_indices:
                    old_x = self.plan.keyframes[idx]['x']
                    self.plan.keyframes[idx]['x'] = gradient_crop_x

                fixed_scenes.append({
                    'scene_range': f'{s_start/1000:.1f}-{s_end/1000:.1f}s',
                    'strategy': strategy,
                    'old_x': kf_max_x,
                    'gradient_centroid': centroid_x,
                    'new_crop_x': gradient_crop_x,
                })

        finally:
            if cap is not None:
                cap.release()

        if fixed_scenes:
            for fs in fixed_scenes:
                log.log_stage('SMOOTH',
                    f'[GRADIENT] Recentered {fs["scene_range"]} ({fs["strategy"]}): '
                    f'x={fs["old_x"]}→{fs["new_crop_x"]} '
                    f'(gradient centroid={fs["gradient_centroid"]})')
            log.log_stage('SMOOTH',
                f'[GRADIENT] Fixed {len(fixed_scenes)} stuck scene(s) via '
                f'Sobel gradient centering')

    def _stabilize_keyframes(self):
        """Predictive anchoring via per-scene saliency-weighted clustering.

        The planner emits a keyframe every ~200ms, producing noisy positions
        that jitter frame-to-frame. This pass replaces that noise with stable
        per-scene anchor positions by:

          1. Per-scene median clustering — find ONE stable x per scene
          2. Bimodal sub-scene splitting — if keyframes cluster into two
             groups (two speakers), split into two anchors with a clean
             transition at the temporal boundary
          3. Blip removal — positions that snap somewhere and back within
             2 seconds are removed (they're detection noise, not real moves)
          4. Face inclusion check — once per second, if the best face CENTER
             is fully outside the crop, insert a gentle correction
          5. Centering nudge — ONLY non-cut keyframes, ≤20px toward the
             nearest face. NEVER nudge cuts (proven to regress centering).
        """
        if not self.plan or not self.perception:
            return

        log = get_logger()
        kfs = self.plan.keyframes
        if len(kfs) < 2:
            return

        crop_w = self.plan.crop_w
        max_x = self.plan.max_x
        # Cluster separation threshold: positions must differ by this much
        # to be considered two separate clusters (bimodal)
        cluster_gap = max(40, int(crop_w * 0.30))  # 30% of crop width

        # Build real-track set
        global_track_counts = {}
        for faces in self.perception.face_timeline.values():
            seen = set()
            for f in faces:
                tid = f.get('track_id', -1)
                if tid >= 0:
                    seen.add(tid)
            for tid in seen:
                global_track_counts[tid] = global_track_counts.get(tid, 0) + 1
        real_tracks = {tid for tid, n in global_track_counts.items() if n >= 25}

        # Build sorted sample times for fast nearest-neighbor lookup
        sorted_sample_times = sorted(self.perception.face_timeline.keys())

        def nearest_sample(t_ms):
            """Find the nearest perception sample time."""
            if not sorted_sample_times:
                return None
            # Binary search
            import bisect
            idx = bisect.bisect_left(sorted_sample_times, t_ms)
            candidates = []
            if idx > 0:
                candidates.append(sorted_sample_times[idx - 1])
            if idx < len(sorted_sample_times):
                candidates.append(sorted_sample_times[idx])
            best = min(candidates, key=lambda s: abs(s - t_ms))
            return best if abs(best - t_ms) <= 500 else None

        # ══════════════════════════════════════════════════════════════
        # Pass 1: Per-scene clustering — collapse noisy keyframes into
        # 1-2 stable anchor positions per scene
        # ══════════════════════════════════════════════════════════════
        anchored = []
        anchor_count = 0

        for scene in self.plan.scenes:
            s_start = scene['start_ms']
            s_end = scene['end_ms']
            strategy = scene.get('strategy', '')

            # Collect keyframes in this scene
            scene_kfs = [dict(kf) for kf in kfs
                         if s_start <= kf['time_ms'] < s_end]
            if not scene_kfs:
                continue

            # ══════════════════════════════════════════════════════════
            # FACE IS KING: If faces are visible, track them directly.
            # A camera operator ALWAYS centers on the face — saliency,
            # motion, and person boxes are fallbacks for faceless frames.
            # ══════════════════════════════════════════════════════════

            # Collect face positions WITH timestamps (time-ordered)
            face_positions = []  # list of (time_ms, crop_x)
            for t_ms in sorted(self.perception.face_timeline.keys()):
                if s_start <= t_ms < s_end:
                    faces = self.perception.face_timeline[t_ms]
                    real_faces = [f for f in faces
                                  if f.get('track_id', -1) >= 0
                                  and (not real_tracks
                                       or f.get('track_id', -1) in real_tracks)]
                    # Filter non-human faces using person overlap
                    persons_here = self.perception.person_timeline.get(t_ms, [])
                    if persons_here and real_faces:
                        human_f = [f for f in real_faces
                                   if _face_overlaps_person(f, persons_here)]
                        if human_f:
                            real_faces = human_f
                    if real_faces:
                        # PICK ONE: largest face weighted by confidence, never average
                        best = max(real_faces, key=lambda f: f.get('area', 0) *
                                   max(0.15, f.get('confidence', 0.5)))
                        cx = clamp_x(best['cx'] - crop_w // 2, max_x)
                        face_positions.append((t_ms, cx))

            if len(face_positions) >= 3:
                # ── FACE-BEARING SCENE: deadband face tracking ──
                # Follow the face as it moves, but use a deadband to
                # prevent jitter from noisy detections. This creates
                # 1-5 anchors per scene that track face movement while
                # holding still during minor detection noise.
                # Live-action: tighter deadband for responsive face tracking.
                # Animated: wider deadband for stability.
                if self.perception.is_live_action:
                    face_deadband = max(30, int(crop_w * 0.25))  # 25% crop_w
                else:
                    face_deadband = max(30, int(crop_w * 0.30))  # 30% crop_w

                # ── Bimodal detection: two faces on opposite sides ──
                # When two faces are far apart (e.g. Verzuz battle), the
                # "best face" alternates between them frame-by-frame,
                # creating a bounce pattern.  Detect this and commit to
                # one face per time segment instead of oscillating.
                #
                # STRICT conditions to avoid false triggers:
                # 1. Gap between clusters must be > 80% of crop_w
                # 2. Both clusters need substantial representation (≥25% each)
                # 3. Must confirm simultaneous two-face presence at ≥20% of timestamps
                fp_xs = [fp[1] for fp in face_positions]
                sorted_fp = sorted(fp_xs)
                max_gap = 0
                split_val = 0
                for gi in range(1, len(sorted_fp)):
                    gap = sorted_fp[gi] - sorted_fp[gi - 1]
                    if gap > max_gap:
                        max_gap = gap
                        split_val = (sorted_fp[gi - 1] + sorted_fp[gi]) // 2

                left_count = sum(1 for x in fp_xs if x < split_val)
                right_count = sum(1 for x in fp_xs if x >= split_val)
                total_fp = len(fp_xs)
                min_cluster_pct = 0.25

                # Verify simultaneous two-face presence
                simultaneous_count = 0
                if max_gap > crop_w * 0.80:
                    for fp_t, _ in face_positions:
                        faces_here = self.perception.face_timeline.get(fp_t, [])
                        real_here = [f for f in faces_here
                                     if f.get('track_id', -1) >= 0
                                     and (not real_tracks
                                          or f.get('track_id', -1) in real_tracks)]
                        if len(real_here) >= 2:
                            xs_here = [clamp_x(f['cx'] - crop_w // 2, max_x) for f in real_here]
                            has_left = any(x < split_val for x in xs_here)
                            has_right = any(x >= split_val for x in xs_here)
                            if has_left and has_right:
                                simultaneous_count += 1

                is_bimodal = (max_gap > crop_w * 0.80 and
                              left_count >= total_fp * min_cluster_pct and
                              right_count >= total_fp * min_cluster_pct and
                              simultaneous_count >= total_fp * 0.20)

                if is_bimodal:
                    # Two-face commitment strategy: instead of bouncing between
                    # left and right faces, commit to one side for extended
                    # periods.  Use mouth_motion and area to decide which face
                    # to show.  Switch only when the other side shows strong
                    # sustained activity (speaker change).

                    # Classify each timestamp into left/right cluster
                    # and compute activity score per cluster per window
                    left_cluster = int(np.median([x for x in fp_xs if x < split_val]))
                    right_cluster = int(np.median([x for x in fp_xs if x >= split_val]))

                    # For each face_position timestamp, check which faces are
                    # available and their mouth_motion scores
                    committed_positions = []
                    current_side = None  # 'left' or 'right'
                    side_hold_start = 0
                    min_commit_ms = 2000  # hold each side for at least 2 seconds

                    for fp_t, fp_x in face_positions:
                        side = 'left' if fp_x < split_val else 'right'

                        # Get mouth motion for faces at this timestamp
                        faces_here = self.perception.face_timeline.get(fp_t, [])
                        left_activity = 0.0
                        right_activity = 0.0
                        for f in faces_here:
                            f_crop_x = clamp_x(f['cx'] - crop_w // 2, max_x)
                            mouth = f.get('mouth_motion', 0)
                            area_s = f.get('area', 0) * 0.00001
                            activity = mouth * 10.0 + area_s
                            if f_crop_x < split_val:
                                left_activity = max(left_activity, activity)
                            else:
                                right_activity = max(right_activity, activity)

                        if current_side is None:
                            # First position — commit to the more active side
                            current_side = 'left' if left_activity >= right_activity else 'right'
                            side_hold_start = fp_t
                            committed_positions.append(
                                (fp_t, left_cluster if current_side == 'left' else right_cluster))
                        else:
                            time_on_side = fp_t - side_hold_start

                            # Should we switch sides?
                            other_side = 'right' if current_side == 'left' else 'left'
                            other_activity = right_activity if current_side == 'left' else left_activity
                            my_activity = left_activity if current_side == 'left' else right_activity

                            # Switch only after minimum hold AND other side is clearly more active
                            should_switch = (time_on_side >= min_commit_ms and
                                             other_activity > my_activity * 1.5 + 0.1)

                            if should_switch:
                                current_side = other_side
                                side_hold_start = fp_t

                            committed_positions.append(
                                (fp_t, left_cluster if current_side == 'left' else right_cluster))

                    face_positions = committed_positions

                # Start with first face position
                face_anchors = [{
                    'time_ms': face_positions[0][0],
                    'x': face_positions[0][1],
                    'transition': scene_kfs[0].get('transition', 'cut'),
                    'transition_ms': scene_kfs[0].get('transition_ms', 0),
                    'source': 'face_track',
                }]
                current_x = face_positions[0][1]

                for t_ms, fx in face_positions[1:]:
                    if abs(fx - current_x) > face_deadband:
                        # Face moved significantly — create new anchor
                        face_anchors.append({
                            'time_ms': t_ms,
                            'x': fx,
                            'transition': 'ease_in_out',
                            'transition_ms': 400,
                            'source': 'face_track',
                        })
                        current_x = fx

                anchored.extend(face_anchors)
                anchor_count += len(face_anchors)

            else:
                # ── NON-FACE SCENE: scene-level median (proven stable) ──
                xs = [kf['x'] for kf in scene_kfs]

                if len(xs) < 3:
                    anchored.extend(scene_kfs)
                    anchor_count += len(scene_kfs)
                    continue

                # Bimodal detection for two-cluster scenes
                sorted_xs = sorted(xs)
                max_gap = 0
                split_idx = 0
                for i in range(1, len(sorted_xs)):
                    gap = sorted_xs[i] - sorted_xs[i - 1]
                    if gap > max_gap:
                        max_gap = gap
                        split_idx = i

                min_cluster = max(2, len(xs) // 6)

                if (max_gap > cluster_gap
                        and split_idx >= min_cluster
                        and len(sorted_xs) - split_idx >= min_cluster):
                    # BIMODAL: two clusters
                    left_xs = sorted_xs[:split_idx]
                    right_xs = sorted_xs[split_idx:]
                    left_anchor = int(np.median(left_xs))
                    right_anchor = int(np.median(right_xs))
                    split_value = (left_xs[-1] + right_xs[0]) / 2

                    for kf in scene_kfs:
                        kf['x'] = left_anchor if kf['x'] < split_value else right_anchor

                    deduped = [scene_kfs[0]]
                    for kf in scene_kfs[1:]:
                        if kf['x'] != deduped[-1]['x']:
                            if kf.get('transition') != 'cut':
                                kf['transition'] = 'ease_in_out'
                                kf['transition_ms'] = 500
                            deduped.append(kf)
                    anchored.extend(deduped)
                    anchor_count += 2
                else:
                    # UNIMODAL: single anchor
                    anchor_x = int(np.median(xs))
                    first_kf = scene_kfs[0]
                    first_kf['x'] = anchor_x
                    anchored.append(first_kf)
                    anchor_count += 1

        # ══════════════════════════════════════════════════════════════
        # Pass 2: Blip removal — A→B→A patterns within 2 seconds are noise
        # ══════════════════════════════════════════════════════════════
        blip_count = 0
        if len(anchored) >= 3:
            i = 1
            while i < len(anchored) - 1:
                prev = anchored[i - 1]
                curr = anchored[i]
                nxt = anchored[i + 1]

                hold_dur = (nxt['time_ms'] - curr['time_ms']) / 1000.0
                returns_close = abs(nxt['x'] - prev['x']) < crop_w * 0.10

                # Never remove face-tracking keyframes — they follow
                # real face movement, not detection noise
                if curr.get('source') == 'face_track':
                    i += 1
                    continue

                if hold_dur < 2.5 and returns_close:
                    # This is a blip — remove it
                    anchored.pop(i)
                    blip_count += 1
                else:
                    i += 1

        # ══════════════════════════════════════════════════════════════
        # Pass 3: Face inclusion check (1×/sec) — conservative
        # Only correct when face CENTER is fully outside the crop.
        # ══════════════════════════════════════════════════════════════
        inclusion_fixes = 0
        correction_kfs = []

        for check_ms in range(0, self.plan.duration_ms, 200):
            st = nearest_sample(check_ms)
            if st is None:
                continue

            faces = self.perception.face_timeline.get(st, [])
            real_faces = [f for f in faces
                          if f.get('track_id', -1) >= 0
                          and (not real_tracks
                               or f.get('track_id', -1) in real_tracks)]
            if not real_faces:
                continue

            best_face = max(real_faces, key=lambda f: (
                f.get('saliency', 0) + f.get('mouth_motion', 0)
            ) * max(0.15, f.get('confidence', 0.5)))
            face_cx = best_face['cx']

            crop_x = interpolate_x(anchored, check_ms)
            crop_left = crop_x
            crop_right = crop_x + crop_w

            # Only fix if face center is FULLY outside crop (not just at edge)
            if face_cx < crop_left or face_cx > crop_right:
                corrected_x = clamp_x(face_cx - crop_w // 2, max_x)

                # Don't insert too close to existing keyframes
                too_close = any(abs(kf['time_ms'] - check_ms) < 500
                                for kf in anchored)
                if not too_close:
                    correction_kfs.append({
                        'time_ms': check_ms,
                        'x': corrected_x,
                        'transition': 'ease_in_out',
                        'transition_ms': 400,
                    })
                    inclusion_fixes += 1

        if correction_kfs:
            anchored.extend(correction_kfs)
            anchored.sort(key=lambda k: k['time_ms'])

        # ══════════════════════════════════════════════════════════════
        # Pass 4: Centering nudge — NON-CUT keyframes ONLY
        # PROVEN: nudging cuts always regresses centering.
        #   v22: per-frame face → 78→61%
        #   v28: forward-looking → 69→64%
        #   v30: scene-level median → 68→56%
        # ══════════════════════════════════════════════════════════════
        centered_count = 0
        for kf in anchored:
            if kf.get('transition') == 'cut':
                continue  # NEVER nudge cuts

            st = nearest_sample(kf['time_ms'])
            if st is None:
                continue

            faces = self.perception.face_timeline.get(st, [])
            real_faces = [f for f in faces
                          if f.get('track_id', -1) >= 0
                          and (not real_tracks
                               or f.get('track_id', -1) in real_tracks)]
            if not real_faces:
                continue

            crop_center = kf['x'] + crop_w // 2
            # Pick the most salient face (matches evaluator logic), not nearest
            best_face = max(real_faces, key=lambda f: (
                f.get('saliency', 0) + f.get('mouth_motion', 0)
            ) * max(0.2, f.get('confidence', 0.5)))
            ideal_x = clamp_x(best_face['cx'] - crop_w // 2, max_x)
            delta = ideal_x - kf['x']
            if 5 < abs(delta) <= 150:
                nudge = min(60, abs(delta)) * (1 if delta > 0 else -1)
                kf['x'] = clamp_x(kf['x'] + nudge, max_x)
                centered_count += 1

        log.log_stage('SMOOTH',
            f'Predictive anchoring: {len(kfs)} → {len(anchored)} keyframes '
            f'({anchor_count} anchors, {inclusion_fixes} inclusion fixes, '
            f'{blip_count} blips removed, {centered_count} centered)')

        self.plan.keyframes = anchored

    def load_plan(self, path: str):
        """Load a previously generated RenderPlan."""
        self.plan = RenderPlan.load(path)

    def export(self, output_path: str, on_progress: Callable = None) -> bool:
        """Stage 5: render to file."""
        if not self.plan:
            raise RuntimeError("No RenderPlan — call analyze() or load_plan() first")
        exporter = Exporter(self.video_path, self.plan, output_path)
        return exporter.export(on_progress=on_progress)

    def get_crop_at(self, time_ms: float) -> int:
        """Get crop x position at a given time. Used by preview player."""
        if not self.plan or not self.plan.keyframes:
            return 0
        return clamp_x(
            interpolate_x(self.plan.keyframes, time_ms),
            self.plan.max_x
        )

    def evaluate(self, on_progress: Callable = None) -> 'ReframeReport':
        """
        Stage 6: EVALUATE — Automated quality assessment of the reframe.

        Scores every second of the reframed output on five criteria:
          1. Face coverage   — Is a face in the crop when faces exist in source?
          2. Saliency focus  — Is the MOST salient face in the crop?
          3. Stability       — How much does the crop jitter? (lower = better)
          4. Cut coherence   — Do cuts happen at reasonable intervals?
          5. Edge violations  — Are faces cut off at crop edges?

        Returns a ReframeReport with per-second scores, flagged problem
        moments, and an overall grade.
        """
        if not self.plan or not self.perception:
            raise RuntimeError("Run analyze() first")

        log = self.log
        log.start_timer('evaluate')
        log.log_stage('EVALUATE', 'Starting reframe quality assessment')

        evaluator = ReframeEvaluator(self.plan, self.perception)
        report = evaluator.run(on_progress)

        log.stop_timer('evaluate')
        log.log_stage('EVALUATE', 'Assessment complete',
                       overall_grade=report.grade,
                       overall_score=report.overall_score,
                       face_coverage_pct=report.face_coverage_pct,
                       saliency_accuracy_pct=report.saliency_accuracy_pct,
                       problem_count=len(report.problems))

        return report


@dataclass
class ReframeReport:
    """Structured quality report from the evaluator."""
    overall_score: float = 0.0          # 0-100
    grade: str = 'F'                     # A/B/C/D/F
    face_coverage_pct: float = 0.0       # % of face-present seconds with face in crop
    saliency_accuracy_pct: float = 0.0   # % of seconds with BEST face in crop
    centering_pct: float = 0.0           # % of seconds with best face in center third
    stability_score: float = 0.0         # 0-100 (100 = no jitter)
    cut_coherence_score: float = 0.0     # 0-100
    edge_violation_pct: float = 0.0      # % of seconds with face cut at edge

    # Watchability — measures how "human-editor-like" the reframe feels
    watchability_score: float = 0.0      # 0-100 composite
    hold_quality: float = 0.0            # 0-100 (do targets hold long enough?)
    transition_decisiveness: float = 0.0 # 0-100 (are moves committed, not drifty?)
    motion_budget: float = 0.0           # 0-100 (total movement reasonable?)

    # Per-second detail
    second_scores: List[dict] = field(default_factory=list)

    # Flagged problems (timestamps + descriptions)
    problems: List[dict] = field(default_factory=list)

    # Summary stats
    total_seconds: int = 0
    seconds_with_faces: int = 0
    seconds_face_in_crop: int = 0
    seconds_best_face_in_crop: int = 0
    seconds_face_centered: int = 0

    def to_json(self, path: str = None) -> str:
        d = asdict(self)
        s = json.dumps(d, indent=2)
        if path:
            with open(path, 'w') as f:
                f.write(s)
        return s

    def summary(self) -> str:
        """Human-readable summary."""
        lines = [
            f"═══ Reframe Quality Report ═══",
            f"Overall: {self.grade} ({self.overall_score:.0f}/100)",
            f"",
            f"Face coverage:    {self.face_coverage_pct:.0f}%  "
            f"({self.seconds_face_in_crop}/{self.seconds_with_faces} seconds with face in crop)",
            f"Saliency focus:   {self.saliency_accuracy_pct:.0f}%  "
            f"(best face in crop)",
            f"Centering:        {self.centering_pct:.0f}%  "
            f"(best face in center third)",
            f"Stability:        {self.stability_score:.0f}/100",
            f"Cut coherence:    {self.cut_coherence_score:.0f}/100",
            f"Edge violations:  {self.edge_violation_pct:.0f}%",
            f"",
            f"Watchability:     {self.watchability_score:.0f}/100",
            f"  Hold quality:     {self.hold_quality:.0f}/100  (subjects held long enough?)",
            f"  Decisiveness:     {self.transition_decisiveness:.0f}/100  (moves committed?)",
            f"  Motion budget:    {self.motion_budget:.0f}/100  (total movement reasonable?)",
            f"",
            f"Problems found: {len(self.problems)}",
        ]
        if self.problems:
            lines.append("")
            for p in self.problems[:20]:
                t = p['time_sec']
                lines.append(f"  {int(t//60):02d}:{t%60:05.2f}  [{p['severity']}] {p['message']}")
            if len(self.problems) > 20:
                lines.append(f"  ... and {len(self.problems) - 20} more")
        return '\n'.join(lines)


class ReframeEvaluator:
    """Automated quality auditor for reframed video."""

    def __init__(self, plan: RenderPlan, perception: PerceptionResult):
        self.plan = plan
        self.perc = perception

    def run(self, on_progress: Callable = None) -> ReframeReport:
        report = ReframeReport()
        duration_sec = self.plan.duration_ms / 1000.0
        report.total_seconds = int(duration_sec)

        if report.total_seconds == 0:
            return report

        crop_w = self.plan.crop_w
        max_x = self.plan.max_x

        # ── Evaluate every second ──
        prev_x = None
        x_deltas = []
        cut_intervals = []
        last_cut_sec = 0

        for sec in range(report.total_seconds):
            time_ms = sec * 1000
            crop_x = clamp_x(interpolate_x(self.plan.keyframes, time_ms), max_x)

            # Find nearest face data
            nearest_t = self._nearest_sample(time_ms)
            faces = self.perc.face_timeline.get(nearest_t, []) if nearest_t is not None else []

            has_faces = len(faces) > 0
            face_in_crop = False
            best_face_in_crop = False
            edge_violation = False

            if has_faces:
                report.seconds_with_faces += 1

                # Check if ANY face center is in crop
                crop_left = crop_x
                crop_right = crop_x + crop_w
                for f in faces:
                    if crop_left <= f['cx'] <= crop_right:
                        face_in_crop = True
                        # Check edge violation (face bbox extends past crop edge)
                        if f['x'] < crop_left or f['x'] + f['w'] > crop_right:
                            edge_violation = True
                        break

                if face_in_crop:
                    report.seconds_face_in_crop += 1

                # Check if the BEST (most salient) face is in crop
                # Weight by confidence so validated false positives (low conf)
                # don't mislead the grading.
                best_face = max(faces, key=lambda f: (
                    f.get('saliency', 0) + f.get('mouth_motion', 0)
                ) * max(0.2, f.get('confidence', 0.5)))
                if crop_left <= best_face['cx'] <= crop_right:
                    best_face_in_crop = True
                    report.seconds_best_face_in_crop += 1

                    # Check centering: is best face in center third of crop?
                    center_left = crop_left + crop_w // 3
                    center_right = crop_left + (2 * crop_w) // 3
                    face_centered = center_left <= best_face['cx'] <= center_right
                    if face_centered:
                        report.seconds_face_centered += 1

            # Stability: track crop position delta
            if prev_x is not None:
                delta = abs(crop_x - prev_x)
                x_deltas.append(delta)
                # Detect cuts (large jumps)
                if delta > crop_w * 0.3:
                    interval = sec - last_cut_sec
                    cut_intervals.append(interval)
                    last_cut_sec = sec

            prev_x = crop_x

            # Score this second
            sec_score = {
                'time_sec': sec,
                'crop_x': crop_x,
                'n_faces': len(faces),
                'face_in_crop': face_in_crop,
                'best_face_in_crop': best_face_in_crop,
                'edge_violation': edge_violation,
            }
            report.second_scores.append(sec_score)

            # Flag problems
            if has_faces and not face_in_crop:
                report.problems.append({
                    'time_sec': sec,
                    'severity': 'HIGH',
                    'message': f'Face detected but NOT in crop (crop_x={crop_x}, '
                               f'faces at {[f["cx"] for f in faces]})',
                    'type': 'face_missing',
                })
            elif has_faces and not best_face_in_crop and face_in_crop:
                report.problems.append({
                    'time_sec': sec,
                    'severity': 'MED',
                    'message': f'Less salient face in crop; best face at cx={best_face["cx"]}',
                    'type': 'wrong_face',
                })
            if edge_violation:
                report.problems.append({
                    'time_sec': sec,
                    'severity': 'LOW',
                    'message': 'Face partially cut off at crop edge',
                    'type': 'edge_cut',
                })
            if has_faces and best_face_in_crop and not face_centered:
                report.problems.append({
                    'time_sec': sec,
                    'severity': 'MED',
                    'message': f'Best face off-center (cx={best_face["cx"]}, '
                               f'crop center={crop_x + crop_w//2})',
                    'type': 'off_center',
                })

            if on_progress and sec % 10 == 0:
                on_progress(sec / report.total_seconds)

        # ── Compute scores ──

        # Face coverage
        if report.seconds_with_faces > 0:
            report.face_coverage_pct = (
                report.seconds_face_in_crop / report.seconds_with_faces * 100)
            report.saliency_accuracy_pct = (
                report.seconds_best_face_in_crop / report.seconds_with_faces * 100)
            report.centering_pct = (
                report.seconds_face_centered / report.seconds_with_faces * 100)
        else:
            report.face_coverage_pct = 100
            report.saliency_accuracy_pct = 100
            report.centering_pct = 100

        # Stability — measure jitter, NOT intentional speaker switches
        # Exclude large cuts (>30% of crop width) from the average since those are
        # intentional speaker switches, not jitter
        if x_deltas:
            jitter_deltas = [d for d in x_deltas if d < crop_w * 0.3]
            if jitter_deltas:
                avg_jitter = np.mean(jitter_deltas)
                max_reasonable_jitter = crop_w * 0.08  # 8% of crop width per second
                report.stability_score = max(0, min(100,
                    100 - (avg_jitter / max(1, max_reasonable_jitter)) * 50))
            else:
                report.stability_score = 100  # all movements were intentional cuts
        else:
            report.stability_score = 100

        # Cut coherence
        if cut_intervals:
            rapid_cuts = sum(1 for i in cut_intervals if i < 1)
            report.cut_coherence_score = max(0, min(100,
                100 - rapid_cuts * 15))
        else:
            report.cut_coherence_score = 100

        # Edge violations
        edge_violations = sum(1 for s in report.second_scores if s['edge_violation'])
        report.edge_violation_pct = edge_violations / max(1, report.total_seconds) * 100

        # ── Watchability — does this feel like a human editor made it? ──

        # Hold quality: measure how long the crop stays on each target.
        # A human editor holds at least 0.5-1.0 seconds per subject.
        # Penalize rapid micro-movements that never settle.
        if x_deltas:
            # Count "holds" — consecutive seconds with minimal movement
            # 5% crop_w (~61px on 3840): imperceptible tracking adjustments
            hold_lengths = []
            current_hold = 0
            still_thresh = crop_w * 0.05  # 5% = essentially still
            for d in x_deltas:
                if d < still_thresh:
                    current_hold += 1
                else:
                    if current_hold > 0:
                        hold_lengths.append(current_hold)
                    current_hold = 0
            if current_hold > 0:
                hold_lengths.append(current_hold)

            if hold_lengths:
                avg_hold = np.mean(hold_lengths)
                # Score: avg hold of 3+ seconds = 100, 0.5s = 50, 0s = 0
                report.hold_quality = min(100, max(0, avg_hold * 33))
            else:
                report.hold_quality = 0
        else:
            report.hold_quality = 100

        # Transition decisiveness: moves should be quick and committed.
        # A human editor either holds still or moves decisively.
        # Penalize slow drifts (5-30px per second) — they look indecisive.
        if x_deltas:
            # Categorize each second: still (<5%), decisive (>10%), or drifty (5-10%)
            # Using matched thresholds from hold_quality for consistency
            still_count = sum(1 for d in x_deltas if d < still_thresh)
            decisive_count = sum(1 for d in x_deltas if d >= crop_w * 0.10)
            drifty_count = sum(1 for d in x_deltas
                               if still_thresh <= d < crop_w * 0.10)
            total = len(x_deltas)
            # Good = mostly still + some decisive. Bad = lots of drift.
            committed_pct = (still_count + decisive_count) / max(1, total)
            report.transition_decisiveness = min(100, committed_pct * 100)
        else:
            report.transition_decisiveness = 100

        # Motion budget: total pixels of DRIFT movement per minute.
        # Human editors keep drift (non-cut movement) reasonable — too much = nauseating.
        # IMPORTANT: Cuts (instant speaker switches) are intentional edits, NOT drift.
        # Only count interpolated/eased movement between cuts.
        if x_deltas and report.total_seconds > 0:
            # Separate cut deltas from drift deltas.
            # At cut boundaries, the delta is large and instant — not perceivable drift.
            drift_deltas = []
            for d in x_deltas:
                # Large instant jumps (>20% crop_w) are cuts — exclude from drift budget
                if d < crop_w * 0.20:
                    drift_deltas.append(d)
                # else: this is a cut, don't count it as drift

            drift_movement = sum(drift_deltas)
            drift_per_min = drift_movement / max(1, report.total_seconds / 60)
            # Budget: under 2000px/min drift = perfect, over 6000 = terrible
            budget_ratio = drift_per_min / 4000
            report.motion_budget = max(0, min(100, (1 - budget_ratio) * 100))
        else:
            report.motion_budget = 100

        # Composite watchability
        report.watchability_score = (
            report.hold_quality * 0.35 +
            report.transition_decisiveness * 0.35 +
            report.motion_budget * 0.30
        )

        # ── Overall score — now includes watchability ──
        report.overall_score = (
            report.face_coverage_pct * 0.25 +
            report.saliency_accuracy_pct * 0.20 +
            report.centering_pct * 0.10 +
            report.stability_score * 0.10 +
            report.cut_coherence_score * 0.10 +
            report.watchability_score * 0.20 +
            (100 - report.edge_violation_pct) * 0.05
        )

        # Grade
        if report.overall_score >= 90:
            report.grade = 'A'
        elif report.overall_score >= 75:
            report.grade = 'B'
        elif report.overall_score >= 60:
            report.grade = 'C'
        elif report.overall_score >= 40:
            report.grade = 'D'
        else:
            report.grade = 'F'

        if on_progress:
            on_progress(1.0)

        return report

    def _nearest_sample(self, time_ms: int) -> Optional[int]:
        """Find the nearest perception sample to a given time."""
        best_t = None
        best_d = float('inf')
        for t in self.perc.face_timeline:
            d = abs(t - time_ms)
            if d < best_d:
                best_d = d
                best_t = t
        return best_t if best_d < 1000 else None


# ═══════════════════════════════════════════════════════════════════════════
#  GUI — Preview player with source overlay + 9:16 output
# ═══════════════════════════════════════════════════════════════════════════

def run_gui(initial_path: str = None):
    """Launch the tkinter GUI."""
    print("[ClipAI] Starting GUI...")
    try:
        import tkinter as tk
        from tkinter import ttk, filedialog, messagebox
        print("  tkinter imported OK")
    except ImportError as e:
        print(f"\nERROR: tkinter not available: {e}")
        print("Install Python from python.org with 'tcl/tk and IDLE' checked.")
        print("Press Enter to exit...")
        input()
        return

    try:
        from PIL import Image, ImageTk
        print("  Pillow imported OK")
    except ImportError as e:
        import tkinter as tk
        from tkinter import messagebox
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror("Missing Dependency",
            f"Pillow is not installed.\n\nRun:\n  pip install Pillow\n\nError: {e}")
        root.destroy()
        return

    # ═══════════════════════════════════════════════════════════════════════
    #  SUBTITLE ENGINE — Netflix-compliant + TikTok-style segmentation
    # ═══════════════════════════════════════════════════════════════════════
    #
    #  Two subtitle styles, selectable via the GUI dropdown:
    #
    #  NETFLIX (default) — Broadcast-quality, Netflix Timed Text Style Guide:
    #    - Sentence-first segmentation: sentences are the atomic unit, never
    #      split across subtitle events unless too long for one block
    #    - Clause-level splitting for long sentences (after punctuation,
    #      before conjunctions/subordinators/prepositions)
    #    - CPS enforcement: max 20 chars/sec (adult), with out-time extension
    #      up to 0.5s past audio end for reading speed relief
    #    - Max 42 chars/line, max 2 lines, bottom-heavy pyramid shape
    #    - Duration: min 833ms, max 7s, min 83ms gap between events
    #    - Never split: article+noun, adjective+noun, name pairs, aux+verb
    #
    #  TIKTOK — Short-form vertical video (9:16):
    #    - 3–7 words per event, 1–3 seconds per event
    #    - Single line only, max 30 chars (narrower 9:16 frame)
    #    - Breaks at speech pauses and punctuation
    #    - Preserves word-level timestamps for karaoke-style animation
    #    - CPS relaxed to 25 (short-form viewers read faster)
    #
    # ═══════════════════════════════════════════════════════════════════════

    # ── Subtitle constants ──────────────────────────────────────────────

    _SENTENCE_ENDERS = {'.', '!', '?'}
    _PAUSE_THRESHOLD = 0.7  # seconds — gap between words suggesting sentence boundary

    # Abbreviations that end with '.' but aren't sentence boundaries
    _ABBREVS = {'mr', 'mrs', 'ms', 'dr', 'prof', 'sr', 'jr', 'st', 'vs',
                'etc', 'inc', 'ltd', 'corp', 'dept', 'approx', 'govt',
                'sgt', 'cpl', 'pvt', 'lt', 'capt', 'col', 'gen', 'rev'}

    _CLAUSE_PUNCT = {',', ';', ':', '—', '–'}
    _CONJUNCTIONS = {'and', 'but', 'or', 'so', 'yet', 'nor', 'for'}
    _SUBORDINATORS = {'that', 'which', 'who', 'whom', 'whose', 'when',
                      'where', 'while', 'because', 'since', 'if', 'unless',
                      'although', 'though', 'after', 'before', 'until'}
    _PREPOSITIONS = {'in', 'on', 'at', 'to', 'for', 'with', 'from',
                     'by', 'about', 'into', 'through', 'during', 'without',
                     'between', 'among', 'against', 'toward', 'towards',
                     'upon', 'within', 'beyond', 'under', 'over', 'across'}

    # Words that must NOT be separated from the NEXT word (no break after these)
    _NO_BREAK_AFTER = {'the', 'a', 'an', 'my', 'your', 'his', 'her', 'its',
                       'our', 'their', 'this', 'that', 'these', 'those',
                       'no', 'every', 'each', 'some', 'any', 'all', 'both',
                       'few', 'many', 'much', 'such'}

    # ── Flatten words from Whisper segments ─────────────────────────────

    def _flatten_words(segments: List[dict]) -> List[dict]:
        """Extract a flat word stream with timestamps from Whisper segments."""
        all_words = []
        for seg in segments:
            if seg.get('words'):
                for w in seg['words']:
                    word_text = w.get('word', '').strip()
                    if word_text:
                        all_words.append({
                            'word': word_text,
                            'start': w['start'],
                            'end': w['end'],
                        })
            else:
                # No word-level data — estimate timing evenly across segment
                text = seg.get('text', '').strip()
                if not text:
                    continue
                words = text.split()
                if not words:
                    continue
                seg_duration = seg['end_sec'] - seg['start_sec']
                word_duration = seg_duration / len(words)
                for i, word in enumerate(words):
                    all_words.append({
                        'word': word,
                        'start': round(seg['start_sec'] + i * word_duration, 3),
                        'end': round(seg['start_sec'] + (i + 1) * word_duration, 3),
                    })
        return all_words

    # ── Sentence boundary detection ─────────────────────────────────────

    def _detect_sentence_boundaries(words: List[dict]) -> List[dict]:
        """Group a flat word stream into sentences using punctuation + pause detection.

        Returns: [{start_sec, end_sec, text, words: [...]}]
        Each entry is one complete sentence with its constituent words.
        """
        sentences = []
        current_words = []

        for i, w in enumerate(words):
            current_words.append(w)
            word_text = w['word'].rstrip()
            is_sentence_end = False

            # Check for sentence-ending punctuation
            if word_text and word_text[-1] in _SENTENCE_ENDERS:
                # Guard against abbreviations: "Dr.", "Mr.", "U.S.", "3.5"
                bare = word_text.rstrip('.!?').lower()
                if bare in _ABBREVS:
                    pass  # Not a real sentence end
                elif bare.replace('.', '').isdigit():
                    pass  # Decimal number like "3.5"
                elif len(bare) <= 2 and '.' in word_text and bare.isalpha():
                    pass  # Single-letter abbreviation like "U.S."
                else:
                    is_sentence_end = True

            # Check for long pause to next word (implicit sentence boundary)
            if not is_sentence_end and i + 1 < len(words):
                gap = words[i + 1]['start'] - w['end']
                if gap > _PAUSE_THRESHOLD:
                    is_sentence_end = True

            # End of stream
            if i == len(words) - 1:
                is_sentence_end = True

            if is_sentence_end and current_words:
                sentences.append({
                    'start_sec': current_words[0]['start'],
                    'end_sec': current_words[-1]['end'],
                    'text': ' '.join(cw['word'] for cw in current_words),
                    'words': list(current_words),
                })
                current_words = []

        return sentences

    # ── Clause-level splitting for long sentences ───────────────────────

    def _split_at_clause_boundary(words: List[dict], max_chars: int) -> List[List[dict]]:
        """Split a word list into chunks at the best clause boundary.

        Used when a sentence is too long for a single subtitle event.
        Recursively splits until all chunks fit within max_chars.
        Returns list of word-groups, each suitable for one subtitle block.
        """
        full_text = ' '.join(w['word'] for w in words)
        if len(full_text) <= max_chars:
            return [words]

        # Score each word boundary as a potential split point
        best_splits = []
        for i in range(len(words) - 1):
            left_text = ' '.join(w['word'] for w in words[:i + 1])
            right_text = ' '.join(w['word'] for w in words[i + 1:])

            # Skip if either side is too short (< 3 words)
            if i < 2 or len(words) - i - 1 < 2:
                continue

            score = 0.0

            # Clause-separating punctuation on the left word
            left_word = words[i]['word'].rstrip()
            if left_word and left_word[-1] in _CLAUSE_PUNCT:
                score += 4.0
            elif left_word and left_word[-1] in _SENTENCE_ENDERS:
                score += 5.0  # Sentence-ender within a long run

            # Right word is a conjunction / subordinator / preposition
            next_lower = words[i + 1]['word'].lower().rstrip(',.;:!?')
            if next_lower in _CONJUNCTIONS:
                score += 3.0
            elif next_lower in _SUBORDINATORS:
                score += 3.0
            elif next_lower in _PREPOSITIONS and len(right_text) > 15:
                score += 1.5  # Only split before prepositions for longer tails

            # Speech pause bonus (gap between words)
            gap = words[i + 1]['start'] - words[i]['end']
            if gap > 0.25:
                score += 2.0
            elif gap > 0.10:
                score += 1.0

            # Balance bonus — prefer roughly equal halves
            balance = 1.0 - abs(len(left_text) - len(right_text)) / max(1, len(full_text))
            score += balance

            # Penalty: breaking after an article / determiner
            if words[i]['word'].lower().rstrip(',.') in _NO_BREAK_AFTER:
                score -= 5.0

            if score > 0:
                best_splits.append((i, score))

        if not best_splits:
            # No good linguistic break — midpoint fallback
            mid = len(words) // 2
            return [words[:mid], words[mid:]]

        best_splits.sort(key=lambda x: -x[1])
        split_idx = best_splits[0][0]

        left = words[:split_idx + 1]
        right = words[split_idx + 1:]

        # Recursively split if either half is still too long
        result = []
        if len(' '.join(w['word'] for w in left)) > max_chars:
            result.extend(_split_at_clause_boundary(left, max_chars))
        else:
            result.append(left)

        if len(' '.join(w['word'] for w in right)) > max_chars:
            result.extend(_split_at_clause_boundary(right, max_chars))
        else:
            result.append(right)

        return result

    # ── Netflix line breaking (bottom-heavy pyramid) ────────────────────

    def _smart_line_break(text: str, max_line: int) -> str:
        """Break text into 2 lines at the best natural boundary.

        Netflix Timed Text Style Guide rules:
          - Prefer bottom-heavy pyramid (shorter line 1, longer line 2)
          - Break after punctuation (, . ; : ! ? — –)
          - Break before conjunctions and prepositions
          - NEVER break: article+noun, adjective+noun, first+last name,
            auxiliary+verb, subject pronoun+verb
        Falls back to near-midpoint if no good boundary found.
        """
        if len(text) <= max_line:
            return text

        words = text.split()
        if len(words) <= 1:
            return text

        # Preferred break-before words (high bonus)
        _break_before = (_CONJUNCTIONS | _SUBORDINATORS | _PREPOSITIONS |
                         {'the', 'a', 'an', 'is', 'are', 'was', 'were'})

        best_pos = len(text) // 2
        best_score = -999.0

        pos = 0
        for i, word in enumerate(words[:-1]):
            pos += len(word) + 1  # +1 for space
            line1_len = pos - 1
            line2_len = len(text) - pos

            # Skip if either line overflows badly
            if line1_len > max_line + 8 or line2_len > max_line + 8:
                continue

            score = 0.0

            # ── Bonus: breaking after punctuation ──
            if word[-1] in ',.;:!?—–-':
                score += 3.0

            # ── Bonus: breaking before conjunction/preposition ──
            next_word_lower = words[i + 1].lower().rstrip(',.;:!?')
            if next_word_lower in _break_before:
                score += 2.0

            # ── Penalty: breaking between article/determiner and its noun ──
            word_lower = word.lower().rstrip(',.;:!?')
            if word_lower in _NO_BREAK_AFTER:
                score -= 10.0  # Hard penalty — effectively forbidden

            # ── Penalty: breaking "not" / "n't" from previous word ──
            if next_word_lower in ('not', "n't"):
                score -= 8.0

            # ── Bottom-heavy preference (line2 longer than line1) ──
            if line2_len >= line1_len:
                score += 0.5  # Mild preference for bottom-heavy

            # ── Balance bonus (lines within 15 chars of each other) ──
            imbalance = abs(line1_len - line2_len)
            if imbalance <= 5:
                score += 1.0
            elif imbalance <= 15:
                score += 0.5

            # ── Mild midpoint preference ──
            mid_dist = abs(pos - len(text) // 2) / max(1, len(text))
            score += (1.0 - mid_dist) * 0.3

            if score > best_score:
                best_score = score
                best_pos = pos

        return text[:best_pos].rstrip() + '\n' + text[best_pos:].lstrip()

    # ── Build a subtitle block with timing enforcement ──────────────────

    def _make_subtitle_block(words: List[dict], prev_subtitles: List[dict],
                              min_gap: float, min_duration: float,
                              max_duration: float, max_chars_per_line: int,
                              preserve_words: bool = False) -> dict:
        """Build one subtitle block from a list of words, enforcing timing rules."""
        text = ' '.join(w['word'] for w in words)
        start = words[0]['start']
        end = words[-1]['end']

        # Enforce minimum duration
        if end - start < min_duration:
            end = start + min_duration

        # Enforce maximum duration
        if end - start > max_duration:
            end = start + max_duration

        # Enforce minimum gap from previous subtitle
        if prev_subtitles:
            prev_end = prev_subtitles[-1]['end_sec']
            if start < prev_end + min_gap:
                start = round(prev_end + min_gap, 3)
                if start >= end:
                    end = round(start + min_duration, 3)

        # Line-wrap for Netflix: break into max 2 lines
        if len(text) > max_chars_per_line:
            text = _smart_line_break(text, max_chars_per_line)

        block = {
            'start_sec': round(start, 3),
            'end_sec': round(end, 3),
            'text': text,
        }

        # Preserve word timestamps for TikTok karaoke animation
        if preserve_words:
            block['words'] = [dict(w) for w in words]

        return block

    # ── Main entry point: Netflix-style segmentation ────────────────────

    def _chunk_netflix(all_words: List[dict],
                       max_chars_per_line: int = 42,
                       max_lines: int = 2,
                       max_duration: float = 7.0,
                       min_duration: float = 0.833,
                       min_gap: float = 0.083,
                       max_cps: float = 20.0) -> List[dict]:
        """Netflix Timed Text Style Guide compliant segmentation.

        Algorithm:
          1. Detect sentence boundaries from the flat word stream
          2. Each sentence → one subtitle block (if it fits)
          3. Long sentences → split at clause boundaries
          4. CPS validation with out-time extension for reading speed relief
        """
        max_chars = max_chars_per_line * max_lines  # 84

        # Step 1: Reconstruct sentences
        sentences = _detect_sentence_boundaries(all_words)

        subtitles = []

        for sent in sentences:
            text = sent['text']
            duration = sent['end_sec'] - sent['start_sec']
            char_count = len(text.replace('\n', ''))
            cps = char_count / max(0.1, duration)

            # Case A: Sentence fits in one block (chars, duration, and CPS all OK)
            if len(text) <= max_chars and duration <= max_duration and cps <= max_cps:
                block = _make_subtitle_block(
                    sent['words'], subtitles, min_gap, min_duration,
                    max_duration, max_chars_per_line)
                subtitles.append(block)

            # Case B: Sentence too long or too fast — split at clause boundaries
            else:
                chunks = _split_at_clause_boundary(sent['words'], max_chars)
                for chunk_words in chunks:
                    block = _make_subtitle_block(
                        chunk_words, subtitles, min_gap, min_duration,
                        max_duration, max_chars_per_line)

                    # CPS check — if too fast, extend display time
                    block_text = block['text'].replace('\n', '')
                    block_dur = block['end_sec'] - block['start_sec']
                    block_cps = len(block_text) / max(0.1, block_dur)

                    if block_cps > max_cps:
                        # Netflix allows extending out-time up to 12 frames
                        # (~0.5s at 24fps) past the last spoken word
                        needed_duration = len(block_text) / max_cps
                        max_extend = chunk_words[-1]['end'] + 0.5
                        new_end = min(max_extend, block['start_sec'] + needed_duration)
                        # Don't exceed max_duration
                        new_end = min(new_end, block['start_sec'] + max_duration)
                        block['end_sec'] = round(new_end, 3)

                    subtitles.append(block)

        return subtitles

    # ── TikTok-style segmentation ───────────────────────────────────────

    def _chunk_tiktok(all_words: List[dict],
                      max_words: int = 7,
                      min_words: int = 3,
                      max_duration: float = 3.0,
                      min_duration: float = 0.5,
                      max_chars: int = 30,
                      min_gap: float = 0.05,
                      max_cps: float = 25.0) -> List[dict]:
        """TikTok short-form vertical video segmentation.

        Produces short word bursts (3–7 words) with single-line display,
        optimized for 9:16 mobile viewing. Preserves word-level timestamps
        for potential karaoke-style highlight animation.
        """
        subtitles = []
        block_words = []

        def flush_tiktok():
            nonlocal block_words
            if not block_words:
                return
            text = ' '.join(bw['word'] for bw in block_words)
            start = block_words[0]['start']
            end = block_words[-1]['end']

            # Enforce min gap
            if subtitles:
                prev_end = subtitles[-1]['end_sec']
                if start < prev_end + min_gap:
                    start = round(prev_end + min_gap, 3)

            # Enforce min duration
            if end - start < min_duration:
                end = start + min_duration

            # CPS check — extend if too fast
            cps = len(text) / max(0.1, end - start)
            if cps > max_cps:
                needed = len(text) / max_cps
                end = start + needed

            subtitles.append({
                'start_sec': round(start, 3),
                'end_sec': round(end, 3),
                'text': text,
                'words': [dict(bw) for bw in block_words],
            })
            block_words = []

        for i, w in enumerate(all_words):
            block_words.append(w)

            should_flush = False

            # Hard limit: max words
            if len(block_words) >= max_words:
                should_flush = True
            elif len(block_words) >= min_words:
                # Flush at sentence-ending punctuation
                if w['word'].rstrip()[-1:] in '.!?':
                    should_flush = True
                # Flush at clause punctuation
                elif w['word'].rstrip()[-1:] in ',;:':
                    should_flush = True
                # Flush at speech pause (> 0.3s gap to next word)
                elif i + 1 < len(all_words) and all_words[i + 1]['start'] - w['end'] > 0.3:
                    should_flush = True
                # Flush if character limit exceeded
                elif len(' '.join(bw['word'] for bw in block_words)) > max_chars:
                    should_flush = True
                # Flush if duration exceeded
                elif w['end'] - block_words[0]['start'] >= max_duration:
                    should_flush = True

            if should_flush:
                flush_tiktok()

        # Flush remainder
        flush_tiktok()

        return subtitles

    # ── Public API ──────────────────────────────────────────────────────

    def chunk_segments_to_subtitles(segments: List[dict],
                                     style: str = 'netflix',
                                     max_chars_per_line: int = 42,
                                     max_lines: int = 2,
                                     max_duration: float = 7.0,
                                     min_duration: float = 0.833,
                                     min_gap: float = 0.083,
                                     max_cps: float = 20.0) -> List[dict]:
        """Convert word-level transcript segments into properly-timed subtitle blocks.

        Args:
            segments: Whisper segments with per-word timestamps
            style: 'netflix' for broadcast-quality clause-level segmentation,
                   'tiktok' for short-form 3-7 word bursts
            max_chars_per_line: Characters per line (42 Netflix, 30 TikTok)
            max_lines: Lines per subtitle event (2 Netflix, 1 TikTok)
            max_duration: Maximum display time in seconds
            min_duration: Minimum display time (5/6 sec Netflix spec)
            min_gap: Minimum gap between events (2 frames at 24fps)
            max_cps: Maximum characters per second (20 Netflix, 25 TikTok)

        Returns: [{start_sec, end_sec, text}, ...] ready for SRT writing.
                 TikTok style also includes 'words' key with per-word timestamps.
        """
        all_words = _flatten_words(segments)
        if not all_words:
            return segments  # return original if no words found

        if style == 'tiktok':
            return _chunk_tiktok(all_words,
                                 max_chars=30, max_duration=3.0,
                                 min_duration=0.5, min_gap=0.05,
                                 max_cps=25.0)

        # Netflix (default)
        return _chunk_netflix(all_words,
                              max_chars_per_line=max_chars_per_line,
                              max_lines=max_lines,
                              max_duration=max_duration,
                              min_duration=min_duration,
                              min_gap=min_gap,
                              max_cps=max_cps)

    class App:
        def __init__(self, root):
            self.root = root
            root.title("ClipAI Reframer — 16:9 → 9:16")
            root.geometry("1300x860")
            root.configure(bg='#1a1a1a')

            self.engine: Optional[ReframeEngine] = None
            self.cap: Optional[cv2.VideoCapture] = None
            self._video_path: Optional[str] = None
            self.playing = False
            self.frame_idx = 0
            self.total_frames = 0
            self.fps = 30.0
            self.src_w = 0
            self.src_h = 0
            self._photos = {}  # prevent GC
            self._analyze_start = 0.0
            self._export_start = 0.0
            self._last_export_path: Optional[str] = None
            self._clip_candidates: list = []
            self._clip_preview_end_frame: Optional[int] = None  # stop playback here
            self._ffplay_proc = None  # audio playback subprocess
            self._play_wall_start = 0.0   # wall clock when play started
            self._play_frame_start = 0    # frame index when play started

            self._build()
            if initial_path:
                root.after(100, lambda: self._open(initial_path))

        def _build(self):
            BG = '#1a1a1a'
            FG = '#e0e0e0'
            BTN = {'bg': '#2d2d2d', 'fg': FG, 'activebackground': '#444',
                   'activeforeground': '#fff', 'bd': 0,
                   'font': ('Segoe UI', 10), 'cursor': 'hand2',
                   'padx': 10, 'pady': 4}

            # ── Toolbar ──
            bar = tk.Frame(self.root, bg=BG)
            bar.pack(fill='x', padx=10, pady=(8, 2))

            tk.Label(bar, text="ClipAI Reframer", bg=BG, fg='#fff',
                     font=('Segoe UI', 15, 'bold')).pack(side='left')

            r = tk.Frame(bar, bg=BG)
            r.pack(side='right')
            self.btn_load = tk.Button(r, text="Open Video", **BTN, command=self._browse)
            self.btn_load.pack(side='left', padx=3)
            self.btn_analyze = tk.Button(r, text="Analyze", **BTN, state='disabled',
                                         command=self._run_analyze)
            self.btn_analyze.pack(side='left', padx=3)
            self.btn_export = tk.Button(r, text="Export", **{**BTN, 'bg': '#c04828'},
                                        state='disabled', command=self._run_export)
            self.btn_export.pack(side='left', padx=3)
            self.btn_save = tk.Button(r, text="Save Plan", **BTN, state='disabled',
                                      command=self._save_plan)
            self.btn_save.pack(side='left', padx=3)
            self.btn_loadp = tk.Button(r, text="Load Plan", **BTN, state='disabled',
                                       command=self._load_plan)
            self.btn_loadp.pack(side='left', padx=3)
            self.btn_logs = tk.Button(r, text="View Logs", **BTN,
                                      command=self._view_logs)
            self.btn_logs.pack(side='left', padx=3)
            self.btn_grade = tk.Button(r, text="Grade", **BTN, state='disabled',
                                       command=self._run_evaluate)
            self.btn_grade.pack(side='left', padx=3)
            self.btn_clips = tk.Button(r, text="Find Clips",
                **{**BTN, 'bg': '#2870a0'},
                state='disabled', command=self._run_clipper)
            self.btn_clips.pack(side='left', padx=3)

            # Aspect ratio selector
            tk.Label(r, text="Ratio:", bg=BG, fg='#aaa',
                     font=('Segoe UI', 9)).pack(side='left', padx=(12, 2))
            self._aspect_var = tk.StringVar(value='9:16')
            aspect_menu = ttk.Combobox(r, textvariable=self._aspect_var,
                                        values=['9:16', '1:1', '4:5', '4:3', '3:4'],
                                        state='readonly', width=5)
            aspect_menu.pack(side='left', padx=2)
            aspect_menu.bind('<<ComboboxSelected>>',
                             lambda e: self.btn_export.configure(
                                 text=f"Export {self._aspect_var.get()}"))

            # ── Second toolbar row: Language + SRT ──
            bar2 = tk.Frame(self.root, bg=BG)
            bar2.pack(fill='x', padx=10, pady=(0, 2))

            tk.Label(bar2, text="Source:", bg=BG, fg='#aaa',
                     font=('Segoe UI', 9)).pack(side='left')
            self._src_lang_var = tk.StringVar(value='auto')
            src_lang = ttk.Combobox(bar2, textvariable=self._src_lang_var,
                                     values=['auto', 'en', 'es', 'fr', 'de', 'it', 'pt',
                                             'ja', 'ko', 'zh', 'ar', 'hi', 'ru', 'nl',
                                             'tr', 'pl', 'sv', 'th', 'vi', 'id'],
                                     state='readonly', width=5)
            src_lang.pack(side='left', padx=(2, 8))

            tk.Label(bar2, text="Translate to:", bg=BG, fg='#aaa',
                     font=('Segoe UI', 9)).pack(side='left')
            self._tgt_lang_var = tk.StringVar(value='en')
            tgt_lang = ttk.Combobox(bar2, textvariable=self._tgt_lang_var,
                                     values=['none', 'en', 'es', 'fr', 'de', 'it', 'pt',
                                             'ja', 'ko', 'zh', 'ar', 'hi', 'ru', 'nl',
                                             'tr', 'pl', 'sv', 'th', 'vi', 'id'],
                                     state='readonly', width=5)
            tgt_lang.pack(side='left', padx=2)

            tk.Label(bar2, text="Subs:", bg=BG, fg='#aaa',
                     font=('Segoe UI', 9)).pack(side='left', padx=(8, 0))
            self._sub_style_var = tk.StringVar(value='netflix')
            sub_style = ttk.Combobox(bar2, textvariable=self._sub_style_var,
                                      values=['netflix', 'tiktok'],
                                      state='readonly', width=7)
            sub_style.pack(side='left', padx=2)

            self.btn_srt = tk.Button(bar2, text="Save SRT", **BTN,
                                      command=lambda: self._save_transcript_as('srt'))
            self.btn_srt.pack(side='left', padx=(12, 3))

            self.btn_txt = tk.Button(bar2, text="Save TXT", **BTN,
                                      command=lambda: self._save_transcript_as('txt'))
            self.btn_txt.pack(side='left', padx=3)

            self.btn_translate = tk.Button(bar2, text="Translate", **BTN,
                                            command=self._run_translate)
            self.btn_translate.pack(side='left', padx=3)

            # ── Canvases ──
            mid = tk.Frame(self.root, bg=BG)
            mid.pack(fill='both', expand=True, padx=10, pady=4)

            left = tk.Frame(mid, bg=BG)
            left.pack(side='left', fill='both', expand=True)
            tk.Label(left, text="Source — orange = crop region, green = faces, cyan = subjects",
                     bg=BG, fg='#999', font=('Segoe UI', 9)).pack(anchor='w')
            self.c_src = tk.Canvas(left, bg='#0d0d0d', highlightthickness=0,
                                   width=720, height=405)
            self.c_src.pack(pady=2)

            right = tk.Frame(mid, bg=BG)
            right.pack(side='right', padx=(10, 0))
            tk.Label(right, text="9:16 Preview",
                     bg=BG, fg='#999', font=('Segoe UI', 9)).pack(anchor='w')
            self.c_prev = tk.Canvas(right, bg='#0d0d0d', highlightthickness=0,
                                    width=240, height=427)
            self.c_prev.pack(pady=2)

            # ── Info ──
            info = tk.Frame(right, bg=BG)
            info.pack(fill='x', pady=(6, 0))
            self.lbl_strat = tk.Label(info, text="Strategy: —", bg=BG, fg=FG,
                                      font=('Segoe UI', 10))
            self.lbl_strat.pack(anchor='w')
            self.lbl_cropx = tk.Label(info, text="Crop X: —", bg=BG, fg=FG,
                                      font=('Segoe UI', 10))
            self.lbl_cropx.pack(anchor='w')
            self.lbl_nfaces = tk.Label(info, text="Faces: —", bg=BG, fg=FG,
                                       font=('Segoe UI', 10))
            self.lbl_nfaces.pack(anchor='w')
            self.lbl_subjects = tk.Label(info, text="Subjects: —", bg=BG, fg=FG,
                                         font=('Segoe UI', 10))
            self.lbl_subjects.pack(anchor='w')
            self.lbl_kfs = tk.Label(info, text="Keyframes: —", bg=BG, fg=FG,
                                    font=('Segoe UI', 10))
            self.lbl_kfs.pack(anchor='w')
            self.lbl_audio = tk.Label(info, text="Audio: —", bg=BG, fg=FG,
                                      font=('Segoe UI', 10))
            self.lbl_audio.pack(anchor='w')
            self.lbl_analysis_time = tk.Label(info, text="Analysis: —", bg=BG, fg=FG,
                                              font=('Segoe UI', 10))
            self.lbl_analysis_time.pack(anchor='w')

            # ── Controls ──
            ctrl = tk.Frame(self.root, bg=BG)
            ctrl.pack(fill='x', padx=10, pady=(2, 0))

            self.btn_play = tk.Button(ctrl, text="▶", bg='#333', fg='#eee',
                                      activebackground='#555', bd=0,
                                      font=('Segoe UI', 16), width=3,
                                      command=self._toggle_play)
            self.btn_play.pack(side='left')

            tk.Button(ctrl, text="⏮", bg='#333', fg='#aaa', bd=0,
                      font=('Segoe UI', 12), width=3,
                      command=self._prev_kf).pack(side='left', padx=2)
            tk.Button(ctrl, text="⏭", bg='#333', fg='#aaa', bd=0,
                      font=('Segoe UI', 12), width=3,
                      command=self._next_kf).pack(side='left', padx=2)

            self.lbl_time = tk.Label(ctrl, text="00:00.000 / 00:00.000",
                                     bg=BG, fg='#ccc', font=('Consolas', 10))
            self.lbl_time.pack(side='left', padx=12)

            # ── Seek ──
            self.seek_var = tk.IntVar(value=0)
            self.seek = tk.Scale(ctrl, from_=0, to=100, orient='horizontal',
                                 variable=self.seek_var, command=self._on_seek,
                                 bg=BG, fg='#888', troughcolor='#333',
                                 highlightthickness=0, showvalue=False,
                                 sliderrelief='flat', activebackground='#d85a30')
            self.seek.pack(side='left', fill='x', expand=True, padx=(8, 0))

            # Volume control
            tk.Label(ctrl, text="🔊", bg=BG, fg='#888',
                     font=('Segoe UI', 10)).pack(side='left', padx=(8, 0))
            self._volume_var = tk.IntVar(value=100)
            self._vol_slider = tk.Scale(ctrl, from_=0, to=100, orient='horizontal',
                                         variable=self._volume_var,
                                         command=self._on_volume_change,
                                         bg=BG, fg='#888', troughcolor='#333',
                                         highlightthickness=0, showvalue=False,
                                         sliderrelief='flat', activebackground='#d85a30',
                                         length=80)
            self._vol_slider.pack(side='left', padx=(2, 0))

            # ── Timeline ──
            self.c_tl = tk.Canvas(self.root, bg='#222', highlightthickness=0, height=44)
            self.c_tl.pack(fill='x', padx=10, pady=(4, 0))

            # ── Clips Panel (hidden until clips are found) ──
            self._clips_panel = tk.Frame(self.root, bg='#1e1e1e')
            # Don't pack yet — shown by _show_clips_panel()

            clips_header = tk.Frame(self._clips_panel, bg='#1e1e1e')
            clips_header.pack(fill='x', padx=8, pady=(6, 2))
            self._clips_title_lbl = tk.Label(clips_header, text="Discovered Clips",
                bg='#1e1e1e', fg='#88bbdd', font=('Segoe UI', 10, 'bold'))
            self._clips_title_lbl.pack(side='left')
            tk.Button(clips_header, text="▼ Hide", bg='#333', fg='#aaa', bd=0,
                      font=('Segoe UI', 8), command=self._toggle_clips_panel,
                      cursor='hand2').pack(side='right')

            # Treeview for clips list
            tree_frame = tk.Frame(self._clips_panel, bg='#1e1e1e')
            tree_frame.pack(fill='x', padx=8, pady=2)

            style = ttk.Style()
            style.configure("Clips.Treeview", background='#252525',
                            foreground='#ddd', fieldbackground='#252525',
                            font=('Segoe UI', 9), rowheight=28)
            style.configure("Clips.Treeview.Heading", background='#333',
                            foreground='#aaa', font=('Segoe UI', 9, 'bold'))
            style.map("Clips.Treeview", background=[('selected', '#2870a0')])

            cols = ("title", "time", "dur", "score", "source")
            self._clips_tree = ttk.Treeview(tree_frame, columns=cols,
                show='headings', height=5, style="Clips.Treeview",
                selectmode='browse')
            self._clips_tree.heading("title", text="Title / Hook")
            self._clips_tree.heading("time", text="Time")
            self._clips_tree.heading("dur", text="Dur")
            self._clips_tree.heading("score", text="Score")
            self._clips_tree.heading("source", text="Source")
            self._clips_tree.column("title", width=240, minwidth=120)
            self._clips_tree.column("time", width=120, minwidth=80)
            self._clips_tree.column("dur", width=50, minwidth=40)
            self._clips_tree.column("score", width=55, minwidth=40)
            self._clips_tree.column("source", width=90, minwidth=60)

            clips_scroll = ttk.Scrollbar(tree_frame, orient='vertical',
                                         command=self._clips_tree.yview)
            self._clips_tree.configure(yscrollcommand=clips_scroll.set)
            self._clips_tree.pack(side='left', fill='x', expand=True)
            clips_scroll.pack(side='right', fill='y')

            self._clips_tree.bind('<<TreeviewSelect>>', self._on_clip_select)

            # Clip detail + preview buttons
            clip_ctrl = tk.Frame(self._clips_panel, bg='#1e1e1e')
            clip_ctrl.pack(fill='x', padx=8, pady=(2, 2))

            self._clip_info_lbl = tk.Label(clip_ctrl, text="Select a clip to preview",
                bg='#1e1e1e', fg='#999', font=('Segoe UI', 9), anchor='w',
                wraplength=500, justify='left')
            self._clip_info_lbl.pack(side='left', fill='x', expand=True)

            self._btn_clip_stop = tk.Button(clip_ctrl, text="⏹ Stop",
                bg='#553333', fg='#eee', bd=0, font=('Segoe UI', 9),
                padx=8, cursor='hand2', command=self._stop_clip_preview)
            self._btn_clip_stop.pack(side='right', padx=2)

            self._btn_clip_preview = tk.Button(clip_ctrl, text="▶ Preview Clip",
                bg='#2870a0', fg='#fff', bd=0, font=('Segoe UI', 9, 'bold'),
                padx=10, cursor='hand2', command=self._preview_selected_clip)
            self._btn_clip_preview.pack(side='right', padx=2)

            # Crop offset slider for per-clip reframe adjustment
            crop_row = tk.Frame(self._clips_panel, bg='#1e1e1e')
            crop_row.pack(fill='x', padx=8, pady=(0, 6))
            tk.Label(crop_row, text="Crop X offset:", bg='#1e1e1e', fg='#888',
                     font=('Segoe UI', 9)).pack(side='left')
            self._clip_crop_var = tk.IntVar(value=0)
            self._clip_crop_slider = tk.Scale(crop_row, from_=-200, to=200,
                orient='horizontal', variable=self._clip_crop_var,
                bg='#1e1e1e', fg='#aaa', highlightthickness=0,
                troughcolor='#333', font=('Segoe UI', 8), length=250,
                command=self._on_clip_crop_change)
            self._clip_crop_slider.pack(side='left', padx=4)
            self._clip_crop_lbl = tk.Label(crop_row, text="0 px", bg='#1e1e1e',
                fg='#aaa', font=('Segoe UI', 9), width=8)
            self._clip_crop_lbl.pack(side='left')
            tk.Button(crop_row, text="Reset", bg='#333', fg='#aaa', bd=0,
                      font=('Segoe UI', 8), padx=4, cursor='hand2',
                      command=lambda: self._clip_crop_var.set(0)).pack(side='left', padx=4)

            # ── Status ──
            sf = tk.Frame(self.root, bg='#222', height=26)
            sf.pack(fill='x', side='bottom')
            sf.pack_propagate(False)
            self.lbl_status = tk.Label(sf, text="Ready", bg='#222', fg='#888',
                                       font=('Segoe UI', 9), anchor='w')
            self.lbl_status.pack(fill='x', padx=8, pady=3)

            # ── Keys ──
            self._scrub_active = False
            self._scrub_direction = 0
            self.root.bind('<space>', lambda e: self._toggle_play())
            self.root.bind('<Left>', lambda e: self._step(-1))
            self.root.bind('<Right>', lambda e: self._step(1))
            self.root.bind('<Home>', lambda e: self._goto(0))
            # Held arrow keys for scrubbing
            self.root.bind('<KeyPress-Left>', self._on_key_press)
            self.root.bind('<KeyRelease-Left>', self._on_key_release)
            self.root.bind('<KeyPress-Right>', self._on_key_press)
            self.root.bind('<KeyRelease-Right>', self._on_key_release)
            self.root.bind('<KeyPress-Down>', self._on_key_press)
            self.root.bind('<KeyRelease-Down>', self._on_key_release)

            # Double-click canvases for fullscreen
            self.c_src.bind('<Double-Button-1>', self._fullscreen_source)
            self.c_prev.bind('<Double-Button-1>', self._fullscreen_preview)

        # ── File ops ──

        def _browse(self):
            p = filedialog.askopenfilename(
                filetypes=[("Video", "*.mp4 *.mkv *.avi *.mov *.webm"), ("All", "*.*")])
            if p:
                self._open(p)

        def _open(self, path):
            if self.cap:
                self.cap.release()
            self.cap = cv2.VideoCapture(path)
            if not self.cap.isOpened():
                messagebox.showerror("Error", f"Cannot open {path}")
                return

            self._video_path = path
            self.engine = None  # will be created on Analyze with current ratio
            self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
            self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.src_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.src_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.frame_idx = 0
            self.seek.configure(to=max(1, self.total_frames - 1))
            self.btn_analyze.configure(state='normal')
            self.btn_loadp.configure(state='normal')
            self.btn_export.configure(text=f"Export {self._aspect_var.get()}")
            self._status(f"Loaded: {os.path.basename(path)} "
                         f"({self.src_w}×{self.src_h} @ {self.fps:.1f}fps)")
            self._render_frame(0)

        def _save_plan(self):
            if not self.engine or not self.engine.plan:
                return
            p = filedialog.asksaveasfilename(defaultextension=".json",
                                              filetypes=[("JSON", "*.json")])
            if p:
                self.engine.plan.save(p)
                self._status(f"Plan saved: {p}")

        def _load_plan(self):
            p = filedialog.askopenfilename(filetypes=[("JSON", "*.json")])
            if not p or not self.engine:
                return
            self.engine.load_plan(p)
            self._on_plan_ready()

        # ── Analysis ──

        def _run_analyze(self):
            if not self.cap or not self._video_path:
                return

            # ── Let user adjust clip settings before analysis ──
            try:
                from clipai_clipper import run_clipper_settings
                config_path = os.path.join(
                    os.path.dirname(__file__), "clipper_config.json")
                run_clipper_settings(self.root, config_path,
                                     confirm_text="Analyze")
                # Config is saved to disk whether confirmed or cancelled —
                # _run_clipper_auto will load it after analysis completes.
                # If cancelled, defaults (or last saved settings) are used.
            except ImportError:
                pass  # clipai_clipper.py not present — skip silently

            ar = self._aspect_var.get()
            src_lang = self._src_lang_var.get()
            self.engine = ReframeEngine(self._video_path,
                log_dir=os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs"),
                aspect_ratio=ar, source_language=src_lang)
            self.btn_analyze.configure(state='disabled', text="Analyzing...")
            self.btn_export.configure(text=f"Export {ar}")
            self._analyze_start = _time.monotonic()
            self._analyze_current_stage = 'faces'
            self._analyze_stage_start = self._analyze_start
            self._analyze_stage_times = {}  # stage_name → elapsed seconds
            self.lbl_analysis_time.configure(text="Analysis: running...")
            self._status(f"[1/4] Detecting faces ({ar})...")

            def work():
                # Stage 1: Perceive (faces + motion)
                self._analyze_current_stage = 'faces'
                self._analyze_stage_start = _time.monotonic()

                perceiver = Perceiver(self._video_path, self.engine.sample_fps,
                                      source_language=src_lang)

                def face_progress(p):
                    self.root.after(0, self._prog, 'faces', p)

                self.engine.perception = perceiver.run(on_progress=face_progress)
                self._analyze_stage_times['faces'] = _time.monotonic() - self._analyze_stage_start

                # Store audio device info
                if hasattr(perceiver, 'audio_intel') and perceiver.audio_intel.available:
                    self.engine._perceiver_audio_device = getattr(
                        perceiver.audio_intel, 'device_used', 'unknown')
                    # Keep reference for Whisper native translate (audio→English)
                    self._audio_intel_ref = perceiver.audio_intel

                # Stage 2: Audio was already done inside Perceiver.run()
                # Check if transcription happened
                perc = self.engine.perception
                if perc and perc.transcript_segments:
                    self.root.after(0, self._prog, 'audio_done', 1.0)

                # Stage 3: Plan
                self._analyze_current_stage = 'plan'
                self._analyze_stage_start = _time.monotonic()
                self.root.after(0, self._prog, 'plan', 0.0)

                planner = Planner(self.engine.perception, self.engine.ar_w, self.engine.ar_h)
                self.engine.plan = planner.generate()
                self._analyze_stage_times['plan'] = _time.monotonic() - self._analyze_stage_start
                self.root.after(0, self._prog, 'plan', 1.0)

                # Stage 3.5: Gradient centering for stuck title-card scenes
                self.engine._fix_gradient_centering()

                # Stage 3.6: Predictive anchoring — collapse jittery keyframes
                self.engine._stabilize_keyframes()

                # Stage 4: Smooth
                self._analyze_current_stage = 'smooth'
                self._analyze_stage_start = _time.monotonic()
                self.root.after(0, self._prog, 'smooth', 0.0)

                smoother = Smoother()
                self.engine.plan = smoother.smooth(self.engine.plan)
                self._analyze_stage_times['smooth'] = _time.monotonic() - self._analyze_stage_start

                self.root.after(0, self._on_plan_ready)

            threading.Thread(target=work, daemon=True).start()

        def _prog(self, stage, p):
            total_elapsed = _time.monotonic() - self._analyze_start

            # Stage weights (approximate % of total pipeline time):
            # faces=40%, audio=40%, plan=15%, smooth=5%
            stage_weights = {'faces': 0.40, 'audio': 0.40, 'plan': 0.15, 'smooth': 0.05}
            stage_offsets = {'faces': 0.0, 'audio': 0.40, 'plan': 0.80, 'smooth': 0.95}

            if stage == 'audio_done':
                overall_pct = 80
                stage_label = "[2/4] Audio transcription complete"
            elif stage == 'faces':
                overall_pct = int(p * stage_weights['faces'] * 100)
                nf = 0
                perc = self.engine.perception if self.engine else None
                if perc and perc.face_timeline:
                    nf = sum(1 for v in perc.face_timeline.values() if v)
                stage_label = f"[1/4] Detecting faces ({nf} found)"
            elif stage == 'plan':
                overall_pct = int((stage_offsets['plan'] + p * stage_weights['plan']) * 100)
                stage_label = "[3/4] Planning reframe"
            elif stage == 'smooth':
                overall_pct = int((stage_offsets['smooth'] + p * stage_weights['smooth']) * 100)
                stage_label = "[4/4] Smoothing keyframes"
            else:
                overall_pct = int(p * 100)
                stage_label = "Analyzing"

            overall_pct = min(99, max(0, overall_pct))
            elapsed_str = self._fmt_duration(total_elapsed)

            if overall_pct > 2:
                total_estimated = total_elapsed / (overall_pct / 100.0)
                remaining = max(0, total_estimated - total_elapsed)
                eta_str = self._fmt_duration(remaining)
            else:
                eta_str = "calculating..."

            # Show per-stage timing if we have completed stages
            stage_info = ""
            if self._analyze_stage_times:
                parts = []
                for s, t in self._analyze_stage_times.items():
                    parts.append(f"{s}={t:.0f}s")
                stage_info = f"  [{', '.join(parts)}]"

            self._status(
                f"{stage_label}  {overall_pct}%  |  "
                f"{elapsed_str} elapsed, ~{eta_str} remaining{stage_info}")

        def _on_plan_ready(self):
            elapsed = _time.monotonic() - self._analyze_start
            self.btn_analyze.configure(state='normal', text="Analyze")
            self.btn_export.configure(state='normal')
            self.btn_save.configure(state='normal')
            self.btn_grade.configure(state='normal')
            self.btn_clips.configure(state='normal')
            plan = self.engine.plan
            n_kf = len(plan.keyframes)
            strats = set(s['strategy'] for s in plan.strategy_log)
            self.lbl_kfs.configure(text=f"Keyframes: {n_kf}")

            # Show total analysis time
            if elapsed >= 60:
                mins = int(elapsed // 60)
                secs = int(elapsed % 60)
                self.lbl_analysis_time.configure(text=f"Analysis: {mins}m {secs}s")
            else:
                self.lbl_analysis_time.configure(text=f"Analysis: {elapsed:.1f}s")

            # ── Summary of what was completed ──
            perc = self.engine.perception
            completed = []

            # Face detection results
            n_face_samples = sum(1 for v in perc.face_timeline.values() if v) if perc else 0
            completed.append(f"{n_face_samples} face samples")

            # Transcription results
            if perc and perc.transcript_segments:
                n_seg = len(perc.transcript_segments)
                lang = perc.detected_language or '?'
                speech_secs = len(perc.speech_active) * 0.1
                # Show which device Whisper used
                whisper_dev = ''
                try:
                    if hasattr(self.engine, '_perceiver_audio_device'):
                        whisper_dev = f" [{self.engine._perceiver_audio_device}]"
                except Exception:
                    pass
                self.lbl_audio.configure(
                    text=f"Audio: {n_seg} segments, {lang}, {speech_secs:.0f}s speech{whisper_dev}")
                self.btn_srt.configure(state='normal')
                self.btn_translate.configure(state='normal')
                completed.append(f"{n_seg} transcript segments ({lang})")

                # Auto-save source SRT + TXT
                if self._video_path:
                    base = os.path.splitext(self._video_path)[0]
                    self._write_srt(perc.transcript_segments, f"{base}.{lang}.srt")
                    self._write_txt(perc.transcript_segments, f"{base}.{lang}.txt")
                    self.btn_srt.configure(text=f"Save SRT ({lang})")
                    self.btn_txt.configure(text=f"Save TXT ({lang})")
                    completed.append(f"saved {lang}.srt + {lang}.txt")

                # Auto-translate if target language differs from source
                tgt = self._tgt_lang_var.get()
                src = perc.detected_language or self._src_lang_var.get()
                if src == 'auto':
                    src = lang
                if tgt not in ('none', '', src):
                    self.btn_translate.configure(state='disabled')
                    self._status(f"[4/4] Translating {src} → {tgt}...")

                    def auto_translate():
                        translated = self._translate_segments(
                            perc.transcript_segments, src, tgt)
                        self.root.after(0, self._on_translate_done, translated, src, tgt)

                    threading.Thread(target=auto_translate, daemon=True).start()
                else:
                    self._status(f"Done in {self._fmt_duration(elapsed)} — "
                                 f"{', '.join(completed)}")
            elif perc and perc.speaker_timeline:
                self.lbl_audio.configure(
                    text=f"Audio: diarization ({len(set(perc.speaker_timeline.values()))} speakers)")
                self._status(f"Done in {self._fmt_duration(elapsed)} — {', '.join(completed)}")
            else:
                self.lbl_audio.configure(text="Audio: run 'pip install faster-whisper' for transcription")
                self._status(f"Done in {self._fmt_duration(elapsed)} — {', '.join(completed)}")

            self._draw_timeline()
            self._render_frame(self.frame_idx)

            # Auto-trigger clip finding on the source video
            self.root.after(500, self._run_clipper_auto)

        # ── Export ──

        def _run_export(self):
            if not self.engine or not self.engine.plan:
                return
            p = filedialog.asksaveasfilename(defaultextension=".mp4",
                                              filetypes=[("MP4", "*.mp4")])
            if not p:
                return
            self.btn_export.configure(state='disabled')
            self._export_start = _time.monotonic()
            self._status("Exporting...")

            def export_progress(progress, elapsed, remaining, enc_fps):
                self.root.after(0, self._export_prog,
                                progress, elapsed, remaining, enc_fps)

            def work():
                ok = self.engine.export(p, on_progress=export_progress)
                # Save log summary after export
                try:
                    self.engine.log.save_summary()
                except Exception:
                    pass
                self.root.after(0, self._export_done, ok, p)

            threading.Thread(target=work, daemon=True).start()

        def _export_prog(self, progress, elapsed, remaining, enc_fps):
            pct = int(progress * 100)
            elapsed_str = self._fmt_duration(elapsed)
            remain_str = self._fmt_duration(remaining)
            self._status(f"Exporting {pct}%  |  {elapsed_str} elapsed, "
                         f"~{remain_str} remaining  |  {enc_fps:.0f} fps")

        def _export_done(self, ok, path):
            self.btn_export.configure(state='normal')
            elapsed = _time.monotonic() - self._export_start

            # Enable transcript buttons if we have transcript data
            if self.engine and self.engine.perception and self.engine.perception.transcript_segments:
                self.btn_srt.configure(state='normal')
                self.btn_translate.configure(state='normal')

            if ok:
                self._last_export_path = path
                size_mb = os.path.getsize(path) / 1048576 if os.path.exists(path) else 0
                ar = self._aspect_var.get()
                self._status(f"Exported {ar} in {self._fmt_duration(elapsed)}: "
                             f"{os.path.basename(path)} ({size_mb:.1f} MB)")
                log_path = self.engine.log.log_path if self.engine else ""
                messagebox.showinfo("Export Complete",
                    f"{ar} video saved:\n{path}\n\n"
                    f"Time: {self._fmt_duration(elapsed)}\n"
                    f"Size: {size_mb:.1f} MB\n\n"
                    f"Log: {log_path}")
            else:
                self._status("Export failed — check logs")
                log_path = self.engine.log.log_path if self.engine else ""
                messagebox.showerror("Export Failed",
                    f"FFmpeg export failed.\n\nCheck log:\n{log_path}")

        # ── Playback ──

        def _toggle_play(self):
            if not self.cap:
                return
            self.playing = not self.playing
            self.btn_play.configure(text="⏸" if self.playing else "▶")
            if self.playing:
                # Clear any clip preview boundary — user wants free playback
                self._clip_preview_end_frame = None
                # Start both video and audio from current frame
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.frame_idx)
                self._play_wall_start = _time.monotonic()
                self._play_frame_start = self.frame_idx
                self._start_audio(self.frame_idx / self.fps)
                self._play_tick()
            else:
                self._stop_audio()

        def _play_tick(self):
            if not self.playing:
                return

            # Wall-clock sync: calculate target frame from elapsed time
            elapsed = _time.monotonic() - self._play_wall_start
            target_frame = self._play_frame_start + int(elapsed * self.fps)

            if target_frame >= self.total_frames:
                self.playing = False
                self.btn_play.configure(text="▶")
                self._stop_audio()
                self.frame_idx = self.total_frames - 1
                self._render_frame(self.frame_idx)
                self.seek_var.set(self.frame_idx)
                self._clip_preview_end_frame = None
                return

            # Stop at clip preview boundary
            if (self._clip_preview_end_frame is not None
                    and target_frame >= self._clip_preview_end_frame):
                self.playing = False
                self.btn_play.configure(text="▶")
                self._stop_audio()
                self.frame_idx = self._clip_preview_end_frame
                self._render_frame(self.frame_idx)
                self.seek_var.set(self.frame_idx)
                self._clip_preview_end_frame = None
                self._status("Clip preview finished")
                return

            # Skip frames to keep up with wall clock
            frames_behind = target_frame - self.frame_idx
            if frames_behind > 1:
                skip = min(frames_behind - 1, 10)
                for _ in range(skip):
                    self.cap.grab()
                self.frame_idx += skip
            elif frames_behind < 0:
                # Video ahead of clock — wait
                self.root.after(8, self._play_tick)
                return

            ret, frame = self.cap.read()
            if not ret:
                self.playing = False
                self.btn_play.configure(text="▶")
                self._stop_audio()
                return

            self.frame_idx += 1
            self._render_frame_fast(self.frame_idx, frame)
            self.seek_var.set(self.frame_idx)

            self.root.after(8, self._play_tick)

        def _render_frame_fast(self, idx, frame):
            """Lightweight render for playback — skips face boxes and label updates."""
            time_ms = idx / self.fps * 1000

            if self.engine and self.engine.plan and self.engine.plan.keyframes:
                crop_w = self.engine.plan.crop_w
                crop_h = self.engine.plan.crop_h
                crop_y = self.engine.plan.crop_y
                max_x = self.engine.plan.max_x
                crop_x = clamp_x(interpolate_x(self.engine.plan.keyframes, time_ms), max_x)
            else:
                ar = self._aspect_var.get()
                ar_parts = ar.split(':')
                ar_w, ar_h = int(ar_parts[0]), int(ar_parts[1])
                crop_h = self.src_h
                crop_w = round(self.src_h * ar_w / ar_h) if ar_h > ar_w else self.src_w
                crop_w = min(crop_w, self.src_w)
                crop_h = min(crop_h, self.src_h)
                crop_y = max(0, (self.src_h - crop_h) // 2)
                max_x = max(0, self.src_w - crop_w)
                crop_x = max_x // 2

            # Source canvas — fast path (no face boxes, no overlay math)
            dw, dh = 720, 405
            scale = dw / self.src_w
            disp = cv2.resize(frame, (dw, dh), interpolation=cv2.INTER_NEAREST)
            dx = int(crop_x * scale)
            dcw = int(crop_w * scale)
            cv2.rectangle(disp, (dx, 0), (dx + dcw - 1, dh - 1), (216, 90, 48), 2)

            rgb = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)
            self._photos['src'] = ImageTk.PhotoImage(img)
            self.c_src.delete('all')
            self.c_src.create_image(0, 0, anchor='nw', image=self._photos['src'])

            # Preview canvas
            safe_x = max(0, min(crop_x, self.src_w - crop_w))
            cropped = frame[crop_y:crop_y + crop_h, safe_x:safe_x + crop_w]
            pw, ph = 240, 427
            prev = cv2.resize(cropped, (pw, ph), interpolation=cv2.INTER_NEAREST)
            prev_rgb = cv2.cvtColor(prev, cv2.COLOR_BGR2RGB)
            img_p = Image.fromarray(prev_rgb)
            self._photos['prev'] = ImageTk.PhotoImage(img_p)
            self.c_prev.delete('all')
            self.c_prev.create_image(0, 0, anchor='nw', image=self._photos['prev'])

            # Lightweight time display
            ts = time_ms / 1000
            total_s = self.total_frames / self.fps
            self.lbl_time.configure(
                text=f"{int(ts//60):02d}:{ts%60:06.3f} / "
                     f"{int(total_s//60):02d}:{total_s%60:06.3f}")

        def _step(self, d):
            """Step one frame. Called on single arrow key press."""
            self.playing = False
            self.btn_play.configure(text="▶")
            self._stop_audio()
            self.frame_idx = max(0, min(self.total_frames - 1, self.frame_idx + d))
            self._render_frame(self.frame_idx)
            self.seek_var.set(self.frame_idx)

        def _on_seek(self, val):
            f = int(val)
            if f != self.frame_idx:
                self.frame_idx = f
                self._render_frame(f)
                if self.playing:
                    # Restart sync from new position
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, f)
                    self._play_wall_start = _time.monotonic()
                    self._play_frame_start = f
                    self._start_audio(f / self.fps)

        def _goto(self, f):
            self.frame_idx = f
            self._render_frame(f)
            self.seek_var.set(f)
            if self.playing:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, f)
                self._play_wall_start = _time.monotonic()
                self._play_frame_start = f
                self._start_audio(f / self.fps)

        # ── Arrow key hold for scrubbing ──

        def _on_key_press(self, event):
            """Handle held arrow keys for continuous scrubbing."""
            if event.keysym == 'Left':
                if not self._scrub_active:
                    self._scrub_active = True
                    self._scrub_direction = -1
                    self._stop_audio()
                    self._scrub_tick()
            elif event.keysym == 'Right':
                if not self._scrub_active:
                    self._scrub_active = True
                    self._scrub_direction = 1
                    self._stop_audio()
                    self._scrub_tick()
            elif event.keysym == 'Down':
                # Down arrow: frame-by-frame forward with audio
                if not self._scrub_active:
                    self._scrub_active = True
                    self._scrub_direction = 1
                    self._start_audio(self.frame_idx / self.fps)
                    self._scrub_tick()

        def _on_key_release(self, event):
            """Stop scrubbing when arrow key is released."""
            if event.keysym in ('Left', 'Right', 'Down'):
                self._scrub_active = False
                if event.keysym == 'Down':
                    self._stop_audio()

        def _scrub_tick(self):
            """Advance one frame in scrub direction, repeat while held."""
            if not self._scrub_active:
                return
            self.playing = False
            self.btn_play.configure(text="▶")
            self.frame_idx = max(0, min(self.total_frames - 1,
                                        self.frame_idx + self._scrub_direction))
            self._render_frame(self.frame_idx)
            self.seek_var.set(self.frame_idx)
            # Repeat at ~10fps for scrubbing (fast enough to see, slow enough to control)
            self.root.after(100, self._scrub_tick)

        # ── Fullscreen ──

        def _fullscreen_source(self, event=None):
            """Open the source frame in a fullscreen window."""
            self._open_fullscreen('source')

        def _fullscreen_preview(self, event=None):
            """Open the preview frame in a fullscreen window."""
            self._open_fullscreen('preview')

        def _open_fullscreen(self, which):
            """Create a fullscreen window showing the source or preview frame."""
            if not self.cap:
                return

            win = tk.Toplevel(self.root)
            win.attributes('-fullscreen', True)
            win.configure(bg='black')
            win.title(f"ClipAI — {which.title()} (ESC to exit)")

            canvas = tk.Canvas(win, bg='black', highlightthickness=0)
            canvas.pack(fill='both', expand=True)

            # Close on Escape or click
            win.bind('<Escape>', lambda e: win.destroy())
            win.bind('<Button-1>', lambda e: win.destroy())

            # Render current frame at full resolution
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.frame_idx)
            ret, frame = self.cap.read()
            if not ret:
                win.destroy()
                return

            time_ms = self.frame_idx / self.fps * 1000

            if which == 'preview':
                # Show the cropped 9:16 (or whatever aspect) frame
                if self.engine and self.engine.plan and self.engine.plan.keyframes:
                    crop_w = self.engine.plan.crop_w
                    crop_h = self.engine.plan.crop_h
                    crop_y = self.engine.plan.crop_y
                    max_x = self.engine.plan.max_x
                    crop_x = clamp_x(interpolate_x(self.engine.plan.keyframes, time_ms), max_x)
                else:
                    crop_w = round(self.src_h * 9 / 16)
                    crop_h = self.src_h
                    crop_y = 0
                    max_x = self.src_w - crop_w
                    crop_x = max_x // 2

                safe_x = max(0, min(crop_x, self.src_w - crop_w))
                frame = frame[crop_y:crop_y + crop_h, safe_x:safe_x + crop_w]

            # Scale to fit screen
            screen_w = win.winfo_screenwidth()
            screen_h = win.winfo_screenheight()
            fh, fw = frame.shape[:2]
            scale = min(screen_w / fw, screen_h / fh)
            new_w, new_h = int(fw * scale), int(fh * scale)
            resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)
            photo = ImageTk.PhotoImage(img)

            # Center on screen
            x_offset = (screen_w - new_w) // 2
            y_offset = (screen_h - new_h) // 2
            canvas.create_image(x_offset, y_offset, anchor='nw', image=photo)
            canvas._photo = photo  # prevent GC

        # ── Audio playback via ffplay ──

        def _start_audio(self, start_sec: float):
            """Start playing audio from the given position."""
            self._stop_audio()
            if not self._video_path:
                return

            volume = self._volume_var.get()
            if volume <= 0:
                return

            try:
                vol_filter = f"volume={volume / 100.0:.2f}"
                cmd = [
                    'ffplay', '-nodisp', '-autoexit',
                    '-ss', f'{start_sec:.3f}',
                    '-i', self._video_path,
                    '-af', vol_filter,
                    '-loglevel', 'quiet',
                ]
                self._ffplay_proc = subprocess.Popen(
                    cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except FileNotFoundError:
                self._ffplay_proc = None

        def _stop_audio(self):
            """Stop the ffplay audio process."""
            if self._ffplay_proc:
                try:
                    self._ffplay_proc.kill()
                except Exception:
                    pass
                try:
                    self._ffplay_proc.wait(timeout=2)
                except Exception:
                    pass
                self._ffplay_proc = None

                if sys.platform == 'win32':
                    try:
                        subprocess.run(['taskkill', '/f', '/im', 'ffplay.exe'],
                                       capture_output=True, timeout=3)
                    except Exception:
                        pass

        def _on_volume_change(self, val):
            """Volume changed — DON'T restart ffplay (causes desync).
            Just store the value. It will be used on next play/seek."""
            # Only restart if currently playing AND user released the slider
            # (we'll restart on the next seek or play toggle)
            pass

        def _prev_kf(self):
            if not self.engine or not self.engine.plan:
                return
            t = self.frame_idx / self.fps * 1000
            for kf in reversed(self.engine.plan.keyframes):
                if kf['time_ms'] < t - 50:
                    self._goto(int(kf['time_ms'] / 1000 * self.fps))
                    return

        def _next_kf(self):
            if not self.engine or not self.engine.plan:
                return
            t = self.frame_idx / self.fps * 1000
            for kf in self.engine.plan.keyframes:
                if kf['time_ms'] > t + 50:
                    self._goto(int(kf['time_ms'] / 1000 * self.fps))
                    return

        # ── Rendering ──

        def _render_frame(self, idx):
            if not self.cap:
                return
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = self.cap.read()
            if not ret:
                return

            time_ms = idx / self.fps * 1000
            # Get crop dimensions from plan or compute from aspect ratio
            if self.engine and self.engine.plan and self.engine.plan.keyframes:
                crop_w = self.engine.plan.crop_w
                crop_h = self.engine.plan.crop_h
                crop_y = self.engine.plan.crop_y
                max_x = self.engine.plan.max_x
                crop_x = clamp_x(
                    interpolate_x(self.engine.plan.keyframes, time_ms), max_x)

                # Live face correction: if perception data shows a face near this time
                # but the crop doesn't center on it, override
                if self.engine.perception:
                    perc = self.engine.perception
                    # Check faces within 200ms of current time
                    best_face = None
                    best_score = -1
                    speech_now = perc.speech_active.get(int(time_ms), False)
                    if not speech_now:
                        for dt2 in [-100, 100, -200, 200]:
                            if perc.speech_active.get(int(time_ms) + dt2, False):
                                speech_now = True
                                break

                    for dt in [0, -100, 100, -200, 200]:
                        faces = perc.face_timeline.get(int(time_ms) + dt, [])
                        for f in faces:
                            if speech_now:
                                # Hybrid (Option B): mouth-first, motion as tiebreaker
                                score = (f.get('mouth_motion', 0) * 15.0 +
                                         f.get('motion', 0) * 2.0 +
                                         f.get('area', 0) * 0.0001)
                            else:
                                score = (f.get('saliency', 0) +
                                         f.get('mouth_motion', 0) * 2 +
                                         f.get('area', 0) * 0.0001)
                            if score > best_score:
                                best_score = score
                                best_face = f

                    if best_face:
                        face_cx = best_face['cx']
                        # Check if face is in the center half of the crop
                        center_l = crop_x + crop_w // 4
                        center_r = crop_x + (3 * crop_w) // 4
                        if not (center_l <= face_cx <= center_r):
                            # Face not centered — override crop position
                            crop_x = clamp_x(face_cx - crop_w // 2, max_x)
            else:
                # Before analysis: compute from selected aspect ratio
                ar = self._aspect_var.get()
                ar_parts = ar.split(':')
                ar_w, ar_h = int(ar_parts[0]), int(ar_parts[1])
                if ar_h > ar_w:
                    crop_h = self.src_h
                    crop_w = round(self.src_h * ar_w / ar_h)
                elif ar_h < ar_w:
                    crop_w = self.src_w
                    crop_h = round(self.src_w * ar_h / ar_w)
                else:
                    crop_h = self.src_h
                    crop_w = self.src_h
                crop_w = min(crop_w, self.src_w)
                crop_h = min(crop_h, self.src_h)
                crop_y = (self.src_h - crop_h) // 2
                max_x = max(0, self.src_w - crop_w)
                crop_x = max_x // 2  # center before analysis

            # ── Source canvas ──
            dw, dh = 720, 405
            scale = dw / self.src_w
            disp = cv2.resize(frame, (dw, dh))

            # Dim outside crop
            dx = int(crop_x * scale)
            dcw = int(crop_w * scale)
            overlay = disp.copy()
            overlay[:, :max(0, dx)] = (overlay[:, :max(0, dx)] * 0.25).astype(np.uint8)
            right_edge = min(dw, dx + dcw)
            overlay[:, right_edge:] = (overlay[:, right_edge:] * 0.25).astype(np.uint8)

            # Crop border
            cv2.rectangle(overlay, (dx, 0), (dx + dcw - 1, dh - 1), (216, 90, 48), 2)
            # Center marker
            cv2.line(overlay, (dx + dcw//2, 0), (dx + dcw//2, 8), (216, 90, 48), 1)
            cv2.line(overlay, (dx + dcw//2, dh-8), (dx + dcw//2, dh), (216, 90, 48), 1)

            # Face boxes from perception
            if self.engine and self.engine.perception:
                # Step 1: try to find the nearest sample (any sample, even empty)
                # within 1 second. This is the "exact" match for the current frame.
                best_t = None
                best_d = float('inf')
                # Step 2: separately track the nearest sample that ACTUALLY HAS
                # faces, within a wider 2-second window. This is the fallback
                # so the GUI doesn't show "Faces: 0" just because we landed on
                # a single bad sample (e.g. a scene-cut frame the temporal
                # filter rejected).
                best_t_with_faces = None
                best_d_with_faces = float('inf')
                for t, fs in self.engine.perception.face_timeline.items():
                    d = abs(t - time_ms)
                    if d < best_d:
                        best_d = d
                        best_t = t
                    if fs and d < best_d_with_faces:
                        best_d_with_faces = d
                        best_t_with_faces = t

                exact_faces = []
                if best_t is not None and best_d < 1000:
                    exact_faces = self.engine.perception.face_timeline[best_t]

                # If the exact sample has faces, use those. Otherwise fall back
                # to the nearest non-empty sample within 2s and label the
                # boxes as "interp" so the user knows they're not from this
                # exact frame.
                display_faces = exact_faces
                interpolated = False
                if not display_faces and best_t_with_faces is not None and best_d_with_faces < 2000:
                    display_faces = self.engine.perception.face_timeline[best_t_with_faces]
                    interpolated = True

                for f in display_faces:
                    fx = int(f['x'] * scale)
                    fy = int(f['y'] * scale)
                    fw = int(f['w'] * scale)
                    fh = int(f['h'] * scale)
                    # Dimmer green (29, 158, 117) for exact, even dimmer
                    # (60, 130, 100) for interpolated so the user can tell
                    color = (60, 130, 100) if interpolated else (29, 158, 117)
                    cv2.rectangle(overlay, (fx, fy), (fx+fw, fy+fh), color, 2)

                # ── Draw YOLO-World subject boxes (cyan) ──
                # Shows detected subjects that aren't faces: anime characters,
                # robots, helmeted figures, vehicles, etc.
                display_subjects = []
                if hasattr(self.engine, 'perception') and self.engine.perception:
                    person_tl = self.engine.perception.person_timeline
                    if person_tl:
                        # Find the nearest person_timeline entry within 2 seconds
                        # (timestamps may not align with face_timeline)
                        best_pt = None
                        best_pt_dist = 999999
                        target_ms = int(time_ms)
                        for pt_key in person_tl:
                            d = abs(pt_key - target_ms)
                            if d < best_pt_dist and d < 2000:
                                best_pt_dist = d
                                best_pt = pt_key
                        if best_pt is not None:
                            display_subjects = person_tl[best_pt]

                for s in display_subjects:
                    sx = int(s['x'] * scale)
                    sy = int(s['y'] * scale)
                    sw = int(s['w'] * scale)
                    sh = int(s['h'] * scale)
                    # Cyan color for subjects (different from green faces)
                    cv2.rectangle(overlay, (sx, sy), (sx+sw, sy+sh), (255, 200, 0), 2)

                # Always update the label, even when no faces — otherwise stale.
                subj_count = len(display_subjects)
                face_count = len(display_faces)

                # Update faces label
                if face_count > 0:
                    if interpolated:
                        self.lbl_nfaces.configure(
                            text=f"Faces: {face_count} (~{best_d_with_faces}ms)")
                    else:
                        self.lbl_nfaces.configure(text=f"Faces: {face_count}")
                else:
                    self.lbl_nfaces.configure(text="Faces: 0")

                # Update subjects label (YOLO-World detections)
                if subj_count > 0:
                    self.lbl_subjects.configure(text=f"Subjects: {subj_count}")
                else:
                    self.lbl_subjects.configure(text="Subjects: 0")

            rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)
            self._photos['src'] = ImageTk.PhotoImage(img)
            self.c_src.delete('all')
            self.c_src.create_image(0, 0, anchor='nw', image=self._photos['src'])

            # ── Preview canvas ──
            safe_x = max(0, min(crop_x, self.src_w - crop_w))
            cropped = frame[crop_y:crop_y + crop_h, safe_x:safe_x + crop_w]
            pw, ph = 240, 427
            prev = cv2.resize(cropped, (pw, ph))
            prev_rgb = cv2.cvtColor(prev, cv2.COLOR_BGR2RGB)
            img_p = Image.fromarray(prev_rgb)
            self._photos['prev'] = ImageTk.PhotoImage(img_p)
            self.c_prev.delete('all')
            self.c_prev.create_image(0, 0, anchor='nw', image=self._photos['prev'])

            # ── Labels ──
            ts = time_ms / 1000
            total_s = self.total_frames / self.fps
            self.lbl_time.configure(
                text=f"{int(ts//60):02d}:{ts%60:06.3f} / "
                     f"{int(total_s//60):02d}:{total_s%60:06.3f}")
            self.lbl_cropx.configure(text=f"Crop X: {crop_x} / {max_x}")

            # Current strategy
            if self.engine and self.engine.plan:
                strat = "—"
                for s in self.engine.plan.strategy_log:
                    tr = s['time_range']
                    if tr[0] <= time_ms < tr[1]:
                        strat = s['strategy']
                        break
                self.lbl_strat.configure(text=f"Strategy: {strat}")

        # ── Timeline ──

        def _draw_timeline(self):
            self.c_tl.delete('all')
            if not self.engine or not self.engine.plan:
                return
            self.root.update_idletasks()
            w = self.c_tl.winfo_width()
            if w < 20:
                w = 1200
            plan = self.engine.plan
            dur = max(1, plan.duration_ms)

            colors = {
                'S1_single_focus': '#378ADD',
                'S2_speaker_switch': '#1D9E75',
                'S3_dynamic_pan': '#D85A30',
                'S5_center': '#666',
            }

            # Strategy bands
            for s in plan.strategy_log:
                x1 = int(s['time_range'][0] / dur * w)
                x2 = int(s['time_range'][1] / dur * w)
                c = colors.get(s['strategy'], '#555')
                self.c_tl.create_rectangle(x1, 0, x2, 16, fill=c, outline='')
                if x2 - x1 > 50:
                    self.c_tl.create_text((x1+x2)//2, 8, text=s['strategy'][:2],
                                          fill='#fff', font=('Segoe UI', 7))

            # Keyframe dots
            for kf in plan.keyframes:
                x = int(kf['time_ms'] / dur * w)
                c = '#ff6633' if kf['transition'] == 'cut' else '#33cc88'
                self.c_tl.create_oval(x-3, 20, x+3, 26, fill=c, outline='#111')

            # X-position curve
            if plan.keyframes and plan.max_x > 0:
                pts = []
                for pct in range(0, 101, 2):
                    t = pct / 100 * dur
                    xv = interpolate_x(plan.keyframes, t)
                    px = int(pct / 100 * w)
                    py = 42 - int(xv / plan.max_x * 12)
                    pts.extend([px, py])
                if len(pts) >= 4:
                    self.c_tl.create_line(*pts, fill='#d85a30', width=1, smooth=True)

            # Legend
            lx = 4
            for label, c in [('S1 focus', '#378ADD'), ('S2 switch', '#1D9E75'),
                              ('S3 pan', '#D85A30'), ('S5 center', '#666')]:
                self.c_tl.create_rectangle(lx, 30, lx+8, 38, fill=c, outline='')
                self.c_tl.create_text(lx+12, 34, text=label, fill='#aaa',
                                       font=('Segoe UI', 7), anchor='w')
                lx += 70

        def _status(self, t):
            self.lbl_status.configure(text=t)

        def _fmt_duration(self, seconds: float) -> str:
            """Format seconds into human-readable duration."""
            if seconds < 0:
                return "0s"
            if seconds < 60:
                return f"{seconds:.1f}s"
            m = int(seconds // 60)
            s = seconds % 60
            if m < 60:
                return f"{m}m {s:.0f}s"
            h = m // 60
            m = m % 60
            return f"{h}h {m}m {s:.0f}s"

        # ── SRT Export + Translation ──

        def _write_srt(self, segments, path):
            """Write segments to SRT file with Netflix or TikTok subtitle formatting.
            Chunks segments into display-ready blocks using word-level
            timestamps and the selected subtitle style."""
            style = self._sub_style_var.get() if hasattr(self, '_sub_style_var') else 'netflix'
            subtitle_blocks = chunk_segments_to_subtitles(segments, style=style)

            with open(path, 'w', encoding='utf-8') as f:
                for i, sub in enumerate(subtitle_blocks, 1):
                    start = self._srt_timestamp(sub['start_sec'])
                    end = self._srt_timestamp(sub['end_sec'])
                    f.write(f"{i}\n{start} --> {end}\n{sub['text']}\n\n")

        def _save_transcript_as(self, fmt='srt'):
            """Save transcript as SRT or TXT. fmt = 'srt' or 'txt'."""
            if not self.engine or not self.engine.perception:
                messagebox.showinfo("Transcript",
                    "Click Analyze first to generate the transcript.")
                return
            segments = self.engine.perception.transcript_segments
            if not segments:
                try:
                    from faster_whisper import WhisperModel
                    whisper_ok = True
                except ImportError:
                    whisper_ok = False

                if not whisper_ok:
                    messagebox.showinfo("Transcript",
                        "Transcription requires faster-whisper.\n\n"
                        "Install it by running:\n"
                        "  pip install faster-whisper\n\n"
                        "Then click Analyze again — the transcript will be\n"
                        "generated automatically along with the reframe.")
                else:
                    messagebox.showinfo("Transcript",
                        "No speech was detected in this video.\n\n"
                        "The transcript is empty — the video may be\n"
                        "silent or contain only music/sound effects.")
                return

            # Pick between source and translated
            src_lang = self.engine.perception.detected_language or self._src_lang_var.get()
            has_translated = hasattr(self, '_translated_segments') and self._translated_segments
            tgt_lang = self._tgt_lang_var.get() if has_translated else None

            if has_translated:
                choice = messagebox.askyesnocancel("Save Transcript",
                    f"Source: {src_lang} ({len(segments)} segments)\n"
                    f"Translated: {tgt_lang} ({len(self._translated_segments)} segments)\n\n"
                    f"Save translated ({tgt_lang})?\n\n"
                    f"Yes = translated, No = source, Cancel = cancel")
                if choice is None:
                    return
                save_segments = self._translated_segments if choice else segments
                save_lang = tgt_lang if choice else src_lang
            else:
                save_segments = segments
                save_lang = src_lang

            base = os.path.splitext(os.path.basename(self._video_path))[0] if self._video_path else "transcript"

            if fmt == 'srt':
                path = filedialog.asksaveasfilename(
                    initialfile=f"{base}.{save_lang}.srt",
                    defaultextension=".srt",
                    filetypes=[("SRT subtitles", "*.srt")])
                if path:
                    self._write_srt(save_segments, path)
                    self._status(f"Saved SRT: {os.path.basename(path)} ({len(save_segments)} segments)")
            else:
                path = filedialog.asksaveasfilename(
                    initialfile=f"{base}.{save_lang}.txt",
                    defaultextension=".txt",
                    filetypes=[("Text file", "*.txt")])
                if path:
                    self._write_txt(save_segments, path)
                    self._status(f"Saved TXT: {os.path.basename(path)} ({len(save_segments)} segments)")

        def _write_txt(self, segments, path):
            """Write segments as properly-segmented plain text with timestamps.
            Uses the same Netflix/TikTok chunker as SRT for consistent output."""
            style = self._sub_style_var.get() if hasattr(self, '_sub_style_var') else 'netflix'
            subtitle_blocks = chunk_segments_to_subtitles(segments, style=style)

            with open(path, 'w', encoding='utf-8') as f:
                for seg in subtitle_blocks:
                    m1, s1 = divmod(seg['start_sec'], 60)
                    m2, s2 = divmod(seg['end_sec'], 60)
                    # Replace newlines with spaces for single-line TXT format
                    text = seg['text'].replace('\n', ' ')
                    f.write(f"[{int(m1):02d}:{s1:05.2f} - {int(m2):02d}:{s2:05.2f}]  {text}\n")

        def _srt_timestamp(self, seconds: float) -> str:
            """Convert seconds to SRT timestamp format HH:MM:SS,mmm"""
            h = int(seconds // 3600)
            m = int((seconds % 3600) // 60)
            s = int(seconds % 60)
            ms = int((seconds % 1) * 1000)
            return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

        def _run_translate(self):
            """Translate transcript segments."""
            if not self.engine or not self.engine.perception:
                messagebox.showinfo("Translate",
                    "Click Analyze first to generate the transcript.")
                return
            segments = self.engine.perception.transcript_segments
            if not segments:
                messagebox.showinfo("Translate",
                    "No transcript to translate.\n\n"
                    "Make sure faster-whisper is installed:\n"
                    "  pip install faster-whisper\n\n"
                    "Then click Analyze to transcribe the video first.")
                return

            tgt = self._tgt_lang_var.get()
            if tgt == 'none':
                messagebox.showinfo("Translate",
                    "Select a target language in the toolbar.")
                return

            src = self.engine.perception.detected_language or self._src_lang_var.get()
            if src == 'auto':
                src = 'en'  # default source if auto-detect didn't run

            self.btn_translate.configure(state='disabled')
            self._status(f"Translating {src} → {tgt}...")

            def work():
                translated = self._translate_segments(segments, src, tgt)
                self.root.after(0, self._on_translate_done, translated, src, tgt)

            threading.Thread(target=work, daemon=True).start()

        def _translate_segments(self, segments, src_lang, tgt_lang) -> List[dict]:
            """Translate segments using the best available engine.

            Priority chain:
              0. Whisper native translate (direct audio→English, single-step)
                 BEST for CJK→en — avoids the double-error problem entirely.

              1. Ollama (local LLM) — best text-to-text quality, offline
              2. deep_translator (Google Translate) — good quality, needs internet
              3. argostranslate — offline fallback for European pairs

            All results get glossary post-processing for proper noun corrections.
            """
            log = get_logger() if self.engine else None

            _CJK_LANGS = {'ja', 'ko', 'zh', 'ar', 'hi', 'th', 'vi', 'id'}
            is_cjk = src_lang in _CJK_LANGS or tgt_lang in _CJK_LANGS
            batch_size = 6 if is_cjk else 4

            _LANG_NAMES = {
                'ja': 'Japanese', 'en': 'English', 'es': 'Spanish', 'fr': 'French',
                'de': 'German', 'it': 'Italian', 'pt': 'Portuguese', 'ko': 'Korean',
                'zh': 'Chinese', 'ar': 'Arabic', 'hi': 'Hindi', 'ru': 'Russian',
                'nl': 'Dutch', 'tr': 'Turkish', 'pl': 'Polish', 'sv': 'Swedish',
                'th': 'Thai', 'vi': 'Vietnamese', 'id': 'Indonesian',
            }
            src_name = _LANG_NAMES.get(src_lang, src_lang)
            tgt_name = _LANG_NAMES.get(tgt_lang, tgt_lang)

            # ── Glossary post-processing ──
            def _apply_glossary(translated_segs):
                """Fix common proper noun mistranslations.
                Loads user glossary from glossary.json, merges with built-in fixes."""
                _BUILTIN = {
                    'good at sex': 'Zechs, sir',
                    'Good at sex': 'Zechs, sir',
                    'sex, Tokui': 'Zechs, sir',
                    'Sechs, Tokui': 'Zechs, sir',
                    'undanium': 'Gundanium',
                    'Billsuit': 'mobile suit',
                    'bill suit': 'mobile suit',
                    'building suit': 'mobile suit',
                    'Cuttle': 'Quatre',
                }
                user_fixes = {}
                gpath = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     'glossary.json')
                if os.path.exists(gpath):
                    try:
                        import json as _j
                        with open(gpath, 'r', encoding='utf-8') as f:
                            user_fixes = _j.load(f)
                        if log:
                            log.log_stage('TRANSLATE',
                                f'Loaded {len(user_fixes)} glossary entries')
                    except Exception:
                        pass
                all_fixes = {**_BUILTIN, **user_fixes}
                for seg in translated_segs:
                    for wrong, right in all_fixes.items():
                        if wrong in seg['text']:
                            seg['text'] = seg['text'].replace(wrong, right)
                return translated_segs

            # ════════════════════════════════════════════════════════════════
            #  TIER 0: Whisper native translate (audio→English directly)
            # ════════════════════════════════════════════════════════════════
            if tgt_lang == 'en' and src_lang in _CJK_LANGS:
                video_path = self._video_path if hasattr(self, '_video_path') else None
                audio_intel = getattr(self, '_audio_intel_ref', None)

                if audio_intel and audio_intel.engine and video_path and os.path.exists(video_path):
                    try:
                        translated = audio_intel.whisper_translate(
                            video_path, source_lang=src_lang)
                        if translated:
                            translated = _apply_glossary(translated)
                            if log:
                                log.log_stage('TRANSLATE',
                                    f'Whisper native translate: {len(translated)} segments '
                                    f'({src_lang}→en, direct audio-to-English)')
                            return translated
                    except Exception as e:
                        if log:
                            log.log_stage('TRANSLATE',
                                f'Whisper native translate failed: {e}. '
                                f'Falling back to text-based translation.')

            # ── Crunchyroll-style anime subtitle translation prompt ──
            # Based on professional anime localization conventions:
            #   - Character voice consistency over literal fidelity
            #   - Preserve honorifics (-san, -chan, -kun, -sama, -senpai)
            #   - Natural English that captures emotional tone
            #   - Handle anime speech patterns and cultural references
            _ANIME_JA_EN_PROMPT = (
                "You are a professional anime subtitle translator producing "
                "Crunchyroll-quality English subtitles from Japanese audio. "
                "Follow these localization conventions exactly:\n\n"
                "HONORIFICS & NAMES:\n"
                "- PRESERVE Japanese honorifics: -san, -chan, -kun, -sama, -senpai, "
                "-sensei, -dono, -tan. Write them hyphenated after the name "
                "(e.g., 'Tanaka-san', 'Anya-chan').\n"
                "- Use Japanese name order (family name first) unless the show "
                "is set in a Western context.\n"
                "- Keep character catchphrases and verbal tics recognizable.\n\n"
                "CHARACTER VOICE:\n"
                "- Match each character's speech register in English. "
                "Rough/masculine speech (ore, temee, kisama) → casual/tough English. "
                "Polite speech (watashi, desu/masu) → standard English. "
                "Cute/childish speech (boku for girls, atashi) → softer English.\n"
                "- Preserve emotional intensity: yelling, whispers, stutters, "
                "trailing off (…).\n\n"
                "TRANSLATION RULES:\n"
                "- Translate MEANING, not word-for-word. Restructure Japanese "
                "SOV to English SVO naturally.\n"
                "- Infer omitted subjects from the surrounding lines. Japanese "
                "drops subjects constantly — use context to determine who is "
                "speaking and who is being discussed.\n"
                "- Common expressions: translate to natural English equivalents:\n"
                "  よろしくお願いします → 'Nice to meet you' / 'I'm counting on you' (context)\n"
                "  お疲れ様でした → 'Good work' / 'Thanks for your hard work'\n"
                "  いただきます → 'Let's eat' / 'Thanks for the food'\n"
                "  ごちそうさまでした → 'Thanks for the meal'\n"
                "  頑張って → 'Good luck' / 'Do your best' / 'Hang in there'\n"
                "  しょうがない → 'It can't be helped' / 'Nothing we can do'\n"
                "  なるほど → 'I see' / 'Makes sense'\n"
                "  やばい → 'No way' / 'This is bad' / 'Awesome' (context)\n\n"
                "FORMAT:\n"
                "- Keep each subtitle under 42 characters per line.\n"
                "- Output ONLY the translated text. No notes, no explanations, "
                "no romanization.\n"
                "- Each numbered line = one subtitle. Output the SAME number of "
                "lines with the same numbering.\n"
                "- If a line is just sounds/reactions (え？ うん はい), translate "
                "naturally: 'Huh?' 'Yeah' 'Right'."
            )

            # ════════════════════════════════════════════════════════════════
            #  TIER 1: Ollama (local LLM — best quality, offline)
            # ════════════════════════════════════════════════════════════════

            def _check_ollama() -> Optional[str]:
                """Check if Ollama is running and find the best translation model.
                Returns model name or None."""
                import urllib.request
                import json as _json

                try:
                    req = urllib.request.Request('http://localhost:11434/api/tags',
                                                 method='GET')
                    req.add_header('Content-Type', 'application/json')
                    with urllib.request.urlopen(req, timeout=3) as resp:
                        data = _json.loads(resp.read().decode())
                except Exception:
                    return None  # Ollama not running

                # Extract installed model names
                installed = set()
                for model in data.get('models', []):
                    name = model.get('name', '').lower()
                    # Normalize: "translategemma:latest" → "translategemma"
                    base = name.split(':')[0]
                    installed.add(base)
                    installed.add(name)  # Keep full name too

                # Priority order: best translation models first
                _MODEL_PRIORITY = [
                    'translategemma',
                    '7shi/gemma-2-jpn-translate',
                    'gemma3',
                    'gemma3:4b',
                    'gemma2',
                    'qwen2.5',
                    'qwen2.5:7b',
                    'aya',
                    'aya:8b',
                    'llama3.1',
                    'mistral',
                ]

                for model in _MODEL_PRIORITY:
                    if model in installed:
                        return model

                # Try any model with "translate" or "gemma" in the name
                for name in installed:
                    if 'translate' in name or 'gemma' in name:
                        return name

                # Last resort: use whatever's installed
                if installed:
                    return next(iter(installed))

                return None

            def _ollama_translate(segs, model_name) -> List[dict]:
                """Translate segments via Ollama with context-aware batching."""
                import urllib.request
                import json as _json

                results = []

                # Build the system prompt based on the language pair
                if src_lang == 'ja' and tgt_lang == 'en':
                    system_prompt = _ANIME_JA_EN_PROMPT
                else:
                    system_prompt = (
                        f"You are a professional subtitle translator from {src_name} to {tgt_name}. "
                        f"Translate the following subtitle lines into natural, fluent {tgt_name}. "
                        "Rules:\n"
                        "- Translate meaning, not word-for-word.\n"
                        "- Keep translations concise for subtitle display (under 42 chars/line).\n"
                        "- Preserve tone, personality, and emotional register.\n"
                        "- Output ONLY the translation, no explanations.\n"
                        "- Each numbered line corresponds to one subtitle. "
                        "Output the same number of lines with the same numbering."
                    )

                for batch_start in range(0, len(segs), batch_size):
                    batch = segs[batch_start:batch_start + batch_size]

                    # Number each line so the model preserves segment boundaries
                    numbered_lines = []
                    for i, s in enumerate(batch, 1):
                        numbered_lines.append(f"{i}. {s['text']}")
                    user_text = '\n'.join(numbered_lines)

                    try:
                        payload = _json.dumps({
                            'model': model_name,
                            'messages': [
                                {'role': 'system', 'content': system_prompt},
                                {'role': 'user', 'content': user_text},
                            ],
                            'stream': False,
                            'options': {'temperature': 0.3},
                        }).encode()

                        req = urllib.request.Request(
                            'http://localhost:11434/api/chat',
                            data=payload, method='POST')
                        req.add_header('Content-Type', 'application/json')

                        with urllib.request.urlopen(req, timeout=120) as resp:
                            data = _json.loads(resp.read().decode())

                        reply = data.get('message', {}).get('content', '').strip()

                        # Parse numbered lines from the response
                        import re
                        translated_lines = []
                        for line in reply.split('\n'):
                            line = line.strip()
                            if not line:
                                continue
                            # Strip numbering: "1. translated text" → "translated text"
                            m = re.match(r'^\d+[\.\)]\s*(.+)', line)
                            if m:
                                translated_lines.append(m.group(1).strip())
                            elif translated_lines or not line[0:1].isdigit():
                                # Non-numbered line — could be continuation
                                translated_lines.append(line)

                        # Align translated lines to batch segments
                        if len(translated_lines) == len(batch):
                            for s, t in zip(batch, translated_lines):
                                results.append({
                                    'start_sec': s['start_sec'],
                                    'end_sec': s['end_sec'],
                                    'text': t,
                                })
                        else:
                            # Mismatch — split evenly or fall back
                            # Join all and split by batch count
                            full_text = ' '.join(translated_lines) if translated_lines else reply
                            if len(batch) == 1:
                                results.append({
                                    'start_sec': batch[0]['start_sec'],
                                    'end_sec': batch[0]['end_sec'],
                                    'text': full_text,
                                })
                            else:
                                # Best effort: assign proportionally by source length
                                total_src_len = sum(len(s['text']) for s in batch) or 1
                                words = full_text.split()
                                pos = 0
                                for s in batch:
                                    proportion = len(s['text']) / total_src_len
                                    n_words = max(1, int(len(words) * proportion))
                                    chunk = ' '.join(words[pos:pos + n_words])
                                    pos += n_words
                                    results.append({
                                        'start_sec': s['start_sec'],
                                        'end_sec': s['end_sec'],
                                        'text': chunk or s['text'],
                                    })

                    except Exception as e:
                        # On batch failure, try individual segments
                        for s in batch:
                            try:
                                single_payload = _json.dumps({
                                    'model': model_name,
                                    'messages': [
                                        {'role': 'system', 'content': system_prompt},
                                        {'role': 'user', 'content': s['text']},
                                    ],
                                    'stream': False,
                                    'options': {'temperature': 0.3},
                                }).encode()
                                req = urllib.request.Request(
                                    'http://localhost:11434/api/chat',
                                    data=single_payload, method='POST')
                                req.add_header('Content-Type', 'application/json')
                                with urllib.request.urlopen(req, timeout=60) as resp:
                                    data = _json.loads(resp.read().decode())
                                t = data.get('message', {}).get('content', '').strip()
                                results.append({
                                    'start_sec': s['start_sec'],
                                    'end_sec': s['end_sec'],
                                    'text': t or s['text'],
                                })
                            except Exception:
                                results.append({
                                    'start_sec': s['start_sec'],
                                    'end_sec': s['end_sec'],
                                    'text': s['text'],
                                })

                return results

            # ── Try Ollama first (best quality, offline) ──
            ollama_model = _check_ollama()
            if ollama_model:
                try:
                    if log:
                        log.log_stage('TRANSLATE',
                            f'Ollama detected: using {ollama_model} for '
                            f'{src_lang}→{tgt_lang} (offline, context-batched)')
                    translated = _ollama_translate(segments, ollama_model)
                    if translated:
                        if log:
                            log.log_stage('TRANSLATE',
                                f'Ollama ({ollama_model}): {len(translated)} segments '
                                f'translated {src_lang}→{tgt_lang}')
                        return _apply_glossary(translated)
                except Exception as e:
                    if log:
                        log.log_stage('TRANSLATE',
                            f'Ollama translation failed: {e}. Falling back.')
            else:
                if log:
                    log.log_stage('TRANSLATE',
                        'Ollama not running or no models installed. '
                        'For best offline ja→en: ollama pull translategemma')

            # ════════════════════════════════════════════════════════════════
            #  TIER 2: Google Translate (via deep_translator)
            # ════════════════════════════════════════════════════════════════

            def _batch_translate_google(segs):
                """Translate segments in context-aware batches via Google Translate."""
                from deep_translator import GoogleTranslator
                translator = GoogleTranslator(source=src_lang, target=tgt_lang)
                results = []

                for batch_start in range(0, len(segs), batch_size):
                    batch = segs[batch_start:batch_start + batch_size]
                    separator = ' ||| '
                    combined = separator.join(s['text'] for s in batch)

                    try:
                        translated_combined = translator.translate(combined)
                        if not translated_combined:
                            for s in batch:
                                t = translator.translate(s['text'])
                                results.append({
                                    'start_sec': s['start_sec'],
                                    'end_sec': s['end_sec'],
                                    'text': t or s['text'],
                                })
                            continue

                        parts = [p.strip() for p in translated_combined.split('|||')]
                        if len(parts) == len(batch):
                            for s, translated_text in zip(batch, parts):
                                results.append({
                                    'start_sec': s['start_sec'],
                                    'end_sec': s['end_sec'],
                                    'text': translated_text,
                                })
                        else:
                            for s in batch:
                                t = translator.translate(s['text'])
                                results.append({
                                    'start_sec': s['start_sec'],
                                    'end_sec': s['end_sec'],
                                    'text': t or s['text'],
                                })
                    except Exception:
                        for s in batch:
                            try:
                                t = translator.translate(s['text'])
                                results.append({
                                    'start_sec': s['start_sec'],
                                    'end_sec': s['end_sec'],
                                    'text': t or s['text'],
                                })
                            except Exception:
                                results.append({
                                    'start_sec': s['start_sec'],
                                    'end_sec': s['end_sec'],
                                    'text': s['text'],
                                })
                return results

            if is_cjk:
                try:
                    translated = _batch_translate_google(segments)
                    if log:
                        log.log_stage('TRANSLATE',
                            f'Google Translate ({src_lang}→{tgt_lang}): '
                            f'{len(translated)} segments')
                    return _apply_glossary(translated)
                except ImportError:
                    if log:
                        log.log_stage('TRANSLATE',
                            'deep_translator not installed. '
                            'pip install deep-translator')
                except Exception as e:
                    if log:
                        log.log_stage('TRANSLATE',
                            f'Google Translate failed: {e}')

            # ════════════════════════════════════════════════════════════════
            #  TIER 3: argostranslate (offline, European pairs)
            # ════════════════════════════════════════════════════════════════

            def _batch_translate_argos(segs):
                """Translate segments using argostranslate with context batching."""
                import argostranslate.package
                import argostranslate.translate

                argostranslate.package.update_package_index()
                available = argostranslate.package.get_available_packages()
                pkg = next((p for p in available
                            if p.from_code == src_lang and p.to_code == tgt_lang), None)
                if pkg:
                    argostranslate.package.install_from_path(pkg.download())

                results = []
                for batch_start in range(0, len(segs), batch_size):
                    batch = segs[batch_start:batch_start + batch_size]
                    combined = ' ||| '.join(s['text'] for s in batch)
                    translated_combined = argostranslate.translate.translate(
                        combined, src_lang, tgt_lang)
                    parts = [p.strip() for p in translated_combined.split('|||')]
                    if len(parts) == len(batch):
                        for s, t in zip(batch, parts):
                            results.append({
                                'start_sec': s['start_sec'],
                                'end_sec': s['end_sec'],
                                'text': t,
                            })
                    else:
                        for s in batch:
                            t = argostranslate.translate.translate(
                                s['text'], src_lang, tgt_lang)
                            results.append({
                                'start_sec': s['start_sec'],
                                'end_sec': s['end_sec'],
                                'text': t,
                            })
                return results

            try:
                translated = _batch_translate_argos(segments)
                if log:
                    log.log_stage('TRANSLATE',
                        f'argostranslate ({src_lang}→{tgt_lang}): '
                        f'{len(translated)} segments')
                return _apply_glossary(translated)
            except ImportError:
                if log:
                    log.log_stage('TRANSLATE',
                        'argostranslate not installed')
            except Exception as e:
                if log:
                    log.log_stage('TRANSLATE', f'argostranslate failed: {e}')

            # Tier 4: Google as final fallback for non-CJK
            if not is_cjk:
                try:
                    translated = _batch_translate_google(segments)
                    if log:
                        log.log_stage('TRANSLATE',
                            f'Google Translate fallback ({src_lang}→{tgt_lang}): '
                            f'{len(translated)} segments')
                    return _apply_glossary(translated)
                except Exception as e:
                    if log:
                        log.log_error('TRANSLATE', f'All engines failed: {e}')

            if log:
                log.log_stage('TRANSLATE',
                    'No translation engine available. Options:\n'
                    '  1. ollama pull translategemma  (best, offline)\n'
                    '  2. pip install deep-translator (Google, needs internet)\n'
                    '  3. pip install argostranslate  (offline, European pairs)')

            return []

        def _on_translate_done(self, translated, src, tgt):
            self.btn_translate.configure(state='normal')
            if not translated:
                self._status("Translation failed — check logs")
                messagebox.showerror("Translate",
                    "Translation failed.\n\n"
                    "Install a translation engine:\n"
                    "  pip install deep-translator  (recommended for Japanese/Chinese/Korean)\n"
                    "  pip install argostranslate   (offline, best for European pairs)")
                return

            # Store translated segments
            self._translated_segments = translated
            base = os.path.splitext(self._video_path)[0] if self._video_path else "output"

            # Auto-save translated SRT
            srt_path = f"{base}.{tgt}.srt"
            self._write_srt(translated, srt_path)

            # Auto-save translated TXT
            txt_path = f"{base}.{tgt}.txt"
            self._write_txt(translated, txt_path)

            # Update button to show translation is ready
            self.btn_srt.configure(text=f"Save SRT ({tgt})")
            self.btn_txt.configure(text=f"Save TXT ({tgt})")

            # Update audio label
            self.lbl_audio.configure(
                text=f"Audio: {src} → {tgt} ({len(translated)} segments)")

            self._status(f"Translated {src}→{tgt}: {len(translated)} segments saved")
            messagebox.showinfo("Translation Complete",
                f"Translated {len(translated)} segments ({src} → {tgt})\n\n"
                f"Saved:\n"
                f"  {os.path.basename(srt_path)}\n"
                f"  {os.path.basename(txt_path)}")

        # ── Evaluate ──

        def _run_evaluate(self):
            """Run the reframe quality evaluator and show the report."""
            if not self.engine or not self.engine.plan or not self.engine.perception:
                messagebox.showinfo("Grade", "Run Analyze first.")
                return

            self.btn_grade.configure(state='disabled')
            self._status("Evaluating reframe quality...")

            def work():
                report = self.engine.evaluate()
                # Save report JSON
                try:
                    report_path = os.path.join(
                        self.engine.log.log_dir,
                        f"grade_{self.engine.log.session_id}.json")
                    report.to_json(report_path)
                except Exception:
                    report_path = None
                self.root.after(0, self._show_report, report, report_path)

            threading.Thread(target=work, daemon=True).start()

        def _show_report(self, report, report_path):
            """Display the quality report in a popup window."""
            self.btn_grade.configure(state='normal')
            self._status(f"Grade: {report.grade} ({report.overall_score:.0f}/100)")

            win = tk.Toplevel(self.root)
            win.title(f"Reframe Quality — Grade {report.grade}")
            win.geometry("750x650")
            win.configure(bg='#1a1a1a')

            BG = '#1a1a1a'
            FG = '#e0e0e0'

            # Grade header
            grade_colors = {'A': '#22c55e', 'B': '#84cc16', 'C': '#eab308',
                            'D': '#f97316', 'F': '#ef4444'}
            gc = grade_colors.get(report.grade, '#888')

            hdr = tk.Frame(win, bg=BG)
            hdr.pack(fill='x', padx=16, pady=(12, 4))

            tk.Label(hdr, text=report.grade, bg=BG, fg=gc,
                     font=('Segoe UI', 48, 'bold')).pack(side='left')

            scores_frame = tk.Frame(hdr, bg=BG)
            scores_frame.pack(side='left', padx=20)

            tk.Label(scores_frame, text=f"Overall: {report.overall_score:.0f}/100",
                     bg=BG, fg=FG, font=('Segoe UI', 14, 'bold')).pack(anchor='w')

            metrics = [
                (f"Face coverage: {report.face_coverage_pct:.0f}%", 0.25),
                (f"Saliency focus: {report.saliency_accuracy_pct:.0f}%", 0.20),
                (f"Watchability: {report.watchability_score:.0f}/100", 0.20),
                (f"Centering: {report.centering_pct:.0f}%", 0.10),
                (f"Stability: {report.stability_score:.0f}/100", 0.10),
                (f"Cut coherence: {report.cut_coherence_score:.0f}/100", 0.10),
                (f"Edge clean: {100-report.edge_violation_pct:.0f}%", 0.05),
            ]
            for label, weight in metrics:
                tk.Label(scores_frame, text=f"  {label}  (×{weight:.0%})",
                         bg=BG, fg='#aaa', font=('Segoe UI', 10)).pack(anchor='w')

            # Stats
            stats = tk.Frame(win, bg='#222', padx=12, pady=8)
            stats.pack(fill='x', padx=16, pady=8)
            tk.Label(stats, text=(
                f"{report.total_seconds}s total  ·  "
                f"{report.seconds_with_faces}s with faces  ·  "
                f"{report.seconds_face_in_crop}s face in crop  ·  "
                f"{len(report.problems)} problems"
            ), bg='#222', fg='#ccc', font=('Segoe UI', 10)).pack()

            # Problems list
            tk.Label(win, text="Problems:", bg=BG, fg=FG,
                     font=('Segoe UI', 11, 'bold')).pack(anchor='w', padx=16, pady=(8, 2))

            prob_frame = tk.Frame(win, bg='#111')
            prob_frame.pack(fill='both', expand=True, padx=16, pady=(0, 8))

            scrollbar = tk.Scrollbar(prob_frame)
            scrollbar.pack(side='right', fill='y')

            prob_text = tk.Text(prob_frame, bg='#111', fg='#ccc',
                                font=('Consolas', 10), wrap='word',
                                yscrollcommand=scrollbar.set, state='normal')
            prob_text.pack(fill='both', expand=True)
            scrollbar.configure(command=prob_text.yview)

            prob_text.tag_configure('HIGH', foreground='#ef4444')
            prob_text.tag_configure('MED', foreground='#f97316')
            prob_text.tag_configure('LOW', foreground='#eab308')
            prob_text.tag_configure('header', foreground='#888')

            if report.problems:
                for p in report.problems:
                    t = p['time_sec']
                    ts = f"{int(t//60):02d}:{t%60:05.2f}"
                    sev = p['severity']
                    prob_text.insert('end', f"{ts}  ", 'header')
                    prob_text.insert('end', f"[{sev}] ", sev)
                    prob_text.insert('end', f"{p['message']}\n")
            else:
                prob_text.insert('end', "  No problems found! Perfect reframe.", 'header')

            prob_text.configure(state='disabled')

            # Jump-to-problem: click a timestamp to seek there
            def on_click(event):
                idx = prob_text.index(f"@{event.x},{event.y}")
                line = prob_text.get(f"{idx} linestart", f"{idx} lineend")
                # Parse MM:SS.ss
                import re
                m = re.match(r'(\d+):(\d+\.\d+)', line)
                if m:
                    sec = int(m.group(1)) * 60 + float(m.group(2))
                    frame = int(sec * self.fps)
                    self._goto(frame)

            prob_text.bind('<Double-Button-1>', on_click)

            # Bottom bar
            bot = tk.Frame(win, bg=BG)
            bot.pack(fill='x', padx=16, pady=(0, 12))

            if report_path:
                tk.Label(bot, text=f"Report saved: {os.path.basename(report_path)}",
                         bg=BG, fg='#666', font=('Segoe UI', 9)).pack(side='left')

            tk.Button(bot, text="Close", bg='#333', fg='#eee', bd=0,
                      font=('Segoe UI', 10), command=win.destroy).pack(side='right')

        def _view_logs(self):
            """Open log viewer window showing current session log + past logs."""
            if self.engine and hasattr(self.engine, 'log'):
                log_dir = self.engine.log.log_dir
            else:
                try:
                    log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
                except NameError:
                    log_dir = os.path.join(os.getcwd(), "logs")
            os.makedirs(log_dir, exist_ok=True)

            win = tk.Toplevel(self.root)
            win.title("ClipAI Reframer — Logs")
            win.geometry("800x600")
            win.configure(bg='#1a1a1a')

            # Top bar with log file selector
            top = tk.Frame(win, bg='#1a1a1a')
            top.pack(fill='x', padx=10, pady=6)

            tk.Label(top, text="Log file:", bg='#1a1a1a', fg='#ccc',
                     font=('Segoe UI', 10)).pack(side='left')

            # List available log files
            log_files = sorted(Path(log_dir).glob("*.log"), reverse=True)
            log_names = [f.name for f in log_files]

            if not log_names:
                log_names = ["(no logs yet)"]

            self._log_var = tk.StringVar(value=log_names[0] if log_names else "")
            dropdown = ttk.Combobox(top, textvariable=self._log_var,
                                     values=log_names, state='readonly', width=40)
            dropdown.pack(side='left', padx=8)

            tk.Button(top, text="Refresh", bg='#333', fg='#eee', bd=0,
                      font=('Segoe UI', 9),
                      command=lambda: self._refresh_log(text_widget, log_dir)
                      ).pack(side='left', padx=4)

            tk.Button(top, text="Open Folder", bg='#333', fg='#eee', bd=0,
                      font=('Segoe UI', 9),
                      command=lambda: self._open_folder(log_dir)
                      ).pack(side='left', padx=4)

            # Current session info
            if self.engine and hasattr(self.engine, 'log'):
                tk.Label(top, text=f"Current: {self.engine.log.session_id}",
                         bg='#1a1a1a', fg='#d85a30',
                         font=('Segoe UI', 9)).pack(side='right')

            # Log content
            text_frame = tk.Frame(win, bg='#111')
            text_frame.pack(fill='both', expand=True, padx=10, pady=(0, 10))

            scrollbar = tk.Scrollbar(text_frame)
            scrollbar.pack(side='right', fill='y')

            text_widget = tk.Text(text_frame, bg='#111', fg='#ccc',
                                   font=('Consolas', 10), wrap='word',
                                   insertbackground='#ccc',
                                   yscrollcommand=scrollbar.set,
                                   state='normal')
            text_widget.pack(fill='both', expand=True)
            scrollbar.configure(command=text_widget.yview)

            # Color tags
            text_widget.tag_configure('INFO', foreground='#aaa')
            text_widget.tag_configure('DEBUG', foreground='#666')
            text_widget.tag_configure('ERROR', foreground='#e55')
            text_widget.tag_configure('stage', foreground='#d85a30')
            text_widget.tag_configure('timer', foreground='#1D9E75')

            # Load selected log
            def load_log(*args):
                name = self._log_var.get()
                path = os.path.join(log_dir, name)
                text_widget.configure(state='normal')
                text_widget.delete('1.0', 'end')
                if os.path.exists(path):
                    with open(path, 'r', encoding='utf-8', errors='replace') as f:
                        for line in f:
                            tag = 'INFO'
                            if '[DEBUG]' in line:
                                tag = 'DEBUG'
                            elif '[ERROR]' in line:
                                tag = 'ERROR'
                            elif 'Timer [' in line:
                                tag = 'timer'
                            elif any(s in line for s in ['[PERCEIVE]', '[CLASSIFY]',
                                      '[DECIDE]', '[RENDER]', '[ENGINE]', '[SMOOTH]']):
                                tag = 'stage'
                            text_widget.insert('end', line, tag)
                else:
                    text_widget.insert('end', f"No log file found: {path}\n")
                text_widget.configure(state='disabled')
                text_widget.see('end')

            dropdown.bind('<<ComboboxSelected>>', load_log)
            # Load first log
            if log_names and log_names[0] != "(no logs yet)":
                load_log()

        def _refresh_log(self, text_widget, log_dir):
            """Reload the currently selected log file."""
            name = self._log_var.get()
            path = os.path.join(log_dir, name)
            text_widget.configure(state='normal')
            text_widget.delete('1.0', 'end')
            if os.path.exists(path):
                with open(path, 'r', encoding='utf-8', errors='replace') as f:
                    text_widget.insert('end', f.read())
            text_widget.configure(state='disabled')
            text_widget.see('end')

        def _open_folder(self, path):
            """Open folder in system file manager."""
            if sys.platform == 'win32':
                os.startfile(path)
            elif sys.platform == 'darwin':
                subprocess.Popen(['open', path])
            else:
                subprocess.Popen(['xdg-open', path])

        # ── Clip Extraction ──

        def _run_clipper(self):
            """Launch clip extraction with settings dialog (manual trigger)."""
            if not self.engine or not self.engine.perception:
                messagebox.showwarning("Not Ready", "Analyze a video first.")
                return
            try:
                from clipai_clipper import ClipExtractor, ClipperConfig, run_clipper_settings
            except ImportError as e:
                messagebox.showerror("Missing Module",
                    f"clipai_clipper.py not found.\n\n{e}")
                return

            config_path = os.path.join(
                os.path.dirname(__file__), "clipper_config.json")

            config = run_clipper_settings(self.root, config_path)
            if config is None:
                return  # Cancelled

            video_path = self._video_path
            self.btn_clips.configure(state='disabled', text="Finding Clips...")

            def _do():
                try:
                    extractor = ClipExtractor(
                        video_path=video_path,
                        perception=self.engine.perception,
                        plan=self.engine.plan,
                        config=config)
                    clips = extractor.run(
                        on_progress=lambda p: self.root.after(0,
                            lambda pp=p: self._status(
                                f"Finding clips... {int(pp*100)}%")))
                    self.root.after(0, lambda: self._on_clips_done(
                        clips, video_path))
                except Exception as e:
                    import traceback; traceback.print_exc()
                    self.root.after(0, lambda: self._on_clips_error(str(e)))

            threading.Thread(target=_do, daemon=True).start()

        def _on_clips_done(self, clips, reframed_path):
            self.btn_clips.configure(state='normal', text="Find Clips")
            n = len(clips)
            out_dir = os.path.join(os.path.dirname(reframed_path), "clips")

            # Store clip candidates for preview
            self._clip_candidates = clips

            # Populate the clips treeview
            self._populate_clips_panel(clips)

            self._status(f"Found {n} clips → {out_dir}")
            messagebox.showinfo("Clips",
                f"Extracted {n} clips to:\n{out_dir}\n\n"
                f"Manifest: clips/clips_manifest.json\n\n"
                f"Select a clip below to preview it in the player.")

        def _populate_clips_panel(self, clips):
            """Fill the clips treeview and show the panel."""
            # Clear existing entries
            for item in self._clips_tree.get_children():
                self._clips_tree.delete(item)

            if not clips:
                self._clips_title_lbl.configure(text="No clips found")
                return

            def _fmt(s):
                total = int(s)
                m, sec = divmod(total, 60)
                h, m = divmod(m, 60)
                return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"

            for i, c in enumerate(clips):
                title = c.judge_title or c.vlm_hook or c.vlm_reason or f"Clip {i+1}"
                if len(title) > 50:
                    title = title[:47] + "..."
                time_str = f"{_fmt(c.start_s)} → {_fmt(c.end_s)}"
                dur_str = f"{c.duration_s:.0f}s"
                score_str = f"{c.composite_score:.2f}"
                source = c.source.replace("_", " ").title()

                self._clips_tree.insert('', 'end', iid=str(i), values=(
                    title, time_str, dur_str, score_str, source))

            self._clips_title_lbl.configure(
                text=f"Discovered Clips ({len(clips)})")

            # Show the panel
            self._show_clips_panel()

            # Select the first clip
            if clips:
                self._clips_tree.selection_set('0')
                self._clips_tree.focus('0')

        def _show_clips_panel(self):
            """Show the clips panel below the timeline."""
            if not self._clips_panel.winfo_ismapped():
                self._clips_panel.pack(fill='x', padx=10, pady=(4, 0),
                                       before=self.lbl_status.master)

        def _hide_clips_panel(self):
            """Hide the clips panel."""
            if self._clips_panel.winfo_ismapped():
                self._clips_panel.pack_forget()

        def _toggle_clips_panel(self):
            """Toggle clips panel visibility."""
            if self._clips_panel.winfo_ismapped():
                self._hide_clips_panel()
            else:
                self._show_clips_panel()

        def _on_clip_select(self, event=None):
            """When user selects a clip in the treeview, seek to its start."""
            sel = self._clips_tree.selection()
            if not sel:
                return
            idx = int(sel[0])
            if idx >= len(self._clip_candidates):
                return

            c = self._clip_candidates[idx]

            # Update info label with clip details
            reason = c.vlm_reason or "Signal-based detection"
            hook = c.vlm_hook
            verdict = c.judge_verdict or "—"
            judge_str = ""
            if c.judge_scores:
                parts = [f"{k}={v}" for k, v in c.judge_scores.items()
                         if isinstance(v, (int, float))]
                judge_str = f"  Judge: {', '.join(parts)} ({verdict})"

            info_parts = [reason]
            if hook:
                info_parts.append(f'Hook: "{hook}"')
            if judge_str:
                info_parts.append(judge_str)
            self._clip_info_lbl.configure(text="  |  ".join(info_parts))

            # Load this clip's crop offset into the slider
            self._clip_crop_var.set(c.crop_x_offset)
            self._clip_crop_lbl.configure(text=f"{c.crop_x_offset} px")

            # Seek to clip start in the source video player
            if self.cap and self.fps > 0:
                start_frame = int(c.start_s * self.fps)
                start_frame = max(0, min(start_frame, self.total_frames - 1))

                # Stop any active playback first
                if self.playing:
                    self.playing = False
                    self.btn_play.configure(text="▶")
                    self._stop_audio()
                self._clip_preview_end_frame = None

                self._goto(start_frame)

        def _on_clip_crop_change(self, val=None):
            """Update the selected clip's crop X offset and re-render."""
            sel = self._clips_tree.selection()
            if not sel:
                return
            idx = int(sel[0])
            if idx >= len(self._clip_candidates):
                return

            offset = self._clip_crop_var.get()
            self._clip_candidates[idx].crop_x_offset = offset
            self._clip_crop_lbl.configure(text=f"{offset} px")

            # Re-render current frame to show adjusted crop
            if self.engine and self.engine.plan:
                self._render_frame(self.frame_idx)

        def _preview_selected_clip(self):
            """Play the source video from selected clip's start to its end."""
            sel = self._clips_tree.selection()
            if not sel:
                self._status("Select a clip first")
                return
            idx = int(sel[0])
            if idx >= len(self._clip_candidates):
                return

            c = self._clip_candidates[idx]

            if not self.cap or self.fps <= 0:
                return

            start_frame = int(c.start_s * self.fps)
            end_frame = int(c.end_s * self.fps)
            start_frame = max(0, min(start_frame, self.total_frames - 1))
            end_frame = max(start_frame + 1, min(end_frame, self.total_frames))

            # Stop current playback
            if self.playing:
                self.playing = False
                self.btn_play.configure(text="▶")
                self._stop_audio()

            # Seek to clip start
            self._goto(start_frame)

            # Set the end boundary so _play_tick stops there
            self._clip_preview_end_frame = end_frame

            # Start playback
            self.playing = True
            self.btn_play.configure(text="⏸")
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            self._play_wall_start = _time.monotonic()
            self._play_frame_start = start_frame
            self._start_audio(start_frame / self.fps)

            title = c.judge_title or c.vlm_hook or f"Clip {idx+1}"
            self._status(f"Previewing: {title} ({c.duration_s:.0f}s)")
            self._play_tick()

        def _stop_clip_preview(self):
            """Stop clip preview playback."""
            if self.playing:
                self.playing = False
                self.btn_play.configure(text="▶")
                self._stop_audio()
            self._clip_preview_end_frame = None
            self._status("Preview stopped")

        def _on_clips_error(self, msg):
            self.btn_clips.configure(state='normal', text="Find Clips")
            messagebox.showerror("Clip Error",
                f"Clip extraction failed:\n\n{msg}")

        def _run_clipper_auto(self):
            """Auto-trigger clip finding after analysis using saved config.

            Runs silently on the source video — no dialogs, no export needed.
            Uses saved clipper_config.json (or defaults if first run).
            """
            if not self.engine or not self.engine.perception:
                return
            if not self._video_path:
                return
            try:
                from clipai_clipper import ClipExtractor, ClipperConfig
            except ImportError:
                return

            config_path = os.path.join(
                os.path.dirname(__file__), "clipper_config.json")
            config = ClipperConfig.load(config_path)

            video_path = self._video_path
            self.btn_clips.configure(state='disabled', text="Finding Clips...")
            self._status("Finding clips...")

            def _do():
                try:
                    extractor = ClipExtractor(
                        video_path=video_path,
                        perception=self.engine.perception,
                        plan=self.engine.plan,
                        config=config)
                    clips = extractor.run(
                        on_progress=lambda p: self.root.after(0,
                            lambda pp=p: self._status(
                                f"Finding clips... {int(pp*100)}%")))
                    self.root.after(0, lambda: self._on_clips_done(
                        clips, video_path))
                except Exception as e:
                    import traceback; traceback.print_exc()
                    self.root.after(0, lambda: self._on_clips_error(str(e)))

            threading.Thread(target=_do, daemon=True).start()

    print("  Creating window...")
    root = tk.Tk()

    # Ensure the window appears on top and is focused
    root.lift()
    root.attributes('-topmost', True)
    root.after(500, lambda: root.attributes('-topmost', False))
    root.focus_force()

    print("  Building UI...")
    try:
        app = App(root)
    except Exception as e:
        import traceback
        traceback.print_exc()
        messagebox.showerror("Startup Error",
            f"Failed to build the GUI:\n\n{e}\n\nCheck the console for details.")
        root.destroy()
        return

    def on_close():
        """Clean shutdown — release video capture and audio before destroying."""
        try:
            app._stop_audio()
            if app.cap:
                app.playing = False
                app.cap.release()
        except Exception:
            pass
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)

    print("  GUI ready.")
    try:
        root.mainloop()
    except KeyboardInterrupt:
        on_close()
    except Exception as e:
        import traceback
        traceback.print_exc()
        try:
            messagebox.showerror("Error", f"Unexpected error:\n{e}")
        except Exception:
            pass
        on_close()


# ═══════════════════════════════════════════════════════════════════════════
#  CLI ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="ClipAI Reframer — 16:9 → 9:16")
    parser.add_argument('input', nargs='?', help='Input video path')
    parser.add_argument('-o', '--output', help='Output 9:16 video path')
    parser.add_argument('--plan', help='Save/load RenderPlan JSON')
    parser.add_argument('--gui', action='store_true', help='Launch GUI')
    parser.add_argument('--sample-fps', type=float, default=5.0,
                        help='Analysis sample rate (default 5.0)')
    parser.add_argument('--aspect', default='9:16',
                        help='Target aspect ratio: 9:16, 1:1, 4:5, 4:3, 3:4 (default 9:16)')
    parser.add_argument('--evaluate', nargs='?', const='auto', default=None,
                        help='Evaluate reframe quality. Optionally specify report path.')
    args = parser.parse_args()

    if args.gui:
        run_gui(args.input)
        return

    if not args.input:
        parser.print_help()
        return

    engine = ReframeEngine(args.input, args.sample_fps, aspect_ratio=args.aspect)

    if args.plan and os.path.exists(args.plan):
        print(f"Loading plan: {args.plan}")
        engine.load_plan(args.plan)
    else:
        print("Analyzing video...")
        engine.analyze(on_progress=lambda p: print(f"\r  {int(p*100):3d}%", end='', flush=True))
        print()
        plan = engine.plan
        print(f"  Keyframes: {len(plan.keyframes)}")
        print(f"  Scenes: {len(plan.scenes)}")
        for s in plan.strategy_log:
            t0, t1 = s['time_range']
            print(f"    {t0/1000:.1f}s–{t1/1000:.1f}s  {s['strategy']}")

        if args.plan:
            engine.plan.save(args.plan)
            print(f"  Plan saved: {args.plan}")

    if args.output:
        print(f"Exporting: {args.output}")
        def cli_export_progress(progress, elapsed, remaining, enc_fps):
            pct = int(progress * 100)
            print(f"\r  {pct:3d}% | {elapsed:.1f}s elapsed, ~{remaining:.1f}s remaining | {enc_fps:.0f} fps  ", end='', flush=True)
        ok = engine.export(args.output, on_progress=cli_export_progress)
        print()
        print("Done!" if ok else "FAILED")
    elif not args.plan and not args.evaluate:
        print("No output specified. Use -o output.mp4 to export, or --plan plan.json to save.")

    # Evaluate if requested
    if args.evaluate and engine.plan and engine.perception:
        print("\nEvaluating reframe quality...")
        report = engine.evaluate()
        print()
        print(report.summary())
        # Save report
        report_path = args.evaluate if args.evaluate != 'auto' else None
        if report_path:
            report.to_json(report_path)
            print(f"\nReport saved: {report_path}")
        else:
            # Auto-save next to the output or plan
            base = args.output or args.plan or args.input
            rpath = os.path.splitext(base)[0] + '_grade.json'
            report.to_json(rpath)
            print(f"\nReport saved: {rpath}")


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        import traceback
        print("\n" + "="*60)
        print("FATAL ERROR:")
        print("="*60)
        traceback.print_exc()
        print("="*60)
        print("\nPress Enter to exit...")
        try:
            input()
        except EOFError:
            pass
