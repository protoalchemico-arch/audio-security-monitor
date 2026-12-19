"""Offline YAMNet ONNX audio event classifier and security decision rules."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from .config import SmartFilterConfig
from .dsp import resample_to_16k

_logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).resolve().parent / "models"
DEFAULT_MODEL_PATH = MODELS_DIR / "yamnet.onnx"
DEFAULT_CLASS_MAP_PATH = MODELS_DIR / "yamnet_class_map.csv"

YAMNET_ONNX_URLS: tuple[str, ...] = (
    "https://huggingface.co/mydubber-org/yamnet-onnx/resolve/main/yamnet.onnx",
    "https://huggingface.co/audiomagic/yamnet-onnx/resolve/main/yamnet.onnx",
)
YAMNET_ONNX_SHA256 = "844ee869ca5426d12c6aa1876280c40099487bda74827da1ccbeeaffbe7143dd"
YAMNET_CLASS_MAP_URL = (
    "https://raw.githubusercontent.com/tensorflow/models/master/research/audioset/yamnet/yamnet_class_map.csv"
)
YAMNET_CLASS_MAP_SHA256 = "cdf24d193e196d9e95912a2667051ae203e92a2ba09449218ccb40ef787c6df2"

SMART_FILTER_CONFIG_SCHEMA: dict[str, type] = {
    "enabled": bool,
    "highpass_enabled": bool,
    "highpass_hz": float,
    "adaptive_floor_enabled": bool,
    "min_snr_db": float,
    "min_confidence": float,
    "analysis_window_seconds": float,
    "ignore_cooldown_seconds": float,
    "discard_ignored_clips": bool,
    "allow_glass_break": bool,
    "allow_voices": bool,
    "allow_doors_footsteps": bool,
    "allow_unclassified": bool,
    "custom_ignore_threshold": float,
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def _download_file(
    urls: Sequence[str],
    dest: Path,
    *,
    min_bytes: int = 1024,
    expected_sha256: Optional[str] = None,
) -> bool:
    import httpx

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".download")
    for url in urls:
        try:
            with httpx.Client(timeout=60.0, follow_redirects=True) as client:
                with client.stream("GET", url) as resp:
                    if resp.status_code != 200:
                        continue
                    with tmp.open("wb") as fh:
                        for chunk in resp.iter_bytes(chunk_size=65536):
                            if chunk:
                                fh.write(chunk)
            if not (tmp.is_file() and tmp.stat().st_size >= min_bytes):
                tmp.unlink(missing_ok=True)
                continue
            if expected_sha256 is not None:
                actual = _sha256_file(tmp)
                if actual != expected_sha256.lower():
                    _logger.error(
                        "SHA-256 mismatch for %s from %s (expected %s, got %s)",
                        dest.name,
                        url,
                        expected_sha256,
                        actual,
                    )
                    tmp.unlink(missing_ok=True)
                    continue
            tmp.replace(dest)
            return True
        except Exception:
            try:
                tmp.unlink(missing_ok=True)
            except Exception:
                pass
    return False

# Exact AudioSet display names from yamnet_class_map.csv grouped by security role.
GLASS_BREAK_CLASSES: frozenset[str] = frozenset(
    {
        "Glass",
        "Chink, clink",
        "Shatter",
        "Breaking",
        "Smash, crash",
        "Bang",
        "Slap, smack",
        "Whack, thwack",
        "Crushing",
        "Crack",
        "Splinter",
        "Thump, thud",
        "Thunk",
        "Clatter",
        "Clang",
        "Hammer",
        "Sawing",
        "Drill",
        "Power tool",
        "Tools",
        "Scrape",
        "Tearing",
        "Wood",
        "Chop",
        "Explosion",
        "Gunshot, gunfire",
        "Boom",
    }
)

VOICE_CLASSES: frozenset[str] = frozenset(
    {
        "Speech",
        "Child speech, kid speaking",
        "Conversation",
        "Narration, monologue",
        "Babbling",
        "Shout",
        "Bellow",
        "Whoop",
        "Yell",
        "Children shouting",
        "Screaming",
        "Whispering",
        "Laughter",
        "Giggle",
        "Snicker",
        "Belly laugh",
        "Chuckle, chortle",
        "Crying, sobbing",
        "Whimper",
        "Wail, moan",
        "Groan",
        "Grunt",
        "Cough",
        "Throat clearing",
        "Sneeze",
        "Chatter",
        "Crowd",
        "Hubbub, speech noise, speech babble",
        "Hands",
        "Clapping",
    }
)

DOOR_FOOTSTEP_CLASSES: frozenset[str] = frozenset(
    {
        "Door",
        "Doorbell",
        "Ding-dong",
        "Sliding door",
        "Slam",
        "Knock",
        "Tap",
        "Squeak",
        "Creak",
        "Cupboard open or close",
        "Drawer open or close",
        "Walk, footsteps",
        "Run",
        "Shuffle",
        "Keys jangling",
        "Clicking",
    }
)

STREET_AMBIENT_IGNORE_CLASSES: frozenset[str] = frozenset(
    {
        # Road traffic & vehicles
        "Vehicle",
        "Motor vehicle (road)",
        "Car",
        "Vehicle horn, car horn, honking",
        "Toot",
        "Car alarm",
        "Power windows, electric windows",
        "Skidding",
        "Tire squeal",
        "Car passing by",
        "Race car, auto racing",
        "Truck",
        "Air brake",
        "Air horn, truck horn",
        "Reversing beeps",
        "Ice cream truck, ice cream van",
        "Bus",
        "Emergency vehicle",
        "Police car (siren)",
        "Ambulance (siren)",
        "Fire engine, fire truck (siren)",
        "Motorcycle",
        "Traffic noise, roadway noise",
        # Rail & aircraft & outdoor machinery
        "Rail transport",
        "Train",
        "Train whistle",
        "Train horn",
        "Railroad car, train wagon",
        "Train wheels squealing",
        "Subway, metro, underground",
        "Aircraft",
        "Aircraft engine",
        "Jet engine",
        "Propeller, airscrew",
        "Helicopter",
        "Fixed-wing aircraft, airplane",
        "Bicycle",
        "Skateboard",
        "Engine",
        "Light engine (high frequency)",
        "Medium engine (mid frequency)",
        "Heavy engine (low frequency)",
        "Engine knocking",
        "Engine starting",
        "Idling",
        "Accelerating, revving, vroom",
        "Lawn mower",
        "Chainsaw",
        "Jackhammer",
        "Siren",
        "Civil defense siren",
        "Foghorn",
        "Fireworks",
        "Firecracker",
        # Weather, nature, outdoor animals
        "Wind",
        "Rustling leaves",
        "Wind noise (microphone)",
        "Thunderstorm",
        "Thunder",
        "Rain",
        "Raindrop",
        "Rain on surface",
        "Stream",
        "Waterfall",
        "Ocean",
        "Waves, surf",
        "Bird",
        "Bird vocalization, bird call, bird song",
        "Chirp, tweet",
        "Squawk",
        "Pigeon, dove",
        "Crow",
        "Caw",
        "Owl",
        "Hoot",
        "Insect",
        "Cricket",
        "Dog",
        "Bark",
        "Yip",
        "Howl",
        "Bow-wow",
        "Cat",
        "Meow",
        "Outside, urban or manmade",
        "Outside, rural or natural",
        "Church bell",
        # Steady ambient & electronic noise
        "White noise",
        "Pink noise",
        "Noise",
        "Environmental noise",
        "Static",
        "Mains hum",
        "Hum",
        "Rumble",
        "Air conditioning",
        "Mechanical fan",
        "Vibration",
        "Throbbing",
    }
)

_NEUTRAL_LABELS: frozenset[str] = frozenset(
    {
        "Silence",
        "Inside, small room",
        "Inside, large room or hall",
        "Inside, public space",
        "Field recording",
        "Reverberation",
        "Echo",
    }
)


@dataclass(frozen=True)
class ClassificationResult:
    """Decision produced by the Smart Sound Classifier for a triggered audio window."""

    allow: bool
    decision: str  # "TRIGGERED" or "IGNORED"
    label: str
    category: str  # "glass_break", "voices", "doors_footsteps", "street_noise", "custom_ignored", "unclassified"
    confidence: float
    top_classes: tuple[tuple[str, float], ...]
    inference_ms: float = 0.0
    event_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "allow": self.allow,
            "decision": self.decision,
            "label": self.label,
            "category": self.category,
            "confidence": round(self.confidence, 3),
            "top_classes": [
                {"label": lbl, "score": round(score, 3)} for lbl, score in self.top_classes
            ],
            "inference_ms": round(self.inference_ms, 1),
            "event_id": self.event_id,
        }


def load_class_names(csv_path: Path = DEFAULT_CLASS_MAP_PATH) -> list[str]:
    """Load the 521 AudioSet class display names ordered by YAMNet output index."""
    names: list[str] = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            names.append(row["display_name"].strip())
    return names


def evaluate_scores(
    scores: np.ndarray,
    class_names: Sequence[str],
    config: SmartFilterConfig,
    *,
    inference_ms: float = 0.0,
) -> ClassificationResult:
    """Apply security filtering rules to a 1D (521,) YAMNet class probability vector."""
    probs = np.asarray(scores, dtype=np.float32).reshape(-1)
    n = min(probs.size, len(class_names))
    if n == 0:
        return ClassificationResult(
            allow=config.allow_unclassified,
            decision="TRIGGERED" if config.allow_unclassified else "IGNORED",
            label="Unclassified sound",
            category="unclassified",
            confidence=0.0,
            top_classes=(),
            inference_ms=inference_ms,
        )

    # Top-3 non-silence classes for UI transparency
    order = np.argsort(probs[:n])[::-1]
    top_classes: list[tuple[str, float]] = []
    top_non_neutral: Optional[tuple[str, float]] = None
    for idx in order[:10]:
        lbl = class_names[int(idx)]
        val = float(probs[int(idx)])
        if lbl != "Silence" and len(top_classes) < 3:
            top_classes.append((lbl, val))
        if top_non_neutral is None and lbl not in _NEUTRAL_LABELS:
            top_non_neutral = (lbl, val)

    enabled_threat_groups: list[tuple[str, frozenset[str]]] = []
    if config.allow_glass_break:
        enabled_threat_groups.append(("glass_break", GLASS_BREAK_CLASSES))
    if config.allow_voices:
        enabled_threat_groups.append(("voices", VOICE_CLASSES))
    if config.allow_doors_footsteps:
        enabled_threat_groups.append(("doors_footsteps", DOOR_FOOTSTEP_CLASSES))

    best_threat_score = -1.0
    best_threat_label = ""
    best_threat_category = ""

    best_ignore_score = -1.0
    best_ignore_label = ""

    for idx in range(n):
        lbl = class_names[idx]
        val = float(probs[idx])
        for cat, group in enabled_threat_groups:
            if lbl in group and val > best_threat_score:
                best_threat_score = val
                best_threat_label = lbl
                best_threat_category = cat
        if lbl in STREET_AMBIENT_IGNORE_CLASSES and val > best_ignore_score:
            best_ignore_score = val
            best_ignore_label = lbl

    min_conf = float(config.min_confidence)

    # Rule 1: Threat class detected (security-biased when threat co-occurs with faint street noise)
    if best_threat_score >= min_conf and best_threat_score >= best_ignore_score * 0.75:
        return ClassificationResult(
            allow=True,
            decision="TRIGGERED",
            label=best_threat_label,
            category=best_threat_category,
            confidence=best_threat_score,
            top_classes=tuple(top_classes),
            inference_ms=inference_ms,
        )

    # Rule 2: Recognized street, traffic, weather, or steady background noise
    if best_ignore_score >= min_conf or (
        best_ignore_score >= 0.18 and best_ignore_score > max(best_threat_score, 0.0) * 1.5
    ):
        return ClassificationResult(
            allow=False,
            decision="IGNORED",
            label=best_ignore_label or "Street / ambient noise",
            category="street_noise",
            confidence=max(best_ignore_score, 0.0),
            top_classes=tuple(top_classes),
            inference_ms=inference_ms,
        )

    # Rule 3: Unclassified loud indoor sound
    fallback_label, fallback_score = top_non_neutral or ("Unclassified sound", 0.0)
    allow_unclassified = bool(config.allow_unclassified)
    return ClassificationResult(
        allow=allow_unclassified,
        decision="TRIGGERED" if allow_unclassified else "IGNORED",
        label=fallback_label,
        category="unclassified",
        confidence=fallback_score,
        top_classes=tuple(top_classes),
        inference_ms=inference_ms,
    )


class SoundClassifier:
    """Thread-safe local YAMNet ONNX sound classifier with live-updatable filter settings."""

    def __init__(
        self,
        config: Optional[SmartFilterConfig] = None,
        *,
        model_path: Path = DEFAULT_MODEL_PATH,
        class_map_path: Path = DEFAULT_CLASS_MAP_PATH,
        ignored_sounds_path: Optional[Path] = None,
        load_model: bool = True,
        auto_download: bool = True,
    ) -> None:
        self._lock = threading.Lock()
        self._config = config or SmartFilterConfig()
        self._model_path = Path(model_path)
        self._class_map_path = Path(class_map_path)
        self._auto_download = bool(auto_download)
        self._ignored_sounds_path = (
            Path(ignored_sounds_path) if ignored_sounds_path is not None else Path("ignored_sounds.json")
        )

        self._session: Any = None
        self._input_name: str = "waveform"
        self._class_names: list[str] = []
        self._model_loaded: bool = False
        self._load_error: Optional[str] = None

        self._total_analyzed: int = 0
        self._total_triggered: int = 0
        self._total_ignored: int = 0
        self._last_result: Optional[dict[str, Any]] = None

        # Learned custom ignored sounds (1024-dim L2-normalized YAMNet embeddings)
        self._ignored_sounds: list[dict[str, Any]] = []
        self._recent_embeddings: OrderedDict[str, tuple[np.ndarray, str]] = OrderedDict()
        self._load_ignored_sounds()

        if load_model:
            self._init_model()

    def _load_ignored_sounds(self) -> None:
        if not self._ignored_sounds_path.is_file():
            return
        try:
            raw = json.loads(self._ignored_sounds_path.read_text(encoding="utf-8"))
            if not isinstance(raw, list):
                return
            loaded: list[dict[str, Any]] = []
            for item in raw:
                if not isinstance(item, dict) or "embedding" not in item:
                    continue
                vec = np.asarray(item["embedding"], dtype=np.float32).reshape(-1)
                norm = float(np.linalg.norm(vec))
                if vec.size == 0 or norm <= 0.0:
                    continue
                loaded.append(
                    {
                        "id": str(item.get("id") or uuid.uuid4().hex[:10]),
                        "label": str(item.get("label") or "Ignored sound"),
                        "created_at": str(item.get("created_at") or ""),
                        "vector": vec / norm,
                    }
                )
            self._ignored_sounds = loaded
        except Exception:
            pass

    def _save_ignored_sounds_locked(self) -> None:
        try:
            payload = [
                {
                    "id": item["id"],
                    "label": item["label"],
                    "created_at": item["created_at"],
                    "embedding": [round(float(x), 5) for x in item["vector"].tolist()],
                }
                for item in self._ignored_sounds
            ]
            self._ignored_sounds_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._ignored_sounds_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload), encoding="utf-8")
            tmp.replace(self._ignored_sounds_path)
        except Exception:
            pass

    def list_ignored_sounds(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {"id": item["id"], "label": item["label"], "created_at": item["created_at"]}
                for item in self._ignored_sounds
            ]

    def learn_ignore_from_event(self, event_id: str, label: Optional[str] = None) -> dict[str, Any]:
        """Persist the 1024-dim YAMNet embedding of a recent event so future similar sounds are ignored."""
        with self._lock:
            cached = self._recent_embeddings.get(event_id)
            if cached is None:
                raise KeyError(f"Audio fingerprint for event '{event_id}' is no longer in memory.")
            vec, default_label = cached
            entry = {
                "id": uuid.uuid4().hex[:10],
                "label": (label or default_label or "Custom ignored sound").strip()[:64],
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "vector": vec.copy(),
            }
            self._ignored_sounds.append(entry)
            self._save_ignored_sounds_locked()
            return {"id": entry["id"], "label": entry["label"], "created_at": entry["created_at"]}

    def delete_ignored_sound(self, sound_id: str) -> bool:
        with self._lock:
            before = len(self._ignored_sounds)
            self._ignored_sounds = [item for item in self._ignored_sounds if item["id"] != sound_id]
            changed = len(self._ignored_sounds) != before
            if changed:
                self._save_ignored_sounds_locked()
            return changed

    def _init_model(self) -> None:
        try:
            if not self._class_map_path.is_file() and self._auto_download:
                _download_file(
                    (YAMNET_CLASS_MAP_URL,),
                    self._class_map_path,
                    min_bytes=4096,
                    expected_sha256=YAMNET_CLASS_MAP_SHA256,
                )
            if not self._model_path.is_file() and self._auto_download:
                _download_file(
                    YAMNET_ONNX_URLS,
                    self._model_path,
                    min_bytes=1_000_000,
                    expected_sha256=YAMNET_ONNX_SHA256,
                )

            if not self._model_path.is_file():
                raise FileNotFoundError(f"YAMNet ONNX model not found at {self._model_path}")
            if not self._class_map_path.is_file():
                raise FileNotFoundError(f"YAMNet class map not found at {self._class_map_path}")

            # Verify SHA-256 integrity of default bundled model before executing via onnxruntime
            if self._model_path.resolve() == DEFAULT_MODEL_PATH.resolve():
                actual_hash = _sha256_file(self._model_path)
                if actual_hash != YAMNET_ONNX_SHA256:
                    raise ValueError(
                        f"YAMNet model SHA-256 verification failed (got {actual_hash})."
                    )

            import onnxruntime as ort

            self._class_names = load_class_names(self._class_map_path)
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            opts.inter_op_num_threads = 1
            self._session = ort.InferenceSession(
                str(self._model_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            self._input_name = self._session.get_inputs()[0].name
            self._model_loaded = True
            self._load_error = None
        except Exception as exc:
            self._model_loaded = False
            self._load_error = str(exc)
            _logger.warning("YAMNet AI classifier unavailable (degraded mode): %s", exc)

    @property
    def enabled(self) -> bool:
        with self._lock:
            return bool(self._config.enabled)

    @property
    def ai_ready(self) -> bool:
        with self._lock:
            return bool(self._config.enabled and self._model_loaded)

    @property
    def discard_ignored_clips(self) -> bool:
        with self._lock:
            return bool(self._config.discard_ignored_clips)

    def get_config(self) -> SmartFilterConfig:
        with self._lock:
            return SmartFilterConfig(**self._config.__dict__)

    def update_config(self, **kwargs: Any) -> dict[str, Any]:
        """Update whitelisted SmartFilterConfig fields with type & range validation."""
        coerced: dict[str, Any] = {}
        for key, value in kwargs.items():
            if value is None:
                continue
            expected_type = SMART_FILTER_CONFIG_SCHEMA.get(key)
            if expected_type is None:
                raise ValueError(f"Unsupported smart filter configuration field: {key!r}")
            if expected_type is bool:
                if not isinstance(value, bool):
                    raise TypeError(f"Field {key!r} must be a boolean.")
                coerced[key] = value
            else:
                if isinstance(value, bool):
                    raise TypeError(f"Field {key!r} must be numeric, not boolean.")
                num = float(value)
                if not np.isfinite(num):
                    raise ValueError(f"Field {key!r} must be finite.")
                coerced[key] = num

        with self._lock:
            for key, value in coerced.items():
                setattr(self._config, key, value)
            self._config.__post_init__()
        return self.snapshot()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                **self._config.to_dict(),
                "model_loaded": self._model_loaded,
                "degraded_mode": bool(self._config.enabled and not self._model_loaded),
                "load_error": self._load_error,
                "stats": {
                    "analyzed": self._total_analyzed,
                    "triggered": self._total_triggered,
                    "ignored": self._total_ignored,
                },
                "last_result": self._last_result,
                "ignored_sounds": [
                    {"id": item["id"], "label": item["label"], "created_at": item["created_at"]}
                    for item in self._ignored_sounds
                ],
            }

    def classify(self, samples: np.ndarray, samplerate: int) -> ClassificationResult:
        """Classify a 1D float32 audio window and decide whether it is a security threat."""
        cfg = self.get_config()
        if not self._model_loaded or self._session is None:
            return ClassificationResult(
                allow=True,
                decision="TRIGGERED",
                label="Classifier unavailable (fail-safe)",
                category="unclassified",
                confidence=0.0,
                top_classes=(),
            )

        wav16 = resample_to_16k(samples, samplerate)
        # Ensure at least 0.975s (15600 samples) at 16 kHz for a full YAMNet frame
        if wav16.size < 15600:
            wav16 = np.pad(wav16, (0, 15600 - wav16.size), mode="constant")

        t0 = time.perf_counter()
        outputs = self._session.run(None, {self._input_name: wav16.astype(np.float32)})
        inference_ms = (time.perf_counter() - t0) * 1000.0

        frame_scores = np.asarray(outputs[0], dtype=np.float32)
        pooled = np.max(frame_scores, axis=0) if frame_scores.ndim == 2 else frame_scores.reshape(-1)

        # Extract L2-normalized 1024-dim acoustic embedding from YAMNet output_1
        norm_emb: Optional[np.ndarray] = None
        if len(outputs) > 1:
            raw_emb = np.asarray(outputs[1], dtype=np.float32)
            mean_emb = np.mean(raw_emb, axis=0) if raw_emb.ndim == 2 else raw_emb.reshape(-1)
            norm = float(np.linalg.norm(mean_emb))
            if norm > 0.0:
                norm_emb = mean_emb / norm

        event_id = uuid.uuid4().hex[:12]

        # Check custom user-learned ignored sounds first via cosine similarity
        matched_ignore: Optional[tuple[str, float]] = None
        if norm_emb is not None:
            with self._lock:
                for item in self._ignored_sounds:
                    vec = item["vector"]
                    if vec.shape == norm_emb.shape:
                        sim = float(np.dot(norm_emb, vec))
                        if sim >= cfg.custom_ignore_threshold and (
                            matched_ignore is None or sim > matched_ignore[1]
                        ):
                            matched_ignore = (item["label"], sim)

        if matched_ignore is not None:
            base = evaluate_scores(pooled, self._class_names, cfg, inference_ms=inference_ms)
            result = ClassificationResult(
                allow=False,
                decision="IGNORED",
                label=f"Learned ignore: {matched_ignore[0]}",
                category="custom_ignored",
                confidence=min(1.0, max(0.0, matched_ignore[1])),
                top_classes=base.top_classes,
                inference_ms=inference_ms,
                event_id=event_id,
            )
        else:
            base = evaluate_scores(pooled, self._class_names, cfg, inference_ms=inference_ms)
            result = ClassificationResult(
                allow=base.allow,
                decision=base.decision,
                label=base.label,
                category=base.category,
                confidence=base.confidence,
                top_classes=base.top_classes,
                inference_ms=base.inference_ms,
                event_id=event_id,
            )

        with self._lock:
            if norm_emb is not None:
                self._recent_embeddings[event_id] = (norm_emb, result.label)
                while len(self._recent_embeddings) > 50:
                    self._recent_embeddings.popitem(last=False)
            self._total_analyzed += 1
            if result.allow:
                self._total_triggered += 1
            else:
                self._total_ignored += 1
            self._last_result = result.to_dict()

        return result
