"""V2/V3 App settings, %APPDATA%\\YukiDesktop\\ path manager, schema migration, and secret-free settings export."""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CHARACTERS_DIR = PROJECT_ROOT / "characters"

SETTINGS_SCHEMA_VERSION = 4
SUPPORTED_PROVIDERS = ("gemini", "groq", "nvidia")
CHARACTER_ORDER = ("cutiepie",)
VALID_POSTURE_MODES = ("TASKBAR_HALF_SIT", "SIDE_SWING", "TOP_PERCH", "FREE_ROAM")
VALID_APPROVAL_MODES = ("sensitive", "hands_free", "all")
VALID_POINTER_TAKEOVER_MODES = ("sensitive", "standard", "controller")

DEFAULT_MODELS = {
    "gemini": "gemini-2.5-flash",
    "groq": "llama-3.3-70b-versatile",
    "nvidia": "meta/llama-3.1-70b-instruct",
}

DEFAULT_STANDARD_MODEL_OPTIONS: dict[str, tuple[str, ...]] = {
    "gemini": ("gemini-2.5-flash", "gemini-2.5-pro"),
    "groq": ("llama-3.3-70b-versatile",),
    "nvidia": ("meta/llama-3.1-70b-instruct",),
}

DEFAULT_GEMINI_LIVE_MODELS: tuple[str, ...] = (
    "gemini-4-live",
    "gemini-3.8-live",
    "gemini-2.5-flash-native-audio-preview-12-2025",
)
DEFAULT_GEMINI_LIVE_MODEL = DEFAULT_GEMINI_LIVE_MODELS[0]
_DEPRECATED_MODELS = frozenset({"gemini-1.5-flash", "gemini-2.0-flash", "gemini-2.0-flash-live-001"})

DEFAULT_BUSY_PROCESSES = [
    "antigravity.exe",
    "agy.exe",
    "code.exe",
    "powershell.exe",
    "wt.exe",
    "windowsterminal.exe",
    "python.exe",
    "node.exe",
    "ffmpeg.exe",
    "resolve.exe",
]

SECRET_FIELD_NAMES = frozenset({
    "api_keys",
    "keys",
    "secrets",
    "gemini_key",
    "groq_key",
    "nvidia_key",
    "gmail_app_password",
    "app_password",
    "token",
    "password",
    "secret",
    "face_embedding",
    "biometric_blob",
    "biometrics",
})

_SECRET_VALUE_RE = re.compile(
    r"(AIza[0-9A-Za-z\-_]{8,}|AQ\.[0-9A-Za-z\-_]{8,}|gsk_[0-9A-Za-z]{8,}|nvapi-[0-9A-Za-z\-_]{8,})"
)


_MIGRATE_FILES: tuple[str, ...] = (
    "settings.json",
    "brain_state.json",
    "memory.sqlite",
    "memory.sqlite-wal",
    "memory.sqlite-shm",
    "secrets.bin",
    "calendar.sqlite",
    "face_id.bin",
    "routines.json",
    "pose_calibration.json",
    "downloads_import_ledger.json",
    "router_training_log.jsonl",
)
_MIGRATE_DIRS: tuple[str, ...] = (
    "memory",
    "diagnostics",
    "voice_cache",
    "live2d_cache",
    "live2d_models",
    "custom_sprites",
    "models",
    "landmarks",
)
_BACKFILL_MARKER = ".legacy_backfill_v2"
_APPDATA_MIGRATION_LOCK = threading.Lock()


def _atomic_copy_file(src: Path, dst: Path) -> None:
    """Copy src to dst atomically without overwriting if dst already exists."""
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp_{os.getpid()}_{threading.get_ident()}")
    try:
        shutil.copy2(src, tmp)
        if not dst.exists():
            os.replace(tmp, dst)
        else:
            tmp.unlink(missing_ok=True)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def backfill_legacy_appdata(old_dir: Path, new_dir: Path) -> list[str]:
    """Idempotent, non-overwriting backfill of missing legacy files/folders from old_dir to new_dir."""
    if not old_dir.exists() or not new_dir.exists():
        return []
    marker = new_dir / _BACKFILL_MARKER
    if marker.exists():
        return []
    copied: list[str] = []
    with _APPDATA_MIGRATION_LOCK:
        if marker.exists():
            return []
        try:
            for fname in _MIGRATE_FILES:
                src_file = old_dir / fname
                dst_file = new_dir / fname
                if src_file.is_file() and not dst_file.exists():
                    _atomic_copy_file(src_file, dst_file)
                    copied.append(fname)
            for dname in _MIGRATE_DIRS:
                src_sub = old_dir / dname
                if not src_sub.is_dir():
                    continue
                dst_sub = new_dir / dname
                dst_sub.mkdir(parents=True, exist_ok=True)
                for item in src_sub.rglob("*"):
                    rel = item.relative_to(src_sub)
                    target = dst_sub / rel
                    if item.is_dir():
                        target.mkdir(parents=True, exist_ok=True)
                    elif item.is_file() and not target.exists():
                        _atomic_copy_file(item, target)
                        copied.append(f"{dname}/{rel.as_posix()}")
            marker.write_text("ok\n", encoding="utf-8")
            if copied:
                log.info("Backfilled %d missing legacy items from %s to %s (legacy preserved).", len(copied), old_dir, new_dir)
        except Exception as exc:
            log.warning("Legacy AppData backfill warning (%s -> %s): %s", old_dir, new_dir, exc)
    return copied


def get_appdata_dir(override: Path | None = None) -> Path:
    """Return %APPDATA%\\YukiDesktop (migrating/backfilling from %APPDATA%\\JimmyDesktop safely if needed)."""
    if override is not None:
        return Path(override)
    base = os.environ.get("APPDATA")
    if base:
        parent = Path(base)
        new_dir = parent / "YukiDesktop"
        old_dir = parent / "JimmyDesktop"
    else:
        parent = Path.home()
        new_dir = parent / ".yuki_desktop"
        old_dir = parent / ".jimmy_desktop"

    if new_dir.exists():
        if old_dir.exists() and not (new_dir / _BACKFILL_MARKER).exists():
            backfill_legacy_appdata(old_dir, new_dir)
        return new_dir
    if not old_dir.exists():
        return new_dir

    with _APPDATA_MIGRATION_LOCK:
        if new_dir.exists():
            return new_dir
        if not old_dir.exists():
            return new_dir
        stage_dir = parent / f".{new_dir.name}.migrating_{os.getpid()}"
        try:
            if stage_dir.exists():
                shutil.rmtree(stage_dir, ignore_errors=True)
            stage_dir.mkdir(parents=True, exist_ok=True)
            for fname in _MIGRATE_FILES:
                src_file = old_dir / fname
                if src_file.is_file():
                    shutil.copy2(src_file, stage_dir / fname)
            for dname in _MIGRATE_DIRS:
                src_sub = old_dir / dname
                if src_sub.is_dir():
                    shutil.copytree(src_sub, stage_dir / dname, dirs_exist_ok=True)
            stage_dir.rename(new_dir)
            log.info("Migrated app data from %s to %s (legacy folder preserved).", old_dir, new_dir)
            return new_dir
        except Exception as exc:
            shutil.rmtree(stage_dir, ignore_errors=True)
            log.warning(
                "Failed to migrate app data from %s to %s (%s); falling back to %s.",
                old_dir,
                new_dir,
                exc,
                old_dir,
            )
            return old_dir


def get_app_data_dir(override: Path | None = None) -> Path:
    """Canonical helper returning %APPDATA%\\YukiDesktop (with automatic legacy migration & fallback)."""
    return get_appdata_dir(override)


@dataclass
class AppPaths:
    root: Path
    secrets_bin: Path
    face_id_bin: Path
    settings_json: Path
    memory_db: Path
    calendar_db: Path
    landmarks_dir: Path
    landmarks_manifest: Path
    custom_sprites_dir: Path
    live2d_models_dir: Path
    rar_preview_dir: Path
    models_dir: Path
    diagnostics_dir: Path
    router_training_log: Path
    brain_state_json: Path
    memory_dir: Path

    @classmethod
    def from_root(cls, root: Path | None = None) -> "AppPaths":
        base = get_app_data_dir(root)
        landmarks = base / "landmarks"
        custom_sprites = base / "custom_sprites"
        live2d_models = base / "live2d_models"
        rar_preview = base / "rar_preview"
        return cls(
            root=base,
            secrets_bin=base / "secrets.bin",
            face_id_bin=base / "face_id.bin",
            settings_json=base / "settings.json",
            memory_db=base / "memory.sqlite",
            calendar_db=base / "calendar.sqlite",
            landmarks_dir=landmarks,
            landmarks_manifest=landmarks / "manifest.json",
            custom_sprites_dir=custom_sprites,
            live2d_models_dir=live2d_models,
            rar_preview_dir=rar_preview,
            models_dir=base / "models",
            diagnostics_dir=base / "diagnostics",
            router_training_log=base / "router_training_log.jsonl",
            brain_state_json=base / "brain_state.json",
            memory_dir=base / "memory",
        )

    def ensure_dirs(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self.landmarks_dir.mkdir(parents=True, exist_ok=True)
        self.custom_sprites_dir.mkdir(parents=True, exist_ok=True)
        self.live2d_models_dir.mkdir(parents=True, exist_ok=True)
        self.rar_preview_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.diagnostics_dir.mkdir(parents=True, exist_ok=True)
        self.memory_dir.mkdir(parents=True, exist_ok=True)


@dataclass
class AppSettings:
    """User-editable settings persisted to %APPDATA%\\YukiDesktop\\settings.json."""

    schema_version: int = SETTINGS_SCHEMA_VERSION
    active_character: str = "cutiepie"
    companion_name: str = "Mia"
    persona_prompt: str = "Friendly, witty Hinglish desktop buddy named Mia."
    voice_id: str = "en-IN-NeerjaNeural"
    language_mode: str = "hinglish"
    vad_sensitivity: float = 1.0
    mic_device_name: str = ""
    voice_mode: str = "always_listening"  # "push_to_talk" | "hands_free_named" | "always_listening"
    low_priority_mode: bool = True
    scale: float = 1.0
    mia_scale: float = 1.0
    studio_theme: str = "dark"  # "dark" | "light" | "auto"
    free_roam_over_chrome: bool = True
    auto_dodge_enabled: bool = False  # Default False; old-schema settings migrate to False once
    dodge_distance_px: int = 115
    hide_from_taskbar: bool = True
    edge_dock_enabled: bool = True
    dock_screen: str = ""
    studio_real_acrylic: bool = False  # Opt-in only; default QPainter glass
    voice_on: bool = False
    vision_mode: str = "off"  # "off" | "guide" | "act"
    desktop_approval_mode: str = "hands_free"  # "hands_free" | "sensitive" | "all"
    pointer_takeover_mode: str = "standard"  # "sensitive" | "standard" | "controller"
    behavior: str = "FREE_ROAM"  # "FREE_ROAM" | "PERCH" | "SLEEP"
    posture_mode: str = "FREE_ROAM"  # "TASKBAR_HALF_SIT" | "SIDE_SWING" | "TOP_PERCH" | "FREE_ROAM"
    side_swing_edge: str = "left"  # "left" | "right"
    camera_gestures_enabled: bool = False
    idle_threshold_sec: int = 300
    busy_processes: list[str] = field(default_factory=lambda: list(DEFAULT_BUSY_PROCESSES))
    mute_gag_enabled: bool = True
    proactive_enabled: bool = True
    proactive_popups_enabled: bool = False  # Default OFF: keep desktop quiet unless user enables idle popups
    proactive_max_per_hour: int = 3
    proactive_use_llm: bool = False
    sleep_time: str = "00:00"
    wake_time: str = "07:00"
    sleep_auto_wake_minutes: int = 0  # 0 = stay locked asleep until user wakes; >0 = auto-wake into FREE_ROAM after N min
    memory_enabled: bool = True
    smart_memory_online: bool = False
    smart_replies_online: bool = True
    google_stt_fallback: bool = True
    wake_word_enabled: bool = True
    offline_tts_fallback: bool = False  # Default OFF: keep en-IN-NeerjaNeural strictly primary; only use SAPI5 offline if user opts in
    voice_engine_mode: str = "gemini_live"  # "gemini_live" | "standard"
    voice_engine_explicit: bool = False  # True when user explicitly locks Standard mode
    live_echo_guard: bool = True  # Suppress mic input while Mia's speaker audio plays (+ 500ms tail)
    media_auto_duck: bool = False  # Optional: duck external browser/media volume to 25% during Mia voice turn (OFF by default; WebRTC AEC3 handles echo)
    selected_provider: str = "gemini"  # "gemini" | "groq" | "nvidia"
    selected_models: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_MODELS))
    gemini_live_model: str = DEFAULT_GEMINI_LIVE_MODEL  # Default: "gemini-4-live"
    capture_scope: str = "single_app"  # "fullscreen" | "single_app"
    destructive_confirm_lock: bool = True
    provider_priority: list[str] = field(default_factory=lambda: ["gemini", "groq", "nvidia"])
    provider_models: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_MODELS))
    ptt_hotkey: str = "ctrl+space"
    studio_hotkey: str = "ctrl+shift+j"
    weather_city: str = "New Delhi"
    weather_lat: float = 28.6139
    weather_lon: float = 77.2090
    autostart_enabled: bool = False

    # Backward-compatible aliases used in earlier V2 callers/tests
    @property
    def auto_dodge_cursor(self) -> bool:
        return self.auto_dodge_enabled

    @auto_dodge_cursor.setter
    def auto_dodge_cursor(self, val: bool) -> None:
        self.auto_dodge_enabled = bool(val)

    @property
    def agent_mode(self) -> str:
        return self.vision_mode

    @agent_mode.setter
    def agent_mode(self, val: str) -> None:
        self.vision_mode = str(val or "off").strip().lower()
        self.clamp()

    def clamp(self) -> "AppSettings":
        self.schema_version = max(SETTINGS_SCHEMA_VERSION, int(self.schema_version))
        self.scale = max(0.5, min(2.0, float(self.scale)))
        self.mia_scale = round(max(0.60, min(1.50, float(self.mia_scale))), 2)
        st_theme = str(getattr(self, "studio_theme", "dark") or "dark").strip().lower()
        self.studio_theme = st_theme if st_theme in ("dark", "light", "auto") else "dark"
        self.vad_sensitivity = max(0.4, min(2.5, float(self.vad_sensitivity)))
        if self.voice_mode not in ("push_to_talk", "hands_free_named", "always_listening"):
            self.voice_mode = "always_listening"
        self.low_priority_mode = bool(self.low_priority_mode)
        self.smart_replies_online = bool(self.smart_replies_online)
        self.google_stt_fallback = bool(self.google_stt_fallback)
        self.wake_word_enabled = bool(self.wake_word_enabled)
        self.offline_tts_fallback = bool(self.offline_tts_fallback)
        self.proactive_enabled = bool(self.proactive_enabled)
        self.proactive_popups_enabled = bool(self.proactive_popups_enabled)
        self.voice_engine_mode = str(self.voice_engine_mode or "gemini_live").strip().lower()
        if self.voice_engine_mode not in ("standard", "gemini_live"):
            self.voice_engine_mode = "gemini_live"
        self.voice_engine_explicit = bool(self.voice_engine_explicit)
        self.live_echo_guard = bool(self.live_echo_guard)
        self.selected_provider = str(self.selected_provider or "gemini").strip().lower()
        if self.selected_provider not in SUPPORTED_PROVIDERS:
            self.selected_provider = "gemini"
        if not isinstance(self.selected_models, dict):
            self.selected_models = dict(DEFAULT_MODELS)
        for p in SUPPORTED_PROVIDERS:
            cur_pm = str(self.provider_models.get(p) or "").strip()
            if not cur_pm or cur_pm.lower() in _DEPRECATED_MODELS:
                self.provider_models[p] = DEFAULT_MODELS[p]
            cur_sm = str(self.selected_models.get(p) or "").strip()
            if not cur_sm or cur_sm.lower() in _DEPRECATED_MODELS:
                self.selected_models[p] = str(self.provider_models.get(p) or DEFAULT_MODELS[p])
        live_m = str(self.gemini_live_model or "").strip()
        if not live_m or live_m.lower() in _DEPRECATED_MODELS:
            live_m = DEFAULT_GEMINI_LIVE_MODEL
        self.gemini_live_model = live_m
        self.proactive_max_per_hour = max(1, min(12, int(self.proactive_max_per_hour)))
        self.proactive_use_llm = bool(self.proactive_use_llm)
        self.sleep_time = _normalize_hhmm(self.sleep_time, "00:00")
        self.wake_time = _normalize_hhmm(self.wake_time, "07:00")
        self.sleep_auto_wake_minutes = max(0, min(180, int(getattr(self, "sleep_auto_wake_minutes", 0) or 0)))
        self.memory_enabled = bool(self.memory_enabled)
        self.smart_memory_online = bool(self.smart_memory_online)
        self.dodge_distance_px = max(90, min(140, int(self.dodge_distance_px)))
        self.idle_threshold_sec = max(15, min(3600, int(self.idle_threshold_sec)))
        self.destructive_confirm_lock = True  # Cannot be disabled per safety spec
        if self.vision_mode not in ("off", "guide", "act"):
            self.vision_mode = "off"
        am = str(self.desktop_approval_mode or "hands_free").strip().lower()
        am_aliases = {"matters": "sensitive", "never": "hands_free", "hands-free": "hands_free", "clicks_keys": "all"}
        am = am_aliases.get(am, am)
        self.desktop_approval_mode = am if am in VALID_APPROVAL_MODES else "hands_free"
        ptm = str(self.pointer_takeover_mode or "standard").strip().lower()
        self.pointer_takeover_mode = ptm if ptm in VALID_POINTER_TAKEOVER_MODES else "standard"
        if self.behavior not in ("FREE_ROAM", "PERCH", "SLEEP"):
            self.behavior = "FREE_ROAM"
        self.posture_mode = str(self.posture_mode or "FREE_ROAM").strip().upper()
        if self.posture_mode not in VALID_POSTURE_MODES:
            self.posture_mode = "FREE_ROAM"
        self.side_swing_edge = str(self.side_swing_edge or "left").strip().lower()
        if self.side_swing_edge not in ("left", "right"):
            self.side_swing_edge = "left"
        if self.capture_scope not in ("fullscreen", "single_app"):
            self.capture_scope = "single_app"
        if self.language_mode not in ("hinglish", "english"):
            self.language_mode = "hinglish"
        clean_prio = [p for p in self.provider_priority if p in SUPPORTED_PROVIDERS]
        for p in SUPPORTED_PROVIDERS:
            if p not in clean_prio:
                clean_prio.append(p)
        self.provider_priority = clean_prio
        # Sanitize Groq chat model if a moderation/guard/audio model was previously persisted
        groq_m = str(self.provider_models.get("groq") or "").lower()
        if any(tok in groq_m for tok in ("safeguard", "guard", "whisper", "tts", "embed", "moderation")):
            self.provider_models["groq"] = DEFAULT_MODELS["groq"]
        return self

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AppSettings":
        raw_ver = int(data.get("schema_version") or 0)
        valid = set(cls.__dataclass_fields__)
        filtered = {k: v for k, v in data.items() if k in valid}

        # Migrate legacy placeholder pack IDs smoothly to Mia (cutiepie)
        if filtered.get("active_character") in ("yuki_default", "yuki", "yuki_mini", "slime_buddy", "aqua_slime", "cosmic_slime"):
            filtered["active_character"] = "cutiepie"

        # Migrate legacy vision/agent_mode field if present
        if "vision_mode" not in filtered and "agent_mode" in data:
            filtered["vision_mode"] = str(data["agent_mode"]).lower()

        # One-time schema migrations:
        # - < v3: reset auto_dodge_enabled to False
        # - < v4: migrate untouched default desktop_approval_mode ("sensitive"/missing) to "hands_free"
        if raw_ver < 3:
            filtered["auto_dodge_enabled"] = False
        elif "auto_dodge_enabled" not in filtered and "auto_dodge_cursor" in data:
            filtered["auto_dodge_enabled"] = bool(data["auto_dodge_cursor"])
        if raw_ver < 4 and filtered.get("desktop_approval_mode") in (None, "", "sensitive", "matters"):
            filtered["desktop_approval_mode"] = "hands_free"
        if raw_ver < SETTINGS_SCHEMA_VERSION:
            filtered["schema_version"] = SETTINGS_SCHEMA_VERSION

        return cls(**filtered).clamp()


_HHMM_RE = re.compile(r"^(\d{1,2}):(\d{2})$")


def _normalize_hhmm(value: str, default: str) -> str:
    m = _HHMM_RE.match(str(value or "").strip())
    if not m:
        return default
    hh, mm = int(m.group(1)), int(m.group(2))
    if 0 <= hh <= 23 and 0 <= mm <= 59:
        return f"{hh:02d}:{mm:02d}"
    return default


def strip_secrets_recursive(obj: Any) -> Any:
    """Recursively strip any secret/key/biometric fields and key-like string values."""
    if isinstance(obj, dict):
        return {
            k: strip_secrets_recursive(v)
            for k, v in obj.items()
            if str(k).lower() not in SECRET_FIELD_NAMES
            and not str(k).lower().endswith("_api_key")
            and "biometric" not in str(k).lower()
        }
    if isinstance(obj, list):
        return [strip_secrets_recursive(x) for x in obj]
    if isinstance(obj, str) and _SECRET_VALUE_RE.search(obj):
        return _SECRET_VALUE_RE.sub("[REDACTED]", obj)
    return obj


def export_settings(settings: AppSettings, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return a strictly secret-free settings export dictionary."""
    base = settings.to_dict()
    if extra:
        base.update(extra)
    return strip_secrets_recursive(base)


def load_settings(settings_path: Path | None = None) -> AppSettings:
    path = settings_path or AppPaths.from_root().settings_json
    if not path.exists():
        return AppSettings()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            raw_ver = int(raw.get("schema_version") or 0)
            cfg = AppSettings.from_dict(raw)
            if raw_ver < SETTINGS_SCHEMA_VERSION:
                save_settings(cfg, path)
            return cfg
    except Exception:
        pass
    return AppSettings()


def save_settings(settings: AppSettings, settings_path: Path | None = None) -> Path:
    path = settings_path or AppPaths.from_root().settings_json
    path.parent.mkdir(parents=True, exist_ok=True)
    settings.clamp()
    safe_dict = export_settings(settings)
    path.write_text(json.dumps(safe_dict, indent=2), encoding="utf-8")
    return path
