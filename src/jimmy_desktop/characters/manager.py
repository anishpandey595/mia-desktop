"""Lean Character Manager centered on Mia (3-layer hybrid anime companion) + optional custom PNG sprites."""

from __future__ import annotations

import gc
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image
from PySide6.QtGui import QPixmap, QPixmapCache

from jimmy_desktop.characters.registry import (
    CHARACTER_REGISTRY,
    CHARACTER_STATES,
    CUTIEPIE_CHAR_ID,
    MIA_CHAR_ID,
    REGISTRY_BY_ID,
    CharacterSpec,
    get_character_spec,
    resolve_state_fallback,
)
from jimmy_desktop.characters.sprite_loader import LoadedSpriteFrame, SpriteLoader, render_glass_placeholder
from jimmy_desktop.config import CHARACTER_ORDER, CHARACTERS_DIR, AppPaths

log = logging.getLogger(__name__)


class CharacterPackError(Exception):
    """Raised when a character manifest is invalid or violates path-safety rules."""


def clean_speaker_name(display_name: str, char_id: str = "") -> str:
    """Return a natural conversational speaker label (always 'Mia' for the built-in companion)."""
    raw = (display_name or "").strip()
    if raw.endswith(" (Live2D)"):
        raw = raw[: -len(" (Live2D)")].strip()
    if raw:
        if raw.lower() in ("cutiepie", "yuki"):
            return "Mia"
        return raw
    cid = (char_id or "").strip().lower()
    if cid in ("", MIA_CHAR_ID, "yuki"):
        return "Mia"
    return cid.replace("_", " ").replace("-", " ").title()


def validate_safe_asset_path(pack_dir: Path, rel_path: str) -> Path:
    """Reject absolute paths, '..' traversal, or escapes outside pack_dir."""
    if not rel_path or Path(rel_path).is_absolute():
        raise CharacterPackError(f"Unsafe absolute asset path: '{rel_path}'")
    if ".." in Path(rel_path).parts:
        raise CharacterPackError(f"Path traversal rejected: '{rel_path}'")
    resolved_root = pack_dir.resolve()
    resolved_target = (pack_dir / rel_path).resolve()
    try:
        resolved_target.relative_to(resolved_root)
    except ValueError as exc:
        raise CharacterPackError(f"Asset escapes pack directory: '{rel_path}'") from exc
    return resolved_target


@dataclass
class CharacterManifest:
    pack_id: str
    name: str
    persona: str
    voice_id: str
    scale: float
    locomotion: str
    states: dict[str, list[str]] = field(default_factory=dict)
    pack_dir: Path | None = None

    @classmethod
    def from_spec(cls, spec: CharacterSpec, pack_dir: Path | None = None) -> "CharacterManifest":
        return cls(
            pack_id=spec.char_id,
            name=spec.display_name,
            persona=spec.persona,
            voice_id=spec.default_voice,
            scale=1.0,
            locomotion="free_roam",
            states={st: [fname] for st, fname in spec.state_files.items()},
            pack_dir=pack_dir,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any], pack_dir: Path) -> "CharacterManifest":
        if not isinstance(data, dict):
            raise CharacterPackError("Manifest must be a JSON object.")
        pack_id = str(data.get("pack_id") or pack_dir.name).strip()
        name = str(data.get("name") or pack_id).strip()
        persona = str(data.get("persona") or "Friendly Hinglish desktop buddy.").strip()
        voice_id = str(data.get("voice_id") or "en-IN-NeerjaNeural").strip()
        scale = max(0.5, min(2.0, float(data.get("scale", 1.0))))
        locomotion = str(data.get("locomotion") or "free_roam").strip()
        if locomotion not in ("free_roam", "perch", "float"):
            locomotion = "free_roam"

        raw_states = data.get("states") or {}
        if not isinstance(raw_states, dict):
            raise CharacterPackError("'states' must be a mapping.")

        validated_states: dict[str, list[str]] = {}
        for st, files in raw_states.items():
            if not isinstance(files, list):
                continue
            safe_files: list[str] = []
            for rel in files:
                validate_safe_asset_path(pack_dir, str(rel))
                safe_files.append(str(rel))
            if safe_files:
                validated_states[str(st)] = safe_files

        return cls(
            pack_id=pack_id,
            name=name,
            persona=persona,
            voice_id=voice_id,
            scale=scale,
            locomotion=locomotion,
            states=validated_states,
            pack_dir=pack_dir,
        )


class CharacterManager:
    """Manages Mia (primary built-in hybrid anime companion) and any optional custom PNG packs."""

    def __init__(
        self,
        characters_dir: Path | None = None,
        active_id: str = MIA_CHAR_ID,
        *,
        custom_sprites_dir: Path | None = None,
        enable_watcher: bool = False,
    ) -> None:
        self.characters_dir = characters_dir or CHARACTERS_DIR
        self.custom_sprites_dir = custom_sprites_dir or AppPaths.from_root().custom_sprites_dir
        self.sprite_loader = SpriteLoader(self.custom_sprites_dir, enable_watcher=enable_watcher)
        self.packs: dict[str, CharacterManifest] = {}
        self.last_switch_light_mode: bool = False
        self.last_switch_notice: str = ""
        self.last_switch_fps_cap: int = 28
        self.discover()
        if active_id in self.packs:
            self.active_id = active_id
        else:
            self.active_id = MIA_CHAR_ID

    def discover(self) -> dict[str, CharacterManifest]:
        ordered: dict[str, CharacterManifest] = {}
        for spec in CHARACTER_REGISTRY:
            ordered[spec.char_id] = CharacterManifest.from_spec(spec, pack_dir=None)

        # Optional custom PNG sprite packs in %APPDATA%\YukiDesktop\custom_sprites\<slug>\
        if self.custom_sprites_dir and self.custom_sprites_dir.exists():
            for child in sorted(self.custom_sprites_dir.iterdir()):
                if not child.is_dir() or child.name in ordered or child.name == "rar_preview":
                    continue
                pngs = sorted(child.glob("*.png"))
                if not pngs:
                    continue
                slug = child.name.strip()
                pretty = slug.replace("_", " ").replace("-", " ").title()
                ordered[slug] = CharacterManifest(
                    pack_id=slug,
                    name=pretty,
                    persona=f"Custom imported companion ({pretty}).",
                    voice_id="en-IN-NeerjaNeural",
                    scale=1.0,
                    locomotion="free_roam",
                    states={p.stem.lower(): [p.name] for p in pngs},
                    pack_dir=child,
                )

        # Optionally include extra valid packs from characters_dir if present
        if self.characters_dir and self.characters_dir.exists():
            for child in sorted(self.characters_dir.iterdir()):
                manifest_path = child / "manifest.json"
                if child.is_dir() and manifest_path.exists():
                    try:
                        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
                        manifest = CharacterManifest.from_dict(raw, child)
                        if manifest.pack_id not in ordered:
                            ordered[manifest.pack_id] = manifest
                    except Exception:
                        continue

        self.packs = ordered
        return ordered

    def has_real_assets(self, char_id: str) -> bool:
        cid = (char_id or "").strip()
        if not cid:
            return False
        if cid == MIA_CHAR_ID:
            return True
        for folder in (self.custom_sprites_dir / cid, self.packs.get(cid).pack_dir if cid in self.packs else None):
            if folder is not None and folder.exists() and any(folder.glob("*.png")):
                return True
        return False

    def list_ready_and_hidden(self) -> tuple[list[str], list[tuple[str, str]]]:
        ready: list[str] = []
        hidden: list[tuple[str, str]] = []
        for cid, pack in self.packs.items():
            if self.has_real_assets(cid):
                ready.append(cid)
            else:
                hidden.append((cid, f"{pack.name}: missing PNG sprites"))
        return ready, hidden

    def get_display_name(self, char_id: str | None = None) -> str:
        cid = (char_id or self.active_id).strip()
        if cid in ("", MIA_CHAR_ID):
            return "Mia"
        pack = self.packs.get(cid)
        if pack is not None:
            return pack.name
        if cid in REGISTRY_BY_ID:
            return REGISTRY_BY_ID[cid].display_name
        return cid.replace("_", " ").replace("-", " ").title()

    def get_speaker_name(self, char_id: str | None = None) -> str:
        cid = (char_id or self.active_id).strip()
        return clean_speaker_name(self.get_display_name(cid), cid)

    @property
    def active_pack(self) -> CharacterManifest | None:
        return self.packs.get(self.active_id)

    @property
    def active_spec(self) -> CharacterSpec:
        return get_character_spec(self.active_id)

    def ordered_ids(self) -> list[str]:
        return list(self.packs.keys())

    def cycle_next(self, *, include_extras: bool = False) -> CharacterManifest | None:
        ids = self.ordered_ids() if include_extras else [cid for cid in CHARACTER_ORDER if cid in self.packs]
        if not ids:
            ids = self.ordered_ids()
        if not ids:
            return None
        if self.active_id not in ids:
            return self.hot_swap(ids[0])
        nxt = ids[(ids.index(self.active_id) + 1) % len(ids)]
        return self.hot_swap(nxt)

    def release_inactive_caches(self, keep_id: str | None = None) -> int:
        active = (keep_id or self.active_id).strip()
        freed = self.sprite_loader.evict_inactive(active)
        QPixmapCache.clear()
        if freed > 0:
            gc.collect()
        return freed

    def hot_swap(self, pack_id: str, *, requested_quality: str = "med") -> CharacterManifest:
        _ = requested_quality
        if pack_id not in self.packs:
            self.discover()
        if pack_id not in self.packs:
            raise CharacterPackError(f"Character pack '{pack_id}' not found.")
        if self.active_id != pack_id:
            self.release_inactive_caches(pack_id)
            gc.collect()
        self.active_id = pack_id
        return self.packs[pack_id]

    def get_sprite_frame(
        self,
        state: str,
        width: int,
        height: int,
        dpr: float = 1.0,
        *,
        async_decode: bool = False,
    ) -> LoadedSpriteFrame:
        return self.sprite_loader.get_frame(
            self.active_id,
            state,
            width,
            height,
            dpr=dpr,
            async_decode=async_decode,
        )

    def get_pixmap_or_placeholder(
        self,
        state: str,
        width: int,
        height: int,
        dpr: float = 1.0,
    ) -> tuple[QPixmap, LoadedSpriteFrame]:
        if self.active_id == CUTIEPIE_CHAR_ID:
            try:
                from jimmy_desktop.ui.yuki_companion import render_cutiepie_preview_pixmap

                prefer_portrait = int(width) <= 96 and int(height) <= 96
                pix = render_cutiepie_preview_pixmap(
                    width,
                    height,
                    dpr=dpr,
                    mood=state,
                    prefer_portrait=prefer_portrait,
                )
            except Exception:
                pix = None
            if pix is not None and not pix.isNull():
                return pix, LoadedSpriteFrame(
                    pixmap=pix,
                    resolved_state=state,
                    used_fallback=False,
                    needs_procedural_eyelid=False,
                )
        frame = self.get_sprite_frame(state, width, height, dpr=dpr)
        if frame.pixmap is not None and not frame.pixmap.isNull():
            return frame.pixmap, frame
        disp = self.get_display_name(self.active_id)
        return render_glass_placeholder(
            self.active_id,
            width,
            height,
            dpr=dpr,
            display_name=disp,
            subtitle="Mia Companion" if self.active_id == MIA_CHAR_ID else "Custom sprites",
        ), frame

    def get_frame_image(self, state: str, frame_idx: int = 0, size: int = 112) -> Image.Image:
        _ = frame_idx
        for st in resolve_state_fallback(state):
            candidate = self.custom_sprites_dir / self.active_id / f"{st}.png"
            if candidate.exists():
                try:
                    img = Image.open(candidate).convert("RGBA")
                    if img.size != (size, size):
                        img = img.resize((size, size), Image.Resampling.LANCZOS)
                    return img
                except Exception:
                    pass
        return Image.new("RGBA", (size, size), (0, 0, 0, 0))
