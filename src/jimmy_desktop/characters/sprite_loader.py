"""Hi-Res Sprite Loader with QFileSystemWatcher hot-reload (500ms debounce), off-thread decode & 25MB LRU QPixmap cache."""

from __future__ import annotations

import json
import logging
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from PySide6.QtCore import (
    QFileSystemWatcher,
    QObject,
    QRectF,
    QRunnable,
    QSize,
    Qt,
    QThreadPool,
    QTimer,
    Signal,
)
from PySide6.QtGui import QColor, QFont, QImage, QImageReader, QPainter, QPixmap
from qfluentwidgets import FluentIcon

from jimmy_desktop.characters.registry import get_character_spec, resolve_state_fallback
from jimmy_desktop.config import AppPaths
from jimmy_desktop.ui.glass import PALETTE, UI_FONT_FAMILY, GlassPainter

log = logging.getLogger(__name__)

MAX_PIXMAP_CACHE_BYTES = 12 * 1024 * 1024  # ~12 MB LRU cap (lean RAM budget)


@dataclass
class CharacterPartLayers:
    ears: QPixmap | None = None
    tail: QPixmap | None = None
    hands: QPixmap | None = None
    anchors: dict[str, tuple[float, float]] = field(default_factory=dict)


@dataclass
class LoadedSpriteFrame:
    pixmap: QPixmap | None
    resolved_state: str
    used_fallback: bool
    needs_procedural_eyelid: bool
    mouth_frames: tuple[QPixmap, ...] = ()
    parts: CharacterPartLayers = field(default_factory=CharacterPartLayers)


class PixmapLRUCache:
    """Byte-budgeted LRU cache for pre-scaled DPR-aware QPixmaps."""

    def __init__(self, max_bytes: int = MAX_PIXMAP_CACHE_BYTES) -> None:
        self.max_bytes = max(1024 * 64, int(max_bytes))
        self._items: OrderedDict[tuple, tuple[QPixmap, int]] = OrderedDict()
        self.total_bytes = 0

    @staticmethod
    def _estimate_bytes(pix: QPixmap) -> int:
        return max(1, pix.width() * pix.height() * 4)

    def get(self, key: tuple) -> QPixmap | None:
        hit = self._items.get(key)
        if hit is None:
            return None
        self._items.move_to_end(key)
        return hit[0]

    def put(self, key: tuple, pix: QPixmap) -> None:
        nbytes = self._estimate_bytes(pix)
        if key in self._items:
            _, old_b = self._items.pop(key)
            self.total_bytes -= old_b
        self._items[key] = (pix, nbytes)
        self.total_bytes += nbytes
        while self.total_bytes > self.max_bytes and len(self._items) > 1:
            _, (_, evicted_b) = self._items.popitem(last=False)
            self.total_bytes -= evicted_b
        # If single item itself exceeds budget, still keep only if <= max_bytes
        if self.total_bytes > self.max_bytes and len(self._items) == 1:
            _, (_, evicted_b) = self._items.popitem(last=False)
            self.total_bytes -= evicted_b

    def invalidate_prefix(self, char_id: str) -> None:
        dead = [k for k in self._items if len(k) > 0 and k[0] == char_id]
        for k in dead:
            _, b = self._items.pop(k)
            self.total_bytes -= b

    def evict_except(self, keep_char_id: str) -> int:
        """Evict all cached pixmaps belonging to inactive characters to free RAM on character switch."""
        dead = [k for k in self._items if len(k) > 0 and k[0] != keep_char_id]
        freed = 0
        for k in dead:
            _, b = self._items.pop(k)
            self.total_bytes -= b
            freed += b
        return freed

    def clear(self) -> None:
        self._items.clear()
        self.total_bytes = 0

    def __len__(self) -> int:
        return len(self._items)


class _DecodeSignals(QObject):
    decoded = Signal(tuple, QImage)


class _DecodeWorker(QRunnable):
    def __init__(self, key: tuple, file_path: Path, target_px: tuple[int, int], signals: _DecodeSignals) -> None:
        super().__init__()
        self.key = key
        self.file_path = file_path
        self.target_px = target_px
        self.signals = signals

    def run(self) -> None:
        try:
            img = QImage(str(self.file_path))
            if img.isNull():
                return
            tw, th = self.target_px
            scaled = img.scaled(
                max(1, tw),
                max(1, th),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            self.signals.decoded.emit(self.key, scaled)
        except Exception as exc:
            log.debug("Sprite decode error for %s: %s", self.file_path, exc)


def render_glass_placeholder(
    char_id: str,
    width: int,
    height: int,
    dpr: float = 1.0,
    *,
    display_name: str = "",
    subtitle: str = "Import sprites",
) -> QPixmap:
    """Render an elegant Apple-Glass placeholder card with FluentIcon + accurate character name (ZERO Pillow doodles)."""
    from jimmy_desktop.characters.registry import REGISTRY_BY_ID

    if display_name:
        resolved_name = display_name
    elif char_id in REGISTRY_BY_ID:
        resolved_name = REGISTRY_BY_ID[char_id].display_name
    else:
        resolved_name = (char_id or "Companion").replace("_", " ").replace("-", " ").title()
    dpr_q = max(1.0, float(dpr))
    pw = max(1, int(round(width * dpr_q)))
    ph = max(1, int(round(height * dpr_q)))

    img = QImage(pw, ph, QImage.Format.Format_RGBA8888)
    img.fill(QColor(0, 0, 0, 0))
    img.setDevicePixelRatio(dpr_q)

    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

    pad = 10.0
    card = QRectF(pad, pad, max(32.0, width - 2 * pad), max(32.0, height - 2 * pad))
    GlassPainter.paint_surface(
        p,
        card,
        18.0,
        dpr=dpr_q,
        draw_shadow=False,
        rim_alpha=0.28,
        extra_glow_alpha=0.05,
    )

    # Centered FluentIcon
    icon_sz = max(24, min(42, int(min(card.width(), card.height()) * 0.28)))
    icon = FluentIcon.PEOPLE.icon(color=QColor(PALETTE["cyan"]))
    pm = icon.pixmap(QSize(icon_sz, icon_sz))
    ix = card.center().x() - icon_sz / 2.0
    iy = card.center().y() - icon_sz * 0.85
    p.drawPixmap(int(round(ix)), int(round(iy)), pm)

    # Character name
    p.setPen(QColor(PALETTE["fg"]))
    p.setFont(QFont(UI_FONT_FAMILY, 10, QFont.Weight.DemiBold))
    name_rect = QRectF(card.x() + 8, iy + icon_sz + 8, card.width() - 16, 22)
    p.drawText(name_rect, Qt.AlignmentFlag.AlignCenter, resolved_name)

    # Subtitle hint
    p.setPen(QColor(PALETTE["fg_inactive"]))
    p.setFont(QFont(UI_FONT_FAMILY, 8))
    hint_rect = QRectF(card.x() + 8, name_rect.bottom() + 2, card.width() - 16, 20)
    p.drawText(hint_rect, Qt.AlignmentFlag.AlignCenter, subtitle)

    p.end()
    pix = QPixmap.fromImage(img)
    pix.setDevicePixelRatio(dpr_q)
    return pix


class SpriteLoader(QObject):
    """Loads %APPDATA%\\YukiDesktop\\custom_sprites\\<id>\\*, pre-scales once at DPR, watches with 500ms debounce."""

    sprites_reloaded = Signal(str)

    def __init__(
        self,
        sprites_root: Path | None = None,
        *,
        max_cache_bytes: int = MAX_PIXMAP_CACHE_BYTES,
        enable_watcher: bool = True,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.sprites_root = sprites_root or AppPaths.from_root().custom_sprites_dir
        self.cache = PixmapLRUCache(max_bytes=max_cache_bytes)
        self._missing_logged: set[tuple[str, str]] = set()
        self._pending_keys: set[tuple] = set()

        self._signals = _DecodeSignals()
        self._signals.decoded.connect(self._on_decoded)

        self._watcher: QFileSystemWatcher | None = None
        self._debounce_timer = QTimer(self)
        self._debounce_timer.setSingleShot(True)
        self._debounce_timer.setInterval(500)
        self._debounce_timer.timeout.connect(self._on_reload_debounced)
        self._pending_dirs: set[str] = set()

        if enable_watcher:
            self._init_watcher()

    def _init_watcher(self) -> None:
        try:
            self.sprites_root.mkdir(parents=True, exist_ok=True)
            self._watcher = QFileSystemWatcher(self)
            self._watcher.addPath(str(self.sprites_root))
            for child in self.sprites_root.iterdir():
                if child.is_dir():
                    self._watcher.addPath(str(child))
            self._watcher.directoryChanged.connect(self._on_fs_changed)
            self._watcher.fileChanged.connect(self._on_fs_changed)
        except Exception as exc:
            log.debug("Sprite watcher init skipped: %s", exc)

    def _on_fs_changed(self, path_str: str) -> None:
        p = Path(path_str)
        if p.parent == self.sprites_root and p.is_dir():
            self._pending_dirs.add(p.name)
            if self._watcher is not None and str(p) not in self._watcher.directories():
                self._watcher.addPath(str(p))
        elif p.parent.parent == self.sprites_root:
            self._pending_dirs.add(p.parent.name)
        else:
            self._pending_dirs.add("*")
        self._debounce_timer.start()

    def _on_reload_debounced(self) -> None:
        targets = list(self._pending_dirs)
        self._pending_dirs.clear()
        if "*" in targets:
            self.cache.clear()
            self._missing_logged.clear()
            self.sprites_reloaded.emit("*")
            return
        for cid in targets:
            self.cache.invalidate_prefix(cid)
            self._missing_logged = {k for k in self._missing_logged if k[0] != cid}
            self.sprites_reloaded.emit(cid)

    def _on_decoded(self, key: tuple, qimg: QImage) -> None:
        self._pending_keys.discard(key)
        dpr = float(key[4]) if len(key) >= 5 else 1.0
        pix = QPixmap.fromImage(qimg)
        pix.setDevicePixelRatio(dpr)
        self.cache.put(key, pix)
        self.sprites_reloaded.emit(str(key[0]))

    def _resolve_file(self, char_id: str, state: str) -> tuple[Path | None, str]:
        char_dir = self.sprites_root / char_id
        if not char_dir.exists():
            return None, "idle"
        chain = resolve_state_fallback(state)
        for st in chain:
            if st == "blink":
                for cand in (char_dir / "blink.png", char_dir / "idle_blink.png"):
                    if cand.exists():
                        return cand, "blink"
            cand = char_dir / f"{st}.png"
            if cand.exists():
                return cand, st
        return None, "idle"

    def _load_sync_or_queue(
        self,
        char_id: str,
        tag: str,
        file_path: Path,
        width: int,
        height: int,
        dpr: float,
        *,
        async_decode: bool = False,
    ) -> QPixmap | None:
        dpr_q = round(max(1.0, float(dpr)), 2)
        key = (char_id, tag, int(width), int(height), dpr_q)
        cached = self.cache.get(key)
        if cached is not None:
            return cached

        tw = max(1, int(round(width * dpr_q)))
        th = max(1, int(round(height * dpr_q)))
        if async_decode:
            if key not in self._pending_keys:
                self._pending_keys.add(key)
                QThreadPool.globalInstance().start(_DecodeWorker(key, file_path, (tw, th), self._signals))
            return None

        img = QImage()
        reader = QImageReader(str(file_path))
        orig_sz = reader.size()
        if orig_sz.isValid() and (orig_sz.width() > tw or orig_sz.height() > th):
            reader.setScaledSize(orig_sz.scaled(QSize(max(1, tw), max(1, th)), Qt.AspectRatioMode.KeepAspectRatio))
            img = reader.read()
        if img.isNull():
            img = QImage(str(file_path))
            if img.isNull():
                return None
            img = img.scaled(tw, th, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        pix = QPixmap.fromImage(img)
        pix.setDevicePixelRatio(dpr_q)
        self.cache.put(key, pix)
        return pix

    def get_frame(
        self,
        char_id: str,
        state: str,
        width: int,
        height: int,
        dpr: float = 1.0,
        *,
        async_decode: bool = False,
    ) -> LoadedSpriteFrame:
        """Load pre-scaled DPR sprite (plus optional mouth_0..3 & part layers) or return None pixmap for glass placeholder."""
        target_path, resolved_state = self._resolve_file(char_id, state)
        if target_path is None:
            log_key = (char_id, state)
            if log_key not in self._missing_logged:
                self._missing_logged.add(log_key)
                log.info("No sprite PNG for %s/%s in %s — showing glass placeholder.", char_id, state, self.sprites_root)
            return LoadedSpriteFrame(
                pixmap=None,
                resolved_state=resolved_state,
                used_fallback=True,
                needs_procedural_eyelid=False,
            )

        pix = self._load_sync_or_queue(
            char_id, f"state:{resolved_state}", target_path, width, height, dpr, async_decode=async_decode
        )

        # Optional mouth frames <state>_mouth_0..3.png
        mouths: list[QPixmap] = []
        char_dir = self.sprites_root / char_id
        for idx in range(4):
            mp = char_dir / f"{resolved_state}_mouth_{idx}.png"
            if mp.exists():
                m_pix = self._load_sync_or_queue(
                    char_id, f"mouth:{resolved_state}:{idx}", mp, width, height, dpr, async_decode=False
                )
                if m_pix is not None:
                    mouths.append(m_pix)

        # Optional part layers + parts.json anchors
        parts = CharacterPartLayers()
        parts_json = char_dir / "parts.json"
        if parts_json.exists():
            try:
                raw_anchors = json.loads(parts_json.read_text(encoding="utf-8"))
                if isinstance(raw_anchors, dict):
                    for part_name, pt in raw_anchors.items():
                        if isinstance(pt, (list, tuple)) and len(pt) == 2:
                            parts.anchors[str(part_name)] = (float(pt[0]), float(pt[1]))
            except Exception:
                pass
        for part_name in ("ears", "tail", "hands"):
            pp = char_dir / f"{part_name}.png"
            if pp.exists():
                p_pix = self._load_sync_or_queue(
                    char_id, f"part:{part_name}", pp, width, height, dpr, async_decode=False
                )
                setattr(parts, part_name, p_pix)

        needs_eyelid = (state == "blink" and resolved_state != "blink")
        return LoadedSpriteFrame(
            pixmap=pix,
            resolved_state=resolved_state,
            used_fallback=(resolved_state != state),
            needs_procedural_eyelid=needs_eyelid,
            mouth_frames=tuple(mouths),
            parts=parts,
        )

    def evict_inactive(self, active_char_id: str) -> int:
        """Release cached QPixmaps for all inactive characters to keep steady RSS low."""
        return self.cache.evict_except(active_char_id)

    def stop(self) -> None:
        self._debounce_timer.stop()
        if self._watcher is not None:
            try:
                dirs = self._watcher.directories()
                if dirs:
                    self._watcher.removePaths(dirs)
                files = self._watcher.files()
                if files:
                    self._watcher.removePaths(files)
            except Exception:
                pass
