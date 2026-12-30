"""Authentic PySide6-Fluent-Widgets 3-Tab Studio Pages: Mia Hub, Voice, and Settings.

Uses native qfluentwidgets CardWidget, Pivot, SegmentedWidget, SettingCardGroup, ComboBox,
SwitchButton, Slider, LineEdit, TableWidget, ListWidget — zero hand-rolled QSS overlap,
zero Win32 blur APIs, and 100% preservation of existing LongTermMemory storage logic.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

import psutil
from PySide6.QtCore import QObject, QRectF, QRunnable, QSize, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QProgressBar,
    QStackedWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    BodyLabel,
    CardWidget,
    ComboBox,
    EditableComboBox,
    FluentIcon,
    InfoBar,
    InfoBarPosition,
    LineEdit,
    ListWidget,
    MessageBox,
    PasswordLineEdit,
    Pivot,
    PrimaryPushButton,
    PushButton,
    ScrollArea,
    SegmentedWidget,
    Slider,
    SubtitleLabel,
    SwitchButton,
    TableWidget,
    TextEdit,
    TitleLabel,
    ToolButton,
    isDarkTheme,
)

from jimmy_desktop.brain.llm_client import MultiProviderLLMClient
from jimmy_desktop.brain.local_replies import LocalReplyEngine
from jimmy_desktop.brain.router import LocalIntentRouter
from jimmy_desktop.characters.manager import CharacterManager
from jimmy_desktop.characters.registry import MIA_CHAR_ID
from jimmy_desktop.config import (
    DEFAULT_GEMINI_LIVE_MODEL,
    DEFAULT_GEMINI_LIVE_MODELS,
    DEFAULT_MODELS,
    DEFAULT_STANDARD_MODEL_OPTIONS,
    AppSettings,
    export_settings,
    save_settings,
)
from jimmy_desktop.core.state_bus import CompanionStateBus
from jimmy_desktop.security.vault import SecretVault
from jimmy_desktop.system.autostart import disable_autostart, enable_autostart, is_autostart_enabled
from jimmy_desktop.system.build_info import APP_VERSION, BUILD_ID
from jimmy_desktop.system.reminders import ReminderManager
from jimmy_desktop.ui.glass import PALETTE
from jimmy_desktop.voice.hinglish_guard import enforce_hinglish_only


class _PageScrollArea(ScrollArea):
    def on_activated(self) -> None:
        w = self.widget()
        if w is not None and hasattr(w, "on_activated"):
            w.on_activated()

    def on_deactivated(self) -> None:
        w = self.widget()
        if w is not None and hasattr(w, "on_deactivated"):
            w.on_deactivated()

    def release_resources(self) -> None:
        w = self.widget()
        if w is not None and hasattr(w, "release_resources"):
            w.release_resources()


def _make_scroll_page(inner: QWidget) -> ScrollArea:
    scroll = _PageScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setStyleSheet("ScrollArea { background: transparent; border: none; }")
    inner.setStyleSheet("background: transparent;")
    scroll.setWidget(inner)
    return scroll


class _StudioPageBase(QWidget):
    def on_activated(self) -> None:
        pass

    def on_deactivated(self) -> None:
        pass

    def release_resources(self) -> None:
        self.on_deactivated()


class _WorkerSig(QObject):
    done = Signal(object)


class _CallableWorker(QRunnable):
    def __init__(self, fn: Callable[[], Any], sig: _WorkerSig) -> None:
        super().__init__()
        self.fn = fn
        self.sig = sig

    def run(self) -> None:
        try:
            res = self.fn()
        except Exception as exc:
            res = {"error": str(exc)}
        self.sig.done.emit(res)


class _MiaPreviewCanvas(QWidget):
    """Lightweight animated Mia preview canvas (10 FPS only while Studio page is visible)."""

    def __init__(self, char_manager: CharacterManager, state_bus: CompanionStateBus, parent=None) -> None:
        super().__init__(parent)
        self.char_manager = char_manager
        self.state_bus = state_bus
        self.setFixedSize(136, 158)
        self._engine: Any = None
        self._renderer: Any = None
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.CoarseTimer)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self._tick)

    def _ensure_renderer(self) -> bool:
        if self._renderer is not None and self._engine is not None:
            return True
        try:
            from jimmy_desktop.core.motion_engine import YukiMotionEngine
            from jimmy_desktop.ui.yuki_companion import DEFAULT_ASSETS_DIR, YukiHybridRenderer, get_shared_yuki_bank

            if (DEFAULT_ASSETS_DIR / "manifest.json").exists():
                bank = get_shared_yuki_bank(DEFAULT_ASSETS_DIR, display_height=240, dpr=1.0)
                if bank.loaded:
                    self._engine = YukiMotionEngine(seed=7, auto_idle=False)
                    self._engine.set_pose("stand")
                    self._renderer = YukiHybridRenderer(bank)
                    return True
        except Exception:
            pass
        return False

    def start_preview(self) -> None:
        if not self._timer.isActive():
            self._timer.start()

    def stop_preview(self) -> None:
        self._timer.stop()

    def _tick(self) -> None:
        if self._engine is not None:
            self._engine.set_mood(self.state_bus.mood)
            self._engine.set_audio_rms(
                self.state_bus.audio_rms,
                is_speaking=(self.state_bus.voice_activity == "speaking"),
            )
            self._engine.step(0.100)
        self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        if self._ensure_renderer():
            snap = self._engine.step(0.016)
            self._renderer.render(
                p,
                QRectF(4.0, 4.0, float(self.width() - 8), float(self.height() - 8)),
                snap,
                clip_bottom_px=0,
            )
            return
        pix, _ = self.char_manager.get_pixmap_or_placeholder(
            self.state_bus.mood, self.width() - 8, self.height() - 8, dpr=1.0
        )
        ox = max(0, (self.width() - pix.width()) // 2)
        oy = max(0, (self.height() - pix.height()) // 2)
        p.drawPixmap(ox, oy, pix)


class _WaveformMeter(QWidget):
    """Live RMS input/output level meter with peak hold."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setFixedHeight(32)
        self._rms = 0.0
        self._peak = 0.0
        self._history: list[float] = [0.0] * 32

    def set_rms(self, rms: float) -> None:
        val = max(0.0, min(1.0, float(rms)))
        self._rms = val
        self._peak = max(val, self._peak * 0.96)
        self._history.pop(0)
        self._history.append(val)
        self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        r = QRectF(self.rect())
        if isDarkTheme():
            p.setBrush(QColor(255, 255, 255, 10))
            p.setPen(QPen(QColor(255, 255, 255, 28), 1.0))
        else:
            p.setBrush(QColor(0, 0, 0, 8))
            p.setPen(QPen(QColor(0, 0, 0, 28), 1.0))
        p.drawRoundedRect(r.adjusted(0.5, 0.5, -0.5, -0.5), 8.0, 8.0)

        bars = len(self._history)
        text_w = 122.0
        meter_w = max(40.0, r.width() - text_w - 14.0)
        bw = meter_w / bars
        for i, level in enumerate(self._history):
            bh = max(3.0, level * (r.height() - 10.0))
            col = QColor(PALETTE["cyan"] if level < 0.65 else (PALETTE["amber"] if level < 0.85 else PALETTE["violet"]))
            p.setBrush(col)
            p.setPen(Qt.PenStyle.NoPen)
            p.drawRoundedRect(QRectF(6.0 + i * bw, (r.height() - bh) / 2.0, max(2.0, bw - 2.0), bh), 1.5, 1.5)

        p.setPen(QColor("#9CA3AF" if isDarkTheme() else "#4B5563"))
        p.drawText(
            QRectF(r.right() - text_w, 0.0, text_w - 8.0, r.height()),
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
            f"RMS {int(self._rms * 100):02d}% | Pk {int(self._peak * 100):02d}%",
        )


# ==============================================================================
# Tab 1: Mia Hub (Top Strip + Left Companion Card + Right Pivot: Chat | Memories | Reminders)
# ==============================================================================
class MiaHubPage(_StudioPageBase):
    """Cherry Studio / AIRI-inspired Mia Home Hub built with native Fluent CardWidget & Pivot."""

    command_submitted = Signal(str)
    pose_requested = Signal(str)
    stop_requested = Signal()
    open_api_vault_requested = Signal()

    def __init__(
        self,
        settings: AppSettings,
        state_bus: CompanionStateBus,
        char_manager: CharacterManager,
        *,
        vault: SecretVault | None = None,
        brain: Any = None,
        long_term_memory: Any = None,
        reminder_manager: ReminderManager | None = None,
    ) -> None:
        super().__init__()
        self.settings = settings
        self.state_bus = state_bus
        self.char_manager = char_manager
        self.vault = vault
        self.brain = brain
        self.long_term_memory = long_term_memory
        self.reminder_manager = reminder_manager or ReminderManager()

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 16, 20, 16)
        root.setSpacing(12)

        # ---- First-Run Onboarding Banner (auto-hidden once any API key is saved in DPAPI Vault) ----
        self.onboarding_card = CardWidget(self)
        ob_row = QHBoxLayout(self.onboarding_card)
        ob_row.setContentsMargins(14, 10, 14, 10)
        ob_row.setSpacing(12)
        self.onboarding_lbl = BodyLabel(
            "Welcome to Mia! Add your own Gemini API key (AIza... or AQ....) in Settings -> AI & Keys to start Live Voice & Desktop Control.",
            self.onboarding_card,
        )
        self.onboarding_lbl.setWordWrap(True)
        self.btn_open_api_vault = PrimaryPushButton("Open API Vault", self.onboarding_card)
        self.btn_open_api_vault.clicked.connect(self.open_api_vault_requested.emit)
        ob_row.addWidget(self.onboarding_lbl, 1)
        ob_row.addWidget(self.btn_open_api_vault, 0)
        root.addWidget(self.onboarding_card)
        self.refresh_onboarding_banner()

        # ---- Top Strip CardWidget (Model selector, Approval badge, Mic toggle, Stop Esc) ----
        top_strip = CardWidget(self)
        ts = QHBoxLayout(top_strip)
        ts.setContentsMargins(14, 10, 14, 10)
        ts.setSpacing(10)

        self.header_model_combo = ComboBox(top_strip)
        self.header_model_combo.setMinimumWidth(185)
        self._model_choices = [
            ("Gemini 4 Live", "gemini-4-live"),
            ("Gemini 3.8 Live", "gemini-3.8-live"),
            ("Gemini 2.5 Native", "gemini-2.5-flash-native-audio-preview-12-2025"),
            ("Standard Voice", "__standard__"),
        ]
        for disp, _val in self._model_choices:
            self.header_model_combo.addItem(disp)
        self._sync_header_model_combo()
        self.header_model_combo.currentIndexChanged.connect(self._on_header_model_changed)
        ts.addWidget(self.header_model_combo)

        ts.addStretch(1)

        self.btn_mode_pill = PushButton("Hands-free", top_strip)
        self.btn_mode_pill.setToolTip("Cycle Approval Mode (Hands-free / Sensitive / All)")
        self.btn_mode_pill.clicked.connect(self._cycle_approval_mode)
        ts.addWidget(self.btn_mode_pill)

        self.btn_mic_pill = PushButton("Mic off", top_strip)
        self.btn_mic_pill.setIcon(FluentIcon.MICROPHONE)
        self.btn_mic_pill.clicked.connect(lambda: self.state_bus.set_voice_on(not self.state_bus.voice_on))
        ts.addWidget(self.btn_mic_pill)

        self.btn_stop_esc = PushButton("■ Stop (Esc)", top_strip)
        self.btn_stop_esc.clicked.connect(self.stop_requested.emit)
        ts.addWidget(self.btn_stop_esc)
        root.addWidget(top_strip)

        # ---- 2-Column Main Split ----
        split = QHBoxLayout()
        split.setSpacing(14)

        # Left Column: Mia Companion Card (~265 px)
        mia_card = CardWidget(self)
        mia_card.setFixedWidth(266)
        ml = QVBoxLayout(mia_card)
        ml.setContentsMargins(16, 14, 16, 14)
        ml.setSpacing(10)

        self.preview = _MiaPreviewCanvas(self.char_manager, self.state_bus, mia_card)
        ml.addWidget(self.preview, 0, Qt.AlignmentFlag.AlignHCenter)

        self.mia_status_lbl = BodyLabel("Mia · Ready", mia_card)
        self.mia_status_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        ml.addWidget(self.mia_status_lbl)

        pose_grid = QGridLayout()
        pose_grid.setSpacing(6)
        self.pose_buttons: dict[str, PushButton] = {}
        for idx, (lbl, cmd) in enumerate((("Wave", "wave"), ("Sit", "sit"), ("Walk", "walk"), ("Sleep", "sleep"))):
            b = PushButton(lbl, mia_card)
            b.clicked.connect(lambda _c=False, c=cmd: self.pose_requested.emit(c))
            pose_grid.addWidget(b, idx // 2, idx % 2)
            self.pose_buttons[cmd] = b
        ml.addLayout(pose_grid)

        # Live Mood Percentage Bars
        self.mood_bars: dict[str, QProgressBar] = {}
        self.mood_labels: dict[str, BodyLabel] = {}
        self._mood_titles: dict[str, str] = {
            "energy": "Energy",
            "affection": "Affection",
            "annoyance": "Annoyance",
        }
        for bkey, btitle, bcolor, bdef in (
            ("energy", "Energy", "#5AC8FA", 80),
            ("affection", "Affection", "#FF6B9D", 55),
            ("annoyance", "Annoyance", "#FF9F43", 0),
        ):
            row_m = QHBoxLayout()
            row_m.setSpacing(8)
            mlbl = BodyLabel(f"{btitle} {bdef}%", mia_card)
            mlbl.setMinimumWidth(94)
            bar = QProgressBar(mia_card)
            bar.setRange(0, 100)
            bar.setValue(bdef)
            bar.setTextVisible(False)
            bar.setFixedHeight(6)
            bar.setStyleSheet(
                "QProgressBar { background: rgba(148,163,184,0.22); border-radius: 3px; border: none; }"
                f"QProgressBar::chunk {{ background: {bcolor}; border-radius: 3px; }}"
            )
            row_m.addWidget(mlbl)
            row_m.addWidget(bar, 1)
            ml.addLayout(row_m)
            self.mood_labels[bkey] = mlbl
            self.mood_bars[bkey] = bar

        # Studio-Only Mia Size Slider (60% - 150%) + Reset 100%
        cur_pct = int(round(getattr(self.state_bus, "mia_scale", getattr(self.settings, "mia_scale", 1.0)) * 100))
        cur_pct = max(60, min(150, cur_pct))
        size_hdr = QHBoxLayout()
        self.size_lbl = BodyLabel(f"Size: {cur_pct}%", mia_card)
        self.btn_size_reset = PushButton("Reset 100%", mia_card)
        self.btn_size_reset.clicked.connect(lambda: self._apply_mia_size_pct(100))
        size_hdr.addWidget(self.size_lbl)
        size_hdr.addStretch(1)
        size_hdr.addWidget(self.btn_size_reset)
        ml.addLayout(size_hdr)

        self.mia_size_slider = Slider(mia_card)
        self.mia_size_slider.setOrientation(Qt.Orientation.Horizontal)
        self.mia_size_slider.setRange(60, 150)
        self.mia_size_slider.setValue(cur_pct)
        self.mia_size_slider.valueChanged.connect(self._on_size_slider_changed)
        ml.addWidget(self.mia_size_slider)

        self.roam_combo = ComboBox(mia_card)
        self.roam_combo.addItems(["Free Roam", "Stay"])
        self.roam_combo.setCurrentIndex(0 if self.state_bus.behavior == "FREE_ROAM" else 1)
        self.roam_combo.currentIndexChanged.connect(self._on_roam_changed)
        ml.addWidget(self.roam_combo)

        self.auto_dodge_sw = SwitchButton(mia_card)
        self.auto_dodge_sw.setOnText("Dodge: ON")
        self.auto_dodge_sw.setOffText("Dodge: OFF")
        self.auto_dodge_sw.setChecked(bool(self.state_bus.auto_dodge_enabled))
        self.auto_dodge_sw.checkedChanged.connect(self._on_auto_dodge_toggled)
        ml.addWidget(self.auto_dodge_sw)
        ml.addStretch(1)
        split.addWidget(mia_card, 0)

        # Right Column: Workspace CardWidget with Native Pivot (Chat | Memories | Reminders)
        ws_card = CardWidget(self)
        wl = QVBoxLayout(ws_card)
        wl.setContentsMargins(16, 12, 16, 14)
        wl.setSpacing(10)

        piv_row = QHBoxLayout()
        self.workspace_pivot = Pivot(ws_card)
        self.workspace_pivot.addItem("chat", "Chat", onClick=lambda: self._on_workspace_tab("chat"))
        self.workspace_pivot.addItem("memories", "Memories", onClick=lambda: self._on_workspace_tab("memories"))
        self.workspace_pivot.addItem("reminders", "Reminders", onClick=lambda: self._on_workspace_tab("reminders"))
        self.workspace_pivot.setCurrentItem("chat")
        piv_row.addWidget(self.workspace_pivot)
        piv_row.addStretch(1)
        self.btn_hey_mia_link = PushButton("", ws_card)
        self.btn_hey_mia_link.clicked.connect(self._toggle_hey_mia)
        piv_row.addWidget(self.btn_hey_mia_link)
        wl.addLayout(piv_row)

        self.workspace_stack = QStackedWidget(ws_card)

        # Sub-tab 1: Chat
        chat_w = QWidget(ws_card)
        cl = QVBoxLayout(chat_w)
        cl.setContentsMargins(0, 4, 0, 0)
        cl.setSpacing(10)

        self.chat_log = ListWidget(chat_w)
        self.chat_log.setMinimumHeight(240)
        cl.addWidget(self.chat_log, 1)

        chips_row = QHBoxLayout()
        chips_row.setSpacing(8)
        self.quick_chips: list[PushButton] = []
        for label, cmd in (
            ("Open Notepad", "open notepad"),
            ("Search YouTube", "open youtube"),
        ):
            chip = PushButton(label, chat_w)
            chip.clicked.connect(lambda _c=False, c=cmd: self.command_submitted.emit(c))
            chips_row.addWidget(chip)
            self.quick_chips.append(chip)
        chips_row.addStretch(1)
        cl.addLayout(chips_row)

        in_row = QHBoxLayout()
        in_row.setSpacing(8)
        self.chat_in = LineEdit(chat_w)
        self.chat_in.setPlaceholderText("Ask Mia anything or give a desktop command...")
        self.chat_in.setClearButtonEnabled(True)
        self.chat_in.returnPressed.connect(self._send_chat)
        self.btn_chat_mic = ToolButton(FluentIcon.MICROPHONE, chat_w)
        self.btn_chat_mic.setIconSize(QSize(16, 16))
        self.btn_chat_mic.setToolTip("Start/Stop Voice")
        self.btn_chat_mic.clicked.connect(lambda: self.state_bus.set_voice_on(not self.state_bus.voice_on))
        self.btn_chat_send = PrimaryPushButton("Send", chat_w)
        self.btn_chat_send.clicked.connect(self._send_chat)
        in_row.addWidget(self.chat_in, 1)
        in_row.addWidget(self.btn_chat_mic)
        in_row.addWidget(self.btn_chat_send)
        cl.addLayout(in_row)
        self.workspace_stack.addWidget(chat_w)

        # Sub-tab 2: Memories (UNTOUCHED LongTermMemory storage logic)
        mem_w = QWidget(ws_card)
        ml_mem = QVBoxLayout(mem_w)
        ml_mem.setContentsMargins(0, 4, 0, 0)
        ml_mem.setSpacing(8)

        mr = QHBoxLayout()
        self.mem_add_in = LineEdit(mem_w)
        self.mem_add_in.setPlaceholderText("Add a fact for Mia to remember...")
        btn_madd = PrimaryPushButton("Remember", mem_w)
        btn_madd.clicked.connect(self._add_memory)
        self.btn_edit_memory = PushButton("Edit Core Memory", mem_w)
        self.btn_edit_memory.clicked.connect(self._open_core_memory_dialog)
        btn_mclear = PushButton("Clear", mem_w)
        btn_mclear.clicked.connect(self._confirm_clear_memory)
        mr.addWidget(self.mem_add_in, 1)
        mr.addWidget(btn_madd)
        mr.addWidget(self.btn_edit_memory)
        mr.addWidget(btn_mclear)
        ml_mem.addLayout(mr)

        self.mem_table = TableWidget(mem_w)
        self.mem_table.setColumnCount(3)
        self.mem_table.setHorizontalHeaderLabels(["Role", "Content", "Created"])
        hdr_m = self.mem_table.horizontalHeader()
        hdr_m.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        self.mem_table.setColumnWidth(0, 84)
        hdr_m.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        hdr_m.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        self.mem_table.setColumnWidth(2, 150)
        self.mem_table.setMinimumHeight(240)
        ml_mem.addWidget(self.mem_table, 1)
        self.workspace_stack.addWidget(mem_w)

        # Sub-tab 3: Reminders (System-clock ReminderManager)
        rem_w = QWidget(ws_card)
        rl = QVBoxLayout(rem_w)
        rl.setContentsMargins(0, 4, 0, 0)
        rl.setSpacing(8)

        r_in_row = QHBoxLayout()
        self.rem_add_in = LineEdit(rem_w)
        self.rem_add_in.setPlaceholderText('e.g. "5 baje medicine yaad dila dena" or "in 10 minutes check build"')
        self.rem_add_in.returnPressed.connect(self._add_reminder_from_input)
        btn_r_add = PrimaryPushButton("Add Reminder", rem_w)
        btn_r_add.clicked.connect(self._add_reminder_from_input)
        r_in_row.addWidget(self.rem_add_in, 1)
        r_in_row.addWidget(btn_r_add)
        rl.addLayout(r_in_row)

        self.rem_table = TableWidget(rem_w)
        self.rem_table.setColumnCount(3)
        self.rem_table.setHorizontalHeaderLabels(["Reminder", "Due Time", "Status"])
        hdr_r = self.rem_table.horizontalHeader()
        hdr_r.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        hdr_r.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        self.rem_table.setColumnWidth(1, 145)
        hdr_r.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        self.rem_table.setColumnWidth(2, 90)
        self.rem_table.setMinimumHeight(220)
        rl.addWidget(self.rem_table, 1)

        r_act_row = QHBoxLayout()
        self.btn_rem_done = PushButton("Mark Done", rem_w)
        self.btn_rem_done.clicked.connect(self._mark_selected_reminder_done)
        self.btn_rem_snooze = PushButton("Snooze 10m", rem_w)
        self.btn_rem_snooze.clicked.connect(self._snooze_selected_reminder)
        self.btn_rem_del = PushButton("Delete", rem_w)
        self.btn_rem_del.clicked.connect(self._delete_selected_reminder)
        r_act_row.addWidget(self.btn_rem_done)
        r_act_row.addWidget(self.btn_rem_snooze)
        r_act_row.addWidget(self.btn_rem_del)
        r_act_row.addStretch(1)
        rl.addLayout(r_act_row)
        self.workspace_stack.addWidget(rem_w)

        wl.addWidget(self.workspace_stack, 1)
        split.addWidget(ws_card, 1)
        root.addLayout(split, 1)

        # Bus connections
        self.state_bus.voice_on_changed.connect(self._sync_status)
        self.state_bus.voice_activity_changed.connect(self._sync_status)
        self.state_bus.desktop_approval_mode_changed.connect(self._sync_mode_pill)
        self.state_bus.gemini_live_model_changed.connect(lambda _m: self._sync_header_model_combo())
        self.state_bus.voice_engine_mode_changed.connect(lambda _e: self._sync_header_model_combo())
        self.state_bus.wake_word_enabled_changed.connect(self._sync_hey_mia_link)
        self.state_bus.mia_scale_changed.connect(self._on_bus_mia_scale_changed)
        self.state_bus.auto_dodge_changed.connect(self._on_bus_dodge_changed)
        self.state_bus.behavior_changed.connect(self._on_bus_behavior_changed)
        self.state_bus.user_transcript_changed.connect(self._on_bus_transcript)
        self.state_bus.assistant_reply_changed.connect(self._on_bus_reply)
        self.state_bus.brain_snapshot_changed.connect(self._sync_brain_bars)

        self._sync_status()
        self._sync_mode_pill(self.state_bus.desktop_approval_mode)
        self._sync_hey_mia_link(bool(self.state_bus.wake_word_enabled))
        init_snap = getattr(self.state_bus, "brain_snapshot", None)
        if isinstance(init_snap, dict) and init_snap:
            self._sync_brain_bars(init_snap)
        elif self.brain is not None and getattr(self.brain, "state", None) is not None:
            st = self.brain.state
            self._sync_brain_bars(
                {
                    "mood_label": getattr(st, "mood_label", "neutral"),
                    "circadian_phase": getattr(st, "circadian_phase", "awake"),
                    "energy": getattr(st, "energy", 80.0),
                    "affection": getattr(st, "affection", 55.0),
                    "annoyance": getattr(st, "annoyance", 0.0),
                }
            )
        self.refresh_memories()
        self.refresh_reminders()

    # -- Top strip handlers --
    def _sync_header_model_combo(self) -> None:
        self.header_model_combo.blockSignals(True)
        if self.state_bus.voice_engine_mode == "standard":
            self.header_model_combo.setCurrentIndex(3)
        else:
            cur_m = (self.state_bus.gemini_live_model or DEFAULT_GEMINI_LIVE_MODEL).strip()
            idx = 0
            for i, (_disp, val) in enumerate(self._model_choices):
                if val == cur_m:
                    idx = i
                    break
            self.header_model_combo.setCurrentIndex(idx)
        self.header_model_combo.blockSignals(False)

    def _on_header_model_changed(self, idx: int) -> None:
        if not (0 <= idx < len(self._model_choices)):
            return
        _disp, val = self._model_choices[idx]
        if val == "__standard__":
            self.settings.voice_engine_mode = "standard"
            self.settings.voice_engine_explicit = True
            self.state_bus.set_voice_engine_mode("standard")
        else:
            self.settings.voice_engine_mode = "gemini_live"
            self.settings.voice_engine_explicit = False
            self.settings.gemini_live_model = val
            self.state_bus.set_gemini_live_model(val)
            self.state_bus.set_voice_engine_mode("gemini_live")
        save_settings(self.settings)

    def _cycle_approval_mode(self) -> None:
        order = ("hands_free", "sensitive", "all")
        cur = self.state_bus.desktop_approval_mode
        nxt = order[(order.index(cur) + 1) % len(order)] if cur in order else "hands_free"
        self.settings.desktop_approval_mode = nxt
        self.state_bus.set_desktop_approval_mode(nxt)
        save_settings(self.settings)

    def _sync_mode_pill(self, mode: str) -> None:
        labels = {"hands_free": "Hands-free", "sensitive": "Sensitive", "all": "All"}
        self.btn_mode_pill.setText(labels.get(mode, "Hands-free"))

    def _sync_status(self, *_args) -> None:
        if self.state_bus.voice_on:
            act = self.state_bus.voice_activity
            self.mia_status_lbl.setText(f"Mia · {act.title()}")
            self.btn_mic_pill.setText("Mic on")
        else:
            self.mia_status_lbl.setText("Mia · Ready")
            self.btn_mic_pill.setText("Mic off")
        self._sync_hey_mia_link(bool(self.state_bus.wake_word_enabled))

    def _toggle_hey_mia(self) -> None:
        want = not bool(self.state_bus.wake_word_enabled)
        self.settings.wake_word_enabled = want
        self.state_bus.set_wake_word_enabled(want)
        save_settings(self.settings)

    def _sync_hey_mia_link(self, enabled: bool) -> None:
        if enabled and self.state_bus.voice_on:
            self.btn_hey_mia_link.setText('"Hey Mia" Paused (Mic on)')
        elif enabled:
            self.btn_hey_mia_link.setText('"Hey Mia" Active')
        else:
            self.btn_hey_mia_link.setText('Enable "Hey Mia"')

    # -- Left Mia Companion Card handlers --
    def _apply_mia_size_pct(self, pct: int) -> None:
        clamped = max(60, min(150, int(pct)))
        if self.mia_size_slider.value() != clamped:
            self.mia_size_slider.setValue(clamped)
        else:
            self._on_size_slider_changed(clamped)

    def _on_size_slider_changed(self, pct: int) -> None:
        clamped = max(60, min(150, int(pct)))
        scale = round(clamped / 100.0, 2)
        self.size_lbl.setText(f"Size: {clamped}%")
        self.settings.mia_scale = scale
        self.state_bus.set_mia_scale(scale)
        save_settings(self.settings)

    def _on_bus_mia_scale_changed(self, scale: float) -> None:
        pct = max(60, min(150, int(round(float(scale) * 100))))
        self.size_lbl.setText(f"Size: {pct}%")
        if self.mia_size_slider.value() != pct:
            self.mia_size_slider.blockSignals(True)
            self.mia_size_slider.setValue(pct)
            self.mia_size_slider.blockSignals(False)

    def _on_roam_changed(self, idx: int) -> None:
        self.state_bus.set_behavior("FREE_ROAM" if int(idx) == 0 else "PERCH")

    def _on_bus_behavior_changed(self, beh: str) -> None:
        want = 0 if beh == "FREE_ROAM" else 1
        if self.roam_combo.currentIndex() != want:
            self.roam_combo.blockSignals(True)
            self.roam_combo.setCurrentIndex(want)
            self.roam_combo.blockSignals(False)

    def _on_auto_dodge_toggled(self, on: bool) -> None:
        self.state_bus.set_auto_dodge_enabled(bool(on))

    def _on_bus_dodge_changed(self, on: bool) -> None:
        want = bool(on)
        if self.auto_dodge_sw.isChecked() != want:
            self.auto_dodge_sw.blockSignals(True)
            self.auto_dodge_sw.setChecked(want)
            self.auto_dodge_sw.blockSignals(False)

    def _sync_brain_bars(self, snap: dict) -> None:
        if not isinstance(snap, dict) or not snap:
            return
        for key, bar in self.mood_bars.items():
            pct = max(0, min(100, int(round(float(snap.get(key, 0.0))))))
            bar.setValue(pct)
            lbl = self.mood_labels.get(key)
            if lbl is not None:
                title = self._mood_titles.get(key, key.title())
                lbl.setText(f"{title} {pct}%")

    # -- Right Workspace Pivot handlers --
    def _on_workspace_tab(self, key: str) -> None:
        idx = {"chat": 0, "memories": 1, "reminders": 2}.get(key, 0)
        self.workspace_stack.setCurrentIndex(idx)
        if key == "memories":
            self.refresh_memories()
        elif key == "reminders":
            self.refresh_reminders()

    def _send_chat(self) -> None:
        txt = enforce_hinglish_only(self.chat_in.text().strip(), fallback="")
        if not txt:
            return
        self.chat_in.clear()
        self.chat_log.addItem(f"You: {txt}")
        self.chat_log.scrollToBottom()
        self.command_submitted.emit(txt)

    def _on_bus_transcript(self, txt: str) -> None:
        if txt:
            self.chat_log.addItem(f"You: {enforce_hinglish_only(txt, fallback='')}")
            self.chat_log.scrollToBottom()

    def _on_bus_reply(self, txt: str) -> None:
        if txt:
            self.chat_log.addItem(f"Mia: {enforce_hinglish_only(txt, fallback='')}")
            self.chat_log.scrollToBottom()

    # -- Untouched Memories logic --
    def refresh_memories(self) -> None:
        self.mem_table.setRowCount(0)
        if self.long_term_memory is None:
            return
        try:
            turns = self.long_term_memory.recent_turns(MIA_CHAR_ID, limit=50)
        except Exception:
            turns = []
        self.mem_table.setRowCount(len(turns))
        for r_idx, t in enumerate(turns):
            role = getattr(t, "role", "user") if not isinstance(t, dict) else t.get("role", "user")
            content = getattr(t, "content", "") if not isinstance(t, dict) else t.get("content", "")
            created = getattr(t, "created_at", "") if not isinstance(t, dict) else t.get("created_at", "")
            self.mem_table.setItem(r_idx, 0, QTableWidgetItem(str(role)))
            self.mem_table.setItem(r_idx, 1, QTableWidgetItem(str(content)))
            self.mem_table.setItem(r_idx, 2, QTableWidgetItem(str(created)[:19]))

    def _add_memory(self) -> None:
        txt = enforce_hinglish_only(self.mem_add_in.text().strip(), fallback="")
        if not txt or self.long_term_memory is None:
            return
        self.mem_add_in.clear()
        if hasattr(self.long_term_memory, "save_memory_fact"):
            self.long_term_memory.save_memory_fact(MIA_CHAR_ID, "Fact", txt)
        else:
            self.long_term_memory.handle_explicit_command(MIA_CHAR_ID, f"remember {txt}")
        self.refresh_memories()
        InfoBar.success("Memory Saved", "Mia ne yaad rakh liya!", parent=self, position=InfoBarPosition.TOP_RIGHT)

    def _open_core_memory_dialog(self) -> None:
        if self.long_term_memory is None:
            return
        dlg = QDialog(self)
        dlg.setWindowTitle("Mia Memory Editor")
        dlg.resize(500, 400)
        v = QVBoxLayout(dlg)
        v.addWidget(BodyLabel("Shared User Profile (user_profile.md, max 1,500 chars):", dlg))
        editor = TextEdit(dlg)
        editor.setPlainText(self.long_term_memory.read_core_memory_text(MIA_CHAR_ID))
        v.addWidget(editor, 2)
        v.addWidget(BodyLabel("Mia Relationship Notes (max 800 chars):", dlg))
        notes_ed = TextEdit(dlg)
        if hasattr(self.long_term_memory, "read_character_notes_text"):
            notes_ed.setPlainText(self.long_term_memory.read_character_notes_text(MIA_CHAR_ID))
        v.addWidget(notes_ed, 1)
        row = QHBoxLayout()
        btn_c = PushButton("Cancel", dlg)
        btn_c.clicked.connect(dlg.reject)
        btn_s = PrimaryPushButton("Save", dlg)
        btn_s.clicked.connect(dlg.accept)
        row.addStretch(1)
        row.addWidget(btn_c)
        row.addWidget(btn_s)
        v.addLayout(row)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self.long_term_memory.write_core_memory_text(MIA_CHAR_ID, editor.toPlainText())
            if hasattr(self.long_term_memory, "write_character_notes_text"):
                self.long_term_memory.write_character_notes_text(MIA_CHAR_ID, notes_ed.toPlainText())
            InfoBar.success("Saved", "Mia core memory updated.", parent=self, position=InfoBarPosition.TOP_RIGHT)

    def _confirm_clear_memory(self) -> None:
        if self.long_term_memory is None:
            return
        box = MessageBox("Clear Mia Memory", "Erase Mia's saved turns and core memory?", self)
        if box.exec():
            self.long_term_memory.clear_character_memory(MIA_CHAR_ID)
            self.refresh_memories()

    # -- System-Clock Reminders UI --
    def refresh_reminders(self) -> None:
        self._rem_ids: list[str] = []
        items = self.reminder_manager.list_reminders(include_done=True)
        self.rem_table.setRowCount(len(items))
        for idx, it in enumerate(items):
            self._rem_ids.append(it.id)
            self.rem_table.setItem(idx, 0, QTableWidgetItem(it.title))
            self.rem_table.setItem(idx, 1, QTableWidgetItem(it.format_due_human()))
            self.rem_table.setItem(idx, 2, QTableWidgetItem(it.status.title()))

    def _selected_reminder_id(self) -> str | None:
        row = self.rem_table.currentRow()
        if 0 <= row < len(getattr(self, "_rem_ids", [])):
            return self._rem_ids[row]
        return None

    def _add_reminder_from_input(self) -> None:
        raw = self.rem_add_in.text().strip()
        if not raw:
            return
        item = self.reminder_manager.add_from_text(raw)
        if item is None:
            InfoBar.warning(
                "Reminder Time",
                "Include a time like 'in 10 minutes' or '5 baje'.",
                parent=self,
                position=InfoBarPosition.TOP_RIGHT,
            )
            return
        self.rem_add_in.clear()
        self.refresh_reminders()
        InfoBar.success(
            "Reminder Set",
            f"{item.title} ({item.format_due_human()})",
            parent=self,
            position=InfoBarPosition.TOP_RIGHT,
        )

    def _mark_selected_reminder_done(self) -> None:
        rid = self._selected_reminder_id()
        if rid and self.reminder_manager.mark_done(rid):
            self.refresh_reminders()

    def _snooze_selected_reminder(self) -> None:
        rid = self._selected_reminder_id()
        if rid and self.reminder_manager.snooze(rid, minutes=10):
            self.refresh_reminders()

    def _delete_selected_reminder(self) -> None:
        rid = self._selected_reminder_id()
        if rid and self.reminder_manager.delete_reminder(rid):
            self.refresh_reminders()

    def refresh_onboarding_banner(self) -> bool:
        """Show first-run API onboarding banner when no provider key is stored; auto-hide once any key is saved."""
        has_any_key = False
        if self.vault is not None:
            for prov in ("gemini", "groq", "nvidia"):
                try:
                    if self.vault.has_key(prov):
                        has_any_key = True
                        break
                except Exception:
                    pass
        else:
            has_any_key = True
        self.onboarding_card.setVisible(not has_any_key)
        return not has_any_key

    def on_activated(self) -> None:
        self.preview.start_preview()
        self.refresh_onboarding_banner()
        self.refresh_reminders()

    def on_deactivated(self) -> None:
        self.preview.stop_preview()

    def release_resources(self) -> None:
        super().release_resources()
        for sig, slot in (
            (self.state_bus.voice_on_changed, self._sync_status),
            (self.state_bus.voice_activity_changed, self._sync_status),
            (self.state_bus.desktop_approval_mode_changed, self._sync_mode_pill),
            (self.state_bus.wake_word_enabled_changed, self._sync_hey_mia_link),
            (self.state_bus.mia_scale_changed, self._on_bus_mia_scale_changed),
            (self.state_bus.auto_dodge_changed, self._on_bus_dodge_changed),
            (self.state_bus.behavior_changed, self._on_bus_behavior_changed),
            (self.state_bus.user_transcript_changed, self._on_bus_transcript),
            (self.state_bus.assistant_reply_changed, self._on_bus_reply),
            (self.state_bus.brain_snapshot_changed, self._sync_brain_bars),
        ):
            try:
                sig.disconnect(slot)
            except Exception:
                pass


# ==============================================================================
# Tab 2: Voice (Engine, Live Model + Test Live, Mic + RMS, Sherpa-ONNX KWS, Echo Guard)
# ==============================================================================
class VoicePage(_StudioPageBase):
    """Native Fluent Voice & Wake Word configuration page."""

    command_submitted = Signal(str)

    def __init__(
        self,
        settings: AppSettings,
        state_bus: CompanionStateBus,
        char_manager: CharacterManager,
        llm_client: MultiProviderLLMClient,
        *,
        router: LocalIntentRouter | None = None,
        voice_engine: Any = None,
        voice_controller: Any = None,
        brain: Any = None,
        long_term_memory: Any = None,
    ) -> None:
        super().__init__()
        self.settings = settings
        self.state_bus = state_bus
        self.char_manager = char_manager
        self.llm_client = llm_client
        self.router = router or LocalIntentRouter()
        self.voice_engine = voice_engine
        self.voice_controller = voice_controller
        self.brain = brain
        self.long_term_memory = long_term_memory
        self._local_replies = LocalReplyEngine()
        self._rms_connected = False

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 16, 20, 18)
        root.setSpacing(12)

        hdr = QHBoxLayout()
        hdr.addWidget(TitleLabel("Voice & Wake Word"))
        hdr.addStretch(1)
        self.btn_listen_toggle = PrimaryPushButton(self)
        self.btn_listen_toggle.setMinimumWidth(190)
        self.btn_listen_toggle.clicked.connect(lambda: self.state_bus.set_voice_on(not self.state_bus.voice_on))
        hdr.addWidget(self.btn_listen_toggle)
        root.addLayout(hdr)

        # Card 1: Voice Engine & Gemini Live
        eng_card = CardWidget(self)
        el = QVBoxLayout(eng_card)
        el.setContentsMargins(18, 14, 18, 14)
        el.setSpacing(10)
        el.addWidget(SubtitleLabel("Voice Engine & Live Model", eng_card))

        vr_eng = QHBoxLayout()
        self.engine_mode_combo = ComboBox(eng_card)
        self.engine_mode_combo.addItems(["Gemini Live (Real-Time WebSocket)", "Standard (Groq/Google STT + Edge-TTS)"])
        cur_eng = getattr(self.state_bus, "voice_engine_mode", getattr(self.settings, "voice_engine_mode", "gemini_live"))
        self.engine_mode_combo.setCurrentIndex(0 if cur_eng == "gemini_live" else 1)
        self.engine_mode_combo.currentIndexChanged.connect(self._on_voice_engine_mode_changed)
        vr_eng.addWidget(BodyLabel("Voice Engine:", eng_card))
        vr_eng.addWidget(self.engine_mode_combo, 1)
        el.addLayout(vr_eng)

        vr_live = QHBoxLayout()
        self.live_model_combo = EditableComboBox(eng_card)
        self.live_model_combo.setPlaceholderText("Gemini Live model ID...")
        cur_live_m = (
            getattr(self.state_bus, "gemini_live_model", "")
            or getattr(self.settings, "gemini_live_model", "")
            or DEFAULT_GEMINI_LIVE_MODEL
        )
        for lm in DEFAULT_GEMINI_LIVE_MODELS:
            self.live_model_combo.addItem(lm)
        if cur_live_m not in DEFAULT_GEMINI_LIVE_MODELS:
            self.live_model_combo.addItem(cur_live_m)
        self.live_model_combo.setText(cur_live_m)
        self.live_model_combo.currentTextChanged.connect(self._on_live_model_changed)
        if hasattr(self.live_model_combo, "textChanged"):
            self.live_model_combo.textChanged.connect(self._on_live_model_changed)
        self.btn_refresh_live_models = PushButton("Refresh", eng_card)
        self.btn_refresh_live_models.clicked.connect(self._refresh_live_models)
        self.btn_test_live = PrimaryPushButton("Test Live", eng_card)
        self.btn_test_live.clicked.connect(self._test_live_connection)
        vr_live.addWidget(BodyLabel("Live Model:", eng_card))
        vr_live.addWidget(self.live_model_combo, 1)
        vr_live.addWidget(self.btn_refresh_live_models)
        vr_live.addWidget(self.btn_test_live)
        el.addLayout(vr_live)

        self.live_model_status = BodyLabel("", eng_card)
        self.live_model_status.setWordWrap(True)
        el.addWidget(self.live_model_status)
        root.addWidget(eng_card)

        # Card 2: Microphone, Sensitivity & RMS Meter
        mic_card = CardWidget(self)
        mcl = QVBoxLayout(mic_card)
        mcl.setContentsMargins(18, 14, 18, 14)
        mcl.setSpacing(10)
        mcl.addWidget(SubtitleLabel("Microphone & Audio Input", mic_card))

        vr_mic = QHBoxLayout()
        self.mic_combo = ComboBox(mic_card)
        self._populate_mic_devices()
        self.mic_combo.currentTextChanged.connect(self._on_mic_device_changed)
        self.btn_test_mic = PushButton("Test Mic (3s)", mic_card)
        self.btn_test_mic.clicked.connect(self.run_test_mic)
        vr_mic.addWidget(BodyLabel("Input Device:", mic_card))
        vr_mic.addWidget(self.mic_combo, 1)
        vr_mic.addWidget(self.btn_test_mic)
        mcl.addLayout(vr_mic)

        vr_sens = QHBoxLayout()
        self.sens_lbl = BodyLabel(f"Mic Sensitivity: {self.settings.vad_sensitivity:.1f}x", mic_card)
        self.sens_slider = Slider(mic_card)
        self.sens_slider.setOrientation(Qt.Orientation.Horizontal)
        self.sens_slider.setRange(4, 25)
        self.sens_slider.setValue(int(round(self.settings.vad_sensitivity * 10)))
        self.sens_slider.valueChanged.connect(self._on_sensitivity_changed)
        vr_sens.addWidget(self.sens_lbl)
        vr_sens.addWidget(self.sens_slider, 1)
        mcl.addLayout(vr_sens)

        self.meter = _WaveformMeter(mic_card)
        mcl.addWidget(self.meter)

        self.mic_diag_lbl = BodyLabel("Ready — click Start Listening or press Ctrl+Space.", mic_card)
        self.mic_diag_lbl.setWordWrap(True)
        mcl.addWidget(self.mic_diag_lbl)
        root.addWidget(mic_card)

        # Card 3: Wake Word & Echo Protection
        wake_card = CardWidget(self)
        wl = QVBoxLayout(wake_card)
        wl.setContentsMargins(18, 14, 18, 14)
        wl.setSpacing(10)
        wl.addWidget(SubtitleLabel('Wake Word ("Hey Mia") & Echo Guard', wake_card))

        vr_wake = QHBoxLayout()
        self.wake_word_switch = SwitchButton(wake_card)
        self.wake_word_switch.setOnText('Wake Word "Hey Mia": ON')
        self.wake_word_switch.setOffText('Wake Word "Hey Mia": OFF')
        self.wake_word_switch.setChecked(bool(self.state_bus.wake_word_enabled))
        self.wake_word_switch.checkedChanged.connect(self._on_wake_word_toggled)

        self.smart_replies_switch = SwitchButton(wake_card)
        self.smart_replies_switch.setOnText("Online AI: ON")
        self.smart_replies_switch.setOffText("Online AI: OFF")
        self.smart_replies_switch.setChecked(bool(self.state_bus.smart_replies_online))
        self.smart_replies_switch.checkedChanged.connect(self._on_smart_replies_toggled)

        vr_wake.addWidget(self.wake_word_switch)
        vr_wake.addSpacing(18)
        vr_wake.addWidget(self.smart_replies_switch)
        vr_wake.addStretch(1)
        wl.addLayout(vr_wake)

        self.kws_status_lbl = BodyLabel("", wake_card)
        self._refresh_kws_status_label()
        wl.addWidget(self.kws_status_lbl)

        vr_echo = QHBoxLayout()
        self.echo_guard_switch = SwitchButton(wake_card)
        self.echo_guard_switch.setOnText("Speaker Echo Guard: ON")
        self.echo_guard_switch.setOffText("Speaker Echo Guard: OFF (Headphones)")
        self.echo_guard_switch.setChecked(
            bool(getattr(self.state_bus, "live_echo_guard", getattr(self.settings, "live_echo_guard", True)))
        )
        self.echo_guard_switch.checkedChanged.connect(self._on_echo_guard_toggled)

        self.media_duck_switch = SwitchButton(wake_card)
        self.media_duck_switch.setOnText("Auto-Duck Media (25%): ON")
        self.media_duck_switch.setOffText("Auto-Duck Media: OFF (AEC3 only)")
        self.media_duck_switch.setChecked(bool(getattr(self.settings, "media_auto_duck", False)))
        self.media_duck_switch.checkedChanged.connect(self._on_media_duck_toggled)

        vr_echo.addWidget(self.echo_guard_switch)
        vr_echo.addSpacing(18)
        vr_echo.addWidget(self.media_duck_switch)
        vr_echo.addStretch(1)
        wl.addLayout(vr_echo)
        root.addWidget(wake_card)
        root.addStretch(1)

        self._live_models_sig = _WorkerSig()
        self._live_models_sig.done.connect(self._on_live_models_refreshed)
        self._live_test_sig = _WorkerSig()
        self._live_test_sig.done.connect(self._on_live_test_done)
        self._mic_test_sig = _WorkerSig()
        self._mic_test_sig.done.connect(self._on_mic_test_done)

        self.state_bus.voice_on_changed.connect(self._sync_listen_button)
        self.state_bus.voice_activity_changed.connect(self._sync_listen_button)
        self.state_bus.voice_engine_mode_changed.connect(self._on_bus_voice_engine_mode_changed)
        self.state_bus.gemini_live_model_changed.connect(self._on_bus_live_model_changed)
        self.state_bus.wake_word_enabled_changed.connect(self._on_bus_wake_word_changed)
        self.state_bus.smart_replies_online_changed.connect(self._on_bus_smart_replies_changed)
        self.state_bus.live_echo_guard_changed.connect(self._on_bus_echo_guard_changed)
        self.state_bus.voice_status_changed.connect(self._on_bus_voice_status)

        self._sync_listen_button()
        self._update_live_key_status()

    def _sync_listen_button(self, *_args) -> None:
        if self.state_bus.voice_on:
            act = self.state_bus.voice_activity
            eng = "Live" if self.state_bus.voice_engine_mode == "gemini_live" else "Mic"
            self.btn_listen_toggle.setText(f"Stop Listening ({eng}: {act})")
        else:
            eng = "Live" if self.state_bus.voice_engine_mode == "gemini_live" else "Standard"
            self.btn_listen_toggle.setText(f"Start Listening ({eng})")

    def _on_voice_engine_mode_changed(self, idx: int) -> None:
        mode = "gemini_live" if int(idx) == 0 else "standard"
        self.settings.voice_engine_mode = mode
        self.settings.voice_engine_explicit = mode == "standard"
        save_settings(self.settings)
        self.state_bus.set_voice_engine_mode(mode)
        self._update_live_key_status()
        self._sync_listen_button()

    def _on_bus_voice_engine_mode_changed(self, mode: str) -> None:
        want = 0 if mode == "gemini_live" else 1
        if self.engine_mode_combo.currentIndex() != want:
            self.engine_mode_combo.blockSignals(True)
            self.engine_mode_combo.setCurrentIndex(want)
            self.engine_mode_combo.blockSignals(False)
        self._sync_listen_button()

    def _on_live_model_changed(self, txt: str) -> None:
        clean = str(txt or "").strip()
        if not clean:
            return
        self.settings.gemini_live_model = clean
        save_settings(self.settings)
        self.state_bus.set_gemini_live_model(clean)

    def _on_bus_live_model_changed(self, model_id: str) -> None:
        clean = str(model_id or "").strip() or DEFAULT_GEMINI_LIVE_MODEL
        if self.live_model_combo.text() != clean:
            self.live_model_combo.blockSignals(True)
            self.live_model_combo.setText(clean)
            self.live_model_combo.blockSignals(False)

    def _update_live_key_status(self) -> None:
        key = (self.llm_client.vault.get_key_safe("gemini") or "").strip() if getattr(self.llm_client, "vault", None) else ""
        cur_m = self.live_model_combo.text().strip() or DEFAULT_GEMINI_LIVE_MODEL
        if not key:
            self.live_model_status.setText("Gemini key not saved yet — add AIza... or AQ. key in Settings → AI & Keys.")
        elif key.startswith("AQ."):
            self.live_model_status.setText(f"Gemini key ready (Vertex AQ.) · Active Live model: {cur_m}")
        else:
            self.live_model_status.setText(f"Gemini key ready (AI Studio) · Active Live model: {cur_m}")

    def _refresh_live_models(self) -> None:
        self.live_model_status.setText("Fetching Gemini Live models...")
        QThreadPool.globalInstance().start(
            _CallableWorker(lambda: self.llm_client.discover_live_bidi_models(force_refresh=True), self._live_models_sig)
        )

    def _on_live_models_refreshed(self, res: Any) -> None:
        if isinstance(res, dict) and "error" in res:
            self.live_model_status.setText(f"Refresh failed: {res['error']}")
            return
        models = list(res or DEFAULT_GEMINI_LIVE_MODELS)
        cur = self.live_model_combo.text().strip() or DEFAULT_GEMINI_LIVE_MODEL
        self.live_model_combo.blockSignals(True)
        self.live_model_combo.clear()
        for m in models:
            self.live_model_combo.addItem(m)
        self.live_model_combo.setText(cur if cur in models else models[0])
        self.live_model_combo.blockSignals(False)
        self.live_model_status.setText(f"Loaded {len(models)} Live model(s).")

    def _test_live_connection(self) -> None:
        model_id = self.live_model_combo.text().strip() or DEFAULT_GEMINI_LIVE_MODEL
        self.btn_test_live.setEnabled(False)
        self.live_model_status.setText(f"Testing Gemini Live handshake ({model_id})...")

        def _work():
            from jimmy_desktop.voice.gemini_live import test_gemini_live_connection

            key = (self.llm_client.vault.get_key_safe("gemini") or "").strip()
            ok, msg = test_gemini_live_connection(key, model_id, timeout_sec=6.0)
            return {"ok": ok, "msg": msg}

        QThreadPool.globalInstance().start(_CallableWorker(_work, self._live_test_sig))

    def _on_live_test_done(self, res: Any) -> None:
        self.btn_test_live.setEnabled(True)
        if isinstance(res, dict) and res.get("ok"):
            self.live_model_status.setText(str(res.get("msg") or "Live Ready"))
            InfoBar.success("Gemini Live", str(res.get("msg")), parent=self, position=InfoBarPosition.TOP_RIGHT)
        else:
            msg = res.get("msg") or res.get("error") or "Live probe failed" if isinstance(res, dict) else str(res)
            self.live_model_status.setText(str(msg))
            InfoBar.warning("Gemini Live", str(msg), parent=self, position=InfoBarPosition.TOP_RIGHT)

    def _populate_mic_devices(self) -> None:
        self.mic_combo.clear()
        self.mic_combo.addItem("Windows Default Input")
        try:
            from jimmy_desktop.voice.stt_tts import list_input_devices

            for dev in list_input_devices():
                name = str(dev.get("name") or "")
                if name and self.mic_combo.findText(name) < 0:
                    self.mic_combo.addItem(name)
        except Exception:
            pass
        if self.settings.mic_device_name:
            idx = self.mic_combo.findText(self.settings.mic_device_name)
            if idx >= 0:
                self.mic_combo.setCurrentIndex(idx)

    def _on_mic_device_changed(self, text: str) -> None:
        chosen = "" if text == "Windows Default Input" else text.strip()
        self.settings.mic_device_name = chosen
        save_settings(self.settings)
        if self.voice_controller is not None and hasattr(self.voice_controller, "set_mic_device"):
            self.voice_controller.set_mic_device(chosen)

    def _on_sensitivity_changed(self, raw_val: int) -> None:
        val = round(max(0.4, min(2.5, raw_val / 10.0)), 1)
        self.settings.vad_sensitivity = val
        self.sens_lbl.setText(f"Mic Sensitivity: {val:.1f}x")
        save_settings(self.settings)
        if self.voice_controller is not None and hasattr(self.voice_controller, "set_sensitivity"):
            self.voice_controller.set_sensitivity(val)

    def run_test_mic(self) -> None:
        self.btn_test_mic.setEnabled(False)
        self.mic_diag_lbl.setText("Recording 3s from mic... bol ke dekho!")

        def _work():
            from jimmy_desktop.voice.stt_tts import VoiceEngine

            eng = self.voice_engine or VoiceEngine(vault=self.llm_client.vault, voice_id=self.settings.voice_id)
            return eng.test_microphone(duration_sec=3.0, device_name=self.settings.mic_device_name)

        QThreadPool.globalInstance().start(_CallableWorker(_work, self._mic_test_sig))

    def _on_mic_test_done(self, res: Any) -> None:
        self.btn_test_mic.setEnabled(True)
        if isinstance(res, dict) and "error" in res:
            self.mic_diag_lbl.setText(f"Test Mic Error: {res['error']}")
            return
        self.meter.set_rms(min(1.0, float(getattr(res, "peak_rms", 0.0)) * 2.5))
        kws_matched = str(getattr(res, "kws_matched", "") or "").strip()
        kws_checked = bool(getattr(res, "kws_checked", False))
        kws_suffix = (
            f" | KWS: TRIGGERED ({kws_matched})"
            if kws_matched
            else (" | KWS: no match" if kws_checked else "")
        )
        if getattr(res, "ok", False):
            self.mic_diag_lbl.setText(
                f"OK | {res.device_name} @ {res.native_rate}Hz | Peak {res.peak_rms:.3f} | '{res.transcript}'{kws_suffix}"
            )
        else:
            self.mic_diag_lbl.setText(f"Mic issue: {getattr(res, 'error_hint', 'Check mic input')}{kws_suffix}")

    def _refresh_kws_status_label(self) -> None:
        try:
            from jimmy_desktop.voice.neural_wake import get_kws_status

            st = get_kws_status()
            if st.get("installed"):
                self.kws_status_lbl.setText("Wake Engine: Neural Sherpa-ONNX (Ready)")
            else:
                self.kws_status_lbl.setText("Wake Engine: Fallback (Windows Speech) — auto-downloads on ON")
        except Exception:
            self.kws_status_lbl.setText("Wake Engine: Fallback (Windows Speech)")

    def _on_wake_word_toggled(self, enabled: bool) -> None:
        want = bool(enabled)
        self.settings.wake_word_enabled = want
        self.state_bus.set_wake_word_enabled(want)
        save_settings(self.settings)
        self._refresh_kws_status_label()

    def _on_bus_wake_word_changed(self, enabled: bool) -> None:
        want = bool(enabled)
        if self.wake_word_switch.isChecked() != want:
            self.wake_word_switch.blockSignals(True)
            self.wake_word_switch.setChecked(want)
            self.wake_word_switch.blockSignals(False)

    def _on_smart_replies_toggled(self, enabled: bool) -> None:
        want = bool(enabled)
        self.settings.smart_replies_online = want
        self.state_bus.set_smart_replies_online(want)
        save_settings(self.settings)

    def _on_bus_smart_replies_changed(self, enabled: bool) -> None:
        want = bool(enabled)
        if self.smart_replies_switch.isChecked() != want:
            self.smart_replies_switch.blockSignals(True)
            self.smart_replies_switch.setChecked(want)
            self.smart_replies_switch.blockSignals(False)

    def _on_echo_guard_toggled(self, enabled: bool) -> None:
        want = bool(enabled)
        self.settings.live_echo_guard = want
        self.state_bus.set_live_echo_guard(want)
        save_settings(self.settings)

    def _on_bus_echo_guard_changed(self, enabled: bool) -> None:
        want = bool(enabled)
        if self.echo_guard_switch.isChecked() != want:
            self.echo_guard_switch.blockSignals(True)
            self.echo_guard_switch.setChecked(want)
            self.echo_guard_switch.blockSignals(False)

    def _on_media_duck_toggled(self, enabled: bool) -> None:
        self.settings.media_auto_duck = bool(enabled)
        save_settings(self.settings)

    def _on_bus_voice_status(self, txt: str) -> None:
        if not txt:
            return
        self.mic_diag_lbl.setText(txt)
        low = txt.lower()
        if any(tok in low for tok in ("live", "connecting", "listening", "stopped", "gemini")):
            self.live_model_status.setText(txt)

    def on_activated(self) -> None:
        if not self._rms_connected:
            self.state_bus.audio_rms_changed.connect(self.meter.set_rms)
            self._rms_connected = True
        self._update_live_key_status()
        self._refresh_kws_status_label()

    def on_deactivated(self) -> None:
        if self._rms_connected:
            try:
                self.state_bus.audio_rms_changed.disconnect(self.meter.set_rms)
            except Exception:
                pass
            self._rms_connected = False

    def release_resources(self) -> None:
        super().release_resources()
        for sig, slot in (
            (self.state_bus.voice_on_changed, self._sync_listen_button),
            (self.state_bus.voice_activity_changed, self._sync_listen_button),
            (self.state_bus.voice_engine_mode_changed, self._on_bus_voice_engine_mode_changed),
            (self.state_bus.gemini_live_model_changed, self._on_bus_live_model_changed),
            (self.state_bus.wake_word_enabled_changed, self._on_bus_wake_word_changed),
            (self.state_bus.smart_replies_online_changed, self._on_bus_smart_replies_changed),
            (self.state_bus.live_echo_guard_changed, self._on_bus_echo_guard_changed),
            (self.state_bus.voice_status_changed, self._on_bus_voice_status),
        ):
            try:
                sig.disconnect(slot)
            except Exception:
                pass


# ==============================================================================
# Tab 3 Sub-sections: AI & Keys | Desktop & Workflows | System
# ==============================================================================
class ApiVaultPage(_StudioPageBase):
    """Clean 2-row DPAPI API Key + Model selector card for Gemini, Groq, and NVIDIA."""

    key_saved = Signal(str)

    def __init__(
        self,
        settings: AppSettings,
        vault: SecretVault,
        llm_client: MultiProviderLLMClient,
        *,
        settings_path: Path | None = None,
    ) -> None:
        super().__init__()
        self.settings = settings
        self.vault = vault
        self.llm_client = llm_client
        self._settings_path = settings_path
        self.inputs: dict[str, PasswordLineEdit] = {}
        self.status_lbls: dict[str, BodyLabel] = {}
        self.model_lbls: dict[str, BodyLabel] = {}
        self.model_combos: dict[str, EditableComboBox] = {}
        self._refresh_sig = _WorkerSig()
        self._refresh_sig.done.connect(self._on_models_refreshed)
        self._tsig = _WorkerSig()
        self._tsig.done.connect(self._on_test_done)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 4, 0, 0)
        root.setSpacing(12)

        vcard = CardWidget(self)
        vl_outer = QVBoxLayout(vcard)
        vl_outer.setContentsMargins(18, 14, 18, 14)
        vl_outer.setSpacing(12)
        vl_outer.addWidget(SubtitleLabel("API Keys & Models (Windows DPAPI)", vcard))

        form = QFormLayout()
        form.setVerticalSpacing(12)
        st = self.vault.list_status()
        for key_id, label in (
            ("gemini", "Gemini (AIza... / AQ.)"),
            ("groq", "Groq (gsk_...)"),
            ("nvidia", "NVIDIA NIM (nvapi-...)"),
        ):
            row_box = QVBoxLayout()
            row_box.setSpacing(6)

            row = QHBoxLayout()
            inp = PasswordLineEdit(vcard)
            inp.setPlaceholderText(f"Enter {label}...")
            lbl = BodyLabel(str(st.get(key_id, {}).get("masked") or "Not configured"), vcard)
            btn_save = PrimaryPushButton("Save", vcard)
            btn_save.clicked.connect(lambda _c=False, k=key_id: self._save_key(k))
            btn_test = PushButton("Test", vcard)
            btn_test.clicked.connect(lambda _c=False, k=key_id: self._test_key(k))
            self.inputs[key_id] = inp
            self.status_lbls[key_id] = lbl
            row.addWidget(inp, 3)
            row.addWidget(btn_save)
            row.addWidget(btn_test)
            row.addWidget(lbl, 1)
            row_box.addLayout(row)

            model_row = QHBoxLayout()
            active_m = self._resolve_active_model(key_id)
            mlbl = BodyLabel(f"Model: {active_m}", vcard)
            self.model_lbls[key_id] = mlbl
            combo = EditableComboBox(vcard)
            combo.setPlaceholderText("Model ID (editable)...")
            defaults = list(DEFAULT_STANDARD_MODEL_OPTIONS.get(key_id, (DEFAULT_MODELS[key_id],)))
            for opt in defaults:
                combo.addItem(opt)
            if active_m and active_m not in defaults:
                combo.addItem(active_m)
            combo.setCurrentText(active_m)
            combo.currentTextChanged.connect(lambda txt, k=key_id: self._on_model_selected(k, txt))
            if hasattr(combo, "textChanged"):
                combo.textChanged.connect(lambda txt, k=key_id: self._on_model_selected(k, txt))
            self.model_combos[key_id] = combo
            btn_ref = PushButton("Refresh", vcard)
            btn_ref.clicked.connect(lambda _c=False, k=key_id: self._refresh_provider_models(k))
            model_row.addWidget(combo, 2)
            model_row.addWidget(btn_ref)
            model_row.addWidget(mlbl, 2)
            row_box.addLayout(model_row)

            form.addRow(BodyLabel(label, vcard), row_box)
        vl_outer.addLayout(form)
        root.addWidget(vcard)

        pcard = CardWidget(self)
        pl = QVBoxLayout(pcard)
        pl.setContentsMargins(18, 14, 18, 14)
        pl.setSpacing(8)
        pl.addWidget(SubtitleLabel("Provider Priority & Secret-Free Export", pcard))
        pr = QHBoxLayout()
        self.prio_list = ListWidget(pcard)
        self.prio_list.setMaximumHeight(88)
        self._refresh_prio()
        btn_up = PushButton("Move Up", pcard)
        btn_up.clicked.connect(lambda: self._move_prio(-1))
        btn_dn = PushButton("Move Down", pcard)
        btn_dn.clicked.connect(lambda: self._move_prio(1))
        btn_exp = PrimaryPushButton("Export Secret-Free Settings", pcard)
        btn_exp.clicked.connect(self._export_settings)
        pr.addWidget(self.prio_list, 1)
        pr.addWidget(btn_up)
        pr.addWidget(btn_dn)
        pr.addWidget(btn_exp)
        pl.addLayout(pr)
        self.diag_lbl = BodyLabel("Diagnostics appear here (API keys masked).", pcard)
        self.diag_lbl.setWordWrap(True)
        pl.addWidget(self.diag_lbl)
        root.addWidget(pcard)
        root.addStretch(1)

    def _refresh_prio(self) -> None:
        self.prio_list.clear()
        for p in self.settings.provider_priority:
            self.prio_list.addItem(p)

    def _move_prio(self, delta: int) -> None:
        idx = self.prio_list.currentRow()
        prio = list(self.settings.provider_priority)
        nxt = idx + delta
        if 0 <= idx < len(prio) and 0 <= nxt < len(prio):
            prio[idx], prio[nxt] = prio[nxt], prio[idx]
            self.settings.provider_priority = prio
            self.llm_client.provider_priority = list(prio)
            save_settings(self.settings, self._settings_path)
            self._refresh_prio()
            self.prio_list.setCurrentRow(nxt)

    def _save_key(self, key_id: str) -> None:
        val = self.inputs[key_id].text().strip()
        if not val:
            return
        self.vault.set_key(key_id, val)
        self.llm_client.breaker.record_success(key_id)
        self.inputs[key_id].clear()
        st = self.vault.list_status()
        self.status_lbls[key_id].setText(str(st.get(key_id, {}).get("masked") or "Saved"))
        self.key_saved.emit(key_id)
        InfoBar.success("DPAPI Vault", f"{key_id.upper()} saved encrypted", parent=self, position=InfoBarPosition.TOP_RIGHT)

    def _test_key(self, provider: str) -> None:
        self.diag_lbl.setText(f"Testing {provider}...")
        QThreadPool.globalInstance().start(
            _CallableWorker(lambda: self.llm_client.validate_key_detailed(provider), self._tsig)
        )

    def _on_model_selected(self, provider: str, model_id: str) -> None:
        clean = (model_id or "").strip()
        if not clean:
            return
        self.settings.provider_models[provider] = clean
        if isinstance(self.settings.selected_models, dict):
            self.settings.selected_models[provider] = clean
        self.llm_client.models[provider] = clean
        if provider in self.model_lbls:
            self.model_lbls[provider].setText(f"Model: {clean}")
        save_settings(self.settings, self._settings_path)

    def _refresh_provider_models(self, provider: str) -> None:
        self.diag_lbl.setText(f"Refreshing {provider} models...")

        def _work():
            if provider == "gemini":
                std, live = self.llm_client.discover_gemini_models_split(force_refresh=True)
                return {"provider": provider, "standard": std, "live": live}
            std = self.llm_client.discover_live_chat_models(provider, force_refresh=True)
            return {"provider": provider, "standard": std, "live": []}

        QThreadPool.globalInstance().start(_CallableWorker(_work, self._refresh_sig))

    def _on_models_refreshed(self, payload: Any) -> None:
        if not isinstance(payload, dict) or "error" in payload:
            msg = payload.get("error", "unknown error") if isinstance(payload, dict) else str(payload)
            self.diag_lbl.setText(f"Model refresh failed: {msg}")
            return
        prov = str(payload.get("provider") or "")
        std = list(payload.get("standard") or [])
        live = list(payload.get("live") or [])
        combo = self.model_combos.get(prov)
        if combo is not None and std:
            cur = self._resolve_active_model(prov)
            combo.blockSignals(True)
            combo.clear()
            for m in std:
                combo.addItem(m)
            combo.setCurrentText(cur if cur in std else std[0])
            combo.blockSignals(False)
        extra = f" | {len(live)} Gemini Live models" if prov == "gemini" else ""
        self.diag_lbl.setText(f"[{prov.upper()}] Loaded {len(std)} model(s){extra}.")

    def _resolve_active_model(self, provider: str) -> str:
        sel = getattr(self.settings, "selected_models", {}) or {}
        discovered = getattr(self.llm_client, "active_discovered_models", {}) or {}
        models = getattr(self.llm_client, "models", {}) or {}
        cfg_models = getattr(self.settings, "provider_models", {}) or {}
        return str(
            discovered.get(provider)
            or models.get(provider)
            or sel.get(provider)
            or cfg_models.get(provider)
            or DEFAULT_MODELS.get(provider, "auto")
        )

    def _on_test_done(self, res) -> None:
        if isinstance(res, dict) and "error" in res:
            self.diag_lbl.setText(f"Error: {res['error']}")
            return
        if getattr(res, "ok", False) and getattr(res, "selected_model", ""):
            self.settings.provider_models[res.provider] = res.selected_model
            self.llm_client.models[res.provider] = res.selected_model
            self.llm_client.breaker.record_success(res.provider)
            if res.provider in self.model_lbls:
                self.model_lbls[res.provider].setText(f"Model: {res.selected_model}")
            save_settings(self.settings, self._settings_path)
        hint = getattr(res, "fix_hint", "")
        diag = getattr(res, "diagnostic", "")
        self.diag_lbl.setText(
            f"[{res.provider.upper()} | HTTP {res.status_code}] {diag}"
            + (f"\nFix: {hint}" if hint and hint not in diag else "")
        )

    def _export_settings(self) -> None:
        path_str, _ = QFileDialog.getSaveFileName(
            self, "Export Secret-Free Settings", "mia_settings_export.json", "JSON (*.json)"
        )
        if path_str:
            Path(path_str).write_text(json.dumps(export_settings(self.settings), indent=2), encoding="utf-8")
            InfoBar.success("Exported", "Secret-free settings saved", parent=self, position=InfoBarPosition.TOP_RIGHT)


class DesktopControlPage(_StudioPageBase):
    """Desktop Control & Workflows: Approval Mode, Takeover Sensitivity, Screen Vision & Saved Workflows."""

    def __init__(self, settings: AppSettings, state_bus: CompanionStateBus) -> None:
        super().__init__()
        self.settings = settings
        self.state_bus = state_bus

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 4, 0, 0)
        root.setSpacing(12)

        safety_card = CardWidget(self)
        sl = QVBoxLayout(safety_card)
        sl.setContentsMargins(18, 14, 18, 14)
        sl.setSpacing(10)
        sl.addWidget(SubtitleLabel("Desktop Control & Guardrails", safety_card))

        arow = QHBoxLayout()
        self.approval_seg = SegmentedWidget(safety_card)
        self.approval_seg.addItem("hands_free", "Hands-Free")
        self.approval_seg.addItem("sensitive", "Sensitive")
        self.approval_seg.addItem("all", "All Actions")
        cur_am = getattr(self.state_bus, "desktop_approval_mode", self.settings.desktop_approval_mode)
        self.approval_seg.setCurrentItem(cur_am if cur_am in ("hands_free", "sensitive", "all") else "hands_free")
        self.approval_seg.currentItemChanged.connect(self._on_approval_mode_changed)
        arow.addWidget(BodyLabel("Approval Mode:", safety_card))
        arow.addWidget(self.approval_seg)
        arow.addStretch(1)
        sl.addLayout(arow)

        self.approval_desc = BodyLabel("", safety_card)
        self.approval_desc.setWordWrap(True)
        self._update_approval_desc(self.settings.desktop_approval_mode)
        sl.addWidget(self.approval_desc)

        prow = QHBoxLayout()
        self.takeover_seg = SegmentedWidget(safety_card)
        self.takeover_seg.addItem("sensitive", "Sensitive (5 px)")
        self.takeover_seg.addItem("standard", "Standard (10 px)")
        self.takeover_seg.addItem("controller", "Controller (16 px)")
        cur_pt = getattr(self.state_bus, "pointer_takeover_mode", self.settings.pointer_takeover_mode)
        self.takeover_seg.setCurrentItem(cur_pt if cur_pt in ("sensitive", "standard", "controller") else "standard")
        self.takeover_seg.currentItemChanged.connect(self._on_takeover_mode_changed)
        prow.addWidget(BodyLabel("Pointer Takeover:", safety_card))
        prow.addWidget(self.takeover_seg)
        prow.addStretch(1)
        sl.addLayout(prow)

        vrow = QHBoxLayout()
        self.vision_seg = SegmentedWidget(safety_card)
        self.vision_seg.addItem("off", "Off")
        self.vision_seg.addItem("guide", "Guide")
        self.vision_seg.addItem("act", "Act")
        cur_vm = self.state_bus.vision_mode
        self.vision_seg.setCurrentItem(cur_vm if cur_vm in ("off", "guide", "act") else "off")
        self.vision_seg.currentItemChanged.connect(self._on_vision_mode_changed)

        self.scope_seg = SegmentedWidget(safety_card)
        self.scope_seg.addItem("single_app", "Single-App")
        self.scope_seg.addItem("fullscreen", "Full-Screen")
        self.scope_seg.setCurrentItem(self.settings.capture_scope)
        self.scope_seg.currentItemChanged.connect(self._on_capture_scope_changed)

        vrow.addWidget(BodyLabel("Screen Vision:", safety_card))
        vrow.addWidget(self.vision_seg)
        vrow.addSpacing(14)
        vrow.addWidget(BodyLabel("Scope:", safety_card))
        vrow.addWidget(self.scope_seg)
        vrow.addStretch(1)
        sl.addLayout(vrow)

        lock_sw = SwitchButton(safety_card)
        lock_sw.setChecked(True)
        lock_sw.setEnabled(False)
        lock_sw.setOnText("Local Risk Policy & Esc Kill-Switch: ENFORCED")
        sl.addWidget(lock_sw)
        root.addWidget(safety_card)

        from jimmy_desktop.system.workflows import WorkflowStore

        self.workflow_store = WorkflowStore()
        wf_card = CardWidget(self)
        wl = QVBoxLayout(wf_card)
        wl.setContentsMargins(18, 14, 18, 14)
        wl.setSpacing(8)
        wl.addWidget(SubtitleLabel("Saved Workflows", wf_card))
        self.wf_list = ListWidget(wf_card)
        self.wf_list.setMinimumHeight(110)
        wl.addWidget(self.wf_list)
        wf_btn_row = QHBoxLayout()
        self.btn_wf_refresh = PushButton("Refresh", wf_card)
        self.btn_wf_delete = PushButton("Delete Selected", wf_card)
        wf_btn_row.addWidget(self.btn_wf_refresh)
        wf_btn_row.addWidget(self.btn_wf_delete)
        wf_btn_row.addStretch(1)
        wl.addLayout(wf_btn_row)
        root.addWidget(wf_card)
        root.addStretch(1)

        self.btn_wf_refresh.clicked.connect(self._refresh_workflows)
        self.btn_wf_delete.clicked.connect(self._delete_selected_workflow)
        self._refresh_workflows()

        self.state_bus.desktop_approval_mode_changed.connect(self._on_bus_approval_changed)

    def _update_approval_desc(self, mode: str) -> None:
        descs = {
            "hands_free": "Hands-Free: Executes directly with closed-loop UIA recovery; moving your mouse or pressing Esc stops immediately.",
            "sensitive": "Sensitive: Asks before pay, delete, send, run, move, agree, or unlabelled clicks.",
            "all": "All Actions: Asks before every click, text entry, window close, or shortcut.",
        }
        self.approval_desc.setText(descs.get(mode, descs["hands_free"]))

    def _on_approval_mode_changed(self, mode: str) -> None:
        self.settings.desktop_approval_mode = mode
        self.state_bus.set_desktop_approval_mode(mode)
        self._update_approval_desc(mode)
        save_settings(self.settings)

    def _on_bus_approval_changed(self, mode: str) -> None:
        if mode in ("hands_free", "sensitive", "all"):
            self.approval_seg.blockSignals(True)
            self.approval_seg.setCurrentItem(mode)
            self.approval_seg.blockSignals(False)
            self._update_approval_desc(mode)

    def _on_takeover_mode_changed(self, mode: str) -> None:
        self.settings.pointer_takeover_mode = mode
        self.state_bus.set_pointer_takeover_mode(mode)
        save_settings(self.settings)

    def _on_vision_mode_changed(self, mode: str) -> None:
        self.settings.vision_mode = mode
        self.state_bus.set_vision_mode(mode)
        save_settings(self.settings)

    def _on_capture_scope_changed(self, scope: str) -> None:
        self.settings.capture_scope = scope
        save_settings(self.settings)

    def _refresh_workflows(self) -> None:
        self.wf_list.clear()
        for wf in self.workflow_store.list_workflows():
            self.wf_list.addItem(f"{wf.name} ({len(wf.steps)} steps) [{wf.id}]")

    def _delete_selected_workflow(self) -> None:
        item = self.wf_list.currentItem()
        if item is None:
            return
        txt = item.text()
        if "[" in txt and txt.endswith("]"):
            wf_id = txt.rsplit("[", 1)[-1][:-1].strip()
            self.workflow_store.delete_workflow(wf_id)
            self._refresh_workflows()

    def release_resources(self) -> None:
        try:
            self.state_bus.desktop_approval_mode_changed.disconnect(self._on_bus_approval_changed)
        except Exception:
            pass
        super().release_resources()


class SystemHealthPage(_StudioPageBase):
    """System sub-tab: Boot Auto-Start, EcoQoS, Process Stats, Diagnostics & Self-Check."""

    def __init__(
        self,
        settings: AppSettings,
        *,
        state_bus: CompanionStateBus | None = None,
        settings_path: Path | None = None,
    ) -> None:
        super().__init__()
        self.settings = settings
        self.state_bus = state_bus
        self._settings_path = settings_path

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 4, 0, 0)
        root.setSpacing(12)

        scard = CardWidget(self)
        sl = QVBoxLayout(scard)
        sl.setContentsMargins(18, 14, 18, 14)
        sl.setSpacing(10)
        self.build_lbl = SubtitleLabel(f"Mia Desktop v{APP_VERSION}  ·  {BUILD_ID}", scard)
        sl.addWidget(self.build_lbl)

        self.autostart_sw = SwitchButton(scard)
        self.autostart_sw.setOnText("Boot Auto-Start ON (HKCU Run)")
        self.autostart_sw.setOffText("Boot Auto-Start OFF")
        self.autostart_sw.setChecked(is_autostart_enabled())
        self.autostart_sw.checkedChanged.connect(self._toggle_autostart)

        self.low_prio_sw = SwitchButton(scard)
        self.low_prio_sw.setOnText("Low-Priority EcoQoS Mode ON")
        self.low_prio_sw.setOffText("Low-Priority EcoQoS Mode OFF")
        self.low_prio_sw.setChecked(bool(getattr(self.settings, "low_priority_mode", True)))
        self.low_prio_sw.checkedChanged.connect(self._toggle_low_priority)

        sl.addWidget(self.autostart_sw)
        sl.addWidget(self.low_prio_sw)
        self.proc_lbl = BodyLabel("Process RAM / CPU: -", scard)
        sl.addWidget(self.proc_lbl)
        root.addWidget(scard)

        hcard = CardWidget(self)
        hl = QVBoxLayout(hcard)
        hl.setContentsMargins(18, 14, 18, 14)
        hl.setSpacing(10)
        hl.addWidget(SubtitleLabel("Diagnostics & Self-Check", hcard))
        hbtn_row = QHBoxLayout()
        btn_check = PrimaryPushButton("Run Self-Check", hcard)
        btn_check.clicked.connect(self._run_self_check)
        self.btn_copy_diagnostics = PushButton("Copy Diagnostics", hcard)
        self.btn_copy_diagnostics.clicked.connect(self.copy_diagnostics)
        hbtn_row.addWidget(btn_check)
        hbtn_row.addWidget(self.btn_copy_diagnostics)
        hbtn_row.addStretch(1)
        self.check_out = TextEdit(hcard)
        self.check_out.setReadOnly(True)
        self.check_out.setMaximumHeight(160)
        hl.addLayout(hbtn_row)
        hl.addWidget(self.check_out)
        root.addWidget(hcard)
        root.addStretch(1)

        self._hsig = _WorkerSig()
        self._hsig.done.connect(self._on_self_check_done)
        self._proc_timer = QTimer(self)
        self._proc_timer.setInterval(1000)
        self._proc_timer.timeout.connect(self._update_proc)

    def _toggle_autostart(self, enabled: bool) -> None:
        try:
            if enabled:
                enable_autostart()
            else:
                disable_autostart()
            self.settings.autostart_enabled = bool(enabled)
        except Exception as exc:
            InfoBar.error("Auto-Start", str(exc), parent=self, position=InfoBarPosition.TOP_RIGHT)

    def _toggle_low_priority(self, enabled: bool) -> None:
        from jimmy_desktop.system.runtime_ops import set_process_eco_mode

        self.settings.low_priority_mode = bool(enabled)
        save_settings(self.settings, self._settings_path)
        set_process_eco_mode(idle=True, enabled=bool(enabled))

    def copy_diagnostics(self) -> str:
        from PySide6.QtWidgets import QApplication
        from jimmy_desktop.system.runtime_ops import build_diagnostics_bundle

        bundle = build_diagnostics_bundle(self.settings)
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(bundle)
        self.check_out.setPlainText(bundle)
        InfoBar.success("Diagnostics Copied", "Secret-free diagnostics copied!", parent=self, position=InfoBarPosition.TOP_RIGHT)
        return bundle

    def _update_proc(self) -> None:
        p = psutil.Process()
        rss = p.memory_info().rss / (1024 * 1024)
        cpu = p.cpu_percent(interval=None)
        self.proc_lbl.setText(f"Process RAM: {rss:.1f} MB  ·  CPU: {cpu:.1f}%")

    def _run_self_check(self) -> None:
        self.check_out.setPlainText("Running --self-check subprocess...")

        def _work():
            import os

            repo_root = Path(__file__).resolve().parent.parent.parent.parent
            env = dict(os.environ)
            env["PYTHONPATH"] = str(repo_root / "src")
            proc = subprocess.run(
                [sys.executable, "-m", "jimmy_desktop.main", "--self-check"],
                capture_output=True,
                text=True,
                env=env,
                timeout=30,
            )
            return {"code": proc.returncode, "out": proc.stdout + proc.stderr}

        QThreadPool.globalInstance().start(_CallableWorker(_work, self._hsig))

    def _on_self_check_done(self, res: dict) -> None:
        self.check_out.setPlainText(f"Exit {res.get('code')}\n{res.get('out', res.get('error', ''))}")

    def on_activated(self) -> None:
        self._update_proc()
        if not self._proc_timer.isActive():
            self._proc_timer.start()

    def on_deactivated(self) -> None:
        self._proc_timer.stop()


# ==============================================================================
# Tab 3: Settings (Pivot Sub-Tabs: AI & Keys | Desktop & Workflows | System)
# ==============================================================================
class SettingsHubPage(_StudioPageBase):
    """Unified Settings tab with native Pivot sub-tabs: AI & Keys | Desktop & Workflows | System."""

    def __init__(
        self,
        settings: AppSettings,
        vault: SecretVault,
        llm_client: MultiProviderLLMClient,
        state_bus: CompanionStateBus | None = None,
        *,
        settings_path: Path | None = None,
    ) -> None:
        super().__init__()
        bus = state_bus or CompanionStateBus()
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 16, 20, 18)
        root.setSpacing(12)
        root.addWidget(TitleLabel("Settings"))

        self.settings_pivot = Pivot(self)
        self.settings_pivot.addItem("ai_keys", "AI & Keys", onClick=lambda: self._switch_subtab("ai_keys"))
        self.settings_pivot.addItem("desktop", "Desktop & Workflows", onClick=lambda: self._switch_subtab("desktop"))
        self.settings_pivot.addItem("system", "System", onClick=lambda: self._switch_subtab("system"))
        self.settings_pivot.setCurrentItem("ai_keys")
        root.addWidget(self.settings_pivot)

        self.settings_stack = QStackedWidget(self)
        self.vault_section = ApiVaultPage(settings, vault, llm_client, settings_path=settings_path)
        self.desktop_section = DesktopControlPage(settings, bus)
        self.system_section = SystemHealthPage(settings, state_bus=bus, settings_path=settings_path)
        self.settings_stack.addWidget(self.vault_section)
        self.settings_stack.addWidget(self.desktop_section)
        self.settings_stack.addWidget(self.system_section)
        root.addWidget(self.settings_stack, 1)

    def _switch_subtab(self, key: str) -> None:
        idx = {"ai_keys": 0, "desktop": 1, "system": 2}.get(key, 0)
        self.settings_stack.setCurrentIndex(idx)
        if key == "system":
            self.system_section.on_activated()

    def on_activated(self) -> None:
        self.vault_section.on_activated()
        self.desktop_section.on_activated()
        self.system_section.on_activated()

    def on_deactivated(self) -> None:
        self.vault_section.on_deactivated()
        self.desktop_section.on_deactivated()
        self.system_section.on_deactivated()

    def release_resources(self) -> None:
        self.vault_section.release_resources()
        self.desktop_section.release_resources()
        self.system_section.release_resources()
        super().release_resources()


# Backward-compatible aliases
HomePage = MiaHubPage
MiaVoicePage = VoicePage
VoiceChatMemoryPage = VoicePage
SettingsPage = SystemHealthPage
ApiVaultSystemPage = SettingsHubPage
ConnectionsPage = SettingsHubPage
