"""Authentic Native PySide6-Fluent-Widgets 3-Tab Mia Desktop Studio (FluentWindow, zero Win32 blur)."""

from __future__ import annotations

import gc
from typing import Any, Callable

from PySide6.QtCore import QRect, Qt, Signal
from PySide6.QtWidgets import QApplication, QWidget
from qfluentwidgets import (
    FluentIcon,
    FluentWindow,
    NavigationItemPosition,
    Theme,
    setTheme,
    setThemeColor,
)

from jimmy_desktop.brain.llm_client import MultiProviderLLMClient
from jimmy_desktop.brain.router import LocalIntentRouter
from jimmy_desktop.characters.manager import CharacterManager
from jimmy_desktop.config import AppSettings, save_settings
from jimmy_desktop.core.state_bus import CompanionStateBus
from jimmy_desktop.security.vault import SecretVault
from jimmy_desktop.ui.studio_widgets import LazyStudioPage


class MiaStudioWindow(FluentWindow):
    """Native PySide6-Fluent-Widgets 3-Tab Studio (Mia, Voice, Settings) with zero icon/text overlap."""

    MODULE_ORDER: tuple[str, ...] = (
        "miaInterface",
        "voiceInterface",
        "settingsInterface",
    )

    floating_bar_toggled = Signal(bool)
    pose_requested = Signal(str)
    stop_requested = Signal()

    def __init__(
        self,
        settings: AppSettings,
        vault: SecretVault,
        char_manager: CharacterManager,
        llm_client: MultiProviderLLMClient,
        router: LocalIntentRouter | None = None,
        on_settings_applied: Callable[[AppSettings], None] | None = None,
        state_bus: CompanionStateBus | None = None,
        voice_engine: Any = None,
        voice_controller: Any = None,
        on_command_submitted: Callable[[str], object] | None = None,
        on_pose_requested: Callable[[str], object] | None = None,
        brain: Any = None,
        long_term_memory: Any = None,
        reminder_manager: Any = None,
    ) -> None:
        self._theme_mode: str = str(getattr(settings, "studio_theme", "dark") or "dark").strip().lower()
        if self._theme_mode not in ("light", "dark", "auto"):
            self._theme_mode = "dark"
        self._apply_fluent_theme_enum(self._theme_mode)

        super().__init__()
        # Guardrail: ZERO Win32 Mica/blur APIs outside win32_policy.py
        self.setMicaEffectEnabled(False)

        self.settings = settings
        self.vault = vault
        self.char_manager = char_manager
        self.llm_client = llm_client
        self.router = router or LocalIntentRouter()
        self.on_settings_applied = on_settings_applied
        self.voice_engine = voice_engine
        self.voice_controller = voice_controller
        self.on_command_submitted = on_command_submitted
        self.on_pose_requested = on_pose_requested
        self.brain = brain
        self.long_term_memory = long_term_memory
        self.reminder_manager = reminder_manager
        self.state_bus = state_bus or CompanionStateBus(
            voice_on=settings.voice_on,
            vision_mode=settings.vision_mode,
            behavior=settings.behavior,
            posture_mode=settings.posture_mode,
            auto_dodge_enabled=settings.auto_dodge_enabled,
            active_character=settings.active_character,
            voice_engine_mode=settings.voice_engine_mode,
            gemini_live_model=settings.gemini_live_model,
            live_echo_guard=settings.live_echo_guard,
            desktop_approval_mode=settings.desktop_approval_mode,
            pointer_takeover_mode=settings.pointer_takeover_mode,
            mia_scale=getattr(settings, "mia_scale", 1.0),
        )

        self.setWindowTitle("Mia Desktop — Studio")
        from jimmy_desktop.system.app_installer import load_app_qicon

        self.setWindowIcon(load_app_qicon())
        self.setWindowFlag(Qt.WindowType.Tool, False)

        scr = QApplication.primaryScreen()
        avail = scr.availableGeometry() if scr else QRect(0, 0, 1280, 720)
        min_w = min(820, max(720, avail.width() - 80))
        min_h = min(520, max(460, avail.height() - 60))
        self.setMinimumSize(min_w, min_h)
        target_w = min(900, max(min_w, avail.width() - 120))
        target_h = min(580, max(min_h, avail.height() - 90))
        self.resize(target_w, target_h)
        self._center_on_primary_screen()

        # Keep native Fluent navigation rail crisp & uncluttered
        self.navigationInterface.setExpandWidth(180)
        self.navigationInterface.setCollapsible(True)

        self.module_interfaces: dict[str, LazyStudioPage] = {}
        self.privacy_locked = False
        self._sensitive_keys = ("miaInterface", "settingsInterface")
        self._floating_bar_on = False

        self._register_3_tabs()
        self._register_footer_actions()

    def _center_on_primary_screen(self) -> None:
        scr = QApplication.primaryScreen()
        avail = scr.availableGeometry() if scr else QRect(0, 0, 1280, 720)
        cx = avail.x() + max(0, (avail.width() - self.width()) // 2)
        cy = avail.y() + max(0, (avail.height() - self.height()) // 2)
        self.move(cx, cy)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._center_on_primary_screen()

    @staticmethod
    def _apply_fluent_theme_enum(mode: str) -> None:
        if mode == "light":
            setTheme(Theme.LIGHT)
            setThemeColor("#0EA5E9")
        elif mode == "auto":
            setTheme(Theme.AUTO)
            setThemeColor("#5AC8FA")
        else:
            setTheme(Theme.DARK)
            setThemeColor("#5AC8FA")

    def _register_3_tabs(self) -> None:
        def _build_mia() -> QWidget:
            from jimmy_desktop.ui.studio_pages import MiaHubPage, _make_scroll_page

            page = MiaHubPage(
                self.settings,
                self.state_bus,
                self.char_manager,
                vault=self.vault,
                brain=self.brain,
                long_term_memory=self.long_term_memory,
                reminder_manager=self.reminder_manager,
            )
            if self.on_command_submitted is not None:
                page.command_submitted.connect(self.on_command_submitted)
            if self.on_pose_requested is not None:
                page.pose_requested.connect(self.on_pose_requested)
            page.pose_requested.connect(self.pose_requested.emit)
            page.open_api_vault_requested.connect(self.open_api_vault)
            page.stop_requested.connect(self.stop_requested.emit)
            return _make_scroll_page(page)

        def _build_voice() -> QWidget:
            from jimmy_desktop.ui.studio_pages import VoicePage, _make_scroll_page

            page = VoicePage(
                self.settings,
                self.state_bus,
                self.char_manager,
                self.llm_client,
                router=self.router,
                voice_engine=self.voice_engine,
                voice_controller=self.voice_controller,
                brain=self.brain,
                long_term_memory=self.long_term_memory,
            )
            if self.on_command_submitted is not None:
                page.command_submitted.connect(self.on_command_submitted)
            return _make_scroll_page(page)

        def _build_settings() -> QWidget:
            from jimmy_desktop.ui.studio_pages import SettingsHubPage, _make_scroll_page

            hub = SettingsHubPage(self.settings, self.vault, self.llm_client, self.state_bus)
            if hasattr(hub, "api_page") and hasattr(hub.api_page, "key_saved"):
                hub.api_page.key_saved.connect(lambda _k: self._refresh_mia_onboarding())
            return _make_scroll_page(hub)

        specs: list[tuple[str, FluentIcon, str, Callable[[], QWidget], bool, NavigationItemPosition]] = [
            ("miaInterface", FluentIcon.HOME, "Mia", _build_mia, True, NavigationItemPosition.TOP),
            ("voiceInterface", FluentIcon.MICROPHONE, "Voice", _build_voice, False, NavigationItemPosition.TOP),
            ("settingsInterface", FluentIcon.SETTING, "Settings", _build_settings, True, NavigationItemPosition.TOP),
        ]
        for obj_name, icon, title, factory, supports_lock, pos in specs:
            lazy_page = LazyStudioPage(obj_name, factory, supports_lock=supports_lock)
            self.module_interfaces[obj_name] = lazy_page
            self.addSubInterface(lazy_page, icon, title, pos)

    def _register_footer_actions(self) -> None:
        self.navigationInterface.addItem(
            routeKey="floatingBarToggle",
            icon=FluentIcon.COMMAND_PROMPT,
            text="Floating Bar",
            onClick=self._on_footer_floating_bar_clicked,
            selectable=False,
            position=NavigationItemPosition.BOTTOM,
        )
        theme_icon = getattr(FluentIcon, "CONSTRACT", FluentIcon.BRIGHTNESS)
        self.navigationInterface.addItem(
            routeKey="themeToggle",
            icon=theme_icon,
            text=f"Theme: {self._theme_mode.title()}",
            onClick=self._cycle_studio_theme,
            selectable=False,
            position=NavigationItemPosition.BOTTOM,
        )

    def _refresh_mia_onboarding(self) -> None:
        mia_lazy = self.module_interfaces.get("miaInterface")
        if mia_lazy is not None and mia_lazy.is_built:
            inner = mia_lazy.inner_page()
            if inner is not None and hasattr(inner, "widget") and hasattr(inner.widget(), "refresh_onboarding_banner"):
                inner.widget().refresh_onboarding_banner()

    def open_api_vault(self) -> None:
        """Navigate directly to Settings -> AI & Keys (DPAPI API Vault)."""
        set_lazy = self.module_interfaces.get("settingsInterface")
        if set_lazy is None:
            return
        self.switchTo(set_lazy)
        set_lazy.ensure_built()
        inner = set_lazy.inner_page()
        if inner is not None and hasattr(inner, "widget"):
            hub = inner.widget()
            if hasattr(hub, "_on_subtab"):
                hub._on_subtab("api")

    def _on_footer_floating_bar_clicked(self) -> None:
        self._floating_bar_on = not self._floating_bar_on
        self.floating_bar_toggled.emit(self._floating_bar_on)

    def set_floating_bar_checked(self, visible: bool) -> None:
        self._floating_bar_on = bool(visible)

    def _cycle_studio_theme(self) -> None:
        order = ("dark", "light", "auto")
        nxt = order[(order.index(self._theme_mode) + 1) % len(order)] if self._theme_mode in order else "dark"
        self.apply_studio_theme(nxt, persist=True)

    def apply_studio_theme(self, mode: str, *, persist: bool = True) -> None:
        norm = str(mode or "dark").strip().lower()
        if norm not in ("light", "dark", "auto"):
            norm = "dark"
        self._theme_mode = norm
        self._apply_fluent_theme_enum(norm)
        item = self.navigationInterface.widget("themeToggle")
        if item is not None and hasattr(item, "setText"):
            item.setText(f"Theme: {norm.title()}")
        if persist:
            self.settings.studio_theme = norm
            save_settings(self.settings)

    def set_privacy_locked(self, locked: bool) -> None:
        self.privacy_locked = bool(locked)
        self.state_bus.set_locked(self.privacy_locked)
        for key in self._sensitive_keys:
            page = self.module_interfaces.get(key)
            if page is not None:
                page.set_locked(self.privacy_locked)

    def hideEvent(self, event) -> None:
        for page in self.module_interfaces.values():
            inner = page.inner_page()
            if inner is not None and hasattr(inner, "on_deactivated"):
                inner.on_deactivated()
        super().hideEvent(event)

    def closeEvent(self, event) -> None:
        for page in self.module_interfaces.values():
            page.release_resources()
        self.hide()
        gc.collect()
        event.ignore()

    def shutdown(self) -> None:
        for page in self.module_interfaces.values():
            page.release_resources()
        self.destroy(True, True)
        gc.collect()


# Backward-compatible aliases
YukiStudioWindow = MiaStudioWindow
JarvisStudioWindow = MiaStudioWindow
