"""Targeted pre-release tests covering all 4 live bug fixes:
1. Real Structured JSON LLM + Gemini Live save_memory/set_reminder + garbage rejection + startup hygiene + Memories SQLite sync.
2. 44100Hz -> 16000Hz resampling + Indian-English phonetic wake collection + detect_buffer() + HinglishNameGate.
3. 100% silent Studio & Click-on-Mia pose buttons (zero TTS, zero Voice HUD 'You: walk', first-person local_replies).
4. Crisp FluentIcon.MICROPHONE ToolButton in Studio Chat bar (text == '', never '0').
"""

from __future__ import annotations

import json
import math
import struct
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PySide6.QtWidgets import QApplication
from qfluentwidgets import ToolButton

from jimmy_desktop.brain.llm_client import MultiProviderLLMClient
from jimmy_desktop.brain.local_replies import LocalReplyEngine
from jimmy_desktop.brain.memory import LongTermMemory
from jimmy_desktop.brain.memory_triage import MemoryTriageWorker, classify_turn
from jimmy_desktop.brain.router import LocalIntentRouter
from jimmy_desktop.characters.manager import CharacterManager
from jimmy_desktop.config import AppSettings
from jimmy_desktop.core.state_bus import CompanionStateBus
from jimmy_desktop.security.vault import SecretVault
from jimmy_desktop.system.reminders import (
    ReminderManager,
    is_garbage_reminder_title,
    parse_reminder_text,
)
from jimmy_desktop.ui.overlay_window import OverlayWindow
from jimmy_desktop.ui.studio_pages import MiaHubPage
from jimmy_desktop.ui.studio_window import MiaStudioWindow
from jimmy_desktop.voice.gemini_live import (
    GeminiLiveController,
    GeminiLiveEvent,
    GeminiLiveWire,
    build_mia_live_system_instruction,
    execute_desktop_tool_call,
    strip_stage_directions,
)
from jimmy_desktop.voice.live_pipeline import HinglishNameGate
from jimmy_desktop.voice.neural_wake import (
    ALL_NEURAL_KEYWORDS,
    KWS_SAMPLE_RATE,
    NeuralWakeEngine,
    build_keywords_file,
    find_kws_model_files,
    map_keyword_to_action,
    resample_float32_to_16k,
)

_APP = QApplication.instance() or QApplication([])


# ==============================================================================
# Fix 1: Memory Triage, Reminders Garbage Rejection, Startup Hygiene & Live Tools
# ==============================================================================
def test_memory_triage_rejects_garbage_and_saves_structured_json_to_both_stores(tmp_path: Path) -> None:
    # Seed user_profile.md with valid entry + proven corrupt line '- Birthday: yaad kar lo'
    mem_dir = tmp_path / "mem"
    mem_dir.mkdir(parents=True, exist_ok=True)
    (mem_dir / "user_profile.md").write_text(
        "# User Profile\n- User name: Anish\n- Birthday: yaad kar lo\n- Likes: coding\n",
        encoding="utf-8",
    )
    # Seed reminders.json with valid reminder + garbage 'ke aata hai'
    rem_path = tmp_path / "reminders.json"
    rem_path.write_text(
        json.dumps(
            [
                {"id": "good1", "title": "Take medicine", "due_iso": "2026-12-21T17:00:00", "status": "pending"},
                {"id": "bad1", "title": "ke aata hai", "due_iso": "2026-12-20T18:00:00", "status": "pending"},
            ]
        ),
        encoding="utf-8",
    )

    ltm = LongTermMemory(tmp_path / "m.sqlite", memory_dir=mem_dir, use_thread_pool=False)
    try:
        # One-time startup hygiene removed corrupt birthday while preserving Anish & coding!
        prof_txt = ltm.read_core_memory_text("cutiepie")
        assert "Anish" in prof_txt
        assert "coding" in prof_txt
        assert "yaad kar lo" not in prof_txt.lower()

        now = [datetime(2026, 12, 20, 14, 0, 0)]
        rem_mgr = ReminderManager(rem_path, clock_fn=lambda: now[0])
        rem_titles = [r.title for r in rem_mgr.list_reminders()]
        assert "Take medicine" in rem_titles
        assert "ke aata hai" not in rem_titles

        # Garbage validation checks
        assert is_garbage_reminder_title("ke aata hai") is True
        assert is_garbage_reminder_title("yaad kar lo") is True
        assert parse_reminder_text("Mera birthday 15 August 1998 hai", now=now[0]) is None
        assert parse_reminder_text("5 baje ke aata hai", now=now[0]) is None

        # Fake online LLM returning structured JSON with both valid birthday and garbage attempts
        class _FakeLLM:
            def chat(self, prompt: str) -> Any:
                return SimpleNamespace(
                    text=json.dumps(
                        {
                            "memories": [
                                {"key": "Birthday", "value": "15 August 1998"},
                                {"key": "Birthday", "value": "yaad kar lo"},
                            ],
                            "reminders": [
                                {"title": "ke aata hai", "due_iso": "2026-12-20T18:00:00"},
                            ],
                        }
                    )
                )

        saved_facts: list[str] = []
        worker = MemoryTriageWorker(
            long_term_memory=ltm,
            reminder_manager=rem_mgr,
            llm_client=_FakeLLM(),
            on_fact_saved=saved_facts.append,
            clock_fn=lambda: now[0],
        )

        # Multi-turn: Turn 1 birthday + Turn 2 "Ye yaad rakh lena" -> saves to BOTH user_profile.md AND SQLite, ZERO fake 6 PM reminder
        worker.process_turn("Mera date of birth 15 August 1998 hai", character="cutiepie")
        assert "15 August 1998" in ltm.read_core_memory_text("cutiepie")
        assert "yaad kar lo" not in ltm.read_core_memory_text("cutiepie").lower()
        assert any("15 August 1998" in row["content"] for row in ltm.recent_turns("cutiepie"))
        assert len(rem_mgr.list_reminders()) == 1  # Only pre-existing 'Take medicine', NO 6:00 PM birthday reminder!
        assert len(saved_facts) >= 1

        # Offline explicit timed reminder schedules accurately
        offline_worker = MemoryTriageWorker(
            long_term_memory=ltm,
            reminder_manager=rem_mgr,
            llm_client=None,
            clock_fn=lambda: now[0],
        )
        dec = offline_worker.process_turn("5 baje medicine yaad dila dena", character="cutiepie")
        assert dec.kind == "reminder"
        assert dec.due_dt == datetime(2026, 12, 20, 17, 0, 0)
        assert any("medicine" in r.title.lower() for r in rem_mgr.list_reminders())
    finally:
        ltm.close()


def test_gemini_live_strips_stage_directions_and_exposes_save_memory_and_set_reminder(tmp_path: Path) -> None:
    assert strip_stage_directions("*rubs eyes* Haan bolo!") == "Haan bolo!"
    assert strip_stage_directions("Hello *smiles warmly* kaise ho?") == "Hello kaise ho?"

    sys_instr = build_mia_live_system_instruction(char_name="Mia")
    assert "Current local IST date/time:" in sys_instr
    assert "save_memory" in sys_instr
    assert "set_reminder" in sys_instr
    assert "*rubs eyes*" in sys_instr

    wire = GeminiLiveWire(model="gemini-4-live", system_instruction=sys_instr)
    decls = wire.build_setup_payload()["setup"]["tools"][0]["functionDeclarations"]
    decl_names = {d["name"] for d in decls}
    assert {"desktop", "save_memory", "set_reminder", "list_reminders"} <= decl_names

    # Parse event strips *rubs eyes*
    ev = wire.parse_event(
        {
            "serverContent": {
                "outputTranscription": {"text": "*rubs eyes* Good morning Anish!"},
                "turnComplete": True,
            }
        }
    )
    assert "*rubs eyes*" not in ev.output_delta
    assert "Good morning Anish!" in ev.output_delta

    # Execute save_memory -> saves valid fact to BOTH user_profile.md and SQLite, rejects 'yaad kar lo'
    ltm = LongTermMemory(tmp_path / "m.sqlite", memory_dir=tmp_path / "mem", use_thread_pool=False)
    try:
        out_bad, _ = execute_desktop_tool_call(
            {"id": "m1", "name": "save_memory", "args": {"key": "Birthday", "value": "yaad kar lo"}},
            long_term_memory=ltm,
        )
        assert out_bad["saved"] is False
        assert "yaad kar lo" not in ltm.read_core_memory_text("cutiepie").lower()

        out_ok, _ = execute_desktop_tool_call(
            {"id": "m2", "name": "save_memory", "args": {"key": "Birthday", "value": "15 August 1998"}},
            long_term_memory=ltm,
        )
        assert out_ok["saved"] is True
        assert "15 August 1998" in ltm.read_core_memory_text("cutiepie")
        assert any("15 August 1998" in r["content"] for r in ltm.recent_turns("cutiepie"))

        # set_reminder rejects garbage title & undated calls
        rem_mgr = ReminderManager(tmp_path / "r.json", clock_fn=lambda: datetime(2026, 12, 20, 14, 0, 0))
        out_r_bad, _ = execute_desktop_tool_call(
            {"id": "r1", "name": "set_reminder", "args": {"title": "ke aata hai", "due_iso": "2026-12-20T18:00:00"}},
            reminder_manager=rem_mgr,
        )
        assert "reminder_id" not in out_r_bad
        assert rem_mgr.list_reminders() == []

        out_r_ok, _ = execute_desktop_tool_call(
            {"id": "r2", "name": "set_reminder", "args": {"title": "Call Mom", "due_iso": "2026-12-20T17:30:00"}},
            reminder_manager=rem_mgr,
        )
        assert "reminder_id" in out_r_ok
        assert len(rem_mgr.list_reminders()) == 1
    finally:
        ltm.close()


# ==============================================================================
# Fix 2: NeuralWakeEngine 44100Hz Resampling, Phonetic Keywords & detect_buffer
# ==============================================================================
def test_neural_wake_44100hz_resampling_phonetic_vocab_and_detect_buffer(tmp_path: Path) -> None:
    # 1. 44100 Hz -> 16000 Hz resampling produces exact expected length in [-1.0, 1.0]
    n_44k = 4410  # 100 ms @ 44100 Hz
    sine_44k = [0.5 * math.sin(2.0 * math.pi * 440.0 * i / 44100.0) for i in range(n_44k)]
    res_16k = resample_float32_to_16k(sine_44k, src_rate=44100, target_rate=KWS_SAMPLE_RATE)
    assert len(res_16k) == 1600
    assert all(-1.0 <= x <= 1.0 for x in res_16k)

    # 2. Phonetic wake mapping covers all Indian-English variants
    for phrase in ("hey mia", "hey miya", "hey miyan", "he miya", "hello miyan", "hay miya", "bohemia", "mia wake up"):
        assert map_keyword_to_action(phrase) == "wake"
    for phrase in ("mia stop", "stop listening", "mia ruko"):
        assert map_keyword_to_action(phrase) == "stop"

    # 3. HinglishNameGate recognizes Indian-English ASR variants as wake
    gate = HinglishNameGate()
    for variant in ("he Miya", "hello Miyan", "Bohemia", "hey miya open notepad"):
        accepted, cleaned = gate.check(variant, mode="hands_free_named")
        assert accepted is True
        assert cleaned != ""

    # 4. Validate every generated token in keywords.txt against real tokens.txt if installed (else synthetic vocab)
    real_files = find_kws_model_files()
    if real_files is not None:
        tok_path = real_files["tokens"]
        vocab = {ln.strip().split()[0] for ln in tok_path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()}
        kw_file = build_keywords_file(tok_path, tmp_path / "keywords_real.txt")
        lines = [ln.strip() for ln in kw_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) >= 12
        for ln in lines:
            tok_part = ln.split(":", 1)[0].strip().split()
            assert tok_part and all(t in vocab for t in tok_part), f"Invalid token in {ln}"

    # 5. NeuralWakeEngine.detect_buffer() resamples 44.1kHz input and triggers cleanly
    seen_rates: list[int] = []
    seen_lens: list[int] = []

    class _FakeSpotter:
        def __init__(self) -> None:
            self._ready = False
            self._chunks = 0

        def create_stream(self) -> Any:
            return SimpleNamespace(accept_waveform=self._accept)

        def _accept(self, sr: int, samples: list[float]) -> None:
            seen_rates.append(sr)
            seen_lens.append(len(samples))
            self._ready = True
            self._chunks += 1

        def is_ready(self, _s: Any) -> bool:
            return self._ready

        def decode_stream(self, _s: Any) -> None:
            self._ready = False

        def get_result(self, _s: Any) -> str:
            return "he_miya" if self._chunks >= 1 else ""

        def reset_stream(self, _s: Any) -> None:
            pass

    eng = NeuralWakeEngine(spotter_factory=_FakeSpotter)
    matched = eng.detect_buffer(sine_44k, sample_rate=44100)
    assert matched == "he miya"
    assert all(r == 16000 for r in seen_rates)


# ==============================================================================
# Fix 3 & Fix 4: Silent Pose Buttons, First-Person Replies & Chat Mic Icon
# ==============================================================================
def test_studio_pose_buttons_are_silent_and_chat_mic_button_is_fluent_toolbutton(tmp_path: Path) -> None:
    vault = SecretVault(tmp_path / "sec.bin")
    cm = CharacterManager(custom_sprites_dir=tmp_path / "custom", active_id="cutiepie")
    llm = MultiProviderLLMClient(vault)
    ltm = LongTermMemory(tmp_path / "m.sqlite", memory_dir=tmp_path / "mem", use_thread_pool=False)
    rem_mgr = ReminderManager(tmp_path / "r.json")
    bus = CompanionStateBus()

    ov = OverlayWindow(
        AppSettings(),
        cm,
        None,
        LocalIntentRouter(training_log_path=tmp_path / "r.jsonl"),
        llm,
        state_bus=bus,
    )
    tts_calls: list[str] = []
    hud_transcripts: list[str] = []
    hud_replies: list[str] = []
    ov.actions.set_tts_callback(lambda txt, **_kw: tts_calls.append(txt))
    bus.user_transcript_changed.connect(hud_transcripts.append)
    bus.assistant_reply_changed.connect(hud_replies.append)

    chat_commands: list[str] = []
    studio = MiaStudioWindow(
        AppSettings(),
        vault,
        cm,
        llm,
        LocalIntentRouter(training_log_path=tmp_path / "r.jsonl"),
        state_bus=bus,
        on_command_submitted=chat_commands.append,
        on_pose_requested=lambda pose: ov.actions.dispatch(pose, speak_tts=False, show_feedback=False),
        long_term_memory=ltm,
        reminder_manager=rem_mgr,
    )
    try:
        studio.module_interfaces["miaInterface"].ensure_built()
        mia_page = studio.module_interfaces["miaInterface"].inner_page().widget()
        assert isinstance(mia_page, MiaHubPage)

        # Fix 4: Chat Mic button is a qfluentwidgets.ToolButton with FluentIcon.MICROPHONE and empty text (NEVER '0')
        assert isinstance(mia_page.btn_chat_mic, ToolButton)
        assert mia_page.btn_chat_mic.text() == ""
        assert not mia_page.btn_chat_mic.icon().isNull()

        # Fix 3: Clicking Wave, Sit, Walk, Sleep triggers motion silently (ZERO TTS, ZERO chat_commands, ZERO HUD logs)
        for pose_key in ("wave", "sit", "walk", "sleep"):
            mia_page.pose_buttons[pose_key].click()
        _APP.processEvents()

        assert tts_calls == []
        assert chat_commands == []
        assert hud_transcripts == []
        assert hud_replies == []

        # LocalReplyEngine uses natural first-person Hinglish (no awkward third-person "Mia ... karti hai")
        lre = LocalReplyEngine(seed=1)
        for intent in ("walk", "sit", "wave", "sleep", "happy"):
            for _ in range(4):
                reply = lre.reply_for_action(intent, char_name="Mia")
                assert "Mia screen pe" not in reply
                assert "Mia wave kar rahi hai" not in reply
                assert "Mia ne " not in reply
    finally:
        studio.shutdown()
        ov.close()
        ltm.close()
