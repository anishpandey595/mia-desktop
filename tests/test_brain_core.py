"""Unit tests for Phase 1A YukiBrain: circadian, mood, proactive, persistence, and hooks."""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from jimmy_desktop.brain.brain import YukiBrain
from jimmy_desktop.brain.circadian import in_sleep_window
from jimmy_desktop.brain.llm_client import MultiProviderLLMClient
from jimmy_desktop.brain.mood import micro_behavior_weights
from jimmy_desktop.brain.state import BrainState, BrainStateStore, IST_TZ
from jimmy_desktop.brain.telemetry import (
    QUNS_ACCEPTS_NOTIFICATIONS,
    QUNS_BUSY,
    QUNS_NOT_PRESENT,
    QUNS_PRESENTATION_MODE,
    QUNS_QUIET_TIME,
    QUNS_RUNNING_D3D_FULL_SCREEN,
)
from jimmy_desktop.core.motion_engine import YukiMotionEngine
from jimmy_desktop.security.vault import SecretVault


class _FakeClock:
    def __init__(self, start: datetime) -> None:
        self.now_dt = start

    def __call__(self) -> datetime:
        return self.now_dt

    def advance(self, **kwargs: float) -> datetime:
        self.now_dt = self.now_dt + timedelta(**kwargs)
        return self.now_dt


def _make_brain(
    tmp_path: Path,
    clock: _FakeClock,
    *,
    idle_box: list[float] | None = None,
    quns_box: list[int] | None = None,
    fs_box: list[bool] | None = None,
    mid_turn_box: list[bool] | None = None,
    fg_proc_box: list[str] | None = None,
    llm_client: Any = None,
    smart_online: bool = True,
    proactive_use_llm: bool = False,
) -> YukiBrain:
    ib = idle_box if idle_box is not None else [0.0]
    qb = quns_box if quns_box is not None else [QUNS_ACCEPTS_NOTIFICATIONS]
    fb = fs_box if fs_box is not None else [False]
    mb = mid_turn_box if mid_turn_box is not None else [False]
    pb = fg_proc_box if fg_proc_box is not None else [""]
    return YukiBrain(
        state_path=tmp_path / "brain_state.json",
        clock_fn=clock,
        idle_fn=lambda: ib[0],
        notif_state_fn=lambda: qb[0],
        is_fullscreen_fn=lambda: fb[0],
        mid_turn_fn=lambda: mb[0],
        fg_process_fn=lambda: pb[0],
        llm_client=llm_client,
        smart_online_fn=lambda: smart_online,
        proactive_use_llm=proactive_use_llm,
        char_name_fn=lambda: "CutiePie",
        persist_interval_sec=0.0,
    )


def test_circadian_sleep_entry_abort_groggy_wake_and_resleep(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APPDATA", str(tmp_path))
    assert in_sleep_window(datetime(2026, 12, 18, 0, 15, tzinfo=IST_TZ), "00:00", "07:00") is True
    assert in_sleep_window(datetime(2026, 12, 18, 7, 0, tzinfo=IST_TZ), "00:00", "07:00") is False
    assert in_sleep_window(datetime(2026, 12, 18, 23, 59, tzinfo=IST_TZ), "00:00", "07:00") is False
    assert in_sleep_window(datetime(2026, 12, 18, 23, 59, tzinfo=IST_TZ), "23:30", "07:00") is True

    clock = _FakeClock(datetime(2026, 12, 18, 0, 5, 0, tzinfo=IST_TZ))
    idle = [300.0]  # Only 5 min idle -> must NOT sleep yet (needs 10 min)
    brain = _make_brain(tmp_path, clock, idle_box=idle)

    o1 = brain.tick()
    assert o1.circadian_phase == "awake"
    assert o1.ambient_fps is False
    assert o1.tick_elapsed_ms < 20.0

    # At 10 min idle during sleep window -> wind-down yawn first, then sleeping on next tick
    idle[0] = 605.0
    o_wd = brain.tick()
    assert o_wd.circadian_phase == "wind_down"
    assert o_wd.pose_action == "wind_down_yawn"
    assert o_wd.speech_text

    # If user moves input during wind-down, wind-down aborts back to awake
    idle[0] = 2.0
    o_abort = brain.tick()
    assert o_abort.circadian_phase == "awake"
    assert o_abort.ambient_fps is False

    # Return to idle >= 600s -> wind_down -> advance 5s -> sleeping
    idle[0] = 610.0
    o_wd2 = brain.tick()
    assert o_wd2.circadian_phase == "wind_down"
    clock.advance(seconds=5)
    o_sl = brain.tick()
    assert o_sl.circadian_phase == "sleeping"
    assert o_sl.pose_action == "sleep"
    assert o_sl.ambient_fps is True
    assert o_sl.named_wake_only is True
    assert o_sl.roaming_allowed is False
    assert o_sl.mood_label == "sleepy"

    # Click / poke / wake-name during sleep window -> groggy wake + stay awake 20 min after last interaction
    o_groggy = brain.record_interaction("poke")
    assert o_groggy.circadian_phase == "groggy_awake"
    assert o_groggy.pose_action == "groggy_wake"
    assert o_groggy.ambient_fps is False
    assert o_groggy.named_wake_only is False
    assert o_groggy.speech_text

    # At +15 min even if idle >= 10 min, must stay awake because 20 min from last interaction hasn't elapsed
    clock.advance(minutes=15)
    idle[0] = 900.0
    o_still_awake = brain.tick()
    assert o_still_awake.circadian_phase == "groggy_awake"

    # User chats at +16 min -> pushes 20-min deadline another 20 min forward!
    clock.advance(minutes=1)
    idle[0] = 0.0
    brain.record_interaction("chat")

    # +18 min after that chat (total 34 min since poke) -> STILL awake
    clock.advance(minutes=18)
    idle[0] = 1080.0
    assert brain.tick().circadian_phase == "groggy_awake"

    # Past 20 min from last chat and still >= 10 min idle -> retries sleep (wind_down -> sleeping)
    clock.advance(minutes=3)
    idle[0] = 1260.0
    o_retry = brain.tick()
    assert o_retry.circadian_phase == "wind_down"
    clock.advance(seconds=5)
    assert brain.tick().circadian_phase == "sleeping"


def test_once_per_day_greeting_at_wake_time_or_first_input(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APPDATA", str(tmp_path))
    clock = _FakeClock(datetime(2026, 12, 18, 6, 59, 55, tzinfo=IST_TZ))
    idle = [900.0]
    brain = _make_brain(tmp_path, clock, idle_box=idle)

    # Put to sleep just before 07:00
    brain.tick()
    clock.advance(seconds=5)  # 07:00:00 wake_time!
    idle[0] = 905.0
    o_wake = brain.tick()
    assert o_wake.circadian_phase == "awake"
    assert o_wake.pose_action == "stretch_wake"
    assert o_wake.speech_kind == "circadian_greeting"
    assert "morning" in o_wake.speech_text.lower() or "suprabhat" in o_wake.speech_text.lower()

    # Subsequent ticks & interactions on same day NEVER repeat the daily greeting
    clock.advance(hours=2)
    idle[0] = 0.0
    o_chat = brain.record_interaction("chat")
    assert o_chat.speech_kind != "circadian_greeting"

    # Fresh brain booting at 14:30 same date before greeting -> greets once on first input (afternoon)
    clock2 = _FakeClock(datetime(2026, 12, 19, 14, 30, 0, tzinfo=IST_TZ))
    brain2 = _make_brain(tmp_path / "b2", clock2)
    o_first = brain2.record_interaction("chat")
    assert o_first.speech_kind == "circadian_greeting"
    assert o_first.pose_action == "stretch_wake"
    assert "afternoon" in o_first.speech_text.lower() or "dopahar" in o_first.speech_text.lower()

    o_second = brain2.record_interaction("chat")
    assert o_second.speech_kind != "circadian_greeting"


def test_mood_decay_clamping_motion_weights_and_llm_prompt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APPDATA", str(tmp_path))
    clock = _FakeClock(datetime(2026, 12, 18, 11, 0, 0, tzinfo=IST_TZ))
    idle = [0.0]
    brain = _make_brain(tmp_path, clock, idle_box=idle)

    # Initial scores clamped cleanly 0..100
    for val in (brain.state.energy, brain.state.affection, brain.state.annoyance, brain.state.boredom):
        assert 0.0 <= val <= 100.0

    # Compliments & pats boost affection into playful/happy, reset boredom
    for _ in range(5):
        brain.record_interaction("compliment")
    assert brain.state.affection <= 100.0
    assert brain.state.boredom == 0.0
    assert brain.state.mood_label == "playful"

    # Rapid repeated pokes inside 15s spike annoyance -> annoyed mood
    for _ in range(4):
        clock.advance(seconds=1)
        brain.record_interaction("poke")
    assert brain.state.annoyance >= 50.0
    assert brain.state.mood_label == "annoyed"

    # Annoyance decays fast (over 25 min -> down to 0)
    clock.advance(minutes=25)
    o_decay = brain.tick()
    assert brain.state.annoyance == 0.0
    assert o_decay.mood_label != "annoyed"

    # Long silence builds boredom up to clamped 100
    clock.advance(minutes=45)
    idle[0] = 60.0
    brain.tick()
    assert brain.state.boredom >= 65.0
    assert brain.state.boredom <= 100.0

    # Interaction resets boredom to 0 immediately
    brain.record_interaction("pat")
    assert brain.state.boredom == 0.0

    # MotionEngine mood & Layer-2 weight shifting + LLM single-line prompt injection
    mot = YukiMotionEngine(seed=3, auto_idle=True)
    mot.set_mood("playful")
    mot.set_mood_weights(micro_behavior_weights("playful"))
    snap = mot.step(0.036)
    assert snap.mood == "playful"
    assert snap.eye_key == "happy"

    mot.set_mood("bored")
    mot.set_mood_weights(micro_behavior_weights("bored"))
    snap_b = mot.step(0.036)
    assert snap_b.mood == "bored"
    assert snap_b.eye_key == "sleepy"

    # Verify LLM system prompt receives ONE concise mood line
    captured_sys: list[str] = []

    class _FakeResp:
        status_code = 200

        def json(self) -> dict[str, Any]:
            return {"choices": [{"message": {"content": "Sab mast chal raha hai!"}}]}

    def _capture_post(url: str, headers=None, json=None, timeout=None):
        msgs = (json or {}).get("messages") or []
        if msgs:
            captured_sys.append(msgs[0].get("content", ""))
        return _FakeResp()

    vault = SecretVault(tmp_path / "vault.bin")
    vault.set_key("groq", "test-groq-brain-001")
    llm = MultiProviderLLMClient(
        vault=vault,
        memory=None,
        provider_priority=["groq"],
        http_post=_capture_post,
        mood_prompt_provider=brain.llm_mood_hint,
    )
    res = llm.chat("hi")
    assert res.text
    assert captured_sys and "Current mood:" in captured_sys[0]


def test_proactive_caps_gap_fullscreen_and_zero_title_leak(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APPDATA", str(tmp_path))
    clock = _FakeClock(datetime(2026, 12, 18, 16, 0, 0, tzinfo=IST_TZ))
    idle = [45.0]  # User active within 2 min (<= 120s)
    quns = [QUNS_ACCEPTS_NOTIFICATIONS]
    is_fs = [False]
    mid_turn = [False]
    fg_proc = ["code.exe"]

    # Fake LLM that fails if called when proactive_use_llm=False
    llm_calls: list[str] = []

    class _NoCallLLM:
        def chat(self, prompt: str):
            llm_calls.append(prompt)
            return type("R", (), {"text": "Chai break le lo!"})()

    brain = _make_brain(
        tmp_path,
        clock,
        idle_box=idle,
        quns_box=quns,
        fs_box=is_fs,
        mid_turn_box=mid_turn,
        fg_proc_box=fg_proc,
        llm_client=_NoCallLLM(),
        proactive_use_llm=False,
    )
    brain.state.boredom = 85.0

    # 1. Suppressed during QUNS fullscreen / presentation / quiet-hours / locked states
    for bad_quns in (QUNS_NOT_PRESENT, QUNS_BUSY, QUNS_RUNNING_D3D_FULL_SCREEN, QUNS_PRESENTATION_MODE, QUNS_QUIET_TIME):
        quns[0] = bad_quns
        assert brain.tick().speech_text == ""
    quns[0] = QUNS_ACCEPTS_NOTIFICATIONS

    # Suppressed if user inactive > 120s or mid-turn or instant off switch
    idle[0] = 180.0
    assert brain.tick().speech_text == ""
    idle[0] = 30.0
    mid_turn[0] = True
    assert brain.tick().speech_text == ""
    mid_turn[0] = False
    brain.proactive_enabled = False
    assert brain.tick().speech_text == ""
    brain.proactive_enabled = True

    # 2. First proactive fires (0 tokens -> LLM NOT called)
    out1 = brain.tick()
    assert out1.speech_kind == "proactive"
    assert out1.speech_text
    assert len(llm_calls) == 0

    # 3. Blocked within 20-min minimum gap even if boredom pushed right back to 95
    clock.advance(minutes=19)
    brain.state.boredom = 95.0
    assert brain.tick().speech_text == ""

    # Fires at 20 min
    clock.advance(minutes=1)
    out2 = brain.tick()
    assert out2.speech_kind == "proactive"

    # Fires 3rd time 20 min later (with optional LLM sending ONLY foreground_process, never window titles)
    clock.advance(minutes=20)
    brain.state.boredom = 95.0
    brain.proactive_use_llm = True
    out3 = brain.tick()
    assert out3.speech_kind == "proactive"
    assert len(llm_calls) == 1
    assert "code.exe" in llm_calls[0]
    assert "title" not in llm_calls[0].lower()

    # 4th within same hour is BLOCKED by 3/hr hard cap even after 20 min (total elapsed < 60 min from #1)
    clock.advance(minutes=15)
    brain.state.boredom = 99.0
    assert brain.tick().speech_text == ""


def test_atomic_persistence_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APPDATA", str(tmp_path))
    target = tmp_path / "brain_state.json"
    clock = _FakeClock(datetime(2026, 12, 18, 13, 0, 0, tzinfo=IST_TZ))
    store = BrainStateStore(target, clock_fn=clock)

    orig = BrainState(
        energy=72.5,
        affection=81.0,
        annoyance=14.0,
        boredom=22.0,
        mood_label="happy",
        circadian_phase="awake",
        last_greet_date="2026-12-18",
    )
    store.save(orig)

    assert target.exists()
    assert list(tmp_path.glob("*.tmp")) == []
    parsed = json.loads(target.read_text(encoding="utf-8"))
    assert parsed["mood_label"] == "happy"

    loaded = store.load()
    assert loaded.energy == pytest.approx(72.5)
    assert loaded.affection == pytest.approx(81.0)
    assert loaded.last_greet_date == "2026-12-18"

    # Os.replace called atomically
    replaced_calls: list[tuple[str, str]] = []
    real_replace = os.replace

    def spy_replace(src, dst):
        replaced_calls.append((str(src), str(dst)))
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", spy_replace)
    store.save(loaded)
    assert len(replaced_calls) == 1
    assert replaced_calls[0][1] == str(target)
