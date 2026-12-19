"""15+ tests for Skydive ScreenAgent: Guide vs Act, Esc kill-switch, destructive lock, Single-App crop."""

from __future__ import annotations

import threading

import pytest
from PIL import Image

from jimmy_desktop.vision.screen_agent import (
    EscKillSwitch,
    ScreenAgent,
    SomBox,
    annotate_som_boxes,
    capture_screen_image,
    is_destructive_action,
)


def test_guide_mode_never_clicks() -> None:
    clicked: list[tuple[int, int]] = []
    agent = ScreenAgent(click_fn=lambda x, y: clicked.append((x, y)))
    res = agent.execute_step("click", mode="guide", target_rect=(100, 100, 200, 140))
    assert res.ok is True
    assert res.mode == "guide"
    assert res.highlight_rect == (100, 100, 200, 140)
    assert clicked == []


@pytest.mark.parametrize(
    "target_rect,expected_xy",
    [
        ((-100, -50, 20, 20), (0, 0)),
        ((2000, 1200, 2200, 1400), (1365, 767)),
        ((100, 200, 200, 300), (150, 250)),
    ],
)
def test_act_mode_clamps_out_of_bounds_coordinates(target_rect: tuple[int, int, int, int], expected_xy: tuple[int, int]) -> None:
    clicked: list[tuple[int, int]] = []
    agent = ScreenAgent(click_fn=lambda x, y: clicked.append((x, y)))
    res = agent.execute_step("click", mode="act", target_rect=target_rect, screen_rect=(0, 0, 1366, 768))
    assert res.ok is True
    assert clicked == [expected_xy]


def test_multithreaded_esc_kill_switch_aborts_mid_sequence() -> None:
    ks = EscKillSwitch()
    executed: list[int] = []

    def click_and_abort(x: int, y: int) -> None:
        executed.append(x)
        if len(executed) == 2:
            # Simulate Esc pressed from another thread mid-flight
            t = threading.Thread(target=ks.trigger)
            t.start()
            t.join()

    agent = ScreenAgent(kill_switch=ks, click_fn=click_and_abort)
    steps = [{"action_type": "click", "target_rect": (10 * i, 10, 10 * i + 20, 30)} for i in range(1, 6)]
    results = agent.execute_sequence(steps, mode="act")
    assert len(executed) == 2
    assert results[-1].aborted is True


@pytest.mark.parametrize("destructive_cmd", ["rm", "del", "shutdown", "format", "send_email"])
def test_destructive_actions_blocked_without_confirmation(destructive_cmd: str) -> None:
    assert is_destructive_action(destructive_cmd) is True
    agent = ScreenAgent()
    res = agent.execute_step(destructive_cmd, mode="act", confirmed=False, destructive_lock=True)
    assert res.ok is False
    assert res.requires_confirmation is True


def test_single_app_capture_and_som_annotation() -> None:
    img = capture_screen_image(scope="single_app", app_rect=(50, 50, 450, 350))
    assert isinstance(img, Image.Image)
    assert img.width == 400 and img.height == 300

    annotated = annotate_som_boxes(img, [SomBox(1, "Button", (20, 20, 120, 60))])
    assert annotated.size == img.size


def test_act_mode_type_text_and_esc_reset() -> None:
    typed: list[str] = []
    ks = EscKillSwitch()
    agent = ScreenAgent(kill_switch=ks, type_fn=lambda s: typed.append(s))
    ks.trigger()
    assert agent.execute_step("type_text", mode="act", text="hi").aborted is True
    ks.reset()
    res = agent.execute_step("type_text", mode="act", text="hello")
    assert res.ok is True
    assert typed == ["hello"]


def test_open_app_blocks_unlisted_binary() -> None:
    agent = ScreenAgent()
    res = agent.execute_step("open_app", mode="act", text="evil_unknown_bin")
    assert res.ok is False


@pytest.mark.parametrize("phrase", ["please rm -rf", "run format C:", "delete_file now"])
def test_destructive_phrase_detection(phrase: str) -> None:
    assert is_destructive_action("custom", phrase) is True

