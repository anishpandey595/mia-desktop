"""Human-like mouse trajectory & wheel detent physics (Jiwa motion.js port: Bezier, Minimum-Jerk, Fitts's law, overshoot)."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class PathPoint:
    x: int
    y: int
    t_ms: int


@dataclass(frozen=True)
class WheelStep:
    dy: int
    delay_ms: int


def minimum_jerk(t: float) -> float:
    """Minimum-jerk easing u(t) = t^3 * (10 - 15t + 6t^2) for t in [0, 1]."""
    c = max(0.0, min(1.0, float(t)))
    return c * c * c * (10.0 - 15.0 * c + 6.0 * c * c)


def _clamp_to(bounds: tuple[int, int, int, int] | None, x: float, y: float) -> tuple[float, float]:
    if bounds is None:
        return (x, y)
    bx, by, bw, bh = bounds
    cx = min(float(bx + max(1, bw) - 1), max(float(bx), x))
    cy = min(float(by + max(1, bh) - 1), max(float(by), y))
    return (cx, cy)


def duration_ms(distance: float, slow: bool = True) -> int:
    """Fitts's law duration: base + per * log2(1 + d / 24), clamped [170, 900] (slow) or [120, 700]."""
    d = max(0.0, float(distance))
    if slow:
        base, per, low, high = 200.0, 105.0, 170.0, 900.0
    else:
        base, per, low, high = 150.0, 85.0, 120.0, 700.0
    t = base + per * math.log2(1.0 + d / 24.0)
    return int(round(min(high, max(low, t))))


def _stroke(
    a: tuple[float, float],
    b: tuple[float, float],
    time_ms: int,
    bend: float,
    rand_fn: Callable[[], float],
    step_ms: int,
) -> list[tuple[float, float, float]]:
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    length = math.hypot(dx, dy) or 1.0
    cx = (a[0] + b[0]) / 2.0 - (dy / length) * bend
    cy = (a[1] + b[1]) / 2.0 + (dx / length) * bend
    count = max(1, int(round(float(time_ms) / float(max(1, step_ms)))))
    phase = rand_fn() * math.pi * 2.0
    tremor = min(1.2, length / 300.0)
    pts: list[tuple[float, float, float]] = []
    for i in range(1, count + 1):
        u = minimum_jerk(i / float(count))
        v = 1.0 - u
        wobble = math.sin(phase + u * math.pi * 3.0) * tremor * math.sin(u * math.pi)
        px = v * v * a[0] + 2.0 * v * u * cx + u * u * b[0] - (dy / length) * wobble
        py = v * v * a[1] + 2.0 * v * u * cy + u * u * b[1] + (dx / length) * wobble
        pts.append((px, py, (time_ms * i) / float(count)))
    return pts


def human_path(
    start: tuple[int, int],
    end: tuple[int, int],
    *,
    slow: bool = True,
    bounds: tuple[int, int, int, int] | None = None,
    rng: Any = None,
    step_ms: int = 8,
) -> list[PathPoint]:
    """Generate a curved, minimum-jerk human pointer path from start to exact end."""
    rand_fn = rng.random if hasattr(rng, "random") else (rng if callable(rng) else random.random)
    sx, sy = float(start[0]), float(start[1])
    ex, ey = float(end[0]), float(end[1])
    dx = ex - sx
    dy = ey - sy
    dist = math.hypot(dx, dy)
    end_clamped = _clamp_to(bounds, ex, ey)
    end_i = (int(round(end_clamped[0])), int(round(end_clamped[1])))
    if dist < 2.0:
        return [PathPoint(end_i[0], end_i[1], 0)]

    total_time = duration_ms(dist, slow=slow)
    sign = -1.0 if rand_fn() < 0.5 else 1.0
    bend = sign * min(80.0, dist * (0.03 + rand_fn() * 0.08))

    if dist > 240.0:
        over = min(14.0, dist * 0.025) * (0.6 + rand_fn() * 0.4)
        ux = dx / dist
        uy = dy / dist
        past = _clamp_to(bounds, ex + ux * over - uy * over * 0.3, ey + uy * over + ux * over * 0.3)
        main_ms = int(round(total_time * 0.84))
        settle_ms = max(70, total_time - main_ms)
        raw_pts = _stroke((sx, sy), past, main_ms, bend, rand_fn, step_ms)
        settle_pts = _stroke(past, end_clamped, settle_ms, 0.0, rand_fn, step_ms)
        raw_pts.extend((px, py, t + main_ms) for px, py, t in settle_pts)
        final_time = main_ms + settle_ms
    else:
        raw_pts = _stroke((sx, sy), end_clamped, total_time, bend, rand_fn, step_ms)
        final_time = total_time

    route: list[PathPoint] = []
    for px, py, t_val in raw_pts:
        cx, cy = _clamp_to(bounds, round(px), round(py))
        qx, qy = int(round(cx)), int(round(cy))
        if route and route[-1].x == qx and route[-1].y == qy:
            continue
        route.append(PathPoint(qx, qy, int(round(t_val))))

    if not route or route[-1].x != end_i[0] or route[-1].y != end_i[1]:
        route.append(PathPoint(end_i[0], end_i[1], final_time))
    return route


def settle_before_click(rng: Any = None) -> int:
    """Short varied pre-click settle pause in [45, 100] ms."""
    rand_fn = rng.random if hasattr(rng, "random") else (rng if callable(rng) else random.random)
    return int(round(45.0 + rand_fn() * 55.0))


def wheel_path(dy: int) -> list[WheelStep]:
    """Split scroll dy into integer 120-unit detents (max 16) so Windows apps never drop fractional ticks."""
    val = int(dy)
    if val == 0:
        return []
    sign = -1 if val < 0 else 1
    detents = max(1, int(round(abs(val) / 120.0)))
    target_total = sign * detents * 120
    count = min(16, detents)
    steps: list[WheelStep] = []
    sent = 0
    for i in range(1, count + 1):
        if i == count:
            total = target_total
        else:
            total = int(round((target_total * i) / float(count) / 120.0)) * 120
        delta = total - sent
        if delta == 0:
            continue
        delay = 0 if not steps else int(round(16.0 + 24.0 * abs((2.0 * i) / float(count) - 1.0)))
        steps.append(WheelStep(dy=delta, delay_ms=delay))
        sent = total
    return steps


__all__ = [
    "PathPoint",
    "WheelStep",
    "duration_ms",
    "human_path",
    "minimum_jerk",
    "settle_before_click",
    "wheel_path",
]
