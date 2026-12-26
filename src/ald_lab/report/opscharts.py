"""Charts of the 실험 운영 screens as inline SVG (no script, both themes through CSS classes).

Every chart has one axis, labels only where they help, and a text label on each status color. Colors come from
the report's tokens: ``--s1`` search, ``--s2`` top-5 confirmation, ``--s3`` cross-validation, ``--s4`` reproduction,
``--s5`` 설정 전파, ``--s6`` 2단계 P1 (신호 묶음 빼기), ``--s7`` 미래값 비교 (P3 · N2), ``--good`` / ``--warning`` for
states (with words next to them).
"""

from __future__ import annotations

import itertools
import math
from datetime import datetime, timedelta
from html import escape
from typing import Any

WEEKDAYS = "월화수목금토일"
ROLE_CLASS = {"search": "o-search", "confirm": "o-confirm", "cv": "o-cv", "refcheck": "o-ref", "spread": "o-spread",
              "ablation": "o-abl", "compare": "o-cmp"}
P1_HEAD = {"pressure": "압력계", "temp": "온도 실측", "heater": "히터·제어", "gas": "가스 유량", "valve": "밸브", "rf": "RF",
           "apc": "APC", "recipe": "레시피 설정", "aux": "보조 계측"}


def _e(value: Any) -> str:
    return escape(str(value), quote=True)


def text_width(text: str, size: float) -> float:
    """Rough width of a label: Hangul about one em, Latin and digits about 0.58 em."""

    return sum(size * (1.0 if ord(c) > 0x2E80 else 0.58) for c in str(text))


def txt(x: float, y: float, text: Any, cls: str = "o-t", anchor: str = "start", halo: bool = False) -> str:
    extra = " o-halo" if halo else ""
    return f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}{extra}" text-anchor="{anchor}">{_e(text)}</text>'


def fit_text(text: str, size: float, room: float) -> str:
    """``text`` cut to ``room`` pixels with "…" at the end (whole when it fits, empty when nothing does)."""

    if text_width(text, size) <= room:
        return text
    out = text
    while out and text_width(out + "…", size) > room:
        out = out[:-1]
    out = out.rstrip(" ·,")
    return out + "…" if out else ""


def _svg(width: float, height: float, body: list[str], label: str) -> str:
    return (f'<svg class="ops-chart" viewBox="0 0 {width:.0f} {height:.0f}" role="img" aria-label="{_e(label)}">'
            + "".join(body) + "</svg>")


def day_label(day: datetime) -> str:
    return f"{day:%m-%d} ({WEEKDAYS[day.weekday()]})"


def window(times: list[datetime], now: datetime, *, back_days: float = 6, ahead_hours: float = 12) -> tuple[datetime, datetime]:
    """A time window from the earliest time (at most ``back_days`` back, floored to 6 h) to the latest (at least
    ``ahead_hours`` after now, ceiled to midnight)."""

    lo = max(min(times + [now]), now - timedelta(days=back_days))
    hi = max(times + [now + timedelta(hours=ahead_hours)])
    lo = lo.replace(minute=0, second=0, microsecond=0) - timedelta(hours=lo.hour % 6)
    hi = (hi + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return lo, hi


# ----------------------------------------------------------------------------- lanes (schedule, queue timeline)

def merge_blocks(blocks: list[dict[str, Any]], gap_minutes: float = 10) -> list[dict[str, Any]]:
    """Blocks of the same class and state that touch (less than ``gap_minutes`` apart) as one block: a study's ten
    cross-validation requests of a few minutes each are one bar, not ten slivers."""

    out: list[dict[str, Any]] = []
    for b in sorted((b for b in blocks if b.get("start") is not None), key=lambda b: b["start"]):
        last = out[-1] if out else None
        if (last is not None and last.get("cls") == b.get("cls") and last.get("state") == b.get("state")
                and last.get("end") is not None and b["start"] - last["end"] <= timedelta(minutes=gap_minutes)):
            last["end"] = max(last["end"], b.get("end") or b["start"])
            continue
        out.append(dict(b))
    return out


def note_spot(spans: list[tuple[float, float]], done_ends: list[float], planned_starts: list[float], w: float,
              lo: float, hi: float) -> tuple[float, str, float]:
    """Where a row's note goes: ``(x, anchor, room in px)``, never left of ``lo`` (the row labels) or right of ``hi``.

    In order: right after the finished blocks when a later planned block leaves room (the result next to what
    produced it, not after a check planned much later), after every block, the widest gap between blocks (after the
    confirmation, before a later check), then just before the first block. When none holds the whole note, the
    widest of them if it is at least 120 px (the note is cut to fit), else over the row's own bars from its first
    block (the halo keeps the words readable)."""

    spans = sorted(spans)
    first, last = spans[0][0], max(e for _, e in spans)
    spots: list[tuple[float, str, float]] = []
    later = [s for s in planned_starts if done_ends and s > max(done_ends)]
    if later:
        spots.append((max(done_ends) + 6, "start", min(later) - max(done_ends) - 12))
    spots.append((last + 6, "start", hi - last - 6))
    gaps, reach = [], spans[0][1]
    for start, end in spans[1:]:
        if start - reach > 12:
            gaps.append((reach + 6, "start", start - reach - 12))
        reach = max(reach, end)
    spots += sorted(gaps, key=lambda g: -g[2])
    spots.append((first - 6, "end", first - 6 - lo))
    whole = next((s for s in spots if s[2] >= w), None)
    if whole:
        return whole
    widest = max(spots, key=lambda s: s[2])
    if widest[2] >= 120:
        return widest
    x = min(max(lo, first), hi - 60)
    return x, "start", hi - x


def lanes(rows: list[dict[str, Any]], now: datetime, t0: datetime, t1: datetime, *, width: int = 1128,
          label_w: int = 170, pitch: int = 19, bar: int = 10, empty_from: datetime | None = None,
          ticks: str = "day", label: str = "일정") -> str:
    """Rows of time blocks on one time axis.

    ``rows``: ``{"label", "strong", "blocks": [{"start", "end", "cls", "state"}], "note", "note_cls"}``. A block in
    state ``running`` is drawn as its planned extent (dashed) filled up to now; ``queued`` and ``ghost`` blocks are
    dashed outlines. ``empty_from`` draws the amber band from when the queue runs dry. A row's note goes where it
    fits (:func:`note_spot`) and never over the row labels; one cut short keeps its full text as a tooltip."""

    right = 8
    hours = max(1.0, (t1 - t0).total_seconds() / 3600)
    k = (width - label_w - right) / hours

    def x(t: datetime) -> float:
        return label_w + min(max((t - t0).total_seconds() / 3600, 0), hours) * k

    top = 30
    base = top + len(rows) * pitch + 4
    height = base + 24
    out = []
    if ticks == "day":
        day = (t0 + timedelta(days=1)).replace(hour=0, minute=0)
        if t0.hour == 0 and t0.minute == 0:
            day = t0
        while day <= t1:
            out.append(f'<line class="o-grid" x1="{x(day):.1f}" x2="{x(day):.1f}" y1="{top - 6}" y2="{base}"/>')
            day += timedelta(days=1)
        day = t0.replace(hour=0, minute=0)
        while day < t1:
            mid = max(day, t0) + (min(day + timedelta(days=1), t1) - max(day, t0)) / 2
            if (min(day + timedelta(days=1), t1) - max(day, t0)).total_seconds() / 3600 * k > 64:
                out.append(txt(x(mid), base + 17, day_label(day), "o-m", "middle"))
            day += timedelta(days=1)
    else:  # every 6 hours, days marked at midnight
        t = t0.replace(minute=0) + timedelta(hours=(6 - t0.hour % 6) % 6)
        while t < t1:
            strong = t.hour == 0
            out.append(f'<line class="{"o-axis" if strong else "o-grid"}" x1="{x(t):.1f}" x2="{x(t):.1f}" '
                       f'y1="{top - 6}" y2="{base}"/>')
            out.append(txt(x(t) + (4 if strong else 0), base + 16, day_label(t) if strong else f"{t:%H}시",
                           "o-t" if strong else "o-m", "start" if strong else "middle"))
            t += timedelta(hours=6)
    out.append(f'<line class="o-axis" x1="{label_w}" x2="{width - right}" y1="{base}" y2="{base}"/>')
    notes = []
    for i, row in enumerate(rows):
        y = top + i * pitch
        attrs = f' data-prop="{_e(row["prop"])}"' if row.get("prop") else ""
        group = [f"<g{attrs}>"]
        group.append(txt(label_w - 10, y + bar - 1, row["label"], "o-b" if row.get("strong") else "o-t", "end"))
        ends, starts, done_ends, planned_starts, spans = [], [], [], [], []
        for b in merge_blocks(row.get("blocks") or []):
            start, end = b["start"], b.get("end")
            if start is None:
                continue
            xs = x(start)
            state = b.get("state")
            cls = b.get("cls") or "o-search"
            if state == "running":
                xe = x(end) if end else x(now) + 2
                xn = x(now)
                group.append(f'<rect class="o-plan {cls}-o" x="{xs:.1f}" y="{y}" width="{max(xe - xs, 2):.1f}" height="{bar}" rx="2"/>')
                group.append(f'<rect class="{cls}" x="{xs:.1f}" y="{y}" width="{max(xn - xs, 2):.1f}" height="{bar}" rx="2"/>')
                ends.append(max(xe, xn))
            elif state in ("queued", "ghost"):
                xe = x(end) if end else xs + 6
                group.append(f'<rect class="o-plan {cls}-o{" o-ghost" if state == "ghost" else ""}" x="{xs:.1f}" y="{y}" '
                             f'width="{max(xe - xs, 3):.1f}" height="{bar}" rx="2"/>')
                ends.append(xe)
                planned_starts.append(xs)
            else:
                xe = x(end or start)
                faded = " o-faded" if state in ("failed", "cancelled") else ""
                group.append(f'<rect class="{cls}{faded}" x="{xs:.1f}" y="{y}" width="{max(xe - xs, 2):.1f}" height="{bar}" rx="2"/>')
                ends.append(xe)
                done_ends.append(xe)
            starts.append(xs)
            spans.append((xs, max(ends[-1], xs)))
        if row.get("note") and spans:
            note = str(row["note"])
            cls_note = row.get("note_cls") or "o-t"
            at, anchor, room = note_spot(spans, done_ends, planned_starts, text_width(note, 11.5), label_w + 4, width - right)
            shown = fit_text(note, 11.5, room)
            tip = f"<title>{_e(note)}</title>" if shown != note else ""
            notes.append((f"<g{attrs}>", tip + txt(at, y + bar - 1, shown, cls_note, anchor, True)))
        group.append("</g>")
        out.extend(group)
    if t0 <= now <= t1:
        xn = x(now)
        out.append(f'<line class="o-now" x1="{xn:.1f}" x2="{xn:.1f}" y1="6" y2="{base}"/>')
    for opener, item in notes:  # labels over the now line, with a halo
        out.append(opener + item + "</g>")
    now_word = f"지금 {now:%m-%d %H:%M}" if t0 <= now <= t1 else ""
    empty_word = ""
    if empty_from is not None and empty_from < t1:  # the date too when it is not today: "19:40" next to "지금 12-21" read as today
        when = f"{empty_from:%H:%M}" if empty_from.date() == now.date() else f"{empty_from:%m-%d %H:%M}"
        empty_word = f"{when}부터 대기열 비어 있음"
    spans = []  # (left, right) of the labels drawn on the top line
    if empty_word:
        xw = x(max(empty_from, t0))
        out.append(f'<rect class="o-warnfill" x="{xw:.1f}" y="18" width="{max(width - right - xw, 2):.1f}" height="4" rx="2"/>')
        out.append(f'<circle class="o-warnfill" cx="{xw + 4:.1f}" cy="10" r="3.5"/>')
        w = text_width(empty_word, 11.5)
        if xw + 11 + w <= width - right:
            spans.append((xw + 11, xw + 11 + w, empty_word, "start"))
        else:
            spans.append((xw - 4 - w, xw - 4, empty_word, "end"))
    if now_word:
        xn = x(now)
        w = text_width(now_word, 11.5)
        place = (xn - 5 - w, xn - 5, now_word, "end") if xn - 5 - w > label_w else (xn + 5, xn + 5 + w, now_word, "start")
        if spans and place[0] < spans[0][1] + 8 and spans[0][0] < place[1] + 8:  # they would overlap: one label
            word = f"{now_word} · {empty_word}"
            w = text_width(word, 11.5)
            place = (xn - 5 - w, xn - 5, word, "end") if xn - 5 - w > label_w else (xn + 5, xn + 5 + w, word, "start")
            spans = []
        spans.append(place)
    for left_x, right_x, word, anchor in spans:
        out.append(txt(right_x if anchor == "end" else left_x, 15, word, "o-b", anchor))
    return _svg(width, height, out, label)


# ----------------------------------------------------------------------------- small multiples

def best_curve(curve: list[list[float]], record: float | None, confirmed: float | None, budget: int, *,
               axis_labels: bool, width: int = 150, height: int = 70) -> str:
    """Best-so-far of one search against its record (= 100), on completed trials 0 … budget; the orange dot is the
    top-5 confirmation (seed mean). Values outside 30~140 sit on the edge."""

    left, right, top, bottom = 22, 6, 5, 6
    lo, hi = 30.0, 140.0
    budget = max(1, int(budget or 150))

    def x(t: float) -> float:
        return left + min(t, budget) / budget * (width - left - right)

    def y(v: float) -> float:
        return top + (hi - min(max(v, lo), hi)) / (hi - lo) * (height - top - bottom)

    out = []
    for v in (50, 100):
        out.append(f'<line class="{"o-ref100" if v == 100 else "o-grid"}" x1="{left}" x2="{width - right}" '
                   f'y1="{y(v):.1f}" y2="{y(v):.1f}"/>')
        if axis_labels:
            out.append(txt(left - 4, y(v) + 3.5, v, "o-m o-s9", "end"))
    out.append(f'<line class="o-axis" x1="{left}" x2="{width - right}" y1="{height - bottom}" y2="{height - bottom}"/>')
    scale = record or (curve[0][1] if curve else None)
    if curve and scale:
        pts = [(float(t), float(v) / float(scale) * 100) for t, v in curve]
        d = f"M{x(pts[0][0]):.1f},{y(pts[0][1]):.1f}"
        for (_, va), (b, vb) in itertools.pairwise(pts):
            d += f" L{x(b):.1f},{y(va):.1f} L{x(b):.1f},{y(vb):.1f}"
        d += f" L{x(budget):.1f},{y(pts[-1][1]):.1f}"
        out.append(f'<path class="o-curve" d="{d}"/>')
        if confirmed is not None:
            out.append(f'<circle class="o-dot2" cx="{x(budget):.1f}" cy="{y(float(confirmed) / float(scale) * 100):.1f}" r="3.4"/>')
    else:
        out.append(txt((left + width - right) / 2, y(75), "trial이 쌓이면 그려짐", "o-m o-s9", "middle"))
    return _svg(width, height, out, "최고 기록 변화")


# ----------------------------------------------------------------------------- bars and lines

def change_bars(items: list[dict[str, Any]], *, width: int = 344, label_w: int = 96, zero: str = "지금 설정") -> str:
    """Horizontal bars of a change in % against the current setting at 0 (``zero`` names it). A gain (negative) goes
    left in blue: solid when measured on the five folds (``basis`` ``cv``) or estimated (``est``), light on the
    validation runs only; no gain is gray. A dashed outline reaches ``potential`` (the open decisions taken as the
    evidence says); a row without a value says so. Hovering a row shows its ``tip``."""

    if not items:
        return ""
    values = [float(v) for i in items for v in (i.get("change"), i.get("potential")) if v is not None] or [0.0]
    lo = min(-10.0, math.floor(min(values) / 10) * 10 - 2)
    hi = max(4.0, math.ceil(max(values) / 5) * 5 + 2)
    # words right of zero (no gain, not measured yet) get room so they are never cut at the edge
    words = [_change_word(float(i["change"])) for i in items if i.get("change") is not None and float(i["change"]) >= 0]
    words += ["실측 전"] if any(i.get("change") is None for i in items) else []
    right, top, pitch, bar = 8 + max((text_width(w, 11) + 5 for w in words), default=0), 6, 23, 13
    k = (width - label_w - right) / (hi - lo)

    def x(v: float) -> float:
        return label_w + (v - lo) * k

    base = top + len(items) * pitch + 2
    out = []
    step = 10 if hi - lo <= 70 else 20
    v = -step
    while v > lo:
        out.append(f'<line class="o-grid" x1="{x(v):.1f}" x2="{x(v):.1f}" y1="{top - 4}" y2="{base}"/>')
        out.append(txt(x(v), base + 15, f"{v:.0f}%", "o-m", "middle"))
        v -= step
    out.append(txt(x(0), base + 15, "0", "o-m", "middle"))
    out.append(txt(width - 2, base + 30, f"0 = {zero} · 왼쪽일수록 오차가 줄어듦", "o-m", "end"))
    for i, item in enumerate(items):
        y = top + i * pitch
        row = [txt(label_w - 9, y + bar - 2, fit_text(str(item["label"]), 11, label_w - 12), "o-t", "end")]
        value, potential = item.get("change"), item.get("potential")
        x0 = x(0)
        if value is None:
            row.append(txt(x0 + 5, y + bar - 2.5, "실측 전", "o-m", "start"))
        else:
            value = float(value)
            xv = x(value)
            left = xv
            if potential is not None and float(potential) < min(value, 0.0):
                xp = x(float(potential))
                row.append(f'<rect class="o-search-o o-ghost" x="{xp:.1f}" y="{y - 1}" width="{x0 - xp:.1f}" '
                           f'height="{bar + 2}" rx="2"/>')
                left = min(left, xp)
            light = item.get("basis") == "validation"
            cls = ("o-searchl" if light else "o-search") if value < 0 else "o-none"
            row.append(f'<rect class="{cls}" x="{min(x0, xv):.1f}" y="{y}" width="{max(abs(xv - x0), 2):.1f}" '
                       f'height="{bar}" rx="2"/>')
            word = _change_word(value)
            if value < 0 and abs(xv - x0) > text_width(word, 11) + 12:
                row.append(txt(xv + 6, y + bar - 2.5, word, "o-b" if light else "o-in", "start"))
            elif value < 0:
                row.append(txt(left - 5, y + bar - 2.5, word, "o-b", "end"))
            else:
                row.append(txt(xv + 5, y + bar - 2.5, word, "o-m", "start"))
        tip = item.get("tip")
        out.append(f"<g><title>{_e(tip)}</title>{''.join(row)}</g>" if tip else "".join(row))
    out.append(f'<line class="o-zero" x1="{x(0):.1f}" x2="{x(0):.1f}" y1="{top - 4}" y2="{base}"/>')
    return _svg(width, base + 35, out, "지금 설정 대비 변화")


def _change_word(value: float) -> str:
    return "0%" if abs(value) < 0.05 else f"{value:+.1f}%"


def progress_line(points: list[tuple[str, float, str]], estimate: dict[str, Any] | None, *, width: int = 344) -> str:
    """The remaining error over the dates (baseline = 100), the estimate dashed after the last point."""

    labels = [p[0] for p in points] + ([estimate["label"]] if estimate else [])
    values = [p[1] for p in points] + ([estimate["value"]] if estimate else [])
    left, right, top, bottom, height = 30, 16, 16, 44, 222
    hi = max(5.0, math.ceil(max(values) / 5) * 5)
    plot = height - top - bottom
    k = (width - left - right) / max(1, len(labels) - 1)

    def x(i: int) -> float:
        return left + i * k

    def y(v: float) -> float:
        return top + (hi - v) / hi * plot

    out = []
    v = 0.0
    while v <= hi:
        out.append(f'<line class="{"o-axis" if v == 0 else "o-grid"}" x1="{left}" x2="{width - right}" y1="{y(v):.1f}" y2="{y(v):.1f}"/>')
        out.append(txt(left - 7, y(v) + 4, f"{v:g}", "o-m", "end"))
        v += 5
    if estimate:
        labels[-1] = "추정"  # the card's subtitle says what the estimate includes
    every = 1 if len(labels) <= 9 else 2
    for i, lab in enumerate(labels):
        if i % every == 0 or i == len(labels) - 1:
            out.append(txt(x(i), height - bottom + 16, lab, "o-t" if estimate and i == len(labels) - 1 else "o-m", "middle"))
    n = len(points)
    d = " ".join(f"{'M' if i == 0 else 'L'}{x(i):.1f},{y(p[1]):.1f}" for i, p in enumerate(points))
    out.append(f'<path class="o-line" d="{d}"/>')
    if estimate:
        out.append(f'<path class="o-line o-dash" d="M{x(n - 1):.1f},{y(points[-1][1]):.1f} L{x(n):.1f},{y(estimate["value"]):.1f}"/>')
        out.append(f'<circle class="o-hollow" cx="{x(n):.1f}" cy="{y(estimate["value"]):.1f}" r="3.5"/>')
        out.append(txt(x(n), y(estimate["value"]) + 18, f"{estimate['value']:.1f}", "o-b", "middle"))
    for i in (0, n - 1):
        out.append(f'<circle class="o-pt" cx="{x(i):.1f}" cy="{y(points[i][1]):.1f}" r="3.5"/>')
    out.append(txt(x(0) + 7, y(points[0][1]) + 4, f"{points[0][1]:g}", "o-b", "start"))
    if n > 1:
        out.append(txt(x(n - 1), y(points[-1][1]) - 9, f"{points[-1][1]:g}", "o-b", "middle"))
    for i, p in enumerate(points[1:-1], start=1):  # the notes of the big steps, above the line, inside the chart
        if p[2] and points[i - 1][1] - p[1] >= 1.5:
            if x(i) + 4 + text_width(p[2], 11) <= width - right:
                out.append(txt(x(i) + 4, y(p[1]) - 9, p[2], "o-m", "start", True))
            else:  # no room on the right: below the line (it falls from the left, so that side is clear)
                out.append(txt(x(i) - 4, y(p[1]) + 18, p[2], "o-m", "end", True))
    return _svg(width, height, out, "남은 오차 변화")


def cv_cells(rows: list[dict[str, Any]], *, width: int = 344, label_w: int = 104) -> str:
    """One row per study, one cell per fold: green where the new setting won, gray where the current one did, blue
    running, dashed waiting, empty not queued; the verdict at the end."""

    top, pitch, ch, gap = 20, 16, 11, 4
    label_w = int(min(150, max(label_w, max((text_width(r["title"], 12) for r in rows), default=0) + 14)))
    cw = int(max(16, min(28, (width - label_w - 70) / 5 - gap)))
    out = []
    for f in range(5):
        out.append(txt(label_w + f * (cw + gap) + cw / 2, 12, f"{f + 1}", "o-m o-s10", "middle"))
    vx = label_w + 5 * (cw + gap) + 4
    out.append(txt(vx, 12, "판정", "o-m o-s10"))
    for r, row in enumerate(rows):
        y = top + r * pitch
        out.append(txt(label_w - 8, y + ch - 1, row["title"], "o-t", "end"))
        for f, cell in enumerate(row["cells"]):
            cls = {"win": "o-goodfill", "lose": "o-nonefill", "run": "o-search", "wait": "o-cell o-dashed"}.get(cell["state"], "o-cell")
            out.append(f'<rect class="{cls}" x="{label_w + f * (cw + gap):.1f}" y="{y}" width="{cw}" height="{ch}" rx="2.5"/>')
        out.append(f'<g><title>{_e(row.get("detail") or row["verdict"])}</title>'
                   + txt(vx, y + ch - 1, row["verdict"], "o-b" if row.get("done") else "o-m") + "</g>")
    return _svg(width, top + len(rows) * pitch + 4, out, "교차검증 묶음별 결과")


def fold_dumbbell(folds: list[dict[str, Any]], unit: str, *, metric: str = "MAE", width: int = 330) -> str:
    """Current (gray) and new (blue) setting per fold with the change in % at the right, and under them the one
    average the verdict uses: the mean of the per-fold changes. (Until 12-21 a row also showed the change of the
    fold-mean MAE, a second "평균" that differed when one fold's error was much larger.)"""

    rows = []
    for i, f in enumerate(folds):
        cur, new = f.get("current"), f.get("best")
        if cur is None or new is None:
            continue
        change = f.get("change_pct")
        rows.append((f"묶음 {i + 1}", float(cur), float(new),
                     float(change) if change is not None else ((float(new) / float(cur) - 1) * 100 if cur else 0.0)))
    if not rows:
        return ""
    values = [v for r in rows for v in r[1:3]]
    span = max(values) - min(values) or abs(max(values)) * 0.1 or 1.0
    lo, hi = min(values) - span * 0.15, max(values) + span * 0.15
    left, right, top, pitch = 70, 54, 26, 27
    k = (width - left - right) / (hi - lo)

    def x(v: float) -> float:
        return left + (v - lo) * k

    base = top + len(rows) * pitch
    out = []
    for i in range(4):
        v = lo + (hi - lo) * i / 3
        out.append(f'<line class="o-grid" x1="{x(v):.1f}" x2="{x(v):.1f}" y1="{top - 4}" y2="{base}"/>')
        out.append(txt(x(v), base + 15, f"{v:.3g}", "o-m", "middle"))
    for i, (lab, cur, new, change) in enumerate(rows):
        yy = top + i * pitch + 8
        out.append(txt(left - 10, yy + 4, lab, "o-t", "end"))
        out.append(f'<line class="o-stem" x1="{x(new):.1f}" x2="{x(cur):.1f}" y1="{yy}" y2="{yy}"/>')
        out.append(f'<circle class="o-nonefill" cx="{x(cur):.1f}" cy="{yy}" r="5"/>')
        out.append(f'<circle class="o-search" cx="{x(new):.1f}" cy="{yy}" r="5"/>')
        out.append(txt(width - 10, yy + 4, f"{change:+.1f}%", "o-b" if change < 0 else "o-t", "end"))
    mean = sum(r[3] for r in rows) / len(rows)
    yy = base + 36
    out.append(f'<line class="o-axis" x1="{left - 50}" x2="{width - 10}" y1="{base + 22}" y2="{base + 22}"/>')
    out.append(txt(left - 50, yy + 4, "묶음별 변화의 평균 (판정 기준)", "o-t"))
    out.append(txt(width - 10, yy + 4, f"{mean:+.1f}%", "o-b", "end"))
    out.append('<circle class="o-nonefill" cx="64" cy="12" r="4.5"/>' + txt(72, 16, "지금 설정", "o-t"))
    out.append('<circle class="o-search" cx="136" cy="12" r="4.5"/>' + txt(144, 16, "새 설정", "o-t"))
    out.append(txt(width - 10, 16, f"{metric} ({unit})" if unit else metric, "o-m", "end"))
    return _svg(width, yy + 14, out, "묶음별 지금 설정과 새 설정")


def daily_stack(days: list[dict[str, Any]], *, width: int = 700, height: int = 170) -> str:
    """GPU-busy hours per day, stacked by kind (search, confirmation, check, 설정 전파, P1, 미래값 비교, other), on a
    0~24 h axis."""

    left, right, top, bottom = 30, 8, 10, 26
    plot = height - top - bottom
    slot = (width - left - right) / max(1, len(days))
    bar = min(28.0, slot * 0.62)

    def y(h: float) -> float:
        return top + (24 - min(h, 24)) / 24 * plot

    out = []
    for h in (0, 6, 12, 18, 24):
        out.append(f'<line class="{"o-axis" if h == 0 else "o-grid"}" x1="{left}" x2="{width - right}" y1="{y(h):.1f}" y2="{y(h):.1f}"/>')
        out.append(txt(left - 6, y(h) + 4, f"{h}", "o-m", "end"))
    for i, d in enumerate(days):
        cx = left + slot * (i + 0.5)
        acc = 0.0
        for key, cls in (("search", "o-search"), ("confirm", "o-confirm"), ("cv", "o-cv"), ("spread", "o-spread"),
                         ("ablation", "o-abl"), ("compare", "o-cmp"), ("other", "o-nonefill")):
            h = float(d.get(key) or 0)
            if h <= 0:
                continue
            out.append(f'<rect class="{cls}" x="{cx - bar / 2:.1f}" y="{y(acc + h):.1f}" width="{bar:.1f}" '
                       f'height="{max(y(acc) - y(acc + h), 0.8):.1f}"/>')
            acc += h
        if i % max(1, len(days) // 7) == 0 or i == len(days) - 1:
            out.append(txt(cx, height - bottom + 16, f"{d['day']:%m-%d}", "o-m", "middle"))
    return _svg(width, height, out, "날짜별 GPU 사용 시간")


def ablation_grid(rows: list[dict[str, Any]], *, width: int = 1128) -> str:
    """2단계 P1: per study (row) and signal group (column) how the error changes when the group is left out, written
    in the cell. Blue: the model needs the group (빼면 나빠짐); green: it does better without it (빼면 좋아짐);
    outlined: within the seed noise (차이 작음); dashed: waiting; "-": the group is not among the inputs."""

    keys = list(P1_HEAD)
    label_w = int(min(230, max(120, max((text_width(r["title"], 12) for r in rows), default=0) + 16)))
    cw = (width - label_w - 6) / len(keys)
    ch, pitch, top = 24, 30, 26
    out = [txt(label_w + j * cw + cw / 2, 15, P1_HEAD[k], "o-m", "middle") for j, k in enumerate(keys)]
    for i, row in enumerate(rows):
        y = top + i * pitch
        out.append(txt(label_w - 10, y + ch / 2 + 4, row["title"], "o-t", "end"))
        groups = {g["key"]: g for g in row.get("groups") or []}
        for j, key in enumerate(keys):
            g = groups.get(key) or {"state": "wait", "name": P1_HEAD[key]}
            x, w, cx = label_w + j * cw + 3, cw - 6, label_w + j * cw + cw / 2
            state = g["state"]
            if state == "skip":
                out.append(f'<g><title>{_e(g.get("name"))}: {_e(g.get("reason") or "입력에 없음")}</title>'
                           + txt(cx, y + ch / 2 + 4, "-", "o-m", "middle") + "</g>")
                continue
            change = g.get("change_pct")
            word = {"wait": "대기", "fail": "실패"}.get(state) or (
                "-" if change is None else f"{change:+.1f}%" if abs(change) < 10 else f"{change:+.0f}%")
            cls = {"need": "o-need", "drop": "o-drop", "wait": "o-cell o-dashed"}.get(state, "o-cell")
            tip = f"{g.get('name')}"
            if g.get("removed"):
                tip += f" · 컬럼 {g['removed']}개 뺌"
            if change is not None:
                tip += f" · 기록 입력 대비 {change:+.1f}% (seed {g.get('seeds', '?')}개)"
            out.append(f'<g><title>{_e(tip)}</title><rect class="{cls}" x="{x:.1f}" y="{y}" width="{w:.1f}" '
                       f'height="{ch}" rx="3"/>'
                       + txt(cx, y + ch / 2 + 4, word, "o-b" if state in ("need", "drop") else "o-m", "middle") + "</g>")
    return _svg(width, top + len(rows) * pitch + 2, out, "신호 묶음을 하나씩 뺐을 때 오차 변화")


def fcx_grid(rows: list[dict[str, Any]], words: dict[str, str], *, width: int = 1128) -> str:
    """2단계 P3 · 3단계 N2: per target (row) and way of forecasting (column) the error change against the 1 s runs of
    the same setting, written in the cell with its verdict. Green: better beyond the noise band (좋아짐); amber: worse
    (나빠짐); outlined: within it (차이 작음); dashed: waiting or running; "-": not queued. Hovering shows the errors."""

    keys = [k for k in words if k != "1s"]
    label_w = int(min(230, max(130, max((text_width(f"{r['title']} · {r['setting']}", 12) for r in rows), default=0) + 16)))
    cw = (width - label_w - 6) / len(keys)
    ch, pitch, top = 24, 30, 26
    out = [txt(label_w + j * cw + cw / 2, 15, words[k], "o-m", "middle") for j, k in enumerate(keys)]
    for i, row in enumerate(rows):
        y = top + i * pitch
        out.append(txt(label_w - 10, y + ch / 2 + 4, f"{row['title']} · {row['setting']}", "o-t", "end"))
        unit = row.get("unit") or "단위 미확인"
        for j, key in enumerate(keys):
            c = row["cells"].get(key) or {"state": "none"}
            x, w, cx = label_w + j * cw + 3, cw - 6, label_w + j * cw + cw / 2
            state = c["state"]
            if state == "none":
                out.append(f"<g><title>{_e(words[key])}: 아직 안 넣음</title>" + txt(cx, y + ch / 2 + 4, "-", "o-m", "middle")
                           + "</g>")
                continue
            verdict = {"better": "좋아짐", "worse": "나빠짐", "same": "차이 작음"}.get(state)
            if verdict and c.get("change") is not None:
                word = f"{_change_word(float(c['change']))} · {verdict}"
            else:
                word = {"run": "진행 중", "wait": "대기", "calc": "계산 중", "fail": "실패"}.get(state, state)
            cls = {"better": "o-drop", "worse": "o-worse", "run": "o-cell o-dashed", "wait": "o-cell o-dashed",
                   "calc": "o-cell o-dashed"}.get(state, "o-cell")
            tip = f"{row['title']} {words[key]} ({row['setting']})"
            if c.get("before") is not None and c.get("after") is not None:
                tip += f" · 오차 1초 {float(c['before']):.4g}, 이 방식 {float(c['after']):.4g} {unit}"
            if c.get("in_change") is not None and c.get("out_change") is not None:
                tip += f" · 사이클 안 {_change_word(float(c['in_change']))}, 밖 {_change_word(float(c['out_change']))}"
            if c.get("basis") == "cv":
                tip += f" · 교차검증 5묶음 중 {c.get('wins')}묶음에서 나음"
            elif c.get("band") is not None:
                tip += f" · 기준 ±{float(c['band']):.1f}% (seed {c.get('seeds')}개)"
            out.append(f'<g><title>{_e(tip)}</title><rect class="{cls}" x="{x:.1f}" y="{y}" width="{w:.1f}" '
                       f'height="{ch}" rx="3"/>'
                       + txt(cx, y + ch / 2 + 4, word, "o-b" if state in ("better", "worse") else "o-m", "middle") + "</g>")
    return _svg(width, top + len(rows) * pitch + 2, out, "미래값 예측 방식별 오차 변화")


def distance_words(seconds: float) -> str:
    """A forecast distance as people say it: 60 → "1분", 90 → "90초"."""

    seconds = float(seconds)
    return f"{seconds / 60:g}분" if seconds >= 60 and seconds % 60 == 0 else f"{seconds:g}초"


def distance_lines(panel: dict[str, Any], horizons: list[int], methods: tuple[tuple[str, str, str, bool], ...], *,
                   reference_words: str, axis_labels: bool, width: int = 276, height: int = 176, top_value: float = 160.0,
                   names: dict[str, str] | None = None, value_words: str = "MAE") -> str:
    """장기 예측 L0 · L1, one target: each method's error at each distance with the reference (레시피 일정 평균) = 100
    at every distance, lines over the distances (evenly spaced, so 1 · 5 · 10 · 30 min read as steps, not as time).
    Dashed lines are references (L0: they know the future step times; L1: the best L0 baseline). A point above
    ``top_value`` sits on the top edge, hollow; hovering a point shows the error in the target's unit, and for a line
    made of several methods (``names`` per distance in the method entry) which one it is (``names``: label → words).
    ``value_words`` names the value (구간 예측 draws the 90% range width) and a method's ``note`` per distance is added
    to its tooltip."""

    names = names or {}

    left, right, top, bottom = (30 if axis_labels else 10), 10, 10, 24
    plot_w, plot_h = width - left - right, height - top - bottom
    n = max(1, len(horizons) - 1)

    def x(i: int) -> float:
        return left + (i / n if len(horizons) > 1 else 0.5) * plot_w

    def y(v: float) -> float:
        return top + (top_value - min(max(v, 0.0), top_value)) / top_value * plot_h

    out = []
    for v in (0, 50, 100, 150):
        if v > top_value:
            continue
        cls = "o-axis" if v == 0 else ("o-ref100" if v == 100 else "o-grid")
        out.append(f'<line class="{cls}" x1="{left}" x2="{width - right}" y1="{y(v):.1f}" y2="{y(v):.1f}"/>')
        if axis_labels:
            out.append(txt(left - 5, y(v) + 3.5, v, "o-m o-s9", "end"))
    for i, h in enumerate(horizons):
        out.append(txt(x(i), height - 8, distance_words(h), "o-m", "middle"))
    unit = panel.get("unit") or "단위 미확인"
    ref = (panel["methods"].get("schedule") or {}).get("mae") or {}
    for label, words, cls, _ in methods:
        m = panel["methods"].get(label)
        if not m or not m.get("index"):
            continue
        pts = [(i, m["index"][h], h) for i, h in enumerate(horizons) if h in m["index"]]
        d = " ".join(f"{'M' if j == 0 else 'L'}{x(i):.1f},{y(v):.1f}" for j, (i, v, _) in enumerate(pts))
        out.append(f'<path class="o-lm {cls}" d="{d}"/>')
        for i, v, h in pts:
            over = v > top_value
            name = (m.get("names") or {}).get(h)  # a line made of several methods names the one at each point
            tip = (f"{words}{f' ({names[name]})' if name in names else ''} · {distance_words(h)} 뒤: "
                   f"{value_words} {m['mae'][h]:.4g} {unit}")
            if ref.get(h):
                tip += f" ({reference_words} {ref[h]:.4g}의 {v:.0f}%)"
            if (m.get("note") or {}).get(h):
                tip += f" · {m['note'][h]}"
            out.append(f'<g><title>{_e(tip)}</title><circle class="o-lmpt {cls}{" o-lmover" if over else ""}" '
                       f'cx="{x(i):.1f}" cy="{y(v):.1f}" r="4"/></g>')
    return _svg(width, height, out, f"{panel.get('target', '')} 거리별 오차")

