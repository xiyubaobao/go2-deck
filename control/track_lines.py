"""Association of a selected track marking in normalised image coordinates."""
from dataclasses import dataclass
from itertools import combinations
from math import ceil
from typing import NamedTuple

import numpy as np

from .track_corner import fit_corner


BANDS = 14
MIN_SUPPORT = 11


def near_stop_y(roi_top):
    """Upper edge of the nearest band in the original, fixed ground ROI."""
    return .94 - (.94 - roi_top) / BANDS


_T = (np.arange(BANDS) + .5) / BANDS  # near to far
_BASIS = np.column_stack((_T**2, _T, np.ones(BANDS)))
# Fixed, well-separated triples give repeatable RANSAC hypotheses without an RNG.
_TRIPLES = np.array([(i, j, k) for i, j, k in combinations(range(BANDS), 3)
                     if j - i >= 2 and k - j >= 2 and k - i >= 7])
_INVERSES = np.linalg.inv(_BASIS[_TRIPLES])


class TrackLost(ValueError):
    def __init__(self, message, y=None):
        super().__init__(message)
        self.y = y


class TrackEnd(TrackLost):
    """The selected stripe ends inside the fixed nearest stopping band."""

    def __init__(self, message, *, endpoint_y=None, confirmed=False):
        super().__init__(message, endpoint_y)
        self.endpoint_y = endpoint_y
        self.confirmed = bool(confirmed)


def _supported(keep):
    n = len(keep)
    return (3 <= n <= BANDS and sum(keep) >= ceil(MIN_SUPPORT * n / BANDS)
            and keep[0] and keep[-1] and all(any(keep[i:i+3]) for i in range(n - 2)))


@dataclass(frozen=True)
class TrackModel:
    points: tuple
    observed: tuple          # False means interpolated, never a measured point
    widths: tuple
    curvature: float         # half the change of slope in image coordinates, not 1/metre
    predicted: tuple
    corridor: tuple
    others: tuple
    selected_at: float
    endpoint_y: float | None = None  # first painted row of the connected near piece
    endpoint_history: tuple = ()  # (receive time, endpoint y), clear advancing observations only
    fit_kind: str = "straight"
    edge_exit: bool = False   # continued beyond the nominal trapezoid in this frame

    def supported(self, roi_top=None):
        if self.edge_exit and self.endpoint_y is not None:
            return False
        if not _supported(self.observed) or len(self.observed) != len(self.points):
            return False
        if self.endpoint_y is None:
            return len(self.points) == BANDS
        return (0 <= self.endpoint_y <= self.points[-1][1]
                and (roi_top is None or roi_top <= self.endpoint_y < near_stop_y(roi_top)))


class _Run(NamedTuple):
    row: int
    x: float
    width: float
    colour: float


@dataclass(frozen=True)
class EdgeSearch:
    """Unclipped paint, sorted by row. Only extend the already selected near piece."""
    rows: np.ndarray
    starts: np.ndarray
    ends: np.ndarray
    left: np.ndarray
    right: np.ndarray
    mask: np.ndarray

    def extend(self, line, top, bottom, rgb, colour):
        height, width = self.mask.shape
        scale = width - 1
        first = line[0]
        side = -1 if first.x < .5 else 1
        bound = self.left if side < 0 else self.right
        depth = bottom - top
        # The near gate never moves. Search only on the side reached by the
        # original paint, within 16% extra image width at the farthest row.
        if (first.row == top or first.row > bottom - .28 * depth
                or abs(first.x * scale - bound[first.row]) > .5 * first.width * scale + 9):
            return line
        extra = []
        last = first
        reference = line[min(5, len(line) - 1)]
        trend = (first.x - reference.x) / max(1, reference.row - first.row)
        # Quantisation of a diagonal tip can move its measured centre by a
        # further pixel. Compensate only in the direction already observed.
        correction = max(0., min(side * trend, 1 / scale)) * side
        split_rows = 0
        split_width = 0.
        for row in range(first.row - 1, top - 1, -1):
            lo, hi = np.searchsorted(self.rows, (row, row + 1))
            if lo == hi:
                break
            matches = []
            for i in range(lo, hi):
                start, end = int(self.starts[i]), int(self.ends[i])
                x = (start + end - 1) / (2 * scale)
                w = (end - start) / scale
                # Demand actual contact in EVERY row, including the boundary.
                # No extrapolation through wear, crossing bars or parallel lanes.
                if abs(x - last.x) > .5 * (last.width + w):
                    continue
                matches.append((x, w, start, end))
            if not matches:
                break
            if len(matches) == 1:
                x, w, start, end = matches[0]
            else:
                # A tiny notch can split one stripe for a row or two. Follow
                # only its outer envelope until a single stripe reappears.
                # Never choose either branch or use these rows for steering.
                if not split_rows:
                    split_width = last.width
                split_rows += 1
                start, end = matches[0][2], matches[-1][3]
                hole = matches[-1][2] - matches[0][3]
                x, w = (start + end - 1) / (2 * scale), (end - start) / scale
                if (len(matches) != 2 or split_rows > 2
                        or hole > max(2, .30 * split_width * scale)):
                    raise TrackLost("弯道边界存在分叉，无法确认原线", row / (height - 1))
            if split_rows and abs(w - split_width) > .30 * split_width + 1 / scale:
                raise TrackLost("弯道边界分支未恢复原线宽度", row / (height - 1))
            if last.width > 1.85 * w + 1 / scale:
                break
            if (w > .10 or w > 1.85 * last.width + 1 / scale
                    or abs(x - last.x - correction) > 2 / scale + .33 / depth + .23 * min(w, last.width)):
                raise TrackLost("弯道边界标线宽度或方向异常", row / (height - 1))
            outward = self.left[row] - start if side < 0 else end - self.right[row]
            if outward > .16 * scale * (bottom - row) / depth:
                break
            if len(matches) > 1:
                for _, _, a, b in matches:
                    self.mask[row, a:b] = 255
                last = _Run(row, x, w, 0.)
                continue
            if outward < 0:
                break
            split_rows = 0
            sample = rgb[row, (start + end - 1) // 2].astype(float)
            last = _Run(row, x, w, 1 - np.abs(sample - colour).mean() / 255)
            extra.append(last)
            self.mask[row, start:end] = 255
        if split_rows:
            raise TrackLost("弯道边界存在分叉，无法确认原线", last.row / (height - 1))
        return extra[::-1] + line if extra else line


def _traces(rgb, rows, start, end, top, bottom, colour):
    """Join runs only along image depth. A horizontal bar must not join lanes."""
    scale = rgb.shape[1] - 1
    depth = bottom - top
    narrow = (end - start) <= .10 * scale
    rows, start, end = rows[narrow], start[narrow], end[narrow]
    if len(rows) > depth * 12:
        raise TrackLost("白色区域过多，无法区分线路")
    samples = rgb[rows, (start + end - 1) // 2].astype(float)
    quality = 1 - np.abs(samples - colour).mean(axis=1) / 255
    runs = zip(rows.tolist(), ((start + end - 1) / (2 * scale)).tolist(),
               ((end - start) / scale).tolist(), quality.tolist())
    traces = []
    active = []
    # Tolerate paint wear and thin transverse marks, but never link the far
    # continuation across a gap larger than 2/3 of a sampling band.
    gap_limit = 1 + min(ceil(2 * depth / (3 * BANDS)), max(2, int(rgb.shape[0] * .017)))
    for row, x, width, colour_score in runs:
        active = [line for line in active if row - line[-1].row <= gap_limit]
        if len(active) > 48:
            raise TrackLost("候选碎片过多，无法确认原线", row / (rgb.shape[0] - 1))
        best, distance = None, float("inf")
        for line in active:
            last = line[-1]
            gap = row - last.row
            if not gap or max(width, last.width) > min(width, last.width) * 1.85 + 1 / scale:
                continue
            older = line[max(0, len(line) - 7)]
            slope = (last.x - older.x) / max(1, last.row - older.row)
            dx = abs(x - last.x - slope * gap)
            # A crossing can briefly move one edge of a stripe. Allow that
            # movement within the paint, without bridging to a parallel stripe.
            if dx < distance and dx <= 2 / scale + .33 * gap / depth + .23 * min(width, last.width):
                best, distance = line, dx
        if best is None:
            best = []
            traces.append(best)
            active.append(best)
        best.append(_Run(row, x, width, colour_score))
    # Keep even a tiny near stub for the explicit stop decision.
    return [line for line in traces if len(line) >= max(3, depth // 12)
            or line[-1].row >= bottom - 2]


def _fit(line, top, bottom, width, full_depth):
    """Sample only the visible piece. A short baseline supports a line, not a bend."""
    depth = bottom - top
    n = min(BANDS, depth)
    groups = [[] for _ in range(n)]
    for run in line:
        groups[(bottom - 1 - run.row) * n // depth].append(run)
    measured = np.zeros(n)
    widths = np.zeros(n)
    for i, group in enumerate(groups):
        if len(group) >= max(1, int(.45 * depth / n)):
            measured[i] = np.median([r.x for r in group])
            widths[i] = np.median([r.width for r in group])
    present = widths > 0
    if not _supported(present):
        return None
    t = _T if n == BANDS else (np.arange(n) + .5) / n
    linear = np.column_stack((t, np.ones(n)))
    quadratic = depth >= max(2 * BANDS, full_depth * .50)
    if quadratic:
        usable = present[_TRIPLES].all(axis=1)
        coefficients = np.einsum("ijk,ik->ij", _INVERSES[usable], measured[_TRIPLES[usable]])
        residuals = np.abs(coefficients @ _BASIS.T - measured)
    else:
        fit = np.linalg.lstsq(linear[present], measured[present], rcond=None)[0]
        residuals = np.abs(linear @ fit - measured)[None, :]
    tolerance = max(2 / width, .006)
    consensus = (residuals <= tolerance) & present
    ranks = consensus.sum(axis=1) - np.minimum(residuals / tolerance, 1).mean(axis=1)
    keep = consensus[ranks.argmax()]
    if quadratic and not np.array_equal(keep, present):
        # Keep the ordinary fit for smooth bends. A hinge is justified only
        # by a distinctly better fit to the same connected paint.
        corner = fit_corner(t, measured, widths, present, width, runs=line)
        if corner is not None:
            xs, expected, keep, curve = corner
            return xs, expected, keep, curve, t, "corner"
    if not _supported(keep):
        return None
    # A stripe's apparent width should change smoothly with depth. Reject blobs
    # and short attached crossbars even if their midpoint happens to be correct.
    w_fit = np.linalg.lstsq(linear[keep], widths[keep], rcond=None)[0]
    expected = np.maximum(2 / width, linear @ w_fit)
    keep &= np.abs(widths - expected) <= .6 * expected + 1 / width
    if not _supported(keep):
        return None
    basis = _BASIS if quadratic else linear
    coeff = np.linalg.lstsq(basis[keep], measured[keep], rcond=None)[0]
    a, b = (coeff[0] if quadratic else 0.), coeff[-2]
    if abs(a) > .55 or max(abs(b), abs(2 * a + b)) > .72:
        return None
    kind = "curve" if abs(a) >= .02 else "straight"
    return basis @ coeff, expected, keep, float(a), t, kind


def _association(xs, ys, widths, colour, previous, lines, height, dt):
    """Compare at common image rows, even when the two visible lengths differ."""
    prev_x, prev_y = np.array(previous.points).T
    near, far = min(ys[0], prev_y[0]), max(ys[-1], prev_y[-1])
    if near <= far:
        return None
    levels = np.linspace(near, far, BANDS)

    def prior(values):
        return np.interp(levels, prev_y[::-1], values[::-1])

    old = prior(prev_x)
    forecast = prior(np.array(previous.predicted)[:, 0])
    left, _, right = np.array(previous.corridor).T
    left, right = prior(left), prior(right)
    xs = np.interp(levels, ys[::-1], xs[::-1])
    widths = np.interp(levels, ys[::-1], widths[::-1])
    if np.any((xs < left) | (xs > right)) or np.max(abs(xs - old)) > .055:
        return None
    width_delta = np.abs(np.log(widths / prior(previous.widths)))
    max_width_change = min(.52, .33 + dt)
    if np.median(width_delta) > max_width_change:
        return None
    # Don't adopt an already known neighbouring marking even if the camera
    # shifted and it now falls just inside the outer search window.
    for other in previous.others:
        if len(other) < 3:
            continue
        x, y = np.array(other).T
        overlap = (levels >= y.min()) & (levels <= y.max())
        if overlap.sum() >= 5:
            competitor = np.interp(levels[overlap], y, x)
            if np.median(abs(xs[overlap] - competitor)) <= np.median(abs(xs[overlap] - old[overlap])):
                return None
            # Losing one of two close parallel stripes is ambiguous when the
            # camera moves. Require the neighbour at the same relative spacing.
            offsets = competitor - old[overlap]
            if overlap.sum() >= 10 and np.median(abs(offsets)) < .14 and np.ptp(offsets) < .065:
                expected = xs[overlap] + offsets
                if not _has_neighbour(lines, levels[overlap], expected, xs[overlap], height):
                    return None
    # Compare bow over the common span. Coefficients from fits of different
    # lengths are not directly comparable.
    shift = xs - old
    bow = shift - np.linspace(shift[0], shift[-1], BANDS)
    shape_change = abs(shift[-1] - shift[0]) + 1.4 * np.max(abs(bow))
    if shape_change > min(.12, .050 + .30 * dt):
        return None
    return (.35 * min(1., np.mean(abs(xs - old)) / .045)
            + .25 * min(1., np.mean(abs(xs - forecast)) / .04)
            + .20 * shape_change / .12 + .10 * min(1., width_delta.mean() / max_width_change)
            + .10 * (1 - colour))


def _has_neighbour(lines, levels, expected, selected, height):
    for line in lines:
        y, x, _, _ = np.array(line).T
        y /= height - 1
        overlap = (levels >= y[0]) & (levels <= y[-1])
        if overlap.sum() < 6:
            continue
        position = np.interp(levels[overlap], y, x)
        distance = abs(expected[overlap] - selected[overlap])
        if np.median(abs(position - expected[overlap])) < min(.025, np.median(distance) * .40):
            return True
    return False


def _transverse(offsets, rows, depth, lines, xs, bottom, levels):
    """Check for paint continuing on both sides at the same crossing angle."""
    if np.ptp(offsets) < .075 or np.ptp(offsets) < .65 * np.ptp(rows) / depth:
        return False
    if offsets.min() < -.045 and offsets.max() > .045:
        return True
    # A crossing can be split in two by an unusually wide merged run.
    slope, intercept = np.polyfit(rows, offsets, 1)
    if abs(slope) * depth < .65:
        return False
    side = np.sign(np.median(offsets))
    for trace in lines:
        y, x, _, _ = np.array(trace).T
        dx = x - np.interp((bottom - .5 - y) / depth, levels, xs)
        match = (dx * side < -.04) & (abs(dx - slope * y - intercept) < .025)
        if match.sum() >= 4 and np.ptp(dx[match]) > .045:
            return True
    return False


def _check_fork(other, xs, widths, top, bottom, height, width, lines, levels):
    """A persistent branch meeting the target is distinct from a parallel lane."""
    if other[-1].row < top - 1 or len(other) < .09 * (bottom - top):
        return
    rows, x, w, _ = np.array(other).T
    t = (bottom - .5 - rows) / (bottom - top)
    offsets = x - np.interp(t, levels, xs)
    separation = np.abs(offsets)
    gap = separation - .5 * (w + np.interp(t, levels, widths))
    # A neighbour can pass the projected x of a shortened target far above
    # its end. Only a branch that actually meets the visible piece matters.
    gap[rows < top - 1] = np.inf
    if gap.min() <= max(.008, 3 / width) and np.ptp(separation) > .018:
        if _transverse(offsets, rows, bottom - top, lines, xs, bottom, levels):
            return
        raise TrackLost("标线分叉或交汇，无法确认原线", rows[gap.argmin()] / (height - 1))


def _near_matches(line, previous, height, width):
    """Require actual consecutive paint, with the previous near-piece identity."""
    if previous is None or len(line) < 3:
        return False
    rows, xs, widths, _ = np.array(line).T
    if np.any(np.diff(rows) != 1):
        return False
    old_x, old_y = np.array(previous.points[::-1]).T
    ys = rows / (height - 1)
    expected_x = np.interp(ys, old_y, old_x)
    expected_w = np.interp(ys, old_y, previous.widths[::-1])
    return (np.max(abs(xs - expected_x)) <= max(.009, 2.5 / width)
            and np.max(abs(widths - expected_w)) <= .25 * np.median(expected_w) + 1 / width
            and np.ptp(widths) <= .25 * np.median(widths) + 1 / width)


def _clear_endpoint(line, rows, start, end, previous, rgb, height, width):
    """Reject gaps, crossing paint and nearby candidates using CURRENT pixels.

    Fitting uses only the connected near trace. Other runs are veto evidence;
    they can never extend the selected piece across a blank stretch.
    """
    line_rows, line_x, line_w, _ = np.array(line).T
    if len(line) < 3 or np.any(np.diff(line_rows) != 1):
        return False
    # A wide crossing touching the trapezoid edge has already been removed by
    # the caller's inside-ROI run filter. Inspect its original nearby pixels as
    # veto evidence too, so that clipping cannot turn a crossbar into an end.
    first = max(0, int(line_rows[0]) - max(3, ceil(height * .035)))
    patch = rgb[first:int(line_rows[-1]) + 1].astype(float) / 255
    light = patch @ np.array((.299, .587, .114))
    peak, low = patch.max(axis=2), patch.min(axis=2)
    paint = ((peak - low <= .2 * np.maximum(.3, peak))
             & (light > max(.25, float(np.median(light)) + .045)))
    wide = max(.10 * (width - 1), np.median(line_w) * (width - 1) * 2)
    for offset, row in enumerate(paint):
        x = int(round(float(np.interp(first + offset, line_rows, line_x)) * (width - 1)))
        if row[x]:
            left, right = x, x + 1
            while left > 0 and row[left - 1]:
                left -= 1
            while right < width and row[right]:
                right += 1
            if right - left > wide:
                return False
    scale = width - 1
    centers, widths = (start + end - 1) / (2 * scale), (end - start) / scale
    ys = rows / (height - 1)
    if previous is not None:
        px, py = np.array(previous.points[::-1]).T
        expected_x = np.interp(ys, py, px)
        expected_w = np.interp(ys, py, previous.widths[::-1])
        # Extrapolate only a short, bounded tangent for remote continuation
        # checks. No extrapolated point is ever returned as a steering target.
        if len(px) >= 2:
            far = ys < py[0]
            slope = np.clip((px[1] - px[0]) / (py[1] - py[0]), -.5, .5)
            expected_x[far] += np.clip(slope * (ys[far] - py[0]), -.045, .045)
    else:
        expected_x = np.interp(rows, line_rows, line_x)
        expected_w = np.interp(rows, line_rows, line_w)
    distance = abs(centers - expected_x)
    touching = distance <= .5 * (widths + expected_w) + 2 / scale
    above = rows < line_rows[0]
    # Even a few similarly positioned painted rows beyond the blank are enough
    # to withhold terminal-end confirmation. A normal TrackEnd still stops.
    if np.count_nonzero(above & touching) >= 2:
        return False
    # A steep arm can leave the old tangent corridor in just a few rows.
    # Do not count a fragment next to the tip as evidence of a straight end.
    tip = above & (rows >= line_rows[0] - max(4, ceil(.035 * height)))
    if np.any(tip & (abs(centers - line_x[0]) <= .045 + .5 * (widths + line_w[0]))):
        return False
    near = rows >= line_rows[0]
    own_width = abs(widths - expected_w) <= .30 * expected_w + 2 / scale
    if np.any(near & touching & ~own_width):
        return False
    # A second close run, including a split or thin crossing, makes a tiny
    # terminal stub ambiguous even when its midpoint resembles the old target.
    own_x = np.interp(rows, line_rows, line_x)
    selected = near & (abs(centers - own_x) <= 1 / scale)
    if np.any(near & ~selected & (distance <= np.maximum(.045, expected_w * 1.5))):
        return False
    return True


def _endpoint_progress(previous, endpoint, stamp, clear, line, height, width):
    """Keep at most four distinct advances. A repeat is never new evidence."""
    if endpoint is None or not clear:
        return ()
    history = previous.endpoint_history if previous is not None else ()
    if history:
        last_time, last_y = history[-1]
        if (not 0 < stamp - last_time <= .25 or not 0 <= endpoint - last_y <= .025
                or not _near_matches(line, previous, height, width)):
            history = ()
        elif endpoint == last_y:
            # At low speed a pixel can be repeated. Retain an established
            # approach briefly, but never confirm from stationary frames.
            return history if len(history) >= 4 and stamp - last_time <= .14 else ()
    return (*history[-3:], (float(stamp), float(endpoint)))


def _confirmed_end(previous, endpoint, stamp, line, rows, start, end, rgb, height, width):
    if previous is None or len(previous.endpoint_history) < 3:
        return False
    history = _endpoint_progress(previous, endpoint, stamp,
                                 _clear_endpoint(line, rows, start, end, previous, rgb, height, width),
                                 line, height, width)
    return (len(history) == 4 and history[-1][0] == stamp
            and endpoint - history[0][1] >= .008 and stamp - history[0][0] <= .60)


def find_track(rgb, rows, start, end, top, bottom, config, stamp, previous_result,
               *, edge_search=None):
    """Choose the clicked trace once. Subsequent frames require temporal evidence."""
    height, width = rgb.shape[:2]
    depth = bottom - top
    previous = previous_result.track if previous_result else None
    ax, ay = config.anchor
    if previous is None and not config.roi_top <= ay <= .94:
        raise TrackLost("点击位置在识别区外")
    lines = _traces(rgb, rows, start, end, top, bottom, config.color)
    stop_y = near_stop_y(config.roi_top)
    candidates = []
    for base in lines:
        # Only the piece attached to the bottom of the ROI may steer. A new
        # piece on the far side of a gap cannot extend the lookahead.
        if base[-1].row < bottom - 2:
            continue
        if previous is None:
            hit = min(base, key=lambda r: abs(r.row - ay * (height - 1)))
            if (abs(hit.row - ay * (height - 1)) > 1.5
                    or abs(hit.x - ax) > hit.width / 2 + 1 / width):
                continue
        elif not previous.corridor[0][0] <= base[-1].x <= previous.corridor[0][2]:
            continue
        line = edge_search.extend(base, top, bottom, rgb, config.color) if edge_search else base
        edge_exit = line is not base
        first = line[0].row
        endpoint = first / (height - 1) if first > top and not edge_exit else None
        if endpoint is not None and endpoint >= stop_y:
            raise TrackEnd("白线断点进入最近段", endpoint_y=endpoint,
                           confirmed=_confirmed_end(previous, endpoint, stamp, line,
                                                    rows, start, end, rgb, height, width))
        span = bottom - first
        if len(line) < .70 * span or (previous is None and span < 3 * depth / BANDS):
            continue
        fit = _fit(line, first, bottom, width, depth)
        if fit is None:
            continue
        xs, widths, keep, curve, levels, kind = fit
        ys = (bottom - .5 - levels * span) / (height - 1)
        if previous is None:
            score = 0.
        else:
            score = _association(xs, ys, widths, np.mean([r.colour for r in line]), previous,
                                 lines, height, stamp - previous_result.received)
            if score is None:
                continue
        candidates.append((score, base, line, fit, ys, endpoint))
    if not candidates:
        reason = "近处目标白线丢失或无法确认原线" if previous else "点击处未找到连续白线"
        raise TrackLost(reason, ay if previous is None else previous.points[0][1])
    candidates.sort(key=lambda c: c[0])
    if len(candidates) > 1 and candidates[1][0] - candidates[0][0] < .12:
        raise TrackLost("多条线路相近，无法确认原线", ay)
    _, base, selected, (xs, widths, keep, curve, levels, kind), ys, endpoint = candidates[0]
    others = []
    for line in lines:
        if line is base:
            continue
        _check_fork(line, xs, widths, selected[0].row, bottom, height, width, lines, levels)
        others.append(tuple((r.x, r.row / (height - 1)) for r in line))
    # A band may have enough paint for a fit even though its centre is worn.
    # Only mark points backed by an actual run at the displayed sample position.
    support = {run.row: run for run in selected}
    for i, (x, y) in enumerate(zip(xs, ys)):
        row = round(y * (height - 1))
        keep[i] &= any(abs(run.x - x) <= run.width / 2 + 1 / width
                       for r in (row - 1, row, row + 1) if (run := support.get(r)))
    # Only the search corridor is extrapolated. Never steer on old observations.
    delta = np.zeros_like(xs)
    if previous:
        old_x, old_y = np.array(previous.points[::-1]).T
        shared = (ys >= old_y[0]) & (ys <= old_y[-1])
        delta[shared] = xs[shared] - np.interp(ys[shared], old_y, old_x)
    forecast = xs + np.clip(.6 * delta, -.012, .012)
    radius = np.clip(.021 + widths * .55 + .5 * abs(delta), .027, .044)
    points = tuple(zip(xs.tolist(), ys.tolist()))
    predicted = tuple(zip(forecast.tolist(), ys.tolist()))
    corridor = tuple(zip(np.maximum(0., forecast - radius).tolist(), ys.tolist(),
                         np.minimum(1., forecast + radius).tolist()))
    history = ()
    # End confirmation concerns the final few frames only. Avoid reprocessing
    # the entire ground ROI while the end is still distant.
    if endpoint is not None and endpoint >= stop_y - .10 and kind == "straight":
        clear = _clear_endpoint(selected, rows, start, end, previous, rgb, height, width)
        history = _endpoint_progress(previous, endpoint, stamp, clear, selected, height, width)
    model = TrackModel(points, tuple(keep.tolist()), tuple(widths.tolist()), curve,
                       predicted, corridor, tuple(others), previous.selected_at if previous else stamp,
                       endpoint, history, kind, selected is not base)
    if not model.supported(config.roi_top):
        raise TrackLost("目标白线实测点不足", ys[np.argmin(keep)])
    return model
