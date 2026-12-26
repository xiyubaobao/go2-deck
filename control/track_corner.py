"""Conservative, continuous two-line fits for one selected image-space corner.

This module only fits an already associated stripe. It never joins candidates,
selects another line, infers a terminal end, or accesses a device.
"""
from functools import lru_cache
from itertools import combinations

import numpy as np


_BANDS = 14
_MIN_SUPPORT = 11
_MAX_SLOPE = .72
_PAIRS = np.array(list(combinations(range(_BANDS), 2)))
_TRIPLES = np.array(list(combinations(range(_BANDS), 3)))


def _supported(keep):
    return (np.count_nonzero(keep) >= _MIN_SUPPORT and keep[0] and keep[-1]
            and all(np.any(keep[i:i + 3]) for i in range(_BANDS - 2)))


def _supported_rows(masks):
    return ((masks.sum(axis=1) >= _MIN_SUPPORT) & masks[:, 0] & masks[:, -1]
            & (masks[:, :-2] | masks[:, 1:-1] | masks[:, 2:]).all(axis=1))


@lru_cache(maxsize=8)
def _geometry(samples):
    """Invert fixed image-sampling geometry once, never per camera frame."""
    t = np.array(samples)
    knots = np.linspace(.20, .80, 31)
    bases = np.stack([np.column_stack((np.ones(_BANDS), t, np.maximum(0., t - knot)))
                      for knot in knots])
    matrices = bases[:, _TRIPLES]
    knot_indices, triple_indices = np.nonzero(abs(np.linalg.det(matrices)) > 1e-6)
    inverses = np.linalg.inv(matrices[knot_indices, triple_indices])
    return knots, bases, knot_indices, _TRIPLES[triple_indices], inverses


# The normal fourteen-band sampling grid is shared by all live frames.
_geometry(tuple((np.arange(_BANDS) + .5) / _BANDS))


def _width_model(t, widths, present, width):
    """A single bad blob must not tilt the expected width of the whole stripe."""
    indices = np.flatnonzero(present)
    for split in range(3, len(indices) - 2):
        before = float(np.median(widths[indices[split - 3:split]]))
        after = float(np.median(widths[indices[split:split + 3]]))
        if max(before, after) > min(before, after) * 1.6 + 1 / width:
            return None
    pairs = _PAIRS[present[_PAIRS].all(axis=1)]
    i, j = pairs.T
    slopes = (widths[j] - widths[i]) / (t[j] - t[i])
    expected = widths[i, None] + slopes[:, None] * (t - t[i, None])
    keep = present & (abs(widths - expected) <= .45 * expected + 1 / width)
    valid = _supported_rows(keep) & (expected > 0).all(axis=1)
    if not np.any(valid):
        return None
    keep = keep[valid]
    expected = expected[valid]
    errors = (abs(widths - expected) * keep).sum(axis=1) / keep.sum(axis=1)
    best = np.argmax(keep.sum(axis=1) - errors)
    basis = np.column_stack((np.ones(_BANDS), t))
    coefficients = np.linalg.lstsq(basis[keep[best]], widths[keep[best]], rcond=None)[0]
    expected = basis @ coefficients
    if np.any(expected <= 0):
        return None
    keep = present & (abs(widths - expected) <= .45 * expected + 1 / width)
    return (expected, keep) if _supported(keep) else None


def _dense_corner(t, width, runs):
    """Resolve a short arm entering/leaving the view using individual paint rows.

    A distant tip may span only one median band. Require a contiguous stripe,
    several actual rows on both arms and a good fit to *every* band and row.
    """
    n = len(runs)
    if n < 2 * _BANDS or runs[-1].row - runs[0].row + 1 != n:
        return None
    x = np.fromiter((r.x for r in reversed(runs)), float, count=n)
    if np.max(abs(np.diff(x))) > _MAX_SLOPE / n + 1.5 / width:
        return None
    depth = (np.arange(n) + .5) / n
    # Remove the common linear trend once. Project the residual onto each
    # possible slope change without solving a separate system per pixel.
    linear = np.column_stack((np.ones(n), depth))
    projection = np.linalg.pinv(linear)
    residual = x - linear @ (projection @ x)
    margin = max(3, min(5, n // 18))
    knots = np.arange(margin, n - margin + 1) / n
    hinges = np.maximum(0., depth - knots[:, None])
    centered = hinges - (hinges @ projection.T) @ linear.T
    gain = centered @ residual
    norm = np.einsum("ij,ij->i", centered, centered)
    index = np.argmax(gain ** 2 / norm)
    change = gain[index] / norm[index]
    bias, slope = projection @ (x - change * hinges[index])
    if abs(change) < .12 or max(abs(slope), abs(slope + change)) > _MAX_SLOPE:
        return None
    error = residual - change * centered[index]
    smooth = np.column_stack((linear, depth ** 2))
    ordinary = x - smooth @ np.linalg.lstsq(smooth, x, rcond=None)[0]
    tolerance = max(2 / width, .006)
    if np.max(abs(error)) > tolerance or error @ error > .32 * (ordinary @ ordinary):
        return None
    knot = knots[index]
    xs = bias + slope * t + change * np.maximum(0., t - knot)
    # Band medians can sit almost a row away from the actual band centre
    # after integer binning. Validate at the exact row used for steering.
    if np.max(abs(xs - np.interp(t, depth, x))) > tolerance or np.any((xs < 0) | (xs > 1)):
        return None
    # Ease in the steering contribution as more of the short arm is visible.
    fraction = min(1., knot / .20, (1. - knot) / .20)
    return xs, float(np.clip(change / 2, -.35, .35) * fraction)


def fit_corner(t, measured, widths, present, width, *, runs=()):
    """Return ``(xs, expected_widths, keep, curve)`` for one clear corner.

    Inputs are fourteen near-to-far normalised image samples. At least eleven
    actual samples, including both ends, must support one continuous hinge.
    With band evidence alone each arm needs four samples, or three with the
    opposite arm fully measured. A full contiguous trace can resolve a short tip.
    A successful quadratic or nearly straight trace is left
    to the ordinary fitter. The signed ``curve`` is half the far-minus-near
    slope change, capped at .35; it is not a physical turning radius.
    """
    try:
        t = np.asarray(t, dtype=float)
        measured = np.asarray(measured, dtype=float)
        widths = np.asarray(widths, dtype=float)
        present = np.asarray(present, dtype=bool)
    except (TypeError, ValueError, OverflowError):
        return None
    if (type(width) is not int or width < 30
            or any(a.shape != (_BANDS,) for a in (t, measured, widths, present))
            or not np.isfinite(t).all() or np.any(np.diff(t) <= 0)
            or t[0] < 0 or t[-1] > 1 or t[-1] - t[0] < .8
            or not _supported(present)
            or not np.isfinite(measured[present]).all()
            or not np.isfinite(widths[present]).all()
            or np.any((measured[present] < 0) | (measured[present] > 1))
            or np.any((widths[present] <= 0) | (widths[present] > .10))):
        return None
    # Missing values never participate in hypotheses or residual statistics.
    measured = np.where(present, measured, 0.)
    widths = np.where(present, widths, 0.)
    tolerance = max(2 / width, .006)
    width_fit = _width_model(t, widths, present, width)
    if width_fit is None:
        return None
    expected_widths, usable = width_fit
    if usable.all() and runs:
        dense = _dense_corner(t, width, runs)
        if dense is not None:
            xs, curve = dense
            return xs, expected_widths, usable, curve
    indices = np.flatnonzero(usable)
    adjacent = abs(np.diff(measured[indices]))
    allowed = _MAX_SLOPE * np.diff(t[indices]) + tolerance
    if np.any(adjacent > allowed):
        return None
    quadratic = np.column_stack((np.ones(_BANDS), t, t * t))
    best = None
    # Search an image-depth hinge, not an arbitrary break between independent
    # lines. Both arms share the exact same position at the breakpoint.
    knots, bases, knot_ids, triples, inverses = _geometry(tuple(t))
    eligible = usable[triples].all(axis=1)
    knot_ids, triples = knot_ids[eligible], triples[eligible]
    coefficients = np.einsum("ijk,ik->ij", inverses[eligible], measured[triples])
    bounded = ((np.maximum(abs(coefficients[:, 1]), abs(coefficients[:, 1] + coefficients[:, 2]))
                <= _MAX_SLOPE) & (abs(coefficients[:, 2]) >= .18))
    coefficients, knot_ids = coefficients[bounded], knot_ids[bounded]
    if not len(coefficients):
        return None
    residuals = abs(np.einsum("ikj,ij->ik", bases[knot_ids], coefficients) - measured)
    masks = (residuals <= tolerance) & usable
    near = t <= knots[knot_ids, None]
    far = ~near
    near_count, far_count = (masks & near).sum(axis=1), (masks & far).sum(axis=1)
    # Three samples on an edge arm are allowed only if the other arm is fully
    # measured. Missing/outlier evidence on both sides never earns this grace.
    arms = ((near_count >= 3) & (far_count >= 3)
            & ((near_count >= 4) | (masks | ~far).all(axis=1))
            & ((far_count >= 4) | (masks | ~near).all(axis=1)))
    valid = _supported_rows(masks) & arms
    if not np.any(valid):
        return None
    residuals, masks, knot_ids = residuals[valid], masks[valid], knot_ids[valid]
    rank = masks.sum(axis=1) - np.minimum(residuals / tolerance, 1).mean(axis=1)
    for index in np.argsort(rank)[-8:]:
        basis, knot, keep = bases[knot_ids[index]], knots[knot_ids[index]], masks[index]
        coeff = np.linalg.lstsq(basis[keep], measured[keep], rcond=None)[0]
        xs = basis @ coeff
        keep = usable & (abs(measured - xs) <= tolerance)
        n_near, n_far = (keep & (t <= knot)).sum(), (keep & (t > knot)).sum()
        if (not _supported(keep) or min(n_near, n_far) < 3
                or (n_near == 3 and not keep[t > knot].all())
                or (n_far == 3 and not keep[t <= knot].all())
                or max(abs(coeff[1]), abs(coeff[1] + coeff[2])) > _MAX_SLOPE
                or abs(coeff[2]) < .18 or np.any((xs < 0) | (xs > 1))):
            continue
        hinge_error = float(np.sqrt(np.mean((measured[keep] - xs[keep]) ** 2)))
        ordinary = quadratic @ np.linalg.lstsq(quadratic[keep], measured[keep], rcond=None)[0]
        quadratic_error = float(np.sqrt(np.mean((measured[keep] - ordinary[keep]) ** 2)))
        if (quadratic_error - hinge_error < tolerance * .25
                or hinge_error > quadratic_error * .60):
            continue
        score = (int(keep.sum()), -hinge_error)
        if best is None or score > best[0]:
            best = score, xs, keep, float(np.clip(coeff[2] / 2, -.35, .35))
    if best is None:
        return None
    _, xs, keep, curve = best
    return xs, expected_widths, keep, curve
