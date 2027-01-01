"""Relative print sizes and baselines measured in reviewed book crops."""

from collections import Counter, defaultdict

import numpy as np

from . import _notation


_NAMES = {"": "normal", "_": "subscript", "^": "superscript"}
_FIELDS = ("height_ratio", "width_ratio", "center_offset", "bottom_offset")


def _shape(label):
    if label.isdigit():
        return "digit"
    if label in _notation.CLOSE:
        return "delimiter"
    if not _notation._letter(label):
        return None
    if label in _notation._DESCENDERS:
        return "descender"
    if label.startswith("\\math"):
        label = label[-2]
    if label.lstrip("\\")[0].isupper():
        return "capital"
    if label in {"b", "d", "h", "i", "k", "l", "t", r"\delta", r"\theta", r"\lambda"}:
        return "ascender"
    return "short"


def _measure(anchor, box):
    x, y, right, bottom = anchor
    a, b, end, stop = box
    height = bottom-y
    return ((stop-b)/height, (end-a)/(right-x), (b+stop-y-bottom)/(2*height), (stop-bottom)/height)


def _summary(values):
    center = np.median(values, axis=0)
    spread = np.median(np.abs(values-center), axis=0)
    return dict(count=len(values), **dict(zip(_FIELDS, center.tolist(), strict=True)),
                mad=dict(zip(_FIELDS, spread.tolist(), strict=True)))


def short_base(layout, level, label, base, box):
    """Does an index have the size and offset of one on a lowercase base?"""
    height = base[3]-base[1]
    shape = "digit" if label == r"\perp" else _shape(label)
    if height < 14 or shape not in ("short", "digit", "ascender"):
        return False
    ratio, _, _, offset = _measure(base, box)
    if not -.1*height <= box[0]-base[2] <= .36*height:
        return False
    # A lowered character must drop below the baseline. A superscript
    # beside a lowercase letter stands well above its x-height.
    if not (.33 <= offset <= .66 if level == "_" else -.93 <= offset <= -.48):
        return False
    scale, x_height = .64, .70
    if layout is not None:
        scale = layout.summary.get(_NAMES[level], {}).get("script_scale", scale)
        x_height = layout._normal_height("capital", "short") or x_height
    capital = scale * (x_height if shape == "short" else 1.)
    short = capital/x_height
    if layout is not None:
        if fit := layout._fits.get(("capital", shape, level)):
            capital = fit[0][0]
        if fit := layout._fits.get(("short", shape, level)):
            short = fit[0][0]
    # Do not settle an ambiguous shape unless the two sizes separate.
    return abs(ratio-short) <= .16 and abs(ratio-capital) >= max(.12, abs(ratio-short)+.045)


class Proportions:
    """Keep normal neighbours and indices relative to the same kind of base.

    Compare ink to ink. A figure set below x can be nearly as tall as x,
    while the same figure below a capital has a much smaller height ratio.
    """

    def __init__(self, examples):
        groups = defaultdict(list)
        totals = defaultdict(list)
        counts = Counter()
        for labels, roles, boxes in examples:
            sample = defaultdict(list)
            base = None
            for label, role, box in zip(labels, roles, boxes, strict=True):
                if label == "'":
                    continue
                shape = _shape(label)
                if shape and shape != "delimiter":
                    # Frequency is descriptive only. A book with few powers
                    # should still keep a well printed superscript.
                    counts[role[-1:]] += 1
                    if base and role in _NAMES:
                        kind, anchor = base
                        values = _measure(anchor, box)
                        totals[role].append(values)
                        sample[kind, shape, role].append(values)
                if not role:
                    base = (shape, box) if shape else None
            # A repeated variable or long chain on one line gives just
            # one independent observation for a particular shape pair.
            for key, values in sample.items():
                groups[key].append(np.median(values, axis=0))
        self.summary = {}
        self._fits = {}
        total = sum(counts.values())
        for role, name in _NAMES.items():
            if total:
                stats = _summary(totals[role]) if totals[role] else {"count": 0}
                self.summary[name] = dict(stats, glyph_count=counts[role],
                                          glyph_fraction=counts[role]/total, by_shape={})
        for key, values in groups.items():
            if len(values) < 4:
                continue
            stats = _summary(values)
            kind, shape, role = key
            spread = stats["mad"]
            if spread["height_ratio"] > .12 or spread["center_offset"] > .10:
                continue
            self.summary[_NAMES[role]]["by_shape"][kind + "/" + shape] = stats
            self._fits[key] = tuple((stats[field], spread[field]) for field in _FIELDS)
        scales = defaultdict(list)
        for key, fit in self._fits.items():
            kind, shape, role = key
            height, spread = fit[0]
            if not role or spread > .08 or kind == "delimiter":
                continue
            full = self._normal_height(kind, shape)
            if full and .45 <= height/full <= .83:
                scales[role].extend(values[0]/full for values in groups[key])
        for role, sizes in scales.items():
            self.summary[_NAMES[role]]["script_scale"] = float(np.median(sizes))
        sizes = [size for group in scales.values() for size in group]
        self.scale = float(np.median(sizes)) if sizes else None

    def _normal_height(self, kind, shape):
        # A raised digit can be almost as tall as x. Measure the normal
        # pair in either order (often a coefficient like 2x) before
        # deriving a scale. Figures usually share the capital height.
        if kind == shape or {kind, shape} == {"capital", "digit"}:
            return 1.
        equivalent = {"capital": "digit", "digit": "capital"}
        pairs = [(kind, shape)]
        if kind in equivalent:
            pairs.append((equivalent[kind], shape))
        if shape in equivalent:
            pairs.append((kind, equivalent[shape]))
        for left, right in pairs:
            for a, b in ((left, right), (right, left)):
                normal = self._fits.get((a, b, ""))
                if normal and normal[0][1] <= .08:
                    return normal[0][0] if a == left else 1/normal[0][0]

    def match(self, base, label, anchor, box):
        """Return a role only for an unambiguous fit, or None to abstain."""
        kind, shape = _shape(base), _shape(label)
        height = anchor[3]-anchor[1]
        if (not kind or not shape or shape == "delimiter" or height < 8
                or box[0] < (anchor[0]+anchor[2])/2):
            return None
        values = _measure(anchor, box)
        fits = []
        offsets = {}
        for role in _NAMES:
            fit = self._fits.get((kind, shape, role))
            if not fit:
                continue
            offsets[role] = (abs(values[2]-fit[2][0]), abs(values[3]-fit[3][0]))
            # Allow for quantization on a small scan. Width varies more
            # across letters than the vertical position of their baselines.
            floors = (.10, .25, .085, .11)
            residuals = [abs(value-center)/max(floor, 1.35/height, 2.5*mad)
                         for value, (center, mad), floor in zip(values, fit, floors, strict=True)]
            if max(residuals) <= 1.35 and sum(residuals) <= 3.2:
                fits.append(role)
        if len(fits) != 1:
            return None
        # On a low-resolution scan, a single pixel can put an index
        # outside its usual size range. Avoid moving it to a more
        # variable baseline when both vertical measurements favour
        # another role.
        center, bottom = offsets[fits[0]]
        if any(c < center and b < bottom for c, b in offsets.values()):
            return None
        return fits[0]

    def script_size(self, base, label, anchor, box):
        """Check size only after the script direction is clear from the ink."""
        kind, shape = _shape(base), _shape(label)
        height = anchor[3]-anchor[1]
        if (height < 10 or not kind or not shape or "delimiter" in (kind, shape)
                or not -.14*height <= box[0]-anchor[2] <= .32*height):
            return False
        # Use the same baseline rules as the decoder, including the tail
        # of a phi alongside the stem of a lowered i.
        top = min(anchor[1], box[1])
        roles = _notation.roles([base, label], [anchor, box], top, max(anchor[3], box[3])-top, layout=self)
        role = roles and roles[1]
        if not role:
            return False
        ratio = (box[3]-box[1])/height
        fit = self._fits.get((kind, shape, role))
        if fit and abs(ratio-fit[0][0]) <= max(.11, 2/height, 2*fit[0][1]):
            return True
        # A book may show i below capitals and x at full size beside
        # capitals, without ever showing x_i. Relate both measurements to
        # the same reference height. Do not extrapolate the script offset.
        if not fit and kind in ("short", "capital", "digit"):
            for other in ("capital", "digit", "short"):
                shared = self._fits.get((other, shape, role))
                if shared and shared[0][1] <= .08:
                    full = self._normal_height(other, kind)
                    if full and abs(ratio*full-shared[0][0]) <= max(.085, 1.5/height):
                        return True
        scale = self.summary.get(_NAMES[role], {}).get("script_scale")
        if not scale:
            return False
        # A descender extends below the nominal baseline. Its shift can
        # differ markedly from the median yet match the book's type size.
        full = self._normal_height(kind, shape)
        if not full and "short" not in (kind, shape):
            full = 1.
        return bool(full and abs(ratio/full-scale) <= max(.12, 1.5/height))
