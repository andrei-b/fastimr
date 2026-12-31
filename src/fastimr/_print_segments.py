"""Threshold views, connected ink and candidate cuts for printed math."""

import numpy as np


def _normalize(image):
    if image is None or not (10 <= image.height <= 180 and 6 <= image.width <= min(1800, 24*image.height)):
        return None
    gray = np.asarray(image.convert("L"))
    # Scans can have a grey paper background and pure white masked margins.
    # Measure the paper inside the crop, without stretching weak paper noise.
    paper = int(np.searchsorted(np.bincount(gray.ravel(), minlength=256).cumsum(), .72*gray.size))
    contrast = paper-int(gray.min())
    if contrast < 45:
        return None
    ink = np.clip((paper - gray.astype(np.float32))*(255/contrast), 0, 255).astype(np.uint8)
    # A thin clipped line or mark over the same columns can confuse the
    # baseline and join two unrelated glyphs. Require a clear horizontal gap.
    mask = ink > 80
    rows = _runs(mask.any(axis=1))
    if len(rows) >= 2:
        for edge, start, stop, gap in ((0, *rows[0], rows[1][0]-rows[0][1]),
                                       (image.height, *rows[-1], rows[-1][0]-rows[-2][1])):
            if (edge not in (start, stop) or gap < .08*image.height
                    or stop-start > .22*image.height):
                continue
            fragment = mask[start:stop]
            body = mask[stop:] if start == 0 else mask[:start]
            # Keep dots above i and j, and the bar below an inequality.
            columns = fragment.any(axis=0)
            apart = (columns & body.any(axis=0)).sum() < .5*columns.sum()
            if fragment.sum() < .18*body.sum() and (
                    (start and gap >= .3*image.height)
                    or (apart and stop-start <= .06*image.height)
                    or (start and columns.sum() > .33*image.height
                        and stop-start >= .12*image.height)):
                ink[start:stop] = 0
    _remove_streak(ink)
    _remove_fragments(ink)
    return ink


def _overline(ink):
    """Separate an isolated overline spanning an entire expression."""
    height, width = ink.shape
    if height < 12 or width < height:
        return None
    mask = ink > 105
    runs = _runs(mask.any(axis=1))
    if len(runs) < 2:
        return None
    (start, end), (body, _) = runs[:2]
    if (start > .10*height or end-start > .12*height or body-end > .18*height
            or body > .32*height or mask[body:].any(axis=0).sum() < .40*width):
        return None
    # Short accents, tilde marks and the tops of brackets must stay
    # with their own letter.
    if mask[start:end].sum(axis=1).max() >= .94*width:
        return ink[body:]


def _remove_streak(ink):
    """Remove a thin underline crossing several glyphs, preserving descenders."""
    height, width = ink.shape
    if width < 3*height or height < 14:
        return
    mask = ink > 55
    rows = np.flatnonzero(mask.any(axis=1))
    if not len(rows) or rows[-1] < .81*height:
        return
    cut = int(rows[0] + .79*(rows[-1]+1-rows[0]))
    lower = mask[cut:]
    columns = np.flatnonzero(lower.any(axis=0))
    if len(columns) < .75*height:
        return
    for group in np.split(columns, np.flatnonzero(np.diff(columns) > .27*height)+1):
        left, right = int(group[0]), int(group[-1])+1
        length = right-left
        if length < 1.32*height or len(group) < .46*length:
            continue
        main = mask[:cut, left:right]
        if mask[cut-1, left:right].sum() > .15*length or lower[:, left:right].sum() >= .5*main.sum():
            continue
        runs = _runs(main.any(axis=0))
        if sum(b-a >= .19*height for a, b in runs) >= 2:
            ink[cut:, left:right] = 0


def _runs(active):
    edges = np.flatnonzero(np.diff(active, prepend=False, append=False))
    return edges.reshape(-1, 2).tolist()


def _islands(mask, *, keep_runs=False):
    """Bound the eight-connected islands in a column run, without OpenCV."""
    h, w = mask.shape
    padded = np.zeros((h, w+2), bool)
    padded[:, 1:-1] = mask
    rows, xs = np.nonzero(padded[:, :-1] != padded[:, 1:])
    # Skip a halftone or a noisy paper texture with thousands of runs.
    if len(rows) > 4000:
        return []
    boxes, spans = [], []
    previous, current, last = [], [], -2
    for y, x, end in zip(rows[::2].tolist(), xs[::2].tolist(), xs[1::2].tolist(), strict=True):
        if y != last:
            previous, current = current if y == last+1 else [], []
            last = y
        indices = {run[2] for run in previous if x <= run[1] and run[0] <= end}
        if indices:
            idx = min(indices)
            box = boxes[idx]
            box[0] = min(box[0], x)
            box[2] = max(box[2], end)
            box[3] = y+1
            if len(indices) > 1:
                for other in indices - {idx}:
                    left, top, right, _ = boxes[other]
                    box[0] = min(box[0], left)
                    box[1] = min(box[1], top)
                    box[2] = max(box[2], right)
                    boxes[other] = None
                    if keep_runs:
                        spans[idx].extend(spans[other])
                for run in previous + current:
                    if run[2] in indices:
                        run[2] = idx
        else:
            idx = len(boxes)
            boxes.append([x, y, end, y+1])
            if keep_runs:
                spans.append([])
        if keep_runs:
            spans[idx].append((y, x, end))
        current.append([x, end, idx])
    if keep_runs:
        return [(box, part) for box, part in zip(boxes, spans, strict=True) if box is not None]
    return sorted(box for box in boxes if box is not None)


def _remove_fragments(ink):
    """Suppress flecks under the line and diagonal scratches across two letters."""
    h, w = ink.shape
    if h < 26 or w > 6*h:
        return
    parts = _islands(ink > 105, keep_runs=True)
    bodies = [b for b, _ in parts if b[3]-b[1] >= .38*h]
    if len(bodies) < 2:
        return
    for (x, y, end, stop), runs in parts:
        width, height = end-x, stop-y
        if y >= .80*h and height <= .105*h:
            # Require a much wider glyph directly above. Ordinary stops,
            # dots on i, and full-width inequality bars must survive.
            if not any(a <= (x+end)/2 <= c and width < .34*(c-a)
                       and 0 <= y-d <= .18*h for a, _, c, d in bodies):
                continue
        elif (y <= .13*h and .26*h <= height <= .48*h and .30*height < width < height
              and sum(b-a for _, a, b in runs) < .24*width*height):
            # The slash of a prime leans in the opposite direction.
            if (max(runs)[1]-min(runs)[1] < .45*width
                    or not any(a < x < c and d-b >= .5*h for a, b, c, d in bodies)
                    or not any(a < end <= c and b >= stop for a, b, c, _ in bodies)):
                continue
        else:
            continue
        for row, left, right in runs:
            ink[max(0, row-1):row+2, max(0, left-1):right+1] = 0


def _separate(mask):
    """Recover a raised or lowered glyph which overlaps its neighbour."""
    h, w = mask.shape
    if w < 4 or h < 8 or w < .29*h or w > 2.8*h:
        return []
    boxes = _islands(mask)
    if len(boxes) == 2:
        # Two small scripts may be printed at essentially the same x.
        upper, lower = sorted(boxes, key=lambda a: a[1])
        # Do not split = or a two-stroke relation while separating
        # overlapping scripts in the same expression.
        if (w >= 1.15*h and lower[1] > upper[3]
                and min(lower[2]-lower[0], upper[2]-upper[0]) >= .70*w):
            return []
        if (lower[1]-upper[3] >= .22*h and lower[3]-lower[1] >= .22*h
                and upper[3]-upper[1] >= .22*h and lower[0] < upper[0]):
            return [lower, upper]
        # A capital with closely paired upper and lower indices.
        if (w <= h and lower[1]-upper[3] >= .07*h and min(lower[3]-lower[1], upper[3]-upper[1]) >= .30*h
                and min(lower[2], upper[2])-max(lower[0], upper[0]) >= .45*w):
            return [lower, upper]
        # A prime or a star can be printed directly over a comma.
        if (lower[1]-upper[3] >= .27*h and lower[3]-lower[1] <= .39*h
                and upper[3]-upper[1] <= .5*h and upper[0] < lower[0]):
            return [upper, lower]
    if not 2 <= len(boxes) <= 7:
        return []
    # A comma may overlap the last few columns of a letter or overbar.
    if len(boxes) == 3:
        a, b, last = boxes
        if (min(a[2], b[2]) > max(a[0], b[0]) and last[0] >= .68*w
                and last[1] > .66*h and last[2]-last[0] < .25*h
                and max(a[3], b[3]) < last[3]):
            return [[0, 0, min(last[0], max(a[2], b[2])), max(a[3], b[3])], last]
    # Reunite the dot of i, the strokes of =, and breaks in the print.
    if len(boxes) == 2:
        a, b = boxes
        if (a[2]-b[0] <= .46*(b[2]-b[0]) and b[1] >= .4*h and b[3]-b[1] >= .25*h
                and b[2]-b[0] < .6*(a[2]-a[0]) and a[3] < b[3]):
            return boxes
    groups = []
    for x, y, end, stop in boxes:
        if groups and (groups[-1][2]-x > .34*min(end-x, groups[-1][2]-groups[-1][0])
                       or (stop-y < .18*h and groups[-1][3]-groups[-1][1] > .8*h
                           and y > .15*h and x <= groups[-1][2])):
            prev = groups[-1]
            prev[1] = min(prev[1], y)
            prev[2] = max(prev[2], end)
            prev[3] = max(prev[3], stop)
        else:
            groups.append([x, y, end, stop])
    if len(groups) == 3 and all(c-a >= 2 and d-b >= .26*h for a, b, c, d in groups):
        return groups
    if len(groups) != 2:
        return []
    a, b = groups
    if min(a[2]-a[0], b[2]-b[0]) < 2:
        return []
    if (max(a[3]-a[1], b[3]-b[1]) < .45*h or min(a[3]-a[1], b[3]-b[1]) < .14*h):
        return []
    return groups


def _bounds(ink, threshold, allow_joined=False):
    mask = ink > threshold
    runs = _runs(mask.any(axis=0))
    if not 1 <= len(runs) <= 40:
        return
    original, split = [], []
    for x, end in runs:
        rows = np.flatnonzero(mask[:, x:end].any(axis=1))
        top, bottom = int(rows[0]), int(rows[-1]+1)
        if max(bottom-top, end-x) <= .075*len(ink) and (top < .29*len(ink) or x == 0 or end == ink.shape[1]):
            continue
        # A short, detached speck under a relation is not a full bar.
        if end-x >= 9 and bottom-top >= .48*len(ink):
            bands = _runs(mask[top:bottom, x:end].any(axis=1))
            if len(bands) == 2:
                (a, b), (c, d) = bands
                if (b-a >= .60*d and d-c <= .17*d and c-b > .1*d
                        and mask[top+c:bottom, x:end].any(axis=0).sum() < .4*(end-x)):
                    bottom = top+b
        box = (x, top, end, bottom)
        original.append(box)
        parts = _separate(mask[top:bottom, x:end])
        if parts:
            split.extend((x+a, top+b, x+c, top+d) for a, b, c, d in parts)
        else:
            split.append(box)
    if (1 if allow_joined else 2) <= len(original) <= 40:
        yield tuple(original)
    if split != original and 2 <= len(split) <= 40:
        yield tuple(split)


_LEVELS = (80, 55, 96, 110, 135, 155, 44, 66, 89, 39, 101, 120, 27, 34)


def _views(ink, *, refine=False):
    """Retain the threshold votes while classifying identical boxes just once."""
    views = {}
    # For bilevel DjVu pages most cutoffs produce exactly the same mask.
    # Track support at every cutoff, but only segment distinct masks.
    counts = np.bincount(ink.ravel(), minlength=256).cumsum()
    by_count = {}
    # The book aligner only needs the original pitches. Probe finer
    # cutoffs around the edges of small type when resolving a prediction.
    thresholds = _LEVELS + (60, 73, 92, 145, 165, 175) if refine else _LEVELS
    for threshold in thresholds:
        count = counts[threshold]
        if count not in by_count:
            by_count[count] = tuple(_bounds(ink, threshold, refine))
        for boxes in by_count[count]:
            views.setdefault(boxes, set()).add(threshold)
    return views


def _cuts(ink, box):
    """Propose cuts through thin bridges in a joined bracket or script."""
    x, y, end, stop = box
    h, w = stop-y, end-x
    if h < 9 or w < 8 or not .58*h <= w <= 1.85*h:
        return
    mask = ink[y:stop, x:end] > 80
    counts = mask.sum(axis=0)
    pad = max(3, round(.18*w))
    # A two- or three-pixel bridge in a tiny bold scan can fill a
    # significant part of the column. Require a strict local minimum.
    thin = (counts > 0) & (counts <= .14*h)
    if h <= 15 and w >= .9*h:
        thin[1:-1] |= ((counts[1:-1] > 0) & (counts[1:-1] <= .30*h)
                      & (counts[1:-1] < counts[:-2]) & (counts[1:-1] < counts[2:]))
    for j in np.flatnonzero(thin).tolist():
        if j < pad-1 or j > w-pad or counts[j] > min(counts[j-1], counts[j+1]):
            continue
        for i in (j, j+1):
            left = np.flatnonzero(mask[:, :i].any(axis=1))
            right = np.flatnonzero(mask[:, i:].any(axis=1))
            if not len(left) or not len(right):
                continue
            a, b, c, d = int(left[0]), int(left[-1])+1, int(right[0]), int(right[-1])+1
            if min(b-a, d-c) < .35*h:
                continue
            second = (x+i, y+c, end, y+d)
            yield (x, y+a, x+i, y+b), second
            # A raised digit can touch the top right of a slanted
            # letter. Let their x extents overlap at the join.
            if a-c >= .24*h and b-d >= .24*h and d-a <= .26*h:
                for extra in range(1, min(w-i, 3)):
                    if mask[a:b, i+extra-1].any():
                        yield (x, y+a, x+i+extra, y+b), second


def _underlined(ink, box):
    """Distinguish a slanted inequality bar by its third stroke."""
    x, y, end, stop = box
    height, width = stop-y, end-x
    if height < 8 or width < 9 or not .72*height < width < 2.1*height:
        return False
    for level in (58, 92):
        mask = ink[y:stop, x:end] > level
        strokes = mask[0] + np.sum(mask[1:] & ~mask[:-1], axis=0)
        if (strokes >= 3).sum() < .4*width:
            return False
    return True


def _bands(ink, box):
    """Distinguish a small accent above a letter from a two-stroke relation."""
    x, y, end, stop = box
    height, width = stop-y, end-x
    if height < 7 or width < 6:
        return
    mask = ink[y:stop, x:end] > 80
    bands = _runs(mask.any(axis=1))
    if len(bands) != 2:
        return
    (a, b), (c, d) = bands
    up, low = np.flatnonzero(mask[a:b].any(0)), np.flatnonzero(mask[c:d].any(0))
    upper = (x+int(up[0]), y+a, x+int(up[-1])+1, y+b)
    lower = (x+int(low[0]), y+c, x+int(low[-1])+1, y+d)
    if 1.32*height <= width <= 2.7*height and d-c <= .45*height and min(len(up), len(low)) >= .72*width:
        return "relation", upper, lower
    # A thin clipped stroke leaning over a digit can masquerade as
    # the dot of an i. Limit this to tall, sparse diagonal fragments.
    if (height >= 20 and .29*height < b-a < .5*height and d-c >= .5*height
            and len(up) >= .6*len(low) and mask[a:b].mean() < .34):
        return "fragment", upper, lower
    if (b-a > .22*height or c-b < .09*height or d-c < .46*height
            or len(low) < .68*width or len(low) < .43*(d-c) or height < 13):
        return
    if len(up) >= max(1.70*(b-a), .41*len(low)):
        return "bar", upper, lower
    if .65*(b-a) <= len(up) <= 1.4*(b-a) and len(up) <= .40*len(low) and b-a >= 2:
        return "dot", upper, lower
