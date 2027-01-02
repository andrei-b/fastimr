"""Threshold views, connected ink and candidate cuts for printed math."""

import numpy as np
from PIL import Image


def _top_specks(ink):
    """Clear repeated, clipped specks that can turn entire letters into dotted i's."""
    h, w = ink.shape
    mask = ink > 80
    if h < 18 or w < 3*h:
        return mask
    edge = _runs(mask[0])
    if len(edge) < 2:
        return mask
    for left, right in edge:
        if right-left > .12*h:
            continue
        start = max(0, left-2)
        region = mask[:round(.25*h), start:right+2]
        if h < 30:
            # At low resolution even a real dot may be only one row.
            # Require a long gap and less than two pixels of solid ink.
            if not region[1:].any() and ink[0, left:right].sum() < 1.5*255:
                ink[0, start:right+2] = 0
        elif not region[1].any() and right-left <= .075*h:
            ink[0, start:right+2] = 0
        else:
            tip = region[:round(.19*h)]
            if not tip[round(.05*h):].any() and tip.sum() <= .006*h*h:
                ink[:round(.05*h), start:right+2] = 0
    return ink > 80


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
    mask = _top_specks(ink)
    rows = _runs(mask.any(axis=1))
    if len(rows) >= 2:
        y, bottom = rows[0]
        height = image.height
        # A clipped corner of the previous row can survive the padding
        # around a crop. Keep a dot or prime anywhere near its base.
        if (height >= 36 and image.width > 2*height and y <= .05*height and bottom <= .14*height
                and rows[1][0]-bottom >= .2*height and not mask[:bottom, round(.14*height):].any()
                and not mask[bottom:, :round(.45*height)].any()):
            ink[:bottom] = 0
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


def _quoted_span(ink):
    """Locate two opposite, high single quotation marks around an expression."""
    h, w = ink.shape
    if h < 20 or w < 1.8*h:
        return None
    mask = ink > 80
    columns = _runs(mask.any(axis=0))
    if len(columns) < 5:
        return None
    start, stop = columns[1][0], columns[-2][1]
    if start-columns[0][1] < .11*h or columns[-1][0]-stop < .05*h:
        return None
    # The bowl of the opening mark is at its foot. The closing mark
    # should resemble that same impression turned through 180 degrees.
    # A full-height zeta or a single prime is insufficient evidence.
    marks, bounds = [], []
    for i, (x, r) in enumerate((columns[0], columns[-1])):
        rows = np.flatnonzero(mask[:, x:r].any(axis=1))
        y, b = int(rows[0]), int(rows[-1]+1)
        if not (max(6, .17*h) <= b-y <= .44*h and b <= .53*h
                and .22*(b-y) <= r-x <= .85*(b-y)):
            return None
        bounds.append((y, b-y, r-x))
        mark = ink[y:b, x:r]
        if i:
            mark = mark[::-1, ::-1]
        tile = Image.fromarray(mark).resize((10, 16), Image.Resampling.BILINEAR)
        pixels = np.asarray(tile, dtype=np.float32)
        if pixels[8:].sum() < 1.16*pixels[:8].sum():
            return None
        marks.append(pixels)
    if any(abs(a-b) > tol*h for a, b, tol in zip(*bounds, (.18, .09, .09), strict=True)):
        return None
    left, right = marks
    if (left*right).sum() < .86*np.linalg.norm(left)*np.linalg.norm(right):
        return None
    return start-1, stop+1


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


def _interline(ink):
    """Find an intact text row between small islands clipped at the edges."""
    h, w = ink.shape
    if h < 30 or w < 1.65*h:
        return
    mask = ink > 80
    bands = _runs(mask.any(axis=1))
    if len(bands) < 3:
        return
    y, b = max(bands, key=lambda span: span[1]-span[0])
    if (b-y < .54*h or not .07*h <= y <= .29*h or not .07*h <= h-b <= .29*h
            or mask[:y].sum()+mask[b:].sum() > .11*mask[y:b].sum()):
        return
    # Keep dots, accents, and indices that have room above or below
    # them. A genuine fraction has more than a few stray pixels here.
    for band in (mask[:y], mask[b:][::-1]):
        spans = np.flatnonzero(band.any(1))
        if (not len(spans) or spans[0] > .04*h or spans[-1]+1 > .17*h
                or band.any(0).sum() > .31*h or band[-1].any()):
            return
    return ink[y:b]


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
            # A numerator crop may include its fraction bar just below
            # an index. Remove only the streak below the last clear gap,
            # preserving the foot of the digit in the preceding band.
            bands = _runs(lower[:, left:right].any(axis=1))
            start = bands[-1][0]
            if lower[start:, left:right].any(axis=0).sum() >= .46*length:
                ink[cut+start:, left:right] = 0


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
    bodies = [b for b, _ in parts if b[3]-b[1] >= .35*h]
    if len(bodies) < 2:
        return
    for (x, y, end, stop), runs in parts:
        width, height = end-x, stop-y
        if y == 0 and height <= .09*h and width <= .14*h:
            # A clipped fleck well above an actual dot and stem. Never
            # remove the only dot over a lower i or j.
            if not any(a <= (x+end)/2 <= c and .07*h <= foot-start <= .2*h
                       and start-stop >= .26*h and c-a <= .28*h
                       and any(l <= (a+c)/2 <= r and 0 < t-foot < .15*h
                               for l, t, r, _ in bodies)
                       for (a, start, c, foot), _ in parts):
                continue
        elif y >= .80*h and height <= .105*h:
            # Require a much wider glyph directly above. Ordinary stops,
            # dots on i, and full-width inequality bars must survive.
            clipped = stop == h and max(width, height) <= .06*h
            # At the foot of the crop a single row of dust can be
            # separated from a superscript by half the line height.
            dust = height == 1 and width <= .07*h and stop >= h-1
            if not any(a <= (x+end)/2 <= c and width < .34*(c-a)
                       and (0 <= y-d <= (.28 if clipped else .18)*h or dust and y-d >= .4*h)
                       for a, _, c, d in bodies):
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


def _overlapping_indices(boxes, h):
    """Keep the dots of stacked i and j apart from an overlapping base."""
    base = boxes[0]
    if not (.40*h <= base[3]-base[1] <= .8*h and .08*h <= base[1] <= .35*h
            and base[2] >= .27*h and boxes[1][0] >= .75*base[2]):
        return
    # A closing parenthesis may touch the right edge of the index column.
    stop = -1 if boxes[-1][3]-boxes[-1][1] > .8*h else len(boxes)
    column = sorted(boxes[1:stop], key=lambda b: b[1])
    if not column or max(b[2] for b in column)-min(b[0] for b in column) > .53*h:
        return

    def bounds(group):
        return [min(b[0] for b in group), min(b[1] for b in group),
                max(b[2] for b in group), max(b[3] for b in group)]

    for i in range(1, len(column)):
        upper, lower = bounds(column[:i]), bounds(column[i:])
        if (lower[1]-upper[3] >= max(1, .035*h)
                and .24*h <= upper[3]-upper[1] <= .5*h
                and .24*h <= lower[3]-lower[1] <= .5*h
                and upper[3] <= .53*h and lower[1] >= .46*h
                and min(lower[2], upper[2])-max(lower[0], upper[0]) >= .07*h):
            return [base, lower, upper, *boxes[stop:]]


def _touching_index(mask, boxes):
    """Split a dotted superscript whose foot touches the base.

    Two separate dots and an intact lower index locate the column.
    Require a thin bridge at its edge and clear space between rows.
    """
    h, w = mask.shape
    if h < 20 or not .44*h <= w <= 1.24*h:
        return
    body, stem, *dots = boxes
    high, low = sorted(dots, key=lambda b: b[1])
    cut = stem[0]
    if (body[0] or not .35*h <= cut <= .82*w or body[2] < w-.15*h
            or not .56*h <= body[3] <= .87*h or stem[3] != h
            or not .55*h <= stem[1] <= .79*h or not .12*h <= w-cut <= .42*h
            or high[1] or not .40*h <= low[1] <= .64*h
            or not 0 <= stem[1]-low[3] <= .12*h or abs(high[0]-low[0]) > .12*h
            or any(q[0] < cut or max(q[2]-q[0], q[3]-q[1]) > .16*h for q in dots)):
        return
    seam = mask[:low[1], cut-1] & mask[:low[1], cut]
    if not 0 < seam.sum() <= .12*h:
        return
    base = np.flatnonzero(mask[:, :cut].any(axis=1))
    upper = np.flatnonzero(mask[:low[1], cut:].any(axis=1))
    if (not .14*h <= base[0] <= .38*h or base[-1]+1 < .62*h or upper[-1] < .24*h
            or low[1]-upper[-1] < .045*h):
        return
    return [[0, int(base[0]), cut, int(base[-1])+1],
            [cut, low[1], w, h], [cut, 0, w, int(upper[-1])+1]]


def _low_companion(body, tail):
    """Two disconnected pieces sharing columns under an italic overhang."""
    x, y, end, stop = body
    a, t, r, b = tail
    h = stop-y
    if (h < 12 or not .42*h <= end-x <= 1.25*h or not .85*h <= b-y <= 1.14*h
            or a < x+.68*(end-x) or a > end or r < end+.08*h):
        return False
    # A subscript or terminal stop under a projecting upper stroke.
    if .45*h <= t-y and .10*h <= r-a <= .50*h and .085*h <= b-t <= .55*h:
        return True
    # The minus of a negative subscript can lie on the base's bottom
    # edge. A complete reading still requires a following operand.
    return .77*h <= t-y and .35*h <= r-a <= 1.05*h and b-t <= .19*h and r-a >= 3*(b-t)


def _separate(mask):
    """Recover a raised or lowered glyph which overlaps its neighbour."""
    h, w = mask.shape
    if w < 4 or h < 8 or w < .29*h or w > 2.8*h:
        return []
    boxes = _islands(mask)
    if len(boxes) == 4 and (pair := _touching_index(mask, boxes)):
        return pair
    if len(boxes) == 4:
        # A detached hook on a lowered j can lie under the capital
        # preceding it. Group it with the dotted stem before merging
        # horizontally overlapping strokes into a single tall base.
        base, foot, stem, dot = boxes
        if (base[1] == 0 and .48*h <= base[3] <= .79*h and base[2] >= .5*w
                and base[2]-.10*h <= foot[0] < base[2] <= stem[0]
                and foot[1] >= base[3]+.12*h and foot[3] == stem[3] == h
                and 0 <= stem[0]-foot[2] <= .07*h and foot[2]-foot[0] <= .16*h
                and .44*h <= stem[1] <= .71*h and .13*h <= stem[2]-stem[0] <= .37*h
                and .27*h <= dot[1] and 0 < stem[1]-dot[3] <= .14*h
                and max(dot[2]-dot[0], dot[3]-dot[1]) <= .18*h and dot[0] < stem[2]):
            return [base, [foot[0], dot[1], w, h]]
    if 4 <= len(boxes) <= 10:
        pair = _overlapping_indices(boxes, h)
        if pair:
            return pair
    if len(boxes) == 2:
        if _low_companion(*boxes):
            return boxes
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
    # A small comma can be entirely inside the horizontal extent of an
    # italic digit. Isolate it only if it finishes below the large glyph.
    if len(boxes) == 2:
        body, tail = boxes
        # A detached minus in a negative exponent may overlap the
        # right tip of a capital's top bar by a column or two.
        if (body[3]-body[1] >= .9*h and tail[0] >= body[2]-.10*h
                and .12*h <= tail[1] < tail[3] <= .46*h
                and tail[2]-tail[0] >= .32*h and tail[3]-tail[1] <= .13*h):
            return boxes
        if (tail[0] >= .66*w and tail[1] >= .68*h and tail[3] >= body[3]+.07*h
                and body[3]-body[1] >= .72*h and tail[2]-tail[0] <= .28*h
                and tail[3]-tail[1] >= .15*h):
            return boxes
        # A low comma can sit inside the horizontal extent of a tall
        # closing delimiter, stopping level with its foot.
        if (body[3]-body[1] == h and .20*h <= body[2]-body[0] <= .48*h
                and body[2]-.13*h <= tail[0] < body[2] <= tail[2]-.05*h
                and .55*h <= tail[1] and tail[3] >= h-.06*h
                and 1.4*(tail[2]-tail[0]) <= tail[3]-tail[1] <= .4*h):
            return boxes
    # A comma may overlap the last few columns of a letter or overbar.
    if len(boxes) == 3:
        a, b, last = boxes
        # A slanted colon leans over the tip of a preceding italic
        # letter. Keep its two aligned dots together for classification.
        if (a[1] == 0 and a[3] >= .88*h and a[2] >= .4*h and a[2]-.1*h <= b[0] < a[2]
                and b[3] == h and .22*h <= last[1] <= .47*h and .17*h <= b[1]-last[3] <= .45*h
                and all(.10*h <= min(r-x, d-t) <= max(r-x, d-t) <= .22*h for x, t, r, d in (b, last))
                and b[2] >= last[0] and w-b[0] <= .35*h):
            return [a, [b[0], last[1], w, h]]
        # A detached foot of a descending letter can reach under the
        # preceding ascender. Keep it with the stem it aligns with.
        if (a[1] == 0 and a[3] >= .72*h and b[1] > a[3] and .12*h <= b[3]-a[3] <= .28*h
                and max(b[3]-b[1], b[2]-b[0]) <= .18*h and b[0] >= a[2]-.08*h
                and a[2] <= last[0] < b[2] and last[1] >= .12*h and last[3]-last[1] >= .58*h
                and abs(last[3]-b[3]) <= .06*h):
            return [a, [b[0], last[1], last[2], max(last[3], b[3])]]
        # A slanted opening delimiter and the first value can overlap
        # each other and a low comma. Keep the true extents of all three.
        if (a[2]-b[0] <= .25*(b[2]-b[0]) and a[3]-a[1] >= .80*h
                and b[3]-b[1] >= .55*h and last[0] >= b[0]+.55*(b[2]-b[0])
                and last[1] > .60*h and last[3] > b[3]+.05*h and last[2]-last[0] <= .24*w
                and .12*h <= last[3]-last[1] <= .32*h):
            return boxes
        if (min(a[2], b[2]) > max(a[0], b[0]) and last[0] >= .68*w
                and last[1] > .66*h and last[2]-last[0] < .25*h
                and max(a[3], b[3]) < last[3]):
            return [[0, 0, max(a[2], b[2]), max(a[3], b[3])], last]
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
    # A slanted function name, both parentheses and the argument
    # can share columns even though no two strokes actually touch.
    if len(groups) == 4 and len(boxes) == 4 and w >= 1.7*h:
        _, opening, _, closing = groups
        if (all(c-a >= .15*h and d-b >= .5*h for a, b, c, d in groups)
                and all(left[2]-right[0] <= .15*h for left, right in zip(groups, groups[1:]))
                and all(d-b >= .85*h and c-a <= .6*h for a, b, c, d in (opening, closing))
                and groups[0][3]-groups[0][1] >= .7*h):
            return groups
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


def _script_pair(mask, base_top, base_bottom, overlap=0, *, extended=False, aligned=False):
    """Split a narrow column of ink that straddles the previous base.

    A prime over an index, or two small digits, can be thinner than
    a single letter. The widest horizontal gap also works for a dotted
    lower i, whose dot must stay with its stem.
    """
    h, w = mask.shape
    if (h < 13 or not 3 <= w <= (.85 if extended else .58)*h
            or base_top < (-.08 if aligned else .035)*h or base_bottom > round(1.10*h)
            or not .36*h <= base_bottom-base_top <= .89*h):
        return
    # A one-column sliver of the base can lie in the gap between a
    # prime and a subscript. Exclude only the known shared columns
    # while measuring the gap, keeping their ink for classification.
    skip = overlap if 0 < overlap <= .12*w else 0
    bands = _runs(mask[:, skip:].any(axis=1))
    if len(bands) < 2:
        return
    gap, high, low = max((b-c, c, b) for (_, c), (b, _) in zip(bands, bands[1:]))
    if (gap < .055*h or not .215*h <= high <= .55*h or not .25*h <= h-low <= .58*h
            or high > base_bottom-.15*h or low < base_top+.12*h):
        return
    a, b = np.flatnonzero(mask[:high].any(axis=0))[[0, -1]]
    c, d = np.flatnonzero(mask[low:].any(axis=0))[[0, -1]]
    if extended and w > .58*h:
        # A second prime can overhang the next lower character. Read
        # the two levels independently before making a vertical cut.
        if gap <= .18*h or not _twin_primes(mask[:high, a:b+1]):
            return
        runs = _runs(mask[low:].any(axis=0))
        if len(runs) != 2 or runs[0][1] > b+1 or runs[1][0] > b+1:
            return
        parts = [[int(a), 0, int(b)+1, high]]
        for left, right in runs:
            top, bottom = np.flatnonzero(mask[low:, left:right].any(axis=1))[[0, -1]]
            if bottom+1-top < .18*h:
                return
            parts.append([left, low+int(top), right, low+int(bottom)+1])
        return parts
    if min(b, d)+1-max(a, c) < .30*w:
        return
    upper = [int(a), 0, int(b)+1, high]
    lower = [int(c), low, int(d)+1, h]
    # A prime belongs to the base, even above a multi-part index. Keep
    # the lower row contiguous so the +1 in Q''_{i+1} stays in the index.
    if gap > .18*h:
        mark = mask[:high, a:b+1]
        if b+1-a < .70*high or _wide_prime(mark) or _twin_primes(mark):
            return [upper, lower]
    return [lower, upper]


def _script_rows(mask, boxes):
    """Read adjacent stacked indices by row, e.g. c with ij below (k)."""
    height = len(mask)
    combined, resume, changes = [], 0, 0
    for start in range(1, len(boxes)-1):
        x, y, right, bottom = boxes[start]
        base = boxes[start-1]
        if bottom-y < .73*height or x-base[2] > .25*height:
            continue
        upper, lower = [], []
        for i in range(start, min(start+4, len(boxes))):
            x, y, right, bottom = boxes[i]
            if x-boxes[i-1][2] > .25*height:
                break
            pair = _script_pair(mask[y:bottom, x:right], base[1]-y, base[3]-y, aligned=True)
            if not pair:
                # One level can extend a little beyond the other.
                if upper and .22*height <= bottom-y <= .52*height:
                    if bottom <= min(b[1] for b in lower)-.04*height:
                        upper.append(boxes[i])
                    elif y >= max(b[3] for b in upper)+.04*height:
                        lower.append(boxes[i])
                break
            high, low = sorted(pair, key=lambda b: b[1])
            for row, (l, t, r, b) in ((upper, high), (lower, low)):
                row.append((x+l, y+t, x+r, y+b))
        pairs = min(len(lower), len(upper))
        end = start+max(len(lower), len(upper))
        if (not pairs or len(boxes)+pairs > 40 or end == start+1
                or max(b[3] for b in upper)+.04*height > min(b[1] for b in lower)):
            continue
        # A single shared column can also be followed by the rest of
        # an upper (m) or by the second digit of a lower 11. Keep each
        # row together and put the extending row last.
        if pairs == 1:
            longer = upper if len(upper) > len(lower) else lower
            if abs(longer[0][3]-longer[1][3]) > .14*height:
                continue
        ordered = upper+lower if len(lower) > len(upper) else lower+upper
        yield tuple(boxes[:start]+ordered+boxes[end:])
        if start >= resume:
            combined.extend(boxes[resume:start]+ordered)
            resume = end
            changes += 1
    # A comparison may contain more than one stacked group. Add a
    # single complete view without enumerating all combinations.
    if changes > 1 and len(combined)+len(boxes)-resume <= 40:
        yield tuple(combined + boxes[resume:])


def _bounds(ink, threshold, allow_joined=False):
    mask = ink > threshold
    runs = _runs(mask.any(axis=0))
    if not 1 <= len(runs) <= 40:
        return
    original, split, companions = [], [], {}
    for x, end in runs:
        rows = np.flatnonzero(mask[:, x:end].any(axis=1))
        top, bottom = int(rows[0]), int(rows[-1]+1)
        if max(bottom-top, end-x) <= .075*len(ink) and (top < .29*len(ink) or x == 0 or end == ink.shape[1]):
            continue
        # A short, detached speck under a relation is not a full bar.
        if end-x >= 9 and bottom-top >= .35*len(ink):
            bands = _runs(mask[top:bottom, x:end].any(axis=1))
            if (len(bands) == 4 and bottom == len(ink)
                    and bands[3][0]-bands[2][1] > .25*(end-x)
                    and mask[top+bands[3][0]:bottom, x:end].any(axis=0).sum() < .25*(end-x)
                    and _three_bars(ink, (x, top, end, top+bands[2][1]))):
                # The tip of a glyph in the next line can turn three
                # well separated bars into an apparent slashed equals.
                bottom = top+bands[2][1]
            if len(bands) == 2:
                (a, b), (c, d) = bands
                if (d >= .48*len(ink) and b-a >= .60*d and d-c <= .17*d and c-b > .1*d
                        and mask[top+c:bottom, x:end].any(axis=0).sum() < .4*(end-x)):
                    bottom = top+b
                elif (end-x >= .65*len(ink) and end-x >= 5*(b-a) and bottom >= .79*len(ink)
                      and c-b >= .12*len(ink) and d-c <= .14*len(ink)):
                    # A fleck below one end of a minus is neither a
                    # second bar nor the centred dot of division.
                    low = np.flatnonzero(mask[top+c:bottom, x:end].any(axis=0))
                    if low[-1]-low[0]+1 <= .16*(end-x) and abs(low[0]+low[-1]+1-end+x) >= .42*(end-x):
                        bottom = top+b
        box = (x, top, end, bottom)
        original.append(box)
        glyph = mask[top:bottom, x:end]
        parts = None
        if split and x-split[-1][2] <= .33*(bottom-top):
            parts = _script_pair(glyph, split[-1][1]-top, split[-1][3]-top, extended=True)
        if not parts:
            parts = _separate(glyph)
        if not parts:
            split.append(box)
            continue
        if len(parts) == 2 and _low_companion(*parts):
            companions[box] = tuple((x+a, top+b, x+c, top+d) for a, b, c, d in parts)
        for a, b, c, d in parts:
            # A script column can overlap its base or the start of
            # the next italic factor. Split it after the vertical cut.
            leading = (a == 0 and c <= .53*(end-x) and split
                       and 0 <= x-split[-1][2] <= .30*(d-b))
            if split and (a >= .4*(end-x) or leading):
                pair = _script_pair(glyph[b:d, a:c], split[-1][1]-top-b, split[-1][3]-top-b,
                                    split[-1][2]-x-a)
                if pair:
                    split.extend((x+a+l, top+b+u, x+a+r, top+b+v) for l, u, r, v in pair)
                    continue
            split.append((x+a, top+b, x+c, top+d))
    if (1 if allow_joined else 2) <= len(original) <= 40:
        yield tuple(original)
        if len(original) >= 3:
            yield from _script_rows(mask, original)
    if split != original and 2 <= len(split) <= 40:
        yield tuple(split)
        if companions and len(split) > len(original)+len(companions):
            # Recover a lowered index without also breaking a cracked
            # letter in the same expression into unrelated strokes.
            yield tuple(part for box in original for part in companions.get(box, (box,)))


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


def _bracket_cuts(ink, box, closing):
    """Use a clear closing delimiter to locate an opening one fused to its argument."""
    x, y, end, stop = box
    a, t, r, b = closing
    h, width = stop-y, r-a
    if (h < 18 or max(abs(t-y), abs(b-stop)) > .08*h or a-end > .20*h
            or not .18*h <= width <= .5*h or not .33*h <= end-x-width <= .95*h):
        return
    # The upper and lower tips of the opening bracket can overlap
    # the argument. Use just the centre of the latter for its height.
    rows = np.flatnonzero((ink[y:stop, x+width+1:end] > 80).any(axis=1))
    if len(rows) and rows[-1]+1-rows[0] >= .55*h:
        body = x+width-round(.10*h), y+int(rows[0]), end, y+int(rows[-1])+1
        for offset in (0, -1, 1):
            yield (x, y, x+width+offset, stop), body


def _cuts(ink, box):
    """Propose cuts through thin bridges in a joined bracket or script."""
    x, y, end, stop = box
    h, w = stop-y, end-x
    if h < 9 or w < 8 or not .58*h <= w <= 2.25*h:
        return
    mask = ink[y:stop, x:end] > 80
    counts = mask.sum(axis=0)
    pad = max(3, round(.18*w))
    # A two- or three-pixel bridge in a tiny bold scan can fill a
    # significant part of the column. Require a strict local minimum.
    thin = (counts > 0) & (counts <= .14*h)
    if h >= 16 and w >= .85*h:
        # A bold exponent can touch the head of d or the bowl of b.
        # Only relax the bridge width at a valley with clear space below
        # the entire right-hand piece. The classifier checks both parts.
        for j in range(pad, w-pad+1):
            if (0 < counts[j] <= .29*h and counts[j] < counts[j-1] and counts[j] <= counts[j+1]
                    and ((j >= w//2 and not mask[round(.72*h):, j+2:w-1].any())
                         or (w >= 1.15*h and counts[j] <= .20*h))):
                thin[j] = True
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
            # At the two edges a slanted neighbour can extend below
            # the digit. Try its central vertical span as well.
            if b >= .9*h and c <= .1*h and w-i >= 6 and d >= .78*h:
                body = np.flatnonzero(mask[:, i+1:w-1].any(axis=1))
                if len(body) and .38*h <= body[-1]+1 <= .72*h and body[0] <= .1*h:
                    yield (x, y+a, x+i, y+b), (x+i, y+c, end, y+int(body[-1])+1)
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


def _wide_prime(mask):
    """A bold italic prime can cover most of a lower index in x."""
    h, w = mask.shape
    if h < 8 or not .65*h <= w <= .9*h:
        return False
    rows = [_runs(row) for row in mask]
    if any(len(row) != 1 for row in rows):
        return False
    left, right = np.array([parts[0] for parts in rows]).T
    centre = (left+right)*.5
    return (np.diff(centre).max() <= .5 and (right-left).max() <= .55*h
            and centre[1]-centre[-2] >= .29*h)


def _twin_primes(mask):
    """Two parallel, tapering pen strokes with separate tips and heads."""
    h, w = mask.shape
    if h < 9 or not .9*h <= w <= 1.48*h:
        return False
    # Each head may be six pixels wide in a fourteen-pixel prime.
    # Follow the full sloping shaft to distinguish the arches of n, m
    # and the feet of two raised letters.
    edge = max(1, int(.15*h))
    rows = [_runs(row) for row in mask[edge:-edge]]
    if any(len(row) != 2 for row in rows):
        return False
    for parts in zip(*rows, strict=True):
        left, right = np.array(parts).T
        width = right-left
        centre = (left+right)*.5
        third = h//3
        if (width.max() > .5*h or np.median(width[:third]) < np.median(width[-third:])+.5
                or np.median(width[-third:]) > .34*h or np.diff(centre).max() > .55
                or np.median(centre[:third])-np.median(centre[-third:]) < .13*h):
            return False
    return len(_islands(mask)) == 2


def _primes(ink, box, single):
    """Count slanted strokes above the baseline even when they overlap in x."""
    x, y, right, bottom = box
    width, height = right-x, bottom-y
    if (7 <= height <= .41*len(ink) and bottom <= .46*len(ink)
            and .30*height <= width <= .65*height):
        # A steep prime without a visible dot may look like an i.
        # Require a single uninterrupted downstroke that leans left
        # from top to bottom. A normal i has a gap and a rising foot.
        mask = ink[y:bottom, x:right] > 100
        rows = [_runs(line) for line in mask]
        if all(len(row) == 1 for row in rows):
            centres = [sum(row[0])/2 for row in rows]
            if (np.median(centres[:height//3])-np.median(centres[-height//3:]) >= .18*height
                    and max(np.diff(centres)) <= .5):
                return "'"
    if (height < 7 or not .72*height <= width <= 1.65*height
            or bottom > .49*len(ink) or height < .20*len(ink)):
        return
    crop = ink[y:bottom, x:right]
    distinct = None
    for threshold in (65, 130):
        mask = crop > threshold
        if threshold == 65 and _twin_primes(mask) and _twin_primes(crop > 130):
            return "''"
        parts = _islands(mask)
        if (len(parts) in (2, 3) and
                all(t <= .19*height and b >= .8*height and .18*height <= r-l <= .67*height
                    for l, t, r, b in parts)):
            # A row crossing the accents must see distinct narrow tips
            # leaning the same way. Reject a broken m or a raised number.
            rows = [_runs(mask[i]) for i in (height//5, height//2, 3*height//4)]
            # A broad head can carry one more pixel than the shaft.
            # Keep the narrow, slanted lower ends mandatory.
            tapered = all(b-a > d-c for (a, b), (c, d) in zip(rows[0], rows[2]))
            if (all(len(runs) == len(parts) for runs in rows)
                    and all(b-a <= .36*height + (1 if tapered and j == 0 else 0)
                            for j, runs in enumerate(rows) for a, b in runs)
                    and all(a+b >= c+d+.14*height for (a, b), (c, d) in zip(rows[0], rows[2], strict=True))):
                # Faint arches can vanish at the higher threshold.
                if len(parts) == distinct:
                    return "'"*len(parts)
                distinct = len(parts)
        # With heavy inking only the tips of a double prime separate.
        # Require the neural classifier to agree that this is a prime.
        if single and .88*height <= width <= 1.28*height and mask.mean() >= .5:
            for row in mask[-max(2, height//3):]:
                tips = _runs(row)
                if (len(tips) == 2 and tips[1][0]-tips[0][1] >= 2
                        and all(.14*height <= b-a <= .42*height for a, b in tips)):
                    return "''"


def _three_bars(ink, box):
    """Check all three strokes of an equivalence sign, including their spacing."""
    x, y, right, bottom = box
    width, height = right-x, bottom-y
    if height < 5 or width < 1.33*height or width > 4.5*height:
        return False
    glyph = ink[y:bottom, x:right]
    for threshold in (80, 140):
        mask = glyph > threshold
        bars = _runs(mask.any(axis=1))
        if len(bars) != 3:
            continue
        (a, b), (c, d), (e, f) = bars
        if (abs((c-b)-(e-d)) <= max(1, .14*height)
                and abs(a+b+e+f-2*(c+d)) <= max(2, .30*height)
                and all(stop-start <= .3*height
                        and mask[start:stop].sum(axis=1).max() >= .80*width
                        for start, stop in bars)):
            return True
    return False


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


def _slashed_pair(ink, box):
    """Isolate two figures on opposite sides of a diagonal fraction bar."""
    x, y, end, stop = box
    h, w = stop-y, end-x
    if h < 14 or not .72*h <= w <= 1.38*h:
        return
    crop = ink[y:stop, x:end]
    mask = crop > 94
    edge = max(2, round(.10*h))
    top = np.nonzero(mask[:edge])[1]
    bottom = np.nonzero(mask[-edge:])[1]
    if not len(top) or not len(bottom):
        return
    high, low = top.max(), bottom.min()
    if high < .78*w or low > .23*w or not .57*h <= high-low <= 1.22*h:
        return
    # Refine the line using the actual printed stroke. Its lower edge
    # can touch the numerator or the upper hook of the denominator.
    yy, xx = np.indices(crop.shape)
    guide = high-.7 - (high-low-1.4)*yy/(h-1)
    stroke = mask & (abs(xx-guide) <= max(1.6, .083*h))
    if stroke.any(axis=1).mean() < .80:
        return
    slope, offset = np.polyfit(*np.nonzero(stroke), 1)
    distance = xx-(slope*yy+offset)
    figures = []
    for sign in (-1, 1):
        part = crop*(sign*distance > max(1.35, .067*h))
        # Ignore isolated edge pixels left by the cut.
        dots = part > 123
        nearby = np.zeros_like(dots)
        nearby[1:] |= dots[:-1]
        nearby[:-1] |= dots[1:]
        nearby[:, 1:] |= dots[:, :-1]
        nearby[:, :-1] |= dots[:, 1:]
        rows, cols = np.nonzero(dots & nearby)
        if not len(rows):
            return
        a, b, r, d = cols.min(), rows.min(), cols.max()+1, rows.max()+1
        if (not .37*h <= d-b <= .71*h or not .12*w <= r-a <= .57*w
                or sign < 0 and (b > .18*h or r > .60*w)
                or sign > 0 and (d < .82*h or a < .40*w)):
            return
        figures.append(part[b:d, a:r])
    return figures


def _low_minus(ink, box):
    """Split a low, isolated dash sharing columns with an italic base."""
    x, y, end, stop = box
    h, w = stop-y, end-x
    if h < 14 or w < .85*h:
        return
    mask = ink[y:stop, x:end] > 94
    bands = _runs(mask.any(axis=1))
    if len(bands) == 1:
        # A long italic foot can finish on the row immediately above
        # the dash. Require separate islands even at an 8-connected join.
        pair = _islands(mask)
        if len(pair) == 2 and pair[0][3] == pair[1][1]:
            bands = [part[1::2] for part in pair]
    if len(bands) != 2:
        return
    (a, b), (c, d) = bands
    front, bar = np.flatnonzero(mask[a:b].any(0)), np.flatnonzero(mask[c:d].any(0))
    if (b-a < .75*h or d-c > .16*h or len(bar) < max(.3*h, 3*(d-c))
            or bar[0] < .40*w or bar[0] < front[-1]-.12*h
            or len(bar) != bar[-1]-bar[0]+1):
        return
    return ((x+int(front[0]), y+a, x+int(front[-1])+1, y+b),
            (x+int(bar[0]), y+c, x+int(bar[-1])+1, y+d))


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
    if d-c < .46*height or len(low) < .68*width or len(low) < .43*(d-c) or height < 13:
        return
    # A small circumflex often has the same width as an overbar. Look
    # for the two feet and the gap under its peak before testing bars.
    if (4 <= b-a <= .27*height and c-b >= max(2, round(.06*height))
            and len(up) >= max(b-a, .42*len(low))
            and abs(up[0]+up[-1]-low[0]-low[-1]) <= .44*width):
        from ._marks import similarity
        mark = ink[y+a:y+b, upper[0]:upper[2]]
        feet = (mark[-max(1, (b-a)//3):] > 80).any(0)
        third = len(feet)//3
        if (feet[:third].any() and feet[-third:].any() and not feet[len(feet)//2]
                and similarity(mark, "hat") >= .82):
            return "hat", upper, lower
    if b-a > .22*height or c-b < max(2, round(.09*height)):
        return
    if len(up) >= max(1.70*(b-a), .41*len(low)):
        return "bar", upper, lower
    if .65*(b-a) <= len(up) <= 1.4*(b-a) and len(up) <= .40*len(low) and b-a >= 2:
        return "dot", upper, lower
