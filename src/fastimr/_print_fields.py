"""Locate fraction rules, radicals, operators and their arguments in print."""

import numpy as np

from . import _display


def bounds(marks):
    return (min(m.left for m in marks), min(m.top for m in marks),
            max(m.right for m in marks), max(m.bottom for m in marks))


def pixels(gray, marks):
    x, y, r, b = bounds(marks)
    crop = gray[y:b, x:r]
    chosen = np.zeros(crop.shape, dtype=bool)
    for m in marks:
        for start, end, row in m.runs:
            chosen[row-y, start-x:end-x] = True
    return np.where(chosen | (crop >= 185), 255-crop, 0).astype(np.uint8)


def equation_axes(marks, height, width):
    """Count printed equal signs and flag a required evaluation condition."""
    if width < 2.5*height or width > 1800 or height > 180 or len(marks) > 160:
        return 0, False
    bars = [m for m in marks if max(.30*height, 8, 2.95*m.h) <= m.w <= min(1.67*height, .34*width)
            and min(m.left, width-m.right) >= .30*m.w
            and sum(b-a for a, b, _ in m.runs) >= .38*m.w*m.h]
    signs = []
    for upper in bars:
        for lower in bars:
            w = max(upper.w, lower.w)
            if (0 < lower.top-upper.bottom <= .42*w and .18*w <= lower.bottom-upper.top <= .76*w
                    and abs(upper.left-lower.left)+abs(upper.right-lower.right) <= .34*w):
                signs.append((upper.left, (upper.top+lower.bottom)/2, w))
    # Avoid flattening a subscripted condition, an equivalence with three
    # strokes, or an accidental stack of minus signs on different lines.
    if not signs or max(s[2] for s in signs) < .38*height:
        return 0, False
    signs.sort()
    for (x, y, w), (left, axis, other) in zip(signs, signs[1:]):
        # A short equality below the main axis can belong to a tall
        # evaluation bar. Require the reader to recover that structure.
        if (len(signs) == 2 and left-x > 2*w and .42*other <= w <= .75*other
                and .14*height < y-axis < .40*height
                and any(.4*height <= x-m.left <= 1.25*height and m.h >= .78*height
                        and m.w <= .2*m.h for m in marks)):
            return 2, True
        if (left-x < 1.4*w or abs(axis-y) > .25*height
                or min(w, other) < .62*max(w, other) and abs(axis-y) > .14*height):
            return 0, False
    return len(signs), False


def inequalities(marks, height, width):
    """Verify a chain of angles or an angle with its own separate rule."""
    if width < 3*height or width > 1800 or height > 180 or len(marks) > 160:
        return ()
    signs = []
    for angle in marks:
        w, h = angle.w, angle.h
        if (not max(9, .44*height) <= w <= 1.5*height or not .62*w <= h <= 1.12*w
                or min(angle.left, width-angle.right) < .35*w):
            continue
        # Compare the point with BOTH ends. A letter, slash, plus or
        # underlined variable does not turn sharply enough at mid-height.
        samples = [[], [], []]
        for x, end, y in angle.runs:
            band = 5*(y-angle.top)//h
            if band in (0, 2, 4):
                samples[band//2].append((x+end)/2)
        if not all(samples):
            continue
        top, tip, foot = (sum(s)/len(s) for s in samples)
        if abs(top-foot) > .27*w or min(abs(tip-top), abs(tip-foot)) < .43*w:
            continue
        left = tip < top
        ruled = any(abs(m.left-angle.left) <= .24*w and abs(m.right-angle.right) <= .24*w
                    and abs(m.w-w) <= .18*w and m.h <= .64*h and m.top > angle.top+h/2
                    and .09*w <= m.bottom-angle.bottom <= .42*w for m in marks)
        value = (r"\leq" if left else r"\geq") if ruled else ("<" if left else ">")
        signs.append((angle.left, angle.top+h/2, w, value))
    if len(signs) < 2 and not any(s[3].startswith("\\") for s in signs):
        return ()
    signs.sort()
    for (x, y, w, _), (other, axis, size, _) in zip(signs, signs[1:]):
        if other-x < 1.33*w or abs(y-axis) > .25*height or min(w, size) < .67*max(w, size):
            return ()
    return tuple(s[3] for s in signs)


def _fraction_tip(left, right, marks):
    """Distinguish a cracked end of a skewed rule from a free minus."""
    long, short = sorted((left, right), key=lambda c: -c.w)
    if not (long.w >= 70 and 6 <= short.w <= .20*long.w and short.h <= 4):
        return False
    parts = fraction(marks, long)
    if not parts:
        return False
    # Re-evaluate the *whole* column. An italic at the very end may
    # have been left out of the numerator by the shorter rule.
    full = _display.Mark(left.left, min(left.top, right.top), right.right,
                         max(left.bottom, right.bottom), left.runs+right.runs)
    extended = fraction([c for c in marks if c is not left and c is not right], full)
    if not extended:
        return False
    for row, other in zip(parts, extended):
        x, _, r, _ = bounds(row)
        a, _, b, _ = bounds(other)
        if abs(a+b-full.left-full.right) >= abs(x+r-long.left-long.right):
            return False
    return True


def _initial_equals(gray, marks):
    """Separate ink bleed in the leading = of a continuation such as = -f(x)."""
    if len(marks) < 6:
        return
    sign, minus = sorted(marks, key=lambda m: m.left)[:2]
    h, w = sign.h, sign.w
    if (not 7 <= h <= 18 or not 1.8*h <= w <= 3.2*h or minus.h > .62*h
            or not .72*w <= minus.w <= 1.36*w or not 1 <= minus.left-sign.right <= .55*w
            or abs(sign.top+sign.bottom-minus.top-minus.bottom) > .40*h):
        return
    # Look for a light middle row separating two solid strokes. The
    # continuation parser still requires a fraction on the same axis.
    counts = (gray[sign.top:sign.bottom, sign.left:sign.right] < 95).sum(1)
    third = h//3
    gap = third + int(counts[third:-third].argmin())
    if (min(counts[:third].max(), counts[-third:].max()) >= .88*w and counts[gap] <= .73*w):
        restored = gray.copy()
        restored[sign.top+gap, sign.left:sign.right] = 255
        return restored


def reconnect(gray, marks, *, continuation=False):
    """Reconnect short breaks along long, thin rules. Keep unbroken ink."""
    bars = [m for m in marks if m.w >= max(3, 2*m.h) and m.h <= 8]
    restored = _initial_equals(gray, marks) if continuation else None
    for left in bars:
        for right in bars:
            gap = right.left-left.right
            start = max(left.top, right.top)
            end = min(left.bottom, right.bottom)
            if gap == 1 and start < end and _fraction_tip(left, right, marks):
                if restored is None:
                    restored = gray.copy()
                restored[start:end, left.right] = 60
                continue
            if (gap <= 0 or start >= end
                    or abs(left.h-right.h) > 2 or left.w+right.w < 7
                    or min(left.w, right.w) > 14 and max(left.h, right.h) > 4
                    or abs(left.top+left.bottom-right.top-right.bottom) > .82*(left.h+right.h)):
                continue
            faded = gap > min(4, max(3, 1.4*max(left.h, right.h)))
            if faded:
                # A blurred patch on a long rule may leave two much
                # shorter pieces. Require faint residual ink and both
                # arguments extending across the proposed connection.
                width = right.right-left.left
                if (width < 54 or gap > min(18, .2*width) or min(left.w, right.w) < 9
                        or max(left.h, right.h) > 4):
                    continue
                bridge = gray[start:end, left.right:right.left]
                if bridge.mean() > 205 or bridge.min() > 175:
                    continue
                bar = _display.Mark(left.left, start, right.right, end, [])
                nearby = [c for c in marks if c.bottom <= start or c.top >= end]
                parts = fraction(nearby, bar)
                if not parts or any(bounds(row)[0] >= left.right or bounds(row)[2] <= right.left
                                    for row in parts):
                    continue
            if not faded and min(left.h, right.h) >= 3 and left.w+right.w < 15*gap:
                # The last few pixels of a broken fraction rule can
                # themselves break in two. Require a longer continuation.
                if not any(start < c.bottom and c.top < end and c.w > max(left.w, right.w)
                           and c.w+left.w+right.w >= 15*gap
                           and (0 < c.left-right.right <= gap or 0 < left.left-c.right <= gap)
                           for c in bars):
                    continue
            # A complete bar can be closely followed by a minus sign.
            # Only extend a viable fraction rule over ink belonging
            # to an argument, e.g. the hook of a square root below it.
            if not faded and (fraction(marks, left) or fraction(marks, right)):
                short = min((left, right), key=lambda m: m.w)
                if not any(c is not short and min(short.right, c.right)-max(short.left, c.left) > .40*short.w
                           and c.h >= max(6, 2*short.h)
                           and min(abs(short.top-c.bottom), abs(c.top-short.bottom)) <= short.w
                           for c in marks):
                    continue
            if np.any(gray[start:end, left.right:right.left] < 60):
                continue
            if restored is None:
                restored = gray.copy()
            band = restored[start:end, left.left:right.right]
            np.minimum(band, 60, out=band)
    return restored


def _broken_hooks(marks):
    """Check that the two halves of a diagonal lead to a radical roof."""
    free = set(marks)
    ordered = sorted(marks, key=lambda mark: (mark.left, mark.top))
    for m in ordered:
        if m not in free or m.h < 16 or not .42*m.h <= m.w <= 1.17*m.h:
            continue
        for part in ordered:
            if (part not in free or part is m or not 6 <= part.w < 1.55*m.w or part.h < 4
                    or abs(part.left-m.right) >= .25*m.h
                    or not .06*m.h < m.top-part.top < .45*m.h
                    or not m.top-.15*m.h < part.bottom < m.bottom-.34*m.h):
                continue
            if not any(0 <= c.left-part.right <= .37*m.h and c.w >= 4*c.h
                       and abs(c.top-part.top) <= .10*m.h for c in free):
                continue
            hook = _display.Mark(*bounds([m, part]), m.runs+part.runs)
            if _display.symbol(hook) == "sqrt":
                # Faded diagonals can leave specks on the line between
                # hook and roof. Keep them out of the radicand.
                remnants = [c for c in free if max(c.w, c.h) <= .20*m.h
                            and m.right-.1*m.h <= c.left and c.right <= part.left+.1*m.h
                            and part.bottom-.1*m.h <= c.top and c.bottom <= m.bottom-.16*m.h]
                free.difference_update((m, part), remnants)
                free.add(hook)
                break
    return free


def _broken_sums(marks):
    """Reunite the heavy diagonal and serifs of a faded summation sign.

    On some scans the lower diagonal is a hairline. Require the opposite
    slope above the gap, the upper right corner, and a row of limits.
    """
    free = set(marks)
    ordered = sorted(marks, key=lambda m: (m.top, m.left))
    for foot in ordered:
        w = foot.w
        # A break across the upper serif may leave the entire right
        # corner detached within the width of the intact lower bar.
        if (foot in free and foot.h >= 24 and .55 <= w/foot.h <= 1.12
                and any(b-a >= .76*w and y >= foot.bottom-.12*w for a, b, y in foot.runs)
                and not any(b-a >= .64*w and y <= foot.top+.15*w for a, b, y in foot.runs)):
            pieces = {c for c in free if c.left >= foot.left+.3*w and c.right <= foot.right
                      and abs(c.top-foot.top) <= .06*foot.h and c.bottom <= foot.top+.38*foot.h}
            if any(c.right >= foot.right-.09*w and c.h >= .17*foot.h and c.w >= .17*w for c in pieces):
                whole = _display.Mark(*bounds(pieces | {foot}), foot.runs+[r for c in pieces for r in c.runs])
                if _sum(free-pieces-{foot}, whole):
                    free.difference_update(pieces, (foot,))
                    free.add(whole)
                    continue
        if (foot not in free or w < 18 or not .12*w <= foot.h <= .55*w
                or not any(b-a >= .76*w and y >= foot.bottom-.2*w for a, b, y in foot.runs)):
            continue
        for arm in ordered:
            # The break can also be at the foot of the thin, returning
            # diagonal. In that case the top and the elbow stay attached.
            if (arm in free and .85*w <= arm.h <= 1.24*w and .82*w <= arm.w <= 1.08*w
                    and abs(arm.left-foot.left) <= .12*w and -.25*w <= foot.top-arm.bottom <= .12*w
                    and 1.18*w <= foot.bottom-arm.top <= 1.56*w):
                turn = [a+b for a, b, y in arm.runs if .56*arm.h <= y-arm.top <= .70*arm.h]
                tail = [a+b for a, b, y in arm.runs if y >= arm.bottom-.12*arm.h]
                if turn and tail and np.median(turn)-np.median(tail) > .42*w:
                    joined = _display.Mark(*bounds((arm, foot)), arm.runs + foot.runs)
                    if _sum(free-{arm, foot}, joined):
                        free.difference_update((arm, foot))
                        free.add(joined)
                        break
            if (arm not in free or not .48*w <= arm.h <= .84*w or not .54*w <= arm.w <= .94*w
                    or abs(arm.left-foot.left) > .14*w or not -.09*w <= foot.top-arm.bottom <= .38*w
                    or not 1.02*w <= foot.bottom-arm.top <= 1.45*w):
                continue
            tip = [a+b for a, b, y in arm.runs if y <= arm.top+.16*arm.h]
            elbow = [a+b for a, b, y in arm.runs if y >= arm.bottom-.17*arm.h]
            if (not tip or not elbow or np.median(elbow)-np.median(tip) < .53*w
                    or any(b-a > .48*w for a, b, y in arm.runs if y > arm.top+.18*arm.h)):
                continue
            parts = {c for c in free if c.left >= foot.left-.14*w and c.right <= foot.right+.10*w
                     and c.top >= arm.top-.09*w and c.bottom <= foot.bottom}
            if not any(c is not arm and abs(c.right-foot.right) <= .11*w
                       and abs(c.top-arm.top) <= .09*w and c.h >= .18*w for c in parts):
                continue
            joined = _display.Mark(*bounds(parts), [row for c in parts for row in c.runs])
            if _sum(free-parts, joined):
                free.difference_update(parts)
                free.add(joined)
                break
    return free


def _small_column(parts, bar):
    """Distinguish a compact fraction from the crossbar of a letter."""
    heights = []
    for operand in parts:
        if len(operand) != 1:
            return False
        glyph, = operand
        if (not .50*bar.w <= glyph.h <= 1.65*bar.w or not .22*bar.w <= glyph.w <= .84*bar.w
                or min(glyph.left-bar.left, bar.right-glyph.right) < .05*bar.w
                or max(bar.top-glyph.bottom, glyph.top-bar.bottom) > .27*bar.w):
            return False
        heights.append(glyph.h)
    return min(heights) >= .68*max(heights)


def _separate_rules(marks):
    """Release a fraction rule touching the ink in either row.

    Try the widest continuous stroke in each island. Keep the cut only
    when the full column supplies a numerator and a denominator.
    """
    free = set(marks)
    for m in marks:
        compact = m.w < max(30, 1.6*m.h)
        if m.h < 8 or compact and not (12 <= m.w <= 65 and .60*m.w <= m.h <= 3.2*m.w):
            continue
        x, end, y = max(m.runs, key=lambda span: span[1]-span[0])
        if end-x < .88*m.w:
            continue
        counts = [0]*m.h
        for a, b, row in m.runs:
            if not compact or min(a-m.left, m.right-b) <= .10*m.w:
                counts[row-m.top] += b-a
        t = b = y
        # A tiny digit may touch the rule across most of its stem.
        threshold = (.63 if compact else .20)*m.w
        while t > m.top and counts[t-1-m.top] > threshold:
            t -= 1
        while b+1 < m.bottom and counts[b+1-m.top] > threshold:
            b += 1
        if b-t+1 >= min(m.h-2, (.22 if compact else .14)*m.w):
            continue
        rule = _display.Mark(m.left, t, m.right, b+1,
                             [run for run in m.runs if t <= run[2] <= b])
        rest = np.zeros((m.h, m.w), dtype=bool)
        for a, end, row in m.runs:
            if not t <= row <= b:
                rest[row-m.top, a-m.left:end-m.left] = True
        trial = free - {m} | {rule}
        # Ignore thin remnants at the edge of the separated stroke.
        pieces = [part for part in _display.components(rest) if part.h > 2]
        for part in pieces:
            # A scratch touching the underside of a wide rule can look
            # like a minus. Check that the entire denominator is a
            # separate, centred glyph before discarding the burr.
            if (not compact and part.top+m.top == rule.bottom and part.h <= .06*rule.w
                    and part.w <= .14*rule.w and len(pieces) == 1
                    and any(c is not m and c.top > rule.bottom and c.h >= 4*part.h
                            and c.left > m.left+part.right+part.w and c.top-rule.bottom <= .25*rule.w
                            and abs(c.left+c.right-rule.left-rule.right) <= .1*rule.w for c in free)):
                continue
            trial.add(_display.Mark(m.left+part.left, m.top+part.top, m.left+part.right,
                                    m.top+part.bottom,
                                    [(m.left+a, m.left+r, m.top+y) for a, r, y in part.runs]))
        parts = fraction(trial, rule)
        if parts and (not compact or _small_column(parts, rule)):
            free = trial
    return free


def fraction(free, bar):
    """Claim the column under a rule, allowing a small italic overhang."""
    if bar.w < max(9, 3.05*bar.h):
        return
    extra = max(2, min(.16*bar.w, 7))
    column = [c for c in free if c is not bar and bar.left-extra <= c.left
              and c.right <= bar.right+extra and bar.left-.5 <= (c.left+c.right)/2 <= bar.right+.5]
    above = [c for c in column if c.bottom <= bar.top]
    below = [c for c in column if c.top >= bar.bottom]
    if not above or not below or len(above)+len(below) != len(column):
        return
    # A broken plus can leave one or more pieces of its upright on
    # either side of the rule. Keep the cross together for the glyph
    # reader when the pieces form one thin, centred vertical stroke.
    x, y, r, b = bounds(column)
    if (r-x <= .16*bar.w and abs(x+r-bar.left-bar.right) <= .16*bar.w
            and .64*bar.w <= b-y <= 1.18*bar.w
            and abs(y+b-bar.top-bar.bottom) <= .21*bar.w
            and min(bar.top-max(m.bottom for m in above),
                    min(m.top for m in below)-bar.bottom) == 0):
        return
    # When a tall numerator overhangs its rule, keep a small, closely
    # set suffix on the same line, well above the main math axis.
    left, top, end, stop = bounds(above)
    if (end > bar.right and stop-top >= .80*bar.w and left <= bar.left+.15*bar.w
            and stop <= bar.top-.12*bar.w):
        above.extend(c for c in free if c not in above and end-.10*bar.w <= c.left <= end+.15*bar.w
                     and c.right <= bar.right+.32*bar.w and c.h <= .36*(stop-top)
                     and top <= c.top and c.bottom <= min(stop+.15*bar.w, bar.top-.12*bar.w))
    # A final index can protrude past the rule of a long denominator.
    # Require the preceding letter right at the end of the bar and
    # other indices of the same size on the same lowered baseline.
    left, top, end, stop = bounds(below)
    h = stop-top
    if (len(below) >= 5 and end-left >= .8*bar.w and h <= .4*bar.w
            and abs(bar.right-end) <= .14*h):
        trailing = [c for c in free if end <= c.left <= end+.15*h and c.w <= .5*h
                    and .28*h <= c.h <= .68*h and abs(c.bottom-stop) <= .15*h
                    and c.top >= top+.3*h and sum(abs(m.w-c.w) <= .08*h and abs(m.h-c.h) <= .1*h
                        and abs(m.bottom-c.bottom) <= .15*h for m in below) >= 2]
        if len(trailing) == 1:
            below.extend(trailing)
    # A raised fraction can have an independent index directly below
    # the denominator. Look for its base to the left of the rule.
    if len(below) > 1:
        for base in free:
            if not (base.h >= 14 and .42*base.h <= bar.w <= 1.4*base.h
                    and 0 <= bar.left-base.right <= .34*base.h
                    and base.top-.9*base.h < bar.bottom <= base.top+.1*base.h):
                continue
            lower = [c for c in below if c.top >= base.top+.44*base.h]
            row = [c for c in below if c not in lower]
            if not lower or not row:
                continue
            x, y, r, b = bounds(lower)
            if (x-base.right <= .3*base.h and base.bottom <= b <= base.bottom+.78*base.h
                    and b-y <= .91*base.h and y-bounds(row)[3] >= .32*base.h):
                below = row
                break
    for part in (above, below):
        x, y, r, b = bounds(part)
        if b-y < max(5, bar.h) or abs(x+r-bar.left-bar.right) > .65*bar.w:
            return
        if len(part) == 1 and r-x >= 3.4*(b-y):
            return
    return above, below


def _degree(free, left, top, height):
    """A root index sits above the left stroke, outside the radicand."""
    return [c for c in free if left-.08*height <= c.left and c.right <= left+.42*height
            and top-.12*height <= c.top and c.bottom <= top+.42*height and c.h >= .15*height]


def radical(free, mark):
    """Match the hook and roof of a radical even when set in separate pieces."""
    first = mark
    right = mark.right
    top = mark.top
    roof = [mark]
    if mark.h >= 16 and _display.symbol(mark) == "sqrt":
        bottom = mark.bottom
    elif mark.w >= max(8, 4*mark.h):
        hooks = [c for c in free if c.h >= max(.18*mark.w, 15) and .40*c.h <= c.w <= 1.36*c.h
                 and abs(c.right-mark.left) <= .54*c.h and abs(c.top-mark.top) <= .17*c.h
                 and c.left < mark.left and c.bottom >= mark.bottom+8]
        if not hooks:
            return
        first = max(hooks, key=lambda c: c.h)
        bottom = first.bottom
        roof.append(first)
        # A check-shaped hook starts below the roof. An ordinary V next
        # to an overlined variable has two tips at the same height.
        start = min(y-first.top for a, _, y in first.runs if a <= first.left+.18*first.w)
        if (not any(x > first.left+.44*first.w and y <= first.top+.16*first.h
                    for x, _, y in first.runs) or not .08*first.h <= start <= .58*first.h):
            return
        # A printed index displaces the hook downwards, sometimes as
        # far as the middle of the radical. Require visible ink above it.
        if start > .44*first.h and not _degree(free, first.left, top, bottom-top):
            return
        roof.extend(c for c in free if first.right <= c.left < mark.left and c.right <= mark.left
                    and abs(c.top-top) <= .11*first.h and c.h <= .16*first.h)
    else:
        return
    h = bottom-top
    for c in sorted(free, key=lambda m: (m.left, m.top)):
        if (c not in roof and c.w >= 1.5*c.h and -.15*h <= c.left-right <= .30*h
                and -.11*h <= c.top-top < .15*h and c.h <= .20*h):
            roof.append(c)
            right = c.right
    if right-first.left < .99*h:
        return
    inner = [c for c in free if c not in roof and c.left >= first.left+.3*h
             and c.right <= right+max(2, .10*h) and c.top >= top+.08*h and c.bottom <= bottom+.24*h]
    if not inner or all(c.w >= 3*c.h or c.h < .26*h for c in inner):
        return
    x, y, r, b = bounds(inner)
    if not (.50*h <= x-first.left <= 1.52*h and r-x >= .23*(right-first.left) and .32*h <= b-y <= 1.1*h):
        return
    return roof, inner


def _overline(free, bar):
    """A rule covering a whole group, without a numerator or radical."""
    if bar.w < max(22, 7*bar.h):
        return
    pad = max(2, min(.07*bar.w, 6))
    inner = [c for c in free if c is not bar and c.left >= bar.left-pad and c.right <= bar.right+pad]
    if len(inner) < 3 or any(c.top < bar.bottom for c in inner):
        return
    left, top, right, bottom = bounds(inner)
    if (bottom-top >= 12 and top-bar.bottom <= .35*(bottom-top)
            and max(abs(left-bar.left), abs(right-bar.right)) <= .14*bar.w):
        return (inner,)


def _sum(free, mark):
    """A large sigma with one or two centred rows of limits."""
    if mark.h < 20 or not .55 <= mark.w/mark.h <= 1.12:
        return

    def width(lo, hi):
        return max((b-a for a, b, y in mark.runs if lo <= (y-mark.top)/mark.h <= hi), default=0)

    if width(.85, 1) < .64*mark.w or width(.4, .60) > .50*mark.w:
        return
    if width(0, .15) < .64*mark.w:
        # A break in the upper serif can leave two shorter aligned runs.
        tips = [(a, b) for a, b, y in mark.runs if y <= mark.top+.12*mark.h and b-a >= .18*mark.w]
        if not (any(a-mark.left <= .12*mark.w for a, b in tips)
                and any(mark.right-b <= .12*mark.w for a, b in tips)):
            return
    middle = [(x+b)/2 for x, b, y in mark.runs if .43 < (y-mark.top)/mark.h < .58]
    if not middle or not .30 < (np.median(middle)-mark.left)/mark.w < .83:
        return
    column = [c for c in free if mark.left-.65*mark.w <= c.left and c.right <= mark.right+.65*mark.w]
    upper = [c for c in column if -1 <= mark.top-c.bottom <= .63*mark.h]
    lower = [c for c in column if -1 <= c.top-mark.bottom <= .44*mark.h]
    if lower:
        # The dot of an i below a small 2 is not a summation limit.
        # Require enough ink for a character, not just its accent.
        if max(c.bottom for c in lower)-min(c.top for c in lower) < .20*mark.h:
            return
        # A small 2 directly above an i can also have a flat top and
        # foot. Its upper loop returns to the left edge, unlike a sigma.
        if (not upper and max(c.h for c in lower) > .77*mark.h
                and any(.30*mark.h < y-mark.top < .46*mark.h and a-mark.left < .12*mark.w
                        for a, _, y in mark.runs)):
            return
        if not upper:
            # A star can be set just to the right of the upper tip.
            upper = [c for c in column if mark.right <= c.left <= mark.right+.14*mark.w
                     and .18*mark.h < c.h < .36*mark.h and .8*c.h <= c.w <= 1.25*c.h
                     and mark.top <= c.top and c.bottom <= mark.top+.48*mark.h]
        return lower, upper
    if len(upper) == 1:
        # A domain of summation can be printed over the operator.
        limit = upper[0]
        if (.20*mark.h <= limit.h <= .55*mark.h and .14*mark.w <= limit.w <= .85*mark.w
                and abs(limit.left+limit.right-mark.left-mark.right) <= .36*mark.w
                and mark.top-limit.bottom <= .26*mark.h):
            return [], upper


def _integral(free, mark):
    """Keep side limits of a tall integral separate from its integrand."""
    h = mark.h
    if h < 21:
        return
    consumed = [mark]
    # A domain of integration may be centred above the integral without
    # a lower bound. Check both curls and the entire rising stem when a
    # heavy serif makes the sign a little wider than usual.
    if h >= 36 and .27*h < mark.w < .5*h:
        domain = [m for m in free if .17*h <= m.h <= .46*h and .1*h <= m.w <= .5*h
                  and .02*h <= mark.top-m.bottom <= .28*h
                  and -.34*mark.w <= m.left+m.right-mark.left-mark.right <= 1.40*mark.w]
        # A plain slash has only one stroke per row. Look inside each
        # hook for a gap between the tip and the main stroke.
        rows = [y for _, _, y in mark.runs]
        top = [y for y in rows if y < mark.top+.22*h]
        foot = [y for y in rows if y > mark.bottom-.22*h]
        if (len(domain) == 1 and len(top) > len(set(top)) and len(foot) > len(set(foot))
                and not any(mark.bottom-.20*h <= m.top <= mark.bottom+.28*h
                            and mark.left <= m.left < mark.right+.16*h for m in free)
                and all(b-a < .5*mark.w and abs(((a+b)/2-mark.left)/mark.w -
                        (.81-.62*(y-mark.top)/h)) < .22 for a, b, y in mark.runs)):
            return consumed, ([], domain)
    if _display.symbol(mark) != "int":
        # A thin upper curl can break off the stem. Require a single
        # nearby tip, the entire slanted stroke and both side limits.
        if h < 40 or not .15*h <= mark.w < .27*h:
            return
        tips = [m for m in free if mark.left < m.left <= mark.right+.05*h and m.right >= mark.right
                and m.top < mark.top and abs(m.bottom-mark.top) <= .08*h and m.h <= .22*h]
        if len(tips) != 1:
            return
        consumed.extend(tips)
        mark = _display.Mark(*bounds(consumed), mark.runs+tips[0].runs)
        if _display.symbol(mark) != "int":
            return
        free = free.difference(consumed)
        h = mark.h
    # The upper and lower bounds start at different x positions because
    # the integral is slanted. Stop the limit at a visible word gap.
    near = sorted((m for m in free if mark.left+.42*mark.w <= m.left <= mark.right+.86*h
                   and mark.top-.28*h <= m.top and m.bottom <= mark.bottom+.28*h
                   and 2 <= m.h <= .45*h and m.w <= .58*h), key=lambda m: (m.left, m.top))

    def limit(upper):
        bound = []
        right = mark.right+(.28 if upper else .09)*h
        for m in near:
            if m.left > right:
                break
            if (m.bottom <= mark.top+.35*h if upper else m.top >= mark.bottom-.35*h):
                bound.append(m)
                right = m.right+.13*h
        return bound

    lower, upper = limit(False), limit(True)
    if lower and upper:
        return consumed, (lower, upper)


def _limit(free, arrow):
    """Propose an operator above a horizontal arrow. Both rows are read later."""
    w = arrow.w
    if w < 10 or arrow.h < 5 or not 1.25 <= w/arrow.h <= 3.1 or max(b-a for a,b,y in arrow.runs) < .55*w:
        return
    middle = (arrow.left+arrow.right)/2
    # A one-sided limit such as x → 0 + 0 places the arrow left of
    # centre. Its last digit can extend beyond the m of lim.
    upper = [c for c in free if abs((c.left+c.right)/2-middle) <= 1.53*w
             and 0 <= arrow.top-c.bottom < 3.0*w and c.top >= arrow.top-3.3*w]
    if upper and min(c.left for c in upper) >= arrow.left-.15*w:
        upper.extend(c for c in free if 1.53*w < (c.left+c.right)/2-middle <= 1.88*w
                     and 0 <= arrow.top-c.bottom < 3.0*w and c.top >= arrow.top-3.3*w)
    if not 2 <= len(upper) <= 6:
        return
    x, y, end, stop = bounds(upper)
    if not (1.33 <= (end-x)/(stop-y) <= 2.55 and 1.21*w <= end-x <= 3.35*w):
        return
    middle = (x+end)/2
    radius = max(.82*(end-x), 1.92*w)
    if middle > arrow.right+.30*w:
        radius = max(radius, 1.06*(end-x))
    lower = [c for c in free if c.top > stop and c.bottom <= arrow.bottom+.65*w
             and abs((c.left+c.right)/2-middle) <= radius]
    if (3 <= len(lower) <= 7 and any(c.right <= arrow.left for c in lower)
            and any(c.left >= arrow.right for c in lower)):
        return lower, upper


def split(marks):
    """A mark can belong to only one argument of one enclosing structure."""
    free = set(marks)
    fields = []
    for m in sorted(marks, key=lambda c: (-c.w, -c.h, c.left, c.top)):
        if m not in free:
            continue
        consumed = [m]
        if args := fraction(free, m):
            kind = "frac"
        elif root := radical(free, m):
            consumed, inner = root
            args, kind = (inner,), "sqrt"
            left, top, _, bottom = bounds(consumed)
            remaining = free.difference(consumed, inner)
            degree = _degree(remaining, left, top, bottom-top)
            if degree:
                # Faded ink can leave a disconnected corner inside a digit.
                x, y, r, b = bounds(degree)
                degree.extend(c for c in remaining.difference(degree)
                              if x <= c.left and c.right <= r and y <= c.top and c.bottom <= b)
                args = (inner, degree)
        elif args := _sum(free, m):
            kind = "sum"
        elif integral := _integral(free, m):
            kind = "int"
            consumed, args = integral
        elif args := _limit(free, m):
            kind = "lim"
        elif args := _overline(free, m):
            kind = "overline"
        else:
            continue
        fields.append((kind, bounds(args[1] if kind == "lim" else consumed), args))
        free.difference_update(consumed, *args)
    for kind, box, args in sorted(fields, key=lambda entry: entry[1][0]):
        prefix = [c for c in free if c.left < box[0]]
        if prefix:
            yield "text", bounds(prefix), (prefix,)
            free.difference_update(prefix)
        yield kind, box, args
    if free:
        yield "text", bounds(free), (list(free),)


def prepare(marks):
    return _broken_hooks(_broken_sums(_separate_rules(marks)))


def wrapped(marks):
    """Split at white space between an ending and a leading equals sign."""
    if len(marks) < 10:
        return
    left, top, right, bottom = bounds(marks)
    if right-left < 2.5*(bottom-top):
        return
    ordered = sorted(marks, key=lambda m: m.top)
    end = top
    for i, mark in enumerate(ordered):
        start = mark.top
        if (start-end >= max(2, .025*(bottom-top))
                and min(end-top, bottom-start) >= .20*(bottom-top)):
            before, after = ordered[:i], ordered[i:]
            # Several bars on the same line can denote an identity or
            # a fraction over an equals sign. Check both outer edges.
            if len(before) >= 4 and len(after) >= 4:
                tail = sorted(before, key=lambda m: -m.right)[:2]
                head = sorted(after, key=lambda m: m.left)[:2]
                size = max(c.w for c in tail+head)
                if (tail[0].left-head[0].right > 2*size and size >= 8
                        and all(.81*size <= c.w and 3*c.h <= c.w for c in tail+head)
                        and all(abs(a.left-b.left) <= .15*size
                                and 0 < b.top-a.bottom <= .42*size
                                and .18*size <= b.bottom-a.top <= .65*size
                                for a, b in (tail, head))):
                    return before, after
        end = max(end, mark.bottom)


def stacked(marks):
    """Conservative, model-free check before attempting a printed display."""
    return 3 <= len(marks) <= 160 and any(
        kind != "text" for kind, _, _ in split(prepare(marks)))


def trim_edge(marks, height):
    """Ignore scattered tips of ink from the next line at the lower cut."""
    if height < 30:
        return marks
    if height >= 55:
        # A two-pixel dash next to more ink can be part of a hairline.
        solid = [m for m in marks if m.w*m.h > 2]
        marks = [m for m in marks if m.w*m.h > 2 or any(
            max(m.left-c.right, c.left-m.right, m.top-c.bottom, c.top-m.bottom) <= 1 for c in solid)]
    tips = [m for m in marks if m.h <= 2 and m.bottom >= height-.035*height and m.w <= .25*height]
    if (len(tips) >= 2 and max(m.left for m in tips)-min(m.left for m in tips) >= .65*height
            and any(m.w >= 2*m.h for m in tips)):
        return [m for m in marks if m not in tips]
    return marks
