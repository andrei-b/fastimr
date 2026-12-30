"""Find independent subexpressions in the original pixels before resizing."""
from collections import defaultdict
import re

import numpy as np
from PIL import ImageOps

from . import _engine, _line


def bands(projection, gap=0):
    """Half-open ink runs, optionally bridging small gaps within a glyph or cell."""
    runs = []
    for a, b in np.flatnonzero(np.diff(np.r_[False, projection, False])).reshape(-1, 2):
        if runs and a - runs[-1][1] <= gap:
            runs[-1] = (runs[-1][0], int(b))
        else:
            runs.append((int(a), int(b)))
    return runs


def bounds(mask):
    x = np.flatnonzero(mask.any(0))
    if len(x):
        y = np.flatnonzero(mask.any(1))
        return int(x[0]), int(y[0]), int(x[-1]+1), int(y[-1]+1)


def operator(mask):
    """Require the entire isolated column to look like a baseline operator."""
    box = bounds(mask)
    if not box:
        return None
    a, t, b, d = box
    if abs((t+d) / 2 - len(mask)/2) > .17 * len(mask):
        return None
    ink = mask[t:d, a:b]
    h, w = ink.shape
    if w < 6:
        return None
    lines = bands(ink.any(1))
    if len(lines) == 2:
        top, bottom = [ink[u:v] for u, v in lines]
        if bottom.sum(1).max() < .72*w:
            return None
        if h <= .7*w and top.sum(1).max() >= .72*w and max(map(len, (top, bottom))) <= .24*w:
            return "="
        if .7*w < h < 1.4*w and len(bottom) < .24*w and cross(top):
            return r"\pm "
    # In some fonts the upright stroke touches the lower rule of a plus-minus.
    if .75*w < h < 1.4*w:
        rules = bands(ink.sum(1) >= .75*w)
        if len(rules) == 2 and rules[1][0] >= .75*h and cross(ink[:rules[1][0]]):
            return r"\pm "
    if .75*w < h < 1.3*w and cross(ink):
        return "+"
    return None


def cross(ink):
    h, w = ink.shape
    rows, cols = ink.sum(1), ink.sum(0)
    return (rows.max() >= .8*w and cols.max() >= .8*h and ink.mean() < .52
            and abs(rows.argmax()-h/2) < .25*h and abs(cols.argmax()-w/2) < .25*w)


def grid(mask):
    """Find vertical determinant rules with full-height gutters on both sides."""
    h = len(mask)
    if h < 24:
        return
    edges = [(a, b) for a, b in bands(mask.any(0))
             if b-a <= .08*h and mask[:, a:b].any(1).sum() >= .78*h]
    if not edges or len(edges) % 2 or len(edges) > 8:
        return
    grids = []
    for (a, b), (c, d) in zip(edges[::2], edges[1::2]):
        ink = mask[:, b:c]
        rows = bands(ink.sum(1) > 1, .05*h)
        if not 2 <= len(rows) <= 6:
            return
        cols = bands(ink.sum(0) > max(1, .02*h), .35*h/len(rows))
        if not 2 <= len(cols) <= 6 or any(not ink[y:z, x:u].any()
                                        for y, z in rows for x, u in cols):
            return
        grids.append((a, d, b, c, rows, cols))
    return grids


def vote(model, image):
    sizes = [x for h in (20, 22, 24, 26, 28, 30) if (x := _line.prepare(image, h)) is not None]
    votes = defaultdict(list)
    for result in model.read(sizes, fragment=True):
        if result:
            text, score = result
            if score >= .9:
                votes[text].append(score)
    if not votes:
        return
    text = max(votes, key=lambda x: (len(votes[x]), sum(votes[x])))
    if len(votes[text]) >= 3 and all(len(v) < len(votes[text]) for k, v in votes.items() if k != text):
        return text, min(votes[text])


def cell(model, image):
    """A repeated digit can disappear in a collapsed CTC sequence."""
    mask = np.asarray(image) < 160
    columns = bands(mask.any(0))
    if 2 <= len(columns) <= 10:
        digits = []
        for a, b in columns:
            part = mask[:, a:b]
            if part.any(1).sum() < .75*len(mask):
                break
            result = vote(model, image.crop((a, 0, b, len(mask))))
            if not result or not re.fullmatch("[0-9]", result[0]):
                break
            digits.append(result)
        else:
            return "".join(t for t, _ in digits), min(s for _, s in digits)
    return vote(model, image)


def array_body(text, height, width):
    """Only trust a matrix transcription that accounts for every visible cell."""
    match = re.fullmatch(r"\\begin\{array\}\s*\{[clr ]+\}(.*)\\end\{array\}", text, re.S)
    if not match:
        return
    rows = match[1].split(r"\\")
    if len(rows) == height and all(len(r.split("&")) == width and
                                   all(c.strip() for c in r.split("&")) for r in rows):
        return match[1]


def determinants(image, mask, grids, models, decode):
    """Read a chain of determinants. Never return a partial matrix."""
    if sum(len(r)*len(c) for *_, r, c in grids) > 48:
        return
    cells, scripts = models()
    gray = ImageOps.autocontrast(image)
    text, scores = [], []

    def separator(start, end):
        region = mask[:, start:end]
        if not region.any():
            return True
        op = operator(region)
        if op:
            text.append(op)
            return True
        part = image.crop((start, 0, end, image.height))
        result = decode(part)
        if not result or result[1] < .8 or not re.fullmatch(r"[a-zA-Z0-9=+., -]+", result[0]):
            return False
        text.append(result[0])
        scores.append(result[1])
        return True

    start = 0
    for a, end, b, c, rows, cols in grids:
        if not separator(start, a):
            return
        start = end
        text.append(r"\begin{vmatrix}")
        # Keep context for long expressions inside cells when possible.
        if any(u-x > 2*(z-y) for x, u in cols for y, z in rows) and len(rows) >= 3:
            answer = decode(image.crop((b, 0, c, image.height)))
            if answer and answer[1] >= .9:
                body = array_body(answer[0], len(rows), len(cols))
                if body:
                    text.extend([body, r"\end{vmatrix}"])
                    scores.append(answer[1])
                    continue
        for i, (y, z) in enumerate(rows):
            if i:
                text.append(r"\\")
            for j, (x, u) in enumerate(cols):
                if j:
                    text.append("&")
                box = (b+x, y, b+u, z)
                crop = image.crop(box)
                result = cell(cells, gray.crop(box))
                if crop.width <= 1.4 * crop.height:
                    try:
                        pixels = _engine.prepare(crop)
                    except ValueError:
                        pixels = None
                    if pixels is not None:
                        script = scripts.read([pixels])[0]
                        if script["readings"] and script["math"] >= _engine.MATH_THRESHOLD:
                            best = script["readings"][0]
                            if _engine.PAIR_TEXT.fullmatch(best["text"]) and best["confidence"] > .8:
                                result = best["text"], best["confidence"]
                if not result:
                    result = decode(crop)
                if not usable(result) or re.search(r"&|\\\\|\\(?:begin|end)\b", result[0]):
                    return
                text.append(result[0])
                scores.append(result[1])
        text.append(r"\end{vmatrix}")
    if separator(start, image.width):
        return "".join(text), min(scores)


def fraction(mask):
    """A rule must span the window with detached ink above and below."""
    h, w = mask.shape
    if w < 12 or h < 18:
        return
    for top, end in bands(mask.any(1)):
        if top < .18*h or end > .82*h or end-top > .16*h:
            continue
        # Distinct fraction rules at the same height must not become one
        # enclosing fraction. Only bridge small breaks in a scanned rule.
        if not any(b-a >= .88*w for a, b in bands(mask[top:end].any(0), max(1, .02*h))):
            continue
        if min(mask[:top].any(1).sum(), mask[end:].any(1).sum()) >= .12*h:
            return top, end


def partition(mask):
    """Split only in clear vertical gutters. Prefer relations near the middle."""
    h, w = mask.shape
    if w < h:
        return
    cuts = []
    for a, b in bands(mask.any(0)):
        if a < .15*h or w-b < .15*h:
            continue
        op = operator(mask[:, a:b])
        if op and min(mask[:, :a].any(1).sum(), mask[:, b:].any(1).sum()) >= .25*h:
            cuts.append((op != "=", abs(a+b-w), a, b, op))
    if cuts:
        _, _, a, b, op = min(cuts)
        return a, b, op


def windows(image):
    """Describe a split as literal LaTeX around two complete child windows."""
    mask = np.asarray(ImageOps.autocontrast(image)) < 180
    box = bounds(mask)
    if not box:
        return
    left, top, right, bottom = box
    mask = mask[top:bottom, left:right]
    if bar := fraction(mask):
        a, b = bar
        return (r"\frac{", image.crop((left, top, right, top+a)), "}{",
                image.crop((left, top+b, right, bottom)), "}")
    if cut := partition(mask):
        a, b, op = cut
        return ("", image.crop((left, top, left+a, bottom)), op,
                image.crop((left+b, top, right, bottom)), "")


def mismatch(split, text):
    """Check for skipped structure without assuming that token scores are calibrated."""
    if not split:
        return False
    prefix, left, op, right, _ = split
    if prefix:
        return r"\frac" not in text
    if op != "=":
        return False
    # Compare visible fractions in a chain with the corresponding TeX spans.
    parts = text.split("=")
    queue = [left, right]
    terms = []
    while queue and len(queue)+len(terms) <= 8:
        part = windows(queue.pop(0))
        if part and part[2] == "=":
            queue[:0] = [part[1], part[3]]
        else:
            terms.append(part)
    if queue or len(parts) != len(terms):
        return len(parts) < len(terms)
    return any(s and s[0] and r"\frac" not in t for s, t in zip(terms, parts))


def usable(answer):
    if not answer or answer[1] < .75 or not answer[0].strip():
        return False
    text = answer[0].strip()
    return (not text.startswith(("_", "^", "=", "&"))
            and not text.endswith(("+", "-", "=", "&"))
            and text.count("(") == text.count(")") and text.count("[") == text.count("]"))


def clipped_edge(image):
    """Exclude a tiny detached sliver cut by the right edge, only for a retry."""
    mask = np.asarray(ImageOps.autocontrast(image)) < 180
    h, w = mask.shape
    if not mask[:, -1].any():
        return
    runs = bands(mask.any(0))
    if len(runs) < 2:
        return
    a = runs[-1][0]
    _, y, _, z = bounds(mask[:, a:])
    if w-a < .08*h and z-y < .22*h and y > .32*h and z < .83*h and a-runs[-2][1] > .04*h:
        return image.crop((0, 0, a, h))


def leading_integral(crop, text, decode):
    """Confirm an omitted integral from its rising stroke and a local reading."""
    if not text.startswith(r"\frac") or "=" not in text:
        return
    from ._display import components, connector

    # A tall curved stroke at the left of the first fraction can be lost when
    # a long line is reduced. Do not copy the local model's other symbols.
    mask = np.asarray(ImageOps.autocontrast(crop)) < 180
    h, w = mask.shape
    if w < 4*h:
        return
    for m in components(mask[:, :h]):
        if not (m.left <= .2*h and m.h >= .65*h and .25*m.h <= m.w <= m.h):
            continue

        def center(y):
            pixels = np.flatnonzero(mask[m.top+int(y*m.h), m.left:m.right])
            return pixels.mean()/m.w

        if not (center(.05) > .65 and center(.95) < .35
                and center(.25) > center(.5) > center(.75)):
            continue
        for a, b in bands(mask.any(0)):
            if a < m.right or b-a < 6:
                continue
            # The next symbol can extend under the equals sign.
            marks = [p for p in components(mask[:, a:b]) if p.w > .15*h]
            if connector(marks) != "=":
                continue
            local = decode(crop.crop((0, 0, a, h)))
            if local and local[1] >= .8:
                lhs = "".join(text.split("=", 1)[0].split())
                value = "".join(local[0].split())
                if (value.startswith(r"\int\frac") and len(value) == len(lhs)+4
                        and sum(x != y for x, y in zip(value[4:], lhs, strict=True)) <= 1):
                    return r"\int " + text, local[1]
            return


def recursive(image, decode, matrix_models, valid, structured):
    """Return a complete reading or fall back atomically to the unsplit prediction."""
    if not image.width or not image.height:
        return
    if image.width > 8192 or image.height > 2048:
        return decode(image)
    mask = np.asarray(ImageOps.autocontrast(image)) < 180
    if not mask.any() or mask.all():
        return
    budget = 10

    def local(crop):
        nonlocal budget
        if budget > 0:
            budget -= 1
            return decode(crop)

    grids = grid(mask)
    if grids:
        result = determinants(image, mask, grids, matrix_models, local)
        if result and valid(result[0]):
            return result
        return decode(image)

    def trusted(answer, threshold):
        return answer and answer[1] >= threshold and valid(answer[0]) and usable(answer)

    def visit(crop, depth, chain=False):
        original = crop
        split = windows(crop) if depth < 4 and budget >= 2 else None
        # A long chain can exceed the global token or pixel budget. Read its
        # children first so each gets the full resolution of the vision grid.
        wide = bool(split and (crop.width > 12*crop.height or (chain and split[2] == "=")))
        read = local if depth else decode
        # Short isolated display terms can also be read by the recursive
        # geometry + CTC reader, without another autoregressive pass.
        alternate = structured(crop) if chain and not wide else None
        if trusted(alternate, .99):
            return alternate
        answer = None if wide else read(crop)
        text, score = answer or ("", 0.)
        trimmed = clipped_edge(crop) if score < .95 else None
        if trimmed:
            crop = trimmed
            split = windows(crop) if depth < 4 else None
        missing = mismatch(split, text)
        if depth == 0 and score < .9 and (restored := leading_integral(crop, text, local)):
            return restored[0], min(restored[1], score)
        if not wide and score < .9:
            if not chain:
                alternate = structured(crop)
            if trusted(alternate, .97):
                alt = alternate[0]
                commands = (r"\frac", r"\sqrt", r"\sum", r"\int")
                # Require structural agreement. A tiny difference in the
                # apparent case of a letter is not enough to change it.
                if (not answer or (all(alt.count(c) == text.count(c) for c in commands)
                                   and alt.lower().replace(" ", "") != text.lower().replace(" ", ""))):
                    return alternate
        if split and (missing or wide or (score < .85 and crop.width >= 4*crop.height)):
            prefix, left, op, right, suffix = split
            first = visit(left, depth+1, chain or wide)
            if usable(first):
                second = visit(right, depth+1, chain or wide)
                if usable(second):
                    candidate = prefix + first[0] + op + second[0] + suffix
                    quality = min(first[1], second[1])
                    if (valid(candidate) and not mismatch(split, candidate)
                            and (missing or not answer or quality > score+.025)):
                        return candidate, quality
        if trimmed:
            retry = local(trimmed)
            if usable(retry) and (not answer or retry[1] > score):
                return retry
        return read(original) if wide else answer

    return visit(image, 0)
