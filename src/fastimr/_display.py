"""Segment a nested expression or a bracketed matrix into horizontal CTC fragments."""
from dataclasses import dataclass, field
import re

import numpy as np
from PIL import Image, ImageOps

from . import _line, _selector, _special


@dataclass
class Layout:
    tokens: list[str | _line.Crop]
    is_matrix: bool
    gray: np.ndarray | None = field(default=None, repr=False, compare=False)
    equalities: int = 0
    evaluation: bool = False
    inequalities: tuple[str, ...] = ()


@dataclass(eq=False)
class Mark:
    left: int
    top: int
    right: int
    bottom: int
    runs: list

    @property
    def w(self):
        return self.right - self.left

    @property
    def h(self):
        return self.bottom - self.top


def components(mask):
    """Join overlapping ink runs on adjacent rows (8-connectivity)."""
    edges = np.diff(mask, axis=1, prepend=False, append=False)
    if np.count_nonzero(edges) > 40000:  # Skip noisy or page-sized inputs.
        return []
    rows, xs = np.nonzero(edges)
    runs = list(zip(xs[::2].tolist(), xs[1::2].tolist(), rows[::2].tolist()))
    parent = list(range(len(runs)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    start = 0
    for i, (left, right, y) in enumerate(runs):
        while start < i:
            a, b, row = runs[start]
            if row == y or (row == y-1 and b >= left):
                break
            start += 1
        for j in range(start, i):
            a, _, row = runs[j]
            if row == y or a > right:
                break
            parent[root(j)] = i

    groups = {}
    for i, run in enumerate(runs):
        groups.setdefault(root(i), []).append(run)
    marks = []
    for group in groups.values():
        left, right, rows = zip(*group)
        marks.append(Mark(min(left), rows[0], max(right), rows[-1]+1, group))
    return marks


def symbol(m):
    """Distinguish large operators by their normalized stroke positions."""
    if m.h < 14:
        return None
    top = mid = bottom = 0
    for a, b, y in m.runs:
        t = (y - m.top) / m.h
        width = (b - a) / m.w
        if t < .10:
            top = max(top, width)
        elif t > .86:
            bottom = max(bottom, width)
        elif .44 < t < .56:
            mid = max(mid, width)
    if .75 < m.w / m.h < 1.2 and min(top, bottom) > .78 and mid < .32:
        # Follow the upper diagonal to exclude Z and open curves.
        # A heavy serif at the right edge can extend into the same rows.
        diagonal = [((a+b)/2-m.left)/m.w for a, b, y in m.runs
                    if .27 < (y-m.top)/m.h < .38 and a < m.left + .8*m.w]
        if diagonal and all(.14 < x < .53 for x in diagonal):
            return "sum"
    if .27 < m.w / m.h < .49 and mid < .32:
        # An integral has a rising stem and curls on opposite ends.
        if all(b-a < .42*m.w and abs(((a+b)/2-m.left)/m.w - (.81 - .62*(y-m.top)/m.h)) < .23
               for a, b, y in m.runs):
            return "int"
    if top > .24 and bottom < .25 and m.w > .46*m.h:
        # The overbar starts to the right of the hook, at the top of the sign.
        if any(y <= m.top + .08*m.h and a > m.left + .24*m.h
               and b >= m.right - 1 and b-a >= .24*m.w for a, b, y in m.runs):
            return "sqrt"
    return None


def structures(marks):
    """Claim the widest enclosing structure before inspecting its arguments."""
    free = set(marks)
    groups = []
    for m in sorted(marks, key=lambda mark: (-mark.w, -mark.h, mark.left)):
        if m not in free:
            continue
        kind = symbol(m)
        if kind == "sqrt":
            args = [[c for c in free if c.left > m.left and c.right <= m.right + 1
                     and c.top > m.top and c.bottom <= m.bottom + max(1, .05*m.h)]]
            if not args[0]:
                continue
        elif kind == "sum":
            near = [c for c in free if m.left - .3*m.w < (c.left+c.right)/2 < m.right + .3*m.w]
            lower = [c for c in near if c.top >= m.bottom]
            upper = [c for c in near if c.bottom <= m.top]
            args = [lower, upper]
        elif kind == "int":
            # Low-resolution antialiasing can detach the lower curl by one
            # column. Keep this tiny mark out of the preceding text.
            tips = [c for c in free if 0 <= m.left-c.right <= 1
                    and max(c.w, c.h) <= .1*m.h and abs(c.bottom-m.bottom) <= 1]
            free.difference_update(tips)
            near = [c for c in free if m.left + .46*m.w < c.left < m.right + .41*m.w]
            lower = [c for c in near if c.top > m.top + .67*m.h]
            upper = [c for c in near if c.bottom < m.top + .33*m.h]
            args = [lower, upper]
        elif m.w >= max(7, 5*m.h) or (m.h == 2 and m.w >= 7):
            # A one-pixel fraction rule can straddle two raster rows. The
            # numerator and denominator below still have to fit the bar.
            column = [c for c in free if c is not m and m.left-1 <= c.left and c.right <= m.right+1]
            above = [c for c in column if c.bottom < m.top]
            below = [c for c in column if c.top > m.bottom]
            if not above or not below or len(above)+len(below) != len(column):
                continue
            kind, args = "frac", [above, below]
        else:
            continue
        groups.append((m.left, kind, args))
        free.difference_update([m], *args)

    if not groups:
        return []
    parts = []
    for x, kind, args in sorted(groups, key=lambda item: item[0]):
        prefix = [c for c in free if c.left < x]
        if prefix:
            parts.append(("text", [prefix]))
            free.difference_update(prefix)
        parts.append((kind, args))
    if free:
        parts.append(("text", [list(free)]))
    return parts


def fragment(gray, marks):
    left = min(m.left for m in marks)
    right = max(m.right for m in marks)
    top = min(m.top for m in marks)
    bottom = max(m.bottom for m in marks)
    # Keep antialiased edges while masking strokes from adjacent symbols.
    ink = gray[top:bottom, left:right].copy()
    selected = np.zeros(ink.shape, dtype=bool)
    for m in marks:
        for a, b, y in m.runs:
            selected[y-top, a-left:b-left] = True
    ink[(ink < 190) & ~selected] = 255
    return _line.Crop.make(Image.fromarray(ink))


def connector(marks):
    """Handle a lone binary operator between adjacent structures."""
    if len(marks) == 2:
        a, b = marks
        if min(a.w, b.w) >= 5*max(a.h, b.h) and abs(a.left-b.left)+abs(a.right-b.right) <= 3:
            return "="
    if len(marks) == 1:
        m, = marks
        if m.w >= 6*m.h:
            return "-"
        if .8 < m.w/m.h < 1.2 and any(b-a == m.w and abs(y-m.top-.5*m.h) < .15*m.h
                                     for a, b, y in m.runs):
            # A circled plus also has a full horizontal stroke. Its outer
            # arcs must remain in the image for the symbol classifier.
            if any((a < m.left+.22*m.w or b > m.right-.22*m.w)
                   and abs(y-m.top-.5*m.h) > .22*m.h for a, b, y in m.runs):
                return None
            return "+"
    return None


def delimiter(mark, height):
    """Identify a tall opening or closing round or square delimiter."""
    if mark.h < .90*height or mark.w > .31*height or mark.w < 3:
        return None
    middle = [a+b for a, b, y in mark.runs if abs(y-mark.top-.5*mark.h) < .1*mark.h]
    opening = sum(middle) / len(middle) < mark.left + mark.right
    ends = [(a, b) for a, b, y in mark.runs if y <= mark.top+2 or y >= mark.bottom-3]
    if max(b-a for a, b in ends) > .72*mark.w:
        return opening, "bmatrix"
    # The tips of a parenthesis point toward the matrix entries.
    if all(((a+b) > mark.left + mark.right) == opening for a, b in ends):
        return opening, "pmatrix"
    return None


def bands(marks, gap, axis):
    """Group overlapping projections, bridging short gaps within cells."""
    start, end = axis
    groups = []
    edge = None
    for m in sorted(marks, key=start):
        if edge is None or start(m)-edge > gap:
            groups.append([])
            edge = end(m)
        groups[-1].append(m)
        edge = max(edge, end(m))
    return groups


def matrix(marks, height):
    """Find a bracketed rectangular grid, optionally with a left or right side."""
    sides = [(m, side) for m in marks if (side := delimiter(m, height))]
    if len(sides) != 2:
        return None
    (left, (opening, kind)), (right, other) = sorted(sides, key=lambda pair: pair[0].left)
    if not opening or other != (False, kind):
        return None
    cells = [m for m in marks if left.left < m.left < right.left]
    if not cells:
        return []
    rows = bands(cells, .24*max(m.h for m in cells), (lambda m: m.top, lambda m: m.bottom))
    if not 2 <= len(rows) <= 6:
        return []
    pitch = height / len(rows)
    columns = bands(cells, .46*pitch, (lambda m: m.left, lambda m: m.right))
    if len(columns) > 6:
        return []
    before = [m for m in marks if m.left < left.left]
    after = [m for m in marks if m.left > right.left]
    tokens = [before] if before else []
    tokens.append(r"\begin{" + kind + "}")
    for i, row in enumerate(rows):
        if i:
            tokens.append(r"\\")
        for j, column in enumerate(columns):
            cell = [m for m in row if m in column]
            if not cell:
                return []
            if j:
                tokens.append("&")
            tokens.append(cell)
    tokens.append(r"\end{" + kind + "}")
    if after:
        tokens.append(after)
    return tokens


def expression(gray, marks, depth=0):
    """Return LaTeX tokens interleaved with image fragments in reading order."""
    parts = structures(marks)
    if not parts:
        return [fragment(gray, marks)] if depth else None
    if depth >= 4:
        return None
    tokens = []
    for kind, args in parts:
        if kind == "text":
            tokens.append(connector(args[0]) or fragment(gray, args[0]))
            continue
        tokens.append("\\" + kind)
        for i, children in enumerate(args):
            if not children:
                continue
            if kind in ("int", "sum"):
                tokens.append("_^"[i])
            inner = expression(gray, children, depth+1)
            if inner is None:
                return None
            tokens.extend(["{", *inner, "}"])
        if kind in ("int", "sum"):
            tokens.append(" ")
    return tokens


def prepare(image, *, equation_rows=False):
    gray = ImageOps.autocontrast(image.convert("L"))
    box = gray.point(lambda v: 255 if v < 190 else 0).getbbox()
    if not box:
        return None
    gray = np.asarray(gray.crop(box))
    h, w = gray.shape
    if h < 14 or h > 1024 or w > 8192 or w > 128*h:
        return None
    marks = components(gray < 190)
    if not marks or len(marks) > 400:
        return None
    # A full stop can lie under the very end of a radical's overbar.
    # Inspect components here so the overbar itself remains intact.
    last = max(marks, key=lambda mark: mark.left)
    if (w >= 2*h and last.w <= .18*h and last.h <= .32*h and last.top >= .65*h
            and any(symbol(m) == "sqrt" for m in marks)
            and all(m is last or m.right < last.left or
                    (symbol(m) == "sqrt" and m.right <= last.left + 1) for m in marks)):
        marks.remove(last)
    grid = matrix(marks, h)
    if grid is None:
        tokens = expression(gray, marks)
    else:
        tokens = [part if isinstance(part, str) else fragment(gray, part) for part in grid]
    if not tokens or any(t is None for t in tokens):
        # A broken rule or an offset limit need not have an ordinary
        # sequence of line fragments. Keep only plausible 2D layouts.
        from . import _print_fields
        if not _print_fields.stacked(marks):
            # Only a caller that has located isolated equation rows can
            # request these. Never flatten a detected two-dimensional field.
            if equation_rows:
                count, evaluation = _print_fields.equation_axes(marks, h, w)
                if count:
                    return Layout([], is_matrix=False, gray=gray, equalities=count, evaluation=evaluation)
                if signs := _print_fields.inequalities(marks, h, w):
                    return Layout([], is_matrix=False, gray=gray, inequalities=signs)
            return None
        grid = None
        tokens = []
    return Layout(tokens, is_matrix=grid is not None, gray=gray)


def assemble(layout, readings):
    """Consume every prediction, even when one invalidates the whole display."""
    words = [token if isinstance(token, str) else next(readings) for token in layout]
    if None in words:
        return None
    relations = ("=", "<", ">", r"\leq", r"\geq", r"\neq", r"\times")
    incomplete = relations + ("+", "-", " ")
    text, scores = [], []
    for i, word in enumerate(words):
        if isinstance(word, str):
            text.append(word)
        else:
            value, score = word
            # Operators may join a fragment to another structure, but cannot
            # start or end the entire argument of a fraction or matrix cell.
            if text and (text[-1] in ("{", "&", r"\\") or text[-1].startswith(r"\begin")):
                if value.startswith(relations):
                    return None
            if i+1 < len(words) and isinstance(words[i+1], str):
                following = words[i+1]
                if following in ("}", "&", r"\\") or following.startswith(r"\end"):
                    if value.endswith(incomplete):
                        return None
            text.append(value)
            scores.append(score)
    latex = "".join(text)
    if not scores or latex.startswith(relations) or latex.endswith(incomplete):
        return None
    return latex, min(scores)


def _prefer_print(current, latex, score, votes):
    """Resolve disagreements between a CTC field and the segmented type."""
    original, confidence = current
    if votes < 2 or score < .94 or original == latex:
        return False
    # A sequence trained on fragments often folds capitals to lowercase.
    # The print reader sees each letter at its own aspect ratio. Preserve
    # the complete structure, commands, indices and ambiguous round O's.
    if len(original) == len(latex):
        diff = [(a, b) for a, b in zip(original, latex, strict=True) if a != b]
        if (len(diff) <= 3 and all(b.isupper() and b != "O" and (a.upper() == b or (a, b) == ("0", "Q"))
                                   for a, b in diff)
                and re.findall(r"\\[a-zA-Z]+", original) == re.findall(r"\\[a-zA-Z]+", latex)):
            return True
    if votes < 3 or score < max(.97, confidence+.01):
        return False
    # The horizontal vocabulary misses primes and accents. Require
    # agreement on the stacked fields and relations. An accent must
    # have a clear margin over the original or recur in several places.
    derivative = latex.count("'") > original.count("'") and r"\prime" not in original
    bars = latex.count(r"\bar{")
    accented = (bars and r"\bar" not in original and r"\overline" not in original
                and score >= confidence+(.05 if bars >= 2 else .12))
    structure = r"\\(?:frac|sqrt|sum|lim|int)\b|[=<>]"
    if (derivative or accented) and re.findall(structure, original) == re.findall(structure, latex):
        return True
    # A damaged index can open at its top or bottom. Check a recurring
    # digit on another base without changing the level or any other ink.
    if score >= .99 and len(original) == len(latex):
        for digit in re.finditer(r"_\{\d\}", latex):
            i = digit.start()+2
            if (latex.count(digit[0]) >= 2 and original[i].isalpha()
                    and original[:i]+latex[i]+original[i+1:] == latex):
                return True
    return False


def _confirm_fields(latex, tokens, entries):
    """Use reliable CTC fields even when a different field failed.

    Walk both layouts in lockstep. Only allow a single visually ambiguous
    glyph in an otherwise identical field. A different structure, e.g.
    a fraction raised to script level, invalidates the entire alignment.
    """
    offset = 0
    parts = []
    readings = iter(entries)
    for i, token in enumerate(tokens):
        if isinstance(token, str):
            if not latex.startswith(token, offset):
                return latex
            parts.append(token)
            offset += len(token)
            continue
        end = len(latex)
        if i+1 < len(tokens):
            delimiter = tokens[i+1]
            if not isinstance(delimiter, str):
                return latex
            end = latex.find(delimiter, offset)
            # A limit or numerator may contain its own script braces.
            if delimiter == "}":
                while end >= 0 and latex.count("{", offset, end) > latex.count("}", offset, end):
                    end = latex.find("}", end+1)
            if end <= offset:
                return latex
        value = latex[offset:end]
        candidate, retry = next(readings)
        if candidate and not retry and candidate[1] >= .90 and len(candidate[0]) == len(value):
            diff = [(a, b) for a, b in zip(value, candidate[0], strict=True) if a != b]
            if len(diff) == 1 and diff[0] in (("o", "0"), ("I", "1"), ("w", "W")):
                value = candidate[0]
        parts.append(value)
        offset = end
    return "".join(parts) if offset == len(latex) else latex


class DisplayReader:
    def __init__(self, path):
        self.model = _line.LineReader(path)
        self.special = _special.SpecialReader(path.parent)
        self.adapted_path = path.with_name("adapted.onnx")
        self.adapted = None
        self.selector = _selector.Selector(path.with_name("display-selector.json"))
        self.cells_path = path.with_name("cells.onnx")
        self.cells = None
        self.printed = None

    def _scan(self, layout, entries, current, book):
        from . import _print, _print_layout
        if self.printed is None:
            self.printed = _print.PrintReader()
        if layout.equalities or layout.inequalities:
            return self._equation(layout, book)
        parser = _print_layout.Parser(layout.gray, self.printed, book=book)
        recovered = parser.recognize(allow_continuation=True)
        if recovered:
            latex, score, votes = recovered
            # A horizontal decoder has no way to place a stacked
            # exponent. Otherwise preserve accepted fragment readings.
            raised = latex.count(r"\frac{") > 0 and any(
                pattern in latex for pattern in (r"^{\frac{", r"^{-\frac{", r"^{+\frac{"))
            if score >= (.80 if votes >= 2 else .92) and (
                    not current or raised and score >= .92 or _prefer_print(current, latex, score, votes)):
                if not layout.is_matrix:
                    latex = _confirm_fields(latex, layout.tokens, entries)
                return latex, float(score)
        return current

    def _equation(self, layout, book):
        """Check the complete printed row against the physical relations."""
        # A strip of paper on both sides makes a terminal prime or dot
        # distinct from an edge clipped by the page segmenter.
        image = ImageOps.expand(Image.fromarray(layout.gray), 2, 255)
        reading = self.printed.read(image)
        if book is not None:
            local = self.printed.read(image, book)
            # Use a book's baseline measurements for ambiguous indices.
            # Keep strongly supported letter case in the original print.
            if local and (not reading or local[1] >= reading[1]-.02 and
                          not (reading[1] >= .95 and reading[0].lower() == local[0].lower())):
                reading = local
        if not reading:
            return None
        latex, score = reading
        if (score < .91 or latex.count("=") != layout.equalities
                or layout.inequalities and tuple(re.findall(r"[<>]|\\[lg]eq(?![A-Za-z])", latex)) != layout.inequalities
                or layout.evaluation and "|_{" not in latex
                or any(c in latex for c in (r"\lim", r"\sum", r"\int", r"\frac", r"\sqrt"))):
            return None
        return latex, float(score)

    def read_fragments(self, crops, matrix):
        if matrix:
            return [(item, False) for item in self.cells.read([c.pixels for c in crops], fragment=True)]
        if self.adapted is None:
            self.adapted = _line.LineReader(self.adapted_path)
        groups = _selector.candidates(self.model, crops, self.adapted)
        return [(self.selector.choose(group, fragment=True), group[0] is None) for group in groups]

    def _connectors(self, tokens, entries):
        # Only a complete gap between two structures is a free-standing
        # operator. Never reinterpret a limit, radicand or matrix cell.
        positions, images, operands = [], [], []
        j = 0
        for i, t in enumerate(tokens):
            if isinstance(t, str):
                continue
            if (0 < i < len(tokens)-1 and tokens[i-1] == "}"
                    and tokens[i+1] in (r"\frac", r"\sqrt", r"\sum", r"\int")
                    and min(t.ink.size) >= 5):
                positions.append(j)
                images.append(255 - np.asarray(t.ink))
            else:
                operands.append((j, t.ink))
            j += 1
        confirmed = False
        for k, (char, score) in zip(positions, self.special.operators(images), strict=True):
            if score >= .92 and (char in _special.BINARY or char in _special.RELATION):
                entries[k] = ((_special.tex(char), score), False)
                confirmed = True
        if confirmed:
            refined = self.special.refine([im for _, im in operands], [entries[k][0] for k, _ in operands])
            for (k, _), answer in zip(operands, refined, strict=True):
                if answer != entries[k][0]:
                    entries[k] = answer, False
            if any(not entry or entry[1] < .9999 for entry, _ in entries):
                self.special.formula.display(tokens, entries, positions)

    def read(self, layouts, *, book=None):
        # A matrix can have dozens of fragments. Keep batches bounded, and
        # only load the cell model when a grid has actually been detected.
        results = [None] * len(layouts)
        matrices, displays = [], []
        for i, layout in enumerate(layouts):
            if layout.is_matrix:
                matrices.append(i)
            else:
                displays.append(i)
        if matrices and self.cells is None:
            self.cells = _line.LineReader(self.cells_path)
        for indices, matrix in ((matrices, True), (displays, False)):
            images = [t for i in indices for t in layouts[i].tokens if not isinstance(t, str)]
            readings = (item for start in range(0, len(images), 64)
                        for item in self.read_fragments(images[start:start+64], matrix))
            for i in indices:
                tokens = layouts[i].tokens
                entries = [next(readings) for t in tokens if not isinstance(t, str)]
                if not matrix:
                    self._connectors(tokens, entries)
                result = assemble(tokens, iter(value for value, _ in entries))
                # When a rejected fragment is recovered, require confidence
                # across the entire layout before displacing a fallback OCR.
                if result and result[1] < .95 and any(retry for _, retry in entries):
                    result = None
                layout = layouts[i]
                if layout.gray is not None and (not result or not matrix and (
                        result[1] < .9999 or r"\frac{" in result[0] and "^{" not in result[0])):
                    result = self._scan(layout, entries, result, book)
                results[i] = result
        return results
