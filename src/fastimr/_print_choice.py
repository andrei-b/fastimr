"""Choose a complete print reading when it improves on the sequence reader."""

import re

from . import _engine, _notation


# The existing sequence reader is especially reliable on a single base
# and index. Strong layout or independent alphabet evidence is needed to
# replace it. The ungated path also runs on crops with surrounding prose.
_STYLE = re.compile(r"\\math(?:bb|cal|frak)\{[a-zA-Z]\}")
_GREEK = re.compile(r"\\(?:" + "|".join(sorted(x[1:] for x in _notation.GREEK)) + r")(?![a-zA-Z])")
_RELATION = re.compile(r"[<>]|\\(?:[gl]eq|neq|equiv|in|notin|to|subset|supset|ll|gg|leftarrow|"
                       r"hook(?:left|right)arrow|Leftarrow|Leftrightarrow)(?![a-zA-Z])")
_DISTINCT = re.compile(r"\\(?:[lc]dots|to|longrightarrow|rightarrow|ast|simeq|bar|dot|overline|infty)"
                       r"(?![a-zA-Z])|\\\{.+\\\}")
_FUNCTION = re.compile(r"\\(?:" + "|".join(sorted(_notation.FUNCTIONS)) + r")(?![a-zA-Z])"
                       r"|\\operatorname\{(?:" + "|".join(sorted(_notation._OPERATOR_NAMES)) + r")\}")
_POSITION = re.compile(r"[_^]|[,;:!()+/=<>\[\]'-]|\\(?:[gl]eq|to|in|times)(?![a-zA-Z])")
_NUMBER_GROUP = re.compile(r"\(\d+(?:\^\{\d+\}\d*)*\)[.,;]?")
_SPACING = re.compile(r"\\(?:[,;! :]|quad\b|left\b|right\b)")
_TRAILING = ".,;:?"
_STACK = re.compile(r"(\^\{[^{}]+\})(_\{[^{}]+\})")
_LETTER_PAIR = re.compile(r"[_^]\{(?:[a-zA-Z]|\\[a-zA-Z]+(?![a-zA-Z])\s*){2}\}")


# Preserve commands that cannot be represented by the glyph grammar,
# including operators qualified by a category and stacked arrow labels.
_SPECIALIZED = re.compile(
    r"\\(?:[lr]times|[a-zA-Z]*arrow|stackrel|mathbb|otimes|wedge|vee|oplus|cap|cup)(?![a-zA-Z])"
    r"|[_^]\{\\math|_\{[a-zA-Z],[a-zA-Z]\}"
)
_SIMPLE_INDEX = re.compile(r"(?<=[a-z])[_^]\{([a-zA-Z]|\\[a-zA-Z]+)\}")


def _same_ink(text):
    """Compare possible scripts after a lowercase base or a Greek command."""
    text = text.replace(r"\rightarrow", r"\to")
    return _SIMPLE_INDEX.sub(r"\1", text).lower()


def _script_count(text):
    return text.count("_") + text.count("^")


def _breaks_layout(old, new):
    """Protect whole calls, repeated variables, and already resolved indices."""
    if "'" not in new:
        primes = old.count("'") + old.count(r"\prime")
        if primes > 1 or (primes and re.fullmatch(r"[a-zA-Z]\^\{[a-zA-Z]\}", new)):
            return True
    if old.count("(") > new.count("(") and re.search(r"[a-zA-Z]\([a-zA-Z0-9]\)", old):
        return True
    if ":" in new and ":" not in old and r"\colon" not in old and not re.search(r"\\(?:[a-zA-Z]*arrow|to)\b", new):
        if re.search(r"[a-zA-Z]:[a-zA-Z]", new):
            return True
    if (re.search(r"[a-z][A-Z]", old) and re.search(r"[a-z]\^\{[A-Z]\}", new)
            and _script_count(new) > _script_count(old)):
        return True
    if re.search(r"\d", old) and re.sub(r"\\bar\{[a-zA-Z]\}", "#", new) == re.sub(r"\d", "#", old):
        return True
    if new.startswith("(") and re.fullmatch(r"[a-zA-Z]\([a-zA-Z](?:,[a-zA-Z])?\)[,;.]*", old):
        return True
    if (re.fullmatch(r"\([^()]+\)[,;.]*", old) and "(" not in new
            and not _DISTINCT.search(new) and (re.search(r"[+=<>]", old) or _RELATION.search(old))):
        return True
    # Subscripts i and j, or the same base at different indices, can
    # look different due to ink damage. Retain the consistent reading.
    if new.count("_") >= 2 and old.count("_") == new.count("_"):
        for pattern in (r"_\{([ij])\}", r"([a-zA-Z])_"):
            if (re.sub(pattern, "_", old) == re.sub(pattern, "_", new)
                    and len(set(re.findall(pattern, old))) < len(set(re.findall(pattern, new)))):
                return True
    if re.search(r"[_^]\{\w+\}\(", old) and ",(" in new and not _script_count(new):
        return True
    # Touching letters in an index can resemble a single Greek glyph.
    return bool(re.search(r"[_^]\{[A-Za-z0-9]{2}\}", old) and re.search(r"[_^]\{\\[a-zA-Z]+\}", new))


def _script_choice(old, new, score, repeated, styled):
    """A single base with one index is the sequence reader's strongest case."""
    if r"^{\ast}" in new or r"^{\perp}" in new and score >= .94 or ("'" in new and score >= .97 and "^" not in new):
        return True
    if styled:
        suffix = new[styled.end():].rstrip(_TRAILING)
        previous = old[old.index("_" if "_" in old else "^"):].rstrip(_TRAILING)
        return score >= .885 and suffix == previous and (styled[0][-2].isupper() or suffix[2].isdigit())
    return score >= .96 and (repeated or "/" in new or "=" in new)


def _math_context(old, new, greek, styled):
    """A lowered letter after an ascender can be an ordinary word."""
    if greek >= 2 or re.search(r"[=(+]|\\partial", new):
        return True
    if styled and styled[0][-2].isupper() and _script_count(new):
        return True
    if greek and re.search(r"[_^]\{\d", new):
        return True
    return (bool(old) and bool(_engine.PAIR_TEXT.fullmatch(new.rstrip(_TRAILING)))
            and bool(_script_count(old) or new[-1] in _TRAILING))


def _weak_script(old, new, score, confidence):
    """Resolve a weak sequence hypothesis with a second view of the same ink."""
    if confidence >= .90 or score < .95:
        return False
    before = _engine.PAIR_TEXT.fullmatch(old.rstrip(_TRAILING))
    after = _engine.PAIR_TEXT.fullmatch(new.rstrip(_TRAILING))
    if not before or not after or before[0] == after[0]:
        return False
    if before[2] != after[2]:
        return (score >= .98 and confidence < .55 and before[1] == after[1]
                and before[3] == after[3])
    if before[1] == after[1]:
        if (score >= .96 and confidence < .70 and before[3] in _notation._DESCENDERS
                and after[3] in _notation._DESCENDERS and before[3].isalpha() and after[3].isalpha()):
            return True
        if after[3] in _notation.GREEK and confidence < .65:
            return True
        return score >= .985 and confidence < .85 and not before[3].startswith("\\")
    if before[3] == after[3] and score >= .985 and confidence < .80:
        return (before[1].lower() == after[1] and after[1].islower()
                or after[1] in _notation.GREEK and before[1].isalpha())
    return False


def _strong_print(old, new, score, confidence, alternatives):
    """Resolve competing interpretations with a verified print run."""
    if score < .94 or (old[-1] in _TRAILING and new[-1] not in _TRAILING):
        return False
    # A missing closing delimiter can make every enclosed glyph look
    # like an index on the opening bracket.
    if score >= .96 and confidence < .80:
        for left, right in _notation.OPEN.items():
            if (old.count(left) != old.count(right) and new.count(left) == new.count(right) > 0):
                return True
        if confidence < .55 and re.fullmatch(r"\\\{\d+\\\}[,.;]?", new):
            return True
    if _breaks_layout(old, new) or (_LETTER_PAIR.search(old) and not _LETTER_PAIR.search(new)):
        return False
    before = _engine.PAIR_TEXT.fullmatch(old.rstrip(_TRAILING))
    after = _engine.PAIR_TEXT.fullmatch(new.rstrip(_TRAILING))
    if before and after and before[2] == after[2] and (before[1] == after[1] or before[3] == after[3]):
        # A runner-up corroborates the complete pair even when the small
        # sequence model stopped before the terminal punctuation.
        if after[0] in ("".join(alt.split()).rstrip(_TRAILING) for alt in alternatives):
            return True
    if score < .97 or _STYLE.search(old):
        return False
    # A descender beside an ordinary factor can imitate a raised letter.
    # Require evidence beyond print confidence for just a shift in level.
    if _script_count(new) > _script_count(old) and _same_ink(old) == _same_ink(new):
        return False
    # Require additional structure when both readers are confident.
    return (confidence < .80 or (confidence < .92 and not before
            and (_script_count(new) > _script_count(old) or bool(_RELATION.search(new)))))


def accept(original, text, score, *, gated, alternatives=(), sequence=False,
           original_confidence=1.):
    """Decide on a complete alternate reading, never splice two predictions."""
    old = "".join(_SPACING.sub("", original).split())
    new = "".join(text.split())
    function = _FUNCTION.search(text)
    if not new or new.startswith((r"\cdots", r"\ldots")):
        return False
    if score < .80 and not (score >= .74 and gated and not old and function
                            and ("=" in new or _RELATION.search(text))):
        return False
    if _STACK.sub(r"\2\1", old) == _STACK.sub(r"\2\1", new):
        return False
    if r"\sqrt" in new or r"\frac{" in new:
        # A confirmed rule with its arguments cannot be represented by
        # the flat sequence vocabulary. Preserve existing 2D results.
        return (score >= .90 and (gated or sequence or not old or "=" in new)
                and not (r"\sqrt" in old or r"\frac" in old or _SPECIALIZED.search(original)))

    count = _script_count(new)
    repeated = count >= 2 or new.count("=") >= 2
    distinctive = _DISTINCT.search(text)
    relation = _RELATION.search(text)
    greek = len(_GREEK.findall(text))
    numbered = _NUMBER_GROUP.fullmatch(new)
    verified = gated or sequence
    is_list = "," in new.rstrip(_TRAILING)
    styled = _STYLE.match(new)
    rich = (repeated or distinctive or relation or numbered or is_list or function
            or count and "=" in new
            or count and greek >= 2 and "(" in new and "+" in new
            or re.search(r"['!?;/:\[\]|]|[_^]\{\w[+-]\w\}", new))
    if verified and old:
        # A worn i or j can look like a digit. Protect resolved indices
        # even when another factor already has a numeric script.
        dotted = r"[_^]\{[ij]\}"
        index = r"([_^])\{[ij\d]\}"
        if (original_confidence >= .70 and re.search(dotted, old)
                and re.sub(index, r"\1#", old.rstrip(_TRAILING)) == re.sub(index, r"\1#", new.rstrip(_TRAILING))
                and len(re.findall(dotted, old)) > len(re.findall(dotted, new))):
            return False
        # Preserve a well-resolved operator and avoid reading a detached
        # dot or a scratch between factors as a new factorial.
        if r"\star" in old and old.rstrip(_TRAILING).replace(r"\star", r"\ast") == new.rstrip(_TRAILING):
            return False
        if original_confidence >= .80 and "!" in new[:-1] and new.replace("!", "") == old:
            return False
        if new[-1] in ".,;" and new[:-1] == old and not _SPECIALIZED.search(original):
            if score >= .86 and _engine.PAIR_TEXT.fullmatch(old):
                return True
            if score >= .91 and "=" in old and re.search(r"_\{[a-zA-Z0-9]\}$", old):
                return True
        # A tiny stop or prime can be decoded as part of an index.
        # Require the segmented letter and all other marks to agree.
        if original_confidence < .75:
            if (score >= .90 and new[-1] in ".,;" and old == new[:-1]+"_{"+new[-1]+"}"):
                return True
            if (score >= .85 and re.fullmatch(r"[a-zA-Z]'\^\{[a-zA-Z]\}", new)
                    and re.sub(r"\^\{[til]", "'^{", old) == new):
                return True
        # A slash may be misread as a second script on a figure.
        if (re.fullmatch(r"\d/[a-zA-Z][.,;]?", new)
                and re.fullmatch(r"\d(?:[_^]\{[a-zA-Z]\}){2}", old)):
            return (original_confidence < .75 and score >= .94
                    and old[0] == new[0] and "_{"+new[2]+"}" in old)
    if not rich and score < (.88 if styled else .92) and not (
            gated and greek and count and alternatives and score >= .89):
        return False
    if not gated:
        if not repeated and score < .89:
            return False
        if not rich and not _math_context(old, new, greek, styled):
            return False
    if not old:
        return True
    if verified and not _SPECIALIZED.search(original):
        # A small comma can disappear between two similar arguments.
        # Require the same pair of letters within the same parentheses.
        if (score >= .93 and original_confidence < .92 and re.fullmatch(r"\(([a-zA-Z]),\1\)", new)
                and new.replace(",", "").lower() == old.lower()):
            return True
        # A sequence can end at an operator even though there is a
        # distinct, confidently read operand at the right of the crop.
        if (score >= .97 and len(old) >= 2 and old[-1] in "=<>+" and new.startswith(old)
                and re.fullmatch(r"(?:[a-zA-Z]|\d+|\\[a-zA-Z]+)[.,;]?", new[len(old):])):
            return True
        # Two touching letters can look like the loops of infinity.
        # Do not replace a resolved Greek product by one merged glyph.
        if (original_confidence >= .80 and r"\infty" in new and r"\infty" not in old
                and len(_GREEK.findall(original)) >= 2 and greek < len(_GREEK.findall(original))):
            return False
        # Vertical bars around a whole operand are easily decoded as l.
        # Require a closed pair and evidence of the strokes or a broken
        # delimiter in the original sequence.
        if (score >= .84 and new.startswith(("|", r"\|")) and new.count("|") >= 2
                and "|" not in old and ("l" in old or old.count("(") != old.count(")"))):
            return True
        if (_weak_script(old, new, score, original_confidence)
                or _strong_print(old, new, score, original_confidence, alternatives)):
            return True
        # A minus sign and digit on the same raised baseline can be
        # flattened to ordinary subtraction by the sequence decoder.
        if (score >= .98 and re.search(r"\^\{-(?:\d+|[a-z])\}", new)
                and re.sub(r"\^\{(-(?:\d+|[a-z]))\}", r"\1", new) == old):
            return True
    if verified and score >= .95:
        # A terminal stop occupies far less ink than an index. Require
        # the same base and a high-confidence, fully segmented reading.
        pair = _engine.PAIR_TEXT.fullmatch(old)
        if pair and new[-1] in ".,;" and new[:-1] == pair[1]:
            return True
        if r"\varphi" in new and new.replace(r"\varphi", r"\phi") == old:
            return True
        if score >= .98:
            # At the edge of a short span the sequence reader sometimes
            # returns just the indexed factor of a product. Keep that
            # entire factor and its punctuation when restoring a neighbour.
            stem = old.rstrip(_TRAILING)
            if _engine.PAIR_TEXT.fullmatch(stem):
                if (new[1:] == old and new[0].isalnum()
                        or new[:-1] == old and new[-1].isalpha() and old == stem):
                    return True
            # An independently repeated variable resolves a case ambiguity.
            if ("=" in new and old.lower() == new.lower() and new != old
                    and any(new.count(letter) >= 2 and old.count(letter) < new.count(letter)
                            for letter in new if letter.isalpha())):
                return True
            # A large derivative followed by a baseline variable, or
            # a coefficient followed by a full-sized letter.
            if (re.fullmatch(r"[a-z]\^\{\d\}_\{[a-z]\}", old)
                    and new == old[:-4]+old[-2]):
                return True
            if pair and pair[1].isdigit() and re.fullmatch(r"\d[A-Za-z]", new) and new[0] == pair[1]:
                return True
            if function and ("=" in new or relation) and not _SPECIALIZED.search(original):
                return True
            if (re.search(r"[_^]\{\d{2,3}\}", new)
                    and re.sub(r"([_^]\{\d)\d{1,2}\}", r"\1}", new) == old):
                return True
            if re.sub(r"_\{([a-z])[a-z]\}", r"_{\1}", new) == old and "(" in new:
                return True
            if gated and alternatives and new in ("".join(alt.split()) for alt in alternatives):
                if "=" in new and _STYLE.search(old) and _STYLE.sub(lambda m: m[0][-2], old).lower() == new.lower():
                    return True
    if _same_ink(old) == _same_ink(new) and not re.search(r"\)d[a-z]", new):
        return False
    if verified and _SPECIALIZED.search(original):
        return False
    if verified and old.count("\\") >= 2 and (r"\star" in old or old.count("'") > new.count("'")):
        return False
    if new.rstrip(_TRAILING) == old.rstrip(_TRAILING):
        if verified and old[-1] in _TRAILING and old.count("\\") >= 2:
            return False
        return new[-1] in _TRAILING and score >= .93
    if verified and old.count("\\") >= 2 and not (_STYLE.search(new) or distinctive):
        if (greek <= len(_GREEK.findall(original)) and not re.search(r"\([,_^]|[+=][_^]", old)):
            return False
    if (_LETTER_PAIR.search(original) and not count) or _breaks_layout(old, new):
        return False

    # A sequence alternative that independently agrees with the print
    # reader can settle a case or alphabet ambiguity. Preserve the role.
    old_pair = _engine.PAIR_TEXT.fullmatch(old.rstrip(_TRAILING))
    new_pair = _engine.PAIR_TEXT.fullmatch(new.rstrip(_TRAILING))
    if verified and new_pair and old_pair and new_pair.groups()[:2] == old_pair.groups()[:2]:
        if new_pair[3] == r"\nu" and old_pair[3] == "v" and score >= .95:
            return True
        if (new_pair[3] in _notation.GREEK and score >= .89 and gated
                and new in ("".join(alt.split()) for alt in alternatives)):
            return True
    if gated and alternatives and score >= .985 and new_pair:
        suffix = re.search(r"[_^]\{[^{}]+\}$", old)
        if suffix and new.endswith(suffix[0]) and new in ("".join(alt.split()) for alt in alternatives):
            return True
    if numbered and score >= .94:
        return True
    if re.fullmatch(r"\|[A-Za-z]\|[,.;]?", new) and old.isalpha() and score >= .90:
        return True
    if r"\prime" in old and "'" in new and (r"\to" in old or "=" in old) and not repeated:
        return False
    if r"\in" in new and "_" in old and "_" not in new:
        return False
    if relation and greek >= 2 and _GREEK.sub("@", old) == _GREEK.sub("@", new):
        return False

    # Strong visual evidence can restore a distinct alphabet or a
    # complete relation. Never infer a Greek letter from a lone argument.
    if score >= .98:
        if old_pair and new_pair and new_pair[1] in _notation.GREEK and old_pair[1] not in _notation.GREEK:
            return old_pair[1] == new_pair[1][1] and old_pair.groups()[1:] == new_pair.groups()[1:]
        if (greek > len(_GREEK.findall(original)) and (greek >= 2 or relation or is_list or count)
                and not _STYLE.match(old)):
            return True
        if is_list and new.count(",") >= 2:
            return True
        if relation and old.lower() != new.lower() and not _STYLE.search(new):
            return True
        if re.search(r"\\mathfrak\{[A-Z]\}[_^]\{\d+\}", new):
            return True
        if re.search(r"\)d[a-z]", new) and "_{" in old:
            return True
        if new.startswith(old) and re.fullmatch(r"[a-zA-Z]_\{\\[a-zA-Z]+\}[a-zA-Z]", new):
            return True
        if re.match(r"\\mathrm\{[A-Za-z]+\}\(", new) and "(" in old and new[new.index("("):] == old[old.index("("):]:
            return True

    if not rich and re.search(r"\\(?:mathbf|boldsymbol|mathbb|mathscr|mathit)\{", old):
        return False
    if old_pair:
        return _script_choice(old, new, score, repeated, styled)
    if score >= .98 and r"\mathcal" in old and not _STYLE.search(new) and "_" in new:
        return True
    if _STYLE.search(old) and _STYLE.search(new) and (not rich or is_list):
        return score >= .98 and (r"\mathfrak" in new and r"\mathfrak" not in old or new.count("^") > 1)
    if not rich and score >= .98 and (_STYLE.search(new) or r"\partial" in new or r"\mathrm" in old):
        return not _STYLE.search(new) or count > 0
    if count < _script_count(old) and not rich and r"\infty" not in old:
        return False
    if distinctive or re.search(r"\([,)_^]|[=+][_^]", old):
        return True
    if repeated and (score >= .93 or new.count("=") >= 2 or (count >= 3 and score >= .90)):
        return True
    if new.count("'") > old.count("'") and r"\prime" not in old and score >= .93:
        return True
    if "=" in new and ((r"\infty" in old and "(" in new) or (new.endswith("?") and score >= .95)):
        return True
    return (_POSITION.findall(old) != _POSITION.findall(new)
            and score >= .95 and (bool(rich) or any(c in new for c in "=+(") or len(old) <= 2))
