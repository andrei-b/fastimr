"""Rank complete CTC hypotheses from independent samplings of the same ink."""
from collections import Counter
import json
from math import log

import numpy as np

from . import _line


def describe(logits, *, fragment):
    ids, peaks = _line.collapse(logits)
    answer = _line.validate(ids, peaks, fragment=fragment)
    if not answer:
        return None
    text, score = answer
    return text, score, min(peaks), len(ids), sum(p < .9 for p in peaks)


def candidates(reader, crops, adapted=None):
    """The first view always reproduces the original decoder."""
    fragment = adapted is not None
    original = reader.read([c.pixels for c in crops], fragment=fragment, decoder=describe)
    results = [[item] for item in original]
    retry = [i for i, t in enumerate(original) if not t or t[1] < .9998]
    if not retry:
        return results
    for height in ((26, 24, 28, 22) if fragment else (26, 24, 22, 20)):
        views = []
        indices = []
        for i in retry:
            pixels = crops[i].pixels if fragment and height == 26 else _line.prepare(crops[i].ink, height)
            results[i].append(None)
            if pixels is not None:
                views.append(pixels)
                indices.append(i)
        answers = (adapted or reader).read(views, fragment=fragment, decoder=describe)
        for i, item in zip(indices, answers, strict=True):
            results[i][-1] = item
    return results


def features(group):
    votes = Counter(item[0] for item in group if item)
    if not votes:
        return []
    max_length = max(item[3] for item in group if item)
    result = []
    for i, item in enumerate(group):
        if not item:
            continue
        text, score, weakest, length, uncertain = item
        count = votes[text]
        support = [other[1] for other in group if other and other[0] == text]
        original = bool(group[0] and group[0][0] == text)
        # Compare emission evidence, view agreement and possible token loss.
        values = [score, log(max(1e-6, 1-score)), weakest, uncertain, uncertain/length,
                  count, count > 1, max(support), sum(support)/count, original,
                  max_length-length, (max_length-length)/max_length, i, i == 0, i == 1]
        result.append((text, max(support), values))
    return result


class Selector:
    def __init__(self, path):
        self.weights = np.asarray(json.loads(path.read_text()), dtype=np.float64)

    def choose(self, group, *, fragment=False):
        rows = features(group)
        if not rows:
            return None
        best = max(rows, key=lambda row: self.weights @ row[2])
        if fragment and not group[0]:
            # The display combiner requires every part. A lone alternate
            # view can turn a speck or unsupported symbol into a letter.
            support = sum(1 for t in group if t and t[0] == best[0])
            if support < 3:
                return None
        return best[0], best[1]
