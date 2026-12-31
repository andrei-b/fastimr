"""Extract individual annotated operators from registered GTDB scans."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from scan_chains import Piece, extract

CODES = {
    "1881": "∞", "1882": "∂", "1887": "ℓ", "188C": "∅",
    "1B81": "→", "1B8E": "↦", "1C2A": "∗", "1C80": "±", "1C82": "×",
    "1C84": "⊕", "1C86": "⊗", "1C87": "∪", "1C88": "∩", "1C8A": "∧",
    "1D3C": "<", "1D3E": ">", "1D80": "∈", "1D82": "⊂", "1D83": "⊃",
    "1D86": "≤", "1D87": "≥", "1D92": "≠", "1D95": "∉", "1D97": "∼",
    "1D98": "≈", "1D9A": "≅", "1D9F": "⊥",
}


def signs(image, scan, lines):
    import cv2

    sx, sy, tx, ty = scan["parameters"]
    pad = 10
    for line in lines:
        for i, (l, t, r, b), char, _, _ in line:
            if not char:
                continue
            left, top = round(l*sx+tx), round(t*sy+ty)
            right, bottom = round(r*sx+tx), round(b*sy+ty)
            if right-left < 12 or bottom-top < 10:
                continue
            box = (left-pad, top-pad, right+pad, bottom+pad)
            if min(box[:2]) < 0 or box[2] > image.width or box[3] > image.height:
                continue
            mask = (np.asarray(image.crop(box).convert("L")) < 128).astype(np.uint8)
            n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
            counts = np.bincount(labels[pad:-pad, pad:-pad].ravel(), minlength=n)
            keep = (counts >= stats[:, 4]*.6) & (stats[:, 4] >= 7)
            keep[0] = False
            if not keep.any() or counts[1:][~keep[1:]].sum() > 15:
                continue
            ink = Image.fromarray(keep[labels].astype(np.uint8)*255)
            a, c, e, f = ink.getbbox()
            margins = (a, c, ink.width-e, ink.height-f)
            if min(margins) < 2 or max(margins) > pad+7:
                continue
            im = ImageOps.invert(ink.crop((a, c, e, f)))
            if min(im.size) < 10 or not .22 < im.width/im.height < 6:
                continue
            yield Piece(im, char, im.height/2, f"{scan['article']}/{scan['page']}/{i}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    extract(args.archive, args.output, decode=CODES.get, crops=signs)
