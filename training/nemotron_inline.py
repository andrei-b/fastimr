"""Extract typesetting patterns from NVIDIA ocr_6. No page is a labeled crop."""
import json
from pathlib import Path
import re

# Many page transcriptions put only the script in math mode. Exclude
# attached prose, prices, multi-letter codes, footnotes and nested markup.
_PAIR = re.compile(r"(?<![\w$\\])([A-Za-z])\$([_^])\{([A-Za-z0-9]{1,2})\}\$(?![\w$])")


def patterns(path: Path):
    pairs = set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            for message in row["conversations"]:
                if message["from"] == "gpt":
                    pairs.update(_PAIR.findall(message["value"]))
    return sorted(pairs)
