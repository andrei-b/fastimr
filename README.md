# FastIMR

FastIMR turns a cropped image of printed mathematics into LaTeX on the CPU.
Version 0.2 adds a reader for single-line equations alongside the original
inline reader. The Python package includes both sets of ONNX weights and
works offline after installation.

## Install from source

Use Python 3.10 or later in a virtual environment. From the checkout, run

```sh
python -m pip install .
```

## Read an equation

Use line mode for one equation per crop. The included sample shows
`x² + 2x + 1 = (x + 1)²`.

```python
from fastimr import Reader

reader = Reader(mode="line")
result = reader.recognize("tests/data/line-7.png")
if result is not None:
    print(result.latex)  # x^{2}+2x+1=(x+1)^{2}
```

The same mode is available from the terminal.

```sh
fastimr --mode line tests/data/line-7.png tests/data/line-8.png
```

## Choose a reader

| Mode | Use it for | Output |
| --- | --- | --- |
| `inline` (default) | Short expressions, especially a base with a subscript or superscript | Ranked LaTeX readings and a score for whether the crop contains math |
| `line` | One printed equation or expression containing an operator | A single LaTeX reading and a confidence score |

`Reader()` and `fastimr image.png` continue to use the original inline model.
Only the selected model loads. Reuse a reader for multiple images. Both modes
accept file paths or Pillow images, including dark ink on a transparent background.

```python
from fastimr import Reader

reader = Reader()
for result in reader.recognize_many(["first.png", "second.png"]):
    if result is not None:
        print(result.latex, result.confidence)
        for candidate in result.alternatives:
            print(candidate.latex, candidate.confidence)
```

The CLI prints a JSON array with one result per input, in order. Each result
includes `latex`, `confidence`, `math_score` and `alternatives`. Line mode assumes
the input is already a formula, so `math_score` is `null` and `alternatives` is
empty. Confidence is a model score and can be high for an incorrect reading.

Both modes return `None` in Python or `null` in JSON for blank, excessively wide
or rejected crops. Unreadable files raise an error. Inline mode requires a math
score of at least 0.90. Line mode requires a confidence of at least 0.80, an
interior operator, balanced parentheses and a complete final operand.

## Limits

Line mode supports Latin letters, digits, parentheses, `+ − × = < > ≤ ≥ ≠`,
selected Greek letters (`α β γ δ θ λ μ π σ φ ω Δ Ω`) and single-character scripts
(`0–9`, `i j k m n`). Use inline mode for isolated terms such as `x²`.
Keep the full equation in the crop and remove equation numbers and nearby text.

Neither reader segments a page. Stacked fractions, roots, matrices, nested
scripts and multiple rows are outside the training scope. An unsupported
formula may still produce plausible-looking LaTeX. Review the output against
the source, especially for similar characters such as `1`, `i` and `l`.

## Models, benchmarks and tests

The original inference code and six inline models come from
[YAGF](https://github.com/andrei-b/YAGF/tree/253288e7dbed0b49681ac6f042780d13e0a972cc)
by Andrei Borovskii. See the [inline training notes](https://github.com/andrei-b/YAGF/blob/253288e7dbed0b49681ac6f042780d13e0a972cc/docs/benchmarks/inline-math-reader.md)
and [original training scripts](https://github.com/andrei-b/YAGF/tree/253288e7dbed0b49681ac6f042780d13e0a972cc/tools).

The separate line model reuses the inline feature extractor. Its [training
instructions and evaluation](training/README.md) cover the synthetic data,
validation procedure and known limitations.

Run the tests from this checkout after installing the package.

```sh
python -m unittest discover -s tests -v
```

## License

FastIMR follows YAGF's [GNU GPL version 3 or later](LICENSE).
