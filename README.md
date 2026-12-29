# FastIMR

FastIMR turns a cropped image of printed mathematics into LaTeX on the CPU.
Version 0.3 adds an opt-in display reader for stacked fractions, square roots,
sums and integrals. The package includes the ONNX weights for all three readers
and works offline after installation.

## Install from source

Use Python 3.10 or later in a virtual environment. From the checkout, run

```sh
python -m pip install .
```

## Read an equation

Use display mode for a crop with a two-dimensional layout. For example, the
third sample has a sum on the left and a fraction on the right.

```python
from fastimr import Reader

reader = Reader(mode="display")
result = reader.recognize("tests/data/display-3.png")
if result is not None:
    print(result.latex)  # \sum_{i=1}^{n} i=\frac{n(n+1)}{2}
```

From the terminal you can choose a reader for each batch.

```sh
fastimr --mode display tests/data/display-3.png tests/data/display-4.png
fastimr --mode line tests/data/line-7.png tests/data/line-8.png
```

## Choose a reader

| Mode | Use it for | Output |
| --- | --- | --- |
| `inline` (default) | Short expressions, especially a base with a subscript or superscript | Ranked LaTeX readings and a score for whether the crop contains math |
| `line` | One printed equation or expression containing an operator | A single LaTeX reading and a confidence score |
| `display` | One printed formula with stacked fractions, square roots, sums or integrals | A single LaTeX reading and a confidence score |

`Reader()` and `fastimr image.png` continue to use the original inline model.
Only the selected model loads. Reuse a reader for multiple images. All modes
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
includes `latex`, `confidence`, `math_score` and `alternatives`. Line and display modes
assume the input is already a formula, so `math_score` is `null` and `alternatives` is
empty. Confidence is a model score and can be high for an incorrect reading.

All modes return `None` in Python or `null` in JSON for blank, excessively wide
or rejected crops. Unreadable files raise an error. Inline mode requires a math
score of at least 0.90. Line mode requires a confidence of at least 0.80, an
interior operator, balanced parentheses and a complete final operand.

## Limits

Display mode looks for a fraction bar with ink above and below, a radical with
an overbar, or a large sum or integral sign. It then reads the surrounding
expressions with a separate model. Its confidence is the lowest fragment
score. The score does not measure whether the layout was parsed correctly.
A crop with no detected structure returns no reading. Use line mode for
ordinary equations such as `x² + 2x + 1 = (x + 1)²`.

Line and display modes support Latin letters, digits, parentheses, `+ − × = < > ≤ ≥ ≠`,
selected Greek letters (`α β γ δ θ λ μ π σ φ ω Δ Ω`) and single-character scripts
(`0–9`, `i j k m n`). Use inline mode for isolated terms such as `x²`.
Keep the full equation in the crop and remove equation numbers and nearby text.

Use clean, horizontal crops with dark print on a light background. Display
mode targets one level of structure and short limits. Page segmentation,
nested fractions or radicals, matrices, nested scripts, indexed roots and
multiple rows are outside the training scope. An unsupported
formula may still produce plausible-looking LaTeX. Review the output against
the source, especially for similar characters such as `1`, `i` and `l`.

## Models, benchmarks and tests

The original inference code and six inline models come from
[YAGF](https://github.com/andrei-b/YAGF/tree/253288e7dbed0b49681ac6f042780d13e0a972cc)
by Andrei Borovskii. See the [inline training notes](https://github.com/andrei-b/YAGF/blob/253288e7dbed0b49681ac6f042780d13e0a972cc/docs/benchmarks/inline-math-reader.md)
and [original training scripts](https://github.com/andrei-b/YAGF/tree/253288e7dbed0b49681ac6f042780d13e0a972cc/tools).

The line model reuses the inline feature extractor. The display model builds
on the line model. See the [training instructions and benchmarks](training/README.md)
for the data, validation procedure and limitations of each model.

Run the tests from this checkout after installing the package.

```sh
python -m unittest discover -s tests -v
```

## License

FastIMR follows YAGF's [GNU GPL version 3 or later](LICENSE).
