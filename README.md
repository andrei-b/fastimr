# FastIMR

FastIMR turns a cropped image of printed mathematics into LaTeX on the CPU.
Version 0.7.0 improves printed inline expressions, small indices and
two-dimensional equations. An optional [book profile](#what-a-book-learns)
learns from reviewed crops in the same volume. It measures the size and
position of scripts and can fit separate input and output layers while
keeping the shared model fixed.

The reader checks long chains and nested displays, including special
operators, fractions, roots, sums and integrals. The bundled ONNX models
run offline after installation.

## Install from source

Use Python 3.10 or later in a virtual environment. From the checkout, run

```sh
python -m pip install .
```

## Read an equation

Use display mode for a crop with a two-dimensional layout. For example, the
sample below has a fraction inside a square root.

```python
from fastimr import Reader

reader = Reader(mode="display")
result = reader.recognize("tests/data/structured-03.png")
if result is not None:
    print(result.latex)  # \sqrt{\frac{x+2}{y-1}}
```

From the terminal you can choose a reader for each batch.

```sh
fastimr --mode inline tests/data/inline-expressions-1.png
fastimr --mode line tests/data/compound-1.png
fastimr --mode display tests/data/compound-4.png
fastimr --mode display tests/data/structured-07.png tests/data/display-4.png
fastimr --mode scientific tests/data/scientific-7.png
fastimr --mode multiline tests/data/structured-11.png
fastimr --mode line tests/data/line-7.png tests/data/line-8.png
```

## Choose a reader

| Mode | Use it for | Output |
| --- | --- | --- |
| `inline` (default) | Short scripts and longer expressions in text | Ranked readings and a math score |
| `script` | Original 0.5.0 reader for a base with a subscript or superscript | Ranked readings and a math score |
| `expression` | Relations, products, indexed operators, primes, stars, simple function calls and ordered pairs | One LaTeX reading and a confidence score |
| `line` | One printed equation or expression containing an operator | A single LaTeX reading and a confidence score |
| `scientific` | One line with scientific or set notation, including selected multi-character scripts | A single LaTeX reading and a confidence score |
| `display` | Fractions, roots, sums, integrals and bracketed matrices | One expression, including `pmatrix` or `bmatrix` for a grid |
| `spatial` (experimental) | Whole formula images, nested scripts, derivatives and complex layouts | LaTeX with a confidence score |
| `multiline` | Two to eight equations in one crop, with one equals sign per row | An `aligned` environment with one row per equation |

`Reader()` and `fastimr image.png` check whether the crop contains math.
For longer crops the expression reader can replace a script prediction
when at least two image sizes agree and the symbols pass syntax and score
checks. For a known expression, `Reader("expression")` bypasses the math
check. If a line exceeds the short script model’s width, inline mode checks
the centre for math and uses only the full expression for transcription.
Keep surrounding prose out of these crops.

Inline mode also checks individual printed glyphs in short scripts,
function calls and simple binary expressions. The bundled CPU classifier
distinguishes Fraktur, calligraphic and blackboard-bold letters. It uses
the position of each mark to separate a subscript from a superscript.
A second small model reads the whole index, including detached dots,
asterisks, inverse powers and two-letter scripts such as `g_{ab}`. The verifier
checks the base letter and the position of the mark before changing a
reading. It can also check an index on a function name, as in `g_{ab}(x)`.

A separate letter model checks Greek bases, arguments and one- or
two-letter indices. It compares the whole mark with its individual letters
when they separate cleanly, for example in `T_{\mu\nu}`, `A_{\mu i}` or
`\lambda_{ij}(x)`. It uses the baseline to distinguish `T_{ix}` from
`T_{i}x`. If the printed form is clear, the verifier can also distinguish
variants such as `\phi` and `\varphi`. Tiny or broken glyphs can still
confuse similar shapes such as Latin `r` and Greek `\tau`.

A [small-glyph classifier](training/README.md#small-glyphs) checks
confusable pairs such as `T(x)` and `T(z)`, or `Z` and `L`. The verifier
requires agreement with the alphabet classifier before replacing a letter.
The paired reader checks two ink thresholds and can promote a different
single-character index only when another decoder candidate has that index
and its position agrees with the image.

Inline mode can also recover primes, stars, hats, bars, tildes and stacked
scripts. A small classifier inspects the full letter and mark together.
The reader compares the printed ink against rendered mark shapes, checks
the baseline, and verifies both levels of a stacked script separately.
A touching star requires consistent letter readings across neighboring cuts.
`InlineVerifier.recover(image, original="")` returns the complete LaTeX
and score or `None`. Call it on a known inline crop. The standalone verifier
does not run the prose filter. See [training](training/README.md#inline-marks).

For complete spans of print the [glyph reader](training/README.md#printed-inline-math)
tries several ink thresholds, separates overlapping scripts, and tests cuts
through touching letters or brackets. A small convolutional network scores
each shape. The reader uses positions to recover nested indices, primes,
lists and balanced delimiters. It checks the resulting LaTeX against the
sequence models and keeps their other readings available for review.
On a weak math score, a structured span can be checked again at two ink
thresholds or scan sizes. Both scores must pass the inline math threshold.
The reader checks the baseline of a short ratio following a parenthesis
to distinguish `(x+h)^{p/q}` from `(x+h)p/q`. It can separate a raised
letter that touches its base and preserves paired high quotation marks
around short expressions such as `‘x²<2’`. For compact integrals and
partial derivatives, a separate symbol classifier checks the operator.
An additional glyph model can identify `\mathcal{Y}`, `\boldsymbol{\chi}`,
`\mathbf{x}` and `\boldsymbol{x}`. Faint strokes and a uniformly heavy
typeface can still make the weight ambiguous.

For applications with text OCR, `InlineVerifier.symbol(image)` checks
one tightly cropped, suspect printed character. It returns a LaTeX string
and score as a pair, or `None` if the views disagree or the ink resembles
a currency, address or section mark. The caller needs to exclude prices,
addresses and section references using the neighboring text. Check the
operands around `\in` since a small epsilon can look much the same.

In a book with reviewed examples, a strong match to a short differential
such as `dx` or `\partial y` can also trigger a size check. At least two
sizes must score 0.90 or higher on the math classifier.

The script and expression modes remain available as independent readers.
For clients that combine these readers, InlineVerifier.check accepts a
Pillow crop, candidate LaTeX, confidence and optional alternative strings.
It returns a checked LaTeX and score pair, or None when the evidence is
insufficient. Clients should apply the math gate before calling it.

When readings disagree on a short parenthesized expression such as
`(1/r^{2}).`, the expression reader can isolate and read the interior
once. It checks the bracket shapes, operator and trailing punctuation
against the full crop before returning the combined result.

For a short span left unread, inline and expression modes can retry the
full crop with a model trained on scans and distorted print. It requires
three agreeing views and keeps the original reader’s accepted answers.
The standalone script mode retains its original model.

For a single prime, a star or a simple function call, three strong readings
must agree. For pairs such as `(X_{1},Y_{2})`, the reader can use the two
scripts separately when the parentheses and comma are clear. A single
base with a numeric index still belongs in script or inline mode.

Reuse a reader for multiple images. All modes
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
includes `latex`, `confidence`, `math_score` and `alternatives`. Outside `inline` and `script` modes,
FastIMR assumes the input is already a formula, so `math_score` is `null` and `alternatives` is
empty. Confidence is a model score and can be high for an incorrect reading.

Inline results also include `review_confidence`, an estimate from 0 to 1
of how likely the **entire** reading is to be correct. It checks the ink,
script positions and weakest glyph against the proposed LaTeX. Use it to
order a review queue. Changing the calibration leaves the selected reading,
its alternatives, the math gate and the original `confidence` unchanged.
In Python this field is `None` outside inline mode. The CLI omits it there.

You can [fit a local review model](training/README.md#calibrate-inline-review-scores)
from checked results. Load it with `fastimr --confidence-model review.json image.png`
or `Reader(confidence_model=ConfidenceModel("review.json"))` after importing
`Reader` and `ConfidenceModel` from `fastimr`. The bundled model is the default.

All modes return `None` in Python or `null` in JSON for blank, excessively wide
or rejected crops. Unreadable files raise an error. Inline and script modes require a math
score of at least 0.90. Line mode requires a confidence of at least 0.80, an
interior operator, balanced parentheses and a complete final operand.

## Learning the print of one book

For a known formula crop, `BookReader` can learn from a few manually
transcribed crops from other pages of the same book. Supply dark ink on
opaque, light paper. Keep the references and the target pages separate.

```python
from PIL import Image
from fastimr import BookReader, Reader

book = BookReader([
    (Image.open("first.png"), r"A_{1}"),
    (Image.open("second.png"), r"B_{2}"),
    (Image.open("comparison.png"), r"\alpha>\beta"),
])
crop = Image.open("query.png")
match = book.recognize(crop)
if match:
    print(*match)  # LaTeX and score
else:
    print(Reader().recognize(crop))
```

The book classifier fits in memory. It combines the shared print network's
features with two views of each reviewed glyph and learns a regularized
mapping to that book's labels. It also checks smaller versions of the print
and compares a cut-off descender against partial shapes only at the crop
edge. It needs similar shapes, a clear lead over competing labels and
support for the layout from other pages. Scores reflect the strength of
the visual evidence. Treat them as uncalibrated. Fitting a profile leaves
the packaged weights and other readers unchanged.

For a page with several crops, fit once and pass the same book to the
reader. Use a fresh set of reviewed examples for each volume. Exclude
the current page before creating the `BookReader`.

```python
book = BookReader(reviewed_examples, layers="both")
print(book.proportions)
print(book.adaptation)
inline_results = Reader("inline").recognize_many(crops, book=book)
display_results = Reader("display").recognize_many(equations, book=book)
```

The inline reader still checks whether each crop looks like math. The
display reader can consult the book on individual parts of an equation.
To include printed rows with an equals sign in display mode, pass
`equation_rows=True`. This option is useful on isolated equation crops.

### What a book learns

The reader measures how far subscripts and superscripts move and how
their sizes relate to the main type. `book.proportions` reports the
share of each role among the reviewed symbols. Where the samples support
a comparison, `script_scale` estimates the script height as a fraction of
the usual height for that type. For example, `0.64` means 64% as tall.
One letter at several artificial resolutions counts as one observation.
Use `use_proportions=False` to switch off the measurements.

Two optional layers fit the print of the current book. The input layer
learns to restore weak glyphs from clearer examples of the same symbol.
The output layer learns which alternatives the frozen classifier tends
to confuse. They check uncertain glyphs after segmentation, alongside
the book's visual matches. If bold type has joined two symbols, the
reader can try a second cut through a rejected shape. Both sides need
support from the fitted classifier and matching samples from this book.
A script still needs evidence for its position.
Both fits use NumPy and run locally on the CPU.

Set `layers` to `"both"` (default), `"input"`, `"output"` or `"off"`.
The last setting keeps the book's visual matches and layout measurements.
Omit `book` when calling the reader to use just the shared models.
Each layer needs at least 24 distinct original glyphs with at least two
classes represented twice. The input fit also needs a weak glyph with
a usable restoration target. `book.adaptation` reports how many distinct
originals and classes survived and which layers actually fitted. A small
profile can still supply direct matches.

### Choosing references

Supply separated Latin, Greek, Fraktur, calligraphic or blackboard-bold
letters, comparisons, primes, lists or expressions with scripts. Use braces
for indices, as in `A_{i}`, `h_{w_{1}}^{2}` and `(A_{1},A_{2})`. An isolated
reviewed letter can teach a shape. Include whole expressions to teach
the script positions. Each profile needs at least two distinct labels
and can contain up to 512 labeled glyphs before resizing. An unsupported
command or a reference that cannot be aligned raises `ValueError`.

Use `book.recognize` on known math spans. A returned reading requires
book evidence for at least two letters or numbers, including a base,
and at least half the content glyphs. It returns `None` if uncertain.
The caller can then use the usual inline reader. Ambiguous fonts, missing
ink, and dense or touching scripts can still cause errors.

In a [four-book evaluation](training/README.md#four-book-evaluation)
on reserved pages, the shared reader matched 110 of 160 inline formulas
at native resolution, up from 39. The profiles raised this to 119.
At 150 dpi the corresponding scores were 37, 101 and 109. The benefit
varied by book. Check the profile on separate pages before a batch run.

## Long formulas

The wide decoder also trains on short expressions cut from scanned journal
pages and combined into longer lines. See the [scan training results](training/README.md#long-formulas-assembled-from-scans).

A small CPU model checks printed operators such as `⊕`, `⊗`, `∩`, `∈` and
`≠` in chains and between stacked structures. It also checks compact
expressions such as `pm+q\ell` and `g(L_{1}\sharp L_{2})`. The reader needs
clear gaps on both sides of each operator to split a chain. Touching
symbols and ambiguous operands can still spoil the whole reading.
See the [special symbol evaluation](training/README.md#special-symbols-in-composite-formulas).

For long chains with missing operators, FastIMR can retry the entire
formula at four scales. It also checks uncertain terms in stacked displays
with a model trained on complete formulas. The 2D parser still determines
the order of limits, numerators, denominators and roots. See the
[whole-formula training results](training/README.md#whole-formula-training).

Pass the complete horizontal crop, including both ends. The reader can use
up to 3,072 pixels of normalized width. It keeps short equations on the
original model and loads a separate wide algebra decoder on demand.

- Use `Reader("line")` for arithmetic and algebra. Try
  `fastimr --mode line tests/data/wide-algebra.png`.
- Use `Reader("scientific")` for chains of arrows. The algebra model
  declines wide crops with long horizontal strokes to avoid reading arrows
  as minus signs.
- For inline algebra, the expression reader can retry a long equality with
  the wide decoder. Two confident readings at different scales must agree.
- Use `Reader("display")` for stacked fractions and radicals, and
  `Reader("multiline")` for a block of equations. The line and display
  readers can exclude a small detached sentence stop at the right edge.

Very long lines can still shrink below the minimum readable height.
Wider inputs do not expand the vocabulary. Complex scripts, unusual fonts,
noisy scans and tightly packed layouts remain difficult. See the
[long formula benchmark](training/README.md#long-formulas).

## Reading structured equations

Use `amsmath` when typesetting matrices and aligned equations. For example,
the multiline sample above produces the following LaTeX inside math mode.

```tex
\begin{aligned}x&=\frac{a}{b}\\y&=\sqrt{t}\end{aligned}
```

- **Nested expressions** can contain fractions inside roots and roots inside
  fractions. The parser stops at four levels. The benchmark covers two.
- **Matrices** need matching square brackets or parentheses, two to six rows,
  one to six columns and a simple entry in each cell. Keep a clear gap between
  columns. The cell model loads when the reader detects a grid.
- **Multiline crops** need clear vertical gaps. The reader locates equals signs,
  separates rows, and uses line or display recognition for each. If a row
  fails, the whole block returns `None`. Confidence is the lowest row score.

## Whole-image 2D reader

The experimental spatial reader accepts one cropped formula. It can
read the whole image and revisit smaller regions if a fraction is missing
or a reading is uncertain. On very wide equations it can start with
separate terms. It uses visible operators and fraction bars to keep
scripts with their bases, and can read a determinant one cell at a time.
If a required part fails, the whole-image prediction remains available.
It does not locate formulas on a page.

The recursive reader matched 27 of 62 verified book crops, up from 22 for
a single pass. Difficult scans can take longer. On a reconstructed formula
the confidence reflects the weakest accepted part. See the [benchmark
and limitations](training/README.md#regression-results-for-recursive-windows).

Install the tokenizer with the spatial extra and [export the local base
models](training/README.md#whole-image-2d-reader) once. The FastIMR package
includes the small trained spatial layer. The base models occupy another
778 MiB and stay outside the package. Inference runs on the CPU without a
network, PyTorch or a separate service.

~~~sh
python -m pip install '.[spatial]'
fastimr --mode spatial tests/data/display-3.png
~~~

~~~python
from fastimr import Reader

reader = Reader("spatial")
result = reader.recognize("tests/data/display-3.png")
if result:
    print(result.latex)
~~~

To compare against the original whole-crop decoder, use
`Reader("spatial", single_pass=True)` or `fastimr --mode spatial --single-pass image.png`.
The inline and display modes are unchanged.

The default base directory is ~/.local/share/fastimr/spatial-v1. Override
it with FASTIMR_SPATIAL_DIR, the Python keyword spatial_dir or the CLI flag
--spatial-dir. The reader processes one crop at a time and reuses the loaded
models. A missing model raises an error. Empty crops, incomplete generations
and unmatched groups return no reading. Check predictions against the scan.
The token score can be high for an incorrect expression. Treat generated
LaTeX as untrusted text.

## Reading scanned equations

Display mode compares the original fragment reader with a reader trained
on scanned formula parts and distorted fraction crops. Wide equations in
line mode also use multiple resolutions. A learned selector chooses a
complete reading for each fragment or line. Retries take extra CPU time.
Short lines and matrix cells keep their existing models. Inference is
local. See the [experiment and limitations](training/README.md#scanned-displays-and-resolution-selection).

## Limits

Display mode looks for a fraction bar with ink above and below, a radical with
an overbar, a large sum or integral sign, or paired matrix delimiters. It then reads the surrounding
expressions with a separate model. Its confidence is the lowest fragment
score. The score does not measure whether the layout was parsed correctly.
A crop with no detected structure returns no reading. Use line mode for
ordinary equations such as `x² + 2x + 1 = (x + 1)²`.

Line, display and multiline modes support Latin letters, digits, parentheses, `+ − × = < > ≤ ≥ ≠`,
selected Greek letters (`α β γ δ θ λ μ π σ φ ω Δ Ω`) and single-character scripts
(`0–9`, `i j k m n`). Use inline mode for isolated terms such as `x²`.
Keep the full equation in the crop and remove equation numbers and nearby text.

Use clean, horizontal crops with dark print on a light background. Small
fraction bars can merge with nearby glyphs or disappear at low resolution.
Page segmentation, nested scripts, indexed roots, empty matrix cells and
equations split across continuation lines are unsupported. An unsupported
formula may still produce plausible-looking LaTeX. Review the output against
the source, especially for similar characters such as `1`, `i` and `l`.

For scientific notation use `Reader(mode="scientific")`. This model has a
fixed vocabulary. It cannot generate arbitrary LaTeX. On 1,000 unseen
synthetic lines from its training grammar it read 964 exactly. On 121
realFormula examples the combined FastIMR readers matched only two
references after whitespace removal. Use a second reader and verify results
on real scans. See [training and evaluation](training/README.md#scientific-reader-05)
for details and the offline workflow for reviewed corrections.

On 2,000 synthetic multi-symbol crops from two expression generators,
the default inline reader matched 1,716 references, returned 44 wrong
readings and rejected 240. These samples focus on longer expressions.
Calligraphic letters and small indices remain difficult in scanned text.
On 710 short terms from two held-out GTDB articles, the scan retry
raised exact matches from 636 to 643. See the [inline scan
evaluation](training/README.md#inline-scans).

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
