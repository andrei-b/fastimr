# Single-line equation reader

The line reader normalizes ink to a height of up to 28 pixels on a 32-pixel
canvas. It selects a width of 64 to 3,072 pixels in steps of 64. Width buckets
keep the padding of each line fixed regardless of other images in the batch.

Training starts from the four convolutional layers and bidirectional LSTM
in FastIMR's bundled `inline-book-paired.onnx`. The convolutions stay frozen
and their outputs are cached. Training updates the recurrent layer and a
117-class connectionist temporal classification (CTC) head. The head includes
a blank symbol and separate classes for each supported script and position.
The greedy decoder collapses CTC repeats, formats LaTeX and checks the syntax.
Confidence is the geometric mean of the highest score in each predicted run.

## Reproduce the training run

The training environment used Python 3.12 on Linux, PyTorch 2.6.0 CPU,
ONNX 1.17.0, ONNX Runtime 1.32.0, Pillow 10.2.0 and NumPy 1.26.4.
Install these in an isolated environment. Rendering also needs pdfLaTeX
with the geometry package, MuPDF's `mutool`, and the DejaVu and Liberation
font families. Use the repository root as the working directory.

```sh
export PYTHONPATH="$PWD/src"
python training/render.py build/line/train --samples 8000 --seed 42
python training/render.py build/line/dev --samples 300 --seed 91
python training/render.py build/line/test --samples 500 --seed 237
python training/extra.py build/line
python training/train.py build/line --mixed --epochs 12
python training/export.py build/line/mixed.pt src/fastimr/models/line.onnx
python training/benchmark.py build/line --mode inline
python training/benchmark.py build/line --mode line
```

The last export command replaces the local line model. It checks ONNX Runtime
against PyTorch across the supported widths in batches of two. The training scripts
work with a local copy of the bundled inline model. There is no training data
download.

The first generator typesets synthetic equations in TeX. The second draws
4,000 more training crops with variable spacing, font size, script positions
and five font faces. The generated equations exercise notation and need not be
mathematically true. Training also varies blur and normalization height.

We select the checkpoint with the most exact token sequences on 546 validation
examples before confidence and syntax filtering. The benchmark excludes
expressions that occurred in training or validation and counts rejected crops
as misses. It compares the first reading after removing whitespace. No symbolic
simplification or algebraic equivalence check is applied.

## Synthetic benchmark

The 0.2 run selected epoch 10 with 530/546 exact validation predictions.
The table reports exact first readings, including all rejections in the denominator.

| Held-out inputs | Original inline mode | Line mode | Rejected by line mode |
| --- | ---: | ---: | ---: |
| TeX, 496 expressions | 115 (23.2%) | 485 (97.8%) | 5 |
| Mixed fonts, 250 expressions | 57 (22.8%) | 226 (90.4%) | 5 |
| Total | 172/746 (23.1%) | 711/746 (95.3%) | 10 |

Four of the original 500 TeX test expressions also occurred in training and
were excluded. In a separate spot check on the scanned
[origin-inline crop](https://github.com/andrei-b/YAGF/blob/253288e7dbed0b49681ac6f042780d13e0a972cc/tests/data/math/regressions/formulas/origin-inline.png),
line mode predicted `x=0` for `z=0` at 0.98 confidence. Inline mode got this
short crop right. A larger evaluation on scanned books is still needed.

## Interpretation

Both evaluation splits use the training generators with new expressions.
The font families also occur in training. The results describe controlled
synthetic inputs and cannot estimate accuracy on historical scans, handwriting
or arbitrary printed pages. The nine 300 dpi examples in `tests/data` are
separate regression checks. Their source is in `tests/data/lines.tex`.

## Display reader in 0.3

Display mode groups connected ink into radicals, fraction bars, sums and
integrals by stroke position. It sends the remaining pieces to a dedicated
CTC model. This model starts from the bundled line weights and keeps the
convolutional layers frozen. The layout rules and the neural model run on the
CPU. Only the neural model is stored in `fragments.onnx`.

Use the training environment above. The display commands require pdfLaTeX
and MuPDF. The export replaces the local fragment model.

```sh
export PYTHONPATH="$PWD/src"
python training/display.py build/display
python training/train.py build/display --fragments --epochs 6
python training/export.py build/display/fragments.pt src/fastimr/models/fragments.onnx
python training/display.py build/display --equations
python training/benchmark.py build/display --mode display
python training/benchmark.py build/display --mode line --equations
```

Training used 9,400 TeX fragments and 2,880 additional small glyphs at 144,
216 and 288 dpi. After excluding training strings, 132 validation fragments
remained. The first epoch scored 132/132 and later epochs tied. The exporter
compares PyTorch with ONNX Runtime for every supported input width.

We used 240 and 600 complete equations during development. The second set
exposed confusion between small upper limits such as `n` and `m`. Adding the
small glyphs improved that set from 572 to 595 correct. Both development
sets are excluded from the following test.

### Held-out display equations

The generator samples 50 unique formulas per category at each of 144, 216,
288 and 360 dpi. It excludes previously generated full expressions. Individual
fragments can recur. Exact matches ignore spaces and count rejections as misses.

| Layout | Correct in display mode | Rejected in display mode |
| --- | ---: | ---: |
| Stacked fractions | 200/200 | 0 |
| Square roots | 200/200 | 0 |
| Sums | 200/200 | 0 |
| Integrals | 190/200 | 10 |
| Total | 790/800 (98.75%) | 10 |

All ten rejections were integrals at 144 dpi. Line mode scored 0/800 because
its vocabulary cannot express these structures. The nine 300 dpi regression
fixtures in `tests/data/display.tex` also exercise combinations of structures.

The benchmark covers a narrow range of synthetic TeX layouts and fonts.
Accuracy on scans is unknown. For example, on YAGF's scanned
[convergence radius](https://github.com/andrei-b/YAGF/blob/253288e7dbed0b49681ac6f042780d13e0a972cc/tests/data/math/regressions/formulas/convergence-radius.png),
display mode read `\frac{x}{2}` for `\frac{\pi}{2}` with 0.97 confidence.

## Structured equations in 0.4

The display parser groups the widest enclosing bars and radicals first, then
processes their arguments recursively. For a bracketed matrix it separates
rows and columns using whitespace and reads the cells in row order. Multiline
mode finds pairs of horizontal strokes in equals signs and cuts between
equation rows. It reuses the line and display readers.

The new cell model starts from `line.onnx` with the same frozen convolutional
layers as the fragment model. Its training data contains 6,000 individual
entries rendered at 144, 216 and 288 dpi. Excluding training strings left 185
validation entries at 360 dpi. Epoch two was the first with 185 exact matches.
Exporting verifies PyTorch and ONNX Runtime predictions at all six widths.

Use the environment described above plus the TeX package `amsmath`. The
export command replaces the local matrix model. The evaluation commands
also work with the bundled model.

```sh
export PYTHONPATH="$PWD/src"
python training/cells.py build/cells
python training/train.py build/cells --fragments --epochs 8
python training/export.py build/cells/fragments.pt src/fastimr/models/cells.onnx
python training/structured.py build/structured
python training/structured.py build/structured --score dev
python training/structured.py build/structured --score validation
python training/structured.py build/structured --score test
```

The development split contains 216 formulas. We used another 600 validation
formulas to check the layout rules, including thin fraction bars at low
resolution. The generator excludes complete formulas already seen in an
earlier split. Individual entries, fonts and layout templates recur.

### Held-out structured equations

Each category has 50 new formulas at each of 144, 216, 288 and 360 dpi. A
single incorrect entry or row counts as a miss for the entire formula.
The comparison ignores spaces and includes rejections in the denominator.

| Layout | Correct | Rejected |
| --- | ---: | ---: |
| Nested fractions and roots | 198/200 | 1 |
| Round and square bracket matrices | 199/200 | 0 |
| Aligned equations | 200/200 | 0 |
| Total | 597/600 (99.5%) | 1 |

The nested failures involved a missing inner fraction. One matrix entry
was read as `1` instead of `14`. The test covers two levels of nesting,
matrices with two to four rows and one to four columns, and blocks with
two or three equalities. These are clean synthetic TeX examples. The score
does not estimate accuracy on scans, arbitrary fonts or handwritten notes.
The separate 300 dpi regression fixtures come from `tests/data/structured.tex`.

## Scientific reader 0.5

The scientific model starts from the line reader and expands the CTC head
from 117 to 216 classes. The convolutional layers stay frozen. The generator
renders 100,000 distinct training expressions in 50 shards, 500 development
examples and 1,000 test examples. Templates and fonts recur across splits.
Rendering varies print size, weight, resolution (144, 216 and 288 dpi),
Computer Modern and Latin Modern. Some crops receive synthetic damage such
as skew, fading, blur, broken strokes or noise.

Use the environment above with AMS and Latin Modern TeX packages installed.
Run from the root of a disposable checkout. The copy step replaces the model
in that checkout with the export selected by development accuracy.

```sh
export PYTHONPATH="$PWD/src"
python training/scientific_data.py build/sci --samples 100000
python training/scientific_train.py build/sci
cp build/sci/scientific.onnx src/fastimr/models/
python training/evaluate_scientific.py build/sci
```

For external evaluation add either or both optional arguments.

```sh
python training/evaluate_scientific.py build/sci \
  --scans ../YAGF/tests/data/math/regressions/manifest.json \
  --real-formula build/realFormula.zip
```

The archive is [realFormula v1](https://zenodo.org/records/11296815) by
Schmitt-Koopmann, Huang, Hutter, Stadelmann and Darvishy (2024, CC BY 4.0).
Keep the archive and book regressions separate from training. Neither is
distributed with FastIMR.

| Data and reader | Exact | Other reading | Rejected |
| --- | ---: | ---: | ---: |
| Generated test lines, line | 2 | 362 | 636 |
| Generated test lines, scientific | 964 | 4 | 32 |
| YAGF book regressions, 0.4 | 1 | 5 | 27 |
| YAGF book regressions, 0.5 | 2 | 4 | 27 |
| realFormula, 0.5 | 2 | 16 | 103 |

For the external sets the first answer from multiline, display, scientific
and line wins. The 0.4 comparison omits scientific. These counts exclude
YAGF's Rapid LaTeX fallback. Matching ignores whitespace only. Equivalent
LaTeX can differ in spelling. Complex layouts, low resolution and unseen
notation remain major limitations.

### Adapt to reviewed formula crops

Enable **Save corrected formula crops locally** in YAGF and edit a single
formula. Alternatively, review a teacher prediction against its image and
save one JSON file per crop in a private folder. Use the same format as
YAGF, with `format` set to `fastimr-correction/1`, `png_base64` holding the
PNG as base64, `text` holding the corrected LaTeX and `engine` naming the
reader. Set `verified` to true only after review. The importer skips
unverified labels, unsupported tokens, unusable crops and exact grayscale
matches in the optional reserved manifest. Keep whole test pages out of
training to avoid near duplicates.

```sh
export PYTHONPATH="$PWD/src"
python training/corrections.py "$HOME/.local/share/yagf2/formula-training" \
  build/accepted --reserve ../YAGF/tests/data/math/regressions/manifest.json
python training/adapt.py build/accepted build/sci build/adapted
```

The adaptation step needs the generated development set and first training
shard. For adaptation alone, rendering with `--samples 2000` is sufficient.
It mixes accepted examples with synthetic replay for three epochs and exports
a private candidate to `build/adapted/scientific.onnx`. Evaluate the candidate
in a separate checkout on unseen pages before installing it. The importer
does not run LaTeX, contact a teacher or modify an installed reader.

## Inline expressions (0.5.1)

Use the training environment above with AMS fonts, Latin Modern,
`ttf2tfm` and the RSFS font distributed with LyX. Adjust the font path
for your installation. Run these commands in a dedicated checkout.
The copy step replaces the model used by the local package.

```sh
export PYTHONPATH="$PWD/src"
python training/expression_data.py build/expr
python training/scientific_train.py build/expr --expressions
python training/expression_data.py build/expr --script-font /usr/share/fonts/truetype/lyx/rsfs10.ttf --shards 6
python training/extend_expressions.py build/expr
python training/refine_expressions.py build/expr build/expr/refined.onnx
cp build/expr/refined.onnx src/fastimr/models/expression.onnx
python training/evaluate_expressions.py build/expr
```

The first stage expands the scientific model to 275 classes and tunes
the recurrent layer and output head on 28,000 printed expressions.
Most crops are reduced to 12–24 pixels in height. Rendering includes
blur, thresholding and print damage. The second stage mixes 12,000 new
crops with 12,000 from the first stage. It includes a second calligraphic
typeface, more Greek pairs and indexed operators. Each stage has 500
development examples and 1,000 test examples. All 43,000 LaTeX labels
are distinct across these splits. The 0.5.1 model averages 90% of the
adapted weights with 10% of the first checkpoint.

The refinement starts from that blend and keeps the convolutions frozen.
It trains the recurrent layer and output head on ten pairs of 2,000-image
training shards. Each pair combines both fonts. Heights vary between 20
and 28 pixels to match the five inference sizes. Checkpoint selection uses
the sum of exact matches on the two development sets. Leave OMP_THREAD_LIMIT
unset when training so both PyTorch threads can run. The script checks
that training and inference agree on a batch before the first update.

The original 1,000-image test sets are unchanged. The table compares
the 0.5.1 readers with the refined model and updated inline routing.

| Synthetic set | Reader | Exact | Wrong | Rejected |
| --- | --- | ---: | ---: | ---: |
| General expressions | script (0.5.0 inline) | 14 | 925 | 61 |
| General expressions | inline (0.5.1) | 786 | 32 | 182 |
| General expressions | expression (0.5.1) | 826 | 20 | 154 |
| General expressions | inline (refined) | 852 | 22 | 126 |
| General expressions | expression (refined) | 863 | 18 | 119 |
| Alternate expressions | script (0.5.0 inline) | 0 | 958 | 42 |
| Alternate expressions | inline (0.5.1) | 658 | 53 | 289 |
| Alternate expressions | expression (0.5.1) | 665 | 18 | 317 |
| Alternate expressions | inline (refined) | 860 | 22 | 118 |
| Alternate expressions | expression (refined) | 862 | 12 | 126 |

These are top-choice matches after splitting on whitespace. The script
reader is included to measure the effect of sending it whole expressions.
Neither set measures isolated scripts, prose detection or accuracy on books.
The alternate set changes both notation and font. The scores exclude any
YAGF retries or book context.

## Inline scans

The supplemental reader uses the original expression encoder and adds
single Latin letters in either script position. The updated recurrent
layer and 361-class CTC head live in `inline-scan.onnx`. In inline mode
the math gate and the existing script and expression readers run first.
Only a blank result can trigger the supplemental reader. Expression mode
can retry expressions, while isolated script pairs require inline mode.
The retry uses the complete crop at five heights up to 28 pixels and
skips normalized widths above 640 pixels. Three views must agree, with
minimum token scores of at least 0.92, 0.85 and 0.80 in descending order.

The training mix includes 18,077 new examples after image deduplication
and filtering. Some examples come from already segmented display layouts.
An unsupported command disqualifies the whole label. Flattening a display
would teach the wrong reading order.

| Source | Crops |
| --- | ---: |
| GTDB terms, GTDB chains and segmented layout parts | 7,647 |
| Distorted IM2LATEX arguments | 1,540 |
| Jetson-verified training variants | 295 |
| IBEM, UniMER and reviewed training crops | 188 |
| LaTeX-OCR images and chains | 1,906 |
| DeepMath typeset terms and chains | 1,626 |
| Additional fonts and generated calls or scripts | 4,875 |

Each of five epochs also includes 2,000 examples from each original
expression generator. The convolutional features stay frozen. Checkpoint
selection weights exact rates on the scan, general and alternate development
sets 4 to 1 to 1. The fifth epoch improved the raw scan development result
from 204 to 736 of 1,128 at a single sampled height. Raw accuracy on the
other two sets declined, so the existing reader keeps priority.

Use the GTDB pieces, chains, Parquet inputs and layouts described below.
`BOOKS` points to a local corpus containing `previous/ibem.json` with
relative crop paths and `round2/development/{views.json,rules.jsonl,images}`.
Only training records are eligible. `CONTROLS` contains the reserved short
script PNGs. The generator records the source and label of each example.
Keep the images local.

```sh
export PYTHONPATH="$PWD/src"
out=build/inline-scan
python training/inline_data.py build/chains/pieces build/layouts build/chains "$PARQUET" "$BOOKS" "$out" --reserve "$CONTROLS"
python training/train_inline_scan.py "$out" build/expr src/fastimr/models/inline-scan.onnx --epochs 5
python training/benchmark_inline.py build/chains/pieces build/layouts --ibem "$BOOKS/previous/ibem.json" --composites "$out/composites"
python training/evaluate_expressions.py build/expr
```

The comparisons below use the same crops before and after the retry.
GTDB articles and IBEM documents are separated by split. Terms can recur.
The benchmark removes whitespace and outer dollar signs. The two original
synthetic tests use their existing whitespace token comparison. The retry
threshold was refined after inspecting initial results, so these figures
describe regression benchmarks. Composites and layout parts reuse source
scans and should be reported separately.

| Default inline reader | Previous exact | New exact | New wrong | New blank |
| --- | ---: | ---: | ---: | ---: |
| GTDB scripts, calls and binary terms (710) | 636 | 643 | 54 | 13 |
| Short composites of GTDB pieces (300) | 130 | 173 | 40 | 87 |
| Reconstructed layout parts (828) | 650 | 668 | 111 | 49 |
| IBEM development (49) | 40 | 41 | 5 | 3 |
| General and alternate expressions (2,000) | 1,712 | 1,716 | 44 | 240 |

On the layout parts one extra answer was wrong. Similar letters and digits
remain difficult, particularly lowercase L and the digit one. Both inline
and expression modes rejected all 114 prose controls. The dedicated script
model is unchanged. YAGF uses its own expression and script routing. Its
IBEM development score after MathML comparison rose from 30 to 34 of 49
with five incorrect readings in both runs.

## Long formulas

The wide decoder starts from the original `line.onnx`. Its four convolutional
layers stay frozen. Training updates the bidirectional LSTM and CTC projection
on 1,600 synthetic equations, including scripts, mixed coefficients and Greek
letters. The best of eight epochs is chosen on 160 additional formulas.
The development score at height 26 rose from 148 to 158 exact token sequences.
At inference, line mode uses the original model up to width 384 and a target
height of 28 for wider lines. The ONNX export checks batches of two at all
48 widths. Larger images use smaller batches to bound working memory.

Run from the checkout with the dependencies described above. The first
command writes a candidate model for comparison. The scoring command uses
the installed weights in the selected source tree.

```sh
export PYTHONPATH="$PWD/src"
python training/train_wide.py build/fit-wide build/fit-wide/wide.onnx
python training/long_formulas.py build/wide-test --seed 809 --count 100
python training/long_formulas.py build/wide-test --score
```

| Synthetic crops | Reader | Previous (4b425d9) | Wide support | New rejections |
| --- | --- | ---: | ---: | ---: |
| Arithmetic sums | line | 0/100 | 99/100 | 1 |
| Algebra with scripts | line | 0/100 | 100/100 | 0 |
| Arrow chains | scientific | 67/100 | 95/100 | 5 |
| Fraction chains | display | 100/100 | 100/100 | 0 |

Scores count complete LaTeX matches ignoring whitespace. These are clean
typeset crops from a limited grammar. Training and evaluation share some
equation patterns. On the earlier inline expression test the default reader
retained 1,712/2,000 exact readings. The original short line benchmark
remained at 711/746. Accuracy on complex scanned material can be much lower.

## Long formulas assembled from scans

The current wide model was adapted from `7ffe7f5` on 5,980 distinct lines.
All five training sources target the existing single-line CTC vocabulary.
Joining expressions with operators provides transcription examples. The
resulting equalities can be mathematically false.

| Source | Training lines | Processing |
| --- | ---: | --- |
| [GTDB-1](https://github.com/uchidalab/GTDB-Dataset) and Numdam | 2,000 | Align registered short formulas, scripts and operators into chains of 7–13 terms |
| [LaTeX-OCR by lukbl](https://huggingface.co/datasets/lukbl/LaTeX-OCR-dataset) | 480 | Resize and join 1,054 distinct training images, with inserted equals signs |
| [DeepMath-103K](https://huggingface.co/datasets/zwhe99/DeepMath-103K) | 500 | Typeset compatible spans from 953 questions using the question source of [Math-OCR-Zero](https://github.com/minlik/math-ocr-zero) |
| Original wide training set | 1,600 | Reuse the clean typeset equations |
| Font variation | 1,400 | Vary serif type, weight, scale, spacing and blur |

The LaTeX-OCR source is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The DeepMath source is marked MIT. Only whitelisted tokens from question text
reach the renderer. The Math-OCR-Zero answer labels and reasoning model are
not used. Keep the GTDB source material local and consult the dataset authors'
terms for use of the article scans. This repository includes no source pages.

### Reproduce

Use the CPU training environment above with OpenCV, DuckDB, and Poppler
`pdfimages`. The inputs used here were the following.

- `$GTDB` contains the six article PDFs, `GTDB-1.zip` and `registration.json`
  from the YAGF GTDB reproduction archive. The registration file provides page
  transforms and article splits. Training uses AIF 1999, ASENS 1970 and BSMF
  1998. Validation uses AIF 1970. Testing uses ASENS 1997 and BSMF 1970.
- `$PARQUET/latex-train.parquet` and `$PARQUET/latex-val.parquet` are the train
  and validation files from revision `090b515ddbdae0db2f5395625224ee6338d1d5e3`
  of lukbl/LaTeX-OCR-dataset. The validation images are reserved for evaluation.
- `$PARQUET/deepmath.parquet` is the first of ten train shards at revision
  `5cf055d1fe3d7a2eb19719ac020211469736ae44` of zwhe99/DeepMath-103K.
- `build/fit-wide` is the original wide training directory described above,
  with the original 1,600 training and 160 development images.

Run from the root of FastIMR. Each composite directory includes a label
manifest. Scan and external-data directories also record the source pieces.

```sh
export PYTHONPATH="$PWD/src"
mkdir -p build/chains
git show 7ffe7f5:src/fastimr/models/wide.onnx > build/chains/original.onnx
python training/scan_chains.py "$GTDB" build/chains
python training/extra_chains.py "$PARQUET" build/chains
python training/chain_fonts.py build/chains/fonts
python training/train_chains.py build/chains build/fit-wide build/chains/candidate.onnx build/chains/original.onnx
python training/benchmark_chains.py build/chains/test build/chains/latex-test
```

The benchmark reads the model in the imported package. Training writes the
candidate separately. The recurrent layer and output projection were updated
for four epochs. Selection scores each development set by exact rate minus
token error rate before syntax filtering, then sums the two scores. The best
checkpoint came from epoch four. Using the same development score, the final
weights mix 75% of that checkpoint with 25% of the starting weights.

### Results in line mode

| Images | Previous exact | Updated exact | Previous token error | Updated token error |
| --- | ---: | ---: | ---: | ---: |
| GTDB scan composites | 73/300 | 129/300 | 16.44% | 14.33% |
| LaTeX-OCR composites | 32/120 | 56/120 | 20.80% | 10.18% |
| Clean wide algebra | 100/100 | 98/100 | 0.00% | 0.04% |
| Long sums | 99/100 | 99/100 | 1.17% | 1.17% |

A rejected line counts as deletion of every token. Commands and simple
scripts each count as one token. Source images are reused across composites
within a split. The LaTeX-OCR evaluation contains combinations of 64 images.
The test articles and validation images were excluded from fitting. An
earlier candidate was evaluated before adding font variation, so these
scores are development comparisons. The short-line result remained 711/746.
The original T7 benchmark remained at 35/159 development and verified
matches with the YAGF FastIMR helper. These results do not establish an
improvement on naturally occurring complex book equations.

## Scanned displays and resolution selection

The generator composes fractions, radicals, sums, integrals and nested
combinations from registered GTDB components. It uses real operators in
training, including fraction rules stretched from minus signs. For validation
and testing the source articles lack suitable radical and integral signs.
Those two glyphs use TeX in these splits. The terms and limits still come
from the respective held-out articles. Labels describe the ink, and the
equations need not be mathematically true.

The three training articles provide both the OCR and selector data. One
other article supplies development data and two more supply the test set.
The 2,800 training layouts yielded 8,624 leaf images from 2,717 displays
whose segmented structure matched the intended layout. The reader learns
to recognize these leaves. Structural parsing remains geometric.

The original PNGs in [IM2LATEX-100K](https://huggingface.co/datasets/yuntian-deng/im2latex-100k)
supply additional fraction arguments. Use the original configuration at
revision 7f4160699e3fedcb2b50cae2c2bc52ac152f59c9. Point IM2 at the directory
containing its train and val Parquet files. The extractor reads a single
fraction per image, checks each argument against the vocabulary, and
applies affine distortion, blur, ink spread, contrast changes and noise.
It produced 3,200 training crops from 994 formulas and 402 development crops
from 122 validation formulas. Only a subset of the dataset is supported.
Automatic segmentation can introduce label errors.

The teacher step sends generated **training** images to a user-specified
PaddleOCR-VL-1.6 endpoint. Use a trusted endpoint. For this run a Jetson
served the model over an SSH tunnel. The first 100 aligned formulas missed
by the original reader yielded 85 matches after removing delimiters, font
commands and spacing, and normalizing scripts. These contributed 295 extra
distorted crops with the original labels. Teacher disagreements have no
effect on the labels. Keep the teacher log with the run for repeatability.
Inference requires neither network access nor a teacher.

Install DuckDB in the training environment. Reuse GTDB, the extracted
pieces and the original display training directory described above. Set
TEACHER_URL to the chat completions URL. These commands replace the local
adapted weights and selectors.

~~~sh
export PYTHONPATH="$PWD/src"
out=build/layouts
models=src/fastimr/models
python training/scan_layouts.py "$GTDB" build/chains/pieces "$out"
python training/im2_fragments.py "$IM2/train-00000-of-00001.parquet" "$IM2/val-00000-of-00001.parquet" "$out"
python training/teach_layouts.py "$out" --url "$TEACHER_URL" --count 100
python training/train_layouts.py "$out" build/display "$models/adapted.onnx"
python training/train_selector.py "$out" build/chains/pieces "$models" --mode display
python training/train_selector.py "$out" build/chains/pieces "$models" --mode wide
python training/test_layouts.py
python training/benchmark_layouts.py "$out/dev" "$out/test"
python training/benchmark_chains.py build/chains/test build/chains/latex-test
~~~

The fit replays 12,280 TeX examples for a total of 24,399 crops per epoch.
The best of six epochs by average exact rate across the three development
sets was epoch two. Its unfiltered CTC scores were 955/1,354 on scan
fragments, 1,199/1,200 on TeX and 387/402 on distorted IM2LATEX. TeX
development strings can overlap training strings in this checkpoint score.

After freezing both readers, each selector fits a regularized pairwise
logistic regression on correct versus incorrect readings of the same crop.
Fresh training compositions supplied 3,288 fragments and 1,199 eligible
wide lines. Features include token confidence, view agreement, length loss
and resampling height. The original prediction skips retries at 0.9998
confidence or higher. For display fragments, retries use the adapted model
at heights 26, 24, 28 and 22. Wide lines use the wide reader at 28, 26, 24,
22 and 20. The output is always a whole candidate. If the original fragment
was rejected, at least three adapted views must agree and the assembled
display must score at least 0.95.

| Complete display | Previous exact | Updated exact |
| --- | ---: | ---: |
| Fraction | 44/100 | 76/100 |
| Radical | 56/100 | 83/100 |
| Radical in fraction | 39/100 | 78/100 |
| Sum | 27/100 | 68/100 |
| Integral | 20/100 | 54/100 |
| Sum of a fraction | 17/100 | 51/100 |
| Integral of a fraction | 14/100 | 52/100 |
| All | 217/700 | 462/700 |

On this development comparison the adapted model alone reached 469 exact
with 137 wrong and 94 rejected. Unrestricted selection reached 499 exact
with 185 wrong and 16 rejected. The deployed setting favors abstention on
unfamiliar notation and yielded 462 exact, 138 wrong and 100 rejected.
On T7 the unrestricted selector added twelve wrong readings. The guarded
version moved from 157 to 159 matches out of 446 scorable images and from
32 to 31 different readings, with two punctuation differences in both runs.
Old Scans moved from 3/62 to 4/62. The test articles were excluded from
training. Benchmark errors were inspected during development, so use fresh
pages for independent evaluation.

The earlier clean display benchmark reached 800/800 after accounting for a
detached integral tip. Direct line recognition reached 132/300 on GTDB
chains, 59/120 on LaTeX-OCR chains and 100/100 on clean wide algebra.
Token error on GTDB fell from 14.33% to 3.40%, largely because rejections
fell from 38 to two. Wrong full-line readings increased from 133 to 166.

## Whole-image 2D reader

### Architecture and local base export

The starting point is OpenDataLab's [UniMERNet small 2503](https://huggingface.co/opendatalab/PDF-Extract-Kit-1.0/tree/7f74df574f36014d56f800bae3f98852a2dbf896/models/MFR/unimernet_hf_small_2503)
and the [MinerU reference implementation](https://github.com/opendatalab/MinerU/tree/fbb1257/mineru/model/mfr/unimernet/unimernet_hf).
Keep the original checkpoint, tokenizer and reference code together with
their respective licenses. Only the newly fitted FastIMR block is bundled.

The pretrained vision transformer consumes a centered 192 × 672 grayscale
image with black padding. Each of its 126 spatial positions has 768 channels.
FastIMR reshapes them to a 6 × 21 grid, normalizes each position and reduces
the channels to 32. A 3 × 3 convolution exchanges features with neighboring
rows and columns. A zero-initialized projection adds the result back to the
original grid. The decoder attends to the entire adapted grid at every step.
This describes one window. The single-pass option uses one window for
the entire image. Recursive mode can run the same decoder on smaller
regions and use the existing fragment models.

The base export creates a static vision graph, a cross-attention projection
graph and an incremental decoder. It caches the eight layers of visual keys
and values once per crop. At each step the decoder also reuses previous
text keys and values. The exporter checks the vision grid, projections and
next-token logits against the PyTorch checkpoint, starting from empty history.
The decoder uses greedy selection with a limit of 256 tokens including EOS.
Confidence is the geometric mean of the selected non-EOS token probabilities.
It is not calibrated for whole-formula correctness.

For export or training use a separate Python 3.12 environment. The local
run used PyTorch 2.6.0 CPU, torchvision 0.21.0, transformers 4.57.3,
NumPy 1.26.4, OpenCV, Pillow, safetensors, ftfy, loguru, ONNX 1.17.0 and
ONNX Runtime 1.32.0. Use a trusted local MinerU checkout at the revision
above. Set MINERU to its root and WEIGHTS to the directory containing the
small 2503 checkpoint and tokenizer. The exporter checks their SHA-256
digests. It needs no network access.

~~~sh
export PYTHONPATH="$PWD/src"
export HF_HUB_OFFLINE=1
export FASTIMR_SPATIAL_DIR="$HOME/.local/share/fastimr/spatial-v1"
python training/export_spatial.py base "$MINERU" "$WEIGHTS" "$FASTIMR_SPATIAL_DIR"
python -m unittest discover -s tests -p test_spatial.py
~~~

### Adapting the spatial block

Set BOOKS to the local round2 directory from the YAGF UniMER crop study.
Its development folder contains images, rules.jsonl and views.json with
the train and development split assignments. The verified folder is only
used by the benchmark. LAYOUTS points at the output of scan_layouts.py.
For a different corpus, spatial_data.cache accepts an iterable of split,
group, image path and LaTeX tuples. Supply train and dev tuples and reserve
whole documents for independent testing.

~~~sh
out=build/spatial
python training/spatial_data.py "$MINERU" "$WEIGHTS" "$LAYOUTS" "$BOOKS" "$out/cache"
python training/train_spatial.py "$MINERU" "$WEIGHTS" "$out/cache" "$out/adapter.npz"
python training/export_spatial.py adapter "$out/adapter.npz" src/fastimr/models/spatial.onnx
python training/benchmark_spatial.py "$BOOKS/verified" "$out/verified.jsonl"
~~~

The fit used 24 reviewed crops, 24 UniMER examples and 56 scan composites.
Validation used 8 reviewed crops, 8 UniMER examples and 14 composites.
Only the residual block receives gradient updates. The loss is cross-entropy
of the next token conditioned on the known prefix. Validation loss selected
epoch two of three. Its teacher-forced token accuracy was 88.4%. This metric
includes LaTeX spacing and does not predict whole-formula accuracy.

### Old Scans Math development comparison

The test contains 62 hand-cropped formulas on ten pages from five books.
We excluded the verified crops from fitting and checkpoint selection.
Decoding and formatting errors were inspected during development. The
comparison uses KaTeX MathML with spacing nodes removed and final punctuation
preserved. The earlier helper result excludes RapidLaTeXOCR.

| Reader | Exact | Additional punctuation-only differences | Exact on 25 long formulas |
| --- | ---: | ---: | ---: |
| FastIMR display | 2 | 0 | 0 |
| YAGF FastIMR sequence | 4 | 2 | 0 |
| Archived UniMERNet small predictions | 13 | 15 | 4 |
| FastIMR spatial, single pass | 22 | 12 | 7 |

The remaining single-pass results included 20 different expressions, four that
failed KaTeX parsing and four abstentions. Long means at least 60 characters
in the reference. The archived results use a separate inference and
formatting pipeline. These comparisons cannot isolate the adapter's effect.
Median spatial inference took about three seconds per formula on the local
CPU with two ONNX threads. The test says nothing about page segmentation.

### Recursive spatial recognition

The current spatial reader keeps the grayscale input until recognition
finishes. It looks for full-height whitespace around baseline operators,
horizontal rules with ink on both sides, and pairs of vertical rules
around fully occupied cell grids. Adjacent fraction rules must remain
separate even when they lie on the same scan line. The reader chooses
a split near the middle and works down the resulting expression tree.
Every new crop comes from the source pixels. The vision grid and the
per-window token limit stay the same.

For a separable crop wider than twelve times its height, the reader
starts with the children. Otherwise it checks a global prediction for
missing structure or low confidence before retrying. It can reuse
the geometry and CTC display reader for clear isolated terms. Bypassing
the spatial decoder on a term requires a score of at least 0.99. Retrying
an uncertain output with a compatible layout requires at least 0.97. A tall
curved mark in front of a fraction can trigger a local check for a
dropped integral. This check can restore the integral alone and leaves
the transcription of its operands intact.

Determinants can contain 2–6 rows and 2–6 columns. The reader checks
the dimensions of an array prediction or reads the individual cells.
It checks separated digits independently because repeated digits can
collapse in a sequence model. A failed cell invalidates the entire
reconstruction. The reader limits work to four split levels, ten extra
spatial calls, and at most 48 cells per image. A failed reconstruction
falls back to the whole crop. Confidence on a combined result is the
lowest accepted child score. Scores from different models are not
calibrated against one another.

### Regression results for recursive windows

| Input | Whole crop exact | Recursive exact |
| --- | ---: | ---: |
| Old Scans Math, 62 verified formulas | 22 | 27 |
| Long subset of those scans, 25 formulas | 7 | 11 |
| First 40 reconstructed GTDB test layouts | 33 | 36 |
| 10 wide chains of reconstructed test layouts | 1 | 6 |

The comparisons use the same rendered MathML criterion as above. The
five additional book matches include an omitted integral, an equation
with nested fractions, and three determinant examples. Twelve results
still differ only by punctuation. We inspected the scans while developing
the rules. The two constructed tests share source articles and measure
transcription only. The generated equations need not be mathematically
true. The counts are development results and should be checked on more
books before estimating general accuracy. No weights changed. On the ten
wide examples we also tried a 0.97 threshold for bypassing spatial decoding.
It matched six, but missed one previously correct expression. The 0.99
setting preserved all previous exact readings across the three sets.
The timing of the benchmark runs varied with other CPU work.

Use a new output directory for each run. The chain generator reserves
the first 40 test layouts for short examples. It joins later roots and
fractions with equals signs until the crop exceeds a 12 to 1 aspect ratio.
Each output record includes the original source filenames. The benchmark
writes predictions and elapsed times for separate MathML scoring.

~~~sh
out=build/recursive-spatial
python training/spatial_chains.py "$LAYOUTS/test" "$out/chains"
python training/benchmark_spatial.py "$out/chains" "$out/chains-before.jsonl" --single-pass
python training/benchmark_spatial.py "$out/chains" "$out/chains-after.jsonl"
python training/benchmark_spatial.py "$BOOKS/verified" "$out/books-before.jsonl" --single-pass
python training/benchmark_spatial.py "$BOOKS/verified" "$out/books-after.jsonl"
~~~

## Inline alphabet classifier

Run the following command from the project root with the training
dependencies installed. The default font location is the MathJax OpenType
directory from Debian or Ubuntu. Pass --fonts to use another directory
with the same font files.

~~~sh
PYTHONPATH=src python training/train_alphabet.py
~~~

The trainer renders 207 glyph classes with Pillow, varies stroke width,
contrast, aspect ratio, tilt and resolution, and trains a small convolutional
network on 24 by 24 ink samples. The exported alphabet.onnx contains the
ordered label vocabulary. Inference uses the bundled weights only.
The classifier is a second opinion on short sequences. Its input contains
one glyph at a time, so it cannot determine the vertical role of a script
or whether a crop is prose. The inline reader checks both separately.
The tests in tests/test_alphabet.py use independent TeX rendering from
tests/data/alphabets.tex.

## Short superscripts and subscripts

Use the same MathJax font directory and training dependencies as the
alphabet classifier. From the project root run

~~~sh
PYTHONPATH=src python training/train_indices.py
~~~

The trainer generates up to 30,000 synthetic samples with single letters,
digits, primes, stars, negative digits and two-character combinations.
It varies spacing, stroke width, skew, blur, threshold and resolution.
No book images or book transcriptions enter this training set. The printed
epoch scores measure accuracy on the augmented training samples only.

The network fits each whole mark into a 20 by 32 pixel grid and predicts
two character positions with a blank for padding. The exported
`src/fastimr/models/indices.onnx` includes its ordered character set.
At inference the inline verifier checks the position and extent of the ink,
the base letter and the sequence candidate separately. It can leave a
prediction untouched even when the network has high confidence. For
example, a negative power needs a visibly separate horizontal minus.
`tests/test_indices.py` uses independent TeX samples and checks that
a baseline letter stays outside the preceding subscript. See
`tests/data/indices.tex` for the rendering commands.

## Greek letters and two-letter indices

Run the following command using the same training environment and MathJax
font directory as for the original index reader.

~~~sh
PYTHONPATH=src python training/train_indices.py --greek
~~~

This trains `src/fastimr/models/letters.onnx`. The generator attempts
16,000 isolated glyphs and 40,000 pairs, with mixed alphabets, repeated
letters and variable spacing. It discards empty crops. The bundled run
used 55,992 synthetic crops. The original index model and its training
command are unchanged. The new classifier has its own symbol table, so
the sequence model keeps its original token IDs.

Use pdfLaTeX with AMS fonts and geometry, and Poppler's pdftoppm, for
the independent rendering check. To compare two checkouts, run the
same evaluation script with each checkout's `src` on `PYTHONPATH`.

~~~sh
PYTHONPATH=src python training/evaluate_letters.py --seed 1874
PYTHONPATH=src python training/evaluate_letters.py --boundaries
~~~

The first command evaluates the default inline reader on TeX crops at
144, 192 and 240 dpi. Half are blurred and thresholded. It compares TeX
tokens, so the separator in `\mu i` matters. The development seed is 631.
The second seed, 1874, gave these counts after tuning. Some short terms
can recur. These are synthetic rendering results and do not estimate
accuracy on unseen books.

| Group | Before (a982807) | With letter verification |
|---|---:|---:|
| Greek bases | 27/36 | 35/36 |
| Greek arguments | 28/36 | 31/36 |
| Latin pairs | 40/64 | 50/64 |
| Greek pairs | 10/64 | 44/64 |
| Mixed pairs | 20/64 | 43/64 |
| Greek bases with Latin pairs | 18/64 | 39/64 |
| Latin controls | 57/64 | 57/64 |

The boundary check pairs 108 two-letter subscripts with 108 expressions
in which the last letter is on the baseline. This diagnostic was used to
tune placement. A false merge means that the entire output matches the
two-letter form when the image shows a separate baseline letter.

## Special symbols in composite formulas

The generator combines registered GTDB terms with individual scanned
operators. It varies spacing, resolution, blur and noise. The training,
development and test splits use three, one and two articles respectively.
Each image has a LaTeX target, operator boxes and source IDs in
`layouts.json`. These are transcription exercises and may be mathematically
false. Where the source collection lacks a large glyph, the layout builder
uses a TeX glyph and records its origin. Test radicals and integral signs
use this fallback. All the intervening operators come from scans.

Use the registered GTDB archive and the pieces and operators from
`scan_chains.py` and `scan_layouts.py` above. Extraction uses OpenCV and
Poppler. Training uses the MathJax OpenType fonts and PyTorch.

```sh
export PYTHONPATH="$PWD/src"
terms=build/chains/pieces
signs=build/special/signs
equations=build/special/equations
python training/special_scans.py "$GTDB" "$signs"
python training/complex_scans.py "$terms" build/layouts/operators "$signs" "$equations"
python training/train_special.py "$terms" "$signs" "$equations"
python training/benchmark_special.py "$equations/test" --signs "$signs" --save build/special/test.json
```

The generator produced 1,800 training, 180 development and 360 test
formulas. Training sampled the 7,180 marked operators in the training
formulas alongside single scanned glyphs, multi-character negatives and
rendered controls. The 159-class CNN trained for 16 epochs on 22,608
augmented examples. Training replaces `src/fastimr/models/special.onnx`.
The sequence and layout models retain their previous weights.

With known crop boundaries, the classifier read 1,101 of 1,111 isolated
test glyphs correctly. The full evaluation gives the reader only the image.
The operator column requires every special binary and relation symbol in
order. Exact matches require the entire LaTeX token sequence, ignoring
whitespace between tokens. Rejections count as misses in both columns.

| Test family | Images | Correct operator sequence | Exact formula | Rejected |
|---|---:|---:|---:|---:|
| Chains with 6–10 terms | 120 | 94 | 53 | 5 |
| Fractions and roots | 120 | 80 | 48 | 34 |
| Sums and integrals | 120 | 62 | 29 | 58 |
| Total | 360 | 236 | 130 | 97 |

The previous reader (`7b25f8b`) matched zero full formulas and zero
complete special-operator sequences in this targeted test. The older
benchmarks held steady at 132/300 scanned chains, 59/120 rendered chains
and 462/700 scanned layouts. These results measure recombined fragments.
Accuracy on complete book pages also depends on locating the formula,
retaining both ends and separating touching glyphs.

## Whole-formula training

The sequence reader in `formula.onnx` learns one LaTeX target per image.
A horizontal chain stays intact. For a stacked display the existing
2D parser places the limits, arguments and connecting symbols in reading
order on a single strip. Geometric markers anchor the CTC alignment for
braces, large operators and rules. The bidirectional LSTM sees the whole
strip. It learns the text and symbols across those boundaries. A wrong
geometric interpretation can still prevent a correct transcription.

The original special-symbol set above supplies 1,800 training formulas.
A second set mixes scanned arithmetic, equalities and special operators
and includes fractions inside denominators. A third set adds printed
letters and scripts to scanned structures. This improves coverage of
letters with few scanned examples. It uses DejaVu Serif and Liberation
Serif in regular, italic and bold weights. Each of the three sets adds
1,800 distinct training labels. Run from the project root after preparing
the special-symbol data above.

```sh
export PYTHONPATH="$PWD/src"
out=build/special
terms=build/chains/pieces
ops=build/layouts/operators
python training/complex_scans.py "$terms" "$ops" "$out/signs" "$out/mixed" --mixed
python training/complex_scans.py "$terms" "$ops" "$out/signs" "$out/variants" --variants --counts 1800 0 0
python training/train_formula.py "$out/equations" "$out/mixed" "$out/variants" --work "$out/fit"
python training/complex_scans.py "$terms" "$ops" "$out/signs" "$out/extra-special" --counts 0 0 300 --seed 9201
python training/complex_scans.py "$terms" "$ops" "$out/signs" "$out/extra-mixed" --counts 0 0 300 --seed 9201 --mixed
for name in equations mixed extra-special extra-mixed
do
    python training/benchmark_special.py "$out/$name/test" --save "$out/$name.json"
done
```

The trainer checks for article and formula overlap across splits. It
kept 5,090 of 5,400 training images (1,800 chains, 1,694 fractions and
roots, 1,596 calculus displays) and 358 of 360 development images.
It excludes crops when the parser cannot provide a compatible structure,
or the normalized sequence exceeds the length budget. The convolutional
layers from `adapted.onnx` stay frozen. Five epochs update the LSTM
and the enlarged CTC head. The best development exact-match rate minus
token error selected epoch three. Export replaces `src/fastimr/models/formula.onnx`
and checks ONNX predictions against PyTorch.

The reader checks four scales and requires agreement on at least two.
A chain retry must include the independently detected special operators
in order. The earlier reading takes priority if it already contains that
sequence. On stacked expressions the new model checks uncertain regions
only when there is a confirmed special operator between structures.

The table compares the full reader against `61f592e`. All rejections
count as misses. We inspected the first 720 examples during integration
and adjusted the rule for retaining existing readings. The final 600
were generated after that change. They use distinct combinations of
pieces from the same two held-out articles. No test images entered training.

| Set | Formulas | Exact before | Exact after | Wrong before | Wrong after | Blank before | Blank after |
|---|---:|---:|---:|---:|---:|---:|---:|
| Special operators | 360 | 130 | 140 | 133 | 162 | 97 | 58 |
| Mixed arithmetic | 360 | 87 | 155 | 192 | 168 | 81 | 37 |
| Fresh special operators | 300 | 113 | 121 | 109 | 129 | 78 | 50 |
| Fresh mixed arithmetic | 300 | 71 | 123 | 159 | 140 | 70 | 37 |
| Total | 1,320 | 401 | 539 | 593 | 599 | 326 | 182 |

The ordered special-operator sequence matched on 1,043 images, up from
779. Most exact gains came from mixed arithmetic. On the special-only
sets more attempts also meant more wrong answers. The test measures
recombined crops and does not establish accuracy on unseen book pages.

## Small glyphs

Train the 68-class detail classifier with the aligned scan pool used
for inline training. Install PyTorch, ONNX and the MathJax OpenType
fonts in addition to the reader dependencies. Use `--fonts` to specify
another directory containing the MathJax fonts.

```sh
PYTHONPATH=src python training/train_detail.py build/aligned --output src/fastimr/models/inline-detail.onnx
```

Only the training split of `pieces.json` supplies scanned ink. The trainer
mixes separated indices, isolated full-size symbols and rendered letters.
It varies stroke thickness, sampling position, resolution and contrast
before normalizing the input. The preview run used 4,012 isolated symbols
and 322 printed indices as source material for 24,364 training examples
including rendered letters. The model stores its class order in the ONNX
metadata. Inference checks it against `DETAIL_LABELS` before using the model.

### Book-specific glyph experiment

Run the offline experiment from the repository root with the aligned
GTDB scan pool, ONNX and the reader dependencies. The optional
`--budgets` flag repeats the full-resolution test with 10, 25, 50 and
100 reviewed examples, averaging ten seeded samples for each size.

```sh
PYTHONPATH=src python training/benchmark_book_glyphs.py build/aligned --budgets
```

The benchmark exposes the 432 features and 68 logits of the frozen
detail model in memory. It fits a separate linear correction for each
article and resolution. The reference labels on pages 1–3 simulate
review. Scoring uses later pages and excludes any glyph identical to
a reference after normalization. Only isolated letters and digits from
the development and test splits are eligible. The benchmark reports
exact matches, fixes and regressions as JSON lines. It leaves the
packaged model and normal recognition unchanged.

| GTDB article | Resolution | Reviewed | Evaluated | Original matches | Adapted matches | Fixes | Regressions |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ASENS_1997_367_384 | Original | 275 | 1,993 | 1,987 | 1,987 | 0 | 0 |
| BSMF_1970_165_192 | Original | 166 | 2,118 | 1,774 | 2,075 | 305 | 4 |
| ASENS_1997_367_384 | One sixth | 275 | 1,993 | 1,985 | 1,986 | 1 | 0 |
| BSMF_1970_165_192 | One sixth | 166 | 2,118 | 1,686 | 2,042 | 370 | 14 |

The table uses Pillow 10.2.0, NumPy 1.26.4 and ONNX Runtime 1.32.0.
Resizing with another Pillow version can change individual glyph scores.

At original resolution all gains came from the second article. Using
only 25 reviewed samples in that article yielded 127.6 fixes and 24.3
regressions on average. These results measure the glyph classifier
with known crop boundaries. The effect on full formulas and the value
of real user corrections remain unmeasured.

### DjVu crops and additional trainable layers

The offline generator uses DjVuLibre (`ddjvu` and `djvutxt`) and the FastIMR
reader dependencies. Choose DjVu books with word-level text and a mask
layer for the ink. For paper, use scans with a textured background layer.
The two lists can overlap. Bitonal pages alone usually supply no texture.

Run from the repository root with your own paths. The layer experiments
also use PyTorch, ONNX and ONNX Runtime. Use a fresh output directory for
each corpus.

```sh
export PYTHONPATH=src
python training/djvu_examples.py build/djvu --ink book.djvu --paper paper.djvu
python training/train_book_layers.py build/djvu build/heads --pool build/aligned
python training/train_book_layers.py build/djvu build/heads --indices-only
python training/benchmark_djvu.py build/djvu build/heads
python training/benchmark_djvu.py build/djvu build/heads --index-pool build/aligned
```

Omit `--pool build/aligned` and the last command if you have no GTDB pool.
Use `--train-pages` and `--test-pages` with space-separated page numbers
available in every input. Both foreground and background sources follow
the same split. The generator rejects repeated ink bitmaps and ambiguous
word segmentation. It checks alphanumeric labels with the alphabet model
and parentheses by shape. The resulting labels are weak supervision.

Each row in `pieces.json` contains a LaTeX target, image path, split,
book ID, character boxes in left/top/width/height order, ink sources
and paper patch. `sources.json` records their original page coordinates.
The `flat` directory holds matched white controls with identical ink,
scale and blur. The crops are recombinations of scanned glyphs.
Keep the source books, crops and trained weights local.

The training command freezes the 432-feature encoder and fits an additive
correction to its 68 logits. The three options use a linear map, one
64-unit hidden layer or two hidden layers of 64 and 32 units. Per-book
runs compare original glyphs alone, glyphs plus white controls and glyphs
plus textured composites. The shared index run uses only script positions
and pools the books to increase coverage of rare marks. All options use
the same AdamW schedule. Only the textured models are exported. Each
ONNX head takes `features` and `logits` from the detail classifier and
returns adjusted logits. The benchmark loads them in a separate reader.
The packaged reader and its original weights stay unchanged.

#### Development measurements

Five books supplied the ink and three supplied 288 paper patches. The
run used seed 874 and 2,400 training crops per book. Training pages were
31–39, 41, 59, 72, 82, 94 and 99. Evaluation pages were 51–56, 71, 73
and 93. The data contained 12,000 training and 2,400 evaluation images,
each with a matched white control. Figures below count correct readings.

| Evaluation | Original | One layer | Two layers | Three layers |
| --- | ---: | ---: | ---: | ---: |
| 1,600 complete DjVu composites, per-book heads | 1,120 | 1,133 | 1,133 | 1,128 |
| 1,600 known index boxes, per-book heads | 1,506 | 1,503 | 1,497 | 1,503 |
| 1,600 known index boxes, shared heads | 1,506 | 1,547 | 1,541 | 1,537 |
| 4,111 GTDB glyphs, original size, per-article heads | 3,761 | 4,100 | 4,098 | 4,096 |
| 4,111 GTDB glyphs, one sixth size, per-article heads | 3,671 | 4,105 | 4,104 | 4,089 |

The full reader gained only on single-character scripts. Calls and double
indices were unchanged. The shared linear head trained on white controls
scored 1,546 on the index boxes, one below the paper version. Most of the
gain came from pooling index examples. The GTDB experiment fits a separate
head on the first three pages of each article with simulated reviews and
paper augmentation. Its original-size linear control on white reached
4,099. The optimizer differs from the earlier linear experiment.

For a separate transfer check, the shared index heads used only DjVu
training examples. Among 366 GTDB formula crops at each resolution,
the segmentation step had to find two separate components with plausible
script geometry. The sample counts below reflect this filter.

| Scale | Eligible | Original | One layer | Two layers | Three layers |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 338 | 314 | 313 | 315 | 316 |
| One quarter | 330 | 316 | 310 | 310 | 313 |
| One sixth | 249 | 214 | 207 | 220 | 227 |

The three-layer model helped the smallest isolated marks but caused
regressions at quarter size. These checks cover known crops and do not
establish an improvement in whole-page OCR.

## Inline marks

Train the optional recovery pass with the same aligned training fragments
and special-symbol pieces used above. Use the training environment with
PyTorch, ONNX and the MathJax OpenType fonts. Run from the repository root.

```sh
PYTHONPATH=src python training/train_marks.py build/aligned build/signs \
    --teacher build/layouts --output build/marks.onnx
```

The `--teacher` argument is optional. It points at a layout corpus with
`train/layouts.json` and cached Jetson results from `teach_layouts.py`.
Only sources from teacher-confirmed training layouts are oversampled.
Training uses the original fragment labels. The inference package makes
no network requests. The six classes are prime, star, hat, bar, tilde
and other. Training composes printed bases with marks and applies small
rotations, blur, threshold changes, stroke damage and touching edges.

An optional `--nemotron path/to/ocr_6.jsonl` reads local transcriptions from
[NVIDIA Llama-Nemotron-VLM-Dataset-v1, ocr_6](https://huggingface.co/datasets/nvidia/Llama-Nemotron-VLM-Dataset-v1/blob/main/ocr_6.md).
This subset uses filtered and re-annotated DocLayNet pages. NVIDIA lists
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and the
[DocLay Community Data License](https://github.com/DS4SD/DocLayNet/blob/main/LICENSE).
The importer extracts isolated one- or two-character index patterns only.
It reconstructs them using separate training scans to create negative
controls for the mark detector. It ignores prompts, prose, detached
scripts, prices and compound words. No NVIDIA images or raw transcriptions
are bundled. Use only complete JSONL records.

The file `src/fastimr/models/marks.onnx` is loaded lazily. Test changes with
`PYTHONPATH=src python -m unittest discover -s tests` and compare the same
book crops and ordinary scripts before promoting a new checkpoint.

The bundled checkpoint used 15,922 compositions. A separate experiment
used the first 1,498 complete rows of NVIDIA's
[ocr_6.jsonl](https://huggingface.co/datasets/nvidia/Llama-Nemotron-VLM-Dataset-v1/blob/02a9a335f928092a8cd116a64aff334ea8ebcc16/ocr_6.jsonl).
It found 36 candidate patterns, 27 of which had all the needed training
glyphs, and added 432 ordinary-index controls. Both mark verifiers returned
25 correct readings on the same 211 book crops. With 798 rendered marked
letters at 115, 155 and 205 dpi, the bundled verifier recovered 436, and
the experiment recovered 435. Both abstained on all 570 ordinary controls.
These counts measure the recovery pass in isolation. Keep the NVIDIA
input optional until a broader trial shows an advantage.

## Printed inline math

`training/train_print.py` trains the shared print pass used by
`Reader("inline")`, `InlineVerifier.printed` and `BookReader`. The latter
fits a separate kernel ridge classifier using the frozen 576-dimensional
feature map and the reviewed pixels. Only the shared network is exported
to `src/fastimr/models/print.onnx`. Inference uses ONNX Runtime and NumPy.

The training run used 3,634 distinct glyph images checked against 55
DjVu pages from four books. It mixed these with 6,449 training pieces
from the aligned scans and special-symbol data, and 821 rendered
MathJax examples. It used 114,653 training instances across 279 classes
including a rejection class. Training changes scale, stroke thickness,
tilt, blur, threshold, small cracks, edge loss and paper noise. It retains
some examples at the original scan pitch.

### Train with your own reviewed scans

Use a separate set of pages for fitting book profiles and for evaluation.
Crop individual reviewed characters, including the actual small print.
Check Greek variants, typefaces, punctuation, and the dot of each i or j
against the source. Remove touching neighbors and mislabeled fragments.
Store tight grayscale crops with light ink on black. Create an
`index.json` array in the directory containing the crops. For example,

```json
[
  {"image": "a.png", "label": "a", "split": "train", "book": "A", "page": 2},
  {"image": "alpha.png", "label": "\\alpha", "split": "train", "book": "A", "page": 3}
]
```

The label is the printed glyph alone. The layout reader assigns its
position separately. See `fastimr._print.LABELS` for the vocabulary.
The other input directories contain `pieces.json` arrays with `image`,
`text` and `split` fields and dark ink on light paper, as used for
the scan and [special symbol](#special-symbols-in-composite-formulas)
training. All loaders take only rows marked `train`. Together the inputs
must cover every class. Keep each book's private crops and profiles local.

With the package dependencies, PyTorch, ONNX and the MathJax OTF fonts
installed, run from the checkout root.

```sh
PYTHONPATH=src python training/train_print.py reviewed aligned signs \
  --fonts /usr/share/fonts/opentype/mathjax --epochs 27 --seed 6493 --threads 2 \
  --save-training build/print-training \
  --output build/print.onnx
```

The training set used for the bundled weights is private. The command
trains the same architecture with the supplied images. The exported
network accepts batches of 24 by 24 ink images and outputs label scores
and frozen features. Inference checks the ordered label list stored
in the ONNX metadata before scoring any crops.

### Refine a shared print checkpoint

`--save-training` writes `train.pt` and `train-pixels.npz`. Keep both
private. Use the same alphabet and the same reviewed glyph format when
adding scans. The second pool can cover a subset of the alphabet.

```sh
PYTHONPATH=src python training/refine_print.py more-reviewed \
  build/print-training/train.pt build/print-training/train-pixels.npz \
  build/refined --focus --count 25500 --keep .55 --seed 18751 \
  --epochs 9 --lr .00030 --italic .32 --threads 2
```

This run mixes new examples with a fresh sample of earlier training
images each epoch. A frozen copy of the original network supplies soft
targets for replay images. `--focus` repeats a bounded number of difficult
examples. `--italic` controls the fraction of augmented glyphs that
receive an additional slant. `--teacher` can identify the original
checkpoint when continuing from a later epoch. Compare `print-N.onnx`
on separate pages and regression sets before replacing `print.onnx`.

The 0.7.0 checkpoint used 11,382 checked glyphs from three books
together with 3,634 earlier reviewed glyphs. For the next refinement,
`--previous` keeps these earlier examples in their own sampling pool.
Each epoch applies fresh distortions and uses both the earlier labels
and the frozen teacher on those examples. New scans contribute their
reviewed labels directly. Repeat `--typeface` to include additional local
fonts with mathematical symbols and lookalikes.

```sh
PYTHONPATH=src python training/refine_print.py new-glyphs \
  build/refined/epoch-7.pt build/print-training/train-pixels.npz \
  build/expanded --previous previous-glyphs --focus --count 32000 \
  --keep 1.3 --seed 326707 --epochs 7 --lr .00021 --italic .22 \
  --typeface /path/to/math-font.otf
```

The expanded training pool contains 18,367 checked glyphs, including
2,463 from 13 pages of a second book. The training metrics count individual
glyphs, while the recognition checks compare complete expressions.
Keep the scans and training files private.

### Train the letterform verifier

`train_variants.py` trains a small classifier for similar letters,
their weights and genuine text signs. Use the same reviewed directory
format as the print reader. Supply fonts with the required Unicode
coverage. Use `--script` for a dedicated script face where a plain Y
code point gives the calligraphic form. Include ordinary letters in the
training data so that a heavy scan still has plain alternatives.

```sh
PYTHONPATH=src python training/train_variants.py build/variants \
  --reviewed previous-glyphs --reviewed new-glyphs \
  --typeface /path/to/math-font.otf --typeface /path/to/roman.ttf \
  --bold /path/to/bold.ttf --bold-italic /path/to/bold-italic.ttf \
  --script /path/to/script.otf --count 510 --epochs 27 --seed 3307
```

Compare predictions on separate page and font sets, including genuine
`§ @ £ $ €` characters and plain variables. Copy the chosen
`variant-N.onnx` to `src/fastimr/models/variants.onnx`. Its label order
must match `_variants.LABELS`. The bundled model uses epoch 24.

### Calibrate inline review scores

Record one independently reviewed prediction per line in a JSONL file.
Use a book identifier in the page key. Give repeated views or alternate
decoders of the same crop the same page and ID. Include both correct
and incorrect results, sampled across the range of scores. For example,
these two readings could come from the same crop.

```jsonl
{"page":"book-a-12","id":"7","image":"crops/a7.png","latex":"x^{2}","confidence":0.93,"correct":true}
{"page":"book-a-12","id":"7","image":"crops/a7.png","latex":"x_{2}","confidence":0.92,"correct":false}
```

Paths are relative to the JSONL file. Use the original score on a 0 to
1 scale and the proposed LaTeX before editing. The optional
`verification` field accepts the YAGF helper's `book-glyphs` or `print`
tag. Fit and check scores on separate pages.

```sh
PYTHONPATH=src python training/calibrate_confidence.py reviews.jsonl \
  review.json --test other-pages.jsonl
```

The fit gives each crop equal total weight and regularizes small local
samples toward the bundled coefficients. Use `--from-scratch` to train
without that prior on a sufficiently large, representative collection.
The optional test rejects overlapping page IDs and reports mean squared
probability error (Brier score). Lower is better. Check the error rate
among the results you would accept without review as well. Fitting the
review score changes neither recognition weights nor acceptance thresholds.

### Fit a pair of layers per book

The [book API](../README.md#what-a-book-learns) fits these weights whenever
a `BookReader` is constructed. This needs only reviewed formula crops and
the packaged classifier. It works independently of shared model training.

* The input fit learns a regularized 576 by 576 residual on normalized
  24 by 24 ink. Its targets draw on similar, confident originals of
  the same class. Restored pixels stay within the valid ink range.
* The output fit maps normalized frozen features to a correction for each
  class. The target is the reviewed one-hot label minus a softened shared
  prediction. Each logit correction is bounded to ±3 before renormalizing.
  All classes remain available on a sparsely reviewed book.
* The two fits use ridge regression. Repeated normalized glyphs have one
  vote. Contradictorily labeled copies are excluded from layer fitting.
  Synthetic copies cannot meet the minimum count of original glyphs.

Use the same disjoint sets of reviewed and evaluation pages in all four
layer settings. Compare against both a shared reader and a book with
`layers="off"`. Include ordinary words as negative examples. These
checks separate the effect of the layers from the effect of adding
more visual references and measuring the script positions.

For inline evaluations use `Reader("inline").recognize_many(crops, book=book)`.
The lower-level `book.recognize(crop)` returns only the book's proposal.
The public reader also checks whether the crop contains math and can
fall back to the shared models on a weak book match.

### Four-book evaluation

The four books cover number theory, combinatorics, algebraic topology
and mathematical problems. Pages are disjoint across the following
groups. The same books supply both training and evaluation pages.

| Group | Pages | Checked samples |
| --- | ---: | ---: |
| Shared network | 55 | 3,634 individual glyphs |
| Book profiles | 82 | 689 glyphs or expressions |
| Saved inline requests used for development | 11 | 150 expressions |
| Other development pages | 13 | 190 expressions |
| Reserved evaluation pages | 21 | 160 expressions |

The last set contains 40 hand-transcribed, multi-glyph spans per book.
The references were fixed before testing the updated readers. The same
regions were evaluated at native DjVu resolution (300 or 400 dpi) and
downsampled to 150 dpi. Count each resolution separately. These are
selected inline formulas with known boundaries. They do not measure
whole-page detection, standalone equation quality or transfer to a new book.

The baseline was the inline reader at `418e546`. For the last column at
each resolution, a profile trained on that book's separate reference
pages reads the crop first. If it abstains, the updated inline reader
supplies the result. The previous profile implementation could use 53
of the 689 references. Its two predictions per resolution left the
baseline exact score unchanged.

| Book | Previous 150 | Updated 150 | Profile 150 | Previous native | Updated native | Profile native |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| s01 | 12 | 27 | 26 | 8 | 25 | 24 |
| s02 | 3 | 22 | 29 | 12 | 31 | 35 |
| s03 | 4 | 25 | 28 | 3 | 23 | 30 |
| s04 | 18 | 27 | 26 | 16 | 31 | 30 |
| Total out of 160 | 37 | 101 | 109 | 39 | 110 | 119 |

A match requires the entire formula, including punctuation. Scoring
ignores whitespace, spacing and delimiter sizing commands, braces around
single alphanumeric indices and common aliases for primes, ellipses,
arrows, inequalities and stars. With only whitespace removed, the three
scores are 37, 93 and 103 at 150 dpi and 39, 103 and 117 at native size.

At native size the profiles corrected 11 misses and changed two correct
readings to errors. They returned a reading on 103 crops, 88 of them
correct. At 150 dpi they corrected 12 misses and lost four. They returned
93 readings, 76 correct. The combined reader left 16 crops blank at
native size and 17 at 150 dpi. The largest gains came on s02 and s03.
Check a separate page before using a profile throughout a book.

Of the 160 spans, 101 contained a subscript or superscript. At native
size exact matches on these rose from 27 to 62 with the shared reader and
67 with profiles. At 150 dpi the counts were 19, 53 and 59.
