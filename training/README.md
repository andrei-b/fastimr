# Single-line equation reader

The line reader normalizes ink to a height of up to 26 pixels on a 32-pixel
canvas. It selects a width of 64 to 384 pixels in steps of 64. Width buckets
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
against PyTorch for all six widths in batches of two. The training scripts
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
