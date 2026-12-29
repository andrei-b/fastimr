# FastIMR

FastIMR turns a small image of inline math into ranked LaTeX readings. It runs on
the CPU and specializes in distinctions such as `x^{2}` versus `x_{2}`. The
Python package includes the six ONNX models used for inference. It works offline
after installation, without YAGF, a GPU or a training framework.

## Install from source

Use Python 3.10 or later in a virtual environment.

```sh
git clone https://github.com/andrei-b/fastimr.git
cd fastimr
python -m pip install .
```

## Read a crop

Give the reader one short expression per image, with dark ink on a light or
transparent background. Keep the whole base and script in the crop.

```python
from fastimr import Reader

reader = Reader()
result = reader.recognize("expression.png")
if result is not None:
    print(result.latex, result.confidence)
    for candidate in result.alternatives:
        print(candidate.latex, candidate.confidence)
```

Reuse the reader to avoid loading the models again. Both methods accept image
paths and Pillow images. `reader.recognize_many([image1, image2])` returns a
list in input order.

## Command line

```sh
fastimr first.png second.png
```

The command prints a JSON array with one result per input. Each result includes
`latex`, `confidence`, `math_score` and `alternatives`. Blank or excessively wide
crops, crops with a math score below 0.90 and crops with no usable reading return
`null` in JSON or `None` in Python. Missing or unreadable files raise an error.

The math score measures whether the crop contains mathematics. Confidence scores
rank readings and can be high even for incorrect answers. Review ambiguous
characters such as `1`, `i` and `l` before using the output.

## Scope and model origins

FastIMR supports Latin and Greek letters, digits, common operators and a single
level of subscripts or superscripts. Page segmentation, book-specific correction,
stacked fractions, matrices and long equations are outside its scope.

The inference code and six model files come from
[YAGF](https://github.com/andrei-b/YAGF/tree/253288e7dbed0b49681ac6f042780d13e0a972cc)
by Andrei Borovskii. The [training and evaluation notes](https://github.com/andrei-b/YAGF/blob/253288e7dbed0b49681ac6f042780d13e0a972cc/docs/benchmarks/inline-math-reader.md)
describe the training data, model architecture and limitations of the benchmarks.
This package provides standalone inference. The training scripts remain in
[YAGF's tools directory](https://github.com/andrei-b/YAGF/tree/253288e7dbed0b49681ac6f042780d13e0a972cc/tools).

## Tests

After installation, run `python -m unittest discover -s tests -v` from the checkout.
The tests generate small example crops in memory and exercise CPU inference.

## License

FastIMR follows YAGF's [GNU GPL version 3 or later](LICENSE).
