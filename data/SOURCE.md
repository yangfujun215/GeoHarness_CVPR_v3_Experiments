# Provenance

FormalGeo7K v1, Zhang et al., FormalGeo project. Source dataset index at https://github.com/FormalGeo/FormalGeo/blob/main/datasets.json and conversion at https://huggingface.co/datasets/SunnyLin/FormalGeo7k_v1 . The datasets.json entry for v1 and conversion metadata identify the dataset as MIT. The separate upstream software repository carries GPL-3.0. No upstream solver code is bundled. Problem sources include Geometry3K, GeoQA, GeoQA+ and online resources. This study keeps only the 3,004 matching input records and references, and 128 diagrams for the pilot. The CVPR extension under cvpr/experiments also retains all 2,410 test diagrams from the same conversion.

To regenerate the extracts, install pyarrow and run from the project root.

```bash
curl -fL 'https://huggingface.co/datasets/SunnyLin/FormalGeo7k_v1/resolve/c2e1b47ef73f9b748acda2829c250e985260ffe7/data/train-00000-of-00001.parquet' -o data/formalgeo.parquet
python3 src/prepare.py
python3 src/vision.py prepare
```

The script verifies SHA-256 e6c90dddc1822e54396d07616e3bb7cab805f46924ee53e79704711f4d460dcc before extraction. Upstream solution traces are excluded from task inputs.

Dataset attribution: FormalGeo project (Zhang et al.) and SunnyLin (Parquet conversion), retaining original source attributions. MIT text follows for the dataset records as marked in the two metadata sources.

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
