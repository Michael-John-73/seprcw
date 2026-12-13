# Third-party notices

The carrier follows the audited `dwtDct`/`maxDct.py` behavior of
[ShieldMnt/invisible-watermark](https://github.com/ShieldMnt/invisible-watermark).
The quantizer and transform behavior are explicitly attributed in the paper.
The upstream license is reproduced below; it does not license this repository's
independent contributions.

> MIT License
>
> Copyright (c) 2021 ShieldMnt
>
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.

NumPy, SciPy, OpenCV, PyWavelets, scikit-image, PyTorch, tqdm, and Matplotlib are
external dependencies and retain their respective licenses. They are not
vendored. IEEE template classes/fonts, the reference article, and author
photographs are not distributed here.

COCO source images retain the rights of their respective owners; the COCO
annotation license does not provide blanket image redistribution rights.
We acquire DiffusionDB from the pinned official Hugging Face shard.
Consult its dataset card for current terms and content warnings. The release
includes the selected figure panels described below.

## Figure image sources

- **Figure 2.** Doug Wertman, [National Train Day – May 11, 2013](https://www.flickr.com/photos/nanoprobe67/8727763435),
  [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/), via COCO val2017.
  The panels resize the photograph and show watermark insertion, the crop
  outline, and the cropped result.
- **Figure 5.** [DiffusionDB](https://huggingface.co/datasets/poloclub/diffusiondb)
  part-000002, image `66866306-05b5-4176-b264-ae99b650dec4.png`. The
  dataset card lists [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).
  The panels show the processed cover, watermark variants, and crops.
