# Revised manuscript evidence

The [repository README](../../README.md#5-manuscript-tables-and-revision-evidence)
identifies all twelve manuscript tables and embeds Figures 1–5. The records
below preserve the original source splits. The added analyses reuse the
specified S, E, and H-Q panels and retain their reported scope and verdicts.

| Folder or file | Released records | Manuscript use |
|---|---|---|
| [sync/](sync/) | 1,800 marked-crop records, including true-coordinate raster and tile controls, with paired intervals | Table 2; positional diagnostic |
| [runtime_summary.json](runtime_summary.json) | Full-call timing quartiles and stage means for seven methods | Table 3 |
| [recovery/](recovery/) | 400 paired validation crops for each alignment rule, 48-bit reference/decoded words, and source-level Protocol S acceptance records | Table 5, Table 9, and Figure 3 acceptance counts |
| [external/](external/) | Stock-method decoding rows, uncropped E1/E2 controls, software metadata, and paired results | Table 10 |
| [jpeg/](jpeg/) | Initial 4:2:0 and crop-only rows, plus 4:4:4 and true-coordinate follow-up | Table 11 |
| [capacity/](capacity/) | Complete-block, pilot, and payload-slot support for 2,400 E2D0 records at true alignment | Spatial support diagnostic |
| [gap/](gap/) | Source-level counts for 1,886,009 blocks and perturbation summary | Projection and reconstruction diagnostic |
| [ausr_fidelity.csv](ausr_fidelity.csv) | Published metrics and their DOIs | Table 12 |

## Recount from released records

From the repository root, install `requirements.txt`, then run:

```bash
python tools/verify_release.py
```

This verifies SHA-256 digests, the historical H-Q analysis, the confusion
matrices and acceptance counts, paired synchronization intervals, external
benchmark, and the JPEG, support, and perturbation summaries. Archived
summaries retain their original script hashes. The release manifest identifies
the portable copies of those scripts in this checkout.

## Quantization at a lattice boundary

Section III-B derives the coefficient-change bound in exact arithmetic. The
reported runs use the released floating-point codec. With
`a = u = 277`, `b = 1`, `delta = 36`, and `eta = 2`, the first admissible
magnitude is 279. With floating-point inputs rounded to
`a = u = 277.00000000000006` by the Haar transform, the same rule selects
315. Both levels are on the bit-1 lattice and each satisfies the gap for
its input. The gap diagnostic checks the stored-coefficient pipeline. Its
half-unit cross-check recounts the two stability conditions from the same
projections.

## Replay selected analyses

All commands run from the checkout root. Generated records go to
`outputs/revision/` by default. Use an output directory outside the release
data if you override this default.

```bash
python tools/revision/check_support.py
python tools/revision/check_raster_oracle.py --images PATH_TO_WORK
python tools/revision/check_jpeg.py --images PATH_TO_WORK
python tools/revision/check_sampling_oracle.py --images PATH_TO_WORK
python tools/revision/verify_r2_gap.py --images PATH_TO_WORK --replacement PATH_TO_000000000139.jpg --traces PATH_TO_TRACES
```

`PATH_TO_WORK` contains hash-matched historical working PNGs in `ai/` and
`real/`. Their file names appear in the public Protocol S manifest and the
replay tools verify the hash relevant to each cohort. The perturbation replay
also requires the specified COCO replacement and the original Diagnostic B
NPZ traces. The release includes the recorded trace hashes and per-source
summaries.

For the post hoc stock-method comparison, install
`invisible-watermark==0.2.0` in the evaluation environment and follow the
[H-Q preparation guide](../../docs/REPRODUCIBILITY.md) to prepare the
hash-matched H-Q inputs and marked PNGs. Then run:

```bash
python tools/revision/benchmark_external.py
python tools/revision/control_external.py --marked PATH_TO_HQ_MARKED
python tools/revision/analyze_external.py --out outputs/revision/external
```

The benchmark uses the stock library settings and native size guard. The
full-image E1/E2 controls check the stored PNG hashes. Use the archived
software versions and JPEG backend when comparing a replay to the recorded
rows. The [figure notices](../../THIRD_PARTY_NOTICES.md#figure-image-sources)
identify the two displayed image examples.

The same prepared H-Q inputs and stored marked PNGs can rebuild Figure 2
with Matplotlib and Figure 5 with pdfLaTeX (standalone, TikZ, and TeX Gyre
fonts). Both tools check the PNG hashes and the recorded 48-bit outcomes:

```bash
python tools/revision/draw_figure2.py
python tools/revision/draw_figure5.py
```
