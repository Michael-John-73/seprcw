# SEPRCW - Stable Embedding and Pilot-Guided Recovery of Cropped Block Watermarks

Cropping disrupts bit-to-block correspondence, while image reconstruction can
change which coefficient is read even after correct alignment. We investigate
these two failure mechanisms separately: **pilot-guided correspondence** restores
alignment, and **selection-stable embedding** preserves the coefficient used to
recover each bit.

We provide the implementation, evaluation records, dataset manifests, tables,
and figures for the paper

> **Stable Embedding and Pilot-Guided Recovery of Cropped Block Watermarks**

These materials accompany the revised IEEE Access manuscript. We evaluate
learned decoder pooling alongside four simpler alternatives under fixed E2
embedding and alignment.

<img src="docs/assets/paper_figure1.png" alt="Paper Figure 1: integrated embedding and recovery path" width="100%">

**Figure 1.** Integrated recovery path with a worked coefficient example and
illustrative thumbnails. All pooling alternatives use the same aligned observations.

<img src="docs/assets/paper_figure2.png" alt="Figure 2: cover photograph, E2 encoding, crop, pilot search, and recovered 48-bit word" width="100%">

**Figure 2.** Measured E2D0 recovery from a 362 × 204 crop of a 512 × 288
COCO cover. Pilot search estimates the crop phase as (20, 56) modulo 64;
D0 recovers all 48 bits. Photograph by [Doug Wertman](https://www.flickr.com/photos/nanoprobe67/8727763435)
([CC BY 2.0](https://creativecommons.org/licenses/by/2.0/)), adapted by resizing,
watermarking, outlining the window, and cropping.

## 1. Research question and method

We distinguish a positional failure from an observation failure. A crop can
change the origin and width of the block grid, assigning observations to the
wrong message bits. Even with correct correspondence, reconstruction and storage
can change the largest-magnitude coefficient selected within a block.

| Component | What we do | What the comparison isolates |
|---|---|---|
| Repeated payload/pilot tile | Repeat 48 payload bits and 16 pilot cells in an 8-by-8 tile | Shared carrier for correspondence and recovery |
| Pilot-guided alignment | Search 4096 phases using pilot observations, without true crop coordinates | Positional recovery after cropping |
| Selection-stable embedding | Place the written coefficient above its strongest competitor with a magnitude gap | Coefficient-selection stability |
| Controlled pooling | Hold E2 and alignment fixed while comparing D0-D4 | Any incremental decoder-pooling benefit |

**Embedding rules:** E0 = floor insertion; E1 = nearest-lattice insertion;
E2 = magnitude-gap-constrained insertion.

**Decoding rules:** D0 = hard decoding; D1 = soft pooling; D2 = histogram pooling;
D3 = learned reliability; D4 = fitted-affine control.

We do not treat successful alignment as proof of exact payload recovery, or
successful acceptance as proof that all recovered bits are correct.

## 2. Evaluation design

| Evaluation | Research question | Sources and comparison |
|---|---|---|
| Protocol S | Does positional search recover cropped correspondence? | Test 600; fixed embedding; raster, fixed-phase tiles, blind search, and alignment oracle |
| Protocol E | Does stable insertion improve recovery, and does learned pooling add a gain? | Training 200, validation 200, calibration 600, test 600; insertion and decoder controls |
| Follow-up A | Which strengths meet the mean-quality comparison rule? | Quality-only selection on 200 validation sources |
| Diagnostic B | Does reading recorded insertion indices change recovery? | Protocol E test 600; same true alignment; privileged, not blind |
| H-Q | Does the fixed mean-quality comparison retain a positive recovery difference? | 848 previously unused sources; fixed E1/E2 strengths 36/16 |
| External system comparison | How do two stock transform-domain systems decode the same 48-bit messages under the fixed H-Q crop windows? | The same 848 H-Q sources; stock dwtDct and dwtDctSvd, E1D0, and E2D0 |
| JPEG diagnostic | How does one JPEG pass after cropping affect recovery and phase agreement? | 200 Protocol E test sources; Q90 and Q70 with 4:2:0 sampling, followed by exploratory 4:4:4 and true-alignment checks |

We analyze these panels separately rather than pooling source counts or
inferential claims. We specified H-Q after examining the Protocol E results; it
was not preregistered for that experiment. We fixed its protocol on unused
sources before observing any confirmation outcome.

The Protocol E comparison uses step 36 and a constrained gap of 2. Its retained
areas are 1.0, 0.8, 0.5, and 0.25, with 0.8/0.5 primary. In H-Q, we compare
E1D0 and E2D0 with a separate blind search for each method at areas 0.8/0.5.

## 3. Synchronization and embedding results

| Evaluation | Result | Interpretation |
|---|---|---|
| S, test 600 | Blind tile search 56.9167%; raster 0%; true-coordinate raster 55.8333% | H1/H2 PASS; H3 INCONCLUSIVE. True-coordinate raster is a post hoc control. |
| E, test 600 | E2D0 1191/1200 (99.25%); E2D3 1184/1200 (98.6667%) | No additional learned-decoder advantage; formal E verdicts WITHHELD |
| A, validation 200 | E1 step 36: 214/400; E2 step 16: 396/400 | Development, not independent confirmation |
| B, E test 600 | E1 oracle max/written index: 728/1196 of 1200 | Same true alignment; not blind recovery |

In Protocol E, we reduced the mean coefficient-index reselection rate, the
fraction of blocks whose selected coefficient index changes after storage, from
**46.789209% to 0.037376%**. The strong hard-decoding result and the absence of an
incremental D3 advantage support a scoped embedding-stability interpretation,
not general learned-decoder superiority. We also observed a distortion cost
at equal quantization steps, motivating the separate quality-controlled comparison.

<img src="docs/assets/paper_figure3.png" alt="Figure 3: Protocol S paired effects and false-acceptance bounds" width="60%">

**Figure 3.** Protocol S paired effects and false-acceptance bounds. The paired
effect requirements in the figure are met. The H3 verdict stays inconclusive
because the false-acceptance bounds cross the 1% threshold.

<img src="docs/assets/paper_figure4.png" alt="Figure 4: Protocol E exact recovery across retained areas, by embedding rule and decoder" width="60%">

**Figure 4.** Retained-area sensitivity on 600 Protocol E test sources.
Panel (a) compares the embedding rules with D0. Panel (b) holds E2 fixed and
compares pooling rules on an expanded vertical scale.

## 4. Quality-controlled confirmation

We selected E1/E2 strengths of 36/16 using validation quality alone, before
measuring recovery at that pair. We then evaluated the fixed comparison on
**848 previously unused sources: 424 photographs and 424 generated images**.
We performed the H-Q confirmation on **CPU**; the released code, results, and
recorded environment correspond to that run.

**Table 8. H-Q confirmation.** [Analysis and confidence interval](data/hq/analysis.json).

| H-Q method | Strength | Mean PSNR (dB) | Mean SSIM | Blind exact recovery |
|---|---|---|---|---|
| E1D0 | 36 | 38.975026 | 0.973238781 | 957/1696 (56.426887%) |
| E2D0 | 16 | 39.102813 | 0.973645160 | 1686/1696 (99.410377%) |

We obtained a source-paired recovery difference of **42.983491 percentage
points**, with a nominal stratified 95% interval of **[39.976415, 45.990566] pp**.
Mean PSNR and SSIM gaps were **0.127787 dB** and **0.000406378**, within the fixed
0.25 dB / 0.005 tolerances.

We found support for H-Q because both mean-quality criteria were met and the
recovery-difference lower endpoint exceeded zero. We used 10000 source-paired,
stratum-preserving bootstrap draws with weights 0.5/0.5. We do not claim exact
finite-sample coverage. The actual interval half-width was 3.007075 pp, slightly
above the 3 pp planning target; we did not extend the sample after observing
outcomes.

A crop/method row is not an independent source.

<img src="docs/assets/paper_figure5.png" alt="Figure 5: blind decoding of the same H-Q crop under E1 and E2 at fixed strengths" width="100%">

**Figure 5.** Measured H-Q example from the DiffusionDB cohort. Both decoders
estimate (11, 24) modulo 64. E1D0 makes one error at bit 19; E2D0 recovers all
48 bits. See [image provenance](THIRD_PARTY_NOTICES.md#figure-image-sources).

## 5. Manuscript tables and revision evidence

ER is the fraction of crops whose entire 48-bit payload is recovered exactly.
BER is the fraction of individual payload bits decoded incorrectly.

<details>
<summary>Table 1. Evaluation settings of Protocols S and E</summary>

| Item | Protocol S | Protocol E |
| --- | --- | --- |
| Components | Raster/tile assignment and positional information | E0/E1/E2 projection and D0–D4 pooling |
| Quantization step | 48 | 36; selected gap 2 |
| Payload | Fixed public 48-bit word | Role-disjoint 48-bit pools |
| Image processing | Native working images; no evaluation resize | Short-side preparation, max side 512, min side 144 |
| Training / validation | Score fit 200 / validation 200 | Decoder and score fit 200 / validation 200 |
| Calibration / test | 600 / 600 | 600 / 600 |
| Retained areas | 1.0, 0.8, 0.5 | 1.0, 0.8, 0.5, 0.25 |
| Calibration level | 0.01 | 0.002 |
| Effect intervals | 98.333%; three-hypothesis family | Nominal 99.33%; six contrasts, family error 0.04 |
| Source-level false-acceptance allocation | 0.05/3 | 0.01/7 |

[Protocol S configuration](data/protocol_s/config.json) · [Protocol E lock](data/protocol_e/evaluation_protocol_lock.json)

</details>

<details>
<summary>Table 2. Protocol S exact recovery across retained areas</summary>

| Method | 1.0 (reference) | 0.8 | 0.5 | Primary mean |
| --- | --- | --- | --- | --- |
| `raster` | 0.6217 | 0.0000 | 0.0000 | 0.0000 |
| `raster_oracle` | 0.6217 | 0.5833 | 0.5333 | 0.5583 |
| `tile_fixed` | 0.6367 | 0.0017 | 0.0017 | 0.0017 |
| `tile_search` | 0.6367 | 0.5983 | 0.5400 | 0.5692 |
| `tile_oracle` | 0.6367 | 0.5983 | 0.5400 | 0.5692 |

Exact-recovery fractions for 600 marked sources. The primary mean weights areas 0.8 and 0.5 equally. The true-coordinate raster diagnostic uses the original row stride and is post hoc.

[Coordinate diagnostic](data/revision/sync/summary.json) · [Original trial rows](data/protocol_s/test_raw.csv.gz)

</details>

<details>
<summary>Table 3. Protocol E primary recovery and full-call timing</summary>

| Method | Exact / 1,200 | ER (%) | Median (ms) |
| --- | --- | --- | --- |
| E0D0 | 456 | 38.0000 | 3.6639 |
| E1D0 | 725 | 60.4167 | 3.6547 |
| E2D0 | 1191 | 99.2500 | 3.6563 |
| E2D1 | 1192 | 99.3333 | 3.6381 |
| E2D2 | 1195 | 99.5833 | 3.6871 |
| E2D3 | 1184 | 98.6667 | 4.1023 |
| E2D4 | 1191 | 99.2500 | 3.6698 |

Timing medians come from the manuscript’s controlled full-call benchmark.

[Primary recovery counts](data/revision/recovery/table9_recovery.csv) · [Full-call timing summary](data/revision/runtime_summary.json)

</details>

<details>
<summary>Table 4. Protocol E paired effects (nominal 99.33% intervals)</summary>

| Contrast | Difference (pp) | Interval (pp) | Formal verdict |
| --- | --- | --- | --- |
| E1 − E2 coefficient-index reselection | 46.751833 | [46.410237, 47.113062] | withheld |
| E2D3 ER − E2D0 ER | -0.583333 | [-2.000000, 0.666667] | withheld |
| E2D3 ER − E2D1 ER | -0.666667 | [-2.000000, 0.583333] | withheld |
| E2D3 ER − E2D2 ER | -0.916667 | [-2.250000, 0.250000] | withheld |
| E2D3 ER − E2D4 ER | -0.583333 | [-2.000000, 0.666667] | withheld |
| E2D3 ER − E0D0 ER | 60.666667 | [55.333333, 65.889167] | withheld |

The analysis uses 600 sources and 10,000 source-paired draws. Formal verdicts are withheld because the study adopted no positive practical margins.

[Paired effect analysis](data/protocol_e/test_analysis.json) · [Source-level differences](data/protocol_e/source_paired_differences.json)

</details>

<details>
<summary>Table 5. Protocol E validation alignment comparison</summary>

| Alignment rule | Correct phase | Exact | ER (%) |
| --- | --- | --- | --- |
| Pilot correlation | 398/400 | 395/400 | 98.75 |
| Spectral correlation | 396/400 | 393/400 | 98.25 |

Both alignment rules use E2D3 on the same 400 crops at retained areas 0.8 and 0.5.

[Alignment table CSV](data/revision/recovery/table5_alignment.csv) · [Paired observations](data/revision/recovery/alignment.csv.gz)

</details>

<details>
<summary>Table 6. Protocol E stored-image quality before cropping</summary>

| Rule | Mean PSNR (dB) | Minimum PSNR (dB) | Mean SSIM | Minimum SSIM |
| --- | --- | --- | --- | --- |
| E0 | 37.7523 | 26.5990 | 0.964603 | 0.868390 |
| E1 | 38.7426 | 26.6347 | 0.971810 | 0.877151 |
| E2 | 36.0616 | 26.4876 | 0.948948 | 0.815051 |

[Quality analysis](data/protocol_e/test_analysis.json)

</details>

<details>
<summary>Table 7. Follow-up B oracle index diagnostic</summary>

| Rule | Retained area | Maximum-index exact | Written-index exact |
| --- | --- | --- | --- |
| E1 | 0.8 | 385/600 | 599/600 |
| E1 | 0.5 | 343/600 | 597/600 |
| E1 | Primary | 728/1200 | 1196/1200 |
| E2 | 0.8 | 598/600 | 598/600 |
| E2 | 0.5 | 595/600 | 595/600 |
| E2 | Primary | 1193/1200 | 1193/1200 |

Both columns use the same true alignment. The written-index column also uses recorded insertion indices.

[Diagnostic B observations](data/followup/diagnostic_B_rows.json)

</details>

See [Table 8](#4-quality-controlled-confirmation) for the fixed H-Q confirmation above.

<details>
<summary>Table 9. Payload-bit confusion matrices and exact recovery</summary>

| Panel | Method | N00 | N01 | N10 | N11 | BER (%) | Exact / total | ER (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S | `raster` | 9759 | 15441 | 12707 | 19693 | 48.8681 | 0/1,200 | 0.00 |
| S | `tile_fixed` | 10620 | 14580 | 13638 | 18762 | 48.9896 | 2/1,200 | 0.17 |
| S | `tile_search` | 19836 | 5364 | 11 | 32389 | 9.3316 | 683/1,200 | 56.92 |
| S | `tile_oracle` | 19836 | 5364 | 11 | 32389 | 9.3316 | 683/1,200 | 56.92 |
| E | `E0D0` | 21399 | 7409 | 90 | 28702 | 13.0191 | 456/1,200 | 38.00 |
| E | `E1D0` | 28198 | 610 | 4751 | 24041 | 9.3073 | 725/1,200 | 60.42 |
| E | `E2D0` | 28755 | 53 | 85 | 28707 | 0.2396 | 1,191/1,200 | 99.25 |
| E | `E2D1` | 28765 | 43 | 81 | 28711 | 0.2153 | 1,192/1,200 | 99.33 |
| E | `E2D2` | 28772 | 36 | 30 | 28762 | 0.1146 | 1,195/1,200 | 99.58 |
| E | `E2D3` | 28765 | 43 | 38 | 28754 | 0.1406 | 1,184/1,200 | 98.67 |
| E | `E2D4` | 28755 | 53 | 63 | 28729 | 0.2014 | 1,191/1,200 | 99.25 |
| H_Q | `E1D0` | 39339 | 1145 | 7325 | 33599 | 10.4044 | 957/1,696 | 56.43 |
| H_Q | `E2D0` | 40469 | 15 | 80 | 40844 | 0.1167 | 1,686/1,696 | 99.41 |

N01 counts reference zeros decoded as ones. N10 counts reference ones decoded as zeros. Each panel uses its own protocol at retained areas 0.8 and 0.5.

[Confusion matrices CSV](data/revision/recovery/table9_recovery.csv) · [Paired 48-bit words](data/revision/recovery/payloads.csv.gz)

</details>

<details>
<summary>Table 10. Post hoc system comparison on the 848 H-Q sources</summary>

| Method | Step | 1.0 / 848 | 0.8 / 848 | 0.5 / 848 | All exact / 1,696 | Common exact / 1,660 | Common BER (%) | Mean PSNR (dB) | Mean SSIM |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `dwtDct` | 36 | 407 | 0 | 0 | 0 | 0 | 49.5959 | 37.8984 | 0.965695 |
| `dwtDctSvd` | 36 | 845 | 0 | 0 | 0 | 0 | 48.7600 | 37.9086 | 0.974137 |
| `E1D0` | 36 | 537 | 520 | 437 | 957 | 945 | 10.3652 | 38.9750 | 0.973239 |
| `E2D0` | 16 | 841 | 842 | 844 | 1,686 | 1,651 | 0.1155 | 39.1028 | 0.973645 |

The uncropped control is separate. All-crop ER counts native decoder refusals as failures. Common-crop BER uses the 1,660 crops accepted by the stock decoders’ size guard. Stock methods use their defaults. Mean-quality matching applies to E1D0 and E2D0.

[Benchmark analysis](data/revision/external/summary.json) · [External per-source rows](data/revision/external/rows.jsonl)

</details>

<details>
<summary>Table 11. Exact recovery, bit errors and phase after crop and JPEG</summary>

| Condition | Blind exact / 400 | Blind BER (%) | Phase match / 400 | Oracle exact / 400 | Oracle BER (%) |
| --- | --- | --- | --- | --- | --- |
| Crop only | 240 / 399 | 8.92 / 0.07 | 399 / 400 | — | — |
| 4:2:0, Q90 | 0 / 0 | 46.27 / 50.12 | 49 / 0 | 0 / 0 | 40.51 / 66.45 |
| 4:2:0, Q70 | 0 / 0 | 49.07 / 49.49 | 4 / 0 | 0 / 0 | 44.68 / 58.10 |
| 4:4:4, Q90 | 106 / 207 | 15.52 / 11.38 | 387 / 347 | 106 / 208 | 15.51 / 9.46 |
| 4:4:4, Q70 | 4 / 0 | 29.78 / 49.26 | 262 / 2 | 4 / 0 | 28.08 / 65.36 |

Each pair is E1 / E2. Oracle columns supply true alignment. The 4:4:4 arm and oracle are post hoc. Dashes denote unevaluated settings.

[Initial JPEG diagnostic](data/revision/jpeg/summary.json) · [Sampling and true-alignment follow-up](data/revision/jpeg/sampling_oracle.json)

</details>

<details>
<summary>Table 12. Published fidelity under the original AuSR protocols</summary>

| Method | Embed PSNR (dB) | Tampered area | Restore PSNR (dB) |
| --- | --- | --- | --- |
| [AuSR1](https://doi.org/10.1016/j.jksuci.2022.02.009) | 45.57 | 50% | 27.64 |
| [AuSR2](https://doi.org/10.1016/j.compeleceng.2022.108207) | 45.91 | 10% | 38.11 |
| [AuSR3](https://doi.org/10.1016/j.jksuci.2023.101755) | 46.20 | 10% | 39.10 |
| [AuSR4](https://doi.org/10.1016/j.jfranklin.2026.108754) | 46.22 | 10% | 40.04 |

These publications report image embedding and restoration fidelity. AuSR3 restoration uses USC-SIPI. Blind 48-bit payload recovery is outside the reported AuSR tasks.

[Literature measurements and sources](data/revision/ausr_fidelity.csv)

</details>

The [spatial support audit](data/revision/capacity/summary.json) uses 16 pilot
slots and 48 payload slots per tile, a 25% pilot overhead. At correct alignment,
a 64 × 64 aligned region covers every slot once. A 71 × 71 region gives the
same geometric coverage at any crop offset. Reliable blind recovery also
depends on phase estimation and correct bit votes.

The [perturbation audit](data/revision/gap/gap_summary.json) finds zero
reselection and pre-vote bit errors among blocks satisfying the uniform
condition (700,577 of 1,886,009) or the realized-gap condition (1,794,793 of
1,886,009). The counts describe uncropped Protocol E PNGs under the stated
projection and perturbation criteria.

## 6. Interpretation and limits

- We found support for insertion stability at the specified mean-quality
  point, not perceptual equivalence or superiority at all strengths.
- We did not establish an incremental learned-decoder advantage.
- Protocol S uses an internal split, and we examined its source images during
  exploratory development. Neither the S nor the E panel is independent
  external validation. H-Q uses previously unused sources from the same dataset
  collections, not a new generator or external domain.
- The same-alignment insertion-index oracle helps diagnose selection
  instability but does not replace the blind-recovery results.
- We withhold the formal Protocol E verdicts because we did not adopt
  practical-effect margins.
- Zero constrained-method false accepts in the Protocol E test panel give an
  adjusted upper bound of 1.085908%, **not** certification at 1%. H-Q adds no
  acceptance calibration or false-acceptance guarantee.

## 7. Research data

We release numerical measurements, source identifiers, and selected manuscript
figure panels. No image generator is trained by this project.

| Material | Released evidence |
|---|---|
| Photographs and generated images | Official COCO val2017 and DiffusionDB identifiers; H-Q uses the pinned DiffusionDB part-000002 archive |
| H-Q inputs | 848 source IDs, raw/prepared/pixel hashes, message assignments, and crop boxes |
| H-Q outputs | 3392 decoding rows and 1696 quality measurements |
| Protocol S/E | Stored calibration/test measurements, configurations, selections, and analyses |
| Follow-ups | Validation A quality/recovery records and diagnostic B oracle records |
| Revised manuscript | [Alignment, confusion matrices, external benchmark, spatial support, perturbation audit, JPEG, and AuSR bibliography](data/revision/README.md) |

We excluded the 2000 historical working sources and nine ineligible or duplicate
candidates before H-Q recovery evaluation. These checks do not prove semantic
or prompt-group independence. Provider links, archive revision/checksum, and
acquisition instructions are in the [dataset guide](data/README.md).

## 8. Reproducibility resources

The paper explanation and findings are presented above. Installation, workflow
stages, and verification commands are supporting materials:

- [Reproduction guide](docs/REPRODUCIBILITY.md): detailed workflow boundaries
  and the existing H-Q CPU reproduction procedure.
- [Dataset guide](data/README.md): official image acquisition and exact hashes.
- [Revision data guide](data/revision/README.md): released rows, offline
  recounts, and input requirements for image-level replay.
- [Release manifest](data/release_manifest.json): public-file checksums and
  original evidence hashes.

<details>
<summary>GPU environment and installation for original Protocol E</summary>

The original E production workflow uses CUDA for transforms, packed phase
search, pooling, training, and bootstrap computation. This environment does
not describe the existing H-Q CPU experiment.

| Item | Recorded Protocol E environment |
|---|---|
| GPU | NVIDIA RTX 4090, 24 GB |
| Python | 3.11.11 |
| PyTorch | 2.5.1+cu124 |
| CUDA | 12.4 |
| Numerical precision | FP32 features; AMP and TF32 disabled |
| Training | AdamW; learning rate 0.001; at most 30 epochs; early-stopping patience 5 |

Create and activate a separate environment, then install:

```bash
python -m venv .venv
# Activate .venv using your platform's command.
python -m pip install -r requirements.txt
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
```

The dependency list supports the public verification tools; the recorded
environment and configuration snapshots identify the original experiment.
Installing these packages alone does not recreate its data intake, fitted
models, calibration, or seals.

</details>

<details>
<summary>Repository layout and original GPU workflow</summary>

```text
src/paper_a/                  Embedding, decoding, CUDA computation, training, audits
iscipt/                      Synchronization implementation
run_embedding.py             Protocol E stage entry point
run_sync.py                  Protocol S stage entry point
configs/embedding/           Protocol E configuration snapshots
configs/synchronization/     Protocol S configuration snapshots
tools/verify_release.py       File checksums and separate numerical recount
tools/make_figures.py         Figure from released H-Q measurements
tools/revision/               Revision recounts and experiment replay tools
tests/                       Regression and release-interface checks
data/protocol_s/              Original synchronization evidence
data/protocol_e/              Original embedding/decoding evidence
data/followup/                Validation A and diagnostic B evidence
data/hq/                     Fixed-cohort confirmation records and provenance
data/revision/               Revision diagnostics, benchmark rows, and table exports
docs/                        Project page source and detailed reproduction guide
```

| Stage | Entry point or command | Scope |
|---|---|---|
| Environment and input checks | `run_embedding.py --config CONFIG preflight` | CUDA availability, inputs, and configuration |
| Projection verification | `run_embedding.py --config CONFIG math-check` | Finite-lattice mathematical checks |
| Preparation and development | `prepare`, `cache`, `pilot`, `develop`, `controls-audit` | Role-assigned sources, models, and validation |
| Detector fitting and design | `detector-fit`, `power`, `lock-design`, `freeze` | Training-role fits and recorded design |
| Calibration and evaluation | `calibrate`, `evaluate --split test`, `analyze --split test` | Frozen thresholds and test measurements |
| Recount and audit | `recount --split test`, `audit` | Separate checks of stored results and integrity |

This table identifies stages, not an unconditional one-command reproduction.
Stage prerequisites and recorded role assignments remain necessary.

For a fresh workflow, copy `configs/embedding/runpod.template.json` to a new
local configuration. Set `paths.dataset_root`, `paths.input_csv`, and a **new**
`paths.run_root` for the original intake and role assignments. Keep
`training.device` set to `cuda`. Run the initial checks:

```bash
python -u run_embedding.py --config PATH_TO_NEW_CONFIG.json preflight
python -u run_embedding.py --config PATH_TO_NEW_CONFIG.json math-check
```

The production runner requires an available CUDA device and reports START/END
events and stage progress. These checks do not rerun training or certify a new
experiment. We preserve historical thresholds, model selections, and seals
with their original runs rather than transferring them to changed experiments.

</details>

<details>
<summary>Verify the released measurements</summary>

```bash
python tools/verify_release.py
python -m unittest discover -s tests -p "test_*.py" -v
python tools/make_figures.py
```

These commands check file digests, recalculate recovery and quality summaries
from released records, verify the revision diagnostics, and generate a
standalone descriptive H-Q figure.
The commands do not execute a new image experiment or repeat the GPU training
trajectories. The reproduction guide retains the separate fixed-cohort H-Q
procedure.

</details>

## 9. Provenance and rights

We replaced local machine paths with portable references in public JSON exports.
The release manifest records public-file hashes separately from original
frozen-evidence hashes. Original lock hashes do not authenticate transformed
exports byte-for-byte. Git line-ending conversion is disabled to preserve
released file bytes across platforms.

Figures 2 and 5 contain attributed examples from COCO and DiffusionDB.
Obtain source collections separately under the providers' terms. Dataset
archives, standalone marked files, prompts, credentials, and IEEE templates
are excluded from this release.

No public reuse license has been selected for the original contributions.
See [LICENSE_STATUS.md](LICENSE_STATUS.md) and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
