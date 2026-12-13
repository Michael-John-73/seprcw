"""Draw the end-to-end E2D0 example from recorded H_Q pixels and decisions."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
CASE = "2e2bcbe0e457e346e98ee950"
PILOT_SLOTS = (5, 33, 37, 1, 51, 23, 19, 55, 53, 17, 49, 39, 21, 3, 35, 7)
PILOT_BITS = "1000110011011100"
WIDTH, HEIGHT = 177.53, 82
INK, MUTED, TEAL, BORDER, SHADE = "#132F43", "#475B68", "#006960", "#A1B6C0", "#EDF3F5"


def verified_pixels(paths, expected_sha):
    """Return RGB values from the first verified copy of the stored PNG."""
    for path in paths:
        if path.is_file():
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha:
                raise ValueError(f"Incorrect image hash: {path}")
            with Image.open(path) as source:
                return np.asarray(source.convert("RGB"))
    raise FileNotFoundError(paths)


def build(repo, output):

    def records(name):
        rows = json.loads((repo / "data/hq" / f"{name}.json").read_text("utf-8-sig"))
        return [r for r in rows if r["source_id"] == CASE]

    source, = records("cohort")
    quality, = (r for r in records("quality") if r["rule"] == "E2")
    row, = (r for r in records("rows") if r["rule"] == "E2" and r["area"] == 0.5)
    cover = verified_pixels([repo / "datasets/hq" / source["path"]],
                            source["sha256"])
    marked = verified_pixels([repo / "outputs/hq_release_validation" / quality["marked_path"]],
                             quality["marked_sha256"])
    h, w = cover.shape[:2]
    y, x, ch, cw = (row[k] for k in ("top", "left", "height", "width"))
    crop = marked[y:y + ch, x:x + cw]
    payload = f'{int(row["message"], 16):048b}'
    prediction = "".join(map(str, row["predicted_bits"]))
    phase = tuple(row["phase"])
    shift = tuple((-p) % 8 for p in phase)
    tile_phase = tuple((p + s) // 8 for p, s in zip(phase, shift, strict=True))
    # Verify the conditions stated in the paper and reported in the experiment.
    assert source["dataset"] == "COCO val2017" and source["original_source_file"] == "000000030675.jpg"
    assert marked.shape == cover.shape == (288, 512, 3) and crop.shape == (204, 362, 3)
    assert row["delta"] == quality["delta"] == 16 and row["message"] == quality["message"]
    assert (y, x, ch, cw) == (84, 56, 204, 362)
    assert row["phase_matches_origin"] and phase == (y % 64, x % 64) == (20, 56)
    assert row["coverage_valid"] and row["ER"] == 1 and row["BER"] == 0
    assert prediction == payload and len(prediction) == 48

    with plt.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42,
                         "mathtext.fontset": "dejavusans"}):
        fig = plt.figure(figsize=(WIDTH / 25.4, HEIGHT / 25.4))
        ax = fig.add_axes((0, 0, 1, 1))
        ax.set(xlim=(0, WIDTH), ylim=(HEIGHT, 0), aspect="equal")
        ax.axis("off")

        def label(x, y, value, *, size=8.4, color=INK, bold=False, ha="left", mono=False):
            ax.text(x, y, value, fontsize=size, va="center", ha=ha, color=color,
                    fontfamily="DejaVu Sans Mono" if mono else "DejaVu Sans",
                    fontweight="bold" if bold else "normal")

        def rule(a, b, color=BORDER, width=0.55):
            ax.plot((a[0], b[0]), (a[1], b[1]), color=color, lw=width, zorder=3)

        def arrow(a, b, color=TEAL):
            ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", linewidth=0.85,
                                        mutation_scale=8, color=color, shrinkA=0, shrinkB=0))

        def photo(pixels, x, y, scale):
            ph, pw = pixels.shape[:2]
            ax.imshow(pixels, extent=(x, x + pw * scale, y + ph * scale, y),
                      interpolation="none", zorder=1)

        cover_x, marked_x, crop_x = 0.4, 62.6, 124.8
        top, scale = 9.0, 51.5 / w
        label(cover_x, 3.1, "(a) Cover image", size=9.5, bold=True)
        label(marked_x, 3.1, "(b) E2 watermark insertion", size=9.5, bold=True)
        label(crop_x, 3.1, "(c) Received crop", size=9.5, bold=True)
        photo(cover, cover_x, top, scale)
        photo(marked, marked_x, top, scale)
        photo(crop, crop_x, top + (h - ch) * scale / 2, scale)
        for stroke, line_width in (("#152F44", 1.7), ("white", 0.9)):
            ax.add_patch(Rectangle((marked_x + x * scale, top + y * scale),
                                   cw * scale, ch * scale, fill=False, ec=stroke,
                                   linewidth=line_width, zorder=4))
        arrow((54.2, 24), (60.5, 24))
        arrow((116.4, 24), (122.8, 24))
        label(cover_x, 42.0, f"COCO photograph  |  {w} × {h} px", color=MUTED)
        label(marked_x, 42.0, r"$\Delta=16$, $\eta=2$  |  outlined crop window", color=MUTED)
        label(crop_x, 42.0, f"{cw} × {ch} px  |  50% target area", color=MUTED)
        rule((0.4, 47.1), (177.1, 47.1))

        label(0.4, 51.5, "Repeated payload and pilot tile", size=9.1, bold=True)
        pilot = dict(zip(PILOT_SLOTS, PILOT_BITS, strict=True))
        data = iter(payload)
        for i in range(64):
            bit = pilot[i] if i in pilot else next(data)
            gx, gy = 0.4 + (i % 8) * 2.88, 56.8 + (i // 8) * 2.88
            ax.add_patch(Rectangle((gx, gy), 2.88, 2.88,
                         facecolor=TEAL if i in pilot else SHADE, edgecolor="white", linewidth=0.4))
            label(gx + 1.44, gy + 1.44, bit, size=6.9, ha="center",
                  color="white" if i in pilot else INK)
        for yy, color, description in ((60, SHADE, "48 payload bits"), (66, TEAL, "16 fixed pilots")):
            ax.add_patch(Rectangle((26.1, yy - 1.4), 2.9, 2.8, facecolor=color, edgecolor=BORDER, lw=0.35))
            label(30.2, yy, description)
        label(26.1, 74.4, "Repeated across blocks", size=7.9, color=MUTED)

        rule((60.4, 49.1), (60.4, 79.7))
        label(64.5, 51.5, "(d) Pilot-guided alignment", size=9.5, bold=True)
        label(64.5, 57.9, "Compare up to 4,096 candidates")
        label(64.5, 63.7, f"Winning pixel shift       {shift} px")
        label(64.5, 69.2, f"Winning tile phase      {tile_phase} blocks")
        label(64.5, 75.7, f"Origin {phase} mod 64 px", color=TEAL, bold=True)

        arrow((115.8, 66.2), (122.4, 66.2))
        label(crop_x, 51.5, "(e) D0 hard-vote decoding", size=9.5, bold=True)
        label(crop_x, 59.2, "Embedded   " + row["message"], mono=True)
        label(crop_x, 65.6, "Recovered  " + f"{int(prediction, 2):012X}", mono=True)
        label(crop_x, 75.7, "48 of 48 bits correct", color=TEAL, bold=True)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, metadata={"Title": "Measured E2D0 recovery on a COCO photograph",
                                      "CreationDate": None, "ModDate": None})
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Root of the seprcw checkout")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/revision/figure2.pdf")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    build(args.root.resolve(), args.output)
