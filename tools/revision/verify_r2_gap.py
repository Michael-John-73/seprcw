"""Verify the distortion bound and post-reconstruction errors for Protocol E.

Supply --images, --replacement and --traces to replay the original audit.
Only the summary and the source-level CSV in --output are written.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import cv2
import numpy as np
import pywt

ROOT = Path(__file__).resolve().parents[2]
cli = argparse.ArgumentParser(description=__doc__)
cli.add_argument("--images", type=Path, required=True, help="Directory containing ai/ and real/ working PNGs")
cli.add_argument("--replacement", type=Path, required=True, help="COCO val2017 image 000000000139.jpg")
cli.add_argument("--traces", type=Path, required=True, help="Archived Diagnostic B NPZ traces")
cli.add_argument("--output", type=Path, default=ROOT / "outputs/revision" / "gap")
args = cli.parse_args()
sys.path.insert(0, str(ROOT / "src"))
from paper_a import codec

DELTA, ETA = 36, 2
# Strict inequalities exclude equality. This tolerance guards against floating
# point noise. We independently verify both rules on the ideal half-unit grid.
TOL = 1e-9
FOLLOW = ROOT / "data/followup"
NAMES = ("blocks", "reselected", "hard_bit_errors", "uniform_pass", "realized_pass",
         "uniform_reselected", "uniform_hard_bit_errors", "realized_reselected", "realized_hard_bit_errors")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def verify_file(path, digest):
    check(hashlib.sha256(path.read_bytes()).hexdigest() == digest, f"SHA-256 mismatch: {path}")


def inputs():
    inventory = read_json(ROOT / "data/protocol_s/manifest.json")
    files = {r["sample_id"]: args.images / r["domain"] / Path(r["source_index_metadata"]["work_file"]).name
             for r in inventory}
    sources = read_json(FOLLOW / "input_manifest.json")["diagnostic_B"]
    rows = [r for r in read_json(FOLLOW / "diagnostic_B_rows.json") if r["rule"] == "E2" and r["area"] == 1]
    records = {r["source_id"]: r for r in rows}
    check(len(sources) == len(rows) == len(records) == 600, "Expected 600 unique source rows")
    check(set(records) == {s["source_id"] for s in sources}, "Source set mismatch")
    for source in sources:
        key = source["source_id"]
        row = records[key]
        image = args.replacement if source["historical_split"] == "replacement_for_size_error" else files[key]
        yield source, row, image, args.traces / Path(row["trace"]).name


def audit(source, row, image_file, trace_file):
    sid = source["source_id"]
    verify_file(image_file, source["sha256"])
    verify_file(trace_file, row["trace_sha256"])
    check(row["delta"] == DELTA and row["eta"] == ETA, sid + " parameter mismatch")
    image = cv2.imread(str(image_file), cv2.IMREAD_COLOR)
    h, w = image.shape[:2]
    scale = min(1.0, 512 / max(h, w))
    if scale < 1:
        image = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    check(image.shape[:2] == (row["height"], row["width"]), sid + " full-image shape mismatch")
    cfg = codec.CodecConfig(delta=DELTA)
    bits = np.unpackbits(np.frombuffer(bytes.fromhex(row["message"]), dtype=np.uint8))
    blocks = codec.carrier(image, cfg)[-1].copy()
    pos, c, u = codec.selected(blocks)
    marked = codec.embed(image, bits, cfg, "E2", eta=ETA)
    reloaded, _ = codec.png_roundtrip(marked)
    received = codec.carrier(reloaded, cfg)[-1]
    cur, co, _ = codec.selected(received)
    fixed = np.take_along_axis(received, pos[..., None], -1)[..., 0]
    hard = np.abs(co) % DELTA > DELTA / 2
    # Require exact CPU agreement with the historical CUDA index and bit traces.
    pilot, pbit, msg, _, _ = codec.legacy._pattern(cfg)
    tile = np.empty(64, dtype=np.uint8)
    tile[pilot], tile[msg] = pbit, bits
    rr, cc = np.indices(pos.shape)
    target = tile[(rr % 8) * 8 + cc % 8]
    with np.load(trace_file, allow_pickle=False) as trace:
        expected = {"written_index": pos, "received_index": cur, "original_magnitude": np.abs(c),
                    "original_gap": np.abs(c) - u, "read_max_magnitude": np.abs(co),
                    "read_written_magnitude": np.abs(fixed), "maximum_hard": hard,
                    "written_hard": np.abs(fixed) % DELTA > DELTA / 2, "target_bit": target}
        for name, measured in expected.items():
            check(np.array_equal(trace[name], measured), f"{sid} trace mismatch for {name}")
    # Intended LL vector after projection, before synthesis and RGB conversion.
    q = codec.project_magnitude(np.abs(c), u, target, DELTA, ETA)
    gap = q - u
    np.put_along_axis(blocks, pos[..., None], np.where(c >= 0, q, -q)[..., None], -1)
    eps = np.max(np.abs(received[..., 1:] - blocks[..., 1:]), axis=-1)
    move = np.abs(q - np.abs(c))
    changed = cur != pos
    error = hard != target
    check(abs(changed.mean() - row["rank_change"]) < 1e-14, sid + " rank mismatch")
    check(np.all(gap >= ETA) and np.all(move < DELTA + ETA), sid + " theoretical bound violation")
    uniform = eps + TOL < min(ETA / 2, DELTA / 4)
    realized = eps + TOL < np.minimum(gap / 2, DELTA / 4)
    # On integer-valued U input the exact one-level Haar LL is half the 2x2 sum.
    check(np.allclose(eps, np.rint(eps * 2) / 2, rtol=0, atol=TOL / 4), sid + " LL grid mismatch")
    check(np.allclose(gap, np.rint(gap * 2) / 2, rtol=0, atol=TOL / 4), sid + " gap grid mismatch")
    check(np.array_equal(uniform, np.rint(eps * 2) < 2), sid + " uniform criterion mismatch")
    check(np.array_equal(realized, np.rint(eps * 2) < np.minimum(np.rint(gap * 2) / 2, DELTA / 2)),
          sid + " adaptive criterion mismatch")
    check(not ((changed | error) & (uniform | realized)).any(), sid + " failure under sufficient conditions")
    counts = [eps.size, changed.sum(), error.sum(), uniform.sum(), realized.sum(),
              (uniform & changed).sum(), (uniform & error).sum(),
              (realized & changed).sum(), (realized & error).sum()]
    rec = {"source_id": sid, "domain": source["domain"], **dict(zip(NAMES, map(int, counts))),
           "reselection_rate": float(changed.mean()), "archived_reselection_rate": row["rank_change"],
           "epsilon_median": float(np.median(eps)), "epsilon_p95": float(np.quantile(eps, .95)),
           "epsilon_max": float(eps.max()), "projection_change_max": float(move.max()),
           "gap_min": float(gap.min())}
    return eps.ravel(), rec


def main():
    results = [audit(*item) for item in inputs()]
    eps, records = zip(*results)
    eps = np.concatenate(eps)
    counts = np.array([[r[n] for n in NAMES] for r in records], dtype=np.int64)
    fractions = counts[:, 1:] / counts[:, 0, None]
    summary = {
        "setting": "Protocol E, E2, Delta=36, eta=2, uncropped PNG, payload and pilot blocks",
        "versions": {"python": platform.python_version(), "opencv": cv2.__version__,
                     "numpy": np.__version__, "pywavelets": pywt.__version__},
        "verified_source_and_trace_hash_pairs": len(results),
        "verified_full_image_trace_fields_per_source": 9,
        "epsilon": "Maximum absolute coefficient difference over 15 eligible positions between the intended projected and reanalyzed LL vectors.",
        "uniform": "epsilon + tolerance < min(eta/2, Delta/4)",
        "realized": "epsilon + tolerance < min((q2-u)/2, Delta/4)",
        "boundary_tolerance": TOL,
        "half_unit_cross_check": "Exact agreement for both pass masks after rounding epsilon and realized gap to the nearest half unit.",
        "hard_bit_errors": "Errors in the single bit at each received maximum before voting, including pilots.",
        "pooled_counts": dict(zip(NAMES, counts.sum(0).tolist())),
        "pooled_percentage": dict(zip(NAMES[1:], (100 * counts[:, 1:].sum(0) / len(eps)).tolist())),
        "mean_source_percentage": dict(zip(NAMES[1:], (100 * fractions.mean(0)).tolist())),
        "pooled_epsilon_quantiles": dict(zip(["median", "P90", "P95", "P99", "max"],
                                             np.quantile(eps, [.5, .9, .95, .99, 1]).tolist())),
        "largest_observed_projection_change_float64": max(r["projection_change_max"] for r in records),
        "smallest_realized_gap": min(r["gap_min"] for r in records),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "gap_by_source.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    text = json.dumps(summary, indent=2, allow_nan=False)
    (args.output / "gap_summary.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
