"""R2.6 preliminary CPU diagnostic on a fixed Protocol E subset.

Supply --images with the exact ai/ and real/ Protocol E working inputs.
No images are exported.
"""
import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
import cv2
import numpy as np
import pywt

ROOT = Path(__file__).resolve().parents[2]
E = ROOT / "data/protocol_e"
RELEASE = ROOT / "data/revision" / "jpeg"
OUTPUT = ROOT / "outputs/revision" / "jpeg"
sys.path.insert(0, str(ROOT / "src"))
from paper_a import codec, compute, data

cv2.setNumThreads(1)
CFG = codec.CodecConfig(delta=36)
RULES = ("E1", "E2")
AREAS = (0.8, 0.5)
QFS = (0, 90, 70)  # zero labels uncompressed crops, never JPEG quality 0
STRATA = ("real", "ai")
SEED = 20261213
REPS = 10_000


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def locked_sample(images):
    roles = json.loads((E / "source_roles.json").read_bytes())["roles"]["test"]
    registry = json.loads((ROOT / "data/protocol_s/manifest.json").read_bytes())
    sources = {s["sample_id"]: Path(s["source_index_metadata"]["work_file"]).name for s in registry}
    keep = {}
    for domain in STRATA:
        pool = [x for x in roles if x["domain"] == domain]
        require(len(pool) == 300, "unexpected source pool")
        pool.sort(key=lambda x: hashlib.sha256(("R2-Q6|" + x["source_id"]).encode("ascii")).digest())
        for item in pool[:100]:
            sid = item["source_id"]
            path = images / domain / sources[sid]
            require(sha(path) == item["sha256"], f"source hash mismatch {sid}")
            keep[sid] = (domain, path)
    require(len(keep) == 200, "duplicate sources")
    with gzip.open(E / "test_rows.json.gz") as reader:
        raw = [x for x in json.load(reader) if x["source_id"] in keep and x["label"] == 1
               and x["method"] in ("E1D0", "E2D0") and x["area"] in AREAS]
    cases = {(x["source_id"], x["method"][:2], x["area"]): x for x in raw}
    require(len(raw) == len(cases) == 800, "unexpected or duplicate crop cases")
    for sid in keep:
        for area in AREAS:
            a, b = [cases[sid, rule, area] for rule in RULES]
            keys = ("top", "left", "width", "height", "reference_bits", "message", "domain")
            require(all(a[k] == b[k] for k in keys), "unpaired case")
            require(a["domain"] == keep[sid][0], "domain mismatch")
            require(a["reference_bits"] == cases[sid, "E1", 0.8]["reference_bits"], "payload changed")
    return keep, cases


def verify_sampling(buf):
    """Parse the JPEG header through the SOF marker and check each component."""
    require(buf[:2] == b"\xff\xd8", "missing SOI")
    pos = 2
    while pos + 4 <= len(buf):
        require(buf[pos] == 255, "malformed marker")
        marker = buf[pos + 1]
        length = int.from_bytes(buf[pos + 2:pos + 4], "big")
        require(length >= 2 and pos + length + 2 <= len(buf), "bad JPEG segment")
        if marker in (0xC0, 0xC1, 0xC2):
            payload = buf[pos + 4:pos + 2 + length]
            require(len(payload) == 15 and payload[5] == 3, "expected three components")
            require(tuple(payload[6::3]) == (1, 2, 3), "unexpected component order")
            require(tuple(payload[7::3]) == (0x22, 0x11, 0x11), "sampling differs from 4:2:0")
            return
        require(marker != 0xDA, "missing SOF")
        pos += length + 2
    raise ValueError("missing sampling information")


def receive(crop, q):
    if q == 0:
        return crop
    options = [cv2.IMWRITE_JPEG_QUALITY, q, cv2.IMWRITE_JPEG_SAMPLING_FACTOR,
               cv2.IMWRITE_JPEG_SAMPLING_FACTOR_420]
    ok, buf = cv2.imencode(".jpg", crop, options)
    require(ok, "encoding failed")
    verify_sampling(buf.tobytes())
    result = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    require(result is not None and result.shape == crop.shape, "JPEG decode size mismatch")
    return result


def score(pixels, original, q):
    # Only pixels, codec settings, and decoder choice enter the blind decision.
    bank = codec.collect(pixels, CFG, "search")
    decoded, _ = codec.baseline(bank, "D0")
    valid = bool(np.all(bank["counts"] > 0))
    est = tuple(int(k) for k in bank["offset"])
    reference = np.asarray(original["reference_bits"])
    errors = int(np.count_nonzero(decoded != reference))
    exact = int(valid and errors == 0)
    correct_phase = int(est == (original["top"] % 64, original["left"] % 64))
    # Retain deltas to the archived predictions, never exported message values.
    fields = dict(valid=int(valid), ER=exact, bit_errors=errors if valid else None,
                  phase_ok=correct_phase, estimated_y=est[0], estimated_x=est[1],
                  archived_bit_disagreements=None, archived_phase_match=None,
                  archived_ER_match=None)
    if q == 0:
        fields.update(archived_bit_disagreements=int(np.count_nonzero(decoded != original["predicted_bits"])),
                      archived_phase_match=int(est == (original["offset_y"], original["offset_x"])),
                      archived_ER_match=int(exact == original["er"]))
    return fields


def evaluate(keep, cases):
    rows = []
    for i, (sid, (domain, path)) in enumerate(keep.items(), 1):
        image = data.processed_image(path, {"data": {"max_side": 512, "min_side": 144}})
        bits = np.array(cases[sid, "E1", 0.8]["reference_bits"], dtype=np.uint8)
        require(bits.shape == (48,) and np.isin(bits, [0, 1]).all(), "bad payload")
        marked = {r: codec.png_roundtrip(codec.embed(image, bits, CFG, r, eta=2))[0] for r in RULES}
        for area in AREAS:
            case = cases[sid, "E1", area]
            y, x, h, w = [case[k] for k in ("top", "left", "height", "width")]
            crops = {r: np.ascontiguousarray(marked[r][y:y+h, x:x+w]) for r in RULES}
            require(all(c.shape[:2] == (h, w) for c in crops.values()), "out-of-range crop")
            for q in QFS:
                row = dict(source_id=sid, domain=domain, area=area, condition="crop" if q == 0 else f"Q{q}",
                           top=y, left=x, height=h, width=w)
                for rule in RULES:
                    values = score(receive(crops[rule], q), cases[sid, rule, area], q)
                    row.update({rule + "_" + k: v for k, v in values.items()})
                rows.append(row)
        if i % 25 == 0:
            print(f"Verified {i}/200 sources", flush=True)
    return rows


def summarize(rows):
    # Sample whole source pairs inside each domain with identical draws at
    # both areas and all quality factors. Each source has two equal-weight crops.
    ids = [sorted(set(x["source_id"] for x in rows if x["domain"] == d)) for d in STRATA]
    require([len(group) for group in ids] == [100, 100], "incomplete panel")
    rng = np.random.default_rng(SEED)
    draws = [rng.integers(0, 100, (REPS, 100), dtype=np.int32) for _ in ids]
    result, controls = {}, {}
    for label in ("crop", "Q90", "Q70"):
        batch = [x for x in rows if x["condition"] == label]
        require(len(batch) == 400, "condition count mismatch")
        result[label] = {}
        for area in (*AREAS, None):
            selected = [x for x in batch if area is None or x["area"] == area]
            by_id = {sid: [] for group in ids for sid in group}
            for x in selected:
                by_id[x["source_id"]].append(x["E2_ER"] - x["E1_ER"])
            require(all(len(v) == (2 if area is None else 1) for v in by_id.values()), "unpaired outcome")
            diffs = [np.array([np.mean(by_id[sid]) for sid in group]) for group in ids]
            boot = sum(delta[index].mean(axis=1) for delta, index in zip(diffs, draws)) * 50.0
            stats = {"n_sources": 200, "n_crops_per_method": len(selected),
                     "ER_difference_E2_minus_E1_pp": round(float(np.mean(diffs)) * 100, 6),
                     "ER_difference_nominal_95_percentile_pp": np.quantile(boot, [.025, .975]).round(6).tolist(),
                     "bootstrap_degenerate": bool(np.ptp(boot) == 0)}
            for rule in RULES:
                values = lambda key: [x[rule + "_" + key] for x in selected]
                valid = sum(values("valid"))
                errors = sum(v for v in values("bit_errors") if v is not None)
                stats[rule] = dict(exact=sum(values("ER")), ER=sum(values("ER")) / len(selected),
                                   valid=valid, erasures=len(selected) - valid,
                                   bit_errors=errors, valid_bits=48*valid,
                                   BER=errors / (48*valid) if valid else None,
                                   phase_correct=sum(values("phase_ok")),
                                   phase_rate=sum(values("phase_ok")) / len(selected))
                if area is None and label == "crop":
                    controls[rule] = dict(n=len(selected), archived_bits_match=sum(
                        v == 0 for v in values("archived_bit_disagreements")),
                        archived_mismatched_bits=sum(values("archived_bit_disagreements")),
                        archived_phase_match=sum(values("archived_phase_match")),
                        archived_ER_match=sum(values("archived_ER_match")))
            result[label]["pooled" if area is None else str(area)] = stats
    return result, controls


def image_run_args(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--images", type=Path, required=True, help="Directory containing ai/ and real/ working PNGs")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    return parser.parse_args()


def main():
    args = image_run_args(__doc__)
    require(not compute.cuda_enabled(), "CPU diagnostic only")
    keep, cases = locked_sample(args.images)
    print("Locked 200 hashes and verified 400 paired crop windows", flush=True)
    rows = evaluate(keep, cases)
    stats, controls = summarize(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    csv_path = args.output / "paired.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(
        status="Preliminary exploratory CPU feasibility diagnostic for Reviewer 2 comment 6",
        selection="Protocol E test, first 100 in each domain by ascending SHA-256 of ASCII R2-Q6|<source_id>",
        sample_sha256=hashlib.sha256("\n".join(sorted(keep)).encode("ascii")).hexdigest(),
        hashes_verified=len(keep), original_paired_crops=400, method_decodes=2*len(rows),
        sampling_420_SOF_verified=2*sum(r["condition"] != "crop" for r in rows),
        settings="E1 and E2 at delta 36, E2 eta 2. PNG round trip, original area 0.8 or 0.5 crop, then one JPEG pass at Q90 or Q70 or no compression. Full blind pilot search and D0, no resizing after cropping.",
        metrics="48-bit exact recovery over all cases, erasures count as failures. BER over complete outputs. Phase match compares the estimated and true crop origins modulo 64.",
        bootstrap=dict(reps=REPS, seed=SEED, method="Two-sided unadjusted percentile interval for paired ER difference in percentage points. Resample 100 source pairs per domain with replacement. Average within source over selected areas. Equal domain weights. A degenerate interval cannot establish equivalence."),
        limitations="Exploratory subset of a previously examined test set. Equal step sizes, no post-JPEG quality matching or new FPR calibration. No JPEG-only or reverse-order arm. CPU controls are compared against archived Protocol E predictions.",
        versions={"python": sys.version.split()[0], "numpy": np.__version__, "PyWavelets": pywt.__version__,
                  "opencv": cv2.__version__, "jpeg": next(line.strip() for line in cv2.getBuildInformation().splitlines() if "JPEG:" in line)},
        sha256={p.name: sha(p) for p in [Path(__file__), csv_path, E / "source_roles.json", E / "test_rows.json.gz",
                ROOT / "src/paper_a/codec.py", ROOT / "src/paper_a/legacy_codec.py", ROOT / "src/paper_a/data.py"]},
        archived_control_check=controls, results=stats)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"controls":controls, "pooled":{k:v["pooled"] for k,v in stats.items()}}, indent=2))


if __name__ == "__main__":
    main()
