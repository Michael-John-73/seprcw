"""Post hoc JPEG diagnostic. Supply the same --images as check_jpeg.py.

Inputs and source preparation are shared with check_jpeg.py. The released primary
diagnostic is the comparison reference. Only sampling_oracle.* outputs are written.
"""
import csv
import json
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

sys.dont_write_bytecode = True
import check_jpeg as base
from check_jpeg import cv2, np, codec, CFG, RELEASE, RULES, AREAS, require, sha

FIELDS = ("valid", "ER", "bit_errors", "phase_ok", "estimated_y", "estimated_x")


def receive_444(crop, q):
    """Require standard three-component 4:4:4 in every encoded frame."""
    options = [cv2.IMWRITE_JPEG_QUALITY, q, cv2.IMWRITE_JPEG_SAMPLING_FACTOR,
               cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]
    ok, buf = cv2.imencode(".jpg", crop, options)
    require(ok, "JPEG encoding failed")
    raw = buf.tobytes()
    require(raw[:2] == b"\xff\xd8", "missing SOI")
    pos = 2
    while pos + 4 <= len(raw):
        require(raw[pos] == 255, "malformed marker")
        marker = raw[pos + 1]
        length = int.from_bytes(raw[pos + 2:pos + 4], "big")
        require(length >= 2 and pos + length + 2 <= len(raw), "bad JPEG segment")
        if marker in (0xC0, 0xC1, 0xC2):
            payload = raw[pos + 4:pos + 2 + length]
            require(len(payload) == 15 and payload[5] == 3, "expected three components")
            require(tuple(payload[6::3]) == (1, 2, 3), "unexpected component order")
            require(tuple(payload[7::3]) == (0x11, 0x11, 0x11), "sampling differs from 4:4:4")
            break
        require(marker != 0xDA, "missing SOF")
        pos += length + 2
    else:
        raise ValueError("missing sampling information")
    result = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    require(result is not None and result.shape == crop.shape, "JPEG decode size mismatch")
    return result


def evaluate_one(task):
    sid, domain, path, windows = task
    require(not base.compute.cuda_enabled(), "CPU diagnostic only")
    image = base.data.processed_image(path, {"data": {"max_side": 512, "min_side": 144}})
    bits = np.array(windows[0]["reference_bits"], dtype=np.uint8)
    marked = {r: codec.png_roundtrip(codec.embed(image, bits, CFG, r, eta=2))[0] for r in RULES}
    out = []
    for case in windows:
        y, x, h, w = [case[k] for k in ("top", "left", "height", "width")]
        for rule in RULES:
            crop = np.ascontiguousarray(marked[rule][y:y+h, x:x+w])
            require(crop.shape[:2] == (h, w), "crop mismatch")
            for q in (90, 70):
                for sampling, receive in (("420", base.receive), ("444", receive_444)):
                    pixels = receive(crop, q)
                    # The blind pass is finished before introducing coordinates.
                    blind = base.score(pixels, case, q)
                    bank = codec.collect(pixels, CFG, "tile_oracle", origin=(y, x))
                    require(tuple(bank["offset"]) == (y % 64, x % 64), "oracle phase mismatch")
                    decoded, _ = codec.baseline(bank, "D0")
                    valid = bool(np.all(bank["counts"] > 0))
                    errors = int(np.count_nonzero(decoded != bits))
                    row = dict(source_id=sid, domain=domain, area=case["area"], q=q,
                               sampling=sampling, method=rule, top=y, left=x, height=h, width=w)
                    row.update({"blind_" + k: blind[k] for k in FIELDS})
                    row.update(oracle_valid=int(valid), oracle_ER=int(valid and errors == 0),
                               oracle_bit_errors=errors if valid else None, frozen_match=None)
                    if blind["phase_ok"]:
                        require((blind["valid"], blind["bit_errors"]) ==
                                (row["oracle_valid"], row["oracle_bit_errors"]),
                                "same origin with different scores")
                    out.append(row)
    return out


def summarize(rows):
    results = []
    for sampling in ("420", "444"):
        for q in (90, 70):
            for method in RULES:
                for area in (*AREAS, None):
                    subset = [r for r in rows if r["sampling"] == sampling and r["q"] == q
                              and r["method"] == method and (area is None or r["area"] == area)]
                    n = len(subset)
                    require(n == (400 if area is None else 200), "missing outcomes")
                    entry = dict(sampling=sampling, q=q, method=method, area=area or "pooled",
                                 sources=200, n=n, blind_phase_correct=sum(r["blind_phase_ok"] for r in subset),
                                 oracle_only_exact=sum(r["oracle_ER"] and not r["blind_ER"] for r in subset),
                                 blind_only_exact=sum(r["blind_ER"] and not r["oracle_ER"] for r in subset))
                    entry["blind_phase_rate"] = entry["blind_phase_correct"] / n
                    for mode in ("blind", "oracle"):
                        valid = sum(r[mode+"_valid"] for r in subset)
                        exact = sum(r[mode+"_ER"] for r in subset)
                        errors = sum(r[mode+"_bit_errors"] or 0 for r in subset)
                        entry[mode] = dict(valid=valid, exact=exact, ER=exact/n, bit_errors=errors,
                                           valid_bits=48*valid, BER=errors/(48*valid) if valid else None)
                    results.append(entry)
    return results


def main():
    args = base.image_run_args(__doc__)
    original = json.loads((RELEASE / "summary.json").read_bytes())
    paired = RELEASE / "paired.csv"
    require(original["sha256"]["paired.csv"] == sha(paired), "frozen input changed")
    with paired.open(encoding="utf8", newline="") as f:
        frozen = {(r["source_id"], float(r["area"]), int(r["condition"][1:])): r
                  for r in csv.DictReader(f) if r["condition"] != "crop"}
    require(len(frozen) == 800, "unexpected diagnostic file")
    keep, cases = base.locked_sample(args.images)
    tasks = [(sid, domain, path, [cases[sid, "E1", a] for a in AREAS])
             for sid, (domain, path) in keep.items()]
    rows = []
    with ProcessPoolExecutor(max_workers=2) as pool:
        for i, batch in enumerate(pool.map(evaluate_one, tasks), 1):
            for r in batch:
                if r["sampling"] == "420":
                    prev = frozen[r["source_id"], r["area"], r["q"]]
                    vals = {k: r["blind_"+k] for k in FIELDS}
                    r["frozen_match"] = int(all(prev[r["method"]+"_"+k] == ("" if v is None else str(v))
                                               for k, v in vals.items()))
                rows.append(r)
            if i % 25 == 0:
                print(f"Checked {i}/200 sources", flush=True)
    require(len({(r["source_id"], r["area"], r["q"], r["method"], r["sampling"])
                 for r in rows}) == len(rows) == 3200, "unbalanced sample")
    args.output.mkdir(parents=True, exist_ok=True)
    out = args.output / "sampling_oracle.csv"
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    mismatch = sum(r["frozen_match"] == 0 for r in rows)
    results = summarize(rows)
    report = dict(
        status="Exploratory follow-up requested after observing the primary JPEG floor. The original 4:2:0 panel remains primary.",
        original_sample_hash=original["sample_sha256"], settings=original["settings"].replace(
            " or no compression", "").replace("Full blind pilot search", "Independent blind pilot search plus true tile coordinates"),
        versions=original["versions"], SOF_verified_420=1600, SOF_verified_444=1600,
        frozen_blind_420_rechecks=1600, frozen_mismatched_rows=mismatch,
        frozen_comparison="Compare validity, ER, bit-error count, phase correctness, and both estimated offsets. Original predictions were not exported as individual bits.",
        scope="Same 200 images, D0. True tile coordinates restore alignment only, with no stored coefficient indices. Phase is scored only on blind outputs. BER denominator is all fully decoded bits. No JPEG-only or reversed-order controls.",
        sha256={p.name:sha(p) for p in (RELEASE / "summary.json", paired, Path(base.__file__),
                                      Path(__file__), out)}, results=results)
    (args.output / "sampling_oracle.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print("mismatches", mismatch)
    for r in results:
        if r["area"] == "pooled":
            print(r["sampling"], r["q"], r["method"], r["blind_phase_correct"],
                  r["blind"]["exact"], r["blind"]["BER"], r["oracle"]["exact"], r["oracle"]["BER"])
    require(mismatch == 0, "4:2:0 recheck differs from original")


if __name__ == "__main__":
    main()
