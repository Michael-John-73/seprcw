"""Post hoc Protocol S coordinate diagnostic. Usage:

python -B check_raster_oracle.py --repo PATH_TO_SEPRCW --images PATH_TO_WORK

The public repo must include iscipt/codec.py and data/protocol_s. The image
directory must contain the exact, hash-matched ai/*.png and real/*.png inputs.
Run with --recount to verify the included CSV without repo or images.
Python 3.10+, NumPy; full replay also requires OpenCV and PyWavelets.
"""
import argparse
import csv
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path, PurePosixPath
import platform
import sys

import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
RELEASE = ROOT / "data/revision" / "sync"
AREAS = ("1.0", "0.8", "0.5")
METHODS = ("raster", "raster_oracle", "tile_oracle", "tile_search")
PUBLIC = "B3EC907BB19E"
SEED, DRAWS = 20261213, 10000


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def word(bits):
    require(len(bits) == 48 and set(bits) <= {0, 1}, "Nonbinary payload")
    return f"{int(''.join(map(str, bits)), 2):012X}"


def read_codec(path):
    spec = importlib.util.spec_from_file_location("protocol_s_codec", path)
    codec = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = codec
    spec.loader.exec_module(codec)
    return codec


def oracle(crop, top, left, width, cfg, codec):
    """Retain the first complete original block on each axis; never read a reference bit."""
    sy, sx = (-top) % 8, (-left) % 8
    y0, x0 = (top + sy) // 8, (left + sx) // 8
    cv = codec.cv2
    u = cv.cvtColor(crop, cv.COLOR_BGR2YUV)[..., 1]
    _, hard = codec._observations(u, sy, sx, cfg.delta)
    h, w = crop.shape[:2]
    require(hard.shape == ((h - sy) // 8, (w - sx) // 8), "Alignment grid")
    i, j = np.indices(hard.shape)
    # Original stride is essential even when the crop starts at (0, 0).
    index = ((y0 + i) * (width // 8) + x0 + j) % cfg.payload_bits
    votes = np.bincount(index.ravel(), minlength=48)
    ones = np.bincount(index.ravel(), weights=hard.ravel(), minlength=48)
    seen = int(np.count_nonzero(votes))
    if seen < 48:
        return "", seen
    return word((255 * ones > 127 * votes).astype(int)), seen


def replay(repo, images):
    root = repo / "data/protocol_s"
    codec_path = repo / "iscipt/codec.py"
    codec = read_codec(codec_path)
    cv = codec.cv2
    frozen = json.loads((root / "frozen_selection.json").read_text(encoding="utf-8"))
    cfg = codec.CodecConfig(**frozen["codec"])
    payload = frozen["payload"]
    require(cfg.delta == 48 and cfg.swap_details and word(payload) == PUBLIC, "Unexpected protocol")
    refs = {}
    with gzip.open(root / "test_raw.csv.gz", "rt", encoding="utf-8-sig") as stream:
        for r in csv.DictReader(stream):
            if r["label"] != "1" or r["method"] not in METHODS:
                continue
            key = (r["sample_id"], r["retained_area"], r["method"])
            require(key not in refs and r["split"] == "test" and r["status"] == "ok", str(key))
            refs[key] = r
    require(len(refs) == 600 * 3 * 3, "Missing reference records")
    sources = [s for s in json.loads((root / "manifest.json").read_text(encoding="utf-8"))
               if s["split"] == "test"]
    require(len(sources) == 600, "Incomplete manifest")
    out = []
    for s in sorted(sources, key=lambda s: s["sample_id"]):
        sid, domain = s["sample_id"], s["domain"]
        require(domain in ("ai", "real"), sid)
        filename = PurePosixPath(s["path"].replace("\\", "/")).name
        data = (images / domain / filename).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        image = cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_COLOR)
        require(image is not None and digest == refs[sid, "1.0", "raster"]["image_sha256"], sid)
        h, w = image.shape[:2]
        raster = codec.embed(image, payload, cfg, "raster")
        tile = codec.embed(image, payload, cfg, "tile")
        for area in AREAS:
            row = refs[sid, area, "raster"]
            box = tuple(int(row[k]) for k in ("top", "left", "crop_h", "crop_w"))
            t, l, ch, cw = box
            require(0 <= t <= h - ch and 0 <= l <= w - cw and min(ch, cw) >= 8, sid)
            require(area != "1.0" or box == (0, 0, h, w), "Reference crop")
            crops = np.s_[t:t + ch, l:l + cw]
            a, b = raster[crops].copy(), tile[crops].copy()
            blind = codec.decode(a, 48, cfg, mode="raster")
            toracle = codec.decode(b, 48, cfg, mode="tile_oracle", origin=(t, l))
            require(blind["status"] == toracle["status"] == "ok", "Missing stored control")
            ro, covered = oracle(a, t, l, w, cfg, codec)
            result = {"source": sid, "domain": domain, "area": area,
                      "width": w, "height": h, "top": t, "left": l, "crop_h": ch, "crop_w": cw,
                      "raster_oracle_observed": covered, "raster": word(blind["bits"]),
                      "raster_oracle": ro, "tile_oracle": word(toracle["bits"])}
            for mode in ("raster", "tile_oracle", "tile_search"):
                stored = refs[sid, area, mode]
                require(stored["image_sha256"] == digest and stored["domain"] == domain
                        and stored["resize_after_crop"] == "False"
                        and json.loads(stored["processed_shape"]) == list(image.shape)
                        and json.loads(stored["original_shape"]) == list(image.shape)
                        and tuple(int(stored[k]) for k in ("top", "left", "crop_h", "crop_w")) == box,
                        "Source or crop mismatch: " + sid)
                bits = word(json.loads(stored["bits"]))
                require(int(stored["exact_recovery"]) == (bits == PUBLIC), "Stored ER mismatch")
                if mode == "tile_search":
                    result[mode] = bits  # Recorded blind output, not a new search.
                else:
                    require(bits == result[mode], f"Replay discrepancy: {mode} {sid} {area}")
            out.append(result)
    provenance = {
        "runtime": {"python": platform.python_version(), "numpy": np.__version__,
                    "opencv": cv.__version__, "pywavelets": codec.pywt.__version__},
        "sha256": {path.name: sha(path) for path in
                   (codec_path, root / "frozen_selection.json", root / "manifest.json",
                    root / "test_raw.csv.gz")},
        "verified_source_hashes": len(sources), "blind_raster_bitwise_matches": len(out),
        "tile_oracle_bitwise_matches": len(out), "tile_search": "from stored test rows",
    }
    return out, provenance


def summarize(rows):
    groups = {d: {} for d in ("ai", "real")}
    for row in rows:
        sid, area = row["source"], row["area"]
        sidrows = groups[row["domain"]].setdefault(sid, {})
        require(area in AREAS and area not in sidrows, "Bad case or duplicate")
        require(area != "1.0" or row["raster"] == row["raster_oracle"], "Uncropped mismatch")
        require((int(row["raster_oracle_observed"]) == 48) == bool(row["raster_oracle"]), "Coverage")
        for method in METHODS:
            if method == "raster_oracle" and not row[method]:
                continue
            require(len(row[method]) == 12 and 0 <= int(row[method], 16) < 2**48, "Invalid word")
        sidrows[area] = row
    require(all(len(s) == 300 for s in groups.values()) and len(rows) == 1800, "Source count")
    require(set(groups["ai"]).isdisjoint(groups["real"]), "Duplicate source")
    grid = [[r[a] for a in AREAS] for g in groups.values() for _, r in sorted(g.items())]
    er = np.array([[[int(row[m] == PUBLIC) for m in METHODS] for row in samples]
                   for samples in grid], dtype=float)
    stats = {"sources": len(grid), "reference_hex": PUBLIC, "delta": 48,
             "analysis": "Post hoc marked-message diagnostic. No source-level detector claims.",
             "bootstrap": {"method": "Paired percentile, 300 sources per stratum, equal weights",
                           "level": 0.95, "draws": DRAWS, "seed": SEED, "multiplicity_adjusted": False},
             "panels": {}}
    # Reuse each source draw across all methods, areas and pairwise contrasts.
    all_panels = np.concatenate([er, er[:, 1:].mean(axis=1, keepdims=True)], axis=1)
    rng = np.random.default_rng(SEED)
    boot = np.empty((DRAWS, 4, len(METHODS)))
    for start in range(0, DRAWS, 128):
        n = min(128, DRAWS - start)
        idx = np.hstack((rng.integers(0, 300, (n, 300)), rng.integers(300, 600, (n, 300))))
        boot[start:start+n] = all_panels[idx].mean(axis=1)
    for p, name in enumerate((*AREAS, "primary_0.8_0.5")):
        selected = [p] if p < 3 else [1, 2]
        x = er[:, selected, :].reshape(-1, len(METHODS))
        cases = [source[i] for source in grid for i in selected]
        panel = {"crops": len(x), "exact": {}, "paired": {},
                 "raster_oracle_erasures": sum(not c["raster_oracle"] for c in cases),
                 "tile_oracle_and_search_same_bits": sum(c["tile_oracle"] == c["tile_search"]
                                                         for c in cases)}
        for i, key in enumerate(METHODS):
            panel["exact"][key] = int(x[:, i].sum())
        for i, j in ((1, 0), (1, 2), (3, 1), (3, 0)):
            ci = np.quantile((boot[:, p, i] - boot[:, p, j]) * 100, [0.025, 0.975])
            a, b = x[:, i], x[:, j]
            panel["paired"][METHODS[i] + "_minus_" + METHODS[j]] = {
                "both_exact": int((a * b).sum()), "first_only": int((a > b).sum()),
                "second_only": int((b > a).sum()), "neither": int(((a + b) == 0).sum()),
                "difference_pp": round(float((a - b).mean() * 100), 8),
                "descriptive_ci95_pp": [round(float(v), 8) for v in ci]}
        stats["panels"][name] = panel
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=ROOT, help="Root of the public seprcw checkout")
    parser.add_argument("--images", type=Path, help="Directory containing ai/ and real/ subfolders")
    parser.add_argument("--recount", action="store_true", help="Only recount stored rows")
    parser.add_argument("--output", type=Path, help="Run output or directory to recount")
    args = parser.parse_args()
    folder = args.output or (RELEASE if args.recount else ROOT / "outputs/revision" / "sync")
    csv_path, summary_path = folder / "rows.csv", folder / "summary.json"
    if args.recount:
        saved = json.loads(summary_path.read_text(encoding="utf-8"))
        require(saved["rows_sha256"] == sha(csv_path), "CSV checksum changed")
        with csv_path.open(encoding="ascii", newline="") as stream:
            stats = summarize(list(csv.DictReader(stream)))
        require(stats == saved["results"], "Recount mismatch")
        print("All recorded comparisons and descriptive intervals verified.")
    else:
        if not args.images:
            parser.error("Supply --images or use --recount.")
        folder.mkdir(parents=True, exist_ok=True)
        rows, info = replay(args.repo, args.images)
        stats = summarize(rows)
        with csv_path.open("w", encoding="ascii", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        info.update(rows_sha256=sha(csv_path), results=stats)
        summary_path.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(stats["panels"]["primary_0.8_0.5"], indent=2))
