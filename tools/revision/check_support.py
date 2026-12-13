"""Summarize geometrical support without using true alignment for decoding.
Set --project to override the seprcw checkout used for the audit.
"""
from pathlib import Path
import argparse, csv, gzip, hashlib, json, sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
cli = argparse.ArgumentParser(description=__doc__)
cli.add_argument("--project", type=Path, default=ROOT)
cli.add_argument("--output", type=Path, default=ROOT / "outputs/revision" / "capacity")
args = cli.parse_args()
base = args.project.resolve()
sys.path.insert(0, str(base / "src"))
from paper_a import legacy_codec as impl


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def support(row, pslots, mslots):
    """Map complete, correctly aligned blocks to actual pilot and message slots."""
    top, left = row["top"], row["left"]
    h, w = row["height"], row["width"]
    dy, dx = (-top) % 8, (-left) % 8
    nr, nc = (h-dy)//8, (w-dx)//8
    ry, rx = (top+dy)//8, (left+dx)//8
    # Every consecutive run of eight carrier rows/columns contains each residue once.
    cy = np.bincount((ry+np.arange(nr)) % 8, minlength=8)
    cx = np.bincount((rx+np.arange(nc)) % 8, minlength=8)
    counts = np.outer(cy, cx).ravel()
    npilot, data = int(counts[pslots].sum()), counts[mslots]
    require(npilot + data.sum() == nr*nc and data.min() >= (nr//8)*(nc//8), "tile accounting")
    # Independently count all 48 active cells in the corresponding crop.
    grid = 8*((ry+np.arange(nr))[:, None] % 8) + (rx+np.arange(nc))[None, :] % 8
    require(np.array_equal(counts, np.bincount(grid.ravel(), minlength=64)), "mapping error")
    require(row["coverage"] == 1 and len(row["predicted_bits"]) == 48, "incomplete decode")
    exact = int(row["predicted_bits"] == row["reference_bits"])
    require(exact == row["er"], "ER mismatch")
    return dict(source_id=row["source_id"], domain=row["domain"], area=row["area"],
                short_side=min(h,w), long_side=max(h,w), aligned_rows=nr, aligned_cols=nc,
                pilots=npilot, payload_cells=int(data.sum()), min_per_bit=int(data.min()),
                max_per_bit=int(data.max()), ER=exact)


def main():
    path = base / "data/protocol_e/test_rows.json.gz"
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        rows = [r for r in json.load(stream) if r["method"]=="E2D0" and r["label"]==1]
    cfg = impl.CodecConfig(delta=36)
    ps, _, ms, _, _ = impl._pattern(cfg)
    require(len(ps)==16 and len(ms)==48, "tile change")
    require(set(ps)=={5,33,37,1,51,23,19,55,53,17,49,39,21,3,35,7}, "pilot change")
    data = [support(r, ps, ms) for r in rows]
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    result = {"scope":"Protocol E marked E2D0. Counts at true alignment. ER from stored blind decodes.",
              "archive_sha256":hashlib.sha256(path.read_bytes()).hexdigest(), "areas":{}}
    for area in (1, .8, .5, .25):
        sample = [r for r in data if r["area"]==area]
        require(len(sample)==len({r["source_id"] for r in sample})==600, "panel")
        small = [r for r in sample if r["short_side"] < 128]
        result["areas"][str(area)] = dict(
            sources=len(sample), shortest=min(r["short_side"] for r in sample),
            min_over_crops_and_bits=min(r["min_per_bit"] for r in sample),
            median_of_min_per_bit=float(np.median([r["min_per_bit"] for r in sample])),
            exact=sum(r["ER"] for r in sample), below_128_n=len(small),
            below_128_exact=sum(r["ER"] for r in small))
    with (out/"support.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    (out/"summary.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(result["areas"])


if __name__ == "__main__":
    main()
