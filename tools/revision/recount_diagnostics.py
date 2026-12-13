"""Recount the principal results in this folder using only the Python standard library."""
from pathlib import Path
import csv, json, math

BASE = Path(__file__).resolve().parents[2] / "data/revision"


def require(value, message):
    if not value:
        raise ValueError(message)


def rows(name, size):
    with (BASE/name).open(encoding="utf-8-sig", newline="") as f:
        data = list(csv.DictReader(f))
    require(len(data) == size, name)
    return data


def summary(name):
    return json.loads((BASE/name).read_text(encoding="utf-8"))


def count(records, key):
    return sum(int(row[key]) for row in records)


def sync():
    data = rows("sync/rows.csv", 1800)
    raw = summary("sync/summary.json")["results"]
    reference = raw["reference_hex"]
    for key, panel in raw["panels"].items():
        sub = [r for r in data if r["area"] == key or (key.startswith("primary") and r["area"] != "1.0")]
        require(len(sub) == panel["crops"], key)
        for method, n in panel["exact"].items():
            require(sum(r[method] == reference for r in sub) == n, method)
        require(all(r["raster_oracle_observed"]=="48" for r in sub), key)
    sub = [r for r in data if r["area"] != "1.0"]
    require(sum(r["raster_oracle"] == reference for r in sub) == 670, "raster")
    require(sum(r["tile_oracle"] == reference for r in sub) == 683, "tile")
    require(all(r["tile_search"] == r["tile_oracle"] for r in sub), "search")
    print("C2   Raster, true raster, tile search and true tile verified")


def support():
    data = rows("capacity/support.csv", 2400)
    for key, stats in summary("capacity/summary.json")["areas"].items():
        sub = [r for r in data if float(r["area"]) == float(key)]
        require(len(sub)==600 and count(sub, "ER")==stats["exact"], key)
        for column, field in (("short_side", "shortest"), ("min_per_bit", "min_over_crops_and_bits")):
            require(min(int(r[column]) for r in sub)==stats[field], key)
        require(all(int(r["pilots"])+int(r["payload_cells"]) ==
                    int(r["aligned_rows"])*int(r["aligned_cols"]) for r in sub), key)
    print("C5   Coverage and exact recovery by area verified")


def compressed():
    primary = rows("jpeg/paired.csv", 1200)
    stats = summary("jpeg/summary.json")
    for label, panels in stats["results"].items():
        for area, panel in panels.items():
            sub = [r for r in primary if r["condition"] == label and
                   (area == "pooled" or r["area"] == area)]
            require(len(sub) == panel["n_crops_per_method"], label)
            for method in ("E1","E2"):
                for key, stat in (("ER","exact"),("valid","valid"),("phase_ok","phase_correct"),("bit_errors","bit_errors")):
                    require(count(sub,method+"_"+key) == panel[method][stat], key)
                if label == "crop":
                    require(count(sub,method+"_archived_bit_disagreements")==0, "disagreement")
                    require(count(sub,method+"_archived_phase_match")==len(sub), "phase disagreement")
    post = rows("jpeg/sampling_oracle.csv", 3200)
    results = summary("jpeg/sampling_oracle.json")["results"]
    for panel in results:
        sub = [r for r in post if r["sampling"]==panel["sampling"] and int(r["q"])==panel["q"]
               and r["method"] == panel["method"] and
               (panel["area"] == "pooled" or float(r["area"]) == panel["area"])]
        require(len(sub)==panel["n"] and count(sub,"blind_phase_ok")==panel["blind_phase_correct"], "sampling")
        for mode in ("blind","oracle"):
            require(count(sub,mode+"_ER")==panel[mode]["exact"], "ER")
            require(count(sub,mode+"_bit_errors")==panel[mode]["bit_errors"], "BER")
            require(count(sub,mode+"_valid")==panel[mode]["valid"], "valid")
    print("C6   JPEG conditions, crop controls, blind and true coordinate scores verified")


def gap():
    data = rows("gap/gap_by_source.csv", 600)
    stats = summary("gap/gap_summary.json")
    for key, n in stats["pooled_counts"].items():
        require(count(data,key)==n,key)
    for key, val in stats["mean_source_percentage"].items():
        mean = sum(int(r[key])/int(r["blocks"]) for r in data)*100/len(data)
        require(math.isclose(mean, val, abs_tol=1e-10),key)
    require(all(float(r["gap_min"])>=2 and float(r["projection_change_max"])<38 for r in data), "E2")
    print("C3+7 Projection, perturbation counts and mean source rates verified")


if __name__ == "__main__":
    sync()
    support()
    compressed()
    gap()
