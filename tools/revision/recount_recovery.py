"""Verify the alignment, recovery and Protocol S source-level acceptance counts."""
import csv
import gzip
import re
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parents[2] / "data/revision/recovery"
AREAS = ("0.8", "0.5")
RULES = {"search": "Pilot correlation", "spomf": "Spectral correlation"}
PANELS = {
    "S": (600, ("raster", "tile_fixed", "tile_search", "tile_oracle")),
    "E": (600, ("E0D0", "E1D0", "E2D0", "E2D1", "E2D2", "E2D3", "E2D4")),
    "H_Q": (848, ("E1D0", "E2D0")),
}


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def recount_acceptance():
    sources = defaultdict(set)
    counts = defaultdict(lambda: [0] * 4)
    with gzip.open(HERE / "acceptance.csv.gz", "rt", encoding="ascii") as stream:
        for r in csv.DictReader(stream):
            sid, method, marked = r["source"], r["method"], int(r["marked"])
            flags = [int(r[k]) for k in ("accept_1", "accept_08", "accept_05")]
            check(set([marked, *flags]) <= {0, 1} and method in ("raster", "tile_search"), sid)
            group = sources[method, marked]
            check(sid not in group, "Duplicate detector row")
            group.add(sid)
            # TP, FN, FP, TN. Each source has both a marked and an unmarked version.
            counts[method][2 * (1 - marked) + (not any(flags))] += 1
    common = sources["raster", 1]
    check(len(common) == 600 and len(sources) == 4 and all(s == common for s in sources.values()),
          "Unpaired detection inputs")
    for method in ("raster", "tile_search"):
        yield method, *counts[method]


def recount_alignment():
    cases = defaultdict(dict)
    with gzip.open(HERE / "alignment.csv.gz", "rt", encoding="ascii") as stream:
        for r in csv.DictReader(stream):
            sid, area, rule = r["source"], r["area"], r["rule"]
            case = cases[sid, area]
            check(area in AREAS and rule in RULES and rule not in case, "Invalid module row")
            coords = [int(r[k]) for k in ("y", "x", "estimated_y", "estimated_x")]
            errors = int(r["errors"])
            check(all(0 <= x < 64 for x in coords) and 0 <= errors <= 48, sid)
            case[rule] = (coords[:2], coords[2:], errors)
    check(len(cases) == 400 and len({s for s, a in cases}) == 200, "Module sample size")
    for case in cases.values():
        check(case.keys() == RULES.keys() and case["search"][0] == case["spomf"][0], "Module pairing")
    for rule, label in RULES.items():
        phase = sum(c[rule][0] == c[rule][1] for c in cases.values())
        exact = sum(c[rule][2] == 0 for c in cases.values())
        yield label, phase, exact, len(cases), f"{100 * exact / len(cases):.2f}"


def recount_bits():
    records = defaultdict(dict)
    references = {}
    with gzip.open(HERE / "payloads.csv.gz", "rt", encoding="ascii") as stream:
        for r in csv.DictReader(stream):
            panel, sid, area, method = (r[k] for k in ("panel", "source", "area", "method"))
            ref, dec = r["reference"], r["decoded"]
            check(method in PANELS[panel][1] and area in AREAS, "Unscheduled method or area")
            check(all(re.fullmatch("[0-9A-F]{12}", v) for v in (ref, dec)), "Malformed payload")
            check(references.setdefault((panel, sid), ref) == ref, "Reference changed within source")
            check(panel != "S" or ref == "B3EC907BB19E", "Protocol S message")
            cases = records[panel, method]
            check((sid, area) not in cases, "Duplicate payload row")
            cases[sid, area] = (int(ref, 16), int(dec, 16))
    check(records["S", "tile_search"] == records["S", "tile_oracle"], "S search/oracle mismatch")
    for panel, (n, methods) in PANELS.items():
        sources = {sid for p, sid in references if p == panel}
        check(len(sources) == n, panel + " source count")
        expected = {(s, a) for s in sources for a in AREAS}
        for method in methods:
            cases = records[panel, method]
            check(cases.keys() == expected, f"Incomplete {panel} {method}")
            cells = [0] * 4
            exact = 0
            for ref, dec in cases.values():
                exact += ref == dec
                for i in range(48):
                    cells[2 * ((ref >> i) & 1) + ((dec >> i) & 1)] += 1
            # Verify the message-level explanation for the BER and ER ordering in Section V-M.
            if panel == "E" and method in ("E2D0", "E2D3"):
                distances = [(ref ^ dec).bit_count() for ref, dec in cases.values()]
                observed = sum(distances), sum(d > 0 for d in distances), distances.count(1)
                expected_counts = (138, 9, 0) if method == "E2D0" else (81, 16, 9)
                check(observed == expected_counts, "Error distribution for " + method)
            ber = 100 * (cells[1] + cells[2]) / sum(cells)
            yield panel, method, *cells, f"{ber:.4f}", exact, len(cases), f"{100 * exact / len(cases):.2f}"


if __name__ == "__main__":
    for name, header, rows in [
        ("protocol_s_acceptance", "method TP FN FP TN", list(recount_acceptance())),
        ("table5_alignment", "alignment correct_phase exact total ER_percent", list(recount_alignment())),
        ("table9_recovery", "panel method N00 N01 N10 N11 BER_percent exact total ER_percent", list(recount_bits())),
    ]:
        path = HERE / (name + ".csv")
        with path.open(encoding="ascii", newline="") as f:
            check(list(csv.reader(f)) == [header.split(), *[list(map(str, row)) for row in rows]], name)
        print(f"Verified {name}.csv ({len(rows)} rows)")
