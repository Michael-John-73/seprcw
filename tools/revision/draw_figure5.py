"""Check the selected HQ case and typeset its measured results using pdfLaTeX."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CASE = "086d45e3a1f530e68248dffe"


def check_file(candidates, expected):
    """Return the first existing path after verifying its archived SHA-256."""
    for path in candidates:
        if path.is_file():
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            if actual != expected:
                raise ValueError(f"Unexpected SHA-256 for {path}: {actual}")
            return path
    raise FileNotFoundError(candidates)


def get_input_files(repo):
    hq = repo / "data/hq"

    def records(name):
        data = json.loads((hq / f"{name}.json").read_text(encoding="utf-8-sig"))
        return [r for r in data if r["source_id"] == CASE]

    source, = records("cohort")
    assert source["domain"] == "ai" and (source["width"], source["height"]) == (512, 256)
    files = {"CoverFile": check_file([repo / "datasets/hq" / source["path"]], source["sha256"])}
    quality = {r["rule"]: r for r in records("quality")}
    rows = [r for r in records("rows") if r["area"] == 0.5]
    assert len(rows) == 2 and {r["rule"] for r in rows} == {"E1", "E2"}
    for row in rows:
        rule = row["rule"]
        q = quality[rule]
        paths = [repo / "outputs/hq_release_validation" / q["marked_path"]]
        files[{"E1": "NearestFile", "E2": "StableFile"}[rule]] = check_file(
            paths, q["marked_sha256"])
        assert (q["delta"], row["delta"]) == ((36, 36) if rule == "E1" else (16, 16))
        assert q["message"] == row["message"] == "83A99BB41003"
        assert (row["top"], row["left"], row["width"], row["height"]) == (11, 24, 362, 181)
        assert row["coverage_valid"] and row["phase_matches_origin"] and row["phase"] == [11, 24]
        ref = format(int(row["message"], 16), "048b")
        pred = "".join(str(b) for b in row["predicted_bits"])
        assert len(pred) == len(ref) == 48
        errors = [k for k, (a, b) in enumerate(zip(ref, pred), 1) if a != b]
        assert errors == ([19] if rule == "E1" else [])
        assert int(not errors) == row["ER"] and abs(len(errors) / 48 - row["BER"]) < 1e-12
        print(rule, f"decoded {int(pred, 2):012X}", "error positions", errors)
    return files


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT,
                        help="Root of the seprcw checkout")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "outputs/revision/figure5.pdf")
    args = parser.parse_args()
    images = get_input_files(args.root.resolve())
    # Only the verified source paths are passed to TeX, without re-encoding.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        work = Path(temp)
        macros = []
        for key, path in images.items():
            local = work / f"{key}.png"
            shutil.copyfile(path, local)
            macros.append(r"\def\%s{%s}" % (key, local.name))
        for name, value in dict(Left=24, Top=11, Width=362, Height=181).items():
            macros.append(r"\def\Crop%s{%s}" % (name, value))
        (work / "verified.tex").write_text("\n".join(macros) + "\n", encoding="utf-8")
        shutil.copyfile(HERE / "figure5.tex", work / "example.tex")
        command = ["pdflatex", "-no-shell-escape", "-halt-on-error", "-interaction=nonstopmode",
                   "example.tex"]
        done = subprocess.run(command, cwd=work, capture_output=True, text=True, errors="replace")
        if done.returncode or "Overfull " in done.stdout or "Missing character:" in done.stdout:
            raise RuntimeError(done.stdout[-3000:] + done.stderr)
        shutil.copyfile(work / "example.pdf", args.output)
    print(args.output)


if __name__ == "__main__":
    main()
