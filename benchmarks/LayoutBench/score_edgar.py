"""Adapt core runner output to the restored EDGAR scorer without modifying that scorer.

Usage: python score_edgar.py <extraction-run> <new-score-directory> [dev|holdout|all] [--reuse <baseline-score-directory>]
Run --self-test to validate identity, missing-table, and column-swap controls first.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
EDGAR = ROOT / "bench" / "edgar-tables"
SCORER = EDGAR / "src" / "score.py"


def load(name: str, file: Path):
    spec = importlib.util.spec_from_file_location(name, file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha(file: Path) -> str:
    return hashlib.sha256(file.read_bytes()).hexdigest()


def identical_scorer_input(old: Path, new: Path, scorer) -> bool:
    """score_doc reads only these parsed grids; prose, padding, and delimiter position are irrelevant."""
    return old.read_bytes() == new.read_bytes() or scorer.parse_markdown_tables(old.read_text(encoding="utf-8")) == scorer.parse_markdown_tables(new.read_text(encoding="utf-8"))


def self_test():
    scorer = load("restored_edgar_score", SCORER)
    with tempfile.TemporaryDirectory(prefix="layout-scorer-") as temporary:
        root = Path(temporary)
        doc, pred = root / "control", root / "pred"
        doc.mkdir(); pred.mkdir()
        grid = [["Item", "Current", "Previous"], ["Revenue", "100", "90"], ["Costs", "40", "30"]]
        (doc / "tables.json").write_text(json.dumps([{"id": "000", "numeric_density": 0.6, "grid": grid}]), encoding="utf-8")
        def write(rows):
            text = ["| " + " | ".join(rows[0]) + " |", "| --- | --- | --- |"]
            text += ["| " + " | ".join(row) + " |" for row in rows[1:]]
            (pred / "control.md").write_text("\n".join(text), encoding="utf-8")
        write(grid)
        identity = scorer.score_doc(doc, pred, 0.3)
        assert identity["teds"] == 1 and identity["placement"] == 1 and identity["recall"] == 1, identity
        write([grid[0], ["Revenue", "90", "100"], ["Costs", "30", "40"]])
        swapped = scorer.score_doc(doc, pred, 0.3)
        assert swapped["placement"] < 1 and swapped["teds"] < 1, swapped
        (pred / "control.md").unlink()
        missing = scorer.score_doc(doc, pred, 0.3)
        assert missing["teds"] == 0 and missing["placement"] == 0 and missing["recall"] == 0, missing
        print("Scorer controls passed: identity=1, missing=0, swapped columns penalized.", flush=True)


def main():
    if sys.argv[1:] == ["--self-test"]:
        self_test()
        return
    arguments = sys.argv[1:]
    reuse = None
    if "--reuse" in arguments:
        position = arguments.index("--reuse")
        if position + 2 != len(arguments): raise SystemExit("--reuse must be followed by one baseline directory.")
        reuse = Path(arguments[position + 1]).resolve()
        arguments = arguments[:position]
    if len(arguments) not in (2, 3):
        raise SystemExit(__doc__)
    self_test()
    run, output = Path(arguments[0]).resolve(), Path(arguments[1]).resolve()
    split = arguments[2] if len(arguments) == 3 else "all"
    if split not in ("dev", "holdout", "all"):
        raise SystemExit("Split must be dev, holdout, or all.")
    if output.exists() and any(output.iterdir()):
        raise SystemExit("Refusing to overwrite score outputs.")
    normalizer = load("restored_normalize_md", ROOT / "bench" / "mupdf-compare" / "normalize_md.py")
    scorer = load("restored_edgar_score", SCORER)
    statuses = {row["Id"]: row for row in json.loads((run / "results.json").read_text(encoding="utf-8"))}
    chosen = [("dev", "filings"), ("holdout", "filings_holdout")]
    if split != "all": chosen = [entry for entry in chosen if entry[0] == split]
    jobs = []
    for label, folder in chosen:
        corpus = sorted(path for path in (EDGAR / folder).iterdir() if path.is_dir())
        for doc in corpus:
            if statuses.get(doc.name, {}).get("Status") != "ok" or not (run / doc.name / "layout.md").exists():
                raise SystemExit(f"Missing or failed extraction: {doc.name}; no partial corpus scores are allowed.")
        jobs.append((label, folder, corpus))
    output.mkdir(parents=True, exist_ok=True)
    provenance = {"extraction_run": str(run), "run_metadata_sha256": sha(run / "run.json"), "scorer_sha256": sha(SCORER),
                  "evaluator_sha256": sha(ROOT / "bench/opendataloader-bench/src/evaluator_table.py"), "normalizer_sha256": sha(ROOT / "bench/mupdf-compare/normalize_md.py"),
                  "ground_truth_sha256": {}, "prediction_sha256": {}, "reused_documents": []}
    reuse_provenance = None
    if reuse:
        reuse_provenance = json.loads((reuse / "provenance.json").read_text(encoding="utf-8"))
        for key in ("scorer_sha256", "evaluator_sha256", "normalizer_sha256"):
            if reuse_provenance[key] != provenance[key]: raise SystemExit("Cannot reuse changed " + key)
        previous_run = json.loads((Path(reuse_provenance["extraction_run"]) / "run.json").read_text(encoding="utf-8"))
        current_run = json.loads((run / "run.json").read_text(encoding="utf-8"))
        for key in ("Mode", "Models", "ManifestSha256"):
            if previous_run[key] != current_run[key]: raise SystemExit("Cannot reuse changed " + key)
        previous_inputs = {row["Id"]: row.get("PdfSha256") for row in json.loads((Path(reuse_provenance["extraction_run"]) / "results.json").read_text(encoding="utf-8"))}
        if previous_inputs != {key: row.get("PdfSha256") for key, row in statuses.items()}:
            raise SystemExit("Cannot reuse changed PDF input hashes.")
        provenance["reuse_source"] = str(reuse)
        provenance["reuse_provenance_sha256"] = sha(reuse / "provenance.json")
    summary = {}
    for label, folder, corpus in jobs:
        predictions = output / (label + "-predictions")
        predictions.mkdir()
        for doc in corpus:
            lines = (run / doc.name / "layout.md").read_text(encoding="utf-8").splitlines()
            normalized = [normalizer.clean_row(line) if line.lstrip().startswith("|") else line for line in lines]
            (predictions / (doc.name + ".md")).write_text("\n".join(normalized) + "\n", encoding="utf-8")
            provenance["ground_truth_sha256"][doc.name] = sha(doc / "tables.json")
            provenance["prediction_sha256"][doc.name] = sha(predictions / (doc.name + ".md"))
            if statuses[doc.name]["PdfSha256"] != sha(doc / "doc.pdf"):
                raise SystemExit(f"Input PDF changed since extraction: {doc.name}")
        json_output = output / (label + "-scores.json")
        print(f"Scoring {label}: {len(corpus)} documents...", flush=True)
        reusable = {}
        if reuse:
            reusable = {row["doc"]: row for row in json.loads((reuse / (label + "-scores.json")).read_text(encoding="utf-8"))}
        rows = []
        with (output / (label + "-score.log")).open("w", encoding="utf-8") as log:
            for number, doc in enumerate(corpus, 1):
                print(f"  [{number}/{len(corpus)}] {doc.name}", flush=True)
                old_prediction = reuse / (label + "-predictions") / (doc.name + ".md") if reuse else None
                if (doc.name in reusable and old_prediction.is_file()
                    and reuse_provenance["ground_truth_sha256"].get(doc.name) == provenance["ground_truth_sha256"][doc.name]
                    and identical_scorer_input(old_prediction, predictions / (doc.name + ".md"), scorer)):
                    result = reusable[doc.name]
                    provenance["reused_documents"].append(doc.name)
                else:
                    result = scorer.score_doc(doc, predictions, min_density=0.3, stacked=True)
                if result is None:
                    raise SystemExit("Document has no scorable ground truth: " + doc.name)
                rows.append(result)
                line = f"{doc.name}: recall={result['recall']:.6f}, TEDS={result['teds']:.6f}, placement={result['placement']:.6f}"
                print("    " + line, flush=True)
                log.write(line + "\n"); log.flush()
        json_output.write_text(json.dumps(rows, indent=1), encoding="utf-8")
        if {row["doc"] for row in rows} != {doc.name for doc in corpus}:
            raise SystemExit("Scorer did not evaluate every expected document.")
        tables = sum(row["gt_tables"] for row in rows)
        figures = sum(row["figures"] for row in rows)
        predictions_count = sum(row["pred_tables"] for row in rows)
        summary[label] = {"documents": len(rows), "tables": tables, "figures": figures,
            "recall": sum(row["matched"] for row in rows) / tables,
            "precision_matched_predictions": sum(row["precision"] * row["pred_tables"] for row in rows) / predictions_count if predictions_count else 0,
            "teds": sum(row["teds"] * row["gt_tables"] for row in rows) / tables,
            "cell_placement": sum(row["placement"] * row["figures"] for row in rows) / figures if figures else 0}
        print(json.dumps({label: summary[label]}, indent=2), flush=True)
        (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (output / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
