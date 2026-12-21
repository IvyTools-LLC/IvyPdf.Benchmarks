"""Score all restored 200 narrative PDFs using the original evaluators.
Usage: python score_narrative.py <extraction-run> <new-score-directory>
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "bench/opendataloader-bench"
sys.path.insert(0, str(CORPUS / "src"))
from evaluator_reading_order import evaluate_reading_order
from evaluator_heading_level import evaluate_heading_level
from evaluator_table import evaluate_table, extract_tables
from converter_markdown_table import convert_to_markdown_with_html_tables


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    run, output = map(lambda p: Path(p).resolve(), sys.argv[1:])
    if output.exists() and any(output.iterdir()):
        raise SystemExit("Refusing to overwrite scoring outputs.")
    spec = importlib.util.spec_from_file_location("normalizer", ROOT / "bench/mupdf-compare/normalize_md.py")
    normalizer = importlib.util.module_from_spec(spec); spec.loader.exec_module(normalizer)
    documents = sorted((CORPUS / "pdfs").glob("*.pdf"))
    results = {row["Id"]: row for row in json.loads((run / "results.json").read_text(encoding="utf-8"))}
    def sha(file): return hashlib.sha256(file.read_bytes()).hexdigest()
    for pdf in documents:
        if results.get(pdf.stem, {}).get("Status") != "ok" or not (run / pdf.stem / "layout.md").exists():
            raise SystemExit("Missing or failed extraction: " + pdf.stem)
        if results[pdf.stem]["PdfSha256"] != sha(pdf):
            raise SystemExit("Input changed after extraction: " + pdf.stem)
        if not (CORPUS / "ground-truth/markdown" / (pdf.stem + ".md")).exists():
            raise SystemExit("Missing ground truth: " + pdf.stem)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    ground_truth_hashes = {}
    for pdf in documents:
        truth = CORPUS / "ground-truth/markdown" / (pdf.stem + ".md")
        gt = truth.read_text(encoding="utf-8")
        ground_truth_hashes[pdf.stem] = sha(truth)
        lines = (run / pdf.stem / "layout.md").read_text(encoding="utf-8").splitlines()
        pred = "\n".join(normalizer.clean_row(line) if line.lstrip().startswith("|") else line for line in lines)
        nid, _ = evaluate_reading_order(gt, pred)
        teds, _ = evaluate_table(gt, pred)
        mhs, _ = evaluate_heading_level(gt, pred)
        applicable = [value for value in (nid, teds, mhs) if value is not None]
        gt_tables = len(extract_tables(convert_to_markdown_with_html_tables(gt)))
        pred_tables = len(extract_tables(convert_to_markdown_with_html_tables(pred)))
        rows.append({"doc": pdf.stem, "nid": nid, "teds": teds, "mhs": mhs,
                     "overall": statistics.fmean(applicable) if applicable else None,
                     "gt_tables": gt_tables, "pred_tables": pred_tables})
        if len(rows) % 25 == 0: print(f"Scored {len(rows)}/{len(documents)}", flush=True)
    summary = {"documents": len(rows)}
    for metric in ("nid", "teds", "mhs", "overall"):
        values = [row[metric] for row in rows if row[metric] is not None]
        summary[metric] = statistics.fmean(values) if values else None
        summary[metric + "_documents"] = len(values)
    summary["false_positive_table_documents"] = sum(row["gt_tables"] == 0 and row["pred_tables"] > 0 for row in rows)
    summary["missed_table_documents"] = sum(row["gt_tables"] > 0 and row["pred_tables"] == 0 for row in rows)
    for filename, data in (("scores.json", rows), ("summary.json", summary), ("provenance.json", {
        "extraction_run": str(run), "run_metadata_sha256": sha(run / "run.json"), "ground_truth_sha256": ground_truth_hashes,
        "evaluator_sha256": {name: sha(CORPUS / "src" / name) for name in (
            "evaluator_reading_order.py", "evaluator_table.py", "evaluator_heading_level.py", "converter_markdown_table.py")},
        "normalizer_sha256": sha(ROOT / "bench/mupdf-compare/normalize_md.py")})):
        (output / filename).write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__": main()
