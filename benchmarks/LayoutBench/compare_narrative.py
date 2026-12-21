"""Compare scored narrative runs; exit 1 if any document/aggregate needs review.
Usage: python compare_narrative.py <baseline-scores> <candidate-scores> <new-report.json>
"""
import json
from pathlib import Path
import sys


def read(file): return json.loads(Path(file).read_text(encoding="utf-8"))


def main():
    if len(sys.argv) != 4: raise SystemExit(__doc__)
    baseline, candidate, report_file = map(Path, sys.argv[1:])
    if report_file.exists(): raise SystemExit("Refusing to overwrite comparison report.")
    pa, pb = read(baseline / "provenance.json"), read(candidate / "provenance.json")
    for field in ("ground_truth_sha256", "evaluator_sha256", "normalizer_sha256"):
        if pa[field] != pb[field]: raise SystemExit("Incomparable runs: " + field)
    ra, rb = read(Path(pa["extraction_run"]) / "run.json"), read(Path(pb["extraction_run"]) / "run.json")
    for field in ("Mode", "Models", "ManifestSha256"):
        if ra[field] != rb[field]: raise SystemExit("Incomparable runs: " + field)
    def inputs(provenance):
        return {row["Id"]: row.get("PdfSha256") for row in read(Path(provenance["extraction_run"]) / "results.json")}
    if inputs(pa) != inputs(pb): raise SystemExit("Incomparable PDF input hashes.")
    old = {row["doc"]: row for row in read(baseline / "scores.json")}
    new = {row["doc"]: row for row in read(candidate / "scores.json")}
    if old.keys() != new.keys(): raise SystemExit("Incomparable document sets.")
    metrics = ("nid", "teds", "mhs", "overall")
    regressions = []
    for name, before in old.items():
        after = new[name]
        loss = {metric: {"before": before[metric], "after": after[metric]} for metric in metrics
                if before[metric] is not None and (after[metric] is None or after[metric] < before[metric] - 1e-9)}
        if before["gt_tables"] == 0 and after["pred_tables"] > before["pred_tables"]:
            loss["false_positive_tables"] = {"before": before["pred_tables"], "after": after["pred_tables"]}
        if before["gt_tables"] > 0 and before["pred_tables"] > 0 and after["pred_tables"] == 0:
            loss["missed_tables"] = True
        if loss: regressions.append({"doc": name, "loss": loss})
    sa, sb = read(baseline / "summary.json"), read(candidate / "summary.json")
    deltas = {metric: sb[metric] - sa[metric] for metric in metrics if sa[metric] is not None and sb[metric] is not None}
    needs_review = bool(regressions) or any(value < -1e-9 for value in deltas.values())
    report = {"summary_deltas": deltas, "document_regressions": regressions, "requires_review": needs_review}
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"summary_deltas": deltas, "document_regressions": len(regressions), "requires_review": needs_review}, indent=2))
    return int(needs_review)


if __name__ == "__main__": sys.exit(main())
