"""Compare two scored EDGAR runs with matching inputs, models, and scorer versions.

Usage: python compare_edgar.py <baseline-scores> <candidate-scores> <new-report.json>
Exit 0: no measured regression; exit 1: regressions/denominator changes need review.
This gate supplements, rather than replaces, the targeted correctness tests.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    base, candidate, output = map(Path, sys.argv[1:])
    if output.exists():
        raise SystemExit("Refusing to overwrite comparison report.")
    provenance_a, provenance_b = read(base / "provenance.json"), read(candidate / "provenance.json")
    for field in ("scorer_sha256", "evaluator_sha256", "normalizer_sha256", "ground_truth_sha256"):
        if provenance_a[field] != provenance_b[field]:
            raise SystemExit("Incomparable runs: " + field + " changed.")
    run_a = read(Path(provenance_a["extraction_run"]) / "run.json")
    run_b = read(Path(provenance_b["extraction_run"]) / "run.json")
    for field in ("Mode", "ManifestSha256", "Models"):
        if run_a[field] != run_b[field]:
            raise SystemExit("Incomparable extraction runs: " + field + " changed.")
    def inputs(provenance):
        return {row["Id"]: row.get("PdfSha256") for row in read(Path(provenance["extraction_run"]) / "results.json")}
    if inputs(provenance_a) != inputs(provenance_b):
        raise SystemExit("Incomparable runs: PDF input hashes changed.")
    summary_a, summary_b = read(base / "summary.json"), read(candidate / "summary.json")
    if summary_a.keys() != summary_b.keys():
        raise SystemExit("Incomparable runs: split sets differ.")
    report = {"baseline": str(base.resolve()), "candidate": str(candidate.resolve()),
              "summary_deltas": {}, "document_regressions": [], "table_regressions": [], "denominator_changes": []}
    for split in summary_a:
        metrics = ("recall", "precision_matched_predictions", "teds", "cell_placement")
        report["summary_deltas"][split] = {metric: summary_b[split][metric] - summary_a[split][metric] for metric in metrics}
        a = {row["doc"]: row for row in read(base / (split + "-scores.json"))}
        b = {row["doc"]: row for row in read(candidate / (split + "-scores.json"))}
        if a.keys() != b.keys():
            raise SystemExit("Incomparable document sets: " + split)
        for name, old in a.items():
            new = b[name]
            deltas = {metric: new[metric] - old[metric] for metric in ("recall", "precision", "teds", "placement")}
            if any(delta < -1e-9 for delta in deltas.values()):
                report["document_regressions"].append({"split": split, "doc": name, "deltas": deltas})
            old_tables = {table["id"]: table for table in old["per_table"]}
            new_tables = {table["id"]: table for table in new["per_table"]}
            if old_tables.keys() != new_tables.keys():
                raise SystemExit("Ground-truth table sets differ: " + name)
            for key, before in old_tables.items():
                after = new_tables[key]
                if before["figures"] != after["figures"]:
                    report["denominator_changes"].append({"doc": name, "table": key, "before": before["figures"], "after": after["figures"]})
                if after["teds"] < before["teds"] - 1e-9 or after["placed"] < before["placed"] or (before["matched"] and not after["matched"]):
                    report["table_regressions"].append({"split": split, "doc": name, "table": key, "before": before, "after": after})
    aggregate_regression = any(delta < -1e-9 for values in report["summary_deltas"].values() for delta in values.values())
    needs_review = aggregate_regression or bool(report["document_regressions"] or report["table_regressions"] or report["denominator_changes"])
    report["requires_review"] = needs_review
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"summary_deltas": report["summary_deltas"], "document_regressions": len(report["document_regressions"]),
                      "table_regressions": len(report["table_regressions"]), "denominator_changes": len(report["denominator_changes"]),
                      "requires_review": needs_review}, indent=2))
    return int(needs_review)


if __name__ == "__main__":
    sys.exit(main())
