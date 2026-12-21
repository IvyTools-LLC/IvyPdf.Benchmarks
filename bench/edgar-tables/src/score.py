"""Score a prediction directory against the EDGAR table ground truth.

Three metrics, in increasing order of how much they matter for financial extraction.

**Detection** — of the data tables in the filing, how many appear in the output at all. A missed
table is a total loss; nothing downstream can recover it.

**TEDS** — tree-edit similarity of the matched tables. Standard, comparable to other benchmarks,
but it rewards overall shape and under-penalises the one error that matters most here: a figure
landing one column away from where it belongs.

**Cell placement** — for each ground-truth row, does the prediction carry the same figures, in the
same order, under the same row label? This is the metric to optimise. A financial table is only
useful if each number is still attached to its label and its period; a table that is structurally
plausible but has last year's figure under this year's heading is worse than no table at all,
because it looks right.

Tables are matched by content rather than by position, since a PDF extractor may split, merge or
reorder them. Matching is greedy on cell-text overlap, one-to-one, above a similarity floor.

Usage:
  python score.py prediction/pdfstruct [--min-density 0.3] [--per-table]
"""
from __future__ import annotations

import os
import argparse
import difflib
import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# EDGAR_FILINGS names another set of filings under the harness root - "filings_holdout",
# filers kept out of all tuning - so the same tools run on it unchanged.
FILINGS = ROOT / os.environ.get("EDGAR_FILINGS", "filings")
SIBLING_SRC = ROOT.parent / "opendataloader-bench" / "src"
if SIBLING_SRC.exists():
    sys.path.insert(0, str(SIBLING_SRC))

from evaluator_table import TEDSEvaluator, calc_table_score  # noqa: E402

# Spaces inside the parentheses are allowed because the ground truth has them: a filing marks up
# "(", the digits and ")" as separate cells, build_groundtruth joins a row's cells back into what
# a reader sees, and the join leaves "( 52 )". Without this every such negative - about 3,700 of
# them, 12% on top of the figures that were counted - was not a figure at all, so it was missing
# from the denominator and no extraction could ever be scored on it.
FIGURE_RE = re.compile(r"^[\s$€£¥]*\(?\s*-?[\s$€£¥]*[\d,]+(?:\.\d+)?\s*\)?[\s%]*$")


def norm_cell(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "")).strip()


def norm_value(s: str) -> str | None:
    """Canonical form of a figure, or None when the cell is not one.

    Accounting parentheses become a minus sign and currency/grouping marks are dropped, so that
    "(1,234)" from the filing and "(1,234)" or "-1234" from an extractor compare equal.
    """
    s = norm_cell(s)
    if not s or not FIGURE_RE.match(s):
        return None
    neg = s.startswith("(") or (s.startswith("-")) or s.endswith(")")
    core = re.sub(r"[^\d.]", "", s)
    if not core or core == ".":
        return None
    try:
        v = float(core)
    except ValueError:
        return None
    if neg:
        v = -v
    return f"{v:.4f}".rstrip("0").rstrip(".")


def grid_to_html(grid: list[list[str]]) -> str:
    from html import escape
    out = ["<table>"]
    for row in grid:
        out.append("<tr>" + "".join(f"<td>{escape(norm_cell(c))}</td>" for c in row) + "</tr>")
    out.append("</table>")
    return "".join(out)


def parse_markdown_tables(text: str) -> list[list[list[str]]]:
    """Pull pipe tables out of markdown as grids. Delimiter rows are dropped."""
    tables, cur = [], []
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("|") and s.count("|") >= 2:
            cells = [c.strip() for c in s.strip("|").split("|")]
            if cells and all(set(c.replace(" ", "")) <= {"-", ":"} and c.strip() for c in cells):
                continue                      # delimiter row
            cur.append(cells)
            continue
        if cur:
            tables.append(cur)
            cur = []
    if cur:
        tables.append(cur)
    return [t for t in tables if len(t) >= 2]


def cell_bag(grid) -> set[str]:
    return {norm_cell(c).lower() for row in grid for c in row if norm_cell(c)}


# Set by --cell-similarity: match tables on cell text alone, as before Oct 2026.
CELL_SIMILARITY = False

# Figures a table must hold before its figures join the match.
MIN_FIGURES_FOR_FIGURE_MATCH = 3


def figure_bag(grid) -> set[str]:
    return {v for row in grid for v in row_figures(row)}


def similarity(a, b) -> float:
    """How alike two tables are, for pairing ground truth with predictions.

    Cell-text overlap alone let label-identical tables trade places: Goldman prints one level-3
    rollforward per asset category, every one with the same rows - "Beginning balance",
    "Purchases", "Settlements" - and the matcher paired a table with another category's, scoring
    every figure wrong. A table's figures are close to unique, so when both hold a few, figure
    overlap carries half the weight. --cell-similarity restores cell text alone.
    """
    return _bag_similarity(bags(a), bags(b))


def bags(grid) -> tuple[set[str], set[str]]:
    """A grid's cell and figure bags, built once per grid by the matchers that compare it to many."""
    return cell_bag(grid), figure_bag(grid)


def _bag_similarity(a, b) -> float:
    (ca, fa), (cb, fb) = a, b
    if not ca or not cb:
        return 0.0
    cells = len(ca & cb) / len(ca | cb)
    if CELL_SIMILARITY:
        return cells
    if len(fa) < MIN_FIGURES_FOR_FIGURE_MATCH or len(fb) < MIN_FIGURES_FOR_FIGURE_MATCH:
        return cells
    return 0.5 * cells + 0.5 * len(fa & fb) / len(fa | fb)


def match_tables(gt_tables, pred_tables, floor=0.15):
    """Greedy one-to-one matching on cell-text overlap, best pair first."""
    pairs = []
    pred_bags = [bags(p) for p in pred_tables]
    for gi, g in enumerate(gt_tables):
        gb = bags(g)
        for pi, pb in enumerate(pred_bags):
            s = _bag_similarity(gb, pb)
            if s >= floor:
                pairs.append((s, gi, pi))
    pairs.sort(reverse=True)
    used_g, used_p, out = set(), set(), {}
    for s, gi, pi in pairs:
        if gi in used_g or pi in used_p:
            continue
        used_g.add(gi)
        used_p.add(pi)
        out[gi] = pi
    return out


# Footnote references at either end of a label: "(a)", "(b)(c)", "(1)", "(iv)", "*", "†".
FOOTNOTE_RE = re.compile(r"^(?:\s*(?:\((?:[a-z]|[ivx]{1,4}|\d{1,2})\)|[*†‡]+))+\s*"
                         r"|(?:\s*(?:\((?:[a-z]|[ivx]{1,4}|\d{1,2})\)|[*†‡]+))+\s*$")

FOOTNOTE_BEFORE_PUNCT_RE = re.compile(r"\s*\((?:[a-z]|[ivx]{1,4}|\d{1,2})\)(?=\s*[:;,.]?\s*$)")

# Set by --strict-labels. Off by default: a footnote reference is not part of what a row is, so
# "return on assets (b)", "(b) return on assets" and "return on assets" key onto the same row.
# Without this about 600 figures per arm were lost to where a superscript landed.
STRICT_LABELS = False


# The ground truth joins a filing's cells with spaces, so a label that the page prints as
# "includes $61,700 and $51,581" or "finance leases 1)" reads "$ 61,700", "1 )" there. Labels are
# keyed without space after a currency mark or before closing punctuation, on both sides.
LABEL_SPACING_RE = re.compile(r"(?<=[$€£¥])\s+|\s+(?=[)\],;:.%])")


def row_label(row) -> str:
    for c in row:
        c = norm_cell(c)
        if c and norm_value(c) is None:
            lbl = LABEL_SPACING_RE.sub("", c.lower())
            if not STRICT_LABELS:
                # A marker set before closing punctuation - "level 2 (1):" - is a reference too.
                stripped = FOOTNOTE_BEFORE_PUNCT_RE.sub("", lbl)
                stripped = FOOTNOTE_RE.sub("", stripped).strip()
                lbl = stripped or lbl
            return lbl
    return ""


def row_figures(row) -> list[str]:
    out = []
    for c in row:
        v = norm_value(c)
        if v is not None:
            out.append(v)
    return out


# Set by --occurrence-keys: key rows as "the k-th row labelled X" instead of aligning the two
# label sequences. Off by default since Oct 2026 - see align_rows.
OCCURRENCE_KEYS = False


def align_rows(gt_grid, pred_grid) -> dict[int, int]:
    """Ground-truth row index -> predicted row index, for rows carrying the same label in order.

    Rows are paired by aligning the two tables' label sequences in order, so a
    statement's repeated labels - "Products" under both net sales and cost of sales - pair with the
    right occurrence. Keying them by occurrence instead, "the k-th row labelled X", paid twice for
    a missing section: a predicted table lacking its first period block lost that block, which is
    fair, and then scored every row of the second block against the first block's figures. On the
    engine-only EDGAR arm that double charge was most of the 3% "occurrence shift" loss.

    Rows without a label pair with nothing, as before.
    """
    g_idx = [i for i, r in enumerate(gt_grid) if row_label(r)]
    p_idx = [j for j, r in enumerate(pred_grid) if row_label(r)]
    if OCCURRENCE_KEYS:
        by_key: dict[tuple[str, int], int] = {}
        seen: dict[str, int] = {}
        for j in p_idx:
            lbl = row_label(pred_grid[j]); k = seen.get(lbl, 0); seen[lbl] = k + 1
            by_key[(lbl, k)] = j
        out, seen_gt = {}, {}
        for i in g_idx:
            lbl = row_label(gt_grid[i]); k = seen_gt.get(lbl, 0); seen_gt[lbl] = k + 1
            if (lbl, k) in by_key:
                out[i] = by_key[(lbl, k)]
        return out
    # Order-preserving pairing of equal labels that places the most figures, label matches
    # breaking ties. Label order alone cannot say which occurrence a row is - a prediction holding
    # one of two identical "Sales / Costs" blocks aligns with the first as readily as the second -
    # and the figures can.
    g_lab = [row_label(gt_grid[i]) for i in g_idx]
    p_lab = [row_label(pred_grid[j]) for j in p_idx]
    g_fig = [row_figures(gt_grid[i]) for i in g_idx]
    p_fig = [row_figures(pred_grid[j]) for j in p_idx]
    n, m = len(g_idx), len(p_idx)
    if n == 0 or m == 0:
        return {}

    def gain(a, b):
        placed = sum(1 for k, v in enumerate(g_fig[a]) if k < len(p_fig[b]) and p_fig[b][k] == v)
        return placed * 1000 + 1

    score_ = [[0] * (m + 1) for _ in range(n + 1)]
    for a in range(1, n + 1):
        row, prev = score_[a], score_[a - 1]
        for b in range(1, m + 1):
            best = prev[b] if prev[b] >= row[b - 1] else row[b - 1]
            if g_lab[a - 1] == p_lab[b - 1]:
                take = prev[b - 1] + gain(a - 1, b - 1)
                if take > best:
                    best = take
            row[b] = best
    out = {}
    a, b = n, m
    while a > 0 and b > 0:
        if g_lab[a - 1] == p_lab[b - 1] and score_[a][b] == score_[a - 1][b - 1] + gain(a - 1, b - 1):
            out[g_idx[a - 1]] = p_idx[b - 1]
            a -= 1; b -= 1
        elif score_[a - 1][b] >= score_[a][b - 1]:
            a -= 1
        else:
            b -= 1
    return out


def placement_score(gt_grid, pred_grid) -> tuple[int, int]:
    """(figures correctly placed, total ground-truth figures).

    A ground-truth row's figures count when the predicted row paired with it by align_rows carries
    the same figures in the same order.
    """
    pairs = align_rows(gt_grid, pred_grid)
    correct = total = 0
    for i, row in enumerate(gt_grid):
        figs = row_figures(row)
        if not figs:
            continue
        total += len(figs)
        j = pairs.get(i)
        if j is None:
            continue
        got = row_figures(pred_grid[j])
        for n, v in enumerate(figs):
            if n < len(got) and got[n] == v:
                correct += 1
    return correct, total


# --- stacked ground truth -------------------------------------------------------------------

MIN_FIGURE_ROWS = 3       # per segment; a two-row "repeat" is a coincidence, not a table
MIN_LABEL_MATCH = 0.8     # SequenceMatcher ratio between consecutive segments' label sequences


def _labels(rows) -> list[str]:
    return [row_label(r) for r in rows]


YEAR = re.compile(r"^(19|20)\d\d$")


def stacked_segments(grid) -> tuple[int, list[tuple[int, int]]] | None:
    """(header_end, row ranges [start, end) of each segment), or None when the table is not stacked.

    A table is stacked when its rows split into k >= 2 contiguous segments whose row-label
    sequences are near-identical - the whole skeleton repeats. That is deliberately stronger than
    "a few labels repeat", which every income statement does ("Products", "Services" under both
    net sales and cost of sales) without being two tables. Filers stack "as of March" over "as of
    December" in one <table> while the page prints two tables with prose between, and a one-to-one
    matcher can credit only one of them.

    Rows [0, header_end) are the column header the segments share; the first segment's range
    includes them, so its figures are counted exactly as for the unsegmented table.

    Candidates are rows where the first figure row's label recurs. The boundary is moved back over
    the figure-less rows just above it ("As of December 2025", "Industry"), because those open the
    new period rather than close the old one.
    """
    labels = _labels(grid)
    fig_rows = [i for i, r in enumerate(grid) if row_figures(r)]
    if len(fig_rows) < 2 * MIN_FIGURE_ROWS:
        return None
    # A row that opens a segment rather than holding its data: no figures, or nothing but an
    # unlabelled line of years - "| 2026 | 2025", the column header of a table headed by years.
    def opens(r):
        figs = row_figures(grid[r])
        return not figs or (not labels[r] and all(YEAR.match(v) for v in figs))

    # Anchor on the first labelled figure row. A labelled line of years ("(in millions) | 2026")
    # anchors as well as data does; an unlabelled one has nothing to anchor on.
    anchors = [i for i in fig_rows if labels[i]]
    if not anchors:
        return None
    first = anchors[0]
    anchor = labels[first]

    # Rows directly above the first anchor that open a segment: the most a segment can open with
    # (a period label, "Industry", its own year line).
    lead = 0
    j = first
    while j > 0 and opens(j - 1):
        j -= 1
        lead += 1

    starts = [first]
    opening = []
    for i in anchors[1:]:
        if labels[i] != anchor:
            continue
        b = i
        k = 0
        while k < lead and b > starts[-1] + 1 and opens(b - 1):
            b -= 1
            k += 1
        starts.append(b)
        opening.append(k)
    if len(starts) < 2:
        return None
    # The first segment opens with as many rows as the later ones do; what stands above those is
    # the column header every segment shares. And no further down than the last line that heads
    # the columns - text or years over them, not only in the label cell: below it, a line in the
    # label cell alone ("As of March 2026", "Loan Type") opens the first period, not every period.
    heading_rows = [i for i in range(first) if any(str(c).strip() for c in grid[i][1:])
                    and all(YEAR.match(v) for v in row_figures(grid[i]))]
    header_end = min(first - min(opening), heading_rows[-1] + 1 if heading_rows else 0)
    starts[0] = header_end

    own = [(starts[n], starts[n + 1] if n + 1 < len(starts) else len(grid)) for n in range(len(starts))]
    # The shared column header belongs to the first segment as well, so its figures are counted
    # exactly as for the unsegmented table - but the segments are compared on their own rows, or
    # the header's lines count against the first one.
    bounds = [(0, own[0][1])] + own[1:]

    for (a0, a1), (b0, b1) in zip(own, own[1:]):
        la = [l for l in labels[a0:a1] if l]
        lb = [l for l in labels[b0:b1] if l]
        if sum(1 for r in grid[a0:a1] if row_figures(r)) < MIN_FIGURE_ROWS:
            return None
        if sum(1 for r in grid[b0:b1] if row_figures(r)) < MIN_FIGURE_ROWS:
            return None
        if difflib.SequenceMatcher(None, la, lb, autojunk=False).ratio() < MIN_LABEL_MATCH:
            return None
    return header_end, bounds


def gt_units(gt_grids):
    """Matching units: every table whole, plus each stacked segment of a stacked table.

    Each unit is (table index, segment index or None, grid to match and TEDS against, grid to
    score placement on). A later segment is matched with the shared column header in front of it,
    since that is what the page prints above it, but its placement grid leaves the header out so a
    header line's figures (years, usually) are not counted twice.
    """
    units = []
    for gi, g in enumerate(gt_grids):
        units.append((gi, None, g, g))
        found = stacked_segments(g)
        if not found:
            continue
        header_end, bounds = found
        for si, (a, b) in enumerate(bounds):
            rows = g[a:b]
            units.append((gi, si, rows if si == 0 else g[:header_end] + rows, rows))
    return units


def match_units(units, pred_tables, floor=0.15) -> dict[int, int]:
    """Greedy one-to-one matching of units to predictions, best pair first.

    A table is consumed either whole or by segments, never both. Which reading wins falls out of
    the similarities: a prediction holding both periods resembles the whole table more than either
    half, and two predictions printed apart each resemble their own half more than the whole.
    """
    pairs = []
    pred_bags = [bags(p) for p in pred_tables]
    for ui, (_, _, grid, _) in enumerate(units):
        ub = bags(grid)
        for pi, pb in enumerate(pred_bags):
            s = _bag_similarity(ub, pb)
            if s >= floor:
                pairs.append((s, ui, pi))
    pairs.sort(reverse=True)            # same order, ties included, as match_tables
    state: dict[int, str] = {}           # table index -> "whole" | "segments"
    used_u, used_p, out = set(), set(), {}
    for _, ui, pi in pairs:
        if ui in used_u or pi in used_p:
            continue
        gi, seg = units[ui][0], units[ui][1]
        mode = "whole" if seg is None else "segments"
        if state.get(gi, mode) != mode:
            continue
        state[gi] = mode
        used_u.add(ui)
        used_p.add(pi)
        out[ui] = pi
    return out


def score_doc(doc_dir: Path, pred_dir: Path, min_density: float, stacked: bool = True):
    idx_path = doc_dir / "tables.json"
    if not idx_path.exists():
        return None
    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    gt = [t for t in idx if t["numeric_density"] >= min_density]
    if not gt:
        return None
    pred_file = pred_dir / f"{doc_dir.name}.md"
    pred_tables = parse_markdown_tables(pred_file.read_text(encoding="utf-8")) if pred_file.exists() else []

    gt_grids = [t["grid"] for t in gt]
    units = gt_units(gt_grids) if stacked else [(gi, None, g, g) for gi, g in enumerate(gt_grids)]
    chosen = match_units(units, pred_tables)

    struct = TEDSEvaluator(structure_only=False)

    def teds(g, p) -> float:
        try:
            return max(0.0, min(1.0, calc_table_score(grid_to_html(g), grid_to_html(p), struct)))
        except Exception:
            return 0.0

    teds_scores, placed_c, placed_t, per_table = [], 0, 0, []
    matched_teds, matched_c, matched_t = [], 0, 0
    by_gt: dict[int, list[tuple[int, int | None, list, list]]] = {}
    for ui, (gi, seg, match_grid, place_grid) in enumerate(units):
        by_gt.setdefault(gi, []).append((ui, seg, match_grid, place_grid))
    for gi, g in enumerate(gt_grids):
        # A ground-truth table is scored through whichever units were matched: the whole table, or
        # its stacked segments. Unmatched segments still count their figures, so scoring by
        # segment can recover a second printed table but never forgives a missing one.
        mine = [u for u in by_gt[gi] if u[0] in chosen]
        if not mine:
            teds_scores.append(0.0)
            _, t = placement_score(g, [])
            placed_t += t
            per_table.append({"id": gt[gi]["id"], "matched": False, "teds": 0.0, "placed": 0, "figures": t})
            continue
        if mine[0][1] is None:
            parts = [(g, g, pred_tables[chosen[mine[0][0]]])]
        else:
            parts = [(mg, pg, pred_tables[chosen[ui]] if ui in chosen else None)
                     for ui, seg, mg, pg in by_gt[gi] if seg is not None]
        c = t = 0
        t_parts = []
        for mg, pg, p in parts:
            pc, pt = placement_score(pg, p or [])
            c += pc
            t += pt
            t_parts.append(teds(mg, p) if p is not None else 0.0)
        t_score = statistics.fmean(t_parts)
        teds_scores.append(t_score)
        matched_teds.append(t_score)
        placed_c += c
        placed_t += t
        matched_c += c
        matched_t += t
        entry = {"id": gt[gi]["id"], "matched": True, "teds": round(t_score, 3), "placed": c, "figures": t}
        if mine[0][1] is not None:
            entry["segments"] = f"{len(mine)}/{len(parts)}"
        per_table.append(entry)

    matched_gt = sum(1 for e in per_table if e["matched"])
    return {
        "doc": doc_dir.name,
        "gt_tables": len(gt_grids),
        "pred_tables": len(pred_tables),
        "matched": matched_gt,
        "recall": matched_gt / len(gt_grids),
        # Predicted tables that correspond to some ground truth. With stacked segments one
        # ground-truth table can account for two predictions, so this counts predictions used.
        "precision": len(set(chosen.values())) / len(pred_tables) if pred_tables else 0.0,
        "teds": statistics.fmean(teds_scores) if teds_scores else 0.0,
        "placement": placed_c / placed_t if placed_t else 0.0,
        "figures": placed_t,
        # Same metrics restricted to tables we actually found, which separates "did not find it"
        # from "found it and got it wrong" — two failures with entirely different fixes.
        "teds_matched": statistics.fmean(matched_teds) if matched_teds else 0.0,
        "placement_matched": matched_c / matched_t if matched_t else 0.0,
        "figures_matched": matched_t,
        "per_table": per_table,
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("pred_dir")
    ap.add_argument("--min-density", type=float, default=0.3,
                    help="only score tables at/above this numeric density; 0 includes cover pages and TOCs")
    ap.add_argument("--per-table", action="store_true")
    ap.add_argument("--cell-similarity", action="store_true",
                    help="pair tables on cell text alone, as before Oct 2026, not cell text and figures")
    ap.add_argument("--occurrence-keys", action="store_true",
                    help="pair rows as the k-th row with a label, as before Oct 2026, not by alignment")
    ap.add_argument("--strict-labels", action="store_true",
                    help="key rows on the label exactly as printed, footnote references included")
    ap.add_argument("--no-stacked", action="store_true",
                    help="match stacked ground-truth tables only as a whole, as before Oct 2026")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args(argv)
    global STRICT_LABELS, OCCURRENCE_KEYS, CELL_SIMILARITY
    STRICT_LABELS = args.strict_labels
    OCCURRENCE_KEYS = args.occurrence_keys
    CELL_SIMILARITY = args.cell_similarity

    pred_dir = Path(args.pred_dir)
    rows = []
    for d in sorted(p for p in FILINGS.iterdir() if p.is_dir()):
        r = score_doc(d, pred_dir, args.min_density, stacked=not args.no_stacked)
        if r:
            rows.append(r)
    if not rows:
        print("no scorable documents")
        return 1

    print(f"{'doc':<26}{'gtT':>5}{'predT':>7}{'match':>7}{'recall':>8}{'prec':>7}{'TEDS':>7}{'place':>7}{'figs':>7}")
    for r in rows:
        print(f"{r['doc']:<26}{r['gt_tables']:>5}{r['pred_tables']:>7}{r['matched']:>7}"
              f"{r['recall']:>8.3f}{r['precision']:>7.3f}{r['teds']:>7.3f}{r['placement']:>7.3f}{r['figures']:>7}")

    tot_gt = sum(r["gt_tables"] for r in rows)
    tot_match = sum(r["matched"] for r in rows)
    tot_pred = sum(r["pred_tables"] for r in rows)
    tot_fig = sum(r["figures"] for r in rows)
    w_place = sum(r["placement"] * r["figures"] for r in rows) / tot_fig if tot_fig else 0.0
    w_teds = sum(r["teds"] * r["gt_tables"] for r in rows) / tot_gt if tot_gt else 0.0
    tot_fig_m = sum(r["figures_matched"] for r in rows)
    w_place_m = (sum(r["placement_matched"] * r["figures_matched"] for r in rows) / tot_fig_m) if tot_fig_m else 0.0
    w_teds_m = (sum(r["teds_matched"] * r["matched"] for r in rows) / tot_match) if tot_match else 0.0
    print(f"\nCORPUS  tables={tot_gt}  detected={tot_match} ({tot_match/tot_gt:.3f})  "
          f"precision={tot_match/tot_pred if tot_pred else 0:.3f}")
    print(f"        overall      TEDS={w_teds:.3f}  CELL-PLACEMENT={w_place:.3f}  over {tot_fig} figures")
    print(f"        on found     TEDS={w_teds_m:.3f}  CELL-PLACEMENT={w_place_m:.3f}  over {tot_fig_m} figures")

    if args.per_table:
        for r in rows:
            print(f"\n-- {r['doc']}")
            for t in r["per_table"]:
                print(f"   {t['id']}  matched={t['matched']!s:<5} teds={t['teds']:<6} "
                      f"placed={t['placed']}/{t['figures']}")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
