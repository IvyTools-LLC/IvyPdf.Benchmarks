# IvyPdf Benchmarks

Run IvyPdf Layout on PDFs and score the extracted Markdown against reference tables and document structure. The runner uses the published IvyPdf.Layout 1.71.0 package and requires the .NET 10 SDK. Scoring requires Python 3 and the pinned dependencies below.

## Run the included example

From the repository root:

    dotnet run --project benchmarks/LayoutBench -c Release -- models samples/manifest.json out/smoke

The example checks extraction and is not a scored dataset. For your own PDFs, copy the manifest and add entries with a unique id and a PDF path relative to that manifest. Use engine instead of models to run without model inference. Append --markdown-only for a Markdown-only timing run. Choose a fresh output directory each time. The runner writes input hashes and timing metadata.

## Set up scoring

    python -m venv .venv
    .venv/Scripts/python -m pip install -r benchmarks/LayoutBench/requirements-scoring.txt
    git clone https://github.com/opendataloader-project/opendataloader-bench.git bench/opendataloader-bench
    git -C bench/opendataloader-bench checkout 7af1d8f4d0c09f51ea1a5c6ba5f66e993286d109
    .venv/Scripts/python benchmarks/LayoutBench/score_edgar.py --self-test

On macOS or Linux, use .venv/bin/python. The pinned OpenDataLoader mirror supplies the narrative corpus and evaluator modules used by both scorers. See [dataset details and hashes](DATASETS.md).

## Score the narrative set

    dotnet run --project benchmarks/LayoutBench -c Release -- models benchmarks/LayoutBench/narrative-manifest.json out/narrative
    .venv/Scripts/python benchmarks/LayoutBench/score_narrative.py out/narrative out/narrative-scores

## Score the financial set

Exact financial reproduction requires the frozen rendered PDFs and matching tables.json annotations. Place them under bench/edgar-tables/filings and bench/edgar-tables/filings_holdout as specified in the manifest and dataset lock. The SEC source URLs in the lock point to filing HTML. This repository does not distribute the frozen financial inputs. If you already have them, run:

    dotnet run --project benchmarks/LayoutBench -c Release -- models benchmarks/edgar-tables/restored-manifest.json out/financial
    .venv/Scripts/python benchmarks/LayoutBench/score_edgar.py out/financial out/financial-scores

Use dev or holdout as the final scorer argument to score one split. The compare_edgar.py and compare_narrative.py scripts compare two matching score directories and write a JSON report. Use development results for tuning and reserve the held-out set for evaluation. The public table includes historical results for specific builds and competitor configurations. This repository runs the IvyPdf configuration and scoring tools.

[IvyTools website](https://ivytools.net/) · [Published benchmark results](https://ivytools.net/benchmarks.html) · [IvyPdf license terms](IvyPdf-LICENSE.txt)
