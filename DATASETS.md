# Benchmark datasets

The current comparison uses 223 inputs: 23 financial filings and 200 single-page mixed documents.
Document IDs, splits, source URLs and SHA-256 hashes are recorded in [datasets.lock.json](datasets.lock.json).
Only those manifests define this comparison; other PDFs in the development workspace are outside the dataset.

## Financial filings

The 23 inputs are PDFs rendered locally from SEC EDGAR filing HTML: nine development filings and fourteen held-out
filings. Each filing has a source URL, accession number, source HTML hash, rendered PDF hash and table-ground-truth
hash in the lock file. These are generated PDFs, rather than issuer-published PDF originals.

The [SEC's dissemination policy](https://www.sec.gov/about/privacy-information#website-dissemination) permits copying
and further distribution of the public information on its website and requests source attribution. The
[SEC webmaster FAQ](https://www.sec.gov/about/webmaster-frequently-asked-questions) addresses EDGAR reuse directly.
Retain the filing source URLs and attribution when distributing the derived inputs and annotations.

Exact reproduction uses the frozen rendered PDFs and their matching ground truth. Fetching the latest filing for
a ticker selects different data; rendering the same HTML with another browser version can also change pagination.
Distribute the frozen financial data as a versioned download with hashes, or provide it separately before running
the scored comparison. The lock file's SEC URLs identify source HTML, not a download of our rendered PDF.

## Mixed documents

The 200 PDFs come from Upstage's public [DP-Bench release](https://huggingface.co/datasets/upstage/dp-bench), mirrored
by [OpenDataLoader's benchmark](https://github.com/opendataloader-project/opendataloader-bench). The dataset card
declares MIT licensing, also identified in the mirror's third-party notices. Keep the dataset attribution and
applicable notices with data distributions. The mirror's code is separately Apache-2.0 licensed.

The dataset card describes 90 Library of Congress samples, 90 Open Educational Resources samples and 20 samples
originally from Upstage internal documents. Those 20 samples are part of the publicly released dataset.

All 200 local PDF files match public Git blobs byte for byte at mirror revision
`7af1d8f4d0c09f51ea1a5c6ba5f66e993286d109`. All 200 scored Markdown ground-truth files match that revision after
normalizing Windows line endings to LF. The lock file records the public source revision and local hashes.

Pin that revision for data restoration. The current benchmark's own scorer hashes and normalization rules are
recorded separately in each scoring run; a dataset's license is distinct from the licenses of parser software,
models and benchmark code.
