# Data policy

LibreCode-LLM does not assume that publicly reachable source code is free of licensing obligations.

1. Only ingest repositories whose license and acquisition terms have been reviewed.
2. Record repository URL, immutable revision, file path, detected license, collection date, and content hash in dataset manifests.
3. Keep raw and processed corpora out of Git; store manifests and reproducible scripts instead.
4. Preserve source comments by default: comments are part of the code context and can carry API contracts and invariants.
5. Exclude binaries, generated/vendor trees, oversized files, and files that cannot be decoded as UTF-8.
6. Run secret scanning and remove credentials before tokenization.
7. Split train/validation by repository identity, not randomly by file, to reduce leakage.
8. Deduplicate exact content initially; evaluate near-duplicate removal separately and transparently.

The scanner in this initial version is local-only. It does not crawl GitHub, Software Heritage, or any other service.
