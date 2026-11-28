# Hybrid training and teacher-data distillation

LibreCode-LLM uses a **hybrid data strategy**:

1. Collect permitted, provenance-tracked source code from repositories.
2. Ask local Qwen Coder and DeepSeek Coder teacher models to solve narrowly scoped systems-programming tasks.
3. Preserve each generated answer with its prompt, exact served model ID, endpoint, timestamp and declared model-license metadata.
4. Review and validate outputs before including them in the student training corpus.
5. Train LibreCode-LLM from randomly initialized weights on the combined, reviewed corpus.

This remains a from-scratch student architecture and fresh set of weights. It is **not** weight extraction or a copy of the teacher models. Teacher-generated examples transfer some behavior and knowledge, so the resulting training data is not exclusively human-written or raw source code.

## Configure and download local teachers

The default configuration selects two compact GGUF models intended for inference on an 8 GB GPU:

- Qwen2.5-Coder 1.5B Instruct, Q4_K_M.
- DeepSeek-Coder 1.3B Instruct, Q4_K_M.

Install `llama-server` from llama.cpp with a backend appropriate for the GPU (for an AMD Vulkan build, ensure Vulkan support is enabled). The executable must be on `PATH`, or set `LLAMA_SERVER` to its absolute path. Install the project dependencies, then run:

```bash
python -m pip install -e ".[dev]"
python tools/download_teachers.py
```

This downloads the configured GGUF files into `models/teachers/`. To automatically download, start each model sequentially, generate all task responses, and stop each server before loading the next model, run:

```bash
python tools/run_teachers.py
```

The runner uses a local OpenAI-compatible endpoint at `127.0.0.1:8080`. It defaults to 4,096 context tokens and full GPU-layer offload; use `--gpu-layers 0` for CPU inference or adjust `--ctx-size` if needed. No hosted inference API is used.

The model revisions currently use the Hugging Face `main` branch. For strict reproducibility, replace each `revision` with a reviewed immutable commit SHA. Keep `license_id` as `REVIEW_REQUIRED` until the exact underlying model license and the GGUF distributor's provenance/terms have been reviewed. In particular, a GGUF conversion does not remove DeepSeek's original model-license conditions.

## Task format

Create a UTF-8 JSONL file with one task per line:

```json
{"task_id":"rust-001","language":"rust","prompt":"Write a Rust function that safely parses a u16 from a string and includes unit tests."}
{"task_id":"go-001","language":"go","prompt":"Implement a bounded worker pool in Go with context cancellation and tests."}
```

Generate from both teachers:

```bash
python tools/generate_teacher_data.py \
  --config configs/teachers.yaml \
  --tasks data/tasks/systems.jsonl \
  --output data/teacher_raw/systems.jsonl
```

The output contains the generated source in the `text` field, so it can be tokenized by the existing corpus encoder after review. It also retains task, teacher, exact model ID, endpoint, declared license metadata and timestamp. The script appends records and skips neither duplicate tasks nor repeated generations automatically; use a fresh output file for a reproducible run.

## Validate before training

Generated code is untrusted data. Review it for unsafe operations, secrets, copied large passages, incorrect APIs, poor style and hallucinated dependencies. Run relevant compilers, linters and tests in a disposable sandbox with no secrets and no network access. The optional validator performs syntax/compile checks for Python, Go and Rust when their toolchains are installed. It does not execute the generated Python, Go or Rust program (Go uses compile-only test mode):

```bash
python tools/validate_teacher_data.py data/teacher_raw/systems.jsonl \
  --report data/teacher_raw/systems.validation.jsonl
```

A successful syntax check is not proof of correctness or security. C and C++ outputs require project-specific compiler flags and tests; they are not automatically certified by this validator.

Do not mix unreviewed teacher data into the training corpus. After review, combine accepted records with the source corpus while retaining all provenance fields. Tokenize the resulting JSONL with the existing `librecode tokenize` command.

## Licensing and provenance

Generated output does not automatically inherit a single universal license. The applicable terms can depend on the exact teacher checkpoint, its license, service terms, prompts, output, and jurisdiction. Do not redistribute teacher weights or claim that generated data is license-free. Record the precise checkpoint/revision and review the governing terms before training or redistribution. Keep raw and accepted datasets separate.

## Hardware and practical limits

Teacher inference and student training are separate workloads. On an 8 GB GPU, use suitably quantized teacher checkpoints and modest context/output lengths; CPU offload may be necessary. Generate examples in short batches and save outputs incrementally. This workflow does not imply that PyTorch training on the RX 7600 is supported: verify the exact backend independently.

Distillation improves the diversity and instructional value of the corpus, but it does not make a very small student equivalent to a large teacher. Evaluate the student on held-out tasks and actual compile/test success, not training loss alone.

## Fully automated local run

The repository includes a starter task bank at `data/tasks/systems.jsonl` and an orchestrator:

```bash
python -m pip install -e ".[dev]"
python tools/run_pipeline.py --steps 10000
```

Before running, install `llama-server` and ensure it is available on `PATH` (or set `LLAMA_SERVER`). The pipeline automatically downloads the configured GGUF models and launches them sequentially. Replace each `REVIEW_REQUIRED` model-license field only after reviewing the exact underlying checkpoint terms; the pipeline refuses to train on teacher records whose model-license metadata remains unreviewed. To add a source corpus, pass `--source-corpus`; every source record must include repository ID, URL, immutable revision and reviewed license ID.

The full pipeline performs allowlisted source collection, teacher generation, compile-only validation, provenance/license checks, deduplication, train/validation split, tokenizer training, student training, held-out next-token evaluation and export to `artifacts/final/`. It requires at least 1,000,000 training tokens unless `--allow-small-corpus` is explicitly supplied for a non-final experiment. This is only a minimum data gate, not a quality guarantee. The default student config is `configs/model-8gb.yaml` (approximately 90M parameters); `configs/model.yaml` is the small correctness-test configuration.

Run the exported model with:

```bash
python tools/generate.py --prompt "Write a safe Rust file reader with a size limit"
```

Compiler checks are not a security sandbox. They do not execute the generated program, but compilers process untrusted source; run the pipeline in a disposable environment without secrets. The held-out metric is token loss/perplexity, not a coding benchmark. A model artifact is not considered useful until it passes independent code-generation, compile and test benchmarks.


## Automatic source collection

To include source repositories automatically, add entries to `configs/sources.yaml`. Each entry must point to a local Git checkout, an exact commit SHA, the repository URL and a reviewed license identifier. The collector verifies that the checkout is at that exact commit and has no uncommitted changes before scanning it. It does not choose repositories or decide whether their licenses are compatible for you.

Example entry:

```yaml
repositories:
  - enabled: true
    path: /srv/src/example-project
    repository_id: example/project
    repository_url: https://example.org/example/project
    revision: FULL_COMMIT_SHA
    license_id: MIT
```

The full pipeline invokes this collector automatically when no explicit `--source-corpus` is supplied. The default manifest is empty, so you must populate it with approved repositories to build a substantial source corpus.
