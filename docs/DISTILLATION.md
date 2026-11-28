# Hybrid training and teacher-data distillation

LibreCode-LLM uses a **hybrid data strategy**:

1. Collect permitted, provenance-tracked source code from repositories.
2. Ask local Qwen Coder and DeepSeek Coder teacher models to solve narrowly scoped systems-programming tasks.
3. Preserve each generated answer with its prompt, exact served model ID, endpoint, timestamp and declared model-license metadata.
4. Review and validate outputs before including them in the student training corpus.
5. Train LibreCode-LLM from randomly initialized weights on the combined, reviewed corpus.

This remains a from-scratch student architecture and fresh set of weights. It is **not** weight extraction or a copy of the teacher models. Teacher-generated examples transfer some behavior and knowledge, so the resulting training data is not exclusively human-written or raw source code.

## Configure local teachers

Edit `configs/teachers.yaml`. The defaults assume two OpenAI-compatible local endpoints:

- Qwen Coder: `http://127.0.0.1:8080/v1`
- DeepSeek Coder: `http://127.0.0.1:8081/v1`

Change each endpoint and `model` to match the exact model ID exposed by your local inference server. The placeholder model IDs deliberately prevent accidental calls to a wrong model. The script supports servers exposing `/chat/completions`; no hosted API is required. Set `LIBRECODE_API_KEY` only if your local server requires a key.

The exact checkpoint, quantization, revision and license must be checked by the operator. A family name such as “Qwen Coder” or “DeepSeek Coder” is not enough to establish the license. Keep `license_id` as `REVIEW_REQUIRED` until the precise checkpoint's model card and terms have been reviewed.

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
