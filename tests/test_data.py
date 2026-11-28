import json
from pathlib import Path

from librecode.data.deduplicate import deduplicate_jsonl
from librecode.data.scan import scan_repository
from librecode.data.split import split_for_repository


def test_deduplicate(tmp_path: Path):
    source = tmp_path / "in.jsonl"
    output = tmp_path / "out.jsonl"
    rows = [{"text": "fn main() {}"}, {"text": "fn main() {}"}, {"text": "print(1)"}]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    assert deduplicate_jsonl(source, output) == (3, 2)


def test_repository_split_is_stable():
    assert split_for_repository("owner/project") == split_for_repository("owner/project")


def test_scan_requires_and_records_provenance(tmp_path: Path):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "main.py").write_text("# comment\nprint('hello')\n", encoding="utf-8")
    output = tmp_path / "manifest.jsonl"
    count = scan_repository(
        root, output, {".py"}, repository_id="example/project",
        repository_url="https://example.invalid/project", revision="abc123",
        license_id="MIT",
    )
    row = json.loads(output.read_text(encoding="utf-8"))
    assert count == 1
    assert row["license_id"] == "MIT"
    assert row["revision"] == "abc123"
    assert "# comment" in row["text"]
