import json
from pathlib import Path

from librecode.data.deduplicate import deduplicate_jsonl
from librecode.data.split import split_for_repository


def test_deduplicate(tmp_path: Path):
    source = tmp_path / "in.jsonl"
    output = tmp_path / "out.jsonl"
    rows = [{"text": "fn main() {}"}, {"text": "fn main() {}"}, {"text": "print(1)"}]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    assert deduplicate_jsonl(source, output) == (3, 2)


def test_repository_split_is_stable():
    assert split_for_repository("owner/project") == split_for_repository("owner/project")
