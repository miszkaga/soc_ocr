import json
from pathlib import Path

import pytest

from ocr.runconfig import RunOptions, load

REPO = Path(__file__).resolve().parent.parent


def _write(tmp_path, data):
    p = tmp_path / "run.json"
    p.write_text(json.dumps(data))
    return p


def test_the_example_file_is_valid_and_gives_the_defaults(tmp_path):
    o = load(REPO / "run.example.json", tmp_path)
    assert o.mode == "ocr+anonymize" and o.input == tmp_path / "input" and o.output == tmp_path / "out"
    assert o.recursive and o.clean_output and not o.dry_run and not o.narrowed
    assert o.outputs == {"boxes": True, "overlay": True, "redacted": True, "json": True}
    assert (o.native_text, o.pages, o.mark_uncertain, o.skip_unchanged, o.redact_with) == \
        ("all", None, False, False, "anonymized")


def test_without_a_file_the_defaults_apply_and_the_toml_decides_the_mode(tmp_path):
    o = load(None, tmp_path)
    assert o == RunOptions() and o.input is None
    assert o.resolved_mode(True) == "ocr+anonymize" and o.resolved_mode(False) == "ocr"


def test_file_patterns_select_by_path_inside_the_input_ignoring_case(tmp_path):
    o = load(_write(tmp_path, {"files": ["ca01/*", "*.PDF"], "exclude": ["*draft*"]}), tmp_path)
    assert o.narrowed
    assert o.selects("CA01/shot.png") and o.selects("CA02/doc.pdf")
    assert not o.selects("CA02/shot.png") and not o.selects("CA01/draft.png")
    assert load(_write(tmp_path, {"files": "CA02/*"}), tmp_path).files == ("CA02/*",)  # one pattern as text


def test_paths_outputs_and_limits(tmp_path):
    o = load(_write(tmp_path, {"input": "docs", "output": "/abs/out", "outputs": {"overlay": False},
                               "max_memory_gb": 4, "_note": "comments are ignored"}), tmp_path)
    assert o.input == tmp_path / "docs" and o.output == Path("/abs/out") and o.max_memory_gb == 4.0
    assert o.outputs == {"boxes": True, "overlay": False, "redacted": True, "json": True}


@pytest.mark.parametrize("data, message", [
    ({"mode": "redact"}, "mode must be one of"),
    ({"recursiv": True}, "unknown option"),
    ({"files": [1]}, "list of patterns"),
    ({"outputs": {"pictures": True}}, "unknown output"),
    ({"dry_run": "yes"}, "true or false"),
    ({"max_memory_gb": -1}, ">= 0"),
    ({"native_text": "everything"}, "native_text must be one of"),
    ({"redact_with": "black"}, "redact_with must be one of"),
    ({"pages": "3-1"}, "not a valid range"),
    ({"pages": "x"}, "not a page or a range"),
    ({"mark_uncertain": 1}, "true or false"),
])
def test_mistakes_are_named(tmp_path, data, message):
    with pytest.raises(ValueError, match=message):
        load(_write(tmp_path, data), tmp_path)


def test_broken_json_is_reported(tmp_path):
    p = tmp_path / "run.json"
    p.write_text('{"mode": "ocr",}')
    with pytest.raises(ValueError, match="not valid JSON"):
        load(p, tmp_path)


def test_pages_and_the_other_run_options(tmp_path):
    o = load(_write(tmp_path, {"pages": "1-3, 7,10-", "native_text": "all", "mark_uncertain": True,
                               "skip_unchanged": True, "redact_with": "anonymized"}), tmp_path)
    assert o.pages == ((1, 3), (7, 7), (10, None))
    assert [n for n in range(1, 13) if o.page_selected(n)] == [1, 2, 3, 7, 10, 11, 12]
    assert (o.native_text, o.mark_uncertain, o.skip_unchanged, o.redact_with) == ("all", True, True, "anonymized")
    assert load(_write(tmp_path, {"pages": [2, 4]}), tmp_path).pages == ((2, 2), (4, 4))
    assert RunOptions().page_selected(99)
