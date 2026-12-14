"""Run options of ``python -m ocr``, from a JSON file (``run.json`` next to the engine).

What to run and on which files; the engine's own parameters stay in config/default.toml.
``run.example.json`` (in git) shows every option; ``run.json`` is the user's copy and is kept
out of git, because it may name real documents. Keys starting with "_" are comments.

    {
      "mode": "ocr+anonymize",    # "ocr" | "ocr+anonymize" | "anonymize" (again, from the text
                                  #   already in the output folder, without OCR); left out:
                                  #   [anonymize] enabled of the TOML decides
      "input": "input",           # relative paths: from the engine's folder
      "output": "out",
      "recursive": true,
      "files": [],                # glob patterns on the path inside input (case ignored),
      "exclude": [],              #   e.g. "CA01/*", "*.pdf"; [] = every file
      "outputs": {"boxes": true, "overlay": true, "redacted": true, "json": true},
      "clean_output": true,       # remove earlier results first (only those of the selected
                                  #   files when "files"/"exclude" narrow the run)
      "dry_run": false,           # only list the files that would be read
      "max_memory_gb": null,      # overrides [limits] max_memory_gb
      "engine_config": null,      # another TOML instead of config/default.toml
      "native_text": "regions",   # "all": also the PDF's own text outside the regions read
                                  #   (letters, tables), in text.txt and so anonymised
      "pages": null,              # PDF pages to read, e.g. "1-3,7,10-"; null: all
      "mark_uncertain": false,    # words needing review written as ⟦word⟧ in text.txt
      "skip_unchanged": false,    # keep the results of files read before with the same
                                  #   content (SHA-256) and the same options
      "redact_with": "read"       # redacted/: "read" = test preview (boxes black, text read in
                                  #   red); "anonymized" = the words anonymisation replaced are
                                  #   erased and its labels written in their place
    }
"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from pathlib import Path

MODES = ("ocr", "ocr+anonymize", "anonymize")
PICTURES = ("boxes", "overlay", "redacted", "json")
NATIVE_TEXT = ("regions", "all")
REDACT_WITH = ("read", "anonymized")
MARK = ("\u27e6", "\u27e7")  # ⟦ ⟧: around words needing review (mark_uncertain)


def parse_pages(spec) -> tuple[tuple[int, int | None], ...]:
    """"1-3,7,10-" (or [1, 2]) as ranges (first, last; None: to the end). Raises ValueError."""
    if isinstance(spec, list):
        if not all(isinstance(x, int) and not isinstance(x, bool) and x >= 1 for x in spec):
            raise ValueError("pages: a list must hold page numbers >= 1")
        return tuple((x, x) for x in spec)
    if not isinstance(spec, str) or not spec.strip():
        raise ValueError('pages: e.g. "1-3,7,10-"')
    out = []
    for part in spec.replace(" ", "").split(","):
        a, dash, b = part.partition("-")
        try:
            first = int(a)
            last = (int(b) if b else None) if dash else first
        except ValueError:
            raise ValueError(f'pages: {part!r} is not a page or a range (e.g. "1-3,7,10-")') from None
        if first < 1 or (last is not None and last < first):
            raise ValueError(f"pages: {part!r} is not a valid range")
        out.append((first, last))
    return tuple(out)


@dataclass(frozen=True)
class RunOptions:
    mode: str | None = None
    input: Path | None = None   # None: the command line's default (input/ next to the engine)
    output: Path | None = None  # None: out/ next to the engine
    recursive: bool = True
    files: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()
    outputs: dict = field(default_factory=lambda: {k: True for k in PICTURES})
    clean_output: bool = True
    dry_run: bool = False
    max_memory_gb: float | None = None
    engine_config: Path | None = None
    native_text: str = "regions"
    pages: tuple[tuple[int, int | None], ...] | None = None
    mark_uncertain: bool = False
    skip_unchanged: bool = False
    redact_with: str = "read"

    def page_selected(self, n: int) -> bool:
        return self.pages is None or any(a <= n and (b is None or n <= b) for a, b in self.pages)

    def resolved_mode(self, anonymize_enabled: bool) -> str:
        """The mode, or without one in the file: OCR with anonymisation as [anonymize] enabled says."""
        return self.mode or ("ocr+anonymize" if anonymize_enabled else "ocr")

    @property
    def narrowed(self) -> bool:
        """True when only some of the files are selected."""
        return bool(self.files or self.exclude)

    def selects(self, rel: str) -> bool:
        """Does the run take the file at ``rel`` (path inside input, with /)?"""
        r = rel.lower()
        if self.files and not any(fnmatchcase(r, p.lower()) for p in self.files):
            return False
        return not any(fnmatchcase(r, p.lower()) for p in self.exclude)


def load(path: Path | None, base: Path) -> RunOptions:
    """Options from the JSON file (None or missing: the defaults); relative paths are taken
    from ``base`` (the engine's folder). Raises ValueError naming what is wrong."""
    raw = {}
    if path is not None and path.exists():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            raise ValueError(f"{path}: not valid JSON: {e}") from None
        if not isinstance(raw, dict):
            raise ValueError(f"{path}: expected a JSON object {{...}}")
    raw = {k: v for k, v in raw.items() if not k.startswith("_")}
    names = {f.name for f in dataclasses.fields(RunOptions)}
    unknown = sorted(raw.keys() - names)
    if unknown:
        raise ValueError(f"{path}: unknown option(s) {unknown}; known: {sorted(names)}")
    o = RunOptions()
    kw = {}
    if "mode" in raw:
        if raw["mode"] not in MODES:
            raise ValueError(f"{path}: mode must be one of {list(MODES)}, not {raw['mode']!r}")
        kw["mode"] = raw["mode"]
    for key in ("input", "output", "engine_config"):
        if raw.get(key) is not None:
            if not isinstance(raw[key], str):
                raise ValueError(f"{path}: {key} must be a path (text)")
            p = Path(raw[key]).expanduser()
            kw[key] = p if p.is_absolute() else base / p
    for key, allowed in (("native_text", NATIVE_TEXT), ("redact_with", REDACT_WITH)):
        if key in raw:
            if raw[key] not in allowed:
                raise ValueError(f"{path}: {key} must be one of {list(allowed)}, not {raw[key]!r}")
            kw[key] = raw[key]
    if raw.get("pages") is not None:
        try:
            kw["pages"] = parse_pages(raw["pages"])
        except ValueError as e:
            raise ValueError(f"{path}: {e}") from None
    for key in ("recursive", "clean_output", "dry_run", "mark_uncertain", "skip_unchanged"):
        if key in raw:
            if not isinstance(raw[key], bool):
                raise ValueError(f"{path}: {key} must be true or false")
            kw[key] = raw[key]
    for key in ("files", "exclude"):
        if key in raw:
            v = [raw[key]] if isinstance(raw[key], str) else raw[key]
            if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
                raise ValueError(f"{path}: {key} must be a list of patterns, e.g. [\"CA01/*\", \"*.pdf\"]")
            kw[key] = tuple(v)
    if "outputs" in raw:
        v = raw["outputs"]
        if not isinstance(v, dict) or not all(isinstance(x, bool) for x in v.values()):
            raise ValueError(f"{path}: outputs must be {{\"boxes\": true, ...}}")
        bad = sorted(v.keys() - set(PICTURES))
        if bad:
            raise ValueError(f"{path}: unknown output(s) {bad}; known: {list(PICTURES)}")
        kw["outputs"] = {**o.outputs, **v}
    if raw.get("max_memory_gb") is not None:
        v = raw["max_memory_gb"]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0:
            raise ValueError(f"{path}: max_memory_gb must be a number >= 0 (0: no limit)")
        kw["max_memory_gb"] = float(v)
    return dataclasses.replace(o, **kw)
