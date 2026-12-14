"""Command line: OCR every PDF and image in a folder and its subfolders.

    python -m ocr                      # reads input/ into out/ (both next to the engine),
                                       # with the options of run.json when it exists
    python -m ocr extract [FOLDER] [-o OUT] [--top-only] [--config RUN.json] [--mode MODE]
                          [--files PATTERN ...] [--dry-run]

What to run and on which files (OCR only, OCR + anonymisation, or anonymisation again of text
already read; file patterns; which pictures to write) is set in run.json (ocr/runconfig.py,
example: run.example.json); command line options override it.

The output folder mirrors the input tree: every file gets its own folder at the same place,
``input/a/doc.pdf`` -> ``out/a/doc.pdf/``, holding:

- ``text.txt``: the text read, one section per image file or per PDF region (with
  ``native_text: "all"`` first the page's own PDF text outside the regions; with
  ``mark_uncertain`` words needing review as ⟦word⟧);
- ``text_anonymized.txt`` (``[anonymize] enabled``): the same text anonymised (ocr/anonymize.py:
  names, organisations, places, job titles, e-mails, phone numbers, listed companies);
- ``boxes/``: the image, or every PDF page with something read, with a box around each word
  read (green: accepted, red: needs review; PDF regions outlined in blue);
- ``overlay/``: the same with the text read written into the boxes, next to the image, for
  checking a result by eye;
- ``redacted/``: with ``redact_with: "anonymized"`` (run.json) the words anonymisation replaced
  erased and its labels written in their place, after all files are read and anonymised (each
  file again in its own process); with ``"read"`` (``[redact] preview``) a test - every word
  box filled black and the text read written into it in red;
- ``<file>.json``: the full result, contract ocr/v1 (ocr/schema.py), and ``review/``: a crop
  of every word that needs review.

Every file is read in its own process under a memory limit (``[limits]``, ocr/isolate.py): a
file needing more is reported FAILED and the rest goes on, instead of the machine freezing.
Each run first removes the file folders the previous one wrote (marked by ``.ocr_output``,
which also keeps the file's SHA-256 and the options: ``skip_unchanged`` keeps those results);
other files in the output folder are left alone. Everything runs locally; nothing is sent
anywhere.

PDF pages are inventoried (ocr/pdf_regions.py); every region (embedded image, scanned page,
vector diagram, logo) is rendered at ``[render] dpi``. Text the PDF keeps as text inside a
region (labels of vector diagrams) is taken as it is (ocr/pdf_text.py: exact, accepted,
reason "native"); OCR reads the rest (outlined text, pictures), and OCR words repeating native
text are dropped. An image file is one region of kind ``image``.
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import sys
import time
from pathlib import Path

from PIL import Image, ImageOps

from ocr import layout
from ocr.config import Config, load_config
from ocr.engines.base import OcrEngine, OcrWord
from ocr.pdf_text import inside, native_words
from ocr.redact import preview
from ocr.review import draw_boxes, draw_text_overlay, save_crop
from ocr.runconfig import MARK, RunOptions
from ocr.schema import SCHEMA, validate

REPO = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = REPO / "input"
DEFAULT_OUT = REPO / "out"
PDF_SUFFIXES = {".pdf"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp", ".gif"}


def input_files(folder: Path, recursive: bool, skip: Path | None = None) -> list[Path]:
    """PDFs and images in the folder, in a stable order; ``skip`` (the output folder) excluded."""
    pattern = "**/*" if recursive else "*"
    out = []
    for p in sorted(folder.glob(pattern)):
        if not p.is_file() or p.suffix.lower() not in PDF_SUFFIXES | IMAGE_SUFFIXES:
            continue
        if skip is not None and p.resolve().is_relative_to(skip.resolve()):
            continue
        out.append(p)
    return out


def _r(v, n):
    return [round(float(x), n) for x in v]


def _word(w: OcrWord, to_pt) -> dict:
    return {"text": w.text, "conf": round(float(w.conf), 4), "char_conf": [round(float(c), 4) for c in w.char_conf],
            "bbox_px": _r(w.bbox_px, 1), "bbox_pt": None if to_pt is None else _r(to_pt(w.bbox_px), 2),
            "votes": w.votes or {}, "status": w.status or "accepted", "reason": w.reason}


def _region(rid: str, kind: str, image: Image.Image, words: list[OcrWord], bbox_px, bbox_pt, dpi, to_pt,
            review: list, review_dir: Path, json_dir: Path, extra: dict) -> dict:
    grouped = layout.lines(words)
    k = 0
    for line in grouped:
        for w in line:
            if w.status not in (None, "accepted"):
                crop = ""
                if review_dir is not None:  # no json written: no crops either
                    path = review_dir / f"{rid}_w{k:04d}.png"
                    save_crop(image, w, path)
                    crop = str(path.relative_to(json_dir))
                review.append({"region": rid, "word": k, "text": w.text, "reason": w.reason or "uncertain",
                               "votes": w.votes or {}, "crop": crop})
            k += 1
    status = "uncertain" if any(w.status not in (None, "accepted") for w in words) else "accepted"
    return {"id": rid, "kind": kind, "bbox_pt": bbox_pt, "bbox_px": bbox_px, "render_dpi": dpi,
            "status": status, **extra,
            "lines": [{"words": [_word(w, to_pt) for w in line]} for line in grouped],
            "text": layout.text(grouped)}


def without_native(ocr_words: list[OcrWord], native: list[OcrWord], min_overlap: float) -> list[OcrWord]:
    """OCR words that do not repeat native text: a word overlapping native words by at least
    ``min_overlap`` of its box is the same text read twice."""
    def inter(a, b):
        return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))

    out = []
    for w in ocr_words:
        area = max(1e-6, (w.bbox_px[2] - w.bbox_px[0]) * (w.bbox_px[3] - w.bbox_px[1]))
        if sum(inter(w.bbox_px, n.bbox_px) for n in native) < min_overlap * area:
            out.append(w)
    return out


def native_outside(natives, regions) -> tuple[str, list]:
    """The page's native words outside every region as text in reading order, and as lines
    of {"text", "bbox_pt"}."""
    words = [OcrWord(w.text, w.box, 1.0, [1.0] * len(w.text), "accepted", "native", None)
             for w in natives if not any(inside(w, tuple(r.bbox_pt)) for r in regions)]
    grouped = layout.lines(words)
    return layout.text(grouped), [[{"text": w.text, "bbox_pt": _r(w.bbox_px, 2)} for w in line] for line in grouped]


def extract_pdf(path: Path, engine: OcrEngine, cfg: Config, review_dir: Path, json_dir: Path,
                on_page=None, pages=None, native_all: bool = False) -> tuple[list, list]:
    """Pages (contract ocr/v1) and review items; every page read is handed to ``on_page(name,
    image, words as (box, text, accepted), region boxes)`` as soon as it is done, so a long
    PDF does not keep all its page images. ``pages``: a test of the page number (None: all);
    ``native_all``: every page also gets the PDF's own text outside its regions
    (``native_text``, ``native_lines``)."""
    import pypdfium2 as pdfium

    from ocr.pdf_regions import crop_region, inventory, render_page

    dpi = cfg.render.dpi
    s = dpi / 72
    inv = inventory(path, cfg.regions)
    out_pages, review = [], []
    pdf = pdfium.PdfDocument(str(path))
    try:
        for page in inv.pages:
            if pages is not None and not pages(page.page):
                continue
            regions = []
            page_img = render_page(pdf, page.page, dpi) if page.regions else None
            natives = []
            if (page.regions and cfg.native_text.enabled) or native_all:
                pdf_page = pdf[page.page - 1]
                l, _, _, t = pdf_page.get_bbox()
                natives = native_words(pdf_page, (l, t), cfg.native_text.word_gap_em)
            for r in page.regions:
                img = crop_region(page_img, r.bbox_pt, dpi)
                ox, oy = round(r.bbox_pt[0] * s), round(r.bbox_pt[1] * s)
                to_pt = (lambda b, ox=ox, oy=oy: ((ox + b[0]) / s, (oy + b[1]) / s, (ox + b[2]) / s, (oy + b[3]) / s))
                native = [OcrWord(w.text, (w.box[0] * s - ox, w.box[1] * s - oy, w.box[2] * s - ox, w.box[3] * s - oy),
                                  1.0, [1.0] * len(w.text), "accepted", "native", {"pdf": w.text})
                          for w in natives if inside(w, tuple(r.bbox_pt))]
                if not cfg.native_text.enabled:
                    native = []
                words = native + without_native(engine.read(img), native, cfg.native_text.ocr_overlap)
                regions.append(_region(r.id, r.kind, img, words, [ox, oy, ox + img.width, oy + img.height],
                                       _r(r.bbox_pt, 2), dpi, to_pt, review, review_dir, json_dir,
                                       {"native_chars": r.native_chars, "native_words": len(native)}))
            entry = {"page": page.page, "width_pt": round(page.width_pt, 2), "height_pt": round(page.height_pt, 2),
                     "rotation": page.rotation, "native_chars": page.native_chars, "regions": regions}
            if native_all:
                entry["native_text"], entry["native_lines"] = native_outside(natives, page.regions)
            out_pages.append(entry)
            if regions:
                words = [((reg["bbox_px"][0] + w["bbox_px"][0], reg["bbox_px"][1] + w["bbox_px"][1],
                           reg["bbox_px"][0] + w["bbox_px"][2], reg["bbox_px"][1] + w["bbox_px"][3]),
                          w["text"], w["status"] == "accepted")
                         for reg in regions for line in reg["lines"] for w in line["words"]]
                if on_page is not None:
                    on_page(f"p{page.page}", page_img, words, [reg["bbox_px"] for reg in regions])
    finally:
        pdf.close()
    return out_pages, review


def extract_image(path: Path, engine: OcrEngine, review_dir: Path, json_dir: Path, on_page=None) -> tuple[list, list]:
    with Image.open(path) as im:
        img = ImageOps.exif_transpose(im.convert("RGB"))  # first frame; photos turned upright
    review = []
    region = _region("p1r1", "image", img, engine.read(img), [0, 0, img.width, img.height], None, None, None,
                     review, review_dir, json_dir, {})
    words = [(w["bbox_px"], w["text"], w["status"] == "accepted") for line in region["lines"] for w in line["words"]]
    pages = [{"page": 1, "width_px": img.width, "height_px": img.height, "regions": [region]}]
    if on_page is not None:
        on_page("", img, words, [])
    return pages, review


def extract_file(path: Path, rel: str, engine: OcrEngine, cfg: Config, file_dir: Path,
                 opts: RunOptions | None = None, preview_redacted: bool = True) -> dict:
    """Read one file; write its json (with review crops) and its images with boxes into its
    folder - those of ``opts.outputs`` ({"boxes", "overlay", "redacted", "json": bool}); the
    redaction preview only with ``preview_redacted`` (else redacted/ comes after anonymisation).
    ``opts.pages`` and ``opts.native_text`` apply to PDFs."""
    opts = opts or RunOptions()
    want = {"boxes": True, "overlay": True, "redacted": True, "json": True, **opts.outputs}
    json_path = file_dir / f"{path.name}.json"
    review_dir = file_dir / "review" if want["json"] else None

    def save_pictures(name, image, words, regions):
        pictures = []
        if want["boxes"]:
            pictures.append(("boxes", lambda: draw_boxes(image, [(b, ok) for b, _, ok in words], regions)))
        if want["overlay"]:
            pictures.append(("overlay", lambda: draw_text_overlay(image, words, regions)))
        if want["redacted"] and cfg.redact.preview and preview_redacted:
            pictures.append(("redacted", lambda: preview(image, [(tuple(b), t) for b, t, _ in words], cfg.redact)))
        for kind, draw in pictures:
            target = picture_path(file_dir, kind, path.name, name)
            target.parent.mkdir(parents=True, exist_ok=True)
            draw().save(target)

    if path.suffix.lower() in PDF_SUFFIXES:
        pages, review = extract_pdf(path, engine, cfg, review_dir, file_dir, save_pictures,
                                    opts.page_selected if opts.pages is not None else None, opts.native_text == "all")
    else:
        pages, review = extract_image(path, engine, review_dir, file_dir, save_pictures)
    doc = {"schema": SCHEMA, "source": rel, "engine": engine.name, "engine_versions": engine.versions(),
           "created": dt.datetime.now().isoformat(timespec="seconds"), "pages": pages, "review": review}
    problems = validate(doc)
    if problems:
        raise ValueError(f"output does not match {SCHEMA}: {problems[:5]}")
    file_dir.mkdir(parents=True, exist_ok=True)
    if want["json"]:
        json_path.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    return doc


def picture_path(file_dir: Path, kind: str, name: str, page: str = "") -> Path:
    """``<kind>/shot.png`` for an image (``shot.jpg.png`` for other formats: always PNG),
    ``<kind>/p1.png`` for page 1 of a PDF; kind is boxes, overlay or redacted."""
    if page:
        return file_dir / kind / f"{page}.png"
    return file_dir / kind / (name if name.lower().endswith(".png") else f"{name}.png")


MARKER = ".ocr_output"
LEGACY_OUTPUTS = ("text.txt", "text_anonymized.txt", "boxes", "overlay", "redacted", "json")


def _remove_file_dir(file_dir: Path, out_dir: Path) -> None:
    """A file folder written by an earlier run, and the folders it leaves empty."""
    import shutil

    shutil.rmtree(file_dir)
    parent = file_dir.parent
    while parent != out_dir and parent.is_relative_to(out_dir) and not any(parent.iterdir()):
        parent.rmdir()
        parent = parent.parent


def clean_output(out_dir: Path, only: list[str] | None = None, keep: set[str] | frozenset = frozenset()) -> None:
    """Remove what an earlier run wrote: every file folder marked with ``.ocr_output`` (and
    folders left empty by that), plus the single-folder outputs of older versions; with
    ``only`` (paths inside the input), just the folders of those files; folders of the files
    in ``keep`` stay. Other files in the output folder are left alone."""
    import shutil

    if not out_dir.is_dir():
        return
    if only is not None:
        for rel in only:
            if (out_dir / rel / MARKER).exists():
                _remove_file_dir(out_dir / rel, out_dir)
        return
    for name in LEGACY_OUTPUTS:
        p = out_dir / name
        if p.is_dir() and not p.is_symlink() and not (p / MARKER).exists():
            shutil.rmtree(p)
        elif p.is_file() or p.is_symlink():
            p.unlink()
    for marker in sorted(out_dir.rglob(MARKER), key=lambda m: len(m.parts), reverse=True):
        if marker.parent.relative_to(out_dir).as_posix() in keep:
            continue
        if marker.parent.exists():
            _remove_file_dir(marker.parent, out_dir)


def region_text(reg: dict, mark: bool = False) -> str:
    """The region's text; with ``mark`` every word needing review as ⟦word⟧."""
    if not mark:
        return reg["text"]
    a, b = MARK
    return "\n".join(" ".join(w["text"] if w["status"] == "accepted" else f"{a}{w['text']}{b}" for w in line["words"])
                     for line in reg["lines"])


def text_section(doc: dict, mark: bool = False) -> str:
    """The file's part of text.txt: per page its native text outside the regions (when it was
    taken, native_text "all"), then a header per region read and its text."""
    parts = []
    for page in doc["pages"]:
        if page.get("native_text"):
            parts.append(f"=== {doc['source']} | page {page['page']} | native text ===\n{page['native_text']}\n")
        for reg in page["regions"]:
            where = doc["source"] if reg["kind"] == "image" else \
                f"{doc['source']} | page {page['page']} | {reg['id']} {reg['kind']}"
            n = sum(w["status"] != "accepted" for line in reg["lines"] for w in line["words"])
            parts.append(f"=== {where}" + (f" | {n} to review" if n else "") + " ===\n"
                         + (region_text(reg, mark) or "(no text found)") + "\n")
    if not parts:
        parts.append(f"=== {doc['source']} ===\n(no images or diagrams to read)\n")
    return "\n".join(parts) + "\n"


def redaction_layout(doc: dict) -> list[dict]:
    """What redaction needs of a result: per page read, its picture's name (as in boxes/) and
    its text blocks - each region, and the native text outside them - as lines of (box in
    pixels of the page picture at ``render_dpi``, or in points with "pt", word)."""
    out = []
    for page in doc["pages"]:
        blocks = []
        for reg in page["regions"]:
            ox, oy = reg["bbox_px"][0], reg["bbox_px"][1]
            blocks.append({"pt": False, "lines": [[((ox + w["bbox_px"][0], oy + w["bbox_px"][1],
                                                     ox + w["bbox_px"][2], oy + w["bbox_px"][3]), w["text"])
                                                   for w in line["words"]] for line in reg["lines"]]})
        if page.get("native_lines"):
            blocks.append({"pt": True, "lines": [[(tuple(w["bbox_pt"]), w["text"]) for w in line]
                                                 for line in page["native_lines"]]})
        if any(b["lines"] for b in blocks):
            image = len(page["regions"]) == 1 and page["regions"][0]["kind"] == "image"
            out.append({"name": "" if image else f"p{page['page']}", "page": page["page"], "blocks": blocks})
    return out


def summary(doc: dict, mark: bool = False, layout_for_redaction: bool = False) -> dict:
    regions = [r for p in doc["pages"] for r in p["regions"]]
    out = {"text": text_section(doc, mark), "pages": len(doc["pages"]), "regions": len(regions),
           "words": sum(len(l["words"]) for r in regions for l in r["lines"]), "review": len(doc["review"])}
    if layout_for_redaction:
        out["layout"] = redaction_layout(doc)
    return out


def read_file(path: Path, rel: str, file_dir: Path, cfg: Config, opts: RunOptions | None = None,
              preview_redacted: bool = True, layout_for_redaction: bool = False) -> dict:
    """One file read in its own process (ocr/isolate.py): the engines are made there, so what
    they keep between images goes with the process."""
    from ocr.engines.registry import create

    opts = opts or RunOptions()
    doc = extract_file(path, rel, create("consensus", config=cfg), cfg, file_dir, opts, preview_redacted)
    return summary(doc, opts.mark_uncertain, layout_for_redaction)


def redaction_plan(layout_: list[dict], cfg: Config) -> list[dict]:
    """Per page: its picture's name and number, and the spans anonymisation replaces (label,
    word boxes in page pixels line by line) - found by ocr/anonymize.py in each text block."""
    from ocr.anonymize import word_spans

    s = cfg.render.dpi / 72
    plan = []
    for page in layout_:
        spans = []
        for block in page["blocks"]:
            lines = block["lines"]
            for label, hit in word_spans([[t for _, t in line] for line in lines], cfg.anonymize):
                rows: dict[int, list] = {}
                for li, wi in hit:
                    box = lines[li][wi][0]
                    rows.setdefault(li, []).append(tuple(v * s for v in box) if block["pt"] else tuple(box))
                spans.append((label, [rows[li] for li in sorted(rows)]))
        plan.append({"name": page["name"], "page": page["page"], "spans": spans})
    return plan


def redact_file(path: Path, file_dir: Path, cfg: Config, plan: list[dict]) -> int:
    """redacted/: every page of the plan with the anonymised words erased and their labels
    written in (ocr/redact.py); in its own process, like the reading. Returns the spans."""
    import shutil

    from ocr.redact import redact_spans

    target_dir = file_dir / "redacted"
    if target_dir.is_dir():
        shutil.rmtree(target_dir)
    n = 0
    if path.suffix.lower() in PDF_SUFFIXES:
        import pypdfium2 as pdfium

        from ocr.pdf_regions import render_page

        pdf = pdfium.PdfDocument(str(path))
        try:
            pictures = ((p, lambda p=p: render_page(pdf, p["page"], cfg.render.dpi)) for p in plan)
            n = _redact_pictures(pictures, path, file_dir, cfg, redact_spans)
        finally:
            pdf.close()
    else:
        def load():
            with Image.open(path) as im:
                return ImageOps.exif_transpose(im.convert("RGB"))
        n = _redact_pictures(((p, load) for p in plan), path, file_dir, cfg, redact_spans)
    return n


def _redact_pictures(pictures, path, file_dir, cfg, redact_spans) -> int:
    n = 0
    for page, load in pictures:
        target = picture_path(file_dir, "redacted", path.name, page["name"])
        target.parent.mkdir(parents=True, exist_ok=True)
        redact_spans(load(), page["spans"], cfg.redact).save(target)
        n += len(page["spans"])
    return n


def selected_files(folder: Path, out_dir: Path, opts: RunOptions) -> list[Path]:
    return [p for p in input_files(folder, opts.recursive, skip=out_dir)
            if opts.selects(p.relative_to(folder).as_posix())]


def anonymize_texts(items: list[tuple[Path, str]], cfg: Config, log) -> None:
    """text_anonymized.txt next to every text.txt; after all files are read, so the spaCy model
    is not held in memory while they are."""
    from ocr.anonymize import anonymize_sections, warn_if_unavailable

    warn_if_unavailable(cfg.anonymize, log)
    t0 = time.perf_counter()
    for file_dir, text in items:
        (file_dir / "text_anonymized.txt").write_text(anonymize_sections(text, cfg.anonymize), encoding="utf-8")
    print(f"text_anonymized.txt ({len(items)} files): {time.perf_counter() - t0:.1f}s", file=log, flush=True)


def read_folders(out_dir: Path, opts: RunOptions) -> list[tuple[str, Path]]:
    """(path inside the input, file folder) of every file already read into ``out_dir``."""
    out = []
    for marker in sorted(out_dir.rglob(MARKER)) if out_dir.is_dir() else []:
        rel = marker.parent.relative_to(out_dir).as_posix()
        if opts.selects(rel):
            out.append((rel, marker.parent))
    return out


def file_hash(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def options_hash(opts: RunOptions, cfg: Config, redacted: str | None) -> str:
    """What decides a file's results besides its content (skip_unchanged): the engine config
    (without the memory limits; with the anonymisation only when it draws redacted/) and the
    run options shaping the output. ``redacted``: "preview", "anonymized" or None."""
    import hashlib

    engine = dataclasses.asdict(cfg)
    engine.pop("limits", None)
    if redacted != "anonymized":
        engine.pop("anonymize", None)
    key = {"engine": engine, "outputs": opts.outputs, "pages": opts.pages, "native_text": opts.native_text,
           "mark_uncertain": opts.mark_uncertain, "redacted": redacted}
    return hashlib.sha256(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()


def _marker(file_dir: Path, rel: str, sha: str | None = None, options: str | None = None) -> None:
    info = {"note": f"written by python -m ocr for {rel}; removed by the next run", "source": rel}
    if sha:
        info.update(sha256=sha, options=options)
    (file_dir / MARKER).write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")


def unchanged(file_dir: Path, sha: str, options: str, anonymized: bool) -> bool:
    """Were the results in ``file_dir`` written for this content with these options?"""
    try:
        info = json.loads((file_dir / MARKER).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (isinstance(info, dict) and info.get("sha256") == sha and info.get("options") == options
            and (file_dir / "text.txt").exists() and (not anonymized or (file_dir / "text_anonymized.txt").exists()))


def redact_all(jobs: list[tuple[Path, str, Path, list]], cfg: Config, log, isolated: bool) -> set[str]:
    """redacted/ with the anonymised words erased for every (source, rel, file folder,
    redaction layout); returns the rels that failed."""
    from ocr.isolate import memory_limit, run_limited

    t0, failed = time.perf_counter(), set()
    limit = memory_limit(cfg.limits.max_memory_gb, cfg.limits.reserve_gb) if isolated else None
    for path, rel, file_dir, layout_ in jobs:
        try:
            plan = redaction_plan(layout_, cfg)
        except Exception as e:  # noqa: BLE001 - one file must not stop the rest
            status, result = "error", f"{type(e).__name__}: {e}"
        else:
            if not isolated:
                try:
                    status, result = "ok", redact_file(path, file_dir, cfg, plan)
                except Exception as e:  # noqa: BLE001
                    status, result = "error", f"{type(e).__name__}: {e}"
            else:
                status, result = run_limited(redact_file, (path, file_dir, cfg, plan), limit, cfg.limits.poll_s)
        if status != "ok":
            failed.add(rel)
            print(f"redacted/ {rel}: FAILED {result}", file=log, flush=True)
    print(f"redacted/ with the anonymised words erased ({len(jobs)} files): {time.perf_counter() - t0:.1f}s",
          file=log, flush=True)
    return failed


def run(folder: Path, out_dir: Path, recursive: bool = True, engine: OcrEngine | None = None,
        cfg: Config | None = None, log=None, opts: RunOptions | None = None) -> int:
    """OCR every selected file of the folder (and its subfolders) into
    ``out_dir/<path of the file>/``; returns the number of files that failed.

    ``opts`` (run.json): mode, file patterns, outputs, cleaning, pages, native text, marks,
    skipping unchanged files, redaction; None: every file, everything.
    Without ``engine`` every file is read in its own process under the memory limit of
    ``[limits]`` (ocr/isolate.py); a given engine (tests) reads them in this process."""
    from ocr.isolate import GB, memory_limit, run_limited

    log = log or sys.stderr
    cfg = cfg or load_config()
    opts = dataclasses.replace(opts or RunOptions(), recursive=recursive)
    mode = opts.resolved_mode(cfg.anonymize.enabled)
    redacted = None
    if opts.outputs.get("redacted", True):
        redacted = "anonymized" if opts.redact_with == "anonymized" and mode != "ocr" else \
            ("preview" if cfg.redact.preview else None)
    if mode == "anonymize":
        found = read_folders(out_dir, opts)
        items = [(d, (d / "text.txt").read_text(encoding="utf-8")) for _, d in found if (d / "text.txt").exists()]
        if items:
            anonymize_texts(items, cfg, log)
        failed = len(found) - len(items)
        if redacted == "anonymized":
            jobs = []
            for rel, d in found:
                src, js = folder / rel, d / f"{Path(rel).name}.json"
                if src.is_file() and js.is_file():
                    jobs.append((src, rel, d, redaction_layout(json.loads(js.read_text(encoding="utf-8")))))
                else:
                    print(f"redacted/ {rel}: not redone (needs the file in {folder} and its json)", file=log)
            if jobs:
                failed += len(redact_all(jobs, cfg, log, engine is None))
        return failed
    limit = memory_limit(cfg.limits.max_memory_gb, cfg.limits.reserve_gb) if engine is None else None
    if engine is None:
        print("memory limit per file: " + (f"{limit / GB:.1f} GB" if limit else "none"), file=log, flush=True)
    files = selected_files(folder, out_dir, opts)
    rels = [p.relative_to(folder).as_posix() for p in files]
    options = options_hash(opts, cfg, redacted)
    shas, keep = {}, set()
    if opts.skip_unchanged:
        for path, rel in zip(files, rels):
            shas[rel] = file_hash(path)
            if unchanged(out_dir / rel, shas[rel], options, mode == "ocr+anonymize"):
                keep.add(rel)
    if opts.clean_output:
        if opts.narrowed:
            clean_output(out_dir, only=[r for r in rels if r not in keep])
        else:
            clean_output(out_dir, keep=keep)
    out_dir.mkdir(parents=True, exist_ok=True)
    failed, written, jobs, done = 0, [], [], []
    for i, (path, rel) in enumerate(zip(files, rels), 1):
        file_dir = out_dir / rel
        if rel in keep:
            print(f"[{i}/{len(files)}] {rel}: unchanged, results kept", file=log, flush=True)
            continue
        file_dir.mkdir(parents=True, exist_ok=True)
        _marker(file_dir, rel)
        t0 = time.perf_counter()
        args = (path, rel, file_dir, cfg, opts, redacted == "preview", redacted == "anonymized")
        if engine is not None:
            try:
                doc = extract_file(path, rel, engine, cfg, file_dir, opts, redacted == "preview")
                status, result = "ok", summary(doc, opts.mark_uncertain, redacted == "anonymized")
            except Exception as e:  # one broken file must not stop the folder
                status, result = "error", f"{type(e).__name__}: {e}"
        else:
            status, result = run_limited(read_file, args, limit, cfg.limits.poll_s)
            if status == "memory":
                result = (f"out of memory: more than the limit of {limit / GB:.1f} GB ([limits] in "
                          "config/default.toml or max_memory_gb in run.json; close other programs or raise it)")
        if status == "ok":
            text = result["text"]
            print(f"[{i}/{len(files)}] {rel}: {result['pages']} pages, {result['regions']} regions, "
                  f"{result['words']} words, {result['review']} to review, {time.perf_counter() - t0:.1f}s",
                  file=log, flush=True)
            done.append((path, rel, file_dir))
            if "layout" in result:
                jobs.append((path, rel, file_dir, result["layout"]))
        else:
            failed += 1
            text = f"=== {rel} ===\n(could not be read: {result})\n\n"
            print(f"[{i}/{len(files)}] {rel}: FAILED {result}", file=log, flush=True)
        (file_dir / "text.txt").write_text(text, encoding="utf-8")
        written.append((file_dir, text))
    if mode == "ocr+anonymize" and written:
        anonymize_texts(written, cfg, log)
    bad = redact_all(jobs, cfg, log, engine is None) if jobs else set()
    failed += len(bad)
    for path, rel, file_dir in done:  # only files read whole count as done (skip_unchanged)
        if rel not in bad:
            _marker(file_dir, rel, shas.get(rel) or file_hash(path), options)
    return failed


DEFAULT_RUN_CONFIG = REPO / "run.json"


def main(argv: list[str]) -> int:
    from ocr import runconfig

    ap = argparse.ArgumentParser(prog="python -m ocr", description="Local OCR of images and diagrams in PDFs. "
                                 "Without arguments: python -m ocr extract, with the options of run.json "
                                 "(input/ -> out/, subfolders included, OCR + anonymisation).")
    sub = ap.add_subparsers(dest="cmd")
    ex = sub.add_parser("extract", help="OCR every PDF and image in a folder")
    ex.add_argument("folder", type=Path, nargs="?", default=None, help="folder to read (default: input of run.json, "
                    f"else {DEFAULT_INPUT})")
    ex.add_argument("-o", "--out", type=Path, default=None, help=f"output folder (default: output of run.json, "
                    f"else {DEFAULT_OUT})")
    ex.add_argument("--config", type=Path, default=None, help=f"run options (default: {DEFAULT_RUN_CONFIG} if it exists)")
    ex.add_argument("--mode", choices=runconfig.MODES, default=None, help="ocr, ocr+anonymize, or anonymize "
                    "(again, the text already read)")
    ex.add_argument("--files", nargs="+", default=None, metavar="PATTERN",
                    help='only these files, e.g. "CA01/*" "*.pdf" (path inside the folder, case ignored)')
    ex.add_argument("--dry-run", action="store_true", help="only list the files that would be read")
    ex.add_argument("--pages", default=None, metavar="RANGES", help='PDF pages to read, e.g. "1-3,7,10-"')
    ex.add_argument("--native-text", choices=runconfig.NATIVE_TEXT, default=None,
                    help="all: also the PDF's own text outside the regions read")
    ex.add_argument("--mark-uncertain", action="store_true", help="words needing review as ⟦word⟧ in text.txt")
    ex.add_argument("--skip-unchanged", action="store_true", help="keep the results of files read before "
                    "with the same content and options")
    ex.add_argument("--redact-with", choices=runconfig.REDACT_WITH, default=None,
                    help="redacted/: read = test preview, anonymized = anonymised words erased, labels written")
    ex.add_argument("--top-only", action="store_true", help="skip subfolders")
    ex.add_argument("-r", "--recursive", action="store_true", help=argparse.SUPPRESS)  # the default now
    args = ap.parse_args(argv or ["extract"])
    config = args.config or (DEFAULT_RUN_CONFIG if DEFAULT_RUN_CONFIG.exists() else None)
    if args.config is not None and not args.config.exists():
        print(f"no such run config: {args.config}", file=sys.stderr)
        return 2
    try:
        opts = runconfig.load(config, REPO)
    except ValueError as e:
        print(f"run config: {e}", file=sys.stderr)
        return 2
    over = {}
    if args.folder is not None:
        over["input"] = args.folder
    if args.out is not None:
        over["output"] = args.out
    if args.top_only:
        over["recursive"] = False
    if args.mode is not None:
        over["mode"] = args.mode
    if args.files is not None:
        over["files"] = tuple(args.files)
    if args.dry_run:
        over["dry_run"] = True
    if args.pages is not None:
        try:
            over["pages"] = runconfig.parse_pages(args.pages)
        except ValueError as e:
            print(f"--{e}", file=sys.stderr)
            return 2
    if args.native_text is not None:
        over["native_text"] = args.native_text
    if args.mark_uncertain:
        over["mark_uncertain"] = True
    if args.skip_unchanged:
        over["skip_unchanged"] = True
    if args.redact_with is not None:
        over["redact_with"] = args.redact_with
    opts = dataclasses.replace(opts, **over)
    opts = dataclasses.replace(opts, input=opts.input or DEFAULT_INPUT, output=opts.output or DEFAULT_OUT)
    cfg = load_config(opts.engine_config) if opts.engine_config else load_config()
    if opts.max_memory_gb is not None:
        cfg = dataclasses.replace(cfg, limits=dataclasses.replace(cfg.limits, max_memory_gb=opts.max_memory_gb))
    mode = opts.resolved_mode(cfg.anonymize.enabled)
    if config is not None:
        print(f"run options: {config}", file=sys.stderr)
    if opts.redact_with == "anonymized" and mode == "ocr" and opts.outputs.get("redacted", True):
        print("redact_with anonymized needs anonymisation (mode ocr+anonymize or anonymize): "
              "redacted/ is the test preview this time", file=sys.stderr)
    if mode == "anonymize":
        found = read_folders(opts.output, opts)
        if not found:
            print(f"nothing read yet in {opts.output} (for these files): run the OCR first", file=sys.stderr)
            return 2
        print(f"mode anonymize: {len(found)} files already read in {opts.output}", file=sys.stderr)
        if opts.dry_run:
            print("\n".join(rel for rel, _ in found))
            return 0
        failed = run(opts.input, opts.output, opts.recursive, cfg=cfg, opts=opts)
        print(f"done: {len(found) - failed} ok, {failed} without text.txt", file=sys.stderr)
        return 1 if failed else 0
    if not opts.input.is_dir():
        print(f"not a folder: {opts.input}", file=sys.stderr)
        return 2
    files = selected_files(opts.input, opts.output, opts)
    if not files:
        print(f"no PDF or image files in {opts.input}" + (" matching files/exclude" if opts.narrowed else
              ": put the files to read there"), file=sys.stderr)
        return 2
    print(f"mode {mode}: {len(files)} files -> {opts.output}", file=sys.stderr)
    if opts.dry_run:
        print("\n".join(p.relative_to(opts.input).as_posix() for p in files))
        return 0
    failed = run(opts.input, opts.output, opts.recursive, cfg=cfg, opts=opts)
    print(f"done: {len(files) - failed} ok, {failed} failed -> {opts.output}/<folder>/<file>/", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
