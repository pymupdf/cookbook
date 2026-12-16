"""
triage.py - route every PDF page to the cheapest extraction path that will work.

Requires PyMuPDF >= 2.2 (layout analysis is bundled since 2.0).

    python triage.py report.pdf                 # summary table
    python triage.py report.pdf --details       # one line per page with reasons
    python triage.py report.pdf --json out.json # machine-readable plan
    python triage.py big.pdf --workers 4        # parallel via pymupdf.apply_pages

Routes, cheapest first:
    SKIP         blank or near-blank page
    TEXT         native text, simple reading order   -> page.get_text(sort=True)
    LAYOUT       native text with structure (tables, columns, formulas)
                                 -> pymupdf4llm.to_markdown(path, pages=[...], use_ocr=False)
    FORM         interactive form fields             -> widget values, no OCR/LLM
    OCR_PARTIAL  native text plus scanned regions
                                 -> pymupdf4llm.to_markdown(path, pages=[...], use_ocr=True)
                 Tesseract alone often reads nothing but the title of a scanned
                 ruled table; to_markdown adds RapidOCR and table detection
                 (pip install rapidocr). Pass the path, not an open Document:
                 with use_ocr=True, to_markdown adds its OCR text to the
                 Document it is given.
    OCR          no usable text layer, text-like image -> get_textpage_ocr(full=True)
    VISION       meaning is in graphics (photos, charts, diagrams) -> render clip for a VLM
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field

import pymupdf

ROUTES = ["SKIP", "TEXT", "LAYOUT", "FORM", "OCR_PARTIAL", "OCR", "VISION"]

# Relative cost per page. Tune to your own OCR/LLM pricing; only ratios matter.
DEFAULT_COST = {"SKIP": 0, "TEXT": 1, "LAYOUT": 3, "FORM": 1,
                "OCR_PARTIAL": 15, "OCR": 25, "VISION": 100}


@dataclass
class Config:
    blank_max_chars: int = 20          # fewer visible chars than this ...
    blank_max_cover: float = 0.02      # ... and less image/vector cover -> SKIP
    min_text_chars: int = 80           # below this the page has "little" native text
    bad_glyph_ratio: float = 0.10      # share of U+FFFD/control chars -> broken text layer
    scan_cover: float = 0.50           # image cover above this with little text -> scan
    hybrid_cover: float = 0.15         # image area outside text above this -> hybrid
    picture_cover: float = 0.25        # non-text-like image this large -> VISION
    vector_cover: float = 0.20         # vector graphics (outside tables) this large ...
    vector_min_paths: int = 80         # ... with at least this many paths -> VISION
    textlike_min: float = 0.80         # share of near-white/near-black pixels -> "text-like"
    borderline: float = 0.20           # flag REVIEW when a deciding metric is within 20%
    use_layout: bool = True            # use the bundled layout model (PyMuPDF >= 2.0)
    grid: int = 64                     # resolution of the coverage grid


@dataclass
class PageReport:
    page: int                          # 1-based
    route: str
    reasons: list[str]
    review: bool = False               # decision sat close to a threshold
    signals: dict = field(default_factory=dict)
    regions: list[list[float]] = field(default_factory=list)  # clips for OCR_PARTIAL / VISION


# ---------------------------------------------------------------- geometry helpers
class Grid:
    """Coarse boolean raster of the page: union area without double counting."""

    def __init__(self, rect: pymupdf.Rect, n: int):
        self.r, self.n = rect, n
        self.cells = bytearray(n * n)

    def _span(self, a0, a1, lo, size):
        i0 = int((a0 - lo) / size * self.n)
        i1 = int((a1 - lo) / size * self.n + 0.999)
        return max(0, i0), min(self.n, i1)

    def add(self, rect):
        rect = pymupdf.Rect(rect) & self.r
        if rect.is_empty:
            return
        x0, x1 = self._span(rect.x0, rect.x1, self.r.x0, self.r.width)
        y0, y1 = self._span(rect.y0, rect.y1, self.r.y0, self.r.height)
        for y in range(y0, y1):
            self.cells[y * self.n + x0: y * self.n + x1] = b"\1" * (x1 - x0)

    def cover(self) -> float:
        return sum(self.cells) / len(self.cells)

    def minus(self, other: "Grid") -> float:
        return sum(1 for a, b in zip(self.cells, other.cells) if a and not b) / len(self.cells)


def text_likeness(page: pymupdf.Page, clip: pymupdf.Rect) -> float:
    """Share of near-white or near-black pixels in a tiny grayscale render.
    Scanned text is bimodal (paper + ink); photos and charts are not."""
    pix = page.get_pixmap(dpi=36, clip=clip, colorspace=pymupdf.csGRAY)
    s = pix.samples
    if not s:
        return 0.0
    extreme = sum(1 for b in s if b < 70 or b > 200)
    return extreme / len(s)


def near(value: float, threshold: float, tol: float) -> bool:
    return threshold > 0 and abs(value - threshold) <= tol * threshold


# ---------------------------------------------------------------- signals
def page_signals(page: pymupdf.Page, cfg: Config) -> dict:
    prect = page.rect
    img_grid, txt_grid, vec_grid = (Grid(prect, cfg.grid) for _ in range(3))
    kinds = Counter()
    image_rects = []
    for kind, bbox in page.get_bboxlog():      # one cheap pass over everything painted
        kinds[kind] += 1
        if kind == "fill-image":
            img_grid.add(bbox)
            image_rects.append(pymupdf.Rect(bbox) & prect)
        elif kind in ("fill-text", "stroke-text"):
            txt_grid.add(bbox)
        elif kind in ("fill-path", "stroke-path"):
            vec_grid.add(bbox)

    text = page.get_text("text")
    visible = "".join(text.split())
    bad = sum(1 for c in visible                 # U+FFFD, private use area, control chars
              if c == "�" or "" <= c <= "" or ord(c) < 32)
    n_chars = len(visible)

    n_paths = kinds["fill-path"] + kinds["stroke-path"]
    largest_img = max(image_rects, key=lambda r: r.get_area(), default=None)
    sig = {
        "chars": n_chars,
        "bad_glyph_ratio": round(bad / n_chars, 3) if n_chars else 0.0,
        "invisible_text": kinds["ignore-text"] > 0,          # existing OCR layer (render mode 3)
        "text_cover": round(txt_grid.cover(), 3),
        "image_cover": round(img_grid.cover(), 3),
        "image_outside_text": round(img_grid.minus(txt_grid), 3),
        "vector_paths": n_paths,
        "vector_cover": round(vec_grid.cover(), 3),          # refined in stage 2
        "widgets": sum(1 for _ in page.widgets()),
        "tables": 0, "pictures": 0, "formulas": 0, "columns": 1,  # filled in stage 2
        "structure_checked": False,
        "rotation": page.rotation,
        "_largest_image": list(largest_img) if largest_img else None,
        "_image_rects": [list(r) for r in image_rects if r.get_area() > 0.02 * prect.get_area()],
        "_vec_grid": vec_grid,
    }
    if largest_img is not None and sig["image_cover"] >= cfg.hybrid_cover:
        sig["image_textlike"] = round(text_likeness(page, largest_img), 3)
    return sig


def structure_signals(page: pymupdf.Page, sig: dict, cfg: Config) -> dict:
    """Stage 2: the expensive part (layout model or table finder).
    Only run for pages that stage 1 would send to TEXT, or to VISION because of
    vector graphics (which may just be table rules)."""
    labels, boxes = Counter(), []
    if cfg.use_layout:
        try:
            page.get_layout()
            boxes = page.layout_information or []
            labels = Counter(b[4] for b in boxes)
        except Exception:                       # layout unavailable -> fall back
            cfg.use_layout = False
    if cfg.use_layout:
        table_boxes = [pymupdf.Rect(b[:4]) for b in boxes if b[4] == "table"]
        text_boxes = [pymupdf.Rect(b[:4]) for b in boxes if b[4] in ("text", "list-item")]
    else:
        tabs = page.find_tables(use_layout=False)
        table_boxes = [pymupdf.Rect(t.bbox) for t in tabs.tables]
        labels["table"] = len(table_boxes)
        text_boxes = [pymupdf.Rect(b[:4]) for b in page.get_text("blocks") if b[6] == 0
                      and len(b[4]) > 200]          # only substantial paragraphs

    # columns: most text boxes crossed by one horizontal scan line
    columns = 1
    if text_boxes:
        top, bottom = min(b.y0 for b in text_boxes), max(b.y1 for b in text_boxes)
        for i in range(50):
            y = top + (bottom - top) * (i + 0.5) / 50
            columns = max(columns, sum(1 for b in text_boxes if b.y0 < y < b.y1))

    # vector graphics that are not just table rules
    tab_grid = Grid(page.rect, cfg.grid)
    for r in table_boxes:
        tab_grid.add(r)
    return {"tables": len(table_boxes), "pictures": labels["picture"],
            "formulas": labels["formula"], "columns": columns,
            "vector_cover": round(sig["_vec_grid"].minus(tab_grid), 3),
            "structure_checked": True}


# ---------------------------------------------------------------- rules
def classify(sig: dict, cfg: Config) -> tuple[str, list[str], bool, list]:
    r, review = [], False
    s = sig
    graphic_cover = max(s["image_cover"], s["vector_cover"])
    textlike = s.get("image_textlike", 0.0)

    # 1. blank - but a page that is only a vector diagram is NOT blank
    if s["chars"] < cfg.blank_max_chars and graphic_cover < cfg.blank_max_cover and not s["widgets"]:
        return "SKIP", [f"{s['chars']} chars, {graphic_cover:.0%} graphics"], False, []

    # 2. forms: field values are structured data already
    if s["widgets"]:
        r.append(f"{s['widgets']} form fields")
        if s["image_cover"] > cfg.scan_cover and s["chars"] < cfg.min_text_chars:
            r.append("form sits on a scanned background: also OCR the static text")
            return "FORM", r, True, []
        return "FORM", r, False, []

    # 3. a text layer exists but decodes to garbage (missing ToUnicode, Type3 fonts ...)
    if s["chars"] >= cfg.blank_max_chars and s["bad_glyph_ratio"] > cfg.bad_glyph_ratio:
        r.append(f"broken text layer: {s['bad_glyph_ratio']:.0%} undecodable glyphs")
        return "OCR", r, near(s["bad_glyph_ratio"], cfg.bad_glyph_ratio, cfg.borderline), []

    # 4. image-dominated page with little visible text
    if s["image_cover"] >= cfg.scan_cover and (s["chars"] < cfg.min_text_chars or s["invisible_text"]):
        review = near(s["image_cover"], cfg.scan_cover, cfg.borderline)
        if s["invisible_text"] and s["chars"] >= cfg.min_text_chars:
            r.append("scan with an existing invisible OCR layer: reuse it")
            route = "LAYOUT" if (s["tables"] or s["columns"] > 1) else "TEXT"
            return route, r, review, []
        if textlike >= cfg.textlike_min:
            r.append(f"scanned page ({s['image_cover']:.0%} image, looks like text)")
            return "OCR", r, review or near(textlike, cfg.textlike_min, 0.05), []
        r.append(f"image page that does not look like text (text-likeness {textlike:.2f})")
        return "VISION", r, review or near(textlike, cfg.textlike_min, 0.05), [s["_largest_image"]]

    # 5. image regions that carry content next to (or instead of) native text
    if s["image_outside_text"] >= cfg.hybrid_cover:
        review = near(s["image_outside_text"], cfg.hybrid_cover, cfg.borderline)
        if textlike >= cfg.textlike_min:
            if s["chars"] >= cfg.min_text_chars:
                r.append(f"native text + scanned region ({s['image_outside_text']:.0%} of page)")
                return "OCR_PARTIAL", r, review, s["_image_rects"]
            r.append(f"scanned region ({s['image_outside_text']:.0%} of page), almost no native text")
            return "OCR", r, review, []
        if s["image_outside_text"] >= cfg.picture_cover:
            r.append(f"large picture ({s['image_outside_text']:.0%} of page, "
                     f"text-likeness {textlike:.2f})")
            return "VISION", r, review, s["_image_rects"]
        r.append("pictures present but small: extract text, keep images as assets")

    # 6. vector charts and diagrams
    if s["vector_cover"] >= cfg.vector_cover and s["vector_paths"] >= cfg.vector_min_paths:
        r.append(f"vector graphics: {s['vector_paths']} paths over {s['vector_cover']:.0%} of page")
        return "VISION", r, near(s["vector_cover"], cfg.vector_cover, cfg.borderline), []

    # a page that only just missed a costlier route deserves a look too
    for label, value, threshold in (("image outside text", s["image_outside_text"], cfg.hybrid_cover),
                                    ("vector graphics", s["vector_cover"], cfg.vector_cover)):
        if value < threshold and near(value, threshold, cfg.borderline):
            r.append(f"{label} {value:.0%}, just under the {threshold:.0%} threshold")
            review = True

    # 7. structure that plain text extraction would scramble
    if s["tables"] or s["formulas"] or s["columns"] > 1:
        bits = [f"{s['tables']} table(s)" if s["tables"] else "",
                f"{s['columns']} columns" if s["columns"] > 1 else "",
                f"{s['formulas']} formula(s)" if s["formulas"] else ""]
        r.append("structured: " + ", ".join(b for b in bits if b))
        return "LAYOUT", r, review, []

    r.append(f"{s['chars']} chars of clean native text")
    if s["rotation"]:
        r.append(f"page rotated {s['rotation']}°, text extraction handles it")
    return "TEXT", r, review, []


# ---------------------------------------------------------------- document level
def preflight(doc: pymupdf.Document) -> dict:
    info = {
        "pages": doc.page_count,
        "encrypted": doc.is_encrypted,
        "needs_password": doc.needs_pass,
        "repaired": doc.is_repaired,           # damaged file: expect surprises
        "is_pdf": doc.is_pdf,
        "form_pdf": bool(doc.is_form_pdf) if doc.is_pdf else False,
        "xfa": False,
        "embedded_files": doc.embfile_count() if doc.is_pdf else 0,
        "producer": (doc.metadata or {}).get("producer", ""),
    }
    if doc.is_pdf:
        info["xfa"] = doc.xref_get_key(doc.pdf_catalog(), "AcroForm/XFA")[0] != "null"
    warnings = []
    if info["needs_password"]:
        warnings.append("password protected: authenticate before triage")
    if info["repaired"]:
        warnings.append("file was repaired on open: validate output")
    if info["xfa"]:
        warnings.append("XFA form: field data lives in XML, not in widgets")
    if info["embedded_files"]:
        warnings.append(f"{info['embedded_files']} embedded file(s): triage them separately")
    info["warnings"] = warnings
    return info


def _triage_page(page: pymupdf.Page, cfg_dict: dict) -> dict:
    """Top-level so pymupdf.apply_pages can pickle it for worker processes."""
    cfg = Config(**cfg_dict)
    sig = page_signals(page, cfg)                       # stage 1: cheap, every page
    route, reasons, review, regions = classify(sig, cfg)
    vector_only = route == "VISION" and not regions and sig["image_cover"] < cfg.hybrid_cover
    if route == "TEXT" or vector_only:                  # stage 2: only where it can change the answer
        sig.update(structure_signals(page, sig, cfg))
        route, reasons, review, regions = classify(sig, cfg)
    public = {k: v for k, v in sig.items() if not k.startswith("_")}
    return asdict(PageReport(page.number + 1, route, reasons, review, public,
                             [list(map(lambda v: round(v, 1), r)) for r in regions if r]))


def triage(path: str, cfg: Config | None = None, workers: int = 1,
           cost: dict | None = None) -> dict:
    cfg = cfg or Config()
    cost = cost or DEFAULT_COST
    with pymupdf.open(path) as doc:
        pre = preflight(doc)
        if pre["needs_password"]:
            return {"file": path, "preflight": pre, "pages": [], "summary": {}}
        if workers > 1:
            pages = pymupdf.apply_pages(path, _triage_page, pagefn_args=(asdict(cfg),),
                                        method="mp", concurrency=workers)
        else:
            pages = [_triage_page(p, asdict(cfg)) for p in doc]

    counts = Counter(p["route"] for p in pages)
    spent = sum(cost[p["route"]] for p in pages)
    naive = max(cost["OCR"], cost["VISION"]) * len(pages)   # "send everything to the VLM"
    summary = {
        "routes": {k: counts.get(k, 0) for k in ROUTES},
        "review": [p["page"] for p in pages if p["review"]],
        "cost_units": spent,
        "cost_if_everything_to_vision": naive,
        "saving": round(1 - spent / naive, 3) if naive else 0,
    }
    return {"file": path, "preflight": pre, "pages": pages, "summary": summary}


def pages_by_route(report: dict) -> dict[str, list[int]]:
    """0-based page numbers per route, ready for pymupdf4llm.to_markdown(path, pages=...)."""
    out = {k: [] for k in ROUTES}
    for p in report["pages"]:
        out[p["route"]].append(p["page"] - 1)
    return out


# ---------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pdf")
    ap.add_argument("--details", action="store_true", help="print one line per page")
    ap.add_argument("--json", metavar="FILE", help="write the full plan as JSON ('-' for stdout)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--no-layout", action="store_true", help="use find_tables() instead of the layout model")
    a = ap.parse_args(argv)

    rep = triage(a.pdf, Config(use_layout=not a.no_layout), workers=a.workers)
    if a.json:
        txt = json.dumps(rep, indent=2)
        (sys.stdout.write(txt + "\n") if a.json == "-" else open(a.json, "w").write(txt))
        if a.json == "-":
            return
    pre, s = rep["preflight"], rep["summary"]
    print(f"{a.pdf}: {pre['pages']} pages")
    for w in pre["warnings"]:
        print(f"  ! {w}")
    if not s:
        return
    if a.details:
        print(f"\n{'page':>4}  {'route':<12} {'':1} reasons")
        for p in rep["pages"]:
            flag = "?" if p["review"] else " "
            print(f"{p['page']:>4}  {p['route']:<12} {flag} {'; '.join(p['reasons'])}")
    print()
    for k, n in s["routes"].items():
        if n:
            print(f"  {k:<12} {n:>5}")
    if s["review"]:
        print(f"  review pages: {s['review']}")
    print(f"\n  cost {s['cost_units']} units vs {s['cost_if_everything_to_vision']} "
          f"if every page went to a vision model ({s['saving']:.0%} saved)")


if __name__ == "__main__":
    main()
