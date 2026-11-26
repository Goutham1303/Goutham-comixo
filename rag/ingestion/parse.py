"""Extract ordered, page-local blocks from a manifest-pinned PDF."""

import hashlib
import re
import subprocess
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from unicodedata import category

from evals.validate import normalize_whitespace

RUNNING_HEADER = "COOKR / WEBSITE REFERENCE"
RUNNING_FOOTER = re.compile(r"\d{1,2} [A-Za-z]+ \d{4} · Public-source snapshot")
SOURCE_LINK = re.compile(r"S\d{2,}\s+https?://")


@dataclass(frozen=True)
class Block:
    text: str
    level: int = 0
    table: int | None = None
    columns: tuple[str, ...] = ()
    heading: str | None = None


@dataclass(frozen=True)
class Page:
    number: int
    raw_text: str
    blocks: tuple[Block, ...]
    ocr: bool = False
    warnings: tuple[str, ...] = ()
    separator: str = "\n\n"

    @property
    def source(self):
        return self.separator.join(block.text for block in self.blocks)


@dataclass(frozen=True)
class Tesseract:
    executable: str = "tesseract"
    language: str = "eng"
    tessdata_dir: Path | None = None
    dpi: int = 300

    def read(self, page):
        image = page.get_pixmap(dpi=self.dpi, alpha=False).tobytes("png")
        command = [self.executable, "stdin", "stdout", "-l", self.language, "--dpi", str(self.dpi)]
        if self.tessdata_dir is not None:
            command.extend(("--tessdata-dir", str(self.tessdata_dir)))
        result = subprocess.run(command, input=image, capture_output=True, timeout=120, check=False)
        if result.returncode:
            diagnostic = result.stderr.decode("utf-8", errors="replace").strip()
            raise ValueError(f"Tesseract exited {result.returncode}: {diagnostic}")
        return result.stdout.decode("utf-8")


def verified_pdf_bytes(manifest, corpus_dir):
    path = corpus_dir / manifest["filename"]
    pdf_bytes = path.read_bytes()
    digest = hashlib.sha256(pdf_bytes).hexdigest()
    if digest != manifest["sha256"]:
        raise ValueError(f"{path}: SHA-256 mismatch, expected {manifest['sha256']}, found {digest}")
    return pdf_bytes


def usable(text):
    characters = [char for char in text if not char.isspace()]
    damaged = sum(char == "\ufffd" or category(char) in ("Cc", "Co") for char in characters)
    return any(char.isalnum() for char in characters) and damaged * 5 < len(characters)


def footer(text, number):
    return text == str(number) or RUNNING_FOOTER.fullmatch(text) is not None


def native_blocks(page, number):
    blocks = []
    for item in page.get_text("blocks", sort=True):
        if item[6] != 0 or not item[4].strip():
            continue
        box, text = item[:4], item[4].strip()
        label = normalize_whitespace(text)
        if box[1] < page.rect.height * 0.1 and label == RUNNING_HEADER:
            continue
        if box[3] > page.rect.height * 0.9 and footer(label, number):
            continue
        blocks.append((box, text))
    return blocks


def ocr_page(page, number, ocr):
    text = ocr.read(page)
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    if paragraphs and normalize_whitespace(paragraphs[0]) == RUNNING_HEADER:
        paragraphs.pop(0)
    while paragraphs and footer(normalize_whitespace(paragraphs[-1]), number):
        paragraphs.pop()
    if not usable(" ".join(paragraphs)):
        raise ValueError("OCR returned no usable page text")
    return Page(number, text, tuple(Block(part) for part in paragraphs), True)


def heading_level(box, text, layout):
    if SOURCE_LINK.match(text):
        return 0
    for region in layout["page_boxes"]:
        if region["class"] != "section-header":
            continue
        lo_x, lo_y, hi_x, hi_y = region["bbox"]
        x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        if lo_x <= x <= hi_x and lo_y <= y <= hi_y:
            start, end = region["pos"]
            match = re.match(r"\s*(#{1,6})\s+", layout["text"][start:end])
            if match:
                return len(match[1])
    return 0


def structured_blocks(page, native, layout):
    """Keep native text and add structural hints from the layout and table geometry."""
    from pymupdf import Rect

    blocks = [Block(text, heading_level(box, text, layout)) for box, text in native]
    replacements = {}
    warnings = []
    for number, table in enumerate(page.find_tables().tables, 1):
        bounds = Rect(table.bbox)
        inside = []
        for index, (box, _) in enumerate(native):
            rect = Rect(box)
            if rect.get_area() and (rect & bounds).get_area() / rect.get_area() >= 0.95:
                inside.append(index)
        rows = [
            tuple(normalize_whitespace(cell or "") for cell in row)
            for row in table.extract()
        ]
        if (
            not inside
            or inside != list(range(inside[0], inside[-1] + 1))
            or any(index in replacements for index in inside)
            or Counter(" ".join(blocks[index].text for index in inside).split())
            != Counter(" ".join(cell for row in rows for cell in row).split())
        ):
            warnings.append(f"table {number}: kept native text because structured rows could not be reconciled")
            continue
        columns = tuple(normalize_whitespace(cell or "") for cell in table.header.names)
        table_blocks = tuple(
            Block("\t".join(row), table=number, columns=columns) for row in rows if any(row)
        )
        replacements[inside[0]] = table_blocks
        for index in inside[1:]:
            replacements[index] = ()
    return (
        tuple(block for index, original in enumerate(blocks) for block in replacements.get(index, (original,))),
        warnings,
    )


def extract_pages(pdf_bytes, expected_pages, ocr):
    import pymupdf
    import pymupdf4llm

    pages = {}
    errors = []
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as pdf:
        if pdf.needs_pass:
            raise ValueError("source PDF is password protected")
        if len(pdf) != expected_pages:
            raise ValueError(f"PDF physical page count mismatch, expected {expected_pages}, found {len(pdf)}")
        native = {}
        for page in pdf:
            number = page.number + 1
            blocks = native_blocks(page, number)
            if usable(" ".join(text for _, text in blocks)):
                native[number] = blocks
            else:
                try:
                    pages[number] = ocr_page(page, number, ocr)
                except (OSError, subprocess.TimeoutExpired, ValueError, RuntimeError) as exc:
                    errors.append(f"physical page {number}: OCR required but unsuccessful ({exc})")
        if errors:
            raise ValueError("\n".join(errors))

        if native:
            layout = pymupdf4llm.to_markdown(
                pdf, pages=[number - 1 for number in native], page_chunks=True, use_ocr=False,
            )
            layouts = {item["metadata"]["page_number"]: item for item in layout}
            if layouts.keys() != native.keys():
                raise ValueError("layout extraction returned unexpected physical pages")
            for number, blocks in native.items():
                page = pdf[number - 1]
                raw_text = page.get_text(sort=True)
                ordered = " ".join(item[4] for item in page.get_text("blocks", sort=True) if item[6] == 0)
                structured, warnings = structured_blocks(page, blocks, layouts[number])
                if normalize_whitespace(ordered) != normalize_whitespace(raw_text):
                    warnings.append("native block reading order differs from sorted plain text")
                pages[number] = Page(number, raw_text, structured, warnings=tuple(warnings))
    return [pages[number] for number in range(1, expected_pages + 1)]
