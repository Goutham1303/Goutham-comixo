"""Read Markdown with the same source offsets and headings in Studio and publication."""

import re

from rag.ingestion.parse import Block, Page, usable

MAX_MARKDOWN_TEXT = 350_000
ATX = re.compile(r" {0,3}(#{1,6})[ \t]+(.+)")
SETEXT = re.compile(r" {0,3}(=+|-+)[ \t]*")
FENCE = re.compile(r" {0,3}(`{3,}|~{3,})(.*)")


def markdown_lines(text):
    """Yield each physical line with a flag for fenced or indented code."""
    fence = None
    for line in text.splitlines(keepends=True):
        marker = FENCE.fullmatch(line.rstrip("\r\n"))
        if fence:
            if marker and marker[1].startswith(fence) and not marker[2].strip():
                fence = None
            yield line, True
        elif marker:
            fence = marker[1]
            yield line, True
        else:
            yield line, line.startswith(("    ", "\t"))


def markdown_blocks(text):
    lines = list(markdown_lines(text))
    blocks = []
    index = 0
    while index < len(lines):
        line, code = lines[index]
        content = line.rstrip("\r\n")
        if not code and (heading := ATX.fullmatch(content)):
            title = re.sub(r"[ \t]+#+[ \t]*$", "", heading[2]).strip()
            if title:
                blocks.append(Block(line, len(heading[1]), heading=title))
                index += 1
                continue
        elif not code and content.strip() and index + 1 < len(lines):
            following, following_code = lines[index + 1]
            underline = None if following_code else SETEXT.fullmatch(following.rstrip("\r\n"))
            if underline:
                blocks.append(Block(line + following, 1 if underline[1][0] == "=" else 2,
                                    heading=content.strip()))
                index += 2
                continue
        blocks.append(Block(line))
        index += 1
    return tuple(blocks)


def markdown_page(data):
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("Save the Markdown document as UTF-8 and try again.") from exc
    if "\x00" in text:
        raise ValueError("Save the Markdown document as UTF-8 text and try again.")
    if len(text) > MAX_MARKDOWN_TEXT:
        raise ValueError("This Markdown file has too much text. Upload a shorter section.")
    if not usable(text):
        raise ValueError("No searchable text found in this Markdown document.")
    return Page(1, text, markdown_blocks(text), separator="")
