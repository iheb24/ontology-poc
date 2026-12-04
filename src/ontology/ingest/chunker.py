"""Structure-aware Markdown chunking.

Chunks follow the heading structure: every chunk knows its heading path
("ADR-001 > Consequences") and gets a deterministic ID —
uuid5(NAMESPACE_URL, f"{source_uri}#{index}") — so re-ingesting the same
document reproduces the same IDs.
"""

import re
import uuid

from ontology.models import Chunk

_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*$")


def chunk_markdown(text: str, source_uri: str) -> list[Chunk]:
    """Split markdown into one chunk per non-empty section."""
    chunks: list[Chunk] = []
    stack: list[tuple[int, str]] = []
    buffer: list[str] = []

    def flush() -> None:
        body = "\n".join(buffer).strip()
        buffer.clear()
        if not body:
            return
        index = len(chunks)
        chunks.append(
            Chunk(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_uri}#{index}")),
                source_uri=source_uri,
                index=index,
                heading_path=" > ".join(title for _, title in stack),
                text=body,
            )
        )

    for line in text.splitlines():
        match = _HEADING.match(line)
        if match:
            flush()
            level = len(match.group(1))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, match.group(2)))
        else:
            buffer.append(line)
    flush()
    return chunks


def prefixed_text(chunk: Chunk) -> str:
    """What gets embedded and sent to the LLM: source + heading path + body."""
    header = chunk.source_uri
    if chunk.heading_path:
        header = f"{header} > {chunk.heading_path}"
    return f"{header}\n\n{chunk.text}"
