"""Document / Webpage hierarchy adapter (HTML & Markdown).

Preserves native tree geometry (`parent_of`, `child_of`, `next_sibling`,
`prev_sibling`, `links_to`) together with exact UTF-8 byte spans and 1-based
line spans. Supports coarse outline-first inspection followed by targeted
byte-range section acquisition.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Any

from .adapter_base import AdapterBundle, clamp, make_obs_id, shannon_entropy_from_counts
from .types import (
    PredictiveResidualRecord,
    ReusableAbstraction,
    SourceLinkedObservation,
    StructuralNode,
    StructuralRelationship,
    UncertaintyRecord,
    sha256_payload,
)

_VOID_TAGS: frozenset[str] = frozenset(
    {
        "area", "base", "br", "col", "embed", "hr", "img", "input",
        "link", "meta", "param", "source", "track", "wbr",
    }
)
_HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*$")
_FENCE_RE = re.compile(r"^[ \t]*(`{3,}|~{3,})")
_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
_LIST_ITEM_RE = re.compile(r"^[ \t]*(?:[-*+]|\d+\.)[ \t]+(.+)$")


def _line_byte_offsets(raw: bytes) -> list[int]:
    """Return byte offset of the start of each 1-based line (index 0 unused)."""
    offsets = [0, 0]
    pos = 0
    for line in raw.splitlines(keepends=True):
        pos += len(line)
        offsets.append(pos)
    return offsets


def _pos_to_byte(text_lines: list[str], line_offsets: list[int], line_no: int, col: int) -> int:
    if line_no < 1:
        return 0
    if line_no >= len(line_offsets):
        return line_offsets[-1]
    base = line_offsets[line_no]
    line_str = text_lines[line_no - 1] if line_no - 1 < len(text_lines) else ""
    prefix = line_str[: max(0, col)]
    return base + len(prefix.encode("utf-8"))


@dataclass
class _DOMNode:
    local_id: str
    tag: str
    depth: int
    dom_path: str
    line_start: int
    line_end: int
    byte_start: int
    byte_end: int
    attrs: dict[str, str] = field(default_factory=dict)
    text_parts: list[str] = field(default_factory=list)
    children: list[str] = field(default_factory=list)
    parent: str | None = None


class _SpanHTMLParser(HTMLParser):
    """Stdlib HTML parser that tracks exact line and UTF-8 byte spans."""

    def __init__(self, text: str, raw: bytes, base_byte: int = 0, base_line: int = 1) -> None:
        super().__init__(convert_charrefs=True)
        self._text_lines = text.splitlines(keepends=True)
        self._line_offsets = _line_byte_offsets(raw)
        self._base_byte = base_byte
        self._base_line = base_line
        self._raw_len = len(raw)
        self.nodes: list[_DOMNode] = []
        self.by_id: dict[str, _DOMNode] = {}
        self.stack: list[_DOMNode] = []
        self._sibling_counts: dict[str | None, dict[str, int]] = {}
        self.root = _DOMNode(
            local_id="root",
            tag="document",
            depth=0,
            dom_path="/document",
            line_start=base_line,
            line_end=base_line + max(0, len(self._text_lines) - 1),
            byte_start=base_byte,
            byte_end=base_byte + len(raw),
        )
        self.by_id[self.root.local_id] = self.root

    def _current_byte(self) -> tuple[int, int]:
        line_no, col = self.getpos()
        byte_pos = _pos_to_byte(self._text_lines, self._line_offsets, line_no, col)
        return self._base_line + line_no - 1, self._base_byte + byte_pos

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag_l = tag.lower()
        line_no, byte_pos = self._current_byte()
        parent = self.stack[-1] if self.stack else self.root
        counts = self._sibling_counts.setdefault(parent.local_id, {})
        idx = counts.get(tag_l, 0)
        counts[tag_l] = idx + 1
        dom_path = f"{parent.dom_path}/{tag_l}[{idx}]"
        local_id = f"el_{len(self.nodes)}"
        start_text = self.get_starttag_text() or f"<{tag_l}>"
        end_byte = min(self._base_byte + self._raw_len, byte_pos + len(start_text.encode("utf-8")))
        node = _DOMNode(
            local_id=local_id,
            tag=tag_l,
            depth=parent.depth + 1,
            dom_path=dom_path,
            line_start=line_no,
            line_end=line_no,
            byte_start=byte_pos,
            byte_end=end_byte,
            attrs={k.lower(): (v or "") for k, v in attrs},
            parent=parent.local_id,
        )
        parent.children.append(local_id)
        self.nodes.append(node)
        self.by_id[local_id] = node
        if tag_l not in _VOID_TAGS:
            self.stack.append(node)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)
        tag_l = tag.lower()
        if tag_l not in _VOID_TAGS:
            self.handle_endtag(tag_l)

    def handle_endtag(self, tag: str) -> None:
        tag_l = tag.lower()
        line_no, byte_pos = self._current_byte()
        close_len = len(f"</{tag_l}>".encode())
        end_byte = min(self._base_byte + self._raw_len, byte_pos + close_len)
        for idx in range(len(self.stack) - 1, -1, -1):
            if self.stack[idx].tag == tag_l:
                for popped in self.stack[idx:]:
                    popped.line_end = max(popped.line_start, line_no)
                    popped.byte_end = max(popped.byte_end, end_byte)
                del self.stack[idx:]
                return

    def handle_data(self, data: str) -> None:
        if self.stack:
            self.stack[-1].text_parts.append(data)
        else:
            self.root.text_parts.append(data)

    def finalize(self) -> None:
        doc_end_line = self._base_line + max(0, len(self._text_lines) - 1)
        doc_end_byte = self._base_byte + self._raw_len
        for node in self.stack:
            node.line_end = max(node.line_start, doc_end_line)
            node.byte_end = max(node.byte_end, doc_end_byte)
        self.stack.clear()


def _detect_doc_format(text: str) -> str:
    stripped = text.lstrip()
    if stripped.startswith(("<!DOCTYPE", "<html")) or bool(
        re.search(r"<(html|body|section|article|div|h[1-6]|p|ul|ol|table)\b", stripped[:1024], re.IGNORECASE)
    ):
        return "html"
    return "markdown"


def _parse_markdown_sections(text: str, raw: bytes) -> list[dict[str, Any]]:
    """Parse Markdown into hierarchical heading sections with exact byte & line spans."""
    lines = text.splitlines(keepends=True)
    line_offsets = _line_byte_offsets(raw)
    headings: list[dict[str, Any]] = []
    in_fence = False
    fence_char = ""
    fence_len = 0

    for line_idx, line in enumerate(lines, start=1):
        fence_m = _FENCE_RE.match(line)
        if fence_m:
            marker = fence_m.group(1)
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len:
                in_fence = False
            continue
        if in_fence:
            continue
        m = _HEADING_RE.match(line.rstrip("\r\n"))
        if m:
            level = len(m.group(1))
            title = m.group(2).strip()
            headings.append(
                {
                    "index": len(headings),
                    "level": level,
                    "title": title,
                    "line_start": line_idx,
                    "byte_start": line_offsets[line_idx],
                }
            )

    total_lines = max(1, len(lines))
    total_bytes = len(raw)

    # Close each section when the next heading of same-or-higher level appears
    for i, sec in enumerate(headings):
        next_boundary_line = total_lines
        next_boundary_byte = total_bytes
        for j in range(i + 1, len(headings)):
            if headings[j]["level"] <= sec["level"]:
                next_boundary_line = headings[j]["line_start"] - 1
                next_boundary_byte = headings[j]["byte_start"]
                break
        # Direct content ends before the very next heading (even a child heading)
        direct_end_byte = headings[i + 1]["byte_start"] if i + 1 < len(headings) else total_bytes
        sec["line_end"] = max(sec["line_start"], next_boundary_line)
        sec["byte_end"] = max(sec["byte_start"], next_boundary_byte)
        sec["direct_end_byte"] = max(sec["byte_start"], direct_end_byte)

    # Determine parent & sibling relationships using a heading-level stack
    stack: list[int] = []
    for i, sec in enumerate(headings):
        while stack and headings[stack[-1]]["level"] >= sec["level"]:
            stack.pop()
        sec["parent_index"] = stack[-1] if stack else None
        sec["depth"] = len(stack) + 1
        stack.append(i)

    # Assign deterministic dom_path
    sibling_counters: dict[int | None, int] = {}
    for sec in headings:
        p = sec["parent_index"]
        ord_idx = sibling_counters.get(p, 0)
        sibling_counters[p] = ord_idx + 1
        parent_path = "/document" if p is None else headings[p]["dom_path"]
        sec["dom_path"] = f"{parent_path}/h{sec['level']}[{ord_idx}]"
        sec["sibling_order"] = ord_idx

    return headings


def _parse_markdown_blocks(
    sub_text: str,
    *,
    base_byte: int,
    base_line: int,
) -> list[dict[str, Any]]:
    """Parse fine-grained Markdown blocks (paragraphs, code fences, lists, links)."""
    raw = sub_text.encode("utf-8")
    lines = sub_text.splitlines(keepends=True)
    offsets = _line_byte_offsets(raw)
    blocks: list[dict[str, Any]] = []
    in_fence = False
    fence_char = ""
    fence_len = 0
    fence_start_line = 0
    fence_start_byte = 0
    fence_buf: list[str] = []
    para_lines: list[tuple[int, str]] = []

    def flush_para() -> None:
        if not para_lines:
            return
        l0 = para_lines[0][0]
        l1 = para_lines[-1][0]
        joined = "".join(t for _, t in para_lines)
        b0 = base_byte + offsets[l0]
        b1 = base_byte + offsets[l1 + 1] if l1 + 1 < len(offsets) else base_byte + len(raw)
        links = [{"label": m.group(1), "href": m.group(2)} for m in _LINK_RE.finditer(joined)]
        blocks.append(
            {
                "kind": "paragraph",
                "line_start": base_line + l0 - 1,
                "line_end": base_line + l1 - 1,
                "byte_start": b0,
                "byte_end": b1,
                "text": joined.strip(),
                "links": links,
            }
        )
        para_lines.clear()

    for idx, line in enumerate(lines, start=1):
        stripped = line.strip()
        fence_m = _FENCE_RE.match(line)
        if fence_m:
            marker = fence_m.group(1)
            if not in_fence:
                flush_para()
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
                fence_start_line = idx
                fence_start_byte = base_byte + offsets[idx]
                fence_buf = []
            elif marker[0] == fence_char and len(marker) >= fence_len:
                in_fence = False
                b1 = base_byte + offsets[idx + 1] if idx + 1 < len(offsets) else base_byte + len(raw)
                blocks.append(
                    {
                        "kind": "code_block",
                        "line_start": base_line + fence_start_line - 1,
                        "line_end": base_line + idx - 1,
                        "byte_start": fence_start_byte,
                        "byte_end": b1,
                        "text": "".join(fence_buf),
                        "links": [],
                    }
                )
            continue
        if in_fence:
            fence_buf.append(line)
            continue
        if _HEADING_RE.match(line.rstrip("\r\n")):
            flush_para()
            continue
        list_m = _LIST_ITEM_RE.match(line.rstrip("\r\n"))
        if list_m:
            flush_para()
            b0 = base_byte + offsets[idx]
            b1 = base_byte + offsets[idx + 1] if idx + 1 < len(offsets) else base_byte + len(raw)
            item_text = list_m.group(1).strip()
            links = [{"label": m.group(1), "href": m.group(2)} for m in _LINK_RE.finditer(item_text)]
            blocks.append(
                {
                    "kind": "list_item",
                    "line_start": base_line + idx - 1,
                    "line_end": base_line + idx - 1,
                    "byte_start": b0,
                    "byte_end": b1,
                    "text": item_text,
                    "links": links,
                }
            )
            continue
        if not stripped:
            flush_para()
            continue
        para_lines.append((idx, line))
    flush_para()
    return blocks


def _text_entropy(text: str) -> float:
    if not text:
        return 0.0
    counts: dict[str, int] = {}
    for ch in text:
        counts[ch] = counts.get(ch, 0) + 1
    return shannon_entropy_from_counts(counts)


class DocumentHierarchyAdapter:
    """Geometry-preserving HTML & Markdown document adapter."""

    modality = "document"

    @staticmethod
    def extract_coarse_outline(text: str, raw: bytes | None = None) -> dict[str, Any]:
        """Extract heading/DOM section outline with byte/line spans (no body text)."""
        raw_bytes = raw if raw is not None else text.encode("utf-8")
        fmt = _detect_doc_format(text)
        line_count = max(1, len(text.splitlines()))
        sections: list[dict[str, Any]] = []

        if fmt == "markdown":
            parsed = _parse_markdown_sections(text, raw_bytes)
            for sec in parsed:
                sections.append(
                    {
                        "section_id": f"sec_{sec['index']}",
                        "tag": f"h{sec['level']}",
                        "title": sec["title"],
                        "depth": sec["depth"],
                        "heading_level": sec["level"],
                        "dom_path": sec["dom_path"],
                        "parent_section_id": (
                            f"sec_{sec['parent_index']}" if sec["parent_index"] is not None else None
                        ),
                        "line_start": sec["line_start"],
                        "line_end": sec["line_end"],
                        "byte_start": sec["byte_start"],
                        "byte_end": sec["byte_end"],
                        "direct_end_byte": sec["direct_end_byte"],
                    }
                )
        else:
            parser = _SpanHTMLParser(text, raw_bytes)
            parser.feed(text)
            parser.close()
            parser.finalize()
            structural_tags = {"section", "article", "main", "nav", "header", "footer", "aside", "div"}
            heading_tags = {"h1", "h2", "h3", "h4", "h5", "h6"}
            chosen = [
                n
                for n in parser.nodes
                if n.tag in structural_tags or (n.tag in heading_tags and n.depth <= 3)
            ]
            if not chosen:
                chosen = [n for n in parser.nodes if n.depth <= 2]
            chosen_ids = {n.local_id for n in chosen}
            for node in chosen:
                parent_id = node.parent
                while parent_id and parent_id != "root" and parent_id not in chosen_ids:
                    parent_id = parser.by_id[parent_id].parent
                sections.append(
                    {
                        "section_id": node.local_id,
                        "tag": node.tag,
                        "title": "".join(node.text_parts).strip()[:80] or node.attrs.get("id", node.tag),
                        "depth": node.depth,
                        "heading_level": int(node.tag[1]) if node.tag in heading_tags else 0,
                        "dom_path": node.dom_path,
                        "parent_section_id": parent_id if parent_id in chosen_ids else None,
                        "line_start": node.line_start,
                        "line_end": node.line_end,
                        "byte_start": node.byte_start,
                        "byte_end": node.byte_end,
                        "attrs": sorted(node.attrs.keys()),
                    }
                )

        return {
            "format": fmt,
            "total_bytes": len(raw_bytes),
            "line_count": line_count,
            "sections": sections,
        }

    def coarse_observe(
        self,
        source_uri: str,
        coarse_outline: Mapping[str, Any],
        *,
        source_revision: str,
        revision: int,
    ) -> AdapterBundle:
        """Register coarse document hierarchy without ingesting section body text."""
        fmt = str(coarse_outline["format"])
        total_bytes = int(coarse_outline["total_bytes"])
        line_count = int(coarse_outline["line_count"])
        sections = list(coarse_outline.get("sections", ()))

        bundle = AdapterBundle(
            modality=self.modality,
            source_uri=source_uri,
            source_revision=source_revision,
        )
        root_id = f"doc:{source_uri}:root"
        root_addr = {
            "format": fmt,
            "dom_path": "/document",
            "depth": 0,
            "line_start": 1,
            "line_end": line_count,
            "byte_start": 0,
            "byte_end": total_bytes,
        }
        bundle.nodes.append(
            StructuralNode(
                node_id=root_id,
                modality=self.modality,
                kind="document_root",
                source_uri=source_uri,
                source_revision=source_revision,
                native_address=root_addr,
                summary_features={
                    "total_bytes": float(total_bytes),
                    "line_count": float(line_count),
                    "section_count": float(len(sections)),
                },
                metadata={"format": fmt},
            )
        )
        bundle.observations.append(
            SourceLinkedObservation(
                observation_id=make_obs_id(self.modality, root_id, revision, "coarse"),
                node_id=root_id,
                modality=self.modality,
                source_uri=source_uri,
                source_revision=source_revision,
                content_sha256=sha256_payload(dict(coarse_outline)),
                native_address=root_addr,
                revision_recorded=revision,
                payload=dict(coarse_outline),
                is_coarse=True,
                metadata={"scope": "document_outline"},
            )
        )
        bundle.uncertainties.append(
            UncertaintyRecord(
                node_id=root_id,
                modality=self.modality,
                epistemic_uncertainty=0.15,
                variance=0.0,
                entropy=0.0,
                status="observed",
                reason="coarse_document_outline_indexed",
                revision=revision,
                acquisition_cost=1.0,
            )
        )

        # Group siblings by parent to add parent_of/child_of & next_sibling/prev_sibling
        children_by_parent: dict[str, list[str]] = {}
        sec_id_to_node_id: dict[str, str] = {}
        for sec in sections:
            nid = f"doc:{source_uri}:{sec['section_id']}"
            sec_id_to_node_id[sec["section_id"]] = nid

        max_span = max(
            (max(1, int(s["byte_end"]) - int(s["byte_start"])) for s in sections),
            default=1,
        )
        for sec in sections:
            nid = sec_id_to_node_id[sec["section_id"]]
            parent_sec = sec.get("parent_section_id")
            parent_nid = sec_id_to_node_id.get(parent_sec, root_id)
            span_bytes = max(0, int(sec["byte_end"]) - int(sec["byte_start"]))
            span_lines = max(1, int(sec["line_end"]) - int(sec["line_start"]) + 1)
            # Predict word density ~ 1 word per 6.5 bytes for English/technical docs
            predicted_words = span_bytes / 6.5
            addr = {
                "format": fmt,
                "section_id": sec["section_id"],
                "dom_path": sec["dom_path"],
                "depth": int(sec["depth"]),
                "heading_level": int(sec.get("heading_level", 0)),
                "line_start": int(sec["line_start"]),
                "line_end": int(sec["line_end"]),
                "byte_start": int(sec["byte_start"]),
                "byte_end": int(sec["byte_end"]),
            }
            bundle.nodes.append(
                StructuralNode(
                    node_id=nid,
                    modality=self.modality,
                    kind="document_section",
                    source_uri=source_uri,
                    source_revision=source_revision,
                    native_address=addr,
                    summary_features={
                        "depth": float(sec["depth"]),
                        "span_bytes": float(span_bytes),
                        "span_lines": float(span_lines),
                        "predicted_word_count": float(predicted_words),
                    },
                    metadata={"tag": sec["tag"], "title": sec.get("title", "")},
                )
            )
            bundle.relationships.append(
                StructuralRelationship(parent_nid, "parent_of", nid, self.modality, {"dom_path": sec["dom_path"]})
            )
            bundle.relationships.append(
                StructuralRelationship(nid, "child_of", parent_nid, self.modality, {"depth": int(sec["depth"])})
            )
            siblings = children_by_parent.setdefault(parent_nid, [])
            if siblings:
                prev_nid = siblings[-1]
                bundle.relationships.append(
                    StructuralRelationship(prev_nid, "next_sibling", nid, self.modality, {})
                )
                bundle.relationships.append(
                    StructuralRelationship(nid, "prev_sibling", prev_nid, self.modality, {})
                )
            siblings.append(nid)

            # Epistemic uncertainty scales with relative uninspected section size
            rel_size = span_bytes / max_span
            unc = clamp(0.45 + 0.50 * rel_size, 0.1, 0.98)
            bundle.uncertainties.append(
                UncertaintyRecord(
                    node_id=nid,
                    modality=self.modality,
                    epistemic_uncertainty=unc,
                    variance=rel_size * 0.25,
                    entropy=math.log2(2.0 + span_bytes / 64.0),
                    status="unexamined",
                    reason="section_body_unexamined",
                    revision=revision,
                    acquisition_cost=max(1.0, span_bytes / 256.0),
                )
            )

        bundle.abstractions.append(
            ReusableAbstraction(
                abstraction_id=f"abs:document:{source_uri}:outline",
                modality=self.modality,
                kind="document_hierarchy_schema",
                source_uri=source_uri,
                node_ids=tuple(n.node_id for n in bundle.nodes),
                schema_summary={
                    "format": fmt,
                    "section_count": len(sections),
                    "max_depth": max((int(s["depth"]) for s in sections), default=0),
                    "titles": [s.get("title", "") for s in sections],
                },
                invariants=(
                    {
                        "name": "byte_span_monotonic_containment",
                        "total_bytes": total_bytes,
                        "section_count": len(sections),
                    },
                ),
                predictive_model={
                    "model_type": "bytes_to_word_density",
                    "bytes_per_word": 6.5,
                    "section_predictions": {
                        sec_id_to_node_id[s["section_id"]]: {
                            "word_count": (int(s["byte_end"]) - int(s["byte_start"])) / 6.5,
                            "span_bytes": float(int(s["byte_end"]) - int(s["byte_start"])),
                        }
                        for s in sections
                    },
                },
                confidence=0.65,
                revision=revision,
            )
        )
        return bundle

    def refine_region(
        self,
        target_node: StructuralNode,
        region_text: str,
        *,
        source_revision: str,
        revision: int,
    ) -> AdapterBundle:
        """Parse ONLY an acquired section byte slice into fine DOM/Markdown children."""
        addr = target_node.native_address
        fmt = str(addr.get("format", _detect_doc_format(region_text)))
        base_byte = int(addr.get("byte_start", 0))
        base_line = int(addr.get("line_start", 1))
        raw = region_text.encode("utf-8")

        bundle = AdapterBundle(
            modality=self.modality,
            source_uri=target_node.source_uri,
            source_revision=source_revision,
        )
        words = re.findall(r"\S+", region_text)
        word_count = float(len(words))
        char_entropy = _text_entropy(region_text)
        links_found: list[dict[str, str]] = []
        child_nodes: list[StructuralNode] = []

        if fmt == "html":
            parser = _SpanHTMLParser(region_text, raw, base_byte=base_byte, base_line=base_line)
            parser.feed(region_text)
            parser.close()
            parser.finalize()
            local_to_nid: dict[str, str] = {"root": target_node.node_id}
            for el in parser.nodes:
                cid = f"{target_node.node_id}/{el.local_id}"
                local_to_nid[el.local_id] = cid
                el_text = "".join(el.text_parts).strip()
                c_node = StructuralNode(
                    node_id=cid,
                    modality=self.modality,
                    kind=f"html_{el.tag}",
                    source_uri=target_node.source_uri,
                    source_revision=source_revision,
                    native_address={
                        "format": "html",
                        "dom_path": f"{addr.get('dom_path', '/document')}{el.dom_path.removeprefix('/document')}",
                        "depth": int(addr.get("depth", 0)) + el.depth,
                        "line_start": el.line_start,
                        "line_end": el.line_end,
                        "byte_start": el.byte_start,
                        "byte_end": el.byte_end,
                    },
                    summary_features={
                        "word_count": float(len(re.findall(r"\S+", el_text))),
                        "char_count": float(len(el_text)),
                        "attribute_count": float(len(el.attrs)),
                    },
                    metadata={"tag": el.tag, "attrs": dict(el.attrs)},
                )
                child_nodes.append(c_node)
                bundle.nodes.append(c_node)
                if "href" in el.attrs:
                    links_found.append({"src": cid, "href": el.attrs["href"], "label": el_text[:64]})

            # Wire parent/child and sibling relations for parsed HTML elements
            for parent_local, parent_obj in [("root", parser.root), *[(n.local_id, n) for n in parser.nodes]]:
                p_nid = local_to_nid[parent_local]
                prev_cid: str | None = None
                for child_local in parent_obj.children:
                    c_nid = local_to_nid[child_local]
                    bundle.relationships.append(
                        StructuralRelationship(p_nid, "parent_of", c_nid, self.modality, {})
                    )
                    bundle.relationships.append(
                        StructuralRelationship(c_nid, "child_of", p_nid, self.modality, {})
                    )
                    if prev_cid is not None:
                        bundle.relationships.append(
                            StructuralRelationship(prev_cid, "next_sibling", c_nid, self.modality, {})
                        )
                        bundle.relationships.append(
                            StructuralRelationship(c_nid, "prev_sibling", prev_cid, self.modality, {})
                        )
                    prev_cid = c_nid
        else:
            blocks = _parse_markdown_blocks(region_text, base_byte=base_byte, base_line=base_line)
            prev_cid = None
            for idx, blk in enumerate(blocks):
                cid = f"{target_node.node_id}/blk_{idx}"
                c_node = StructuralNode(
                    node_id=cid,
                    modality=self.modality,
                    kind=f"markdown_{blk['kind']}",
                    source_uri=target_node.source_uri,
                    source_revision=source_revision,
                    native_address={
                        "format": "markdown",
                        "dom_path": f"{addr.get('dom_path', '/document')}/{blk['kind']}[{idx}]",
                        "depth": int(addr.get("depth", 0)) + 1,
                        "line_start": blk["line_start"],
                        "line_end": blk["line_end"],
                        "byte_start": blk["byte_start"],
                        "byte_end": blk["byte_end"],
                    },
                    summary_features={
                        "word_count": float(len(re.findall(r"\S+", blk["text"]))),
                        "char_count": float(len(blk["text"])),
                        "link_count": float(len(blk["links"])),
                    },
                    metadata={"kind": blk["kind"]},
                )
                child_nodes.append(c_node)
                bundle.nodes.append(c_node)
                bundle.relationships.append(
                    StructuralRelationship(target_node.node_id, "parent_of", cid, self.modality, {})
                )
                bundle.relationships.append(
                    StructuralRelationship(cid, "child_of", target_node.node_id, self.modality, {})
                )
                if prev_cid is not None:
                    bundle.relationships.append(
                        StructuralRelationship(prev_cid, "next_sibling", cid, self.modality, {})
                    )
                    bundle.relationships.append(
                        StructuralRelationship(cid, "prev_sibling", prev_cid, self.modality, {})
                    )
                prev_cid = cid
                for lnk in blk["links"]:
                    links_found.append({"src": cid, "href": lnk["href"], "label": lnk["label"]})

        # Add link target nodes & links_to relations
        for idx, lnk in enumerate(links_found):
            link_nid = f"{target_node.node_id}/link_{idx}"
            bundle.nodes.append(
                StructuralNode(
                    node_id=link_nid,
                    modality=self.modality,
                    kind="document_link",
                    source_uri=target_node.source_uri,
                    source_revision=source_revision,
                    native_address={
                        "format": fmt,
                        "href": lnk["href"],
                        "byte_start": base_byte,
                        "byte_end": base_byte + len(raw),
                    },
                    summary_features={"href_length": float(len(lnk["href"]))},
                    metadata={"href": lnk["href"], "label": lnk["label"]},
                )
            )
            bundle.relationships.append(
                StructuralRelationship(lnk["src"], "links_to", link_nid, self.modality, {"href": lnk["href"]})
            )

        # Updated parent section node with observed compact summary
        updated_parent = StructuralNode(
            node_id=target_node.node_id,
            modality=self.modality,
            kind=target_node.kind,
            source_uri=target_node.source_uri,
            source_revision=source_revision,
            native_address=dict(target_node.native_address),
            summary_features={
                **target_node.summary_features,
                "word_count": word_count,
                "char_entropy": char_entropy,
                "child_count": float(len(child_nodes)),
                "link_count": float(len(links_found)),
            },
            metadata={**target_node.metadata, "refined": True},
        )
        bundle.nodes.append(updated_parent)

        # Record source-linked ephemeral observation holding raw text slice
        bundle.observations.append(
            SourceLinkedObservation(
                observation_id=make_obs_id(self.modality, target_node.node_id, revision, "region"),
                node_id=target_node.node_id,
                modality=self.modality,
                source_uri=target_node.source_uri,
                source_revision=source_revision,
                content_sha256=sha256_payload(raw),
                native_address=dict(target_node.native_address),
                revision_recorded=revision,
                payload=region_text,
                is_coarse=False,
                metadata={"child_count": len(child_nodes), "link_count": len(links_found)},
            )
        )

        # Predictive residual comparing prior bytes->word estimate vs actual words
        predicted_words = float(target_node.summary_features.get("predicted_word_count", len(raw) / 6.5))
        mag = abs(word_count - predicted_words)
        norm = mag / max(1.0, predicted_words, word_count)
        bundle.residuals.append(
            PredictiveResidualRecord(
                residual_id=f"res:doc:{target_node.node_id}:r{revision}",
                node_id=target_node.node_id,
                modality=self.modality,
                revision=revision,
                metric_name="word_count",
                predicted=predicted_words,
                observed=word_count,
                residual_magnitude=mag,
                normalized_residual=norm,
                exceeded_threshold=norm > 0.35,
                metadata={"span_bytes": len(raw), "char_entropy": char_entropy},
            )
        )

        # Uncertainty drops after targeted section inspection
        bundle.uncertainties.append(
            UncertaintyRecord(
                node_id=target_node.node_id,
                modality=self.modality,
                epistemic_uncertainty=0.05,
                variance=0.0,
                entropy=char_entropy,
                status="refined",
                reason="section_subtree_acquired_and_parsed",
                revision=revision,
                acquisition_cost=1.0,
            )
        )
        for c_node in child_nodes:
            bundle.uncertainties.append(
                UncertaintyRecord(
                    node_id=c_node.node_id,
                    modality=self.modality,
                    epistemic_uncertainty=0.04,
                    variance=0.0,
                    entropy=0.0,
                    status="observed",
                    reason="parsed_from_acquired_section",
                    revision=revision,
                    acquisition_cost=1.0,
                )
            )

        bundle.abstractions.append(
            ReusableAbstraction(
                abstraction_id=f"abs:document:{target_node.node_id}",
                modality=self.modality,
                kind="document_section_structure",
                source_uri=target_node.source_uri,
                node_ids=(target_node.node_id, *(n.node_id for n in child_nodes)),
                schema_summary={
                    "format": fmt,
                    "dom_path": addr.get("dom_path", ""),
                    "child_kinds": sorted({n.kind for n in child_nodes}),
                    "word_count": word_count,
                    "link_hrefs": [lnk["href"] for lnk in links_found],
                },
                invariants=(
                    {
                        "name": "span_bounds_children",
                        "byte_start": base_byte,
                        "byte_end": base_byte + len(raw),
                        "child_count": len(child_nodes),
                    },
                ),
                predictive_model={
                    "model_type": "observed_section_metrics",
                    "metrics": {
                        "word_count": word_count,
                        "char_entropy": char_entropy,
                        "child_count": float(len(child_nodes)),
                        "link_count": float(len(links_found)),
                    },
                },
                confidence=0.95,
                revision=revision,
            )
        )
        return bundle

    def observe(
        self,
        source_uri: str,
        payload: str | bytes,
        *,
        source_revision: str = "rev:1",
        revision: int = 1,
    ) -> AdapterBundle:
        """Full geometry-preserving observation of an HTML or Markdown document."""
        raw = payload if isinstance(payload, bytes) else payload.encode("utf-8")
        text = raw.decode("utf-8", errors="replace")
        outline = self.extract_coarse_outline(text, raw)
        bundle = self.coarse_observe(
            source_uri,
            outline,
            source_revision=source_revision,
            revision=revision,
        )
        section_nodes = [n for n in bundle.nodes if n.kind == "document_section"]
        if not section_nodes:
            # Refine document root directly if no headings/sections
            root = bundle.nodes[0]
            sub = self.refine_region(root, text, source_revision=source_revision, revision=revision)
            bundle.nodes.extend(sub.nodes)
            bundle.relationships.extend(sub.relationships)
            bundle.observations.extend(sub.observations)
            bundle.uncertainties.extend(sub.uncertainties)
            bundle.residuals.extend(sub.residuals)
            bundle.abstractions.extend(sub.abstractions)
            return bundle

        for sec_node in section_nodes:
            b0 = int(sec_node.native_address["byte_start"])
            b1 = int(sec_node.native_address["byte_end"])
            sub_text = raw[b0:b1].decode("utf-8", errors="replace")
            sub = self.refine_region(sec_node, sub_text, source_revision=source_revision, revision=revision)
            bundle.nodes.extend(sub.nodes)
            bundle.relationships.extend(sub.relationships)
            bundle.observations.extend(sub.observations)
            bundle.uncertainties.extend(sub.uncertainties)
            bundle.residuals.extend(sub.residuals)
            bundle.abstractions.extend(sub.abstractions)
        return bundle
