"""Unified registry of geometry-preserving multi-modal adapters."""

from __future__ import annotations

from typing import Any

from .adapter_base import AdapterBundle
from .byte_stream_adapter import (
    ByteTensorStreamAdapter,
    analyze_byte_slice,
    build_safetensors_bytes,
    max_power_of_two_alignment,
)
from .document_adapter import DocumentHierarchyAdapter
from .spatial_temporal_adapters import ImageSpatialFieldAdapter, VideoTemporalAdapter
from .spreadsheet_adapter import (
    FormulaSyntaxError,
    SpreadsheetGridAdapter,
    col_letters_to_index,
    evaluate_formula_exact,
    expand_range,
    extract_formula_dependencies,
    format_a1,
    index_to_col_letters,
    parse_a1,
)
from .types import SharedMemoryError


def get_default_adapters() -> dict[str, Any]:
    """Return a fresh mapping of all 5 native modality adapters."""
    return {
        "document": DocumentHierarchyAdapter(),
        "spreadsheet": SpreadsheetGridAdapter(),
        "image": ImageSpatialFieldAdapter(),
        "video": VideoTemporalAdapter(),
        "byte_stream": ByteTensorStreamAdapter(),
    }


def get_adapter(modality: str) -> Any:
    adapters = get_default_adapters()
    if modality not in adapters:
        raise SharedMemoryError(f"unsupported modality {modality!r}")
    return adapters[modality]


__all__ = [
    "AdapterBundle",
    "ByteTensorStreamAdapter",
    "DocumentHierarchyAdapter",
    "FormulaSyntaxError",
    "ImageSpatialFieldAdapter",
    "SpreadsheetGridAdapter",
    "VideoTemporalAdapter",
    "analyze_byte_slice",
    "build_safetensors_bytes",
    "col_letters_to_index",
    "evaluate_formula_exact",
    "expand_range",
    "extract_formula_dependencies",
    "format_a1",
    "get_adapter",
    "get_default_adapters",
    "index_to_col_letters",
    "max_power_of_two_alignment",
    "parse_a1",
]
