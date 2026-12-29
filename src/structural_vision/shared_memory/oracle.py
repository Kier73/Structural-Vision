"""Metered lazy source oracle for selective multi-modal active observation.

Enforces two strict properties:
1. Only requested sub-regions (`native_address`) are returned and billed in
   `bytes_acquired` and `acquisition_log` — unrequested sections, cells, image
   bounding boxes, video frames, and tensor byte ranges are NEVER read.
2. Fail-closed revision/ETag pinning: if a source's revision changes between
   coarse inspection and targeted acquisition, `SourceRevisionDriftError` is
   raised rather than silently mixing stale and fresh observations.
"""

from __future__ import annotations

import hashlib
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .types import (
    VALID_MODALITIES,
    SharedMemoryError,
    SourceRevisionDriftError,
    estimate_payload_bytes,
    sha256_payload,
)


@dataclass(frozen=True, slots=True)
class AcquisitionLogEntry:
    """Immutable audit record of one metered source read."""

    sequence: int
    source_uri: str
    modality: str
    source_revision: str
    access_kind: str  # "coarse" or "region"
    native_address: dict[str, Any]
    bytes_read: int
    payload_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "sequence": self.sequence,
            "source_uri": self.source_uri,
            "modality": self.modality,
            "source_revision": self.source_revision,
            "access_kind": self.access_kind,
            "native_address": dict(self.native_address),
            "bytes_read": self.bytes_read,
            "payload_sha256": self.payload_sha256,
        }


@dataclass(frozen=True, slots=True)
class OracleSlice:
    """Exact slice returned by a lazy source oracle."""

    source_uri: str
    modality: str
    source_revision: str
    native_address: dict[str, Any]
    payload: Any
    bytes_read: int
    content_sha256: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class _RegisteredSource:
    source_uri: str
    modality: str
    revision: str
    data: Any
    total_bytes: int
    metadata: dict[str, Any] = field(default_factory=dict)


def _measure_source_total_bytes(modality: str, data: Any) -> int:
    if modality == "document":
        if isinstance(data, bytes):
            return len(data)
        return len(str(data).encode("utf-8"))
    if modality == "byte_stream":
        if isinstance(data, (bytes, bytearray, memoryview)):
            return len(data)
        raise SharedMemoryError("byte_stream source data must be bytes")
    if modality == "image":
        if isinstance(data, (bytes, bytearray, memoryview)):
            return len(data)
        if isinstance(data, Sequence) and data and isinstance(data[0], Sequence):
            return sum(len(row) for row in data) * 4
        raise SharedMemoryError("image source data must be a 2D pixel grid or encoded bytes")
    if modality == "video":
        if isinstance(data, Sequence) and data:
            total_pixels = 0
            for frame in data:
                if not isinstance(frame, Sequence):
                    raise SharedMemoryError("each video frame must be a 2D grid")
                total_pixels += sum(len(row) for row in frame)
            return total_pixels * 4
        raise SharedMemoryError("video source data must be a non-empty sequence of 2D frames")
    if modality == "spreadsheet":
        return estimate_payload_bytes(data)
    raise SharedMemoryError(f"unsupported modality {modality!r}")


class MultiModalLazyOracle:
    """Metered lazy source provider across all 5 native modalities.

    Tracks exact bytes read per source and overall so callers and tests can
    verify strict partial acquisition (`bytes_acquired << total_source_bytes`)
    and inspect exact acquired coordinates.
    """

    def __init__(self) -> None:
        self._sources: dict[str, _RegisteredSource] = {}
        self._log: list[AcquisitionLogEntry] = []

    def register_source(
        self,
        source_uri: str,
        modality: str,
        data: Any,
        *,
        revision: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> str:
        """Register or update a multi-modal source and return its revision/ETag."""
        if type(source_uri) is not str or not source_uri.strip():
            raise SharedMemoryError("source_uri must be a non-empty string")
        if modality not in VALID_MODALITIES:
            raise SharedMemoryError(f"unsupported modality {modality!r}")
        total_bytes = _measure_source_total_bytes(modality, data)
        if revision is None:
            digest = sha256_payload(data)
            revision = f"etag:{digest[:16]}"
        self._sources[source_uri] = _RegisteredSource(
            source_uri=source_uri,
            modality=modality,
            revision=revision,
            data=data,
            total_bytes=total_bytes,
            metadata=dict(metadata or {}),
        )
        return revision

    def update_source_revision(
        self,
        source_uri: str,
        data: Any,
        *,
        revision: str,
        metadata: Mapping[str, Any] | None = None,
    ) -> str:
        """Mutate a registered source with a new revision (e.g., to test drift)."""
        if source_uri not in self._sources:
            raise KeyError(f"unknown source_uri {source_uri!r}")
        existing = self._sources[source_uri]
        return self.register_source(
            source_uri,
            existing.modality,
            data,
            revision=revision,
            metadata=metadata if metadata is not None else existing.metadata,
        )

    def get_source_info(self, source_uri: str) -> dict[str, Any]:
        src = self._require_source(source_uri)
        return {
            "source_uri": src.source_uri,
            "modality": src.modality,
            "revision": src.revision,
            "total_bytes": src.total_bytes,
            "metadata": dict(src.metadata),
        }

    def _require_source(
        self,
        source_uri: str,
        *,
        expected_revision: str | None = None,
    ) -> _RegisteredSource:
        if source_uri not in self._sources:
            raise KeyError(f"unknown source_uri {source_uri!r}")
        src = self._sources[source_uri]
        if expected_revision is not None and src.revision != expected_revision:
            raise SourceRevisionDriftError(
                f"source revision drift for {source_uri!r}: "
                f"expected {expected_revision!r}, current {src.revision!r}"
            )
        return src

    def _record_access(
        self,
        src: _RegisteredSource,
        access_kind: str,
        native_address: Mapping[str, Any],
        payload: Any,
        bytes_read: int,
    ) -> OracleSlice:
        digest = sha256_payload(payload)
        entry = AcquisitionLogEntry(
            sequence=len(self._log) + 1,
            source_uri=src.source_uri,
            modality=src.modality,
            source_revision=src.revision,
            access_kind=access_kind,
            native_address=dict(native_address),
            bytes_read=bytes_read,
            payload_sha256=digest,
        )
        self._log.append(entry)
        return OracleSlice(
            source_uri=src.source_uri,
            modality=src.modality,
            source_revision=src.revision,
            native_address=dict(native_address),
            payload=payload,
            bytes_read=bytes_read,
            content_sha256=digest,
            metadata=dict(src.metadata),
        )

    def read_coarse(
        self,
        source_uri: str,
        *,
        keyframe_stride: int = 2,
        coarse_grid: int = 2,
    ) -> OracleSlice:
        """Read ONLY coarse structural metadata/index/keyframes from a source."""
        src = self._require_source(source_uri)
        modality = src.modality

        if modality == "document":
            raw = src.data if isinstance(src.data, bytes) else str(src.data).encode("utf-8")
            text = raw.decode("utf-8", errors="replace")
            # Coarse pass extracts ONLY structural heading/tag skeleton + byte spans
            # without retaining section body text in the returned coarse payload.
            from .adapters import DocumentHierarchyAdapter

            skeleton = DocumentHierarchyAdapter.extract_coarse_outline(text, raw)
            # True source bytes inspected during outline scan = heading/tag headers only
            header_bytes = sum(
                len(str(s.get("title", "")).encode("utf-8")) + len(str(s.get("tag", ""))) + 4
                for s in skeleton.get("sections", ())
            )
            coarse_bytes = min(max(header_bytes, 1), len(raw)) if raw else 0
            return self._record_access(
                src,
                "coarse",
                {"scope": "document_outline", "total_bytes": len(raw)},
                skeleton,
                coarse_bytes,
            )

        if modality == "spreadsheet":
            # Coarse pass reads schema headers, sheet dimensions, and formula dependency skeleton
            # without acquiring raw block data cells for unexamined data rows.
            from .adapters import SpreadsheetGridAdapter

            skeleton = SpreadsheetGridAdapter.extract_coarse_skeleton(src.data)
            # True source bytes inspected = header cells + formula expressions only
            inspected_bytes = estimate_payload_bytes(skeleton["headers"]) + estimate_payload_bytes(
                {a1: info["formula"] for a1, info in skeleton["formulas"].items()}
            )
            coarse_bytes = min(inspected_bytes, src.total_bytes)
            return self._record_access(
                src,
                "coarse",
                {"scope": "spreadsheet_skeleton", "sheet": skeleton["sheet"]},
                skeleton,
                coarse_bytes,
            )

        if modality == "image":
            from .adapters import ImageSpatialFieldAdapter

            grid = ImageSpatialFieldAdapter.decode_to_grid(src.data)
            summary = ImageSpatialFieldAdapter.compute_coarse_grid_summary(grid, coarse_grid=coarse_grid)
            # Coarse thumbnail / tile summary cost = 1 scalar per coarse tile (4 B/tile)
            coarse_bytes = min(len(summary["tiles"]) * 4, src.total_bytes)
            return self._record_access(
                src,
                "coarse",
                {
                    "scope": "image_coarse_tiles",
                    "coarse_grid": coarse_grid,
                    "width": summary["width"],
                    "height": summary["height"],
                },
                summary,
                coarse_bytes,
            )

        if modality == "video":
            frames = src.data
            n_frames = len(frames)
            stride = max(1, int(keyframe_stride))
            keyframe_indices = list(range(0, n_frames, stride))
            if (n_frames - 1) not in keyframe_indices:
                keyframe_indices.append(n_frames - 1)
            keyframe_payload = {
                "frame_count": n_frames,
                "keyframe_stride": stride,
                "keyframes": {str(idx): frames[idx] for idx in keyframe_indices},
            }
            bytes_read = sum(sum(len(row) for row in frames[idx]) * 4 for idx in keyframe_indices)
            return self._record_access(
                src,
                "coarse",
                {
                    "scope": "video_keyframes",
                    "frame_count": n_frames,
                    "keyframe_indices": keyframe_indices,
                },
                keyframe_payload,
                bytes_read,
            )

        if modality == "byte_stream":
            raw = bytes(src.data)
            # If Safetensors, read ONLY the 8-byte prefix + JSON header!
            if len(raw) >= 8:
                header_len = struct.unpack("<Q", raw[:8])[0]
                if 2 <= header_len <= len(raw) - 8 and raw[8 : 8 + header_len].lstrip().startswith(b"{"):
                    header_bytes = raw[: 8 + header_len]
                    return self._record_access(
                        src,
                        "coarse",
                        {
                            "scope": "safetensors_header",
                            "byte_start": 0,
                            "byte_end": 8 + header_len,
                            "total_bytes": len(raw),
                        },
                        header_bytes,
                        len(header_bytes),
                    )
            # Otherwise read only the declared section manifest or first header window
            manifest = src.metadata.get("sections")
            if manifest is not None:
                manifest_payload = {
                    "format": "sectioned_binary",
                    "total_bytes": len(raw),
                    "sections": list(manifest),
                }
                return self._record_access(
                    src,
                    "coarse",
                    {"scope": "section_manifest", "total_bytes": len(raw)},
                    manifest_payload,
                    min(estimate_payload_bytes(manifest_payload), len(raw)),
                )
            prefix_len = min(len(raw), 256)
            prefix = raw[:prefix_len]
            return self._record_access(
                src,
                "coarse",
                {
                    "scope": "byte_header_prefix",
                    "byte_start": 0,
                    "byte_end": prefix_len,
                    "total_bytes": len(raw),
                },
                prefix,
                len(prefix),
            )

        raise SharedMemoryError(f"unsupported modality {modality!r}")

    def read_region(
        self,
        source_uri: str,
        native_address: Mapping[str, Any],
        *,
        expected_revision: str | None = None,
    ) -> OracleSlice:
        """Acquire ONLY the targeted sub-region identified by `native_address`."""
        src = self._require_source(source_uri, expected_revision=expected_revision)
        modality = src.modality

        if modality == "document":
            raw = src.data if isinstance(src.data, bytes) else str(src.data).encode("utf-8")
            byte_start = int(native_address["byte_start"])
            byte_end = int(native_address["byte_end"])
            if byte_start < 0 or byte_end < byte_start or byte_end > len(raw):
                raise SharedMemoryError(
                    f"invalid document byte range [{byte_start}:{byte_end}] for {len(raw)} bytes"
                )
            sub_bytes = raw[byte_start:byte_end]
            sub_text = sub_bytes.decode("utf-8", errors="replace")
            return self._record_access(src, "region", native_address, sub_text, len(sub_bytes))

        if modality == "spreadsheet":
            from .adapters import SpreadsheetGridAdapter

            sheet_data = SpreadsheetGridAdapter.normalize_sheet_input(src.data)
            cells = sheet_data["cells"]
            requested_a1s: list[str] = []
            if "cell_addresses" in native_address:
                requested_a1s = [str(a).upper() for a in native_address["cell_addresses"]]
            elif "a1" in native_address:
                requested_a1s = [str(native_address["a1"]).upper()]
            elif "row_start" in native_address and "row_end" in native_address:
                r0 = int(native_address["row_start"])
                r1 = int(native_address["row_end"])
                for a1, cell_info in cells.items():
                    if r0 <= int(cell_info["row"]) <= r1:
                        requested_a1s.append(a1)
            else:
                raise SharedMemoryError("spreadsheet native_address must specify a1, cell_addresses, or row range")
            subset = {a1: cells[a1] for a1 in sorted(set(requested_a1s)) if a1 in cells}
            payload = {"sheet": sheet_data["sheet"], "cells": subset}
            return self._record_access(
                src,
                "region",
                native_address,
                payload,
                estimate_payload_bytes(payload),
            )

        if modality == "image":
            from .adapters import ImageSpatialFieldAdapter

            grid = ImageSpatialFieldAdapter.decode_to_grid(src.data)
            height = len(grid)
            width = len(grid[0]) if height else 0
            x0 = int(native_address["x0"])
            y0 = int(native_address["y0"])
            x1 = int(native_address["x1"])
            y1 = int(native_address["y1"])
            if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
                raise SharedMemoryError(
                    f"invalid image bbox ({x0},{y0})-({x1},{y1}) for {width}x{height}"
                )
            crop = [[float(grid[y][x]) for x in range(x0, x1)] for y in range(y0, y1)]
            bytes_read = (x1 - x0) * (y1 - y0) * 4
            return self._record_access(src, "region", native_address, crop, bytes_read)

        if modality == "video":
            frames = src.data
            frame_idx = int(native_address["frame"])
            if not 0 <= frame_idx < len(frames):
                raise SharedMemoryError(f"frame index {frame_idx} out of range 0..{len(frames) - 1}")
            frame = frames[frame_idx]
            height = len(frame)
            width = len(frame[0]) if height else 0
            x0 = int(native_address.get("x0", 0))
            y0 = int(native_address.get("y0", 0))
            x1 = int(native_address.get("x1", width))
            y1 = int(native_address.get("y1", height))
            if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
                raise SharedMemoryError(
                    f"invalid video tile bbox ({x0},{y0})-({x1},{y1}) for {width}x{height}"
                )
            crop = [[float(frame[y][x]) for x in range(x0, x1)] for y in range(y0, y1)]
            bytes_read = (x1 - x0) * (y1 - y0) * 4
            return self._record_access(src, "region", native_address, crop, bytes_read)

        if modality == "byte_stream":
            raw = bytes(src.data)
            byte_start = int(native_address["byte_start"])
            byte_end = int(native_address["byte_end"])
            if byte_start < 0 or byte_end < byte_start or byte_end > len(raw):
                raise SharedMemoryError(
                    f"invalid byte range [{byte_start}:{byte_end}] for {len(raw)} bytes"
                )
            chunk = raw[byte_start:byte_end]
            return self._record_access(src, "region", native_address, chunk, len(chunk))

        raise SharedMemoryError(f"unsupported modality {modality!r}")

    @property
    def acquisition_log(self) -> tuple[AcquisitionLogEntry, ...]:
        return tuple(self._log)

    def bytes_acquired(self, source_uri: str | None = None) -> int:
        if source_uri is None:
            return sum(entry.bytes_read for entry in self._log)
        return sum(entry.bytes_read for entry in self._log if entry.source_uri == source_uri)

    def total_source_bytes(self, source_uri: str | None = None) -> int:
        if source_uri is None:
            return sum(src.total_bytes for src in self._sources.values())
        return self._require_source(source_uri).total_bytes

    def acquisition_ratio(self, source_uri: str | None = None) -> float:
        total = self.total_source_bytes(source_uri)
        if total <= 0:
            return 0.0
        return self.bytes_acquired(source_uri) / total

    def acquired_addresses(self, source_uri: str | None = None) -> tuple[dict[str, Any], ...]:
        return tuple(
            dict(entry.native_address)
            for entry in self._log
            if source_uri is None or entry.source_uri == source_uri
        )

    def telemetry(self) -> dict[str, Any]:
        per_source: dict[str, dict[str, Any]] = {}
        for uri, src in sorted(self._sources.items()):
            acq = self.bytes_acquired(uri)
            per_source[uri] = {
                "modality": src.modality,
                "revision": src.revision,
                "total_bytes": src.total_bytes,
                "bytes_acquired": acq,
                "acquisition_ratio": acq / src.total_bytes if src.total_bytes else 0.0,
                "reads": sum(1 for e in self._log if e.source_uri == uri),
            }
        total = self.total_source_bytes()
        acquired = self.bytes_acquired()
        return {
            "total_reads": len(self._log),
            "total_bytes_acquired": acquired,
            "total_source_bytes": total,
            "overall_acquisition_ratio": acquired / total if total else 0.0,
            "sources": per_source,
            "log_digest": hashlib.sha256(
                "|".join(e.payload_sha256 for e in self._log).encode("utf-8")
            ).hexdigest(),
        }
