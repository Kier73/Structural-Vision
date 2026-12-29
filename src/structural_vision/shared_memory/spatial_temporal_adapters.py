"""Image (2D spatial quadtree) and Video (temporal sequence) geometry-preserving adapters.

ImageSpatialFieldAdapter:
- Supports 2D numeric rasters, zero-dependency ASCII/binary PGM (`P2`/`P5`),
  and PNG/JPEG/BMP bytes (via Pillow when supplied encoded bytes).
- Preserves native pixel bounding boxes `(x0, y0, x1, y1)` + quadtree indices
  `(level, grid_x, grid_y)`, explicit 4-connected spatial adjacency edges
  (`north`, `south`, `east`, `west`), and coarse-to-fine `refines` / `coarse_parent`.
- Computes regional variance, edge gradient energy, and entropy to calibrate
  epistemic uncertainty so active attention subdivides ONLY high-variance tiles.

VideoTemporalAdapter:
- Preserves multi-frame spatial-temporal coordinates `(frame, tile_x, tile_y, x0, y0, x1, y1)`.
- Builds explicit temporal correspondence edges (`next_frame`, `prev_frame`),
  spatial adjacency (`north`, `south`, `east`, `west`), and motion tracking
  edges (`tracks_region`) via minimum L1 signature displacement across neighbors.
- Separates persistent (static background) from transient (moving/flashing)
  regions and supports keyframe-first coarse observation with targeted
  intermediate frame-tile acquisition and temporal interpolation residuals.
"""

from __future__ import annotations

import io
import math
from collections.abc import Mapping, Sequence
from typing import Any

from .adapter_base import AdapterBundle, clamp, make_obs_id, tile_statistics
from .types import (
    PredictiveResidualRecord,
    ReusableAbstraction,
    SharedMemoryError,
    SourceLinkedObservation,
    StructuralNode,
    StructuralRelationship,
    UncertaintyRecord,
    sha256_payload,
)


def _decode_pgm(raw: bytes) -> list[list[float]]:
    """Zero-dependency parser for ASCII (P2) and binary (P5) PGM grayscale images."""
    pos = 0
    n = len(raw)

    def next_token() -> bytes:
        nonlocal pos
        while pos < n:
            b = raw[pos]
            if b in b" \t\r\n":
                pos += 1
            elif b == ord("#"):
                while pos < n and raw[pos] != ord("\n"):
                    pos += 1
            else:
                break
        start = pos
        while pos < n and raw[pos] not in b" \t\r\n#":
            pos += 1
        return raw[start:pos]

    magic = next_token()
    if magic not in {b"P2", b"P5"}:
        raise SharedMemoryError(f"unsupported PGM magic {magic!r}")
    width = int(next_token())
    height = int(next_token())
    maxval = int(next_token())
    if width <= 0 or height <= 0 or not (1 <= maxval <= 65535):
        raise SharedMemoryError("invalid PGM dimensions or maxval")
    scale = 255.0 / maxval

    if magic == b"P2":
        vals = [int(next_token()) * scale for _ in range(width * height)]
        return [vals[y * width : (y + 1) * width] for y in range(height)]

    # P5 binary: skip single whitespace byte after maxval
    if pos < n and raw[pos] in b" \t\r\n":
        pos += 1
    if maxval < 256:
        data = raw[pos : pos + width * height]
        if len(data) < width * height:
            raise SharedMemoryError("truncated P5 PGM pixel buffer")
        return [
            [data[y * width + x] * scale for x in range(width)]
            for y in range(height)
        ]
    # 16-bit big-endian P5
    needed = width * height * 2
    data = raw[pos : pos + needed]
    if len(data) < needed:
        raise SharedMemoryError("truncated 16-bit P5 PGM pixel buffer")
    grid: list[list[float]] = []
    for y in range(height):
        row: list[float] = []
        for x in range(width):
            off = (y * width + x) * 2
            val = (data[off] << 8) | data[off + 1]
            row.append(val * scale)
        grid.append(row)
    return grid


def _image_uncertainty(stats: Mapping[str, float], *, is_leaf: bool = False) -> float:
    """Calibrated epistemic uncertainty from internal std & edge gradient energy."""
    if is_leaf:
        return clamp(0.03 + 0.08 * (stats["std"] / 127.5), 0.02, 0.15)
    norm_std = clamp(stats["std"] / 127.5, 0.0, 1.0)
    norm_edge = clamp(stats["edge_energy"] / 127.5, 0.0, 1.0)
    norm_ent = clamp(stats["entropy"] / 4.0, 0.0, 1.0)
    raw = 0.45 * norm_std + 0.40 * norm_edge + 0.15 * norm_ent
    return clamp(0.05 + 0.93 * raw, 0.05, 0.98)


def _wire_4_neighbors(
    tile_nodes: Mapping[tuple[int, int], str],
    modality: str,
    relationships: list[StructuralRelationship],
) -> None:
    """Add exact north/south/east/west adjacency edges on a 2D grid."""
    for (gx, gy), nid in sorted(tile_nodes.items()):
        if (gx, gy - 1) in tile_nodes:
            relationships.append(
                StructuralRelationship(nid, "north", tile_nodes[(gx, gy - 1)], modality, {"dx": 0, "dy": -1})
            )
        if (gx, gy + 1) in tile_nodes:
            relationships.append(
                StructuralRelationship(nid, "south", tile_nodes[(gx, gy + 1)], modality, {"dx": 0, "dy": 1})
            )
        if (gx + 1, gy) in tile_nodes:
            relationships.append(
                StructuralRelationship(nid, "east", tile_nodes[(gx + 1, gy)], modality, {"dx": 1, "dy": 0})
            )
        if (gx - 1, gy) in tile_nodes:
            relationships.append(
                StructuralRelationship(nid, "west", tile_nodes[(gx - 1, gy)], modality, {"dx": -1, "dy": 0})
            )


class ImageSpatialFieldAdapter:
    """Geometry-preserving coarse-to-fine 2D spatial quadtree image adapter."""

    modality = "image"

    def __init__(self, *, coarse_grid: int = 2, variance_threshold: float = 25.0) -> None:
        if coarse_grid < 1:
            raise SharedMemoryError("coarse_grid must be >= 1")
        self.coarse_grid = coarse_grid
        self.variance_threshold = variance_threshold

    @staticmethod
    def decode_to_grid(data: Any) -> list[list[float]]:
        """Decode a 2D numeric raster, PGM bytes, or Pillow-supported image bytes."""
        if isinstance(data, (bytes, bytearray, memoryview)):
            raw = bytes(data)
            if raw.startswith((b"P2", b"P5")):
                return _decode_pgm(raw)
            try:
                from PIL import Image
            except ImportError as exc:
                raise SharedMemoryError(
                    "Encoded non-PGM image bytes require Pillow; pass a 2D numeric grid or PGM bytes"
                ) from exc
            with Image.open(io.BytesIO(raw)) as img:
                gray = img.convert("L")
                w, h = gray.size
                get_flat = getattr(gray, "get_flattened_data", None)
                flat = list(get_flat() if get_flat is not None else gray.getdata())
                return [[float(flat[y * w + x]) for x in range(w)] for y in range(h)]

        if isinstance(data, Sequence) and data and isinstance(data[0], Sequence):
            width = len(data[0])
            if width == 0:
                raise SharedMemoryError("image rows must be non-empty")
            grid: list[list[float]] = []
            for row in data:
                if len(row) != width:
                    raise SharedMemoryError("all image rows must have equal width")
                grid.append([float(v) for v in row])
            return grid
        raise SharedMemoryError("image data must be a 2D grid or image bytes")

    @staticmethod
    def compute_coarse_grid_summary(grid: list[list[float]], *, coarse_grid: int = 2) -> dict[str, Any]:
        """Compute coarse tile statistics without storing raw pixel buffers."""
        height = len(grid)
        width = len(grid[0]) if height else 0
        if height == 0 or width == 0:
            raise SharedMemoryError("image grid must be non-empty")
        g = max(1, min(coarse_grid, width, height))
        root_stats = tile_statistics(grid)
        tiles: list[dict[str, Any]] = []
        for gy in range(g):
            y0 = round(gy * height / g)
            y1 = max(y0 + 1, round((gy + 1) * height / g))
            for gx in range(g):
                x0 = round(gx * width / g)
                x1 = max(x0 + 1, round((gx + 1) * width / g))
                patch = [[grid[y][x] for x in range(x0, x1)] for y in range(y0, y1)]
                stats = tile_statistics(patch)
                tiles.append(
                    {
                        "level": 1,
                        "grid_x": gx,
                        "grid_y": gy,
                        "x0": x0,
                        "y0": y0,
                        "x1": x1,
                        "y1": y1,
                        "stats": stats,
                    }
                )
        return {
            "width": width,
            "height": height,
            "coarse_grid": g,
            "root_stats": root_stats,
            "tiles": tiles,
        }

    def coarse_observe(
        self,
        source_uri: str,
        coarse_summary: Mapping[str, Any],
        *,
        source_revision: str,
        revision: int,
    ) -> AdapterBundle:
        """Build level-0 root + level-1 coarse spatial tiles with 4-connected adjacency."""
        width = int(coarse_summary["width"])
        height = int(coarse_summary["height"])
        coarse_grid = int(coarse_summary["coarse_grid"])
        root_stats = dict(coarse_summary["root_stats"])
        tiles = list(coarse_summary["tiles"])

        bundle = AdapterBundle(
            modality=self.modality,
            source_uri=source_uri,
            source_revision=source_revision,
        )
        root_id = f"img:{source_uri}:L0:0:0"
        root_addr = {
            "level": 0,
            "grid_x": 0,
            "grid_y": 0,
            "x0": 0,
            "y0": 0,
            "x1": width,
            "y1": height,
            "width": width,
            "height": height,
        }
        bundle.nodes.append(
            StructuralNode(
                node_id=root_id,
                modality=self.modality,
                kind="image_tile",
                source_uri=source_uri,
                source_revision=source_revision,
                native_address=root_addr,
                summary_features={k: float(v) for k, v in root_stats.items()},
                metadata={"coarse_grid": coarse_grid},
            )
        )
        bundle.observations.append(
            SourceLinkedObservation(
                observation_id=make_obs_id(self.modality, root_id, revision, "coarse"),
                node_id=root_id,
                modality=self.modality,
                source_uri=source_uri,
                source_revision=source_revision,
                content_sha256=sha256_payload(dict(coarse_summary)),
                native_address=root_addr,
                revision_recorded=revision,
                payload=dict(coarse_summary),
                is_coarse=True,
            )
        )
        bundle.uncertainties.append(
            UncertaintyRecord(
                node_id=root_id,
                modality=self.modality,
                epistemic_uncertainty=0.15,
                variance=float(root_stats["variance"]),
                entropy=float(root_stats["entropy"]),
                status="observed",
                reason="coarse_root_summarized",
                revision=revision,
                acquisition_cost=1.0,
            )
        )

        grid_map: dict[tuple[int, int], str] = {}
        high_var_tiles: list[str] = []
        tile_means: dict[str, float] = {}
        for t in tiles:
            lvl = int(t["level"])
            gx, gy = int(t["grid_x"]), int(t["grid_y"])
            x0, y0, x1, y1 = int(t["x0"]), int(t["y0"]), int(t["x1"]), int(t["y1"])
            stats = dict(t["stats"])
            tid = f"img:{source_uri}:L{lvl}:{gx}:{gy}"
            grid_map[(gx, gy)] = tid
            tile_means[tid] = float(stats["mean"])
            can_split = (x1 - x0) >= 2 and (y1 - y0) >= 2
            unc = _image_uncertainty(stats, is_leaf=not can_split)
            needs_refine = can_split and (
                float(stats["variance"]) > self.variance_threshold
                or float(stats["edge_energy"]) > 8.0
            )
            if needs_refine:
                high_var_tiles.append(tid)

            bundle.nodes.append(
                StructuralNode(
                    node_id=tid,
                    modality=self.modality,
                    kind="image_tile",
                    source_uri=source_uri,
                    source_revision=source_revision,
                    native_address={
                        "level": lvl,
                        "grid_x": gx,
                        "grid_y": gy,
                        "x0": x0,
                        "y0": y0,
                        "x1": x1,
                        "y1": y1,
                        "width": width,
                        "height": height,
                    },
                    summary_features={k: float(v) for k, v in stats.items()},
                    metadata={"can_subdivide": can_split},
                )
            )
            bundle.relationships.append(
                StructuralRelationship(root_id, "refines", tid, self.modality, {"level": lvl})
            )
            bundle.relationships.append(
                StructuralRelationship(tid, "coarse_parent", root_id, self.modality, {"level": lvl})
            )
            bundle.uncertainties.append(
                UncertaintyRecord(
                    node_id=tid,
                    modality=self.modality,
                    epistemic_uncertainty=unc if needs_refine else clamp(unc, 0.04, 0.14),
                    variance=float(stats["variance"]),
                    entropy=float(stats["entropy"]),
                    status="coarse" if needs_refine else "observed",
                    reason=(
                        "high_regional_variance_or_edge_energy"
                        if needs_refine
                        else "homogeneous_tile_resolved_at_coarse_scale"
                    ),
                    revision=revision,
                    acquisition_cost=max(1.0, ((x1 - x0) * (y1 - y0)) / 16.0),
                )
            )

        _wire_4_neighbors(grid_map, self.modality, bundle.relationships)

        bundle.abstractions.append(
            ReusableAbstraction(
                abstraction_id=f"abs:image:{source_uri}:quadtree",
                modality=self.modality,
                kind="image_spatial_quadtree_field",
                source_uri=source_uri,
                node_ids=tuple(n.node_id for n in bundle.nodes),
                schema_summary={
                    "width": width,
                    "height": height,
                    "coarse_grid": coarse_grid,
                    "high_uncertainty_tiles": high_var_tiles,
                },
                invariants=(
                    {
                        "name": "tile_partition_covers_image",
                        "width": width,
                        "height": height,
                        "tile_count": len(tiles),
                    },
                ),
                predictive_model={
                    "model_type": "quadtree_tile_means",
                    "root_mean": float(root_stats["mean"]),
                    "tile_means": tile_means,
                },
                confidence=0.80 if not high_var_tiles else 0.65,
                revision=revision,
            )
        )
        return bundle

    def refine_region(
        self,
        target_node: StructuralNode,
        crop_pixels: Sequence[Sequence[float]],
        *,
        source_revision: str,
        revision: int,
    ) -> AdapterBundle:
        """Subdivide ONLY the targeted coarse tile into 4 quadtree children."""
        addr = target_node.native_address
        parent_level = int(addr["level"])
        pgx, pgy = int(addr["grid_x"]), int(addr["grid_y"])
        x0, y0, x1, y1 = int(addr["x0"]), int(addr["y0"]), int(addr["x1"]), int(addr["y1"])
        width = int(addr.get("width", x1))
        height = int(addr.get("height", y1))
        patch = [[float(v) for v in row] for row in crop_pixels]
        ph = len(patch)
        pw = len(patch[0]) if ph else 0
        if pw == 0 or ph == 0:
            raise SharedMemoryError("empty image crop passed to refine_region")

        bundle = AdapterBundle(
            modality=self.modality,
            source_uri=target_node.source_uri,
            source_revision=source_revision,
        )
        parent_mean = float(target_node.summary_features.get("mean", tile_statistics(patch)["mean"]))

        # Subdivide into up to 2x2 quadtree children
        mid_x = max(1, pw // 2) if pw >= 2 else pw
        mid_y = max(1, ph // 2) if ph >= 2 else ph
        x_splits = [(0, mid_x), (mid_x, pw)] if pw >= 2 else [(0, pw)]
        y_splits = [(0, mid_y), (mid_y, ph)] if ph >= 2 else [(0, ph)]

        child_map: dict[tuple[int, int], str] = {}
        child_means: dict[str, float] = {}
        child_level = parent_level + 1
        max_child_var = 0.0

        for dy, (ry0, ry1) in enumerate(y_splits):
            for dx, (rx0, rx1) in enumerate(x_splits):
                sub = [[patch[y][x] for x in range(rx0, rx1)] for y in range(ry0, ry1)]
                stats = tile_statistics(sub)
                max_child_var = max(max_child_var, float(stats["variance"]))
                cgx = pgx * 2 + dx
                cgy = pgy * 2 + dy
                cid = f"img:{target_node.source_uri}:L{child_level}:{cgx}:{cgy}"
                child_map[(dx, dy)] = cid
                child_means[cid] = float(stats["mean"])
                can_split = (rx1 - rx0) >= 2 and (ry1 - ry0) >= 2
                child_needs_more = can_split and (
                    float(stats["variance"]) > self.variance_threshold
                    and child_level < 3
                )
                child_unc = _image_uncertainty(stats, is_leaf=not child_needs_more)

                bundle.nodes.append(
                    StructuralNode(
                        node_id=cid,
                        modality=self.modality,
                        kind="image_tile",
                        source_uri=target_node.source_uri,
                        source_revision=source_revision,
                        native_address={
                            "level": child_level,
                            "grid_x": cgx,
                            "grid_y": cgy,
                            "x0": x0 + rx0,
                            "y0": y0 + ry0,
                            "x1": x0 + rx1,
                            "y1": y0 + ry1,
                            "width": width,
                            "height": height,
                        },
                        summary_features={k: float(v) for k, v in stats.items()},
                        metadata={"parent_tile": target_node.node_id, "can_subdivide": can_split},
                    )
                )
                bundle.relationships.append(
                    StructuralRelationship(target_node.node_id, "refines", cid, self.modality, {"level": child_level})
                )
                bundle.relationships.append(
                    StructuralRelationship(cid, "coarse_parent", target_node.node_id, self.modality, {"level": child_level})
                )
                bundle.uncertainties.append(
                    UncertaintyRecord(
                        node_id=cid,
                        modality=self.modality,
                        epistemic_uncertainty=child_unc,
                        variance=float(stats["variance"]),
                        entropy=float(stats["entropy"]),
                        status="coarse" if child_needs_more else "observed",
                        reason=(
                            "subtile_retains_high_variance"
                            if child_needs_more
                            else "subtile_resolved_by_quadtree_refinement"
                        ),
                        revision=revision,
                        acquisition_cost=max(1.0, ((rx1 - rx0) * (ry1 - ry0)) / 16.0),
                    )
                )

                # Predictive residual: parent constant-field prediction vs observed sub-tile mean
                obs_mean = float(stats["mean"])
                mag = abs(obs_mean - parent_mean)
                norm = mag / 255.0
                bundle.residuals.append(
                    PredictiveResidualRecord(
                        residual_id=f"res:img:{cid}:r{revision}",
                        node_id=cid,
                        modality=self.modality,
                        revision=revision,
                        metric_name="tile_mean_intensity",
                        predicted=parent_mean,
                        observed=obs_mean,
                        residual_magnitude=mag,
                        normalized_residual=norm,
                        exceeded_threshold=mag > 12.0,
                        metadata={"parent_node": target_node.node_id, "level": child_level},
                    )
                )

        _wire_4_neighbors(child_map, self.modality, bundle.relationships)

        # Parent tile itself is now refined (uncertainty drops!)
        bundle.uncertainties.append(
            UncertaintyRecord(
                node_id=target_node.node_id,
                modality=self.modality,
                epistemic_uncertainty=0.05,
                variance=float(target_node.summary_features.get("variance", 0.0)),
                entropy=float(target_node.summary_features.get("entropy", 0.0)),
                status="refined",
                reason="quadtree_subdivision_completed",
                revision=revision,
                acquisition_cost=1.0,
            )
        )
        bundle.observations.append(
            SourceLinkedObservation(
                observation_id=make_obs_id(self.modality, target_node.node_id, revision, "region"),
                node_id=target_node.node_id,
                modality=self.modality,
                source_uri=target_node.source_uri,
                source_revision=source_revision,
                content_sha256=sha256_payload(patch),
                native_address=dict(target_node.native_address),
                revision_recorded=revision,
                payload=patch,
                is_coarse=False,
                metadata={"child_count": len(child_map)},
            )
        )
        bundle.abstractions.append(
            ReusableAbstraction(
                abstraction_id=f"abs:image:{target_node.node_id}:children",
                modality=self.modality,
                kind="image_quadtree_refinement",
                source_uri=target_node.source_uri,
                node_ids=(target_node.node_id, *sorted(child_means.keys())),
                schema_summary={
                    "parent_tile": target_node.node_id,
                    "child_level": child_level,
                    "child_count": len(child_means),
                    "max_child_variance": max_child_var,
                },
                invariants=(
                    {
                        "name": "child_mean_conserves_parent_mean",
                        "parent_mean": parent_mean,
                        "mean_of_children": sum(child_means.values()) / max(1, len(child_means)),
                    },
                ),
                predictive_model={
                    "model_type": "subtile_mean_lookup",
                    "tile_means": child_means,
                },
                confidence=0.95,
                revision=revision,
            )
        )
        return bundle

    def observe(
        self,
        source_uri: str,
        data: Any,
        *,
        source_revision: str = "rev:1",
        revision: int = 1,
    ) -> AdapterBundle:
        """Full coarse + adaptive high-variance subdivision of a 2D image."""
        grid = self.decode_to_grid(data)
        summary = self.compute_coarse_grid_summary(grid, coarse_grid=self.coarse_grid)
        bundle = self.coarse_observe(
            source_uri, summary, source_revision=source_revision, revision=revision
        )
        unc_by_id = {u.node_id: u for u in bundle.uncertainties}
        for node in list(bundle.nodes):
            if node.native_address.get("level") == 1 and unc_by_id[node.node_id].needs_observation:
                a = node.native_address
                crop = [
                    [grid[y][x] for x in range(int(a["x0"]), int(a["x1"]))]
                    for y in range(int(a["y0"]), int(a["y1"]))
                ]
                sub = self.refine_region(node, crop, source_revision=source_revision, revision=revision)
                bundle.nodes.extend(sub.nodes)
                bundle.relationships.extend(sub.relationships)
                bundle.observations.extend(sub.observations)
                bundle.uncertainties.extend(sub.uncertainties)
                bundle.residuals.extend(sub.residuals)
                bundle.abstractions.extend(sub.abstractions)
        return bundle


class VideoTemporalAdapter:
    """Geometry-preserving multi-frame video / temporal sequence adapter."""

    modality = "video"

    def __init__(self, *, tile_grid: int = 2, motion_threshold: float = 10.0) -> None:
        if tile_grid < 1:
            raise SharedMemoryError("tile_grid must be >= 1")
        self.tile_grid = tile_grid
        self.motion_threshold = motion_threshold

    def _tile_bounds(self, width: int, height: int) -> list[tuple[int, int, int, int, int, int]]:
        g = max(1, min(self.tile_grid, width, height))
        bounds: list[tuple[int, int, int, int, int, int]] = []
        for ty in range(g):
            y0 = round(ty * height / g)
            y1 = max(y0 + 1, round((ty + 1) * height / g))
            for tx in range(g):
                x0 = round(tx * width / g)
                x1 = max(x0 + 1, round((tx + 1) * width / g))
                bounds.append((tx, ty, x0, y0, x1, y1))
        return bounds

    def coarse_observe(
        self,
        source_uri: str,
        keyframe_payload: Mapping[str, Any],
        *,
        source_revision: str,
        revision: int,
    ) -> AdapterBundle:
        """Inspect sparse keyframes, link `next_frame`, detect persistent vs transient regions."""
        frame_count = int(keyframe_payload["frame_count"])
        raw_keyframes: Mapping[str, Sequence[Sequence[float]]] = keyframe_payload["keyframes"]
        keyframe_indices = sorted(int(k) for k in raw_keyframes)
        if not keyframe_indices:
            raise SharedMemoryError("video keyframe_payload contains no keyframes")

        first_frame = raw_keyframes[str(keyframe_indices[0])]
        height = len(first_frame)
        width = len(first_frame[0]) if height else 0
        bounds = self._tile_bounds(width, height)
        g = max(1, min(self.tile_grid, width, height))

        bundle = AdapterBundle(
            modality=self.modality,
            source_uri=source_uri,
            source_revision=source_revision,
        )
        root_id = f"vid:{source_uri}:root"
        bundle.nodes.append(
            StructuralNode(
                node_id=root_id,
                modality=self.modality,
                kind="video_sequence",
                source_uri=source_uri,
                source_revision=source_revision,
                native_address={
                    "frame_count": frame_count,
                    "width": width,
                    "height": height,
                    "tile_grid": g,
                    "keyframe_indices": keyframe_indices,
                },
                summary_features={
                    "frame_count": float(frame_count),
                    "keyframe_count": float(len(keyframe_indices)),
                    "width": float(width),
                    "height": float(height),
                },
            )
        )
        bundle.observations.append(
            SourceLinkedObservation(
                observation_id=make_obs_id(self.modality, root_id, revision, "coarse"),
                node_id=root_id,
                modality=self.modality,
                source_uri=source_uri,
                source_revision=source_revision,
                content_sha256=sha256_payload(dict(keyframe_payload)),
                native_address={"scope": "video_keyframes", "keyframe_indices": keyframe_indices},
                revision_recorded=revision,
                payload=dict(keyframe_payload),
                is_coarse=True,
            )
        )
        bundle.uncertainties.append(
            UncertaintyRecord(
                node_id=root_id,
                modality=self.modality,
                epistemic_uncertainty=0.12,
                variance=0.0,
                entropy=0.0,
                status="observed",
                reason="keyframes_indexed",
                revision=revision,
                acquisition_cost=1.0,
            )
        )

        # Extract per-keyframe tile stats
        tile_stats_by_ft: dict[tuple[int, int, int], dict[str, float]] = {}
        tile_id_by_ft: dict[tuple[int, int, int], str] = {}
        for f_idx in keyframe_indices:
            frame = raw_keyframes[str(f_idx)]
            spatial_map: dict[tuple[int, int], str] = {}
            for tx, ty, x0, y0, x1, y1 in bounds:
                patch = [[float(frame[y][x]) for x in range(x0, x1)] for y in range(y0, y1)]
                stats = tile_statistics(patch)
                tid = f"vid:{source_uri}:f{f_idx}:t{tx}_{ty}"
                tile_stats_by_ft[(f_idx, tx, ty)] = stats
                tile_id_by_ft[(f_idx, tx, ty)] = tid
                spatial_map[(tx, ty)] = tid
                bundle.nodes.append(
                    StructuralNode(
                        node_id=tid,
                        modality=self.modality,
                        kind="video_frame_tile",
                        source_uri=source_uri,
                        source_revision=source_revision,
                        native_address={
                            "frame": f_idx,
                            "tile_x": tx,
                            "tile_y": ty,
                            "x0": x0,
                            "y0": y0,
                            "x1": x1,
                            "y1": y1,
                            "grid_cols": g,
                            "grid_rows": g,
                        },
                        summary_features={k: float(v) for k, v in stats.items()},
                        metadata={"is_keyframe": True},
                    )
                )
                bundle.relationships.append(
                    StructuralRelationship(root_id, "contains_frame_tile", tid, self.modality, {"frame": f_idx})
                )
                bundle.uncertainties.append(
                    UncertaintyRecord(
                        node_id=tid,
                        modality=self.modality,
                        epistemic_uncertainty=0.05,
                        variance=float(stats["variance"]),
                        entropy=float(stats["entropy"]),
                        status="observed",
                        reason="keyframe_tile_observed",
                        revision=revision,
                        acquisition_cost=1.0,
                    )
                )
            _wire_4_neighbors(spatial_map, self.modality, bundle.relationships)

        # Temporal correspondence edges, motion tracking, and unexamined intermediate tiles
        max_delta_by_tile: dict[tuple[int, int], float] = {(tx, ty): 0.0 for tx, ty, *_ in bounds}
        for pair_idx in range(len(keyframe_indices) - 1):
            fa = keyframe_indices[pair_idx]
            fb = keyframe_indices[pair_idx + 1]
            for tx, ty, x0, y0, x1, y1 in bounds:
                sa = tile_stats_by_ft[(fa, tx, ty)]
                sb = tile_stats_by_ft[(fb, tx, ty)]
                delta = abs(sa["mean"] - sb["mean"]) + 0.5 * abs(sa["std"] - sb["std"])
                max_delta_by_tile[(tx, ty)] = max(max_delta_by_tile[(tx, ty)], delta)
                nid_a = tile_id_by_ft[(fa, tx, ty)]
                nid_b = tile_id_by_ft[(fb, tx, ty)]
                bundle.relationships.append(
                    StructuralRelationship(
                        nid_a,
                        "next_frame",
                        nid_b,
                        self.modality,
                        {"from_frame": fa, "to_frame": fb, "motion_delta": delta},
                    )
                )
                bundle.relationships.append(
                    StructuralRelationship(
                        nid_b,
                        "prev_frame",
                        nid_a,
                        self.modality,
                        {"from_frame": fb, "to_frame": fa, "motion_delta": delta},
                    )
                )

                # Motion tracking across 8-neighborhood when region changed significantly
                if delta > self.motion_threshold:
                    best_shift = (tx, ty)
                    best_dist = delta
                    for ntx, nty, *_ in bounds:
                        if abs(ntx - tx) <= 1 and abs(nty - ty) <= 1 and (ntx, nty) != (tx, ty):
                            cand = tile_stats_by_ft[(fb, ntx, nty)]
                            dist = abs(sa["mean"] - cand["mean"]) + 0.5 * abs(sa["std"] - cand["std"])
                            if dist < best_dist:
                                best_dist = dist
                                best_shift = (ntx, nty)
                    if best_shift != (tx, ty):
                        bundle.relationships.append(
                            StructuralRelationship(
                                nid_a,
                                "tracks_region",
                                tile_id_by_ft[(fb, best_shift[0], best_shift[1])],
                                self.modality,
                                {
                                    "dx": best_shift[0] - tx,
                                    "dy": best_shift[1] - ty,
                                    "signature_distance": best_dist,
                                },
                            )
                        )

                # Register intermediate unexamined frames between fa and fb
                if fb - fa > 1:
                    for fm in range(fa + 1, fb):
                        alpha = (fm - fa) / (fb - fa)
                        pred_mean = (1.0 - alpha) * sa["mean"] + alpha * sb["mean"]
                        mid_id = f"vid:{source_uri}:f{fm}:t{tx}_{ty}"
                        is_active_motion = delta > self.motion_threshold
                        unc = (
                            clamp(0.45 + 0.50 * clamp(delta / 80.0, 0.0, 1.0), 0.45, 0.96)
                            if is_active_motion
                            else 0.06
                        )
                        bundle.nodes.append(
                            StructuralNode(
                                node_id=mid_id,
                                modality=self.modality,
                                kind="video_frame_tile",
                                source_uri=source_uri,
                                source_revision=source_revision,
                                native_address={
                                    "frame": fm,
                                    "tile_x": tx,
                                    "tile_y": ty,
                                    "x0": x0,
                                    "y0": y0,
                                    "x1": x1,
                                    "y1": y1,
                                    "grid_cols": g,
                                    "grid_rows": g,
                                    "anchor_before": fa,
                                    "anchor_after": fb,
                                },
                                summary_features={
                                    "predicted_mean": pred_mean,
                                    "keyframe_delta": delta,
                                    "alpha": alpha,
                                },
                                metadata={
                                    "is_keyframe": False,
                                    "anchor_before_node": nid_a,
                                    "anchor_after_node": nid_b,
                                },
                            )
                        )
                        bundle.relationships.append(
                            StructuralRelationship(nid_a, "next_frame", mid_id, self.modality, {"interpolated": True})
                        )
                        bundle.relationships.append(
                            StructuralRelationship(mid_id, "next_frame", nid_b, self.modality, {"interpolated": True})
                        )
                        bundle.uncertainties.append(
                            UncertaintyRecord(
                                node_id=mid_id,
                                modality=self.modality,
                                epistemic_uncertainty=unc,
                                variance=(delta ** 2) / 4.0 if is_active_motion else 0.0,
                                entropy=math.log2(1.0 + delta) if is_active_motion else 0.0,
                                status="unexamined" if is_active_motion else "observed",
                                reason=(
                                    "high_inter_keyframe_motion_delta"
                                    if is_active_motion
                                    else "static_persistent_region_interpolated"
                                ),
                                revision=revision,
                                acquisition_cost=max(1.0, ((x1 - x0) * (y1 - y0)) / 16.0),
                            )
                        )

        persistent_tiles = sorted(
            f"{tx}_{ty}" for (tx, ty), d in max_delta_by_tile.items() if d <= self.motion_threshold
        )
        transient_tiles = sorted(
            f"{tx}_{ty}" for (tx, ty), d in max_delta_by_tile.items() if d > self.motion_threshold
        )

        bundle.abstractions.append(
            ReusableAbstraction(
                abstraction_id=f"abs:video:{source_uri}:dynamics",
                modality=self.modality,
                kind="video_temporal_persistence_model",
                source_uri=source_uri,
                node_ids=tuple(n.node_id for n in bundle.nodes),
                schema_summary={
                    "frame_count": frame_count,
                    "tile_grid": g,
                    "persistent_regions": persistent_tiles,
                    "transient_regions": transient_tiles,
                    "motion_threshold": self.motion_threshold,
                },
                invariants=(
                    {
                        "name": "persistent_regions_bounded_delta",
                        "persistent_regions": persistent_tiles,
                        "max_delta_bound": self.motion_threshold,
                    },
                ),
                predictive_model={
                    "model_type": "piecewise_linear_temporal_interpolation",
                    "persistent_tile_means": {
                        f"{tx}_{ty}": tile_stats_by_ft[(keyframe_indices[0], tx, ty)]["mean"]
                        for tx, ty, *_ in bounds
                        if f"{tx}_{ty}" in persistent_tiles
                    },
                    "max_delta_by_tile": {f"{tx}_{ty}": d for (tx, ty), d in max_delta_by_tile.items()},
                },
                confidence=0.90 if not transient_tiles else 0.72,
                revision=revision,
            )
        )
        return bundle

    def refine_region(
        self,
        target_node: StructuralNode,
        tile_pixels: Sequence[Sequence[float]],
        *,
        source_revision: str,
        revision: int,
    ) -> AdapterBundle:
        """Acquire ONLY one intermediate `(frame, tile_x, tile_y)` region and score residual."""
        patch = [[float(v) for v in row] for row in tile_pixels]
        stats = tile_statistics(patch)
        pred_mean = float(target_node.summary_features.get("predicted_mean", stats["mean"]))
        obs_mean = float(stats["mean"])
        mag = abs(obs_mean - pred_mean)
        norm = mag / 255.0

        bundle = AdapterBundle(
            modality=self.modality,
            source_uri=target_node.source_uri,
            source_revision=source_revision,
        )
        updated = StructuralNode(
            node_id=target_node.node_id,
            modality=self.modality,
            kind="video_frame_tile",
            source_uri=target_node.source_uri,
            source_revision=source_revision,
            native_address=dict(target_node.native_address),
            summary_features={**target_node.summary_features, **{k: float(v) for k, v in stats.items()}},
            metadata={
                **target_node.metadata,
                "acquired": True,
                "classification": "transient" if mag > self.motion_threshold or target_node.summary_features.get("keyframe_delta", 0.0) > self.motion_threshold else "persistent",
            },
        )
        bundle.nodes.append(updated)
        bundle.observations.append(
            SourceLinkedObservation(
                observation_id=make_obs_id(self.modality, target_node.node_id, revision, "region"),
                node_id=target_node.node_id,
                modality=self.modality,
                source_uri=target_node.source_uri,
                source_revision=source_revision,
                content_sha256=sha256_payload(patch),
                native_address=dict(target_node.native_address),
                revision_recorded=revision,
                payload=patch,
                is_coarse=False,
            )
        )
        bundle.residuals.append(
            PredictiveResidualRecord(
                residual_id=f"res:vid:{target_node.node_id}:r{revision}",
                node_id=target_node.node_id,
                modality=self.modality,
                revision=revision,
                metric_name="temporal_interpolated_mean",
                predicted=pred_mean,
                observed=obs_mean,
                residual_magnitude=mag,
                normalized_residual=norm,
                exceeded_threshold=mag > self.motion_threshold,
                metadata={
                    "frame": target_node.native_address.get("frame"),
                    "tile_x": target_node.native_address.get("tile_x"),
                    "tile_y": target_node.native_address.get("tile_y"),
                },
            )
        )
        bundle.uncertainties.append(
            UncertaintyRecord(
                node_id=target_node.node_id,
                modality=self.modality,
                epistemic_uncertainty=0.04,
                variance=float(stats["variance"]),
                entropy=float(stats["entropy"]),
                status="refined",
                reason="intermediate_frame_tile_acquired",
                revision=revision,
                acquisition_cost=1.0,
            )
        )
        bundle.abstractions.append(
            ReusableAbstraction(
                abstraction_id=f"abs:video:{target_node.node_id}:refined",
                modality=self.modality,
                kind="video_refined_frame_tile",
                source_uri=target_node.source_uri,
                node_ids=(target_node.node_id,),
                schema_summary={
                    "frame": target_node.native_address.get("frame"),
                    "tile_x": target_node.native_address.get("tile_x"),
                    "tile_y": target_node.native_address.get("tile_y"),
                    "classification": updated.metadata["classification"],
                },
                invariants=(
                    {
                        "name": "temporal_observation_anchored",
                        "frame": target_node.native_address.get("frame"),
                        "observed_mean": obs_mean,
                    },
                ),
                predictive_model={
                    "model_type": "observed_frame_tile_mean",
                    "observed_mean": obs_mean,
                    "observed_std": float(stats["std"]),
                },
                confidence=0.96,
                revision=revision,
            )
        )
        return bundle

    def observe(
        self,
        source_uri: str,
        frames: Sequence[Sequence[Sequence[float]]],
        *,
        source_revision: str = "rev:1",
        revision: int = 1,
        keyframe_stride: int = 1,
    ) -> AdapterBundle:
        """Observe a multi-frame sequence (all frames when stride=1, or keyframes + refine)."""
        n = len(frames)
        if n == 0:
            raise SharedMemoryError("video sequence must have at least one frame")
        stride = max(1, int(keyframe_stride))
        indices = list(range(0, n, stride))
        if (n - 1) not in indices:
            indices.append(n - 1)
        payload = {
            "frame_count": n,
            "keyframe_stride": stride,
            "keyframes": {str(i): frames[i] for i in indices},
        }
        return self.coarse_observe(
            source_uri, payload, source_revision=source_revision, revision=revision
        )
