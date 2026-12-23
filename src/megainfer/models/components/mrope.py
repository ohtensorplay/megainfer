# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Unified Multimodal Rotary Position (M-RoPE) builders for Image, Video, and Omni Audio."""

from __future__ import annotations

import itertools
import math

import tensorplay


class MRoPEPositionError(ValueError):
    """Raised when media token groups and vision grids do not describe one prompt."""


class OmniMRoPEPositionError(MRoPEPositionError):
    """Raised when Omni media tokens and temporal grids disagree."""


def vision_position_ids(
    start_position: int,
    grid_thw: tensorplay.Tensor,
    *,
    spatial_merge_size: int,
    device: tensorplay.device | str,
    temporal_positions: tensorplay.Tensor | None = None,
) -> tensorplay.Tensor:
    """Build one merged vision item's temporal/height/width positions."""

    if grid_thw.shape != (3,):
        raise ValueError("one vision grid must have shape [3]")
    temporal = int(grid_thw[0].item())
    height = int(grid_thw[1].item())
    width = int(grid_thw[2].item())
    if min(temporal, height, width, spatial_merge_size) <= 0:
        raise ValueError("vision grid dimensions must be positive")
    if height % spatial_merge_size or width % spatial_merge_size:
        raise ValueError("vision grid is not merge aligned")
    if temporal_positions is None:
        temporal_ids = tensorplay.arange(
            temporal,
            dtype=tensorplay.long,
            device=device,
        )
    else:
        if (
            temporal_positions.shape != (temporal,)
            or temporal_positions.dtype not in {tensorplay.int32, tensorplay.int64}
        ):
            raise ValueError(
                "temporal positions must be one integer value per grid"
            )
        temporal_ids = temporal_positions.to(device=device, dtype=tensorplay.long)
    llm_height = height // spatial_merge_size
    llm_width = width // spatial_merge_size
    width_ids = tensorplay.arange(llm_width, device=device) + start_position
    height_ids = tensorplay.arange(llm_height, device=device) + start_position
    width_ids = width_ids.repeat(llm_height * temporal)
    height_ids = height_ids.repeat_interleave(llm_width).repeat(temporal)
    temporal_ids = (
        temporal_ids.repeat_interleave(llm_height * llm_width)
        + start_position
    )
    return tensorplay.stack((temporal_ids, height_ids, width_ids), dim=0)


def _validate_grids(
    grid_thw: tensorplay.Tensor,
    *,
    name: str,
    error_cls: type[ValueError],
) -> None:
    if (
        grid_thw.ndim != 2
        or grid_thw.shape[1] != 3
        or grid_thw.dtype not in {tensorplay.int32, tensorplay.int64}
        or bool((grid_thw <= 0).any().item())
    ):
        raise error_cls(f"{name} must be positive integer [N, 3]")


def _assert_exhausted(iterator: object, *, name: str) -> None:
    try:
        next(iterator)  # type: ignore[arg-type]
    except StopIteration:
        return
    raise OmniMRoPEPositionError(f"{name} grid has no matching media token group")


def build_mrope_positions(
    token_type_ids: tensorplay.Tensor,
    image_grid_thw: tensorplay.Tensor,
    *,
    video_grid_thw: tensorplay.Tensor | None = None,
    spatial_merge_size: int,
) -> tuple[tensorplay.Tensor, int]:
    """Build 3D M-RoPE text/image/video positions and the decode delta."""

    if token_type_ids.ndim != 1:
        raise MRoPEPositionError("token_type_ids must be one-dimensional")
    if token_type_ids.dtype not in {tensorplay.int32, tensorplay.int64}:
        raise MRoPEPositionError("token_type_ids must be integer")
    _validate_grids(image_grid_thw, name="image_grid_thw", error_cls=MRoPEPositionError)
    if video_grid_thw is None:
        video_grid_thw = tensorplay.empty(
            (0, 3),
            dtype=tensorplay.long,
            device=token_type_ids.device,
        )
    _validate_grids(video_grid_thw, name="video_grid_thw", error_cls=MRoPEPositionError)
    if spatial_merge_size <= 0:
        raise MRoPEPositionError("spatial merge size must be positive")
    type_values = tuple(int(value) for value in token_type_ids.tolist())
    if any(value not in {0, 1, 2} for value in type_values):
        raise MRoPEPositionError("unknown multimodal token type")

    expanded_video_grids = tensorplay.repeat_interleave(
        video_grid_thw,
        video_grid_thw[:, 0],
        dim=0,
    )
    if expanded_video_grids.numel():
        expanded_video_grids = expanded_video_grids.clone()
        expanded_video_grids[:, 0] = 1
    grids = {
        1: iter(image_grid_thw),
        2: iter(expanded_video_grids),
    }
    current_position = 0
    media_counts = {1: 0, 2: 0}
    sections: list[tensorplay.Tensor] = []
    for modality, grouped in itertools.groupby(
        enumerate(type_values),
        key=lambda item: item[1],
    ):
        rows = tuple(grouped)
        length = len(rows)
        if modality == 0:
            positions = tensorplay.arange(
                length,
                dtype=tensorplay.long,
                device=token_type_ids.device,
            )
            sections.append(positions.unsqueeze(0).expand(3, -1) + current_position)
            current_position += length
            continue
        try:
            grid = next(grids[modality])
        except StopIteration as exc:
            raise MRoPEPositionError(
                "media token group has no matching vision grid"
            ) from exc
        vision = vision_position_ids(
            current_position,
            grid,
            spatial_merge_size=spatial_merge_size,
            device=token_type_ids.device,
        )
        if vision.shape[1] != length:
            raise MRoPEPositionError(
                "media token count differs from its merged vision grid"
            )
        sections.append(vision)
        current_position += (
            max(int(grid[1].item()), int(grid[2].item())) // spatial_merge_size
        )
        media_counts[modality] += 1

    for grid_iterator in grids.values():
        try:
            next(grid_iterator)
        except StopIteration:
            pass
        else:
            raise MRoPEPositionError("vision grid has no matching media token group")
    if media_counts[1] != image_grid_thw.shape[0]:
        raise MRoPEPositionError("image count differs from vision grids")
    if media_counts[2] != expanded_video_grids.shape[0]:
        raise MRoPEPositionError("video frame count differs from vision grids")
    positions = tensorplay.cat(sections, dim=1)
    delta = int(positions.max().item()) + 1 - token_type_ids.numel()
    return positions, delta


def build_omni_mrope_positions(
    token_type_ids: tensorplay.Tensor,
    image_grid_thw: tensorplay.Tensor,
    *,
    video_grid_thw: tensorplay.Tensor | None = None,
    video_seconds_per_grid: tuple[tuple[float, ...], ...] = (),
    audio_feature_counts: tuple[int, ...] = (),
    spatial_merge_size: int,
    position_ids_per_second: int,
) -> tuple[tensorplay.Tensor, int]:
    """Build Omni text/image/video/audio 3D M-RoPE position IDs."""

    if token_type_ids.ndim != 1 or token_type_ids.dtype not in {
        tensorplay.int32,
        tensorplay.int64,
    }:
        raise OmniMRoPEPositionError("token_type_ids must be one-dimensional integers")
    _validate_grids(
        image_grid_thw, name="image_grid_thw", error_cls=OmniMRoPEPositionError
    )
    if video_grid_thw is None:
        video_grid_thw = tensorplay.empty(
            (0, 3),
            dtype=tensorplay.long,
            device=token_type_ids.device,
        )
    _validate_grids(
        video_grid_thw, name="video_grid_thw", error_cls=OmniMRoPEPositionError
    )
    if spatial_merge_size <= 0 or position_ids_per_second <= 0:
        raise OmniMRoPEPositionError("Omni position scales must be positive")
    if len(video_seconds_per_grid) != video_grid_thw.shape[0]:
        raise OmniMRoPEPositionError("video temporal intervals differ from video grids")
    intervals: list[tensorplay.Tensor] = []
    for grid, values in zip(video_grid_thw, video_seconds_per_grid):
        temporal = int(grid[0].item())
        if len(values) != temporal or any(
            not math.isfinite(value) or value <= 0 for value in values
        ):
            raise OmniMRoPEPositionError("video temporal intervals are invalid")
        intervals.append(
            tensorplay.tensor(
                values,
                dtype=tensorplay.float32,
                device=token_type_ids.device,
            )
        )
    type_values = tuple(int(value) for value in token_type_ids.tolist())
    if any(value not in {0, 1, 2, 3} for value in type_values):
        raise OmniMRoPEPositionError("unknown Omni multimodal token type")

    image_grids = iter(image_grid_thw)
    video_grids = iter(zip(video_grid_thw, intervals))
    audio_counts = iter(audio_feature_counts)
    media_counts = {1: 0, 2: 0, 3: 0}
    current_position = 0
    sections: list[tensorplay.Tensor] = []
    for modality, grouped in itertools.groupby(type_values, key=lambda value: value):
        length = sum(1 for _ in grouped)
        if modality == 0:
            positions = tensorplay.arange(
                length,
                dtype=tensorplay.long,
                device=token_type_ids.device,
            )
            section = positions.unsqueeze(0).expand(3, -1) + current_position
        elif modality == 1:
            try:
                grid = next(image_grids)
            except StopIteration as exc:
                raise OmniMRoPEPositionError(
                    "image token group has no matching vision grid"
                ) from exc
            temporal_positions = (
                tensorplay.arange(
                    int(grid[0].item()),
                    dtype=tensorplay.long,
                    device=token_type_ids.device,
                )
                * position_ids_per_second
            )
            section = vision_position_ids(
                current_position,
                grid,
                spatial_merge_size=spatial_merge_size,
                device=token_type_ids.device,
                temporal_positions=temporal_positions,
            )
            media_counts[1] += 1
        elif modality == 2:
            try:
                grid, seconds_per_grid = next(video_grids)
            except StopIteration as exc:
                raise OmniMRoPEPositionError(
                    "video token group has no matching temporal grid"
                ) from exc
            elapsed = tensorplay.cat(
                (
                    tensorplay.zeros(
                        1,
                        dtype=tensorplay.float32,
                        device=token_type_ids.device,
                    ),
                    tensorplay.cumsum(seconds_per_grid[:-1], dim=0),
                )
            )
            temporal_positions = (elapsed * position_ids_per_second).long()
            section = vision_position_ids(
                current_position,
                grid,
                spatial_merge_size=spatial_merge_size,
                device=token_type_ids.device,
                temporal_positions=temporal_positions,
            )
            media_counts[2] += 1
        else:
            try:
                expected = int(next(audio_counts))
            except StopIteration as exc:
                raise OmniMRoPEPositionError(
                    "audio token group has no matching feature count"
                ) from exc
            if expected <= 0 or expected != length:
                raise OmniMRoPEPositionError(
                    "audio token count differs from encoded features"
                )
            positions = tensorplay.arange(
                length,
                dtype=tensorplay.long,
                device=token_type_ids.device,
            )
            section = positions.unsqueeze(0).expand(3, -1) + current_position
            media_counts[3] += 1
        if section.shape[1] != length:
            raise OmniMRoPEPositionError(
                "media token count differs from its merged vision grid"
            )
        sections.append(section)
        current_position = int(section.max().item()) + 1

    _assert_exhausted(image_grids, name="image")
    _assert_exhausted(video_grids, name="video")
    _assert_exhausted(audio_counts, name="audio")
    if media_counts[1] != image_grid_thw.shape[0]:
        raise OmniMRoPEPositionError("image count differs from vision grids")
    if media_counts[2] != video_grid_thw.shape[0]:
        raise OmniMRoPEPositionError("video count differs from temporal grids")
    if media_counts[3] != len(audio_feature_counts):
        raise OmniMRoPEPositionError("audio count differs from feature metadata")
    positions = tensorplay.cat(sections, dim=1)
    delta = int(positions.max().item()) + 1 - token_type_ids.numel()
    return positions, delta


__all__ = [
    "MRoPEPositionError",
    "OmniMRoPEPositionError",
    "build_mrope_positions",
    "build_omni_mrope_positions",
    "vision_position_ids",
]
