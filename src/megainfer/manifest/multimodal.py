# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Day-0 multimodal processors bridging raw Image/Video/Audio inputs into Engine pipelines."""

from __future__ import annotations

import hashlib
import io
import json
import math
import wave
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from PIL import Image, UnidentifiedImageError
import tensorplay as tp

from megainfer.contracts.multimodal import AudioTowerGeometry, VisionTowerGeometry
from megainfer.contracts.multimodal_modules import (
    UniversalAudioTower,
    UniversalVisionTower,
    load_multimodal_safetensors,
)
from megainfer.contracts.request import AudioInput, ImageInput, VideoInput


class UniversalMediaError(ValueError):
    """Raised when a Day-0 image, video, or audio input cannot be decoded."""


def _digest(payload: dict[str, object]) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


@dataclass(frozen=True, slots=True)
class PreparedUniversalImages:
    pixel_values: tp.Tensor
    grid_thw: tp.Tensor
    feature_counts: tuple[int, ...]
    content_digests: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class PreparedUniversalVideos:
    pixel_values: tp.Tensor
    grid_thw: tp.Tensor
    feature_counts: tuple[int, ...]
    frame_feature_counts: tuple[tuple[int, ...], ...]
    timestamps: tuple[tuple[float, ...], ...]
    seconds_per_grid: tuple[tuple[float, ...], ...]


@dataclass(frozen=True, slots=True)
class PreparedUniversalAudios:
    input_features: tp.Tensor
    feature_lengths: tuple[int, ...]
    output_lengths: tuple[int, ...]


def _image_to_patches(image: Image.Image, config: VisionTowerGeometry) -> tp.Tensor:
    size = config.image_size
    patch = config.patch_size
    grid = size // patch
    t_patch = max(1, config.temporal_patch_size)
    resized = image.convert("RGB").resize((size, size), resample=Image.Resampling.BICUBIC)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    mean = np.asarray(config.image_mean, dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(config.image_std, dtype=np.float32).reshape(1, 1, 3)
    arr = (arr - mean) / std
    # [H, W, 3] -> [3, H, W] -> [grid_h*grid_w, 3 * t_patch * P * P]
    chw = np.transpose(arr, (2, 0, 1))
    if t_patch > 1:
        cthw = np.repeat(chw[:, None, :, :], t_patch, axis=1)
        patches = cthw.reshape(3, t_patch, grid, patch, grid, patch).transpose(
            2, 4, 0, 1, 3, 5
        )
        patches = np.ascontiguousarray(
            patches.reshape(grid * grid, 3 * t_patch * patch * patch)
        )
    else:
        patches = chw.reshape(3, grid, patch, grid, patch).transpose(1, 3, 0, 2, 4)
        patches = np.ascontiguousarray(patches.reshape(grid * grid, 3 * patch * patch))
    return tp.from_numpy(patches)


class UniversalImageProcessor:
    """``VisionPipeline``-compatible Day-0 image processor for any ViT checkpoint."""

    max_encoded_bytes = 32 * 1024**2
    max_images = 16

    def __init__(self, config: VisionTowerGeometry) -> None:
        self.config = config
        self.digest = _digest(
            {
                "abi": "megainfer.universal.image_processor.v1",
                "image_size": config.image_size,
                "patch_size": config.patch_size,
                "spatial_merge_size": config.spatial_merge_size,
                "image_mean": list(config.image_mean),
                "image_std": list(config.image_std),
            }
        )

    def prepare(self, images: tuple[ImageInput, ...]) -> PreparedUniversalImages:
        if not images or len(images) > self.max_images:
            raise UniversalMediaError(
                f"image count must be in [1, {self.max_images}]"
            )
        cfg = self.config
        grid = cfg.grid_size
        out_tokens = cfg.num_output_tokens
        patch_chunks: list[tp.Tensor] = []
        grids: list[tuple[int, int, int]] = []
        counts: list[int] = []
        for item in images:
            if len(item.payload) > self.max_encoded_bytes:
                raise UniversalMediaError("encoded image exceeds byte limit")
            try:
                with Image.open(io.BytesIO(item.payload)) as src:
                    src.load()
                    patch_chunks.append(_image_to_patches(src, cfg))
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                raise UniversalMediaError(f"cannot decode image payload: {exc}") from exc
            grids.append((1, grid, grid))
            counts.append(out_tokens)
        return PreparedUniversalImages(
            pixel_values=tp.cat(patch_chunks, dim=0),
            grid_thw=tp.tensor(grids, dtype=tp.int64),
            feature_counts=tuple(counts),
            content_digests=tuple(item.content_digest for item in images),
        )


class UniversalVideoProcessor:
    """``VisionPipeline``-compatible Day-0 multi-frame video processor (GIF/WebP/TIFF)."""

    max_encoded_bytes = 64 * 1024**2

    def __init__(self, config: VisionTowerGeometry) -> None:
        self.config = config
        self._base_digest = _digest(
            {
                "abi": "megainfer.universal.video_processor.v1",
                "image_size": config.image_size,
                "patch_size": config.patch_size,
                "spatial_merge_size": config.spatial_merge_size,
            }
        )

    def cache_digest(self, video: VideoInput) -> str:
        return _digest(
            {
                "base": self._base_digest,
                "target_fps": video.sampling.target_fps,
                "num_frames": video.sampling.num_frames,
            }
        )

    def prepare(self, videos: tuple[VideoInput, ...]) -> PreparedUniversalVideos:
        cfg = self.config
        grid = cfg.grid_size
        per_frame_tokens = cfg.num_output_tokens
        patch_chunks: list[tp.Tensor] = []
        grids: list[tuple[int, int, int]] = []
        counts: list[int] = []
        frame_counts: list[tuple[int, ...]] = []
        timestamps: list[tuple[float, ...]] = []
        spg: list[tuple[float, ...]] = []

        for item in videos:
            if len(item.payload) > self.max_encoded_bytes:
                raise UniversalMediaError("encoded video exceeds byte limit")
            frames: list[Image.Image] = []
            try:
                with Image.open(io.BytesIO(item.payload)) as src:
                    n_frames = getattr(src, "n_frames", 1)
                    max_f = item.sampling.num_frames or 32
                    limit = max(1, min(n_frames, int(max_f)))
                    for idx in range(limit):
                        src.seek(idx)
                        frames.append(src.convert("RGB").copy())
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                raise UniversalMediaError(f"cannot decode video payload: {exc}") from exc
            for frame in frames:
                patch_chunks.append(_image_to_patches(frame, cfg))
            nf = len(frames)
            grids.append((nf, grid, grid))
            counts.append(nf * per_frame_tokens)
            frame_counts.append(tuple(per_frame_tokens for _ in range(nf)))
            fps = max(0.1, float(item.sampling.target_fps))
            timestamps.append(tuple(idx / fps for idx in range(nf)))
            spg.append(tuple(1.0 / fps for _ in range(nf)))

        return PreparedUniversalVideos(
            pixel_values=tp.cat(patch_chunks, dim=0),
            grid_thw=tp.tensor(grids, dtype=tp.int64),
            feature_counts=tuple(counts),
            frame_feature_counts=tuple(frame_counts),
            timestamps=tuple(timestamps),
            seconds_per_grid=tuple(spg),
        )


def _mel_filterbank(
    n_fft: int,
    n_mels: int,
    sample_rate: int,
) -> np.ndarray:
    """Slaney-style triangular mel filterbank ``[n_mels, n_fft // 2 + 1]``."""

    def _hz_to_mel(hz: float) -> float:
        return 2595.0 * math.log10(1.0 + hz / 700.0)

    def _mel_to_hz(mel: float) -> float:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    n_freqs = n_fft // 2 + 1
    freqs = np.linspace(0.0, sample_rate / 2.0, n_freqs, dtype=np.float32)
    mels = np.linspace(
        _hz_to_mel(0.0), _hz_to_mel(sample_rate / 2.0), n_mels + 2, dtype=np.float32
    )
    hz_pts = np.array([_mel_to_hz(float(m)) for m in mels], dtype=np.float32)
    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(n_mels):
        left, center, right = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        up = (freqs - left) / max(1e-6, center - left)
        down = (right - freqs) / max(1e-6, right - center)
        fb[m] = np.maximum(0.0, np.minimum(up, down))
    return fb


def _decode_wav_pcm(payload: bytes, target_sr: int) -> np.ndarray:
    try:
        with wave.open(io.BytesIO(payload), "rb") as wf:
            n_ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
    except (wave.Error, EOFError, OSError) as exc:
        raise UniversalMediaError(f"cannot decode WAV audio payload: {exc}") from exc
    if sw == 2:
        pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 1:
        pcm = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sw == 4:
        pcm = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise UniversalMediaError(f"unsupported WAV sample width {sw}")
    if n_ch > 1:
        pcm = pcm.reshape(-1, n_ch).mean(axis=1)
    if sr != target_sr and pcm.size > 1:
        new_len = max(1, int(round(pcm.size * target_sr / sr)))
        old_x = np.linspace(0.0, 1.0, pcm.size, dtype=np.float32)
        new_x = np.linspace(0.0, 1.0, new_len, dtype=np.float32)
        pcm = np.interp(new_x, old_x, pcm).astype(np.float32)
    return pcm


class UniversalAudioProcessor:
    """``AudioPipeline``-compatible Day-0 WAV -> log-mel processor."""

    max_encoded_bytes = 64 * 1024**2

    def __init__(self, config: AudioTowerGeometry) -> None:
        self.config = config
        self._window = np.hanning(config.n_fft).astype(np.float32)
        self._mel_fb = _mel_filterbank(config.n_fft, config.num_mel_bins, config.sampling_rate)
        self.digest = _digest(
            {
                "abi": "megainfer.universal.audio_processor.v1",
                "sampling_rate": config.sampling_rate,
                "n_fft": config.n_fft,
                "hop_length": config.hop_length,
                "num_mel_bins": config.num_mel_bins,
                "conv_stride": config.conv_stride,
            }
        )

    def _wav_to_log_mel(self, payload: bytes) -> np.ndarray:
        cfg = self.config
        pcm = _decode_wav_pcm(payload, cfg.sampling_rate)
        n_fft = cfg.n_fft
        hop = cfg.hop_length
        if pcm.size < n_fft:
            pcm = np.pad(pcm, (0, n_fft - pcm.size))
        n_frames = 1 + (pcm.size - n_fft) // hop
        max_frames = cfg.max_source_positions * max(1, cfg.conv_stride)
        n_frames = min(n_frames, max_frames)
        strides = (pcm.strides[0] * hop, pcm.strides[0])
        frames = np.lib.stride_tricks.as_strided(
            pcm, shape=(n_frames, n_fft), strides=strides
        )
        spec = np.fft.rfft(frames * self._window[None, :], axis=-1)
        power = (spec.real**2 + spec.imag**2).astype(np.float32)
        mel = self._mel_fb @ power.T  # [n_mels, n_frames]
        return np.log(np.maximum(mel, 1e-6)).astype(np.float32)

    def prepare(self, audios: Sequence[AudioInput]) -> PreparedUniversalAudios:
        if not audios:
            raise UniversalMediaError("audio batch is empty")
        mels: list[np.ndarray] = []
        lengths: list[int] = []
        out_lengths: list[int] = []
        for item in audios:
            if len(item.payload) > self.max_encoded_bytes:
                raise UniversalMediaError("encoded audio exceeds byte limit")
            mel = self._wav_to_log_mel(item.payload)
            mels.append(mel)
            lengths.append(int(mel.shape[1]))
            out_lengths.append(self.config.output_length(int(mel.shape[1])))
        max_t = max(lengths)
        n_mels = self.config.num_mel_bins
        batch = np.zeros((len(mels), n_mels, max_t), dtype=np.float32)
        for idx, mel in enumerate(mels):
            batch[idx, :, : mel.shape[1]] = mel
        return PreparedUniversalAudios(
            input_features=tp.from_numpy(batch),
            feature_lengths=tuple(lengths),
            output_lengths=tuple(out_lengths),
        )


__all__ = [
    "PreparedUniversalAudios",
    "PreparedUniversalImages",
    "PreparedUniversalVideos",
    "UniversalAudioProcessor",
    "UniversalAudioTower",
    "UniversalImageProcessor",
    "UniversalMediaError",
    "UniversalVideoProcessor",
    "UniversalVisionTower",
    "load_multimodal_safetensors",
]
