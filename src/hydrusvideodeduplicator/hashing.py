from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Annotated

    from .typing_utils import ValueRange

from .vpdqpy.vpdqpy import Vpdq, VpdqHash


def compute_phash(video: Path | str | bytes, num_threads: int = 0, gpu_decode: bool = False) -> VpdqHash:
    """
    Calculate the perceptual hash of a video.

    Returns the perceptual hash of the video.
    """
    phash = Vpdq.computeHash(video, num_threads, gpu_decode)
    return phash


# --gpu-decode auto: H.264 at about 1440p and above goes to the GPU. Measured by pixel count so portrait videos
# (e.g. 2160x3840) count the same as landscape ones. 90% of 2560x1440 leaves room for slightly cropped videos while
# 1080p (about 2.1 million pixels) stays well below.
GPU_DECODE_MIN_H264_PIXELS = 2560 * 1440 * 9 // 10
# Tiny HEVC videos (below about 640x360) hash faster on the CPU: setting up the GPU decoder costs more than it saves.
GPU_DECODE_MIN_HEVC_PIXELS = 640 * 360 * 9 // 10
# Profiler grouping and starting rules: 8-bit 4:2:0 is the usual case, and the fallback if the header doesn't say.
DEFAULT_FORMAT_GROUP = "8b420"


def format_group(pix_fmt: str | None) -> str:
    """Compact pixel-format group, e.g. '10b422'. Missing or unknown names map to '8b420'."""
    name = (pix_fmt or "").strip().lower()
    if not name:
        return DEFAULT_FORMAT_GROUP
    for depth in ("8", "10", "12"):
        for chroma in ("420", "422", "444"):
            if name == f"{depth}b{chroma}":
                return name
    chroma = None
    for token, group in (
        ("444", "444"),
        ("422", "422"),
        ("420", "420"),
        ("nv24", "444"),
        ("nv16", "422"),
        ("nv12", "420"),
        ("nv21", "420"),
        ("p010", "420"),
        ("p012", "420"),
        ("p016", "420"),
        ("p210", "422"),
        ("p212", "422"),
        ("p216", "422"),
        ("p410", "444"),
        ("gbr", "444"),
        ("rgb", "444"),
        ("bgr", "444"),
    ):
        if token in name:
            chroma = group
            break
    if chroma is None:
        return DEFAULT_FORMAT_GROUP
    # 16-bit is rare; group it with 12-bit (both are high bit depth).
    if any(token in name for token in ("16le", "16be", "p16", "p016", "p216")):
        depth = 12
    elif any(token in name for token in ("12le", "12be", "p12", "p012", "p212")):
        depth = 12
    elif any(token in name for token in ("10le", "10be", "p10", "p010", "p210", "p410")):
        depth = 10
    else:
        depth = 8
    return f"{depth}b{chroma}"


def prefers_gpu_decode(
    codec: str | None, width: int | None, height: int | None, pix_fmt: str | None = None
) -> bool:
    """
    --gpu-decode auto: True if a video with this codec and resolution is usually hashed faster with GPU decoding.

    Fixed rules from benchmarks on real files (RTX 5070 Ti, 12 and 4 CPU cores): HEVC at about 640x360 and above, and
    H.264 at about 1440p and above. Everything else (smaller HEVC, H.264 at 1080p and below, VP8, VP9, MPEG-4, AV1,
    unknown) is usually as fast or faster on the CPU. Those rules are for 8-bit 4:2:0. Other chroma (4:2:2, 4:4:4) and
    H.264 above 8-bit (Hi10P) aren't decoded by NVDEC on most cards before RTX 50, so they start on the CPU. Auto mode
    can still learn otherwise from timings. A missing pixel format is treated as 8-bit 4:2:0. Hashes are identical for
    the codecs tested (H.264, HEVC, VP8, VP9). MPEG-4 and WMV3 can differ by a few bits but still score as a full
    match, so this only affects speed.
    """
    group = format_group(pix_fmt)
    depth, _, chroma = group.partition("b")
    if chroma != "420":
        return False
    codec = (codec or "").lower()
    if codec == "h264" and depth != "8":
        return False
    pixels = max(width or 0, 0) * max(height or 0, 0)
    if codec in ("hevc", "h265"):
        return pixels >= GPU_DECODE_MIN_HEVC_PIXELS
    if codec == "h264":
        return pixels >= GPU_DECODE_MIN_H264_PIXELS
    return False


def video_prefers_gpu_decode(video: bytes) -> bool:
    """prefers_gpu_decode() for a video file's bytes. Reads only the container header; False if it can't."""
    info = Vpdq.probe_video_stream(video)
    if info is None:
        return False
    return prefers_gpu_decode(*info)


def probe_video_details(video: bytes) -> tuple[str, int, int, float | None, str | None] | None:
    """(codec, width, height, duration in seconds or None, pixel format or None) from a video file's header, or None if
    it can't be read."""
    return Vpdq.probe_video_details(video)


def last_decode_used_gpu() -> bool | None:
    """Whether the last compute_phash() on this thread really decoded on the GPU (None if unknown)."""
    return Vpdq.last_decode_used_gpu()


def encode_phash_to_str(phash: VpdqHash) -> str:
    """
    Encode the perceptual hash of a video into a string.

    Returns the perceptual hash encoded as a string.
    """
    encoded_phash = str(phash)
    return encoded_phash


def decode_phash_from_str(phash_str: str) -> VpdqHash:
    """
    Encode the perceptual hash of a video into a string.

    Returns the perceptual hash encoded as a string.
    """
    return VpdqHash.from_string(phash_str)


def get_phash_similarity(
    hash_a: VpdqHash,
    hash_b: VpdqHash,
) -> Annotated[float, ValueRange(0.0, 100.0)]:
    """
    Check if video is similar by comparing their list of features
    Threshold is minimum similarity to be considered similar
    """
    similarity = Vpdq.match_hash(query_features=hash_a, target_features=hash_b)
    assert similarity >= 0.0 and similarity <= 100.0
    return similarity
