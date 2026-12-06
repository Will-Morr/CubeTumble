"""Clip ingest: decode a phone video to working-resolution frames with true (variable-rate) timestamps."""

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Clip:
    path: Path
    frames: np.ndarray  # (n, h, w, 3) uint8 BGR at working scale
    t: np.ndarray  # (n,) s, presentation timestamps (phones record variable frame rate)
    scale: float  # working / source pixels
    source_size: tuple[int, int]  # (w, h)
    info: dict = field(default_factory=dict)

    @property
    def fps(self):
        return 1 / np.median(np.diff(self.t))


def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,codec_name,avg_frame_rate,nb_frames:stream_side_data=rotation:"
                          "stream_tags=rotate", "-of", "json", str(path)], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)["streams"][0]


def timestamps(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "frame=pts_time",
                          "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True)
    vals = [line.split(",")[0].strip() for line in out.stdout.splitlines()]  # some files add empty fields
    return np.array([float(v) for v in vals if v and v != "N/A"])


def load(path, width=1920, mirror=False):
    """Decode every frame, scaled to `width` px wide, as BGR (mirrored left-right with mirror=True, so the
    cube always runs toward +x). Rotation metadata is applied by ffmpeg. Holds the whole clip in memory:
    use on short cut runs only (~6 MB per 1920 px frame)."""
    path = Path(path)
    info = probe(path)
    w0, h0 = int(info["width"]), int(info["height"])
    t = timestamps(path)
    scale = width / w0
    h = int(round(h0 * scale / 2) * 2)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vsync", "0", "-vf", f"scale={width}:{h}" + (",hflip" if mirror else ""),
                          "-pix_fmt", "bgr24", "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
    frames = np.frombuffer(raw, np.uint8)
    n = frames.size // (width * h * 3)
    if frames.size != n * width * h * 3:  # rotated stream: ffmpeg swapped width and height
        width, h = h, width
        n = frames.size // (width * h * 3)
    frames = frames[: n * width * h * 3].reshape(n, h, width, 3)
    if len(t) != n:
        t = t[:n] if len(t) > n else np.arange(n) / 30.0
    return Clip(path, frames, t - t[0], scale, (w0, h0), info)
