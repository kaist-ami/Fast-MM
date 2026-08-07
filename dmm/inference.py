from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess
from typing import Iterator

import cv2
import numpy as np
import scipy.signal as signal
import torch
import torch.nn.functional as F
from tqdm import tqdm

from .config import MODEL_CONFIGS, model_args
from .models import module, module_fast


FILTER_MODES = ("dynamic", "static", "iir", "fir", "butter")
FREQUENCY_MODES = ("iir", "fir", "butter")


@dataclass(frozen=True)
class VideoInfo:
    fps: float
    width: int
    height: int
    frames: int


def inspect_video(path: Path) -> VideoInfo:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open input video: {path}")
    info = VideoInfo(
        fps=float(cap.get(cv2.CAP_PROP_FPS)),
        width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    )
    cap.release()
    if info.fps <= 0 or info.width <= 0 or info.height <= 0:
        raise ValueError(f"Invalid video metadata: {info}")
    return info


def validate_band(low: float | None, high: float | None, mode: str) -> tuple[float, float] | None:
    if mode not in FREQUENCY_MODES:
        if low is not None or high is not None:
            raise ValueError(f"--low/--high are only valid for {', '.join(FREQUENCY_MODES)}")
        return None
    if low is None or high is None:
        raise ValueError(f"{mode} requires both --low and --high")
    if not (0.0 < low < high < 0.5):
        raise ValueError("Frequency ratios must satisfy 0 < low < high < 0.5 (cycles/sample)")
    return low, high


def design_filter(mode: str, band: tuple[float, float], fir_taps: int,
                  iir_order: int = 2, iir_ripple: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    # scipy's fs=1.0 makes 0.5 exactly the Nyquist frequency.
    low, high = band
    if mode == "iir":
        return signal.cheby1(iir_order, iir_ripple, [low, high], btype="bandpass", fs=1.0)
    if mode == "butter":
        return signal.butter(iir_order, [low, high], btype="bandpass", fs=1.0)
    taps = max(3, int(fir_taps))
    if taps % 2 == 0:
        taps += 1
    return signal.firwin(taps, [low, high], pass_zero=False, fs=1.0), np.array([1.0])


def padding_for_size(height: int, width: int, multiple: int) -> tuple[int, int, int, int]:
    # 32 also keeps every reflect-padded convolution valid for tiny inputs.
    target_h = max(32, ((height + multiple - 1) // multiple) * multiple)
    target_w = max(32, ((width + multiple - 1) // multiple) * multiple)
    dh, dw = target_h - height, target_w - width
    return dw // 2, dw - dw // 2, dh // 2, dh - dh // 2


def mirror_pad(x: torch.Tensor, padding: tuple[int, int, int, int]) -> torch.Tensor:
    left, right, top, bottom = padding
    # Reflect padding requires each pad to be smaller than the current dimension.
    while left or right or top or bottom:
        step = (min(left, max(0, x.shape[-1] - 1)), min(right, max(0, x.shape[-1] - 1)),
                min(top, max(0, x.shape[-2] - 1)), min(bottom, max(0, x.shape[-2] - 1)))
        if not any(step):
            return F.pad(x, (left, right, top, bottom), mode="replicate")
        x = F.pad(x, step, mode="reflect")
        left, right, top, bottom = (left-step[0], right-step[1], top-step[2], bottom-step[3])
    return x


class TemporalFilter:
    def __init__(self, b: np.ndarray, a: np.ndarray):
        self.b = [float(v) for v in b]
        self.a = [float(v) for v in a]
        self.x: deque[torch.Tensor] = deque(maxlen=len(self.b))
        self.y: deque[torch.Tensor] = deque(maxlen=max(0, len(self.a) - 1))

    def __call__(self, value: torch.Tensor) -> torch.Tensor:
        self.x.appendleft(value)
        while len(self.x) < len(self.b):
            self.x.append(value)
        out = sum(coef * item for coef, item in zip(self.b, self.x))
        for i, prior in enumerate(self.y, start=1):
            out = out - self.a[i] * prior
        out = out / self.a[0]
        if self.y.maxlen:
            self.y.appendleft(out)
        return out


class Magnifier:
    def __init__(self, model_name: str, checkpoint: Path, device: str = "auto"):
        args = model_args(model_name)
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        self.device = torch.device(device)
        cls = module.magnet if model_name == "dmm" else module_fast.magnet
        self.model = cls(args).to(self.device).eval()
        try:
            payload = torch.load(checkpoint, map_location=self.device, weights_only=True)
        except TypeError:
            payload = torch.load(checkpoint, map_location=self.device)
        state = payload.get("model_state_dict", payload)
        clean = OrderedDict((k.removeprefix("module."), v) for k, v in state.items())
        result = self.model.load_state_dict(clean, strict=False)
        if result.missing_keys or result.unexpected_keys:
            raise RuntimeError(f"Checkpoint/model mismatch; missing={result.missing_keys}, unexpected={result.unexpected_keys}")
        self.multiple = 8 if model_name == "fast-dmm" else 4

    def run(self, input_path: Path, output_path: Path, mode: str, alpha: float,
            band: tuple[float, float] | None, fir_taps: int, output_fps: float | None = None,
            iir_order: int = 2, iir_ripple: float = 0.5) -> VideoInfo:
        info = inspect_video(input_path)
        padding = padding_for_size(info.height, info.width, self.multiple)
        b_a = design_filter(mode, band, fir_taps, iir_order, iir_ripple) if band else None
        temporal = TemporalFilter(*b_a) if b_a and mode != "fir" else None
        cap = cv2.VideoCapture(str(input_path))
        fps = output_fps or info.fps
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if not shutil.which("ffmpeg"):
            cap.release()
            raise RuntimeError("ffmpeg is required to encode MP4 output")
        command = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                   "-s:v", f"{info.width}x{info.height}", "-r", f"{fps:.9g}", "-i", "-",
                   "-an", "-c:v", "libx264rgb", "-crf", "18", "-preset", "medium", str(output_path)]
        encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
        amp = torch.tensor([alpha], device=self.device)
        first_shape = previous_shape = None
        count = 0
        try:
            with torch.inference_mode():
                progress = tqdm(total=info.frames or None, desc=input_path.name, unit="frame")

                def encode(frame: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    image = torch.from_numpy(rgb.copy()).permute(2, 0, 1).unsqueeze(0).float().to(self.device)
                    image = mirror_pad(image / 127.5 - 1.0, padding)
                    texture, shape = self.model.encoder(image)
                    return image, texture, shape

                def render(record: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
                           filtered: torch.Tensor | None = None) -> None:
                    nonlocal first_shape, previous_shape, count
                    image, texture, shape = record
                    if first_shape is None:
                        first_shape = previous_shape = shape
                        result = image
                    else:
                        if mode == "dynamic":
                            out_shape = self.model.res_manipulator(previous_shape, shape, amp)
                        elif mode == "static":
                            out_shape = self.model.res_manipulator(first_shape, shape, amp)
                        else:
                            if filtered is None:
                                filtered = temporal(shape)
                            out_shape = self.model.res_manipulator(torch.zeros_like(filtered), filtered, amp)
                            out_shape = out_shape + shape - filtered
                        result = self.model.decoder(texture, out_shape)
                        previous_shape = shape
                    left, _, top, _ = padding
                    result = result[..., top:top+info.height, left:left+info.width]
                    result = ((result.clamp(-1, 1) + 1) * 127.5).byte()[0].permute(1, 2, 0).cpu().numpy()
                    encoder.stdin.write(cv2.cvtColor(result, cv2.COLOR_RGB2BGR).tobytes())
                    count += 1
                    progress.update(1)

                fir_buffer: deque[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = deque()
                fir_coefficients = b_a[0] if mode == "fir" else None
                fir_half = len(fir_coefficients) // 2 if mode == "fir" else 0
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    record = encode(frame)
                    if mode == "fir":
                        if not fir_buffer:
                            fir_buffer.extend([record] * fir_half)
                        fir_buffer.append(record)
                        if len(fir_buffer) == len(fir_coefficients):
                            filtered = sum(float(coef) * item[2]
                                           for coef, item in zip(fir_coefficients, fir_buffer))
                            render(fir_buffer[fir_half], filtered)
                            fir_buffer.popleft()
                    else:
                        render(record)
                if mode == "fir" and fir_buffer:
                    last = fir_buffer[-1]
                    for _ in range(fir_half):
                        fir_buffer.append(last)
                        if len(fir_buffer) == len(fir_coefficients):
                            filtered = sum(float(coef) * item[2]
                                           for coef, item in zip(fir_coefficients, fir_buffer))
                            render(fir_buffer[fir_half], filtered)
                            fir_buffer.popleft()
                progress.close()
        finally:
            cap.release()
            if encoder.stdin:
                encoder.stdin.close()
            status = encoder.wait()
        if status:
            output_path.unlink(missing_ok=True)
            raise RuntimeError(f"ffmpeg failed with exit status {status}")
        if count == 0:
            output_path.unlink(missing_ok=True)
            raise ValueError(f"Input contains no readable frames: {input_path}")
        return VideoInfo(fps=fps, width=info.width, height=info.height, frames=count)
