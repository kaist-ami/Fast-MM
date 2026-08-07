from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from .config import MODEL_CONFIGS
from .inference import FILTER_MODES, Magnifier, inspect_video, validate_band


VIDEO_EXTENSIONS = {".avi", ".mp4", ".mov", ".mkv", ".m4v"}


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="DMM / FAST-DMM video motion magnification")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="one input video")
    source.add_argument("--input-dir", type=Path, help="process every supported video in a directory")
    p.add_argument("--output-dir", type=Path, required=True, help="root output directory")
    p.add_argument("--model", choices=MODEL_CONFIGS, required=True, help="dmm (Oh et al.) or fast-dmm (Ha et al.)")
    p.add_argument("--checkpoint", type=Path, help="override the bundled checkpoint")
    p.add_argument("--filter", choices=FILTER_MODES, required=True)
    p.add_argument("--low", type=float, help="lower cutoff in cycles/sample (0..0.5)")
    p.add_argument("--high", type=float, help="upper cutoff in cycles/sample (0..0.5)")
    p.add_argument("--alpha", type=float, required=True, help="motion amplification factor")
    p.add_argument("--fir-taps", type=int, default=31, help="FIR taps; even values are raised to next odd value")
    p.add_argument("--iir-order", type=int, default=2, help="Chebyshev/Butterworth prototype order")
    p.add_argument("--iir-ripple", type=float, default=0.5, help="Chebyshev-I passband ripple in dB")
    p.add_argument("--output-fps", type=float, help="output FPS (default: preserve input FPS)")
    p.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    return p


def videos(args: argparse.Namespace) -> list[Path]:
    if args.input:
        paths = [args.input]
    else:
        if not args.input_dir.is_dir():
            raise ValueError(f"Not an input directory: {args.input_dir}")
        paths = sorted(p for p in args.input_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS)
    if not paths:
        raise ValueError("No supported input videos found")
    for path in paths:
        if not path.is_file():
            raise ValueError(f"Input video does not exist: {path}")
    return paths


def safe_number(value: float) -> str:
    return f"{value:g}".replace(".", "p").replace("-", "m")


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    band = validate_band(args.low, args.high, args.filter)
    if args.alpha < 0:
        raise ValueError("--alpha must be non-negative")
    if args.fir_taps < 1 or args.iir_order < 1 or args.iir_ripple <= 0:
        raise ValueError("Filter taps/order/ripple must be positive")
    checkpoint = args.checkpoint or Path(__file__).parents[1] / "checkpoints" / MODEL_CONFIGS[args.model]["checkpoint"]
    if not checkpoint.is_file():
        raise ValueError(f"Checkpoint does not exist: {checkpoint}")
    magnifier = Magnifier(args.model, checkpoint, args.device)
    for input_path in videos(args):
        info = inspect_video(input_path)
        freq = ""
        if band:
            low_hz, high_hz = band[0] * info.fps, band[1] * info.fps
            freq = f"_{safe_number(band[0])}-{safe_number(band[1])}cyps_{safe_number(low_hz)}-{safe_number(high_hz)}Hz"
        timestamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
        filename = f"{timestamp}_{input_path.stem}_{args.filter}{freq}_x{safe_number(args.alpha)}.mp4"
        output_path = args.output_dir / input_path.stem / filename
        result = magnifier.run(input_path, output_path, args.filter, args.alpha, band,
                               args.fir_taps, args.output_fps, args.iir_order, args.iir_ripple)
        print(f"Saved: {output_path} ({result.width}x{result.height}, {result.frames} frames, {result.fps:g} fps)")
    return 0

