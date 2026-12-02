#!/usr/bin/env python3
"""Measure 12-bit Experiment 4 rigid translations with PyVale DIC."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from exp3params import (
    DIC_CORRELATION_THRESHOLD, DIC_SHAPE_FUNCTION, DIC_SUBSET_SIZE_PX, DIC_SUBSET_STEP_PX,
)
from exp4_procedural_render import LEVELS, OUTPUT_DIR as RENDERS, PATTERNS
from modules.exp3_dic_data import load_result, read_pyvale_binary, save_arrays
from modules.render_outputs import quantise_camera

OUT = Path(__file__).resolve().parents[1] / "out"
RESULTS = OUT / "exp4_procedural_dic"
SMOKE = OUT / "exp4_procedural_smoke"
BITS = 12
THREADS = 12
PYVALE_VERSION = "2026.7.0"


def correlate(directory: Path, frame: int, destination: Path) -> None:
    from pyvale.dic import calculate_2d

    with TemporaryDirectory(prefix="exp4-dic-") as temp:
        pair = []
        for index in (0, frame):
            path = Path(temp) / f"frame{index:02d}.tiff"
            image = np.load(directory / f"image_c00_f{index:02d}.npy")
            # Explicit uint16 TIFFs preserve 12-bit camera codes at the PyVale boundary.
            Image.fromarray(quantise_camera(image, BITS)).save(path)
            pair.append(path)
        height, width = image.shape
        calculate_2d(
            reference=pair[0], deformed=pair[1],
            roi_mask=np.ones((height, width), dtype=np.uint8), seed=[width // 2, height // 2],
            subset_size=DIC_SUBSET_SIZE_PX, subset_step=DIC_SUBSET_STEP_PX,
            shape_function=DIC_SHAPE_FUNCTION, correlation_criteria="ZNSSD",
            threshold=DIC_CORRELATION_THRESHOLD, max_displacement=8, method="MULTIWINDOW_RG",
            num_threads=THREADS, output_binary=True, output_basepath=Path(temp),
            output_below_threshold=True, debug_level=0,
        )
        binary, = Path(temp).glob("*.dic2d")
        result = read_pyvale_binary(binary)
        if not np.any(result["converged"] & np.isfinite(result["u_px"]) & np.isfinite(result["v_px"])):
            raise RuntimeError(f"No converged DIC subsets in {directory.name}, frame {frame}")
        save_arrays(destination, **result)


def run(output: Path, *, smoke: bool) -> None:
    levels = (8,) if smoke else LEVELS
    manifests = [
        RENDERS / f"{pattern}_ss{level}" / "render.json"
        for pattern in PATTERNS for level in levels
    ]
    missing = [str(manifest.parent.name) for manifest in manifests if not manifest.is_file()]
    if missing:
        raise FileNotFoundError(f"Render these cases first: {', '.join(missing)}")

    for manifest in manifests:
        settings = json.loads(manifest.read_text())
        if settings["measurement_bits"] != BITS or settings["sensor_size_px"] != 512:
            raise ValueError(f"Expected 512×512 renders for {BITS}-bit DIC in {manifest}")
        frames = (3,) if smoke else tuple(frame for frame in settings["frames"] if frame != 0)
        for frame in frames:
            dest = output / manifest.parent.name / f"dic_b{BITS}_frame{frame:02d}.npz"
            if dest.is_file() and dest.stat().st_mtime_ns >= manifest.stat().st_mtime_ns:
                load_result(dest)
                print(f"{dest.parent.name} frame {frame:02d} already complete", flush=True)
                continue
            print(f"Measuring {dest.parent.name} frame {frame:02d}", flush=True)
            # One native call per process, matching Exp3's memory isolation.
            subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--pair",
                 str(manifest.parent), str(frame), str(dest)],
                check=True,
            )
    print(f"Saved DIC results to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Measure the 0.3 px pair at 8×8 for each pattern")
    parser.add_argument("--pair", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    installed = version("pyvale")
    if installed != PYVALE_VERSION:
        parser.error(f"expected pyvale=={PYVALE_VERSION}, found {installed}")
    if args.pair:
        directory, frame, destination = args.pair
        correlate(Path(directory), int(frame), Path(destination))
        return
    run(SMOKE / "dic" if args.smoke else RESULTS, smoke=args.smoke)


if __name__ == "__main__":
    main()
