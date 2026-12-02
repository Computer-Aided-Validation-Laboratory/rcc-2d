#!/usr/bin/env python3
"""Match the Exp3 Gaussian texture's histogram and MIG in a separate trial."""
from __future__ import annotations

import csv
import json
from dataclasses import replace

import numpy as np
import riley

from exp4_procedural_render import INTENSITY_ANCHORS, OUTPUT_DIR, ROOT, THREADS, build_mesh

OUT = ROOT / "out" / "exp4_procedural_diagnostics"
TARGET = (
    OUTPUT_DIR.parents[1] / "exp3_riley_render_texf" / OUTPUT_DIR.name
    / "gaussadd_seed3_cubiccm_os8_ss8_f" / "image_c00_f00.npy"
)
CANDIDATE = OUT / "gaussian_calibrated_ss8"
EDGE = 15
QUANTILES = np.linspace(0.0, 1.0, 2001)
COVERAGES = (0.6, 0.8, 0.9, 0.92, 0.94, 0.97, 0.99, 0.995, 0.997, 0.998, 0.99825, 0.9985, 0.999)


def interior(image: np.ndarray) -> np.ndarray:
    return image[EDGE:-EDGE, EDGE:-EDGE]


def mig(image: np.ndarray) -> float:
    """Mean magnitude of the central-difference gradient in intensity per pixel."""
    dy, dx = np.gradient(interior(image))
    return float(np.hypot(dx, dy).mean())


def image_metrics(image: np.ndarray, target_quantiles: np.ndarray) -> dict[str, float]:
    pixels = interior(image)
    return {
        "mean": float(pixels.mean()),
        "std": float(pixels.std()),
        "dark_fraction_below_0.5": float(np.mean(pixels < 0.5)),
        "mig": mig(image),
        "white_endpoint_fraction": float(np.mean(pixels >= 1 - 1e-7)),
        "histogram_distance": float(np.abs(np.quantile(pixels, QUANTILES) - target_quantiles).mean()),
    }


def raster_gaussian(coverage: float, frames: tuple[int, ...]) -> np.ndarray:
    mesh, params = build_mesh("gaussian", frames)
    mesh.shaders.mono.params = replace(params, coverage=coverage)
    camera = riley.Camera(
        (512, 512), (1.0, 1.0), (0.0, 0.0, 1000.0), (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0), 1000.0, 8, coord_sys=riley.CameraCoordSys.opengl,
    )
    config = riley.RasterConfig(parallel=THREADS, save_strategy=riley.SaveStrategy.memory)
    images = riley.raster(mesh, camera, config)
    return images[0, :, 0]


def main() -> None:
    reference = np.load(TARGET)
    target_quantiles = np.quantile(interior(reference), QUANTILES)
    target_mig = mig(reference)
    candidates = []
    sweep = [{"coverage": "", "mapping": "exp3_target", **image_metrics(reference, target_quantiles)}]
    raw_min, raw_max, camera_min, camera_max = INTENSITY_ANCHORS["gaussian"]
    for coverage in COVERAGES:
        raw = raster_gaussian(coverage, (0,))[0]
        fixed = np.interp(raw, (raw_min, raw_max), (camera_min, camera_max))
        sweep.append({"coverage": coverage, "mapping": "production", **image_metrics(fixed, target_quantiles)})
        source_quantiles = np.quantile(interior(raw), QUANTILES)
        knots, indices = np.unique(source_quantiles, return_index=True)
        response = target_quantiles[indices]
        mapped = np.interp(raw, knots, response)
        measured = image_metrics(mapped, target_quantiles)
        sweep.append({"coverage": coverage, "mapping": "histogram_lut", **measured})
        error = abs(measured["mig"] - target_mig)
        candidates.append((error, coverage, knots, response))
    _, coverage, knots, response = min(candidates, key=lambda case: case[0])

    # Use the response fitted on frame 0 for every displacement.
    CANDIDATE.mkdir(parents=True, exist_ok=True)
    with (OUT / "gaussian_coverage_sweep.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(sweep[0]))
        writer.writeheader()
        writer.writerows(sweep)

    trial = raster_gaussian(coverage, tuple(range(11)))
    validation = []
    for frame, image in enumerate(trial):
        mapped = np.interp(image, knots, response)
        np.save(CANDIDATE / f"image_c00_f{frame:02d}.npy", mapped)
        if frame:
            target = np.load(TARGET.with_name(f"image_c00_f{frame:02d}.npy"))
            quantiles = np.quantile(interior(target), QUANTILES)
            validation.append({
                "frame": frame,
                "exp3": image_metrics(target, quantiles),
                "trial": image_metrics(mapped, quantiles),
            })
    np.savez(CANDIDATE / "camera_response.npz", input=knots, output=response)
    before = raster_gaussian(0.6, (0,))[0]
    after = np.load(CANDIDATE / "image_c00_f00.npy")
    summary = {"nominal_coverage": coverage, "target": str(TARGET.relative_to(ROOT)), "edge_px": EDGE}
    for name, image in (("target_image", reference), ("original", before), ("calibrated", after)):
        summary[name] = image_metrics(image, target_quantiles)
    summary["held_out_shifts"] = validation
    (CANDIDATE / "calibration.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Coverage {coverage:g} selected. Saved the sweep and validation under {OUT}")


if __name__ == "__main__":
    main()
