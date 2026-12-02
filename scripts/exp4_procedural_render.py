#!/usr/bin/env python3
"""Render the Exp3 rigid translation with Riley's procedural speckle shaders."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import riley

from modules.render_outputs import float_and_depths_complete, save_float_and_depths

ROOT = Path(__file__).resolve().parents[1]
CASE = "plate516_cam512_quad9_rigid"
CASE_DIR = ROOT / "data" / CASE
OUTPUT_DIR = ROOT / "out" / "exp4_procedural_render" / "pt516_cam512_q9_rig"
RILEY_VERSION = "2026.11.3"
# Subsampling per pixel axis. Edit this tuple to select the production cases.
LEVELS = (1, 2, 4, 8, 16, 32, 64, 128)
PATTERNS = ("gaussian", "disk", "disk_psf")
DISK_RADIUS = 2.5
# Exp3 puts the 40% contour at the disk radius. Riley's radius is 3 sigma.
GAUSSIAN_RADIUS = 3 * DISK_RADIUS / np.sqrt(-2 * np.log(0.4))
GAUSSIAN_COVERAGE = 0.99825
DISK_COVERAGE = 0.6
PSF_SIGMA = 0.5
PSF_SUPPORT = 4 * PSF_SIGMA
MEASUREMENT_BITS = 12
THREADS = 12
# Interior extrema over the 11 shifts at 8×8. The Gaussian anchors map
# the procedural raster range onto the saved Exp3 Catmull–Rom camera range.
INTENSITY_ANCHORS = {
    "gaussian": (0.023664954309520935, 1.0, 0.1, 0.8581382392859492),
    "disk": (0.0, 1.0, 0.1, 0.9),
    "disk_psf": (0.0, 1.0, 0.1, 0.9),
}


def build_mesh(pattern: str, frames: tuple[int, ...]):
    coords = np.loadtxt(CASE_DIR / "coords.csv", delimiter=",")
    connect = np.loadtxt(CASE_DIR / "connectivity.csv", delimiter=",", dtype=np.int64, ndmin=2)
    disp = tuple(
        np.loadtxt(CASE_DIR / f"field_disp_{axis}.csv", delimiter=",", ndmin=2)[:, frames]
        for axis in "xyz"
    )
    # UVs are fixed on the reference plate and advect with the mesh.
    uvs = np.column_stack(((coords[:, 0] + 258) / 516, (258 - coords[:, 1]) / 516))
    params = (
        riley.Gaussian2DParams(radius=GAUSSIAN_RADIUS, coverage=GAUSSIAN_COVERAGE, seed=3)
        if pattern == "gaussian"
        else riley.Disk2DParams(radius=DISK_RADIUS, coverage=DISK_COVERAGE, seed=3)
    )
    shader = riley.SpeckleShader(uvs=uvs, params=params, bits=None)
    convention = riley.ConnectConvention(
        riley.EElemType.QUAD9, riley.EConnectAxis.ROW, 0, riley.ENodeOrder.RILEY
    )
    mesh = riley.create_mesh(
        convention, riley.MeshType.quad9, coords, connect,
        riley.MeshShaderSet(mono=shader), disp=disp,
    )
    return mesh, params


def save_camera_images(paths, planes, manifest: Path, settings: dict) -> None:
    raw_min, raw_max, camera_min, camera_max = settings["intensity_anchors"]
    manifest.parent.mkdir(parents=True, exist_ok=True)
    # A partially written configuration must never be mistaken for a set of
    # unmapped images if the process is interrupted.
    manifest.unlink(missing_ok=True)
    for path, image in zip(paths, planes, strict=True):
        camera = np.interp(image, (raw_min, raw_max), (camera_min, camera_max))
        save_float_and_depths(path, camera, (MEASUREMENT_BITS,), overwrite=True)
    manifest.write_text(json.dumps(settings, indent=2) + "\n")


def render(output: Path, pattern: str, ssaa: int, size: int, frames: tuple[int, ...]) -> Path:
    mesh, params = build_mesh(pattern, frames)
    psf = pattern == "disk_psf"
    directory = output / f"{pattern}_ss{ssaa}"
    manifest = directory / "render.json"
    paths = [directory / f"image_c00_f{frame:02d}.npy" for frame in frames]
    raster_settings = {
        "riley": RILEY_VERSION,
        "case": CASE,
        "pattern": pattern,
        "speckle_params": asdict(params),
        "psf_sigma_px": PSF_SIGMA if psf else None,
        "psf_support_px": PSF_SUPPORT if psf else None,
        "subsampling": ssaa,
        "sensor_size_px": size,
        "measurement_bits": MEASUREMENT_BITS,
        "frames": list(frames),
    }
    settings = {**raster_settings, "intensity_anchors": list(INTENSITY_ANCHORS[pattern])}
    if manifest.is_file() and all(float_and_depths_complete(path, (MEASUREMENT_BITS,)) for path in paths):
        existing = json.loads(manifest.read_text())
        if existing == settings:
            print(f"{directory.name} already complete", flush=True)
            return directory
        if existing == raster_settings:
            # Previous outputs contain raw normalised Riley intensities.
            # Apply the same camera mapping used for newly rendered images.
            print(f"Updating camera intensities for {directory.name}", flush=True)
            planes = [np.load(path) for path in paths]
            save_camera_images(paths, planes, manifest, settings)
            return directory

    # Keep one world unit per sensor pixel, including for the central smoke-test crop.
    camera = riley.Camera(
        pixels_num=(size, size), pixels_size=(1.0, 1.0),
        pos_world=(0.0, 0.0, 1000.0), rot_world=(0.0, 0.0, 0.0),
        roi_cent_world=(0.0, 0.0, 0.0), focal_length=1000.0,
        sub_sample=ssaa, coord_sys=riley.CameraCoordSys.opengl,
        psf_type=riley.PsfType.gaussian if psf else riley.PsfType.pixel_box,
        psf_sigma_x=PSF_SIGMA if psf else 0.0,
        psf_sigma_y=PSF_SIGMA if psf else 0.0,
        psf_support_rad=PSF_SUPPORT if psf else 0.0,
    )
    config = riley.RasterConfig(
        parallel=THREADS, save_strategy=riley.SaveStrategy.memory,
        buffer_mode=riley.BufferMode.global_subpx_stripe if psf else riley.BufferMode.tile_local,
    )
    if psf:
        # Riley validates both dimensions in stripe mode. Round each minimum
        # up to a whole number of sensor pixels at the current subsampling.
        config.global_subpx_tile_size_override = (
            (config.global_subpx_tile_size_min + ssaa - 1) // ssaa * ssaa
        )
        config.global_subpx_stripe_size_override = (
            (config.global_subpx_stripe_size_min + ssaa - 1) // ssaa * ssaa
        )
    print(f"Rendering {directory.name} at {size}×{size}, frames {frames}", flush=True)
    images = riley.raster(mesh, camera, config)
    expected_shape = (1, len(frames), 1, size, size)
    if images is None or images.shape != expected_shape:
        raise RuntimeError(
            f"Expected Riley output shape {expected_shape}, got {getattr(images, 'shape', None)}"
        )
    planes = images[0, :, 0]
    if not np.isfinite(planes).all() or np.min(planes) < -1e-8 or np.max(planes) > 1 + 1e-8:
        raise RuntimeError("Riley returned values outside the expected normalised intensity range")
    if np.any(np.ptp(planes, axis=(1, 2)) == 0) or np.array_equal(planes[0], planes[1]):
        raise RuntimeError("Riley returned a flat pattern or identical translation frames")

    save_camera_images(paths, planes, manifest, settings)
    return directory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke", action="store_true",
        help="Render a central crop into a temporary directory",
    )
    args = parser.parse_args()
    installed = version("riley-raster")
    if installed != RILEY_VERSION:
        parser.error(f"expected riley-raster=={RILEY_VERSION}, found {installed}")
    if args.smoke:
        with TemporaryDirectory(prefix="exp4-procedural-") as temp:
            for pattern in PATTERNS:
                for ssaa in LEVELS:
                    render(Path(temp), pattern, ssaa, 32, (0, 3))
        print(f"Smoke test passed for all {len(PATTERNS)} patterns at {len(LEVELS)} subsampling levels")
        return

    for pattern in PATTERNS:
        for ssaa in LEVELS:
            # Figure 1 uses the full translation series at 8×8. Figure 2 only
            # needs the unloaded frame and the 0.3 px shift at each other level.
            frames = tuple(range(11)) if ssaa == 8 else (0, 3)
            render(OUTPUT_DIR, pattern, ssaa, 512, frames)
    print(f"Saved procedural renders to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
