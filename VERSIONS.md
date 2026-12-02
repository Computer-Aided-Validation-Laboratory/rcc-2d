# Software versions for the original paper

| Stage | Version |
| --- | --- |
| Riley image rendering | `riley-raster==2026.7.1` |
| Experiment 3 DIC | `pyvale==2026.7.0` |

## PyVale DIC

The original environment records **PyVale 2026.7.0** in its editable-install metadata under `.venv/lib/python3.13/site-packages/pyvale-2026.7.0.dist-info/`. The paper revision (`7e32482`, 17 August 2026) refers to a local PyVale checkout in [requirements.txt](requirements.txt#L44). The package version is the best-supported identification for the initial Experiment 3 DIC data. The exact checkout commit and the provenance of individual DIC output files remain unverified. [DIC runner](scripts/exp3_dic.py#L193)

## Riley rendering

**Use `riley-raster==2026.7.1` to regenerate the Riley images used by the paper and supplementary figures.** It is the newest PyPI release with the Python API these renderers use. [PyPI release](https://pypi.org/project/riley-raster/2026.7.1/)

The paper environment records **Riley 2026.7.1** in its editable-install metadata. The paper revision (`7e32482`, 17 August 2026) points to a local Riley checkout in [requirements.txt](requirements.txt#L50) without pinning a commit. The surviving Experiment 3 Riley render files are dated 1–2 August, before Riley's 4 August bump to the unpublished `2026.8.0` development version. Together these identify `2026.7.1` as the best-supported version for the paper renders. The exact checkout commit and the provenance of each individual render remain unverified. [Riley version bump](https://github.com/Computer-Aided-Validation-Laboratory/riley-raster/commit/a763e7308db5752aa322bb512dccb5f01a844724)

## What the paper pipeline uses

| Stage | Riley API |
| --- | --- |
| Experiment 1 | The eggbox function renderer uses `ShaderType.func`, `FuncShaderBuiltin.eggbox`, and UV coordinates. The texture renderer uses `ShaderType.tex` and `TextureStorage.floating`. [Function renderer](scripts/exp1_riley_render_func_uvs.py#L183) · [Texture renderer](scripts/exp1_riley_render_texfloat_uvs.py#L254) |
| Experiment 2 | The speckle renderer uses floating texture storage and direct sampling. The quantised-float entry point rounds the inputs before invoking the same renderer. [Texture renderer](scripts/exp2_riley_render_texfloat.py#L294) · [Quantised-float entry point](scripts/exp2_riley_render_texfq.py) |
| Experiment 3 | The shared renderer supplies the images used in the downstream DIC and Grid Method analyses. It uses the same texture API and supports the eggbox function shader in reference-world coordinates. [Shared renderer](scripts/modules/exp3_common.py#L796) |

The renderers construct `Mesh` and `Camera` objects, configure in-memory output with `create_raster_config`, and call `raster`. The figure suite reads saved image and analysis outputs. [Figure entry point](scripts/paper_all_figs.py#L27)

The API break is already present in `2026.9.0`, which dropped the top-level `ShaderType` and `TextureStorage` exports. I checked the published sources for `2026.9.0` and `2026.9.1` and imported the Linux wheels for `2026.9.2` through `2026.11.3`. All lack both exports. The latest release as of 2 December 2026, `2026.11.3`, also lacks `create_raster_config`. [PyPI release history](https://pypi.org/project/riley-raster/#history)

The optional optical PSF scripts that select a global subpixel buffer require the later `BufferMode` API. Those runs are outside the paper figure pipeline. [PSF configuration](scripts/modules/psf_riley_common.py#L38) · [Paper scope](README.md#experiments-and-features-left-out-of-the-paper)

## Installing the PyPI release

PyPI distributes `2026.7.1` as a source archive. Build it with Zig 0.16.0. The unconstrained build picked a newer Zig and failed to compile the archive. In an activated virtual environment, install the published package in place of the editable Riley dependency from `requirements.txt`.

```bash
printf 'ziglang==0.16.0\n' > /tmp/rcc-riley-build-constraints.txt
uv pip install --build-constraint /tmp/rcc-riley-build-constraints.txt 'riley-raster==2026.7.1'
```

I built the published source archive on Linux with Python 3.12 and Zig 0.16.0. Ten 8×8 in-memory renders passed, covering the eggbox shader in UV and reference-world coordinates and all eight floating-texture samplers used by the scripts. Verification was limited to API checks and these smoke renders. The full paper parameter sweeps and figure regeneration were outside this run.
