# Software versions for Experiment 4 procedural speckles

| Stage | Version used | Environment |
| --- | --- | --- |
| Procedural rendering | `riley-raster==2026.11.3` | Published PyPI wheel, Python 3.12. The render manifests record Riley's version alongside the pattern and camera settings. [PyPI release](https://pypi.org/project/riley-raster/2026.11.3/) · [Renderer](scripts/exp4_procedural_render.py) |
| 12-bit DIC | `pyvale==2026.11.2` | Editable checkout in `../pyvale/.venv`, Python 3.13. The checkout was clean at commit `971361e33745127d52567369c80c210670448b10` when inspected. [PyVale commit](https://github.com/Computer-Aided-Validation-Laboratory/pyvale/commit/971361e33745127d52567369c80c210670448b10) · [DIC runner](scripts/exp4_procedural_dic.py) |

PyVale 2026.11.2 was verified on the actual 0.3 px procedural image pairs for Gaussian speckles and disk speckles with a 0.5 px Gaussian PSF, both at 8×8 subsampling. It is the environment for the full DIC run. As of this version check, only the smoke-test DIC outputs were present.

The [procedural figure script](scripts/paper_exp4_procedural_figs.py) reuses the saved Experiment 3 curves and analytic DIC fields. See [VERSIONS.md](VERSIONS.md) for the software behind those results.
