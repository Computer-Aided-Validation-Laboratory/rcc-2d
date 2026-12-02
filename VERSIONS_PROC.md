# Software versions for Experiment 4 procedural speckles

| Stage | Version used | Environment |
| --- | --- | --- |
| Procedural rendering | `riley-raster==2026.11.3` | Published PyPI wheel in `.proc-env`, Python 3.13. The render manifests record Riley's version alongside the pattern and camera settings. [PyPI release](https://pypi.org/project/riley-raster/2026.11.3/) · [Renderer](scripts/exp4_procedural_render.py) |
| 12-bit DIC | `pyvale==2026.7.0` | Published PyPI wheel in `.proc-env`, Python 3.13. [PyPI release](https://pypi.org/project/pyvale/2026.7.0/) · [DIC runner](scripts/exp4_procedural_dic.py) |

Rendering and DIC each use a 12-thread budget. The two disk cases share a 5 px diameter and the same procedural pattern. One uses pixel-box integration and the other adds a Gaussian optical PSF with σ = 0.5 px. The procedural Gaussian uses a Riley support radius of 5.540 px, matching the original Exp3 Gaussian's σ = 1.847 px and FWHM = 4.349 px. Riley truncates it at 3σ.

A fixed camera intensity mapping is applied after pixel integration and optical blur. Both disk cases map to 0.1–0.9. The Gaussian maps to 0.1–0.858138, using the extrema from the saved Exp3 8×8 Catmull–Rom Gaussian sequence over all 11 shifts and a 15 px image crop. The same mapping applies to every frame and subsampling level. Its anchors are recorded in each render manifest. The renderer now defaults to nominal Gaussian coverage of 0.99825 and disk coverage of 0.6. The fitted histogram mapping used in the calibration trial is separate from this production mapping.

The PyPI wheel matches the version recorded for the original paper's editable PyVale installation. The historical checkout commit is unverified. The wheel exposes the older `fft_mad` option, which is left at its default. The explicit correlation settings match the original paper except for the thread count, which increased from 8 to 12.

```bash
.proc-env/bin/python scripts/exp4_procedural_render.py
.proc-env/bin/python scripts/exp4_procedural_dic.py
.proc-env/bin/python scripts/paper_exp4_procedural_figs.py
```

The [procedural figure script](scripts/paper_exp4_procedural_figs.py) reuses the saved Experiment 3 curves and analytic DIC fields. See [VERSIONS.md](VERSIONS.md) for the software behind those results.
