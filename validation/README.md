# End-to-end validation

A short suite that runs skasim on synthetic skies with known answers and checks
that every supported input type still produces the right images. Run it after
any change to the pipeline, loaders, imaging or noise, before merging.

It is not part of `pytest` or CI: it needs the full runtime (Karabo, OSKAR,
WSClean, CASA) and takes about 7 minutes on a 12-core workstation.

## Running it

On a workstation with Docker, using the runtime image and this checkout's code:

```bash
validation/docker.sh                          # all cases, image skasim:main-local
validation/docker.sh skasim:0.5.0-local       # another image
validation/docker.sh -- --only catalogue      # one case (options after --)
validation/docker.sh -- --keep                # keep inputs and measurement sets
```

In a runtime environment (e.g. the cluster conda env), from the repository root:

```bash
PYTHONPATH=$PWD/src python -m validation.run [--only CASE ...] [--out DIR] [--keep]
python -m validation.run --list
```

The runner refuses to start (exit 2) if skasim would be imported from anywhere
but this checkout's `src/`, or if WSClean, OSKAR or CASA is missing.

Results go to `validation-runs/<UTC time>-<commit>/` (git-ignored):

- `validation-report.md` — summary table, failures, and one section per case
  with an image and every check;
- `validation-report.json` — the same, machine-readable;
- `<case>.png` — the restored image with the input sources marked;
- `<case>/` — the generated config, `truth.json`, the console log and the skasim
  run directory (manifest, weblog, FITS products).

Exit status: `0` every check passed, `1` a check failed or a case errored or
timed out, `2` the environment is not usable. The report records the commit,
whether the working tree had uncommitted changes, and the tool versions.

## Cases

All inputs are generated at run time from a fixed seed (`SEED` in `cases.py`);
nothing binary is stored in git. Every case is noiseless except
`catalogue_noise`. MeerKAT is used throughout except for the Taylor-term case.

| Case | Input | Science checks |
|---|---|---|
| `catalogue` | 10 Gaussian sources (JSON catalogue), WSClean + OSKAR dirty | flux and position of every source; OSKAR dirty image peaks on the brightest source |
| `continuum_alpha` | `continuum_i_alpha`: disc (α −0.8) and blob (α +0.5), 800 MHz band | aperture flux and spectral index of each |
| `taylor_terms` | `casa_taylor_terms` (VLA C): disc with α −0.7 | aperture flux and spectral index |
| `spectral_cube` | `spectral_cube`: two clouds, lines below and above the band centre | line peak channel and integrated line flux of each |
| `static_stokes` | `static_stokes_maps`: ring, lobe and knot | aperture flux; correlation with the model convolved to the beam |
| `catalogue_stokes` | catalogue + Stokes I map | both sets of checks; total CLEAN flux = sum of inputs |
| `catalogue_alpha` | catalogue + continuum I + α | both sets of checks; total CLEAN flux = sum of inputs |
| `catalogue_noise` | faint catalogue + SEFD noise injection | sources above 50σ; image rms vs the radiometer equation |

Every case also checks the run itself: skasim exits cleanly, the manifest is
`completed` with no failed or unfinished stages and the case's key milestones,
every recorded output exists, the weblog is rendered, the log has no errors,
and the primary-beam FWHM matches the contract (power FWHM 1.25 λ/D at the
band centre, independent of the imaging fields of view).

## How expected values are computed

The checks never call skasim's science code; `checks.py` re-derives what the
images should contain:

- **Primary beam.** OSKAR's Gaussian station beam: field FWHM `F` with
  `sin F = 2√2 sin(P/2)` for the contract's power FWHM `P`, scaling as
  `ν_ref/ν`, power response `exp(-sin²θ/σ²)`. Catalogue,
  `continuum_i_alpha`, `static_stokes_maps` and `spectral_cube` inputs are
  attenuated by it; `casa_taylor_terms` (CASA `ft`) is not.
- **Fluxes.** Power-law spectra times the beam, averaged over the observed
  channels for the MFS image the way WSClean combines them: each output
  channel averages the MS channels in its band, and the output channels are
  weighted by their imaging weight (`WSCIMGWG` in the channel images). Gaussian
  sources are measured with a 2D Gaussian fit; extended ones in an aperture of
  the source radius plus two beam FWHM.
- **Spectral index.** Least-squares slope of log flux against log frequency of
  the WSClean output channels, after dividing out the beam.
- **Noise.** Natural-weighting Stokes I rms from the radiometer equation, using
  the SEFD file and the measurement set's baselines, integration times and
  channel widths, compared with the robust rms of the residual image.

`tests/test_validation_checks.py` unit-tests these functions in CI.

## Changing the suite

- Tolerances are in `thresholds.toml`, each with a comment. Change them
  deliberately and say why in the commit.
- To add a case, write a builder in `cases.py` that writes its inputs and
  returns the skasim config and the truth record, then add it to `CASES`.
  Keep cases small: the whole suite should stay under 20 minutes.

Lessons from tuning the cases, so the checks stay meaningful:

- **Bandwidth smearing.** OSKAR smears a source radially by about
  `r · Δν/ν`; keep it well below the beam (narrow channels, or sources near the
  centre in wideband cases), or Gaussian fits are biased.
- **CLEAN depth.** Data are noiseless, so CLEAN stops on the iteration cap.
  Residual flux left in a Jy/beam image biases aperture fluxes upwards;
  increase `clean_iterations` before loosening a flux tolerance.
- **Apertures must not overlap**, including at the lowest frequency, where
  the beam is largest.
- A failing check is a finding until shown otherwise: compare against the
  measurement set (visibility amplitudes, Stokes Q noise) or skasim's
  per-channel predict models before blaming the validator.
