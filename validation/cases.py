"""The validation cases: one skasim config plus ground truth each.

Each builder writes its synthetic inputs into ``inputs`` and returns the skasim
config (a dict) and the truth record the checks read. Cases are kept small:
MeerKAT everywhere except the Taylor-term case (VLA C), no SKA arrays, and no
noise except in the noise case.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from . import inputs as gen

REPO_ROOT = Path(__file__).resolve().parents[1]
MEERKAT_CENTRE = (150.0, -30.0)
VLA_CENTRE = (150.0, 30.0)
SEED = 42


@dataclass(frozen=True)
class Case:
    name: str
    title: str
    summary: str
    build: Callable[[Path, np.random.Generator], tuple[dict, dict]]


def _centre_string(ra: float, dec: float) -> str:
    """skasim centre string: RA in hours, Dec in degrees."""
    return f"{ra / 15.0:.10f}h {dec:+.10f}d"


def _observation(centre_mhz: float, bandwidth_mhz: float, n: int, t: int) -> dict:
    return {
        "frequency_mhz": centre_mhz,
        "bandwidth_mhz": bandwidth_mhz,
        "n_channels": n,
        "observation_time_s": t,
    }


def _wsclean(pixels: int, cell: float, **extra) -> dict:
    block = {
        "tag": "clean",
        "imager": "wsclean",
        "pixels": pixels,
        "cell_size_arcsec": cell,
        "robust": 0.0,
        # noiseless data never reach WSClean's auto-threshold, so the
        # iteration cap ends cleaning; multiscale only where sources are extended
        "clean_iterations": 20000,
        "multiscale": False,
    }
    block.update(extra)
    return block


def _config(
    telescope: str,
    centre: tuple[float, float],
    models: list[dict],
    observation: dict,
    imaging: list[dict],
    **extra,
) -> dict:
    config = {
        "title": "skasim validation case",
        "telescope": telescope,
        "center": _centre_string(*centre),
        "seed": SEED,
        "models": models,
        "observation": observation,
        "uv_coverage": False,
        "imaging": imaging,
        "output_dir": "run",
        "overwrite": True,
    }
    config.update(extra)
    return config


def _truth(config: dict, components: list[dict], **flags) -> dict:
    obs = config["observation"]
    return {
        "telescope": config["telescope"],
        "phase_centre_deg": list(
            VLA_CENTRE if config["telescope"] == "VLA" else MEERKAT_CENTRE
        ),
        "channel_centres_hz": gen_channels(obs).tolist(),
        "image_fovs_deg": [
            b["pixels"] * b["cell_size_arcsec"] / 3600.0 for b in config["imaging"]
        ],
        "components": components,
        "imaging_tags": [b["tag"] for b in config["imaging"]],
        **flags,
    }


def gen_channels(obs: dict) -> np.ndarray:
    from .checks import channel_centres_hz

    return channel_centres_hz(
        obs["frequency_mhz"], obs["bandwidth_mhz"], obs["n_channels"]
    )


def _catalogue(
    rng, inputs: Path, centre, ref_hz, n, r_min, r_max, flux_range, min_sep=120.0
) -> tuple[dict, list[dict]]:
    """Gaussian catalogue entry.

    Channels must be narrow enough that bandwidth smearing at ``r_max``
    (``r * dnu / nu``) stays well below the beam, or fits are biased.
    """
    comps = gen.gaussian_catalogue(
        rng,
        *centre,
        n,
        r_min,
        r_max,
        flux_range,
        ref_freq_hz=ref_hz,
        min_sep_arcsec=min_sep,
    )
    path = gen.write_catalogue_json(inputs / "catalogue.json", comps)
    return {"type": "component_sky_model", "path": str(path)}, comps


def _continuum_alpha(inputs: Path, centre, ref_hz) -> tuple[dict, list[dict]]:
    comps = gen.continuum_components(*centre, ref_freq_hz=ref_hz)
    stokes, alpha = gen.write_continuum_i_alpha(inputs, *centre, comps, cell=1.5, n=384)
    entry = {
        "type": "continuum_i_alpha",
        "stokes_i": str(stokes),
        "alpha": str(alpha),
        "reference_frequency_hz": ref_hz,
    }
    return entry, comps


def _static_stokes(inputs: Path, centre) -> tuple[dict, dict]:
    parts = gen.structured_components(*centre)
    path, aggregate = gen.write_static_stokes(inputs, *centre, parts, cell=2.0, n=192)
    aggregate["parts_detail"] = parts
    return {"type": "static_stokes_maps", "stokes_i": str(path)}, aggregate


# --------------------------------------------------------------------------- #
# builders
# --------------------------------------------------------------------------- #


def build_catalogue(inputs: Path, rng) -> tuple[dict, dict]:
    obs = _observation(1284.0, 100.0, 32, 300)
    entry, comps = _catalogue(
        rng, inputs, MEERKAT_CENTRE, 1284e6, 10, 0.02, 0.25, (0.05, 0.5)
    )
    imaging = [
        _wsclean(1024, 2.0, channels_out=4, join_channels=True),
        {
            "tag": "dirty",
            "imager": "oskar-dirty",
            "pixels": 1024,
            "cell_size_arcsec": 2.0,
        },
    ]
    config = _config("MeerKAT", MEERKAT_CENTRE, [entry], obs, imaging)
    truth = _truth(
        config,
        comps,
        required_milestones=["sky_model_loaded", "catalogue_beam_flux"],
    )
    return config, truth


def build_continuum_alpha(inputs: Path, rng) -> tuple[dict, dict]:
    obs = _observation(1284.0, 800.0, 8, 300)
    entry, comps = _continuum_alpha(inputs, MEERKAT_CENTRE, 1.4e9)
    imaging = [_wsclean(384, 2.0, channels_out=4, join_channels=True, multiscale=True)]
    config = _config("MeerKAT", MEERKAT_CENTRE, [entry], obs, imaging)
    truth = _truth(
        config,
        comps,
        check_alpha=True,
        required_milestones=["image_injection_completed", "image_model_injected"],
    )
    return config, truth


def build_taylor_terms(inputs: Path, rng) -> tuple[dict, dict]:
    obs = _observation(1500.0, 600.0, 8, 600)
    comp = {
        "id": "disc",
        "kind": "extended",
        "shape": "disc",
        "ra_deg": VLA_CENTRE[0],
        "dec_deg": VLA_CENTRE[1],
        "flux_jy": 1.0,
        "radius_arcsec": 60.0,
        "aperture_arcsec": 60.0,
        "ref_freq_hz": 1.4e9,
        "alpha": -0.7,
        # the CASA ft backend applies neither the shared primary beam nor WCS
        # placement (skasim config contract)
        "primary_beam": False,
    }
    tt0, tt1 = gen.write_taylor_terms(inputs, *VLA_CENTRE, comp, cell=3.0, n=256)
    entry = {
        "type": "casa_taylor_terms",
        "tt0": str(tt0),
        "tt1": str(tt1),
        "reference_frequency_hz": comp["ref_freq_hz"],
    }
    imaging = [_wsclean(256, 3.0, channels_out=4, join_channels=True, multiscale=True)]
    config = _config("VLA", VLA_CENTRE, [entry], obs, imaging, telescope_version="C")
    truth = _truth(
        config,
        [comp],
        check_alpha=True,
        required_milestones=[
            "image_injection_completed",
            "image_model_injected",
            "adjusted_spectral_reference",
        ],
    )
    return config, truth


def build_spectral_cube(inputs: Path, rng) -> tuple[dict, dict]:
    centre_mhz, bw_mhz, n = 1420.0, 3.2, 32
    obs = _observation(centre_mhz, bw_mhz, n, 300)
    ms_channel_hz = bw_mhz * 1e6 / n
    comps = gen.line_components(*MEERKAT_CENTRE, centre_mhz * 1e6, ms_channel_hz)
    # the sky cube is twice as finely sampled as the observation
    fine = gen_channels(_observation(centre_mhz, bw_mhz, 2 * n, 0))
    cube = gen.write_line_cube(inputs, *MEERKAT_CENTRE, comps, 3.0, 128, fine)
    imaging = [
        _wsclean(384, 2.0, spectral_mode="cube", channels_out=n, clean_iterations=20000)
    ]
    config = _config(
        "MeerKAT",
        MEERKAT_CENTRE,
        [{"type": "spectral_cube", "cube": str(cube)}],
        obs,
        imaging,
    )
    truth = _truth(
        config,
        comps,
        required_milestones=["image_injection_completed", "image_model_injected"],
    )
    return config, truth


def build_static_stokes(inputs: Path, rng) -> tuple[dict, dict]:
    obs = _observation(1284.0, 200.0, 4, 300)
    entry, aggregate = _static_stokes(inputs, MEERKAT_CENTRE)
    imaging = [_wsclean(384, 2.0, multiscale=True)]
    config = _config("MeerKAT", MEERKAT_CENTRE, [entry], obs, imaging)
    truth = _truth(
        config,
        [aggregate],
        required_milestones=["image_injection_completed", "image_model_injected"],
    )
    return config, truth


def build_catalogue_stokes(inputs: Path, rng) -> tuple[dict, dict]:
    # the catalogue case covers the beam at large radii; here the catalogue
    # stays within 0.15 deg so a smaller image keeps multiscale CLEAN fast
    obs = _observation(1284.0, 100.0, 16, 300)
    cat_entry, cat = _catalogue(
        rng, inputs, MEERKAT_CENTRE, 1284e6, 8, 0.07, 0.15, (0.05, 0.5), min_sep=90.0
    )
    stokes_entry, aggregate = _static_stokes(inputs, MEERKAT_CENTRE)
    imaging = [_wsclean(640, 2.0, channels_out=4, join_channels=True, multiscale=True)]
    config = _config("MeerKAT", MEERKAT_CENTRE, [cat_entry, stokes_entry], obs, imaging)
    truth = _truth(
        config,
        cat + [aggregate],
        check_total_flux=True,
        required_milestones=[
            "catalogue_beam_flux",
            "image_injection_completed",
            "image_model_injected",
        ],
    )
    return config, truth


def build_catalogue_alpha(inputs: Path, rng) -> tuple[dict, dict]:
    obs = _observation(1284.0, 800.0, 64, 300)
    # wideband: keep the catalogue near the centre so 12.5 MHz channels do not
    # smear it; the catalogue case covers the beam at large radii
    cat_entry, cat = _catalogue(
        rng, inputs, MEERKAT_CENTRE, 1284e6, 8, 0.05, 0.1, (0.05, 0.5), min_sep=60.0
    )
    alpha_entry, comps = _continuum_alpha(inputs, MEERKAT_CENTRE, 1.4e9)
    imaging = [_wsclean(512, 2.0, channels_out=4, join_channels=True, multiscale=True)]
    config = _config("MeerKAT", MEERKAT_CENTRE, [cat_entry, alpha_entry], obs, imaging)
    truth = _truth(
        config,
        cat + comps,
        check_alpha=True,
        check_total_flux=True,
        required_milestones=[
            "catalogue_beam_flux",
            "image_injection_completed",
            "image_model_injected",
        ],
    )
    return config, truth


def build_catalogue_noise(inputs: Path, rng) -> tuple[dict, dict]:
    obs = _observation(1284.0, 20.0, 8, 120)
    entry, comps = _catalogue(
        rng, inputs, MEERKAT_CENTRE, 1284e6, 8, 0.02, 0.25, (0.01, 0.04)
    )
    sefd = REPO_ROOT / "data" / "sefd" / "meerkat-sefd-Lband.json"
    eta_c = 0.88
    imaging = [_wsclean(1024, 2.0, robust=2.0, channels_out=1, join_channels=False)]
    config = _config(
        "MeerKAT",
        MEERKAT_CENTRE,
        [entry],
        obs,
        imaging,
        noise_injection={"enabled": True, "sefd_file": str(sefd), "eta_c": eta_c},
    )
    truth = _truth(
        config,
        comps,
        noise={"sefd_file": str(sefd), "eta_c": eta_c},
        required_milestones=["catalogue_beam_flux", "noise_injection_completed"],
    )
    return config, truth


CASES = [
    Case(
        "catalogue",
        "Component catalogue",
        "10 Gaussian sources (JSON catalogue), WSClean and OSKAR dirty imaging",
        build_catalogue,
    ),
    Case(
        "continuum_alpha",
        "Continuum I + alpha",
        "Disc (alpha -0.8) and blob (alpha +0.5) FITS model, wideband",
        build_continuum_alpha,
    ),
    Case(
        "taylor_terms",
        "CASA Taylor terms (VLA C)",
        "Disc with alpha -0.7 as CASA tt0/tt1 images, CASA ft injection",
        build_taylor_terms,
    ),
    Case(
        "spectral_cube",
        "Spectral-line cube",
        "Two clouds with lines below and above the band centre",
        build_spectral_cube,
    ),
    Case(
        "static_stokes",
        "Static Stokes I map",
        "Ring, lobe and knot in one Stokes I map",
        build_static_stokes,
    ),
    Case(
        "catalogue_stokes",
        "Catalogue + Stokes I",
        "Gaussian catalogue around the structured Stokes I map",
        build_catalogue_stokes,
    ),
    Case(
        "catalogue_alpha",
        "Catalogue + continuum I + alpha",
        "Gaussian catalogue around the disc and blob, wideband",
        build_catalogue_alpha,
    ),
    Case(
        "catalogue_noise",
        "Catalogue + SEFD noise",
        "Faint Gaussian catalogue with MeerKAT SEFD thermal noise",
        build_catalogue_noise,
    ),
]

CASES_BY_NAME = {case.name: case for case in CASES}
