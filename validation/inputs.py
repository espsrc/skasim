"""Synthetic sky inputs for the validation suite, with their ground truth.

Every input is generated from a seeded random generator, so a run is
reproducible and nothing binary is kept in git. Each generator returns the
files it wrote and a list of *components*: plain dicts describing what was put
on the sky (position, flux, spectrum, size). The checks compare the simulated
images against these components only.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS

ARCSEC = 1.0 / 3600.0


# --------------------------------------------------------------------------- #
# grids and positions
# --------------------------------------------------------------------------- #


def sky_wcs(ra0: float, dec0: float, cell_arcsec: float, n: int) -> WCS:
    """Square SIN grid centred on ``(ra0, dec0)`` with RA increasing to the left."""
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---SIN", "DEC--SIN"]
    w.wcs.crval = [ra0, dec0]
    w.wcs.crpix = [n / 2 + 1, n / 2 + 1]
    w.wcs.cdelt = [-cell_arcsec * ARCSEC, cell_arcsec * ARCSEC]
    w.wcs.cunit = ["deg", "deg"]
    w.wcs.radesys = "ICRS"
    w.wcs.equinox = 2000.0
    return w


def offset_position(
    ra0: float, dec0: float, east_arcsec: float, north_arcsec: float
) -> tuple[float, float]:
    """Sky position at a tangent-plane offset from ``(ra0, dec0)``."""
    centre = SkyCoord(ra0 * u.deg, dec0 * u.deg)
    pos = centre.spherical_offsets_by(east_arcsec * u.arcsec, north_arcsec * u.arcsec)
    return float(pos.ra.deg), float(pos.dec.deg)


def _pixel_offsets_arcsec(w: WCS, n: int, ra: float, dec: float):
    """East and north offsets (arcsec) of every pixel centre from a position."""
    yy, xx = np.indices((n, n))
    world = w.pixel_to_world(xx, yy)
    centre = SkyCoord(ra * u.deg, dec * u.deg)
    east, north = centre.spherical_offsets_to(world)
    return east.to_value(u.arcsec), north.to_value(u.arcsec)


def render_gaussian(
    w: WCS, n: int, comp: dict, flux: float | None = None
) -> np.ndarray:
    """Jy/pixel image of an elliptical Gaussian whose pixels sum to its flux."""
    east, north = _pixel_offsets_arcsec(w, n, comp["ra_deg"], comp["dec_deg"])
    pa = math.radians(comp.get("pa_deg", 0.0))
    major = east * math.sin(pa) + north * math.cos(pa)
    minor = east * math.cos(pa) - north * math.sin(pa)
    sa = comp["major_arcsec"] / (2 * math.sqrt(2 * math.log(2)))
    sb = comp["minor_arcsec"] / (2 * math.sqrt(2 * math.log(2)))
    img = np.exp(-0.5 * ((major / sa) ** 2 + (minor / sb) ** 2))
    return img * (comp["flux_jy"] if flux is None else flux) / img.sum()


def render_disc(w: WCS, n: int, comp: dict) -> np.ndarray:
    """Jy/pixel image of a uniform disc with a one-pixel soft edge."""
    east, north = _pixel_offsets_arcsec(w, n, comp["ra_deg"], comp["dec_deg"])
    r = np.hypot(east, north)
    cell = abs(w.wcs.cdelt[0]) / ARCSEC
    img = np.clip((comp["radius_arcsec"] - r) / cell + 0.5, 0.0, 1.0)
    return img * comp["flux_jy"] / img.sum()


def render_ring(w: WCS, n: int, comp: dict) -> np.ndarray:
    """Jy/pixel image of a Gaussian-profile ring."""
    east, north = _pixel_offsets_arcsec(w, n, comp["ra_deg"], comp["dec_deg"])
    r = np.hypot(east, north)
    sigma = comp["width_arcsec"] / (2 * math.sqrt(2 * math.log(2)))
    img = np.exp(-0.5 * ((r - comp["radius_arcsec"]) / sigma) ** 2)
    return img * comp["flux_jy"] / img.sum()


def write_image(path: Path, data: np.ndarray, w: WCS, bunit: str) -> Path:
    """Write a 2D image with the given celestial WCS."""
    header = w.to_header()
    header["BUNIT"] = bunit
    fits.writeto(path, data.astype(np.float32), header, overwrite=True)
    return path


# --------------------------------------------------------------------------- #
# catalogue of Gaussian components
# --------------------------------------------------------------------------- #


def gaussian_catalogue(
    rng: np.random.Generator,
    ra0: float,
    dec0: float,
    n: int,
    r_min_deg: float,
    r_max_deg: float,
    flux_range_jy: tuple[float, float],
    ref_freq_hz: float,
    alpha: float = -0.7,
    min_sep_arcsec: float = 120.0,
) -> list[dict]:
    """Gaussian sources spread over an annulus with log-uniform fluxes.

    Sizes stay comparable to the restoring beam so each source is resolved
    but compact enough for a single Gaussian fit.
    """
    comps: list[dict] = []
    offsets: list[tuple[float, float]] = []
    while len(comps) < n:
        # uniform in area across the annulus
        r = math.sqrt(rng.uniform(r_min_deg**2, r_max_deg**2)) * 3600.0
        theta = rng.uniform(0.0, 2 * math.pi)
        east, north = r * math.sin(theta), r * math.cos(theta)
        if any(math.hypot(east - e, north - m) < min_sep_arcsec for e, m in offsets):
            continue
        offsets.append((east, north))
        ra, dec = offset_position(ra0, dec0, east, north)
        major = rng.uniform(2.0, 6.0)
        comps.append(
            {
                "id": f"cat-{len(comps) + 1:02d}",
                "kind": "gaussian",
                "ra_deg": ra,
                "dec_deg": dec,
                "flux_jy": float(
                    math.exp(rng.uniform(*np.log(np.asarray(flux_range_jy))))
                ),
                "ref_freq_hz": ref_freq_hz,
                "alpha": alpha,
                "major_arcsec": major,
                "minor_arcsec": major * rng.uniform(0.5, 1.0),
                "pa_deg": rng.uniform(0.0, 180.0),
                "primary_beam": True,
            }
        )
    return comps


def write_catalogue_json(path: Path, comps: list[dict]) -> Path:
    """Write components in skasim's JSON catalogue format (integrated fluxes)."""
    rows = [
        {
            "ra": c["ra_deg"],
            "dec": c["dec_deg"],
            "I": c["flux_jy"],
            "Q": 0.0,
            "U": 0.0,
            "V": 0.0,
            "ref_freq": c["ref_freq_hz"],
            "spec_index": c["alpha"],
            "rot_meas": 0.0,
            "major_axis": c["major_arcsec"],
            "minor_axis": c["minor_arcsec"],
            "pa": c["pa_deg"],
            "true_redshift": 0.0,
            "obs_redshift": 0.0,
        }
        for c in comps
    ]
    path.write_text(json.dumps(rows, indent=1))
    return path


# --------------------------------------------------------------------------- #
# extended continuum: disc + offset blob with their own spectral indices
# --------------------------------------------------------------------------- #


def continuum_components(
    ra0: float, dec0: float, ref_freq_hz: float, primary_beam: bool = True
) -> list[dict]:
    """A central disc (alpha -0.8) and an offset Gaussian blob (alpha +0.5)."""
    # 180 arcsec away: flux apertures (radius + 2 beam FWHM at the lowest
    # frequency) must not overlap, or each component picks up the other's flux
    blob_ra, blob_dec = offset_position(ra0, dec0, -150.0, 100.0)
    return [
        {
            "id": "disc",
            "kind": "extended",
            "shape": "disc",
            "ra_deg": ra0,
            "dec_deg": dec0,
            "flux_jy": 1.0,
            "radius_arcsec": 40.0,
            "aperture_arcsec": 40.0,
            "ref_freq_hz": ref_freq_hz,
            "alpha": -0.8,
            "primary_beam": primary_beam,
        },
        {
            "id": "blob",
            "kind": "extended",
            "shape": "gaussian",
            "ra_deg": blob_ra,
            "dec_deg": blob_dec,
            "flux_jy": 0.4,
            "major_arcsec": 24.0,
            "minor_arcsec": 16.0,
            "pa_deg": 30.0,
            "aperture_arcsec": 24.0,
            "ref_freq_hz": ref_freq_hz,
            "alpha": 0.5,
            "primary_beam": primary_beam,
        },
    ]


def _render(w: WCS, n: int, comp: dict) -> np.ndarray:
    shape = comp["shape"]
    if shape == "disc":
        return render_disc(w, n, comp)
    if shape == "ring":
        return render_ring(w, n, comp)
    return render_gaussian(w, n, comp)


def write_continuum_i_alpha(
    out: Path, ra0: float, dec0: float, comps: list[dict], cell: float, n: int
) -> tuple[Path, Path]:
    """Stokes I (Jy/pixel) and alpha maps at each component's reference."""
    w = sky_wcs(ra0, dec0, cell, n)
    planes = [_render(w, n, c) for c in comps]
    stokes = np.sum(planes, axis=0)
    # alpha follows whichever component dominates each pixel
    dominant = np.argmax(planes, axis=0)
    alpha = np.asarray([c["alpha"] for c in comps])[dominant]
    return (
        write_image(out / "continuum_i.fits", stokes, w, "Jy/pixel"),
        write_image(out / "continuum_alpha.fits", alpha, w, ""),
    )


# --------------------------------------------------------------------------- #
# static Stokes I map with structure
# --------------------------------------------------------------------------- #


def structured_components(ra0: float, dec0: float) -> list[dict]:
    """A ring, an elongated Gaussian lobe and a compact knot (flat spectrum)."""
    lobe_ra, lobe_dec = offset_position(ra0, dec0, 70.0, -40.0)
    knot_ra, knot_dec = offset_position(ra0, dec0, -55.0, 35.0)
    common = {"kind": "structure", "ref_freq_hz": 1.0e9, "alpha": 0.0}
    return [
        {
            **common,
            "id": "ring",
            "shape": "ring",
            "ra_deg": ra0,
            "dec_deg": dec0,
            "flux_jy": 0.6,
            "radius_arcsec": 45.0,
            "width_arcsec": 12.0,
        },
        {
            **common,
            "id": "lobe",
            "shape": "gaussian",
            "ra_deg": lobe_ra,
            "dec_deg": lobe_dec,
            "flux_jy": 0.3,
            "major_arcsec": 40.0,
            "minor_arcsec": 14.0,
            "pa_deg": 120.0,
        },
        {
            **common,
            "id": "knot",
            "shape": "gaussian",
            "ra_deg": knot_ra,
            "dec_deg": knot_dec,
            "flux_jy": 0.15,
            "major_arcsec": 6.0,
            "minor_arcsec": 6.0,
            "pa_deg": 0.0,
        },
    ]


def write_static_stokes(
    out: Path, ra0: float, dec0: float, comps: list[dict], cell: float, n: int
) -> tuple[Path, dict]:
    """Write the Stokes I map and return the aggregate component describing it."""
    w = sky_wcs(ra0, dec0, cell, n)
    stokes = np.sum([_render(w, n, c) for c in comps], axis=0)
    path = write_image(out / "static_stokes_i.fits", stokes, w, "Jy/pixel")
    aggregate = {
        "id": "stokes-map",
        "kind": "extended",
        "shape": "map",
        "ra_deg": ra0,
        "dec_deg": dec0,
        "flux_jy": float(sum(c["flux_jy"] for c in comps)),
        "aperture_arcsec": 110.0,
        "ref_freq_hz": 1.0e9,
        "alpha": 0.0,
        "primary_beam": True,
        "model_path": str(path),
        "parts": [c["id"] for c in comps],
    }
    return path, aggregate


# --------------------------------------------------------------------------- #
# CASA Taylor terms
# --------------------------------------------------------------------------- #


def write_taylor_terms(
    out: Path,
    ra0: float,
    dec0: float,
    comp: dict,
    cell: float,
    n: int,
) -> tuple[Path, Path]:
    """CASA images tt0 = I(ref) and tt1 = alpha * tt0 of one component.

    The FITS files carry CASA's axis order (RA, DEC, STOKES, FREQ) and are
    converted with ``casatasks.importfits``.
    """
    from casatasks import importfits

    w2 = sky_wcs(ra0, dec0, cell, n)
    tt0 = _render(w2, n, comp)
    paths = []
    for term, plane in (("tt0", tt0), ("tt1", tt0 * comp["alpha"])):
        header = w2.to_header()
        header["NAXIS"] = 4
        header["CTYPE3"], header["CRVAL3"], header["CDELT3"] = "STOKES", 1.0, 1.0
        header["CRPIX3"], header["CUNIT3"] = 1.0, ""
        header["CTYPE4"], header["CRVAL4"] = "FREQ", comp["ref_freq_hz"]
        # like tclean, the single Taylor channel spans the band; a narrow
        # channel leaves CASA ft no frequency overlap with the data
        header["CDELT4"], header["CRPIX4"], header["CUNIT4"] = 2.0e9, 1.0, "Hz"
        header["BUNIT"] = "Jy/pixel"
        fits_path = out / f"taylor.{term}.fits"
        fits.writeto(
            fits_path,
            plane[np.newaxis, np.newaxis].astype(np.float32),
            header,
            overwrite=True,
        )
        image_path = out / f"taylor.model.{term}"
        importfits(fitsimage=str(fits_path), imagename=str(image_path), overwrite=True)
        paths.append(image_path)
    return paths[0], paths[1]


# --------------------------------------------------------------------------- #
# spectral-line cube
# --------------------------------------------------------------------------- #


def line_components(
    ra0: float, dec0: float, band_centre_hz: float, channel_hz: float
) -> list[dict]:
    """Two Gaussian clouds whose lines sit below and above the band centre.

    Opposite offsets make a reversed or shifted frequency axis visible.
    """
    ra_b, dec_b = offset_position(ra0, dec0, 80.0, 50.0)
    base = {"kind": "line", "pa_deg": 0.0, "primary_beam": True}
    return [
        {
            **base,
            "id": "line-low",
            "ra_deg": ra0,
            "dec_deg": dec0,
            "major_arcsec": 10.0,
            "minor_arcsec": 10.0,
            "aperture_arcsec": 20.0,
            "line_centre_hz": band_centre_hz - 6.5 * channel_hz,
            "line_sigma_hz": 1.5 * channel_hz,
            "peak_jy": 0.5,
        },
        {
            **base,
            "id": "line-high",
            "ra_deg": ra_b,
            "dec_deg": dec_b,
            "major_arcsec": 8.0,
            "minor_arcsec": 8.0,
            "aperture_arcsec": 16.0,
            "line_centre_hz": band_centre_hz + 8.5 * channel_hz,
            "line_sigma_hz": 1.0 * channel_hz,
            "peak_jy": 0.3,
        },
    ]


def write_line_cube(
    out: Path,
    ra0: float,
    dec0: float,
    comps: list[dict],
    cell: float,
    n: int,
    freqs_hz: np.ndarray,
) -> Path:
    """Jy/pixel cube (RA, DEC, FREQ) on a finer spectral grid than the MS."""
    w2 = sky_wcs(ra0, dec0, cell, n)
    cube = np.zeros((freqs_hz.size, n, n), dtype=np.float64)
    for c in comps:
        spatial = render_gaussian(w2, n, c, flux=1.0)
        spectrum = c["peak_jy"] * np.exp(
            -0.5 * ((freqs_hz - c["line_centre_hz"]) / c["line_sigma_hz"]) ** 2
        )
        cube += spectrum[:, None, None] * spatial[None]
    header = w2.to_header()
    header["NAXIS"] = 3
    header["CTYPE3"], header["CUNIT3"] = "FREQ", "Hz"
    header["CRVAL3"], header["CRPIX3"] = float(freqs_hz[0]), 1.0
    header["CDELT3"] = float(freqs_hz[1] - freqs_hz[0])
    header["SPECSYS"] = "TOPOCENT"
    header["BUNIT"] = "Jy/pixel"
    path = out / "line_cube.fits"
    fits.writeto(path, cube.astype(np.float32), header, overwrite=True)
    return path
