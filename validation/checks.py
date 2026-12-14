"""Measurements and comparisons used by the end-to-end validation suite.

Everything here is pure numpy/scipy/astropy and independent of skasim's own
science code, so a bug in skasim cannot move the expected values together with
the measured ones. Unit tests live in ``tests/test_validation_checks.py``.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Optional, Sequence

import numpy as np
from scipy.optimize import curve_fit

FWHM_TO_SIGMA = 1.0 / (2.0 * math.sqrt(2.0 * math.log(2.0)))

# dish diameters (m) of the telescopes the suite uses, from the array
# documentation; the validator must not read them from skasim or Karabo
DISH_DIAMETER_M = {"MEERKAT": 13.5, "VLA": 25.0}

PASS, FAIL = "PASS", "FAIL"


# --------------------------------------------------------------------------- #
# results
# --------------------------------------------------------------------------- #


@dataclass
class CheckResult:
    """One line of the validation report."""

    name: str
    status: str
    measured: Optional[float] = None
    expected: Optional[float] = None
    tolerance: str = ""
    unit: str = ""
    detail: str = ""
    level: str = "science"  # "run", "outputs" or "science"

    def as_dict(self) -> dict:
        return asdict(self)


def compare_relative(
    name: str, measured: float, expected: float, rel_tol: float, unit: str = ""
) -> CheckResult:
    """PASS when ``|measured - expected| <= rel_tol * |expected|``."""
    ok = (
        np.isfinite(measured)
        and np.isfinite(expected)
        and abs(measured - expected) <= rel_tol * abs(expected)
    )
    return CheckResult(
        name,
        PASS if ok else FAIL,
        float(measured),
        float(expected),
        f"±{rel_tol:.0%}",
        unit,
    )


def compare_absolute(
    name: str, measured: float, expected: float, abs_tol: float, unit: str = ""
) -> CheckResult:
    """PASS when ``|measured - expected| <= abs_tol``."""
    ok = (
        np.isfinite(measured)
        and np.isfinite(expected)
        and abs(measured - expected) <= abs_tol
    )
    return CheckResult(
        name,
        PASS if ok else FAIL,
        float(measured),
        float(expected),
        f"±{abs_tol:g}",
        unit,
    )


def compare_at_most(
    name: str, measured: float, limit: float, unit: str = ""
) -> CheckResult:
    """PASS when ``measured <= limit``."""
    ok = bool(np.isfinite(measured) and measured <= limit)
    return CheckResult(
        name, PASS if ok else FAIL, float(measured), float(limit), f"≤{limit:.3g}", unit
    )


def compare_at_least(
    name: str, measured: float, limit: float, unit: str = ""
) -> CheckResult:
    """PASS when ``measured >= limit``."""
    ok = bool(np.isfinite(measured) and measured >= limit)
    return CheckResult(
        name, PASS if ok else FAIL, float(measured), float(limit), f"≥{limit:.3g}", unit
    )


# --------------------------------------------------------------------------- #
# primary beam and expected fluxes
# --------------------------------------------------------------------------- #


def expected_field_fwhm_deg(telescope: str, centre_freq_hz: float) -> float:
    """Field FWHM skasim's contract gives the run beam.

    The run beam's power-pattern FWHM is 1.25 lambda/D at the band centre,
    whatever the imaging fields of view. OSKAR takes the field (voltage) FWHM
    F; its power pattern exp(-sin^2(theta) / sigma^2), with
    sigma = sin(F) / (2 sqrt(2 ln 2)), halves at sin(theta) = sigma sqrt(ln 2),
    so sin(F) = 2 sqrt(2) sin(power FWHM / 2).
    """
    diameter = DISH_DIAMETER_M[telescope.upper()]
    wavelength = 299_792_458.0 / centre_freq_hz
    power_fwhm_rad = 1.25 * wavelength / diameter
    return math.degrees(math.asin(2.0 * math.sqrt(2.0) * math.sin(power_fwhm_rad / 2)))


def gaussian_power_response(
    separation_deg, freq_hz: float, field_fwhm_deg: float, ref_freq_hz: float
) -> np.ndarray:
    """Power attenuation of OSKAR's ``Gaussian beam`` station type.

    The FWHM parameter describes the field pattern, which scales as
    ``ref_freq / freq``; visibilities see its square.
    """
    sigma = math.sin(math.radians(field_fwhm_deg * ref_freq_hz / freq_hz))
    sigma *= FWHM_TO_SIGMA
    sin_theta = np.sin(np.radians(np.asarray(separation_deg, dtype=float)))
    return np.exp(-(sin_theta**2) / sigma**2)


def power_law(freq_hz, flux_jy: float, ref_freq_hz: float, alpha: float):
    """``S(nu) = S_ref (nu / nu_ref) ** alpha``."""
    return flux_jy * (np.asarray(freq_hz, dtype=float) / ref_freq_hz) ** alpha


def mfs_flux(
    fluxes: Sequence[float],
    ms_freqs_hz: Sequence[float],
    outputs: Optional[Sequence[tuple[float, float, float]]],
) -> float:
    """Flux a WSClean MFS image should show, from per-MS-channel fluxes.

    WSClean images each output channel from the MS channels inside its band and
    combines the output channels into the MFS image weighted by their imaging
    weight (``WSCIMGWG``). ``outputs`` lists ``(centre_hz, width_hz, weight)``
    per output channel; without it every MS channel counts equally.
    """
    fluxes = np.asarray(fluxes, dtype=float)
    if not outputs:
        return float(np.mean(fluxes))
    freqs = np.asarray(ms_freqs_hz, dtype=float)
    total = weight_sum = 0.0
    for centre, width, weight in outputs:
        lo, hi = centre - abs(width) / 2.0, centre + abs(width) / 2.0
        inside = (freqs >= lo) & (freqs < hi)
        if not inside.any():
            raise ValueError(
                f"no MS channel inside the output channel {centre / 1e6:.6g} MHz"
            )
        total += weight * float(np.mean(fluxes[inside]))
        weight_sum += weight
    return total / weight_sum


def channel_centres_hz(centre_mhz: float, bandwidth_mhz: float, n: int) -> np.ndarray:
    """Centres of ``n`` equal channels spanning the band."""
    width = bandwidth_mhz / n
    start = centre_mhz - bandwidth_mhz / 2.0
    return (start + (np.arange(n) + 0.5) * width) * 1e6


def angular_separation_deg(ra_deg, dec_deg, ra0_deg, dec0_deg):
    """Great-circle separation in degrees (haversine)."""
    ra, dec = np.radians(ra_deg), np.radians(dec_deg)
    ra0, dec0 = np.radians(ra0_deg), np.radians(dec0_deg)
    h = (
        np.sin((dec - dec0) / 2) ** 2
        + np.cos(dec) * np.cos(dec0) * np.sin((ra - ra0) / 2) ** 2
    )
    return np.degrees(2 * np.arcsin(np.sqrt(h)))


# --------------------------------------------------------------------------- #
# image measurements
# --------------------------------------------------------------------------- #


def beam_area_pixels(bmaj_deg: float, bmin_deg: float, cell_deg: float) -> float:
    """Area of a Gaussian restoring beam in pixels."""
    return (
        2.0
        * math.pi
        * (bmaj_deg * FWHM_TO_SIGMA)
        * (bmin_deg * FWHM_TO_SIGMA)
        / (cell_deg**2)
    )


def _gauss2d(coords, amp, x0, y0, sx, sy, theta, offset):
    x, y = coords
    ct, st = math.cos(theta), math.sin(theta)
    xr = (x - x0) * ct + (y - y0) * st
    yr = -(x - x0) * st + (y - y0) * ct
    return amp * np.exp(-0.5 * ((xr / sx) ** 2 + (yr / sy) ** 2)) + offset


@dataclass
class GaussianFit:
    """Elliptical Gaussian fitted to an image cut-out, in pixel units."""

    amplitude: float
    x: float
    y: float
    sigma_x: float
    sigma_y: float
    theta: float
    offset: float
    ok: bool = True
    message: str = ""
    extras: dict = field(default_factory=dict)

    def integrated_flux(self, beam_area_pix: float) -> float:
        """Integrated flux (Jy) of the fitted component in a Jy/beam image."""
        area = 2.0 * math.pi * abs(self.sigma_x * self.sigma_y)
        return self.amplitude * area / beam_area_pix


def fit_gaussian(
    image: np.ndarray, x_guess: float, y_guess: float, half_box: int, sigma_guess: float
) -> GaussianFit:
    """Fit an elliptical Gaussian plus constant in a box around a position.

    ``image`` is indexed ``[y, x]``; positions are 0-based pixel coordinates.
    """
    ny, nx = image.shape
    xc, yc = int(round(x_guess)), int(round(y_guess))
    x0, x1 = max(0, xc - half_box), min(nx, xc + half_box + 1)
    y0, y1 = max(0, yc - half_box), min(ny, yc + half_box + 1)
    cut = np.asarray(image[y0:y1, x0:x1], dtype=float)
    if cut.size < 16 or not np.isfinite(cut).all():
        return GaussianFit(*(np.nan,) * 7, ok=False, message="cut-out unusable")
    yy, xx = np.mgrid[y0:y1, x0:x1]
    peak_y, peak_x = np.unravel_index(np.argmax(cut), cut.shape)
    p0 = [
        float(cut.max()),
        float(xx[peak_y, peak_x]),
        float(yy[peak_y, peak_x]),
        sigma_guess,
        sigma_guess,
        0.0,
        0.0,
    ]
    try:
        popt, _ = curve_fit(
            _gauss2d, (xx.ravel(), yy.ravel()), cut.ravel(), p0=p0, maxfev=20000
        )
    except (RuntimeError, ValueError) as exc:
        return GaussianFit(*(np.nan,) * 7, ok=False, message=str(exc))
    fit = GaussianFit(*(float(v) for v in popt))
    inside = x0 <= fit.x < x1 and y0 <= fit.y < y1
    if not inside or fit.amplitude <= 0:
        fit.ok = False
        fit.message = "fit converged outside the cut-out or with negative amplitude"
    return fit


def circular_mask(shape, x0: float, y0: float, radius_pix: float) -> np.ndarray:
    """Boolean mask of pixels whose centres lie within ``radius_pix``."""
    yy, xx = np.indices(shape)
    return (xx - x0) ** 2 + (yy - y0) ** 2 <= radius_pix**2


def aperture_flux(image: np.ndarray, mask: np.ndarray, beam_area_pix: float) -> float:
    """Integrated flux (Jy) inside ``mask`` of a Jy/beam image."""
    return float(np.nansum(image[mask]) / beam_area_pix)


def robust_rms(values: np.ndarray) -> float:
    """Standard deviation estimated from the median absolute deviation."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    return float(1.4826 * np.median(np.abs(v - np.median(v))))


def fit_spectral_index(freqs_hz: Sequence[float], fluxes: Sequence[float]) -> float:
    """Least-squares slope of ``log S`` against ``log nu``."""
    f = np.asarray(freqs_hz, dtype=float)
    s = np.asarray(fluxes, dtype=float)
    good = np.isfinite(s) & (s > 0)
    if good.sum() < 2:
        return float("nan")
    slope, _ = np.polyfit(np.log(f[good]), np.log(s[good]), 1)
    return float(slope)


def line_summary(freqs_hz: Sequence[float], spectrum: Sequence[float]) -> dict:
    """Peak frequency and integrated flux (Jy Hz) of a sampled spectrum."""
    f = np.asarray(freqs_hz, dtype=float)
    s = np.asarray(spectrum, dtype=float)
    order = np.argsort(f)
    f, s = f[order], s[order]
    width = float(np.median(np.abs(np.diff(f)))) if f.size > 1 else 0.0
    return {
        "peak_freq_hz": float(f[int(np.nanargmax(s))]),
        "integrated_jy_hz": float(np.nansum(s) * width),
        "channel_width_hz": width,
    }


def pearson(a: np.ndarray, b: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    """Pearson correlation of two images, optionally inside ``mask``."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if mask is not None:
        a, b = a[mask], b[mask]
    good = np.isfinite(a) & np.isfinite(b)
    a, b = a[good] - a[good].mean(), b[good] - b[good].mean()
    denom = math.sqrt(float((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / denom) if denom > 0 else float("nan")


def gaussian_kernel(
    bmaj_pix: float, bmin_pix: float, bpa_deg: float, half: int
) -> np.ndarray:
    """Restoring-beam kernel with peak 1 on a ``(2 half + 1)`` square grid.

    ``bpa_deg`` is measured from north through east; the grid has x pointing
    to decreasing RA (east to the left), as in a standard sky image.
    """
    yy, xx = np.mgrid[-half : half + 1, -half : half + 1].astype(float)
    east, north = -xx, yy
    pa = math.radians(bpa_deg)
    major = east * math.sin(pa) + north * math.cos(pa)
    minor = east * math.cos(pa) - north * math.sin(pa)
    sa, sb = bmaj_pix * FWHM_TO_SIGMA, bmin_pix * FWHM_TO_SIGMA
    return np.exp(-0.5 * ((major / sa) ** 2 + (minor / sb) ** 2))


# --------------------------------------------------------------------------- #
# thermal noise
# --------------------------------------------------------------------------- #


def natural_image_rms(
    sefd_a: np.ndarray,
    sefd_b: np.ndarray,
    interval_s: np.ndarray,
    channel_width_hz: float,
    n_channels: int,
    eta_c: float,
) -> float:
    """Stokes I image rms of naturally weighted, dual-polarisation data.

    Each row is one cross-correlation of antennas with SEFDs ``sefd_a`` and
    ``sefd_b`` integrated for ``interval_s``. The radiometer equation gives the
    noise in the real (or imaginary) part of one visibility,
    ``sigma = sqrt(SEFD_a SEFD_b) / (eta_c sqrt(2 dnu t))``. Stokes I averages
    two polarisations, halving the variance, and natural weighting combines
    all samples with inverse-variance weights.
    """
    sigma = np.sqrt(np.asarray(sefd_a) * np.asarray(sefd_b)) / (
        eta_c * np.sqrt(2.0 * channel_width_hz * np.asarray(interval_s))
    )
    inverse_variance = float(np.sum(2.0 / sigma**2)) * n_channels
    return 1.0 / math.sqrt(inverse_variance)
