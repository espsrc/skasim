"""Unit tests for the measurement functions of the end-to-end validation suite.

A broken measurement could make the suite pass when it should fail, so each
function is checked against synthetic data with a known answer.
"""

import math

import numpy as np
import pytest

from validation import checks as ck


def _beam_image(n, x0, y0, flux, bmaj_pix, bmin_pix, extent_pix=0.0):
    """Jy/beam image of a circular Gaussian source convolved with the beam."""
    yy, xx = np.indices((n, n))
    sx = math.hypot(bmaj_pix, extent_pix) * ck.FWHM_TO_SIGMA
    sy = math.hypot(bmin_pix, extent_pix) * ck.FWHM_TO_SIGMA
    beam_sx, beam_sy = bmaj_pix * ck.FWHM_TO_SIGMA, bmin_pix * ck.FWHM_TO_SIGMA
    peak = flux * (beam_sx * beam_sy) / (sx * sy)
    return peak * np.exp(-0.5 * (((xx - x0) / sx) ** 2 + ((yy - y0) / sy) ** 2))


def test_fit_gaussian_recovers_flux_and_position():
    image = _beam_image(64, 30.3, 33.7, 0.25, 5.0, 4.0, extent_pix=3.0)
    fit = ck.fit_gaussian(image, 31, 33, 12, 2.5)
    area = ck.beam_area_pixels(5.0, 4.0, 1.0)
    assert fit.ok
    assert fit.x == pytest.approx(30.3, abs=1e-3)
    assert fit.y == pytest.approx(33.7, abs=1e-3)
    assert fit.integrated_flux(area) == pytest.approx(0.25, rel=1e-3)


def test_fit_gaussian_reports_an_unusable_cutout():
    image = np.zeros((10, 10))
    image[5, 5] = np.nan
    assert not ck.fit_gaussian(image, 5, 5, 4, 1.0).ok


def test_aperture_flux_of_a_point_source():
    image = _beam_image(128, 64, 64, 1.5, 6.0, 6.0)
    mask = ck.circular_mask(image.shape, 64, 64, 20)
    area = ck.beam_area_pixels(6.0, 6.0, 1.0)
    assert ck.aperture_flux(image, mask, area) == pytest.approx(1.5, rel=1e-3)


def test_beam_area_pixels_scales_with_cell():
    assert ck.beam_area_pixels(2.0, 2.0, 2.0) == pytest.approx(
        2 * math.pi * ck.FWHM_TO_SIGMA**2
    )


def test_fit_spectral_index_of_a_power_law():
    freqs = np.array([0.9e9, 1.1e9, 1.3e9, 1.6e9])
    assert ck.fit_spectral_index(freqs, ck.power_law(freqs, 2.0, 1.4e9, -0.8)) == (
        pytest.approx(-0.8)
    )


def test_fit_spectral_index_ignores_non_positive_fluxes():
    assert math.isnan(ck.fit_spectral_index([1e9, 2e9], [1.0, -1.0]))


def test_line_summary_finds_peak_and_integral():
    freqs = 1.42e9 + np.arange(64) * 1e5
    sigma = 2.5e5
    spectrum = 0.4 * np.exp(-0.5 * ((freqs - freqs[20]) / sigma) ** 2)
    line = ck.line_summary(freqs[::-1], spectrum[::-1])
    assert line["peak_freq_hz"] == freqs[20]
    assert line["integrated_jy_hz"] == pytest.approx(
        0.4 * sigma * math.sqrt(2 * math.pi), rel=1e-6
    )


def test_robust_rms_of_gaussian_noise_with_outliers():
    rng = np.random.default_rng(1)
    values = rng.normal(0.0, 3.0, 100_000)
    values[:200] = 1e3
    assert ck.robust_rms(values) == pytest.approx(3.0, rel=0.02)


def test_pearson_identity_and_sign():
    rng = np.random.default_rng(2)
    a = rng.normal(size=(20, 20))
    assert ck.pearson(a, 3 * a + 1) == pytest.approx(1.0)
    assert ck.pearson(a, -a) == pytest.approx(-1.0)


def test_gaussian_kernel_major_axis_follows_position_angle():
    kernel = ck.gaussian_kernel(8.0, 2.0, 0.0, 10)
    # PA 0: major axis north-south (along y)
    assert kernel[10, 10] == 1.0
    assert kernel[14, 10] > kernel[10, 14]
    kernel = ck.gaussian_kernel(8.0, 2.0, 90.0, 10)
    # PA 90: major axis east-west (along x)
    assert kernel[10, 14] > kernel[14, 10]


def test_expected_field_fwhm_gives_a_power_fwhm_of_1p25_lambda_over_d():
    # power FWHM 1.25 lambda / D for MeerKAT (13.5 m) at 1.3 GHz
    power_deg = 1.2234218
    field_deg = ck.expected_field_fwhm_deg("MeerKAT", 1.3e9)
    response = ck.gaussian_power_response(power_deg / 2, 1.3e9, field_deg, 1.3e9)
    assert response == pytest.approx(0.5, rel=1e-6)
    assert field_deg == pytest.approx(math.sqrt(2) * power_deg, rel=1e-3)


def test_gaussian_power_response_halves_near_field_fwhm_over_root_two():
    field_fwhm = 1.2
    sep = np.linspace(0, 1.0, 100_001)
    response = ck.gaussian_power_response(sep, 1.3e9, field_fwhm, 1.3e9)
    half = sep[np.argmin(np.abs(response - 0.5))]
    assert response[0] == 1.0
    assert 2 * half == pytest.approx(field_fwhm / math.sqrt(2), rel=1e-3)


def test_gaussian_power_response_narrows_with_frequency():
    low = ck.gaussian_power_response(0.3, 1.0e9, 1.2, 1.3e9)
    high = ck.gaussian_power_response(0.3, 1.6e9, 1.2, 1.3e9)
    assert high < low


def test_natural_image_rms_matches_the_array_radiometer_equation():
    n_ant, sefd, eta, t, dnu, n_chan = 10, 400.0, 0.9, 8.0, 1e6, 4
    n_times = 15
    pairs = [(i, j) for i in range(n_ant) for j in range(i + 1, n_ant)]
    rows = len(pairs) * n_times
    rms = ck.natural_image_rms(
        np.full(rows, sefd), np.full(rows, sefd), np.full(rows, t), dnu, n_chan, eta
    )
    total_time, bandwidth = n_times * t, n_chan * dnu
    expected = sefd / (
        eta * math.sqrt(2 * n_ant * (n_ant - 1) * total_time * bandwidth)
    )
    assert rms == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize(
    "measured, status", [(1.09, ck.PASS), (0.91, ck.PASS), (1.11, ck.FAIL)]
)
def test_compare_relative_boundaries(measured, status):
    assert ck.compare_relative("x", measured, 1.0, 0.10).status == status


def test_comparisons_fail_on_nan():
    assert ck.compare_relative("x", float("nan"), 1.0, 0.1).status == ck.FAIL
    assert ck.compare_absolute("x", float("nan"), 1.0, 0.1).status == ck.FAIL
    assert ck.compare_at_most("x", float("nan"), 1.0).status == ck.FAIL
    assert ck.compare_at_least("x", float("nan"), 1.0).status == ck.FAIL


def test_mfs_flux_weights_output_channels_like_wsclean():
    """The MFS expectation averages each output channel, then weights them."""
    ms_freqs = np.array([934e6, 1034e6, 1134e6, 1234e6])
    fluxes = np.array([4.0, 2.0, 3.0, 1.0])
    # two output channels of two MS channels each, weighted 1:3
    outputs = [(984e6, 200e6, 1.0), (1184e6, 200e6, 3.0)]

    mfs = ck.mfs_flux(fluxes, ms_freqs, outputs)

    assert mfs == pytest.approx((1.0 * 3.0 + 3.0 * 2.0) / 4.0)


def test_mfs_flux_without_output_channels_is_the_channel_mean():
    """Without WSClean channel weights the MS channels count equally."""
    fluxes = np.array([4.0, 2.0, 3.0, 1.0])
    assert ck.mfs_flux(fluxes, np.arange(4) * 1e8 + 1e9, None) == pytest.approx(2.5)


def test_mfs_flux_of_a_falling_spectrum_drops_with_high_frequency_weight():
    """Weighting towards high frequencies lowers the MFS flux of alpha < 0."""
    ms_freqs = ck.channel_centres_hz(1284.0, 800.0, 8)
    fluxes = ck.power_law(ms_freqs, 1.0, 1.4e9, -0.8)
    centres = [984e6, 1184e6, 1384e6, 1584e6]
    weights = [84199.7, 98339.7, 111751.3, 125664.5]  # WSCIMGWG, continuum_alpha
    outputs = [(c, 200e6, w) for c, w in zip(centres, weights)]

    weighted = ck.mfs_flux(fluxes, ms_freqs, outputs)

    assert weighted < float(np.mean(fluxes))
    assert weighted / float(np.mean(fluxes)) == pytest.approx(0.979, abs=2e-3)


def _channel_image(path, centre_hz, width_hz, weight):
    from astropy.io import fits

    header = fits.Header()
    header["CTYPE1"], header["CTYPE2"] = "RA---SIN", "DEC--SIN"
    header["CDELT1"], header["CDELT2"] = -1e-3, 1e-3
    header["CTYPE3"], header["CRVAL3"], header["CDELT3"] = "FREQ", centre_hz, width_hz
    header["CRPIX3"] = 1.0
    if weight is not None:
        header["WSCIMGWG"] = weight
    fits.writeto(path, np.zeros((1, 1, 4, 4)), header)
    return path


def test_output_channels_are_read_from_wsclean_headers(tmp_path):
    from validation.evaluate import output_channels

    paths = [
        _channel_image(tmp_path / f"c-000{i}-image.fits", c, 200e6, w)
        for i, (c, w) in enumerate([(984e6, 1.0), (1184e6, 3.0)])
    ]

    assert output_channels(paths) == [(984e6, 200e6, 1.0), (1184e6, 200e6, 3.0)]


def test_output_channels_need_every_weight(tmp_path):
    """Without WSCIMGWG on every channel image, fall back to equal weights."""
    from validation.evaluate import output_channels

    paths = [
        _channel_image(tmp_path / "c-0000-image.fits", 984e6, 200e6, 1.0),
        _channel_image(tmp_path / "c-0001-image.fits", 1184e6, 200e6, None),
    ]

    assert output_channels(paths) is None
    assert output_channels([]) is None
