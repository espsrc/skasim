"""tests/test_primary_beam.py"""

import math

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord

from skasim.primary_beam import (
    GaussianStationBeam,
    angular_separation_deg,
    antenna_beam,
)


def _oskar_field_pattern(theta_deg, field_fwhm_deg, ref_hz, freq_hz):
    """Independent transcription of oskar_station_beam_gaussian."""
    fwhm_rad = math.radians(field_fwhm_deg * ref_hz / freq_hz)
    std = math.sin(fwhm_rad) / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    l2m2 = math.sin(math.radians(theta_deg)) ** 2
    return math.exp(-l2m2 / (2.0 * std**2))


def test_antenna_beam_power_fwhm_is_1p25_lambda_over_d():
    """The run beam's power FWHM is 1.25 lambda/D at the reference frequency."""
    beam = antenna_beam(dish_diameter_m=13.5, ref_freq_hz=1.284e9)

    wavelength_m = 299_792_458.0 / 1.284e9
    expected_deg = math.degrees(1.25 * wavelength_m / 13.5)
    assert beam.power_fwhm_deg(1.284e9) == pytest.approx(expected_deg, rel=1e-9)
    assert beam.power_response(expected_deg / 2.0, 1.284e9) == pytest.approx(0.5)


def test_antenna_beam_gives_oskar_the_field_fwhm():
    """OSKAR takes the field (voltage) FWHM, about sqrt(2) x the power FWHM."""
    beam = antenna_beam(dish_diameter_m=15.0, ref_freq_hz=1.4e9)
    params = beam.oskar_params()

    power = beam.power_fwhm_deg(1.4e9)
    assert params["station_type"] == "Gaussian beam"
    assert params["gauss_ref_freq_hz"] == 1.4e9
    assert params["gauss_beam_fwhm_deg"] == pytest.approx(
        math.sqrt(2.0) * power, rel=1e-4
    )


@pytest.mark.parametrize("power_fwhm_deg", [0.01, 1.0, 10.0, 30.0])
def test_from_power_fwhm_round_trips_exactly(power_fwhm_deg):
    beam = GaussianStationBeam.from_power_fwhm(power_fwhm_deg, ref_freq_hz=1e9)

    assert beam.power_fwhm_deg(1e9) == pytest.approx(power_fwhm_deg, rel=1e-12)


@pytest.mark.parametrize("power_fwhm_deg", [45.0, 340.0, 0.0, -1.0])
def test_from_power_fwhm_rejects_beams_outside_oskar_domain(power_fwhm_deg):
    """The field FWHM must stay below 90 deg; 340 deg must not alias to 20 deg."""
    with pytest.raises(ValueError, match="outside OSKAR"):
        GaussianStationBeam.from_power_fwhm(power_fwhm_deg, ref_freq_hz=1e9)


def test_beam_rejects_channels_where_the_field_fwhm_passes_90_deg():
    """Below that frequency the beam would narrow as the frequency falls."""
    beam = GaussianStationBeam(field_fwhm_deg=60.0, ref_freq_hz=1e9)

    assert beam.min_valid_freq_hz() == pytest.approx(1e9 * 60.0 / 90.0)
    beam.check_frequency(0.7e9)
    with pytest.raises(ValueError, match="not valid"):
        beam.check_frequency(0.6e9)
    with pytest.raises(ValueError, match="not valid"):
        beam.power_response(1.0, 0.6e9)


def test_run_simulation_rejects_a_band_outside_the_beam(tmp_path, monkeypatch):
    """The lowest channel is checked before OSKAR runs."""
    from types import SimpleNamespace

    import skasim.pipeline as pipeline
    from skasim.config import ObsConfig, SimConfig

    monkeypatch.setattr(pipeline, "require_karabo_module", lambda name: None)
    monkeypatch.setattr(
        pipeline,
        "run_beam",
        lambda telescope, freq: GaussianStationBeam(80.0, freq.to("Hz").value),
    )
    config = SimConfig(
        output_dir=str(tmp_path / "run"),
        observation=ObsConfig(frequency_mhz=100.0, bandwidth_mhz=40.0, n_channels=4),
    )
    ctx = SimpleNamespace(config=config, visibility_path=tmp_path / "vis.MS")

    with pytest.raises(ValueError, match="not valid at 85 MHz"):
        pipeline.run_simulation(ctx, None, None, None, None)


def test_antenna_beam_records_its_rule():
    record = antenna_beam(dish_diameter_m=13.5, ref_freq_hz=1e9).as_dict()

    assert record["dish_diameter_m"] == 13.5
    assert record["power_fwhm_rule"] == "1.25 lambda/D at ref_freq_hz"


@pytest.mark.parametrize("freq_hz", [0.9e9, 1.4e9, 2.1e9])
@pytest.mark.parametrize("theta_deg", [0.0, 0.1, 0.4, 0.9, 2.0])
def test_power_response_is_square_of_oskar_field_pattern(theta_deg, freq_hz):
    """Visibilities see E_p * conj(E_q) = E^2 for identical stations."""
    beam = GaussianStationBeam(field_fwhm_deg=1.5, ref_freq_hz=1.4e9)

    expected = _oskar_field_pattern(theta_deg, 1.5, 1.4e9, freq_hz) ** 2

    assert beam.power_response(theta_deg, freq_hz) == pytest.approx(expected)


def test_power_response_is_one_at_phase_centre():
    beam = GaussianStationBeam(field_fwhm_deg=0.5, ref_freq_hz=1e9)

    assert beam.power_response(0.0, 1.3e9) == pytest.approx(1.0)


def test_power_fwhm_is_field_fwhm_over_root_two():
    beam = GaussianStationBeam(field_fwhm_deg=1.0, ref_freq_hz=1.4e9)

    fwhm = beam.power_fwhm_deg(1.4e9)

    assert fwhm == pytest.approx(1.0 / math.sqrt(2.0), rel=1e-4)
    assert beam.power_response(fwhm / 2.0, 1.4e9) == pytest.approx(0.5)


def test_power_fwhm_scales_inversely_with_frequency():
    beam = GaussianStationBeam(field_fwhm_deg=0.4, ref_freq_hz=1.0e9)

    ratio = beam.power_fwhm_deg(1.0e9) / beam.power_fwhm_deg(2.0e9)

    assert ratio == pytest.approx(2.0, rel=1e-4)


def test_power_response_vectorises_over_arrays():
    beam = GaussianStationBeam(field_fwhm_deg=1.0, ref_freq_hz=1e9)
    theta = np.linspace(0.0, 1.0, 11).reshape(11, 1)

    response = beam.power_response(theta, 1e9)

    assert response.shape == (11, 1)
    assert np.all(np.diff(response[:, 0]) < 0)


def test_beam_provenance_record():
    record = GaussianStationBeam(field_fwhm_deg=1.0, ref_freq_hz=1e9).as_dict()

    assert record["model"] == "oskar_gaussian_station_beam"
    assert record["field_fwhm_deg"] == 1.0
    assert record["power_fwhm_deg_at_ref"] == pytest.approx(1.0 / math.sqrt(2.0), 1e-4)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"field_fwhm_deg": 0.0, "ref_freq_hz": 1e9},
        {"field_fwhm_deg": 90.0, "ref_freq_hz": 1e9},
        {"field_fwhm_deg": 1.0, "ref_freq_hz": -1.0},
    ],
)
def test_beam_rejects_non_positive_parameters(kwargs):
    with pytest.raises(ValueError):
        GaussianStationBeam(**kwargs)


def test_angular_separation_matches_astropy():
    rng = np.random.default_rng(1)
    ra = rng.uniform(0, 360, 50)
    dec = rng.uniform(-89, 89, 50)
    centre = SkyCoord(232.85 * u.deg, 35.56 * u.deg)

    sep = angular_separation_deg(ra, dec, centre.ra.deg, centre.dec.deg)
    expected = SkyCoord(ra * u.deg, dec * u.deg).separation(centre).deg

    np.testing.assert_allclose(sep, expected, atol=1e-10)
