"""Minimal tests of SEFD-based noise injection (experimental feature).

The measurement set is replaced by an in-memory stand-in for a casacore table,
so these tests run without python-casacore. They check the radiometer equation,
the injected noise level, the WEIGHT/SIGMA rewrite and seeding.
"""

import json
from pathlib import Path

import numpy as np
import pytest

import skasim.noise as noise
from skasim.noise import (
    compute_baseline_sigma,
    inject_noise,
    load_sefd_file,
    sefd_values,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class _FakeTable:
    """Just enough of casacore.tables.table for inject_noise."""

    def __init__(self, columns):
        self.columns = columns

    def __call__(self, path, readonly=True, ack=False):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def colnames(self):
        return list(self.columns)

    def nrows(self):
        return len(self.columns["ANTENNA1"])

    def getcell(self, name, row):
        return self.columns[name][row]

    def getcol(self, name, startrow=0, nrow=-1):
        end = None if nrow < 0 else startrow + nrow
        return self.columns[name][startrow:end].copy()

    def putcol(self, name, value, startrow=0, nrow=-1):
        self.columns[name][startrow : startrow + len(value)] = value


def _fake_ms(n_per_baseline=600, interval_s=8.0, n_channels=4, n_corr=2, spectrum=True):
    """Three antennas, cross-correlations only, DATA all zero."""
    baselines = [(0, 1), (0, 2), (1, 2)]
    ant1 = np.repeat([b[0] for b in baselines], n_per_baseline)
    ant2 = np.repeat([b[1] for b in baselines], n_per_baseline)
    n_rows = len(ant1)
    columns = {
        "ANTENNA1": ant1,
        "ANTENNA2": ant2,
        "INTERVAL": np.full(n_rows, interval_s),
        "DATA": np.zeros((n_rows, n_channels, n_corr), dtype=np.complex128),
        "WEIGHT": np.ones((n_rows, n_corr)),
        "SIGMA": np.ones((n_rows, n_corr)),
    }
    if spectrum:
        columns["WEIGHT_SPECTRUM"] = np.ones((n_rows, n_channels, n_corr))
    return _FakeTable(columns)


def _antennas(*sefds):
    return [{"name": f"A{i}", "sefd_jy": float(s)} for i, s in enumerate(sefds)]


def _radiometer_sigma(sefd_p, sefd_q, eta_c, t_s, dnu_hz):
    return np.sqrt(sefd_p * sefd_q / (2.0 * t_s * dnu_hz)) / eta_c


# --------------------------------------------------------------------------- #
# SEFD tables
# --------------------------------------------------------------------------- #


def test_load_sefd_file_returns_ordered_antennas(tmp_path):
    path = tmp_path / "sefd.json"
    path.write_text(
        json.dumps(
            {
                "antennas": [
                    {"name": "a", "sefd_jy": 350},
                    {"name": "b", "sefd_jy": 175.5},
                ]
            }
        )
    )

    antennas = load_sefd_file(path)

    assert antennas == [
        {"name": "a", "sefd_jy": 350.0},
        {"name": "b", "sefd_jy": 175.5},
    ]
    np.testing.assert_array_equal(sefd_values(antennas), [350.0, 175.5])


@pytest.mark.parametrize(
    "content, message",
    [
        ({"antennas": []}, "empty"),
        ({"stations": []}, "missing required 'antennas'"),
        ({"antennas": [{"name": "a"}]}, "missing 'name' or 'sefd_jy'"),
        ({"antennas": [{"name": "a", "sefd_jy": 0}]}, "positive number"),
        ([1, 2], "JSON object"),
    ],
)
def test_load_sefd_file_rejects_malformed_tables(tmp_path, content, message):
    path = tmp_path / "sefd.json"
    path.write_text(json.dumps(content))
    with pytest.raises(ValueError, match=message):
        load_sefd_file(path)


def test_load_sefd_file_reports_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="SEFD file not found"):
        load_sefd_file(tmp_path / "missing.json")


def test_example_sefd_tables_load():
    """The example tables in data/sefd/ are well-formed (values not validated)."""
    tables = sorted((REPO_ROOT / "data" / "sefd").glob("*.json"))
    assert tables
    for path in tables:
        assert load_sefd_file(path), path.name


# --------------------------------------------------------------------------- #
# radiometer equation
# --------------------------------------------------------------------------- #


def test_compute_baseline_sigma_follows_the_radiometer_equation():
    sefd = np.array([100.0, 400.0])

    sigma = compute_baseline_sigma(sefd, eta_c=0.88, t_int_s=8.0, delta_nu_hz=1e6)

    expected = _radiometer_sigma(100.0, 400.0, 0.88, 8.0, 1e6)
    assert sigma[(0, 1)] == pytest.approx(expected)
    assert sigma[(1, 0)] == sigma[(0, 1)]
    assert sigma[(1, 1)] == pytest.approx(_radiometer_sigma(400, 400, 0.88, 8.0, 1e6))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"eta_c": 0.0, "t_int_s": 1.0, "delta_nu_hz": 1.0},
        {"eta_c": 1.0, "t_int_s": 0.0, "delta_nu_hz": 1.0},
        {"eta_c": 1.0, "t_int_s": 1.0, "delta_nu_hz": -1.0},
    ],
)
def test_compute_baseline_sigma_rejects_non_positive_inputs(kwargs):
    with pytest.raises(ValueError, match="must be positive"):
        compute_baseline_sigma(np.array([1.0, 1.0]), **kwargs)


# --------------------------------------------------------------------------- #
# injection into a measurement set
# --------------------------------------------------------------------------- #


def test_inject_noise_matches_radiometer_sigma_and_rewrites_weights(monkeypatch):
    """Injected noise has the per-baseline sigma; WEIGHT=1/sigma^2, SIGMA=sigma."""
    ms = _fake_ms()
    monkeypatch.setattr(noise, "require_casacore", lambda: ms)
    sefds = (100.0, 400.0, 900.0)
    eta_c, interval_s, dnu_hz = 0.88, 8.0, 1e6

    # small chunks so the chunked read/write path is exercised
    summary = inject_noise(
        "fake.ms",
        _antennas(*sefds),
        delta_nu_hz=dnu_hz,
        eta_c=eta_c,
        chunk_rows=250,
        random_seed=1,
    )

    columns = ms.columns
    for a1, a2 in [(0, 1), (0, 2), (1, 2)]:
        rows = (columns["ANTENNA1"] == a1) & (columns["ANTENNA2"] == a2)
        expected = _radiometer_sigma(sefds[a1], sefds[a2], eta_c, interval_s, dnu_hz)
        data = columns["DATA"][rows]
        # real and imaginary parts each have standard deviation sigma
        assert np.std(data.real) == pytest.approx(expected, rel=0.05)
        assert np.std(data.imag) == pytest.approx(expected, rel=0.05)
        assert abs(np.mean(data.real)) < 0.1 * expected
        np.testing.assert_allclose(columns["SIGMA"][rows], expected)
        np.testing.assert_allclose(columns["WEIGHT"][rows], 1.0 / expected**2)
        np.testing.assert_allclose(columns["WEIGHT_SPECTRUM"][rows], 1.0 / expected**2)

    assert summary["n_rows"] == 1800
    assert summary["weight_spectrum_updated"] is True
    assert summary["min_sigma_jy"] == pytest.approx(
        _radiometer_sigma(100.0, 400.0, eta_c, interval_s, dnu_hz)
    )
    assert summary["max_sigma_jy"] == pytest.approx(
        _radiometer_sigma(400.0, 900.0, eta_c, interval_s, dnu_hz)
    )


def test_inject_noise_adds_to_existing_data(monkeypatch):
    """Noise is added to the model visibilities, not written over them."""
    ms = _fake_ms(spectrum=False)
    ms.columns["DATA"][:] = 5.0 + 0j
    monkeypatch.setattr(noise, "require_casacore", lambda: ms)

    summary = inject_noise("fake.ms", _antennas(1, 1, 1), 1e6, random_seed=3)

    assert np.mean(ms.columns["DATA"].real) == pytest.approx(5.0, abs=1e-3)
    assert summary["weight_spectrum_updated"] is False


def test_inject_noise_is_reproducible_with_a_seed(monkeypatch):
    draws = []
    for seed in (7, 7, 8):
        ms = _fake_ms(n_per_baseline=20)
        monkeypatch.setattr(noise, "require_casacore", lambda ms=ms: ms)
        inject_noise("fake.ms", _antennas(100, 100, 100), 1e6, random_seed=seed)
        draws.append(ms.columns["DATA"])

    np.testing.assert_array_equal(draws[0], draws[1])
    assert not np.allclose(draws[0], draws[2])


def test_inject_noise_rejects_a_table_with_too_few_antennas(monkeypatch):
    ms = _fake_ms(n_per_baseline=2)
    monkeypatch.setattr(noise, "require_casacore", lambda: ms)

    with pytest.raises(ValueError, match="antenna index 2.*only has 2 antennas"):
        inject_noise("fake.ms", _antennas(100, 100), 1e6)
    assert not ms.columns["DATA"].any()
