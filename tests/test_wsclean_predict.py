"""Unit tests for the WSClean -predict spectral-cube injection path."""

from pathlib import Path
from types import SimpleNamespace

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales

from skasim.config import ImgConfig
from skasim.loaders.wsclean_predict import (
    MIN_PREDICT_PIXELS,
    build_wsclean_predict_argv,
    format_wsclean_shift,
    inject_spectral_cube_with_wsclean_predict,
    line_flux_report,
    merge_model_data_into_data,
    place_spectral_cube,
    prepare_predict_grid,
    write_per_channel_model_fits,
    wsclean_predict_placement,
)
from skasim.primary_beam import GaussianStationBeam


def _build_spectral_header(n_channels: int = 4, pixels: int = 8) -> fits.Header:
    header = fits.Header()
    header["NAXIS"] = 3
    header["NAXIS1"] = pixels
    header["NAXIS2"] = pixels
    header["NAXIS3"] = n_channels
    header["CTYPE1"] = "RA---SIN"
    header["CRPIX1"] = pixels / 2.0
    header["CRVAL1"] = 10.0
    header["CDELT1"] = -0.05
    header["CUNIT1"] = "deg"
    header["CTYPE2"] = "DEC--SIN"
    header["CRPIX2"] = pixels / 2.0
    header["CRVAL2"] = 20.0
    header["CDELT2"] = 0.05
    header["CUNIT2"] = "deg"
    header["CTYPE3"] = "FREQ"
    header["CRPIX3"] = 1.0
    header["CRVAL3"] = 650e6
    header["CDELT3"] = 12.5e6
    header["CUNIT3"] = "Hz"
    header["BUNIT"] = "Jy/pixel"
    return header


def test_write_per_channel_model_fits_creates_wsclean_named_planes(tmp_path):
    """Per-channel FITS follow the <prefix>-NNNN-model.fits convention."""
    n_channels, pixels = 4, 8
    cube_data = np.ones((n_channels, pixels, pixels), dtype=np.float32)
    header = _build_spectral_header(n_channels=n_channels, pixels=pixels)

    paths = write_per_channel_model_fits(
        cube_data, header, tmp_path, "my-line", freq_axis=3
    )

    assert len(paths) == n_channels
    for i, path in enumerate(paths):
        assert path.name == f"my-line-{i:04d}-model.fits"
        assert path.exists()
        with fits.open(path) as hdul:
            assert hdul[0].data.shape == (1, pixels, pixels)
            assert hdul[0].header["CTYPE3"] == "FREQ"
            assert hdul[0].header["CRVAL3"] == pytest.approx(650e6 + i * 12.5e6)
            assert hdul[0].header["NAXIS3"] == 1
            assert hdul[0].header["BUNIT"] == "Jy/pixel"


def test_write_per_channel_model_fits_converts_ghz_axis_to_hz(tmp_path):
    """A GHz cube gets per-channel frequencies in Hz, not GHz values labelled Hz."""
    n_channels, pixels = 3, 8
    cube_data = np.ones((n_channels, pixels, pixels), dtype=np.float32)
    header = _build_spectral_header(n_channels=n_channels, pixels=pixels)
    header["CRVAL3"] = 0.65
    header["CDELT3"] = 0.0125
    header["CUNIT3"] = "GHz"

    paths = write_per_channel_model_fits(cube_data, header, tmp_path, "g", freq_axis=3)

    for i, path in enumerate(paths):
        channel_header = fits.getheader(path)
        assert channel_header["CRVAL3"] == pytest.approx(650e6 + i * 12.5e6)
        assert channel_header["CDELT3"] == pytest.approx(12.5e6)
        assert channel_header["CUNIT3"] == "Hz"


def test_write_per_channel_model_fits_rejects_missing_freq_keywords(tmp_path):
    """A header without CRVAL3/CDELT3 is rejected early."""
    cube_data = np.zeros((2, 4, 4), dtype=np.float32)
    header = fits.Header()
    header["NAXIS"] = 3
    header["NAXIS1"] = 4
    header["NAXIS2"] = 4
    header["NAXIS3"] = 2
    header["CTYPE3"] = "FREQ"

    with pytest.raises(ValueError, match="CRVAL3"):
        write_per_channel_model_fits(cube_data, header, tmp_path, "bad", freq_axis=3)


def test_build_wsclean_predict_argv_includes_predict_and_channels_out():
    """Argv contains -predict, -channels-out and the MS path."""
    img_config = ImgConfig(
        pixels=64,
        fov_deg=0.2,
        wsclean_command="wsclean",
    )
    argv = build_wsclean_predict_argv(
        "wsclean",
        tmp_path := __import__("pathlib").Path("/tmp/vis.ms"),
        img_config,
        "line",
        16,
    )

    assert argv[0] == "wsclean"
    assert "-predict" in argv
    assert "-channels-out" in argv
    assert argv[argv.index("-channels-out") + 1] == "16"
    assert "-name" in argv
    assert argv[argv.index("-name") + 1] == "line"
    assert argv[-1] == str(tmp_path)


SIF_WSCLEAN = "singularity exec /opt/wsclean-3.10-dysco.sif wsclean"


@pytest.mark.parametrize(
    ("img_kwargs", "expected"),
    [
        # a container wrapper is kept whole (it used to become "singularity")
        ({"wsclean_command": SIF_WSCLEAN}, SIF_WSCLEAN),
        # native imaging flags after the executable are dropped for predict
        ({"wsclean_command": "wsclean -pol V"}, "wsclean"),
        ({"wsclean_command": f"{SIF_WSCLEAN} -pol V"}, SIF_WSCLEAN),
        ({"wsclean_command": "/opt/bin/wsclean -pol V"}, "/opt/bin/wsclean"),
        # a wrapper without a "wsclean" token is used verbatim
        ({"wsclean_command": "run-wsclean.sh --site x"}, "run-wsclean.sh --site x"),
        # an explicit predict command is used verbatim, flags included
        (
            {
                "wsclean_command": "wsclean -pol V",
                "wsclean_predict_command": "wsclean -j 4",
            },
            "wsclean -j 4",
        ),
    ],
)
def test_resolve_wsclean_predict_command(img_kwargs, expected):
    from skasim.loaders.wsclean_predict import resolve_wsclean_predict_command

    assert resolve_wsclean_predict_command(ImgConfig(**img_kwargs)) == expected


def test_build_wsclean_predict_argv_keeps_container_wrapper():
    """A container invocation is kept whole in front of -predict."""
    argv = build_wsclean_predict_argv(
        SIF_WSCLEAN, Path("vis.ms"), ImgConfig(pixels=64, fov_deg=0.2), "p", 4
    )

    assert argv[:5] == [
        "singularity",
        "exec",
        "/opt/wsclean-3.10-dysco.sif",
        "wsclean",
        "-predict",
    ]


def test_inject_spectral_cube_uses_the_predict_command(tmp_path, monkeypatch):
    """The spectral-cube path honours wsclean_predict_command like the others."""
    from types import SimpleNamespace

    header2d = _sin_header(64, 1e-3, (PHASE_CENTRE.ra.deg, PHASE_CENTRE.dec.deg))
    cube, _ = _line_cube(header2d, (64, 64), PHASE_CENTRE)
    captured = {}
    monkeypatch.setattr(
        "skasim.loaders.wsclean_predict.run_wsclean_predict",
        lambda **kwargs: captured.update(kwargs),
    )
    img = ImgConfig(
        pixels=64,
        imager="wsclean",
        wsclean_command="wsclean -pol V",
        wsclean_predict_command=SIF_WSCLEAN,
    )

    report = inject_spectral_cube_with_wsclean_predict(
        SimpleNamespace(work_dir=tmp_path),
        SimpleNamespace(type="spectral_cube"),
        0,
        tmp_path / "vis.MS",
        img,
        cube,
        _cube_header(header2d),
        3,
        phase_center=PHASE_CENTRE,
    )

    assert captured["wsclean_command"] == SIF_WSCLEAN
    assert report["wsclean_command"] == SIF_WSCLEAN


def test_merge_model_data_into_data_adds_model_to_data(monkeypatch, tmp_path):
    """DATA becomes DATA + MODEL_DATA."""
    data = np.array([[[1 + 0j, 2 + 0j]]])
    model = np.array([[[3 + 0j, 4 + 0j]]])
    written = {}

    class FakeTable:
        def __init__(self, *_args, **_kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def colnames(self):
            return ["DATA", "MODEL_DATA"]

        def nrows(self):
            return 1

        def getcell(self, name, row):
            return {"DATA": data, "MODEL_DATA": model}[name][row]

        def getcol(self, name, startrow=0, nrow=-1):
            column = {"DATA": data, "MODEL_DATA": model}[name]
            return column[startrow : startrow + nrow].copy()

        def putcol(self, name, value, startrow=0, nrow=-1):
            written[name] = value

    casacore_module = __import__("types").ModuleType("casacore")
    tables_module = __import__("types").ModuleType("casacore.tables")
    tables_module.table = FakeTable
    monkeypatch.setitem(__import__("sys").modules, "casacore", casacore_module)
    monkeypatch.setitem(__import__("sys").modules, "casacore.tables", tables_module)

    merge_model_data_into_data(tmp_path / "visibilities.MS")

    assert np.array_equal(written["DATA"], data + model)


# ---------------------------------------------------------------------------
# multimodal input: WCS placement through -shift
# ---------------------------------------------------------------------------

PHASE_CENTRE = SkyCoord(232.855667, 35.561167, unit="deg")  # 15h31m25s +35d33m40s


def _sin_header(n, cdelt_deg, crval, crpix=None, projection="SIN", cdelt2=None):
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = [f"RA---{projection}", f"DEC--{projection}"]
    wcs.wcs.crval = list(crval)
    wcs.wcs.crpix = list(crpix) if crpix is not None else [n / 2 + 1, n / 2 + 1]
    wcs.wcs.cdelt = [-cdelt_deg, cdelt2 if cdelt2 is not None else cdelt_deg]
    return wcs.to_header()


def _wsclean_parse(text, hours):
    """Port of aocommon RaDecCoord::ParseRA/ParseDec ('h'/'d' formats)."""
    sign = text.lstrip().startswith("-")
    sep = "h" if hours else "d"
    head, rest = text.split(sep)
    mins, secs = rest.split("m")
    assert secs.endswith("s")
    whole, minutes, seconds = abs(int(head)), int(mins), float(secs[:-1])
    value = whole + minutes / 60 + seconds / 3600
    value = -value if sign else value
    return value * 15.0 if hours else value


def test_centred_image_tangent_at_phase_centre_needs_no_shift():
    header = _sin_header(64, 1e-3, (PHASE_CENTRE.ra.deg, PHASE_CENTRE.dec.deg))

    placement = wsclean_predict_placement(header, (64, 64), PHASE_CENTRE)

    assert placement["direct_placement_ok"] is True
    assert placement["shift_applied"] is False
    # geometric centre is half a pixel (diagonally) from WSClean's centre pixel
    assert placement["offset_arcsec"] == pytest.approx(0.5 * np.sqrt(2) * 3.6, 1e-3)
    assert placement["placement_error_pix"] == pytest.approx(0.0, abs=1e-6)


def test_off_centre_crpix_on_phase_centre_tangent_is_exact():
    """Same tangent plane, image centre elsewhere: -shift places it exactly."""
    header = _sin_header(
        64, 1e-3, (PHASE_CENTRE.ra.deg, PHASE_CENTRE.dec.deg), crpix=(-20.0, 90.0)
    )

    placement = wsclean_predict_placement(header, (64, 64), PHASE_CENTRE)

    centre = WCS(header).pixel_to_world(32, 32)
    assert placement["direct_placement_ok"] is True
    assert placement["shift_applied"] is True
    assert placement["shift_ra_deg"] == pytest.approx(centre.ra.deg, abs=1e-9)
    assert placement["shift_dec_deg"] == pytest.approx(centre.dec.deg, abs=1e-9)
    assert placement["placement_error_pix"] < 1e-6


def test_small_offset_with_own_tangent_point_is_placed_directly():
    target = PHASE_CENTRE.spherical_offsets_by(30 * u.arcsec, -20 * u.arcsec)
    header = _sin_header(64, 1e-3, (target.ra.deg, target.dec.deg))

    placement = wsclean_predict_placement(header, (64, 64), PHASE_CENTRE)

    assert placement["direct_placement_ok"] is True
    assert placement["shift_applied"] is True
    assert 0.0 < placement["placement_error_pix"] < 0.1


@pytest.mark.parametrize(
    "kwargs, shape, reason",
    [
        ({"projection": "TAN"}, (64, 64), "not RA/Dec SIN"),
        ({"cdelt2": 2e-3}, (64, 64), "pixels are not square"),
        ({}, (64, 32), "image is not square"),
    ],
)
def test_incompatible_headers_need_resampling(kwargs, shape, reason):
    header = _sin_header(
        64, 1e-3, (PHASE_CENTRE.ra.deg, PHASE_CENTRE.dec.deg), **kwargs
    )

    placement = wsclean_predict_placement(header, shape, PHASE_CENTRE)

    assert placement["direct_placement_ok"] is False
    assert reason in placement["reason"]


@pytest.mark.parametrize("mutation", ["mirrored", "far_own_tangent"])
def test_misplaced_grids_need_resampling(mutation):
    if mutation == "mirrored":
        header = _sin_header(64, 1e-3, (PHASE_CENTRE.ra.deg, PHASE_CENTRE.dec.deg))
        header["CDELT1"] = abs(header["CDELT1"])
        shape = (64, 64)
    else:
        target = PHASE_CENTRE.spherical_offsets_by(1.0 * u.deg, 0.5 * u.deg)
        header = _sin_header(1024, 2e-4, (target.ra.deg, target.dec.deg))
        shape = (1024, 1024)

    placement = wsclean_predict_placement(header, shape, PHASE_CENTRE)

    assert placement["direct_placement_ok"] is False
    assert "placement error" in placement["reason"]


def _point_source_image(header, shape, source):
    data = np.zeros(shape)
    x, y = WCS(header).celestial.world_to_pixel(source)
    data[int(round(float(y))), int(round(float(x)))] = 2.5
    snapped = WCS(header).celestial.pixel_to_world(
        int(round(float(x))), int(round(float(y)))
    )
    return data, snapped


def _flux_centroid(data, header):
    yy, xx = np.indices(data.shape)
    total = data.sum()
    xc = float((data * xx).sum() / total)
    yc = float((data * yy).sum() / total)
    return WCS(header).celestial.pixel_to_world(xc, yc)


@pytest.mark.parametrize(
    "projection, offset_deg, cdelt2",
    [
        ("TAN", (0.02, 0.01), None),
        ("SIN", (1.0, 0.5), None),
        ("SIN", (0.1, 0.0), 1.5e-3),
    ],
)
def test_prepare_predict_grid_regrids_onto_wsclean_grid(projection, offset_deg, cdelt2):
    """Regridded models conserve flux and land where their WCS says."""
    target = PHASE_CENTRE.spherical_offsets_by(
        offset_deg[0] * u.deg, offset_deg[1] * u.deg
    )
    header = _sin_header(
        96,
        1e-3,
        (target.ra.deg, target.dec.deg),
        projection=projection,
        cdelt2=cdelt2,
    )
    source = target.spherical_offsets_by(20 * u.arcsec, -15 * u.arcsec)
    data, snapped = _point_source_image(header, (96, 96), source)
    tt1 = 0.5 * data

    (out, out_tt1), out_header, placement = prepare_predict_grid(
        [data, tt1], header, PHASE_CENTRE
    )

    assert placement["resampled"] is True
    assert placement["resample_method"] == "reproject_exact"
    n = placement["n_pixels"]
    assert out.shape == (n, n) and n % 2 == 0
    assert out.sum() == pytest.approx(2.5, rel=1e-3)
    assert out_tt1.sum() == pytest.approx(1.25, rel=1e-3)
    # The output grid is exactly what WSClean assumes for this -shift.
    out_wcs = WCS(out_header).celestial
    assert list(out_wcs.wcs.ctype) == ["RA---SIN", "DEC--SIN"]
    assert out_wcs.wcs.crval[0] == pytest.approx(PHASE_CENTRE.ra.deg)
    assert out_wcs.wcs.crval[1] == pytest.approx(PHASE_CENTRE.dec.deg)
    shift = SkyCoord(placement["shift_ra_deg"], placement["shift_dec_deg"], unit="deg")
    assert out_wcs.pixel_to_world(n / 2, n / 2).separation(shift).arcsec < 1e-6
    redone = wsclean_predict_placement(out_header, out.shape, PHASE_CENTRE)
    assert redone["direct_placement_ok"] is True
    # Flux stays at the source's sky position (within 0.1 output pixel).
    pixel_arcsec = placement["pixel_size_arcsec"]
    moved = _flux_centroid(out, out_header).separation(snapped).arcsec
    assert moved < 0.1 * pixel_arcsec


def test_prepare_predict_grid_conserves_flux_of_filled_image():
    """Edge pixels partly covered by the input must not inflate the flux."""
    target = PHASE_CENTRE.spherical_offsets_by(10 * u.arcmin, 5 * u.arcmin)
    header = _sin_header(128, 1 / 3600, (target.ra.deg, target.dec.deg))
    data = np.random.default_rng(3).random((128, 128))

    (out,), _, placement = prepare_predict_grid([data], header, PHASE_CENTRE)

    assert placement["resampled"] is True
    # reproject_exact treats pixel edges as great-circle arcs; the residual
    # against the SIN plane geometry is ~3e-5 here (edge clipping was 4e-3).
    assert out.sum() == pytest.approx(data.sum(), rel=1e-4)


def test_prepare_predict_grid_leaves_compatible_planes_untouched():
    header = _sin_header(64, 1e-3, (PHASE_CENTRE.ra.deg, PHASE_CENTRE.dec.deg))
    data = np.random.default_rng(0).random((64, 64))

    (out,), out_header, placement = prepare_predict_grid([data], header, PHASE_CENTRE)

    assert placement["resampled"] is False
    assert out is data
    assert out_header is header


@pytest.mark.parametrize(
    "ra, dec", [(232.855667, 35.561167), (0.001, -0.5), (359.9999, -89.5), (12.5, 0.0)]
)
def test_shift_strings_round_trip_through_wsclean_parser(ra, dec):
    ra_text, dec_text = format_wsclean_shift(SkyCoord(ra, dec, unit="deg"))

    assert _wsclean_parse(ra_text, hours=True) == pytest.approx(ra, abs=1e-8)
    assert _wsclean_parse(dec_text, hours=False) == pytest.approx(dec, abs=1e-8)


def test_build_predict_argv_includes_shift_before_ms():
    img = ImgConfig(pixels=64, fov_deg=0.064, imager="wsclean")

    argv = build_wsclean_predict_argv(
        "wsclean",
        Path("vis.ms"),
        img,
        "prefix",
        4,
        pixel_size_arcsec=3.6,
        n_pixels=64,
        shift=("15h31m25.36s", "35d33m40.2s"),
    )

    i = argv.index("-shift")
    assert argv[i + 1 : i + 3] == ["15h31m25.36s", "35d33m40.2s"]
    assert argv[-1] == "vis.ms"


# ---------------------------------------------------------------------------
# spectral cubes: placement, emission crops and per-channel beam
# ---------------------------------------------------------------------------

CUBE_FREQS_HZ = 1.4e9 + np.arange(16) * 1e6


def _cube_header(header2d, freqs_hz=CUBE_FREQS_HZ):
    header = header2d.copy()
    header["CTYPE3"] = "FREQ"
    header["CRPIX3"] = 1.0
    header["CRVAL3"] = float(freqs_hz[0])
    header["CDELT3"] = float(freqs_hz[1] - freqs_hz[0])
    header["CUNIT3"] = "Hz"
    return header


def _line_cube(header2d, shape, source, channels=range(5, 9)):
    """A point source with emission only in ``channels`` (Jy/pixel)."""
    plane, snapped = _point_source_image(header2d, shape, source)
    cube = np.zeros((len(CUBE_FREQS_HZ),) + shape, dtype=np.float32)
    for k, channel in enumerate(channels):
        cube[channel] = plane * (1.0 + k)
    return cube, snapped


def test_place_spectral_cube_direct_placement_applies_beam_per_channel():
    """A cube on the WSClean grid is not regridded; each channel gets its beam."""
    header2d = _sin_header(64, 1e-3, (PHASE_CENTRE.ra.deg, PHASE_CENTRE.dec.deg))
    source = PHASE_CENTRE.spherical_offsets_by(0.02 * u.deg, 0.01 * u.deg)
    cube, snapped = _line_cube(header2d, (64, 64), source, channels=[0, 15])
    beam = GaussianStationBeam(field_fwhm_deg=0.2, ref_freq_hz=1.4e9)

    out, header, report = place_spectral_cube(
        cube, _cube_header(header2d), CUBE_FREQS_HZ, PHASE_CENTRE, beam, "cube"
    )

    assert report["resampled"] is False
    assert report["primary_beam_applied"] is True
    assert report["line_channels"] == [0, 15]
    sep = snapped.separation(PHASE_CENTRE).deg
    for channel, scale in ((0, 1.0), (15, 2.0)):
        expected = 2.5 * scale * beam.power_response(sep, CUBE_FREQS_HZ[channel])
        assert out[channel].sum() == pytest.approx(expected, rel=1e-5)
    # The beam narrows with frequency, so the high channel is attenuated more.
    assert out[15].sum() / 2.0 < out[0].sum()
    assert cube[0].sum() == pytest.approx(2.5)  # input left untouched


def _galactic_header(n, cdelt_deg, centre):
    galactic = centre.galactic
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["GLON-SIN", "GLAT-SIN"]
    wcs.wcs.crval = [galactic.l.deg, galactic.b.deg]
    wcs.wcs.crpix = [n / 2 + 1, n / 2 + 1]
    wcs.wcs.cdelt = [-cdelt_deg, cdelt_deg]
    return wcs.to_header()


def test_place_spectral_cube_regrids_galactic_cube_to_its_icrs_position():
    """GLON/GLAT cubes are regridded onto the RA/Dec grid at the right position.

    The grid size and the beam separations must use ICRS positions, not the
    Galactic longitude/latitude read as RA/Dec.
    """
    target = PHASE_CENTRE.spherical_offsets_by(0.05 * u.deg, -0.03 * u.deg)
    header2d = _galactic_header(48, 1e-3, target)
    source = target.spherical_offsets_by(10 * u.arcsec, 8 * u.arcsec)
    cube, snapped = _line_cube(header2d, (48, 48), source)
    beam = GaussianStationBeam(field_fwhm_deg=0.5, ref_freq_hz=1.4e9)

    out, header, report = place_spectral_cube(
        cube, _cube_header(header2d), CUBE_FREQS_HZ, PHASE_CENTRE, beam, "cube"
    )

    assert report["resampled"] is True
    n = report["n_pixels"]
    assert n < 200  # sized from the ICRS footprint (about 48 px), not NaN/huge
    out_wcs = WCS(header).celestial
    assert list(out_wcs.wcs.ctype)[:2] == ["RA---SIN", "DEC--SIN"]
    pixel_arcsec = report["pixel_size_arcsec"]
    sep = snapped.separation(PHASE_CENTRE).deg
    for k, channel in enumerate(range(5, 9)):
        plane = out[channel]
        moved = _flux_centroid(plane, header).separation(snapped).arcsec
        assert moved < 0.1 * pixel_arcsec
        expected = 2.5 * (1.0 + k) * beam.power_response(sep, CUBE_FREQS_HZ[channel])
        assert plane.sum() == pytest.approx(expected, rel=2e-3)


def test_place_spectral_cube_crops_equal_regridding_every_channel():
    """Regridding only emission channels, cropped, gives the full result."""
    target = PHASE_CENTRE.spherical_offsets_by(0.1 * u.deg, 0.05 * u.deg)
    header2d = _sin_header(96, 1e-3, (target.ra.deg, target.dec.deg), projection="TAN")
    source = target.spherical_offsets_by(20 * u.arcsec, -15 * u.arcsec)
    cube, snapped = _line_cube(header2d, (96, 96), source)

    out, out_header, report = place_spectral_cube(
        cube, _cube_header(header2d), CUBE_FREQS_HZ, PHASE_CENTRE, None, "cube"
    )
    full, full_header, _ = prepare_predict_grid(list(cube), header2d, PHASE_CENTRE)

    assert report["resampled"] is True
    assert report["regrid_n_channels"] == 4
    assert report["regrid_crop"]["x"][1] - report["regrid_crop"]["x"][0] == 1
    assert out.shape[1] < full[0].shape[0]  # the crop shrinks the predict grid
    pixel_arcsec = report["pixel_size_arcsec"]
    for channel in range(len(CUBE_FREQS_HZ)):
        assert out[channel].sum() == pytest.approx(
            full[channel].sum(), rel=1e-5, abs=1e-6
        )
        if full[channel].sum() > 0:
            a = _flux_centroid(out[channel], out_header)
            b = _flux_centroid(full[channel], full_header)
            assert a.separation(b).arcsec < 0.05 * pixel_arcsec
    assert report["flux_after_jy"] == pytest.approx(report["flux_before_jy"], rel=1e-3)
    assert report["regrid_elapsed_s"] >= 0.0


def test_place_spectral_cube_rejects_empty_cube():
    header2d = _sin_header(64, 1e-3, (PHASE_CENTRE.ra.deg, PHASE_CENTRE.dec.deg))
    cube = np.zeros((4, 64, 64), dtype=np.float32)

    with pytest.raises(ValueError, match="no non-zero pixels"):
        place_spectral_cube(
            cube, _cube_header(header2d), CUBE_FREQS_HZ[:4], PHASE_CENTRE, None, "c"
        )


def test_place_spectral_cube_without_phase_centre_keeps_legacy_behaviour():
    header2d = _sin_header(64, 1e-3, (10.0, 20.0))
    cube, _ = _line_cube(header2d, (64, 64), SkyCoord(10.0, 20.0, unit="deg"))

    out, _, report = place_spectral_cube(
        cube, _cube_header(header2d), CUBE_FREQS_HZ, None, None, "cube"
    )

    assert report["wcs_placement"] == "phase_centre_assumed"
    assert report["primary_beam_applied"] is False
    assert np.array_equal(out, cube)


def test_inject_spectral_cube_predicts_placed_cube_with_shift(tmp_path, monkeypatch):
    """The injector predicts the placed cube on its own grid with -shift."""
    from types import SimpleNamespace

    target = PHASE_CENTRE.spherical_offsets_by(0.05 * u.deg, 0.0 * u.deg)
    header2d = _sin_header(64, 1e-3, (target.ra.deg, target.dec.deg), projection="TAN")
    cube, _ = _line_cube(header2d, (64, 64), target)
    captured = {}
    monkeypatch.setattr(
        "skasim.loaders.wsclean_predict.run_wsclean_predict",
        lambda **kwargs: captured.update(kwargs),
    )
    ctx = SimpleNamespace(work_dir=tmp_path)
    entry = SimpleNamespace(type="spectral_cube")
    beam = GaussianStationBeam(field_fwhm_deg=1.0, ref_freq_hz=1.4e9)

    report = inject_spectral_cube_with_wsclean_predict(
        ctx,
        entry,
        0,
        tmp_path / "vis.MS",
        ImgConfig(pixels=64, imager="wsclean"),
        cube,
        _cube_header(header2d),
        3,
        phase_center=PHASE_CENTRE,
        beam=beam,
    )

    assert report["wcs_placement"] == "fits_wcs"
    assert report["resampled"] is True
    assert report["primary_beam_applied"] is True
    assert captured["n_pixels"] == report["n_pixels"]
    assert report["line_flux_unit"] == "Jy MHz"  # no RESTFRQ in the header
    assert report["line_channels"] == [5, 8]
    assert 0 < report["attenuated_line_flux"] < report["intrinsic_line_flux"]
    assert captured["n_channels"] == len(CUBE_FREQS_HZ)
    assert captured["shift"] == tuple(report["shift_wsclean"])
    planes = sorted((tmp_path).rglob("*-model.fits"))
    assert len(planes) == len(CUBE_FREQS_HZ)


@pytest.mark.parametrize("size", [1, 9, 10, 11])
def test_prepare_predict_grid_conserves_flux_of_odd_sized_images(size):
    """Odd sizes used to align input and output pixels and lose ~6e-4 of flux."""
    target = PHASE_CENTRE.spherical_offsets_by(0.1 * u.deg, 0.05 * u.deg)
    header = _sin_header(size, 1e-3, (target.ra.deg, target.dec.deg), projection="TAN")
    data = np.ones((size, size))

    (out,), _, placement = prepare_predict_grid([data], header, PHASE_CENTRE)

    assert placement["resampled"] is True
    assert out.sum() == pytest.approx(data.sum(), rel=1e-5)


# ---------------------------------------------------------------------------
# minimum predict grid: WSClean 3.5 crashes or hangs below ~24 pixels
# ---------------------------------------------------------------------------


def test_small_image_on_wsclean_grid_is_not_placed_directly():
    header = _sin_header(8, 1e-3, (PHASE_CENTRE.ra.deg, PHASE_CENTRE.dec.deg))

    placement = wsclean_predict_placement(header, (8, 8), PHASE_CENTRE)

    assert placement["direct_placement_ok"] is False
    assert "smaller than" in placement["reason"]


@pytest.mark.parametrize("projection, size", [("SIN", 8), ("TAN", 1), ("TAN", 9)])
def test_small_images_are_padded_to_the_minimum_predict_grid(projection, size):
    target = PHASE_CENTRE.spherical_offsets_by(0.1 * u.deg, 0.05 * u.deg)
    header = _sin_header(
        size, 1e-3, (target.ra.deg, target.dec.deg), projection=projection
    )
    data = np.ones((size, size))

    (out,), out_header, placement = prepare_predict_grid([data], header, PHASE_CENTRE)

    assert placement["resampled"] is True
    assert placement["n_pixels"] >= MIN_PREDICT_PIXELS
    assert out.shape == (placement["n_pixels"], placement["n_pixels"])
    assert out.sum() == pytest.approx(data.sum(), rel=1e-5)
    # The model stays where its WCS puts it.
    centre = WCS(header).pixel_to_world((size - 1) / 2.0, (size - 1) / 2.0)
    moved = _flux_centroid(out, out_header).separation(centre).arcsec
    assert moved < 0.1 * placement["pixel_size_arcsec"]


def test_single_pixel_line_cube_gets_the_minimum_predict_grid():
    """The HI demo crash: a 1-pixel emission crop made a 6x6 predict grid."""
    target = PHASE_CENTRE.spherical_offsets_by(6 * u.arcmin, -4 * u.arcmin)
    header2d = _sin_header(
        64, 2 / 3600, (target.ra.deg, target.dec.deg), projection="TAN"
    )
    cube = np.zeros((len(CUBE_FREQS_HZ), 64, 64), dtype=np.float32)
    cube[5:9, 32, 32] = 0.02

    out, _, report = place_spectral_cube(
        cube, _cube_header(header2d), CUBE_FREQS_HZ, PHASE_CENTRE, None, "cube"
    )

    assert report["resampled"] is True
    assert report["n_pixels"] >= MIN_PREDICT_PIXELS
    assert out.shape[1:] == (report["n_pixels"], report["n_pixels"])
    assert out.sum() == pytest.approx(cube.sum(), rel=1e-5)


def test_predict_argv_rejects_grids_below_the_minimum():
    img = ImgConfig(pixels=64, fov_deg=0.064, imager="wsclean")

    with pytest.raises(ValueError, match="at least"):
        build_wsclean_predict_argv(
            "wsclean",
            Path("vis.ms"),
            img,
            "prefix",
            4,
            pixel_size_arcsec=3.6,
            n_pixels=MIN_PREDICT_PIXELS - 2,
        )


def test_line_flux_report_in_jy_km_s_with_rest_frequency():
    """Radio convention: dv = c * dnu / RESTFRQ."""
    freqs = 1.42e9 + np.arange(8) * 20e3
    cube = np.zeros((8, 4, 4))
    cube[2:5, 1, 1] = 0.01  # 3 channels x 10 mJy
    attenuated = 0.5 * cube

    report = line_flux_report(cube, attenuated, freqs, [2, 4], 1.420405752e9)

    dv = 299792.458 * 20e3 / 1.420405752e9
    assert report["line_flux_unit"] == "Jy km/s"
    assert report["intrinsic_line_flux"] == pytest.approx(0.03 * dv)
    assert report["attenuated_line_flux"] == pytest.approx(0.015 * dv)
    assert report["line_frequency_range_hz"] == [freqs[2], freqs[4]]


def test_line_flux_report_falls_back_to_jy_mhz():
    freqs = 1.42e9 + np.arange(4) * 0.5e6
    cube = np.ones((4, 2, 2))

    report = line_flux_report(cube, cube, freqs, [0, 3], None)

    assert report["line_flux_unit"] == "Jy MHz"
    assert report["intrinsic_line_flux"] == pytest.approx(16 * 0.5)
    assert report["rest_frequency_hz"] is None


# ---------------------------------------------------------------------------
# continuum I + alpha: per-channel power law
# ---------------------------------------------------------------------------


def test_continuum_power_law_plane_is_exact_power_law():
    """Each pixel follows I_ref (nu/nu_ref)^alpha, not a linear Taylor term."""
    from skasim.loaders.wsclean_predict import continuum_power_law_plane

    stokes = np.array([[1.0, 2.0], [-0.5, 0.0]])
    alpha = np.array([[-0.7, 0.5], [-0.7, np.nan]])

    plane = continuum_power_law_plane(stokes, alpha, 1.0e9, 1.3e9)

    expected = stokes * 1.3 ** np.nan_to_num(alpha)
    assert np.allclose(plane, expected)
    assert plane[1, 1] == 0.0  # empty pixel with a masked alpha stays empty


def test_continuum_power_law_plane_rejects_undefined_alpha_on_emission():
    """A non-finite alpha where there is flux has no defined spectrum."""
    from skasim.loaders.wsclean_predict import continuum_power_law_plane

    with pytest.raises(ValueError, match="alpha"):
        continuum_power_law_plane(np.array([[1.0]]), np.array([[np.nan]]), 1.0e9, 1.2e9)


def _continuum_inputs(tmp_path, header, shape, alpha_value, ref_hz):
    """Write a Stokes I disc and a constant alpha map (NaN off the disc)."""
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    disc = (np.hypot(yy - shape[0] / 2, xx - shape[1] / 2) < shape[0] / 6).astype(float)
    stokes = 1e-3 * disc
    alpha = np.where(disc > 0, alpha_value, np.nan)
    hdr = header.copy()
    hdr["BUNIT"] = "Jy/pixel"
    stokes_path = tmp_path / "disc_i.fits"
    alpha_path = tmp_path / "disc_alpha.fits"
    fits.writeto(stokes_path, stokes, hdr)
    hdr["BUNIT"] = ""
    fits.writeto(alpha_path, alpha, hdr)
    entry = SimpleNamespace(
        type="continuum_i_alpha",
        stokes_i=str(stokes_path),
        alpha=str(alpha_path),
        reference_frequency_hz=ref_hz,
    )
    return entry, stokes


def _continuum_ctx(tmp_path, centre_mhz, bandwidth_mhz, n_channels):
    obs = SimpleNamespace(
        frequency_mhz=centre_mhz, bandwidth_mhz=bandwidth_mhz, n_channels=n_channels
    )
    return SimpleNamespace(work_dir=tmp_path, config=SimpleNamespace(observation=obs))


def _channel_freqs_hz(centre_mhz, bandwidth_mhz, n_channels):
    width = bandwidth_mhz / n_channels
    start = centre_mhz - bandwidth_mhz / 2
    return np.array([(start + (i + 0.5) * width) * 1e6 for i in range(n_channels)])


def _written_planes(tmp_path):
    paths = sorted(tmp_path.rglob("*-model.fits"))
    return [fits.getdata(p).squeeze() for p in paths], [
        fits.getheader(p)["CRVAL3"] for p in paths
    ]


@pytest.mark.parametrize("alpha_value", [-0.7, 0.5])
def test_continuum_i_alpha_channels_follow_the_power_law(
    tmp_path, monkeypatch, alpha_value
):
    """Directly placed channels equal I_ref (nu/nu_ref)^alpha pixel by pixel.

    The band spans +-30 % and the model reference differs from the band centre,
    where a first-order Taylor expansion is off by about 5 %.
    """
    from skasim.loaders.wsclean_predict import (
        inject_continuum_i_alpha_with_wsclean_predict,
    )

    monkeypatch.setattr(
        "skasim.loaders.wsclean_predict.run_wsclean_predict", lambda **kwargs: None
    )
    header = _sin_header(64, 1e-3, (PHASE_CENTRE.ra.deg, PHASE_CENTRE.dec.deg))
    ref_hz = 1.2e9
    entry, stokes = _continuum_inputs(tmp_path, header, (64, 64), alpha_value, ref_hz)
    ctx = _continuum_ctx(tmp_path, 1000.0, 600.0, 6)

    report = inject_continuum_i_alpha_with_wsclean_predict(
        ctx,
        entry,
        0,
        tmp_path / "vis.MS",
        ImgConfig(pixels=64, imager="wsclean"),
        product=None,
        phase_center=PHASE_CENTRE,
    )

    planes, freqs = _written_planes(tmp_path)
    expected_freqs = _channel_freqs_hz(1000.0, 600.0, 6)
    assert np.allclose(freqs, expected_freqs)
    assert report["resampled"] is False
    for plane, freq in zip(planes, expected_freqs):
        assert np.allclose(plane, stokes * (freq / ref_hz) ** alpha_value)
    assert report["spectral_law"] == "power_law"


def test_continuum_i_alpha_regridded_channels_conserve_power_law_flux(
    tmp_path, monkeypatch
):
    """When regridding is needed, each channel keeps its power-law flux."""
    from skasim.loaders.wsclean_predict import (
        inject_continuum_i_alpha_with_wsclean_predict,
    )

    monkeypatch.setattr(
        "skasim.loaders.wsclean_predict.run_wsclean_predict", lambda **kwargs: None
    )
    target = PHASE_CENTRE.spherical_offsets_by(0.05 * u.deg, 0.0 * u.deg)
    header = _sin_header(64, 1e-3, (target.ra.deg, target.dec.deg), projection="TAN")
    ref_hz = 1.0e9
    entry, stokes = _continuum_inputs(tmp_path, header, (64, 64), -0.7, ref_hz)
    ctx = _continuum_ctx(tmp_path, 1000.0, 600.0, 4)

    report = inject_continuum_i_alpha_with_wsclean_predict(
        ctx,
        entry,
        0,
        tmp_path / "vis.MS",
        ImgConfig(pixels=64, imager="wsclean"),
        product=None,
        phase_center=PHASE_CENTRE,
    )

    assert report["resampled"] is True
    planes, freqs = _written_planes(tmp_path)
    for plane, freq in zip(planes, freqs):
        expected = stokes.sum() * (freq / ref_hz) ** -0.7
        assert plane.sum() == pytest.approx(expected, rel=1e-3)


def test_continuum_power_law_plane_rejects_infinite_stokes_i():
    """Infinite Stokes I is rejected, not clipped to the largest float."""
    from skasim.loaders.wsclean_predict import continuum_power_law_plane

    with pytest.raises(ValueError, match="infinite"):
        continuum_power_law_plane(np.array([[np.inf]]), np.array([[0.0]]), 1e9, 1e9)


def _pc_header(n, scale_deg, crval):
    """A SIN header whose pixel scale is CDELT = 2 * scale with PC = 0.5."""
    header = _sin_header(n, 2.0 * scale_deg, crval)
    header["PC1_1"] = 0.5
    header["PC2_2"] = 0.5
    return header


def test_predict_scale_honours_the_pc_matrix():
    """-scale is the effective pixel scale, not the raw CDELT."""
    from skasim.loaders.wsclean_predict import predict_pixel_size_arcsec

    crval = (PHASE_CENTRE.ra.deg, PHASE_CENTRE.dec.deg)
    plain = _sin_header(64, 1e-3, crval)
    scaled = _pc_header(64, 1e-3, crval)

    assert predict_pixel_size_arcsec(plain) == pytest.approx(3.6)
    assert predict_pixel_size_arcsec(scaled) == pytest.approx(3.6)


def test_continuum_predict_uses_the_effective_scale_of_a_pc_header(
    tmp_path, monkeypatch
):
    """A model with a PC matrix is predicted at its true pixel scale."""
    from skasim.loaders.wsclean_predict import (
        inject_continuum_i_alpha_with_wsclean_predict,
    )

    captured = {}
    monkeypatch.setattr(
        "skasim.loaders.wsclean_predict.run_wsclean_predict",
        lambda **kwargs: captured.update(kwargs),
    )
    header = _pc_header(64, 1e-3, (PHASE_CENTRE.ra.deg, PHASE_CENTRE.dec.deg))
    entry, _ = _continuum_inputs(tmp_path, header, (64, 64), -0.7, 1.0e9)

    report = inject_continuum_i_alpha_with_wsclean_predict(
        ctx=_continuum_ctx(tmp_path, 1000.0, 100.0, 2),
        entry=entry,
        index=0,
        visibility_path=tmp_path / "vis.MS",
        img_config=ImgConfig(pixels=64, imager="wsclean"),
        phase_center=PHASE_CENTRE,
    )

    assert report["resampled"] is False
    assert captured["pixel_size_arcsec"] == pytest.approx(3.6)
    written = fits.getheader(sorted(tmp_path.rglob("*-model.fits"))[0])
    scales = np.abs(proj_plane_pixel_scales(WCS(written).celestial)) * 3600.0
    assert np.allclose(scales, 3.6)


def test_channel_model_header_drops_stale_axes():
    """A 4D input keeps only its celestial WCS plus one FREQ axis."""
    from skasim.loaders.wsclean_predict import channel_model_header

    wcs = WCS(naxis=4)
    wcs.wcs.ctype = ["RA---SIN", "DEC--SIN", "FREQ", "STOKES"]
    wcs.wcs.crval = [PHASE_CENTRE.ra.deg, PHASE_CENTRE.dec.deg, 1.4e9, 1.0]
    wcs.wcs.crpix = [33.0, 33.0, 1.0, 1.0]
    wcs.wcs.cdelt = [-2e-3, 2e-3, 1e6, 1.0]
    wcs.wcs.pc = np.diag([0.5, 0.5, 1.0, 1.0])
    header = wcs.to_header()
    header["BUNIT"] = "Jy/pixel"

    hdr = channel_model_header(header, 64, 64, 1.1e9, 2e6)

    assert hdr["NAXIS"] == 3
    assert "CTYPE4" not in hdr and "CRVAL4" not in hdr and "PC4_4" not in hdr
    assert hdr["CTYPE3"] == "FREQ"
    assert hdr["CRVAL3"] == pytest.approx(1.1e9)
    assert hdr["CDELT3"] == pytest.approx(2e6)
    assert hdr["BUNIT"] == "Jy/pixel"
    scales = np.abs(proj_plane_pixel_scales(WCS(hdr).celestial)) * 3600.0
    assert np.allclose(scales, 3.6)


def test_write_per_channel_model_fits_drops_degenerate_stokes_axis(tmp_path):
    """Spectral-cube channel images carry no stale fourth axis."""
    header = _build_spectral_header(n_channels=2, pixels=8)
    header["NAXIS"] = 4
    header["NAXIS4"] = 1
    header["CTYPE4"] = "STOKES"
    header["CRVAL4"] = 1.0
    header["CRPIX4"] = 1.0
    header["CDELT4"] = 1.0

    paths = write_per_channel_model_fits(
        np.zeros((2, 8, 8), dtype=np.float32), header, tmp_path, "cube", freq_axis=3
    )

    written = fits.getheader(paths[0])
    assert written["NAXIS"] == 3
    assert "CTYPE4" not in written


def test_single_channel_model_uses_the_name_wsclean_reads(tmp_path, monkeypatch):
    """With one output channel WSClean reads <prefix>-model.fits."""
    from skasim.loaders.wsclean_predict import (
        inject_continuum_i_alpha_with_wsclean_predict,
        wsclean_model_path,
    )

    assert wsclean_model_path(tmp_path, "p", 0, 1) == tmp_path / "p-model.fits"
    assert wsclean_model_path(tmp_path, "p", 3, 4) == tmp_path / "p-0003-model.fits"

    monkeypatch.setattr(
        "skasim.loaders.wsclean_predict.run_wsclean_predict", lambda **kwargs: None
    )
    header = _sin_header(64, 1e-3, (PHASE_CENTRE.ra.deg, PHASE_CENTRE.dec.deg))
    entry, _ = _continuum_inputs(tmp_path, header, (64, 64), -0.7, 1.0e9)

    inject_continuum_i_alpha_with_wsclean_predict(
        ctx=_continuum_ctx(tmp_path, 1000.0, 10.0, 1),
        entry=entry,
        index=0,
        visibility_path=tmp_path / "vis.MS",
        img_config=ImgConfig(pixels=64, imager="wsclean"),
        phase_center=PHASE_CENTRE,
    )

    assert [p.name for p in tmp_path.rglob("*-model.fits")] == [
        "model_entry_01_continuum_predict-model.fits"
    ]
