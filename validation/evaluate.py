"""Turn one finished skasim run into validation check results.

Reads only skasim's outputs (manifest, FITS images, measurement set) and the
case truth; expected values come from :mod:`validation.checks`.
"""

from __future__ import annotations

import json
import math
import re
import warnings
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Optional

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS, FITSFixedWarning
from scipy.ndimage import map_coordinates
from scipy.signal import fftconvolve

from . import checks as ck
from .checks import FAIL, PASS, CheckResult

warnings.simplefilter("ignore", FITSFixedWarning)

BASE_MILESTONES = [
    "telescope_built",
    "image_geometry_resolved",
    "observation_configured",
    "primary_beam_configured",
    "simulation_completed",
]
LOG_PROBLEM = re.compile(r"\| ERROR\b|\bTraceback \(most recent call last\)")


# --------------------------------------------------------------------------- #
# images
# --------------------------------------------------------------------------- #


@dataclass
class Image:
    """A 2D plane of a FITS image with its celestial WCS and beam."""

    path: Path
    data: np.ndarray
    wcs: WCS
    cell_deg: float
    bmaj_deg: Optional[float]
    bmin_deg: Optional[float]
    bpa_deg: float
    freq_hz: Optional[float]
    label: str = ""

    @property
    def beam_area_pix(self) -> float:
        return ck.beam_area_pixels(self.bmaj_deg, self.bmin_deg, self.cell_deg)

    @property
    def beam_arcsec(self) -> float:
        """Geometric-mean beam FWHM."""
        return math.sqrt(self.bmaj_deg * self.bmin_deg) * 3600.0

    def pixel(self, ra: float, dec: float) -> tuple[float, float]:
        x, y = self.wcs.world_to_pixel_values(ra, dec)
        return float(x), float(y)


def load_image(path: Path, plane: int = 0) -> Image:
    with fits.open(path) as hdul:
        header = hdul[0].header
        data = np.asarray(hdul[0].data, dtype=float)
    while data.ndim > 3:
        data = data[0]
    if data.ndim == 3:
        data = data[plane]
    freq = None
    for axis in range(1, header.get("NAXIS", 0) + 1):
        if str(header.get(f"CTYPE{axis}", "")).upper().startswith("FREQ"):
            freq = float(header[f"CRVAL{axis}"]) + (
                plane + 1 - float(header.get(f"CRPIX{axis}", 1.0))
            ) * float(header.get(f"CDELT{axis}", 0.0))
    return Image(
        path=path,
        data=data,
        wcs=WCS(header).celestial,
        cell_deg=abs(float(header["CDELT2"])),
        bmaj_deg=header.get("BMAJ"),
        bmin_deg=header.get("BMIN"),
        bpa_deg=float(header.get("BPA", 0.0)),
        freq_hz=freq,
    )


@dataclass
class Products:
    """Image products of one imaging block, sorted by kind."""

    images: list[Path] = field(default_factory=list)
    models: list[Path] = field(default_factory=list)
    residuals: list[Path] = field(default_factory=list)
    dirty: list[Path] = field(default_factory=list)
    cube: Optional[Path] = None

    @staticmethod
    def _main(paths: list[Path]) -> Optional[Path]:
        """MFS product when there is one, else the single product."""
        mfs = [p for p in paths if "-MFS-" in p.name]
        if mfs:
            return mfs[0]
        single = [p for p in paths if not re.search(r"-\d{4}-", p.name)]
        return single[0] if single else (paths[0] if len(paths) == 1 else None)

    @staticmethod
    def _channels(paths: list[Path]) -> list[Path]:
        return sorted(p for p in paths if re.search(r"-\d{4}-", p.name))

    @property
    def image(self) -> Optional[Path]:
        return self._main(self.images)

    @property
    def model(self) -> Optional[Path]:
        return self._main(self.models)

    @property
    def residual(self) -> Optional[Path]:
        return self._main(self.residuals)

    @property
    def channel_images(self) -> list[Path]:
        return self._channels(self.images)


def collect_products(manifest: dict, run_dir: Path) -> dict[str, Products]:
    products: dict[str, Products] = {}
    for out in manifest.get("outputs", []):
        if out.get("kind") != "image_product" or not out["path"].endswith(".fits"):
            continue
        tag = (out.get("metadata") or {}).get("tag", "")
        entry = products.setdefault(tag, Products())
        path = run_dir / out["path"]
        role = out.get("role")
        if role == "image":
            entry.images.append(path)
        elif role == "model":
            entry.models.append(path)
        elif role == "residual":
            entry.residuals.append(path)
        elif role == "dirty":
            entry.dirty.append(path)
        elif role == "cube_image":
            entry.cube = path
    return products


def output_channels(paths: list[Path]) -> Optional[list[tuple[float, float, float]]]:
    """Return ``(centre_hz, width_hz, weight)`` of each WSClean output channel.

    The weight is WSClean's ``WSCIMGWG`` header keyword, the imaging weight the
    channel carries in the MFS image. Returns None unless every channel image
    has a frequency axis and a weight, so the caller falls back to equal
    weights.
    """
    channels = []
    for path in paths:
        header = fits.getheader(path)
        weight = header.get("WSCIMGWG")
        freq_axis = next(
            (
                axis
                for axis in range(1, header.get("NAXIS", 0) + 1)
                if str(header.get(f"CTYPE{axis}", "")).upper().startswith("FREQ")
            ),
            None,
        )
        if weight is None or freq_axis is None:
            return None
        channels.append(
            (
                float(header[f"CRVAL{freq_axis}"]),
                float(header[f"CDELT{freq_axis}"]),
                float(weight),
            )
        )
    return channels or None


# --------------------------------------------------------------------------- #
# expected values
# --------------------------------------------------------------------------- #


class Expectation:
    """Apparent fluxes the run should produce, from truth and the beam."""

    def __init__(self, truth: dict, centre_freq_hz: float, field_fwhm_deg: float):
        self.truth = truth
        self.ra0, self.dec0 = truth["phase_centre_deg"]
        self.centre_freq_hz = centre_freq_hz
        self.field_fwhm_deg = field_fwhm_deg
        self.channels = np.asarray(truth["channel_centres_hz"])
        # WSClean output channels (centre, width, weight); None = equal weights
        self.outputs: Optional[list[tuple[float, float, float]]] = None

    def beam(self, comp: dict, freq_hz) -> np.ndarray:
        if not comp.get("primary_beam", True):
            return np.ones_like(np.asarray(freq_hz, dtype=float))
        sep = ck.angular_separation_deg(
            comp["ra_deg"], comp["dec_deg"], self.ra0, self.dec0
        )
        return np.asarray(
            [
                ck.gaussian_power_response(
                    sep, f, self.field_fwhm_deg, self.centre_freq_hz
                )
                for f in np.atleast_1d(freq_hz)
            ]
        ).reshape(np.shape(freq_hz))

    def intrinsic(self, comp: dict, freq_hz) -> np.ndarray:
        return ck.power_law(
            freq_hz, comp["flux_jy"], comp["ref_freq_hz"], comp.get("alpha", 0.0)
        )

    def apparent(self, comp: dict, freq_hz) -> np.ndarray:
        return self.intrinsic(comp, freq_hz) * self.beam(comp, freq_hz)

    def mfs(self, comp: dict) -> float:
        """Apparent flux in the MFS image, weighted like WSClean's output channels."""
        if comp["kind"] == "line":
            return float("nan")
        return ck.mfs_flux(
            self.apparent(comp, self.channels), self.channels, self.outputs
        )


# --------------------------------------------------------------------------- #
# run and output checks
# --------------------------------------------------------------------------- #


def check_outputs(manifest: dict, run_dir: Path, truth: dict) -> list[CheckResult]:
    results: list[CheckResult] = []

    def add(name: str, ok: bool, detail: str = "") -> None:
        results.append(
            CheckResult(name, PASS if ok else FAIL, detail=detail, level="outputs")
        )

    add(
        "manifest status completed",
        manifest.get("status") == "completed" and not manifest.get("errors"),
        f"status={manifest.get('status')}, errors={len(manifest.get('errors') or [])}",
    )
    milestones = manifest.get("milestones", [])
    names = {m["name"]: m for m in milestones}
    failed = [m["name"] for m in milestones if m["status"] == "failed"]
    add("no failed milestones", not failed, ", ".join(failed))
    unfinished = [
        m["name"]
        for m in milestones
        if m["name"].endswith("_started")
        and m["name"].replace("_started", "_completed") not in names
    ]
    add("every started stage completed", not unfinished, ", ".join(unfinished))
    required = BASE_MILESTONES + truth.get("required_milestones", [])
    required += [f"imaging_{tag}_completed" for tag in truth["imaging_tags"]]
    missing = [m for m in required if m not in names]
    add("required milestones recorded", not missing, ", ".join(missing) or "all")

    products = collect_products(manifest, run_dir)
    for tag in truth["imaging_tags"]:
        p = products.get(tag)
        has = p is not None and (p.image or p.cube or p.dirty)
        add(f"image product for block '{tag}'", bool(has))

    missing_files = [
        o["path"]
        for o in manifest.get("outputs", [])
        if not (run_dir / o["path"]).exists() and not Path(o["path"]).exists()
    ]
    add(
        "every recorded output exists",
        not missing_files,
        ", ".join(missing_files[:5]) or f"{len(manifest.get('outputs', []))} outputs",
    )
    weblog = run_dir / "weblog.html"
    add("weblog rendered", weblog.exists() and weblog.stat().st_size > 1000)

    logs = [
        run_dir / o["path"] for o in manifest.get("outputs", []) if o["kind"] == "log"
    ]
    problems = []
    for log in logs:
        if log.exists():
            problems += [
                line.strip()[:160]
                for line in log.read_text(errors="replace").splitlines()
                if LOG_PROBLEM.search(line)
            ]
    add("run log free of errors", not problems, problems[0] if problems else "")
    return results


# --------------------------------------------------------------------------- #
# science checks
# --------------------------------------------------------------------------- #


def _fit_component(image: Image, comp: dict, exp: Expectation, thr: dict):
    x, y = image.pixel(comp["ra_deg"], comp["dec_deg"])
    conv_fwhm = math.hypot(image.beam_arcsec, comp["major_arcsec"]) / 3600.0
    sigma_pix = conv_fwhm * ck.FWHM_TO_SIGMA / image.cell_deg
    half_box = int(math.ceil(2.5 * conv_fwhm / image.cell_deg))
    return ck.fit_gaussian(image.data, x, y, half_box, sigma_pix)


def check_gaussians(
    image: Image, comps: list[dict], exp: Expectation, thr: dict, rms: float = 0.0
) -> list[CheckResult]:
    results = []
    for comp in comps:
        expected = exp.mfs(comp)
        if rms > 0 and expected < thr["min_snr"] * rms:
            continue
        fit = _fit_component(image, comp, exp, thr)
        if not fit.ok:
            results.append(
                CheckResult(f"{comp['id']} Gaussian fit", FAIL, detail=fit.message)
            )
            continue
        results.append(
            ck.compare_relative(
                f"{comp['id']} integrated flux",
                fit.integrated_flux(image.beam_area_pix) * 1e3,
                expected * 1e3,
                thr["flux_rel"],
                "mJy",
            )
        )
        ra, dec = image.wcs.pixel_to_world_values(fit.x, fit.y)
        offset = ck.angular_separation_deg(ra, dec, comp["ra_deg"], comp["dec_deg"])
        results.append(
            ck.compare_at_most(
                f"{comp['id']} position offset",
                float(offset) * 3600.0,
                thr["position_beam_fraction"] * image.beam_arcsec,
                "arcsec",
            )
        )
    return results


def _aperture(image: Image, comp: dict) -> np.ndarray:
    x, y = image.pixel(comp["ra_deg"], comp["dec_deg"])
    radius = (comp["aperture_arcsec"] / 3600.0 + 2.0 * image.bmaj_deg) / image.cell_deg
    return ck.circular_mask(image.data.shape, x, y, radius)


def check_extended(
    image: Image,
    channel_images: list[Image],
    comps: list[dict],
    exp: Expectation,
    thr: dict,
    check_alpha: bool,
) -> list[CheckResult]:
    results = []
    for comp in comps:
        flux = ck.aperture_flux(image.data, _aperture(image, comp), image.beam_area_pix)
        results.append(
            ck.compare_relative(
                f"{comp['id']} integrated flux",
                flux * 1e3,
                exp.mfs(comp) * 1e3,
                thr["flux_rel"],
                "mJy",
            )
        )
        if check_alpha and len(channel_images) >= 2:
            freqs = [im.freq_hz for im in channel_images]
            corrected = [
                ck.aperture_flux(im.data, _aperture(im, comp), im.beam_area_pix)
                / float(exp.beam(comp, im.freq_hz))
                for im in channel_images
            ]
            results.append(
                ck.compare_absolute(
                    f"{comp['id']} spectral index",
                    ck.fit_spectral_index(freqs, corrected),
                    comp["alpha"],
                    thr["alpha_abs"],
                )
            )
    return results


def expected_map_image(comp: dict, image: Image, exp: Expectation) -> np.ndarray:
    """Model map times the beam, convolved to the restoring beam, on the image grid."""
    with fits.open(comp["model_path"]) as hdul:
        model = np.asarray(hdul[0].data, dtype=float).squeeze()
        mwcs = WCS(hdul[0].header).celestial
    mcell = abs(mwcs.wcs.cdelt[1])
    if comp.get("primary_beam", True):
        yy, xx = np.indices(model.shape)
        ra, dec = mwcs.pixel_to_world_values(xx, yy)
        sep = ck.angular_separation_deg(ra, dec, exp.ra0, exp.dec0)
        model = model * ck.gaussian_power_response(
            sep, exp.centre_freq_hz, exp.field_fwhm_deg, exp.centre_freq_hz
        )
    half = int(math.ceil(3 * image.bmaj_deg / mcell))
    kernel = ck.gaussian_kernel(
        image.bmaj_deg / mcell, image.bmin_deg / mcell, image.bpa_deg, half
    )
    smooth = fftconvolve(model, kernel, mode="same")
    yy, xx = np.indices(image.data.shape)
    ra, dec = image.wcs.pixel_to_world_values(xx, yy)
    mx, my = mwcs.world_to_pixel_values(ra, dec)
    return map_coordinates(smooth, [my, mx], order=1, cval=0.0)


def check_map_correlation(
    image: Image, comp: dict, exp: Expectation, thr: dict
) -> CheckResult:
    expected = expected_map_image(comp, image, exp)
    mask = expected > 0.02 * expected.max()
    return ck.compare_at_least(
        f"{comp['id']} correlation with model",
        ck.pearson(image.data, expected, mask),
        thr["correlation_min"],
    )


def check_lines(
    channel_images: list[Image], comps: list[dict], exp: Expectation, thr: dict
) -> list[CheckResult]:
    results = []
    freqs = np.asarray([im.freq_hz for im in channel_images])
    width = float(np.median(np.abs(np.diff(freqs))))
    for comp in comps:
        spectrum = [
            ck.aperture_flux(im.data, _aperture(im, comp), im.beam_area_pix)
            for im in channel_images
        ]
        line = ck.line_summary(freqs, spectrum)
        results.append(
            ck.compare_absolute(
                f"{comp['id']} line peak frequency",
                line["peak_freq_hz"] / 1e6,
                comp["line_centre_hz"] / 1e6,
                thr["peak_channels"] * width / 1e6,
                "MHz",
            )
        )
        intrinsic = comp["peak_jy"] * comp["line_sigma_hz"] * math.sqrt(2 * math.pi)
        expected = intrinsic * float(exp.beam(comp, comp["line_centre_hz"]))
        results.append(
            ck.compare_relative(
                f"{comp['id']} integrated line flux",
                line["integrated_jy_hz"] / 1e3,
                expected / 1e3,
                thr["flux_rel"],
                "Jy kHz",
            )
        )
    return results


def predicted_noise_rms(ms_path: Path, sefd_file: Path, eta_c: float) -> float:
    """Radiometer-equation image rms for the visibilities in ``ms_path``."""
    from casacore.tables import table

    sefd_rows = json.loads(Path(sefd_file).read_text())["antennas"]
    sefd_by_name = {row["name"]: float(row["sefd_jy"]) for row in sefd_rows}
    with table(str(ms_path / "ANTENNA"), ack=False) as ant:
        names = list(ant.getcol("NAME"))
    if all(name in sefd_by_name for name in names):
        sefd = np.asarray([sefd_by_name[name] for name in names])
    else:
        sefd = np.asarray([float(row["sefd_jy"]) for row in sefd_rows])[: len(names)]
    with table(str(ms_path / "SPECTRAL_WINDOW"), ack=False) as spw:
        widths = np.asarray(spw.getcol("CHAN_WIDTH"))[0]
    with table(str(ms_path), ack=False) as main:
        a1, a2 = main.getcol("ANTENNA1"), main.getcol("ANTENNA2")
        interval = main.getcol("INTERVAL")
        flag_row = main.getcol("FLAG_ROW")
    cross = (a1 != a2) & ~flag_row
    return ck.natural_image_rms(
        sefd[a1[cross]],
        sefd[a2[cross]],
        interval[cross],
        float(np.abs(widths).mean()),
        len(widths),
        eta_c,
    )


def check_noise(
    residual: Image,
    comps: list[dict],
    ms_path: Path,
    noise: dict,
    thr: dict,
) -> tuple[CheckResult, float]:
    predicted = predicted_noise_rms(ms_path, Path(noise["sefd_file"]), noise["eta_c"])
    keep = np.ones(residual.data.shape, dtype=bool)
    for comp in comps:
        x, y = residual.pixel(comp["ra_deg"], comp["dec_deg"])
        keep &= ~ck.circular_mask(keep.shape, x, y, 60.0 / 3600.0 / residual.cell_deg)
    measured = ck.robust_rms(residual.data[keep])
    return (
        ck.compare_relative(
            "image rms vs radiometer equation",
            measured * 1e6,
            predicted * 1e6,
            thr["rms_rel"],
            "µJy/beam",
        ),
        predicted,
    )


def check_dirty_image(dirty: Image, clean: Image, comps: list[dict]):
    """The OSKAR dirty image peaks on an input source and shows every source.

    The dirty image has no restoring beam and a different weighting, so only
    positions are checked: the global peak lies within half a (WSClean) beam
    of some input, and every input stands above 5 sigma of the dirty image.
    """
    y, x = np.unravel_index(np.nanargmax(dirty.data), dirty.data.shape)
    ra, dec = dirty.wcs.pixel_to_world_values(x, y)
    offsets = [
        float(ck.angular_separation_deg(ra, dec, c["ra_deg"], c["dec_deg"])) * 3600
        for c in comps
    ]
    nearest = int(np.argmin(offsets))
    peak = ck.compare_at_most(
        "OSKAR dirty peak on an input source",
        offsets[nearest],
        0.5 * clean.beam_arcsec,
        "arcsec",
    )
    peak.detail = comps[nearest]["id"]
    rms = ck.robust_rms(dirty.data)
    snr = []
    for comp in comps:
        px, py = dirty.pixel(comp["ra_deg"], comp["dec_deg"])
        box = dirty.data[
            int(round(py)) - 2 : int(round(py)) + 3,
            int(round(px)) - 2 : int(round(px)) + 3,
        ]
        snr.append(float(np.nanmax(box)) / rms if box.size and rms > 0 else np.nan)
    faintest = int(np.nanargmin(snr)) if np.isfinite(snr).any() else 0
    visible = ck.compare_at_least(
        "OSKAR dirty S/N of faintest input", snr[faintest], 5.0
    )
    visible.detail = comps[faintest]["id"]
    return [peak, visible]


# --------------------------------------------------------------------------- #
# entry point
# --------------------------------------------------------------------------- #


@dataclass
class Evaluation:
    results: list[CheckResult]
    figure: Optional[Image] = None
    noise_rms: Optional[float] = None


def evaluate_run(run_dir: Path, truth: dict, config: dict, thr: dict) -> Evaluation:
    manifest_path = run_dir / "run_manifest.json"
    if not manifest_path.exists():
        return Evaluation(
            [CheckResult("manifest written", FAIL, level="outputs", detail="missing")]
        )
    manifest = json.loads(manifest_path.read_text())
    results = check_outputs(manifest, run_dir, truth)
    if manifest.get("status") != "completed":
        return Evaluation(results)

    obs = config["observation"]
    centre_hz = obs["frequency_mhz"] * 1e6
    milestones = {m["name"]: m for m in manifest["milestones"]}
    fwhm = ck.expected_field_fwhm_deg(
        truth["telescope"], centre_hz, truth["image_fovs_deg"]
    )
    recorded = milestones["primary_beam_configured"]["details"]["field_fwhm_deg"]
    results.append(
        ck.compare_relative(
            "primary-beam field FWHM",
            recorded,
            fwhm,
            thr["run"]["beam_fwhm_rel"],
            "deg",
        )
    )
    exp = Expectation(truth, centre_hz, fwhm)
    products = collect_products(manifest, run_dir)
    clean = products["clean"]
    exp.outputs = output_channels(clean.channel_images)
    comps = truth["components"]
    gaussians = [c for c in comps if c["kind"] == "gaussian"]
    extended = [c for c in comps if c["kind"] == "extended"]
    lines = [c for c in comps if c["kind"] == "line"]
    evaluation = Evaluation(results)

    if lines:
        channels = sorted(
            (load_image(p) for p in clean.channel_images), key=lambda im: im.freq_hz
        )
        results += check_lines(channels, lines, exp, thr["line"])
        # peak intensity over channels shows every line in one image
        evaluation.figure = replace(
            channels[0],
            data=np.nanmax([im.data for im in channels], axis=0),
            freq_hz=None,
            label=f"peak intensity over {len(channels)} channel images",
        )
        return evaluation

    image = load_image(clean.image)
    evaluation.figure = image
    rms = 0.0
    if truth.get("noise"):
        ms_path = run_dir / "visibilities.MS"
        noise_result, rms = check_noise(
            load_image(clean.residual), comps, ms_path, truth["noise"], thr["noise"]
        )
        results.append(noise_result)
        evaluation.noise_rms = rms
    results += check_gaussians(image, gaussians, exp, thr["catalogue"], rms)

    if extended:
        channel_images = [load_image(p) for p in clean.channel_images]
        results += check_extended(
            image,
            channel_images,
            extended,
            exp,
            thr["extended"],
            truth.get("check_alpha", False),
        )
        for comp in extended:
            if comp.get("model_path"):
                results.append(check_map_correlation(image, comp, exp, thr["extended"]))

    if truth.get("check_total_flux") and clean.model is not None:
        model = load_image(clean.model)
        results.append(
            ck.compare_relative(
                "total CLEAN flux = sum of inputs",
                float(np.nansum(model.data)) * 1e3,
                sum(exp.mfs(c) for c in gaussians + extended) * 1e3,
                thr["run"]["total_flux_rel"],
                "mJy",
            )
        )

    dirty = products.get("dirty")
    if dirty and dirty.dirty and gaussians:
        results += check_dirty_image(load_image(dirty.dirty[0]), image, gaussians)
    return evaluation
