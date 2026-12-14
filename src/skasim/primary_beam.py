"""Shared Gaussian primary-beam model used for every sky component.

OSKAR attenuates catalogue sources with its ``Gaussian beam`` station type.
Image models are predicted by WSClean, which applies no beam, so skasim
multiplies them by the same response before prediction. Both paths obtain the
beam from :class:`GaussianStationBeam` so they cannot drift apart.

OSKAR semantics (``oskar_station_beam_gaussian``, verified against the OSKAR
source):

* the FWHM parameter describes the station **field (voltage)** pattern
  ``E(l, m) = exp(-(l^2 + m^2) / (2 sigma^2))`` with
  ``sigma = sin(FWHM) / (2 sqrt(2 ln 2))``;
* the FWHM scales as ``ref_freq / freq``;
* the beam peaks at 1 in the beam direction (the phase centre here).

Visibilities see the product of two identical station beams, so a source at
angular distance ``theta`` from the phase centre is attenuated by the power
pattern ``E^2 = exp(-sin^2(theta) / sigma^2)``. Its FWHM is close to
``FWHM / sqrt(2)``.

Karabo passes ``gauss_beam_fwhm_deg`` through unchanged as the field FWHM
unless ``enable_power_pattern=True``; skasim does not set that flag.

The run beam (:func:`antenna_beam`) has a power FWHM of ``1.25 lambda / D`` at
the band centre for the telescope's dish diameter ``D``. skasim converts it to
the field FWHM OSKAR expects with the exact relation
``sin(field FWHM) = 2 sqrt(2) sin(power FWHM / 2)``, close to ``sqrt(2)`` times
the power FWHM. The beam does not depend on the imaging field of view.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Union

import numpy as np

_FWHM_TO_SIGMA = 1.0 / (2.0 * math.sqrt(2.0 * math.log(2.0)))
_SPEED_OF_LIGHT_M_S = 299_792_458.0
# power-pattern FWHM of a dish, in units of lambda / D
POWER_FWHM_LAMBDA_OVER_D = 1.25
# OSKAR's sigma = sin(field FWHM) / (2 sqrt(2 ln 2)) grows with the FWHM only up
# to 90 deg; past that the beam would narrow as the frequency falls.
MAX_FIELD_FWHM_DEG = 90.0
# the power FWHM whose field FWHM is 90 deg: 2 asin(1 / (2 sqrt 2)), ~41.4 deg
MAX_POWER_FWHM_DEG = 2.0 * math.degrees(math.asin(1.0 / (2.0 * math.sqrt(2.0))))

ArrayLike = Union[float, np.ndarray]


@dataclass(frozen=True)
class GaussianStationBeam:
    """OSKAR-equivalent Gaussian station beam centred on the phase centre."""

    field_fwhm_deg: float
    ref_freq_hz: float
    # provenance only: the dish diameter the FWHM was derived from
    dish_diameter_m: Optional[float] = None

    @classmethod
    def from_power_fwhm(
        cls,
        power_fwhm_deg: float,
        ref_freq_hz: float,
        dish_diameter_m: Optional[float] = None,
    ) -> "GaussianStationBeam":
        """Build the beam whose power-pattern FWHM at ``ref_freq_hz`` is given.

        Inverts :meth:`power_fwhm_deg` exactly:
        ``sin(field FWHM) = 2 sqrt(2) sin(power FWHM / 2)``. The power FWHM
        must lie below :data:`MAX_POWER_FWHM_DEG`, where the field FWHM
        reaches 90 deg.
        """
        if not 0.0 < power_fwhm_deg < MAX_POWER_FWHM_DEG:
            raise ValueError(
                f"a {power_fwhm_deg:.4g} deg power FWHM is outside OSKAR's "
                f"Gaussian station beam, which needs 0 < FWHM < "
                f"{MAX_POWER_FWHM_DEG:.4g} deg"
            )
        sin_field = 2.0 * math.sqrt(2.0) * math.sin(math.radians(power_fwhm_deg) / 2.0)
        return cls(
            field_fwhm_deg=math.degrees(math.asin(sin_field)),
            ref_freq_hz=ref_freq_hz,
            dish_diameter_m=dish_diameter_m,
        )

    def __post_init__(self) -> None:
        if not 0.0 < self.field_fwhm_deg < MAX_FIELD_FWHM_DEG:
            raise ValueError(
                f"field_fwhm_deg must lie in (0, {MAX_FIELD_FWHM_DEG:g}), got "
                f"{self.field_fwhm_deg}"
            )
        if not self.ref_freq_hz > 0:
            raise ValueError(f"ref_freq_hz must be > 0, got {self.ref_freq_hz}")

    def min_valid_freq_hz(self) -> float:
        """Return the frequency below which the field FWHM exceeds 90 deg."""
        return self.field_fwhm_deg * self.ref_freq_hz / MAX_FIELD_FWHM_DEG

    def check_frequency(self, freq_hz: float) -> None:
        """Raise if the beam is not valid at ``freq_hz``.

        The field FWHM scales as ``ref_freq / freq``; once it passes 90 deg the
        Gaussian beam narrows as the frequency falls, so such channels are
        rejected rather than attenuated with a reversed frequency dependence.
        """
        if not freq_hz > 0:
            raise ValueError(f"freq_hz must be > 0, got {freq_hz}")
        if freq_hz <= self.min_valid_freq_hz():
            raise ValueError(
                f"the Gaussian station beam is not valid at {freq_hz / 1e6:.6g} "
                f"MHz: its field FWHM would exceed {MAX_FIELD_FWHM_DEG:g} deg "
                f"below {self.min_valid_freq_hz() / 1e6:.6g} MHz"
            )

    def oskar_params(self) -> dict:
        """Return the Karabo ``InterferometerSimulation`` beam parameters."""
        return {
            "station_type": "Gaussian beam",
            "gauss_beam_fwhm_deg": self.field_fwhm_deg,
            "gauss_ref_freq_hz": self.ref_freq_hz,
        }

    def _sigma(self, freq_hz: float) -> float:
        self.check_frequency(freq_hz)
        field_fwhm_rad = math.radians(self.field_fwhm_deg * self.ref_freq_hz / freq_hz)
        return math.sin(field_fwhm_rad) * _FWHM_TO_SIGMA

    def power_response(self, separation_deg: ArrayLike, freq_hz: float) -> np.ndarray:
        """Return the visibility (power) attenuation at ``separation_deg``."""
        sin_theta = np.sin(np.radians(np.asarray(separation_deg, dtype=float)))
        return np.exp(-(sin_theta**2) / self._sigma(freq_hz) ** 2)

    def power_fwhm_deg(self, freq_hz: float) -> float:
        """Return the power-pattern FWHM at ``freq_hz``."""
        # E^2 = 1/2  ->  sin(theta_half) = sigma * sqrt(ln 2)
        half = math.asin(self._sigma(freq_hz) * math.sqrt(math.log(2.0)))
        return 2.0 * math.degrees(half)

    def as_dict(self) -> dict:
        """Return a JSON-serializable provenance record."""
        record = {
            "model": "oskar_gaussian_station_beam",
            "field_fwhm_deg": self.field_fwhm_deg,
            "ref_freq_hz": self.ref_freq_hz,
            "power_fwhm_deg_at_ref": self.power_fwhm_deg(self.ref_freq_hz),
            "centre": "phase_centre",
        }
        if self.dish_diameter_m is not None:
            record["dish_diameter_m"] = self.dish_diameter_m
            record["power_fwhm_rule"] = "1.25 lambda/D at ref_freq_hz"
        return record


def antenna_beam(dish_diameter_m: float, ref_freq_hz: float) -> GaussianStationBeam:
    """Return the run beam: power FWHM ``1.25 lambda / D`` at ``ref_freq_hz``.

    One Gaussian beam is used for every station, so arrays with mixed dish
    sizes are approximated by the single diameter ``D``.
    """
    if not dish_diameter_m > 0:
        raise ValueError(f"dish_diameter_m must be > 0, got {dish_diameter_m}")
    if not ref_freq_hz > 0:
        raise ValueError(f"ref_freq_hz must be > 0, got {ref_freq_hz}")
    wavelength_m = _SPEED_OF_LIGHT_M_S / ref_freq_hz
    power_fwhm_deg = math.degrees(
        POWER_FWHM_LAMBDA_OVER_D * wavelength_m / dish_diameter_m
    )
    return GaussianStationBeam.from_power_fwhm(
        power_fwhm_deg, ref_freq_hz, dish_diameter_m=dish_diameter_m
    )


def angular_separation_deg(
    ra_deg: ArrayLike, dec_deg: ArrayLike, ra0_deg: ArrayLike, dec0_deg: ArrayLike
) -> np.ndarray:
    """Great-circle separation (Vincenty formula) in degrees; broadcasts."""
    ra = np.radians(np.asarray(ra_deg, dtype=float))
    dec = np.radians(np.asarray(dec_deg, dtype=float))
    ra0 = np.radians(np.asarray(ra0_deg, dtype=float))
    dec0 = np.radians(np.asarray(dec0_deg, dtype=float))
    dra = ra - ra0
    sin_dec, cos_dec = np.sin(dec), np.cos(dec)
    sin_dec0, cos_dec0 = np.sin(dec0), np.cos(dec0)
    num = np.hypot(
        cos_dec * np.sin(dra),
        cos_dec0 * sin_dec - sin_dec0 * cos_dec * np.cos(dra),
    )
    den = sin_dec0 * sin_dec + cos_dec0 * cos_dec * np.cos(dra)
    return np.degrees(np.arctan2(num, den))


def pixel_to_icrs_deg(wcs, x: ArrayLike, y: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """ICRS RA and Dec (degrees) of 0-based pixel positions of a celestial WCS.

    RA/Dec WCS are evaluated directly. Other frames, e.g. Galactic GLON/GLAT,
    are transformed to ICRS, so the result can be compared with the phase
    centre or fed to an RA/Dec WCS.
    """
    if str(wcs.wcs.lngtyp).strip().upper() == "RA":
        ra, dec = wcs.all_pix2world(x, y, 0)
        return np.asarray(ra), np.asarray(dec)
    world = wcs.pixel_to_world(x, y).icrs
    return np.asarray(world.ra.deg), np.asarray(world.dec.deg)


__all__ = [
    "GaussianStationBeam",
    "angular_separation_deg",
    "pixel_to_icrs_deg",
    "antenna_beam",
]
