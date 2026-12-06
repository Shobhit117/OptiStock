"""
Hindu lunisolar (Panchanga) calendar features and festival-date derivation (`HinduCalendar`).

What this module does
---------------------
Computes, for every civil date and a reference location (default: New Delhi), the core
Panchanga quantities needed for retail demand modeling:

| Column | Meaning |
|---|---|
| ``tithi`` | lunar day 1..30 prevailing at local sunrise (*udaya tithi*); 1-15 Shukla, 16-30 Krishna |
| ``paksha_day`` | 1..15 position within the fortnight |
| ``is_shukla_paksha`` | 1 in the waxing fortnight |
| ``masa`` / ``masa_name`` | lunar month (1 = Chaitra ... 12 = Phalguna), ``amanta`` or ``purnimanta`` reckoning |
| ``masa_amanta`` | amanta month number (always present; used for matching and festival rules) |
| ``is_adhika_masa`` | 1 inside an intercalary (*adhika*) month |
| ``hindu_year`` | lunisolar year (Gregorian year in which its nija Chaitra began); Vikram Samvat = ``hindu_year + 57`` |
| ``lunar_phase_sin`` / ``lunar_phase_cos`` | continuous lunar cycle from the Sun-Moon elongation at sunrise |
| ``is_purnima`` / ``is_amavasya`` / ``is_ekadashi`` | full moon, new moon, 11th tithi of either paksha |
| ``is_shravan`` | 1 in the month of Shravana (per selected month reckoning) |
| ``is_navratri`` | 1 during Sharad Navratri (Ashvin Shukla 1-9) and, optionally, Chaitra Navratri |
| ``solar_rashi`` | sidereal zodiac sign of the Sun (0 = Mesha ... 11 = Mina), i.e. the solar month |

:meth:`HinduCalendar.festival_events` derives the dates of major festivals (Diwali, Holi,
Navratri, Dussehra, Raksha Bandhan, Janmashtami, Ganesh Chaturthi, Maha Shivaratri,
Makar Sankranti, ...) from (masa, tithi, observance-time) rules, returning a table that
plugs straight into :class:`EventCalendar`.

How it is computed
------------------
A built-in, dependency-free astronomical engine (truncated Meeus series, chapters 25 and 47)
gives the tropical longitudes of the Sun (~0.01 deg) and the Moon (~0.02-0.05 deg); the
sidereal (Lahiri) longitude uses a linear ayanamsa approximation. Sunrise/sunset come from
the NOAA approximation (~1-2 minutes). A tithi spans 12 deg of elongation (~23.6 hours), so
tithi transition times are accurate to a few minutes. New moons are located by Newton
iteration on the elongation; a lunar month with no solar ingress (*sankranti*) is adhika.

Accuracy and caveats
--------------------
- Results match published Drik Panchang dates for the overwhelming majority of days. Dates
  where a tithi boundary falls within a few minutes of sunrise (or of the observance time
  for festivals) can differ by one day from a given almanac.
- Festival observance follows simplified rules (tithi prevailing at sunrise / midday /
  afternoon / pradosh / midnight). Regional traditions (e.g. Bengali vs. North Indian
  calendars, Smarta vs. Vaishnava Ekadashi) differ. For production use, validate the
  derived dates against an official almanac for your region, or pass an explicit festival
  table to :class:`EventCalendar` (which always takes precedence in your own pipeline).
- For a full astronomical engine (Swiss Ephemeris) see the optional libraries listed in
  ``docs/guides/feature-engineering.md``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar, Sequence

import numpy as np
import pandas as pd

from probabilistic_modeling.features.calendars.base import CalendarSource, register_source

MASA_NAMES: dict[int, str] = {
    1: "chaitra",
    2: "vaishakha",
    3: "jyeshtha",
    4: "ashadha",
    5: "shravana",
    6: "bhadrapada",
    7: "ashvin",
    8: "kartika",
    9: "margashirsha",
    10: "pausha",
    11: "magha",
    12: "phalguna",
}

_UNIX_EPOCH_JD = 2440587.5
_J2000 = 2451545.0
_SYNODIC_RATE = 360.0 / 29.530588853  # deg / day mean elongation rate
_D2R = np.pi / 180.0

# ---------------------------------------------------------------------------
# Astronomical engine (vectorized NumPy)
# ---------------------------------------------------------------------------


def _norm360(x: np.ndarray) -> np.ndarray:
    return np.mod(x, 360.0)


def sun_longitude(jd: np.ndarray) -> np.ndarray:
    """Apparent tropical ecliptic longitude of the Sun in degrees (Meeus ch. 25, low precision)."""
    t = (np.asarray(jd, dtype=np.float64) - _J2000) / 36525.0
    l0 = 280.46646 + 36000.76983 * t + 0.0003032 * t * t
    m = (357.52911 + 35999.05029 * t - 0.0001537 * t * t) * _D2R
    c = (
        (1.914602 - 0.004817 * t - 0.000014 * t * t) * np.sin(m)
        + (0.019993 - 0.000101 * t) * np.sin(2 * m)
        + 0.000289 * np.sin(3 * m)
    )
    omega = (125.04 - 1934.136 * t) * _D2R
    return _norm360(l0 + c - 0.00569 - 0.00478 * np.sin(omega))


# (D, M, M', F, coefficient in 1e-6 deg) — principal periodic terms of the Moon's longitude (Meeus Table 47.A)
_MOON_TERMS = np.array(
    [
        (0, 0, 1, 0, 6288774), (2, 0, -1, 0, 1274027), (2, 0, 0, 0, 658314), (0, 0, 2, 0, 213618),
        (0, 1, 0, 0, -185116), (0, 0, 0, 2, -114332), (2, 0, -2, 0, 58793), (2, -1, -1, 0, 57066),
        (2, 0, 1, 0, 53322), (2, -1, 0, 0, 45758), (0, 1, -1, 0, -40923), (1, 0, 0, 0, -34720),
        (0, 1, 1, 0, -30383), (2, 0, 0, -2, 15327), (0, 0, 1, 2, -12528), (0, 0, 1, -2, 10980),
        (4, 0, -1, 0, 10675), (0, 0, 3, 0, 10034), (4, 0, -2, 0, 8548), (2, 1, -1, 0, -7888),
        (2, 1, 0, 0, -6766), (1, 0, -1, 0, -5163), (1, 1, 0, 0, 4987), (2, -1, 1, 0, 4036),
        (2, 0, 2, 0, 3994), (4, 0, 0, 0, 3861), (2, 0, -3, 0, 3665), (0, 1, -2, 0, -2689),
        (2, 0, -1, 2, -2602), (2, -1, -2, 0, 2390), (1, 0, 1, 0, -2348), (2, -2, 0, 0, 2236),
        (0, 1, 2, 0, -2120), (0, 2, 0, 0, -2069), (2, -2, -1, 0, 2048), (2, 0, 1, -2, -1773),
        (2, 0, 0, 2, -1595), (4, -1, -1, 0, 1215), (0, 0, 2, 2, -1110), (3, 0, -1, 0, -892),
        (2, 1, 1, 0, -810), (4, -1, -2, 0, 759), (0, 2, -1, 0, -713), (2, 2, -1, 0, -700),
        (2, 1, -2, 0, 691), (2, -1, 0, -2, 596), (4, 0, 1, 0, 549), (0, 0, 4, 0, 537),
        (4, -1, 0, 0, 520), (1, 0, -2, 0, -487), (2, 1, 0, -2, -399), (0, 0, 2, -2, -381),
        (1, 1, 1, 0, 351), (3, 0, -2, 0, -340), (4, 0, -3, 0, 330), (2, -1, 2, 0, 327),
        (0, 2, 1, 0, -323), (1, 1, -1, 0, 299), (2, 0, 3, 0, 294),
    ],
    dtype=np.float64,
)


def moon_longitude(jd: np.ndarray) -> np.ndarray:
    """Tropical ecliptic longitude of the Moon in degrees (Meeus ch. 47, 59 principal terms + additive terms)."""
    jd = np.asarray(jd, dtype=np.float64)
    t = (jd - _J2000) / 36525.0
    lp = 218.3164477 + 481267.88123421 * t - 0.0015786 * t * t
    d = 297.8501921 + 445267.1114034 * t - 0.0018819 * t * t
    m = 357.5291092 + 35999.0502909 * t - 0.0001536 * t * t
    mp = 134.9633964 + 477198.8675055 * t + 0.0087414 * t * t
    f = 93.2720950 + 483202.0175233 * t - 0.0036539 * t * t
    e = 1.0 - 0.002516 * t - 0.0000074 * t * t
    a1 = 119.75 + 131.849 * t
    a2 = 53.09 + 479264.290 * t

    cd, cm, cmp, cf, coef = (_MOON_TERMS[:, i][:, None] for i in range(5))
    arg = (cd * d[None, :] + cm * m[None, :] + cmp * mp[None, :] + cf * f[None, :]) * _D2R
    abs_m = np.abs(cm)
    e_fac = np.where(abs_m == 1, e[None, :], np.where(abs_m == 2, (e * e)[None, :], 1.0))
    sigma_l = np.sum(coef * e_fac * np.sin(arg), axis=0)
    sigma_l += 3958.0 * np.sin(a1 * _D2R) + 1962.0 * np.sin((lp - f) * _D2R) + 318.0 * np.sin(a2 * _D2R)
    return _norm360(lp + sigma_l / 1e6)


def lahiri_ayanamsa(jd: np.ndarray) -> np.ndarray:
    """Linear approximation of the Lahiri (Chitrapaksha) ayanamsa in degrees (23.853 deg at J2000, 50.28''/yr)."""
    years = (np.asarray(jd, dtype=np.float64) - _J2000) / 365.25
    return 23.853 + years * (50.28 / 3600.0)


def elongation(jd: np.ndarray) -> np.ndarray:
    """Moon - Sun longitude difference in degrees, in ``[0, 360)``."""
    return _norm360(moon_longitude(jd) - sun_longitude(jd))


def sidereal_sun_longitude(jd: np.ndarray) -> np.ndarray:
    return _norm360(sun_longitude(jd) - lahiri_ayanamsa(jd))


def tithi_at(jd: np.ndarray) -> np.ndarray:
    """Tithi number 1..30 prevailing at Julian Day ``jd``."""
    return (np.floor(elongation(jd) / 12.0).astype(np.int64) % 30) + 1


def _date_to_jd0(dates: pd.DatetimeIndex) -> np.ndarray:
    """Julian Day at 00:00 UTC of each (naive, normalized) date."""
    days = dates.to_numpy(dtype="datetime64[D]").astype(np.int64).astype(np.float64)
    return days + _UNIX_EPOCH_JD


def sunrise_sunset_jd(dates: pd.DatetimeIndex, lat: float, lon: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Approximate sunrise and sunset Julian Days (UTC) for local civil ``dates`` at (``lat``, ``lon``)
    using the NOAA equation-of-time / declination approximation (refraction-corrected 90.833 deg zenith).
    """
    doy = dates.day_of_year.to_numpy().astype(np.float64)
    gamma = 2.0 * np.pi / 365.0 * (doy - 1.0)
    eqtime = 229.18 * (
        0.000075 + 0.001868 * np.cos(gamma) - 0.032077 * np.sin(gamma)
        - 0.014615 * np.cos(2 * gamma) - 0.040849 * np.sin(2 * gamma)
    )
    decl = (
        0.006918 - 0.399912 * np.cos(gamma) + 0.070257 * np.sin(gamma)
        - 0.006758 * np.cos(2 * gamma) + 0.000907 * np.sin(2 * gamma)
        - 0.002697 * np.cos(3 * gamma) + 0.00148 * np.sin(3 * gamma)
    )
    phi = lat * _D2R
    cos_ha = np.cos(90.833 * _D2R) / (np.cos(phi) * np.cos(decl)) - np.tan(phi) * np.tan(decl)
    ha = np.degrees(np.arccos(np.clip(cos_ha, -1.0, 1.0)))
    jd0 = _date_to_jd0(dates)
    rise = jd0 + (720.0 - 4.0 * (lon + ha) - eqtime) / 1440.0
    sett = jd0 + (720.0 - 4.0 * (lon - ha) - eqtime) / 1440.0
    return rise, sett


def new_moons_between(jd_start: float, jd_end: float) -> np.ndarray:
    """Julian Days of all new moons (elongation = 0) in ``[jd_start, jd_end]``, ascending."""
    grid = np.arange(np.floor(jd_start) - 1.0, np.ceil(jd_end) + 2.0, 1.0)
    el = elongation(grid)
    wraps = np.nonzero(el[1:] < el[:-1])[0]
    t = grid[wraps] + (360.0 - el[wraps]) / _SYNODIC_RATE
    for _ in range(6):
        err = np.mod(elongation(t) + 180.0, 360.0) - 180.0
        t = t - err / _SYNODIC_RATE
    t = np.unique(np.round(t, 8))
    return t[(t >= jd_start) & (t <= jd_end)]


def solar_ingress_between(jd_start: float, jd_end: float, target_deg: float) -> np.ndarray:
    """Julian Days when the sidereal (Lahiri) Sun crosses ``target_deg`` within ``[jd_start, jd_end]``."""
    grid = np.arange(np.floor(jd_start) - 1.0, np.ceil(jd_end) + 2.0, 1.0)
    rel = np.mod(sidereal_sun_longitude(grid) - target_deg, 360.0)
    crosses = np.nonzero(rel[1:] < rel[:-1])[0]
    t = grid[crosses] + (360.0 - rel[crosses]) / 0.98565
    for _ in range(5):
        err = np.mod(sidereal_sun_longitude(t) - target_deg + 180.0, 360.0) - 180.0
        t = t - err / 0.98565
    return t[(t >= jd_start) & (t <= jd_end)]


# ---------------------------------------------------------------------------
# Festival rules
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FestivalRule:
    """
    Rule locating a festival in the lunisolar calendar.

    ``masa`` / ``tithi`` are in **amanta** reckoning (tithi 1..30, 16..30 = Krishna paksha).
    ``observance`` is the local time at which the tithi must prevail: ``"sunrise"``, ``"midday"``,
    ``"aparahna"`` (afternoon), ``"pradosh"`` (~1.5h after sunset) or ``"nishita"`` (midnight).
    Solar festivals set ``solar_ingress_deg`` (sidereal longitude the Sun enters) instead.
    ``offset_days`` shifts the located date (e.g. Holi = Holika Dahan + 1).
    ``min_hours_after_sunrise``: with ``observance="sunrise"``, the tithi must still prevail this many
    hours after sunrise, otherwise the festival moves to the previous day (Raksha Bandhan's 6-ghati rule).
    Observance ``"pradosh_bhadra"`` implements the Holika Dahan rule: pradosh-vyapini Purnima free of
    Bhadra (first half of Purnima); if Bhadra lasts beyond midnight, the next day is used when Purnima
    still prevails at its sunrise.
    """

    name: str
    event_type: str = "hindu_festival"
    masa: int | None = None
    tithi: int | None = None
    observance: str = "sunrise"
    duration_days: int = 1
    offset_days: int = 0
    solar_ingress_deg: float | None = None
    min_hours_after_sunrise: float | None = None


DEFAULT_FESTIVAL_RULES: tuple[FestivalRule, ...] = (
    FestivalRule("makar_sankranti", event_type="hindu_solar_festival", solar_ingress_deg=270.0),
    FestivalRule("baisakhi", event_type="hindu_solar_festival", solar_ingress_deg=0.0),
    FestivalRule("ugadi_gudi_padwa", masa=1, tithi=1, observance="sunrise"),
    FestivalRule("chaitra_navratri", masa=1, tithi=1, observance="sunrise", duration_days=9, event_type="hindu_festival_period"),
    FestivalRule("ram_navami", masa=1, tithi=9, observance="midday"),
    FestivalRule("akshaya_tritiya", masa=2, tithi=3, observance="midday"),
    FestivalRule("raksha_bandhan", masa=5, tithi=15, observance="sunrise", min_hours_after_sunrise=2.4),
    FestivalRule("krishna_janmashtami", masa=5, tithi=23, observance="sunrise"),
    FestivalRule("ganesh_chaturthi", masa=6, tithi=4, observance="midday"),
    FestivalRule("sharad_navratri", masa=7, tithi=1, observance="sunrise", duration_days=9, event_type="hindu_festival_period"),
    FestivalRule("dussehra", masa=7, tithi=10, observance="aparahna"),
    FestivalRule("karva_chauth", masa=7, tithi=19, observance="pradosh"),
    FestivalRule("dhanteras", masa=7, tithi=28, observance="pradosh"),
    FestivalRule("diwali", masa=7, tithi=30, observance="pradosh"),
    FestivalRule("govardhan_puja", masa=8, tithi=1, observance="sunrise"),
    FestivalRule("bhai_dooj", masa=8, tithi=2, observance="aparahna"),
    FestivalRule("chhath_puja", masa=8, tithi=6, observance="sunrise"),
    FestivalRule("maha_shivaratri", masa=11, tithi=29, observance="nishita"),
    FestivalRule("holika_dahan", masa=12, tithi=15, observance="pradosh_bhadra"),
    FestivalRule("holi", masa=12, tithi=15, observance="pradosh_bhadra", offset_days=1),
)


# ---------------------------------------------------------------------------
# Calendar source
# ---------------------------------------------------------------------------


@register_source
class HinduCalendar(CalendarSource):
    """
    Hindu lunisolar (Panchanga) calendar source.

    Parameters
    ----------
    latitude, longitude : float
        Reference location for sunrise-based tithi assignment (default New Delhi).
    utc_offset_hours : float
        Local civil-time offset used to assign solar ingress instants to local dates (IST = 5.5).
    month_scheme : {"amanta", "purnimanta"}
        Month reckoning for the ``masa`` / ``masa_name`` / ``is_shravan`` columns. Amanta months end
        on the new moon (South & West India); purnimanta months end on the full moon (North India).
        ``masa_amanta`` is always provided as well.
    include_chaitra_navratri : bool
        Whether ``is_navratri`` also flags Chaitra Navratri (Chaitra Shukla 1-9).
    festival_names : sequence of str, optional
        Subset of :data:`DEFAULT_FESTIVAL_RULES` names returned by :meth:`festival_events`
        (``None`` = all).
    """

    kind: ClassVar[str] = "hindu"

    def __init__(
        self,
        latitude: float = 28.6139,
        longitude: float = 77.2090,
        utc_offset_hours: float = 5.5,
        month_scheme: str = "amanta",
        include_chaitra_navratri: bool = True,
        festival_names: Sequence[str] | None = None,
    ):
        if month_scheme not in ("amanta", "purnimanta"):
            raise ValueError("month_scheme must be 'amanta' or 'purnimanta'")
        self.latitude = float(latitude)
        self.longitude = float(longitude)
        self.utc_offset_hours = float(utc_offset_hours)
        self.month_scheme = month_scheme
        self.include_chaitra_navratri = bool(include_chaitra_navratri)
        self.festival_names = list(festival_names) if festival_names is not None else None

    def params(self) -> dict[str, Any]:
        return {
            "latitude": self.latitude,
            "longitude": self.longitude,
            "utc_offset_hours": self.utc_offset_hours,
            "month_scheme": self.month_scheme,
            "include_chaitra_navratri": self.include_chaitra_navratri,
            "festival_names": list(self.festival_names) if self.festival_names is not None else None,
        }

    def categorical_columns(self) -> list[str]:
        return ["masa_name"]

    # -- core lunisolar table ------------------------------------------------
    def _lunar_months(self, jd_start: float, jd_end: float) -> pd.DataFrame:
        """Table of amanta lunar months (start/end new moons, masa, adhika flag, hindu_year)."""
        nm = new_moons_between(jd_start - 420.0, jd_end + 60.0)
        rashi = np.floor(sidereal_sun_longitude(nm) / 30.0).astype(np.int64) % 12
        masa = (rashi + 1) % 12 + 1
        adhika = np.zeros(len(nm), dtype=bool)
        adhika[:-1] = rashi[:-1] == rashi[1:]
        months = pd.DataFrame({"start_jd": nm[:-1], "end_jd": nm[1:], "masa": masa[:-1], "is_adhika": adhika[:-1]})
        start_dates = pd.to_datetime((months["start_jd"] - _UNIX_EPOCH_JD + self.utc_offset_hours / 24.0), unit="D")
        is_new_year = (months["masa"] == 1) & (~months["is_adhika"])
        year_at_start = pd.Series(np.where(is_new_year, start_dates.dt.year, np.nan), index=months.index).ffill()
        first_year = start_dates.dt.year[is_new_year].iloc[0] if is_new_year.any() else start_dates.dt.year.iloc[0]
        months["hindu_year"] = year_at_start.fillna(first_year - 1).astype(np.int64)
        return months

    def _day_table(self, dates: pd.DatetimeIndex) -> pd.DataFrame:
        dates = pd.DatetimeIndex(dates).normalize()
        rise, sett = sunrise_sunset_jd(dates, self.latitude, self.longitude)
        months = self._lunar_months(float(rise.min()), float(rise.max()))
        idx = np.searchsorted(months["start_jd"].to_numpy(), rise, side="right") - 1
        if (idx < 0).any():  # pragma: no cover - guarded by the 420-day margin
            raise RuntimeError("Lunar month table does not cover the requested dates")
        el = elongation(rise)
        tithi = (np.floor(el / 12.0).astype(np.int64) % 30) + 1
        out = pd.DataFrame({"date": dates})
        out["_rise_jd"] = rise
        out["_set_jd"] = sett
        out["tithi"] = tithi
        out["paksha_day"] = ((tithi - 1) % 15) + 1
        out["is_shukla_paksha"] = (tithi <= 15).astype(np.int64)
        masa_am = months["masa"].to_numpy()[idx]
        out["masa_amanta"] = masa_am.astype(np.int64)
        out["is_adhika_masa"] = months["is_adhika"].to_numpy()[idx].astype(np.int64)
        out["hindu_year"] = months["hindu_year"].to_numpy()[idx].astype(np.int64)
        out["_month_idx"] = idx
        return out

    def build(self, dates: pd.DatetimeIndex) -> pd.DataFrame:
        tbl = self._day_table(pd.DatetimeIndex(dates))
        tithi = tbl["tithi"].to_numpy()
        masa_am = tbl["masa_amanta"].to_numpy()
        if self.month_scheme == "purnimanta":
            masa = np.where(tithi > 15, masa_am % 12 + 1, masa_am)
        else:
            masa = masa_am
        el = elongation(tbl["_rise_jd"].to_numpy())
        out = tbl[["date", "tithi", "paksha_day", "is_shukla_paksha", "masa_amanta", "is_adhika_masa", "hindu_year"]].copy()
        out["masa"] = masa.astype(np.int64)
        out["masa_name"] = pd.Series(masa).map(MASA_NAMES).to_numpy()
        out["lunar_phase_sin"] = np.sin(el * _D2R)
        out["lunar_phase_cos"] = np.cos(el * _D2R)
        out["is_purnima"] = (tithi == 15).astype(np.int64)
        out["is_amavasya"] = (tithi == 30).astype(np.int64)
        out["is_ekadashi"] = ((tithi == 11) | (tithi == 26)).astype(np.int64)
        out["is_shravan"] = (masa == 5).astype(np.int64)
        nija = tbl["is_adhika_masa"].to_numpy() == 0
        navratri = nija & (masa_am == 7) & (tithi <= 9)
        if self.include_chaitra_navratri:
            navratri |= nija & (masa_am == 1) & (tithi <= 9)
        out["is_navratri"] = navratri.astype(np.int64)
        out["solar_rashi"] = (
            np.floor(sidereal_sun_longitude(tbl["_rise_jd"].to_numpy()) / 30.0).astype(np.int64) % 12
        )
        return out

    # -- festivals -----------------------------------------------------------
    def _observance_jd(self, tbl: pd.DataFrame, observance: str) -> np.ndarray:
        rise = tbl["_rise_jd"].to_numpy()
        sett = tbl["_set_jd"].to_numpy()
        if observance == "sunrise":
            return rise
        if observance == "midday":
            return 0.5 * (rise + sett)
        if observance == "aparahna":  # start of the 4th of 5 daytime parts
            return rise + 0.6 * (sett - rise)
        if observance == "pradosh":
            return sett + 1.5 / 24.0
        if observance == "nishita":
            return sett + 0.5 * (1.0 - (sett - rise))
        raise ValueError(f"Unknown observance '{observance}'")

    def festival_events(
        self,
        start: Any,
        end: Any,
        rules: Sequence[FestivalRule] | None = None,
    ) -> pd.DataFrame:
        """
        Derives festival dates in ``[start, end]``.

        Returns
        -------
        pd.DataFrame
            Columns ``["date", "event_name", "event_type", "duration_days"]`` (one row per
            festival occurrence; ``date`` is the first day of the festival).
        """
        rules = list(rules) if rules is not None else list(DEFAULT_FESTIVAL_RULES)
        if self.festival_names is not None:
            wanted = set(self.festival_names)
            rules = [r for r in rules if r.name in wanted]
        start_ts, end_ts = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
        dates = pd.date_range(start_ts - pd.Timedelta(days=40), end_ts + pd.Timedelta(days=40), freq="D")
        tbl = self._day_table(dates)
        rows: list[dict[str, Any]] = []
        for rule in rules:
            if rule.solar_ingress_deg is not None:
                jd0 = float(_date_to_jd0(pd.DatetimeIndex([dates[0]]))[0])
                jd1 = float(_date_to_jd0(pd.DatetimeIndex([dates[-1]]))[0])
                for jd in solar_ingress_between(jd0, jd1, rule.solar_ingress_deg):
                    local = pd.Timestamp(pd.to_datetime(jd - _UNIX_EPOCH_JD + self.utc_offset_hours / 24.0, unit="D")).normalize()
                    _, sett = sunrise_sunset_jd(pd.DatetimeIndex([local]), self.latitude, self.longitude)
                    if jd > sett[0]:  # ingress after sunset: punya kaal (observance) on the next day
                        local = local + pd.Timedelta(days=1)
                    rows.append({"date": local + pd.Timedelta(days=rule.offset_days), "rule": rule})
                continue
            sunrise_tithi = tbl["tithi"].to_numpy()
            obs_name = "pradosh" if rule.observance == "pradosh_bhadra" else rule.observance
            obs_tithi = tithi_at(self._observance_jd(tbl, obs_name))
            mask_month = (tbl["masa_amanta"].to_numpy() == rule.masa) & (tbl["is_adhika_masa"].to_numpy() == 0)
            for _, grp in tbl[mask_month].groupby(["hindu_year", "_month_idx"]):
                pos = grp.index.to_numpy()
                hit = pos[obs_tithi[pos] == rule.tithi]
                if len(hit) == 0:
                    hit = pos[sunrise_tithi[pos] == rule.tithi]
                if len(hit) == 0:  # kshaya tithi: observe on the day during which it elapsed
                    prev = pos[sunrise_tithi[pos] == (rule.tithi - 1 if rule.tithi > 1 else 30)]
                    hit = prev[-1:] if len(prev) else pos[:0]
                if len(hit) == 0:
                    continue
                k = int(hit[0])
                if rule.min_hours_after_sunrise is not None and rule.observance == "sunrise" and k > 0:
                    later = tithi_at(np.array([tbl.at[k, "_rise_jd"] + rule.min_hours_after_sunrise / 24.0]))[0]
                    if later != rule.tithi:
                        k -= 1
                if rule.observance == "pradosh_bhadra" and k + 1 < len(tbl):
                    # Bhadra (Vishti karana) covers the first half of Purnima (elongation < 174 deg).
                    pradosh_el = elongation(np.array([tbl.at[k, "_set_jd"] + 1.5 / 24.0]))[0]
                    nishita = self._observance_jd(tbl.loc[[k]], "nishita")
                    nishita_el = elongation(nishita)[0]
                    bhadra_free_before_midnight = pradosh_el >= 174.0 or nishita_el >= 174.0
                    if not bhadra_free_before_midnight:
                        # Use the next day only if Purnima lasts >= 3.5 prahars (7/8 of daytime) after its sunrise.
                        rise2, set2 = tbl.at[k + 1, "_rise_jd"], tbl.at[k + 1, "_set_jd"]
                        if tithi_at(np.array([rise2 + 0.875 * (set2 - rise2)]))[0] == rule.tithi:
                            k += 1
                d = tbl.at[k, "date"] + pd.Timedelta(days=rule.offset_days)
                rows.append({"date": d, "rule": rule})
        out = pd.DataFrame(
            {
                "date": [r["date"] for r in rows],
                "event_name": [r["rule"].name for r in rows],
                "event_type": [r["rule"].event_type for r in rows],
                "duration_days": [int(r["rule"].duration_days) for r in rows],
            }
        )
        if out.empty:
            return out
        out["date"] = pd.to_datetime(out["date"]).dt.normalize()
        out = out[(out["date"] >= start_ts) & (out["date"] <= end_ts)]
        return out.drop_duplicates(["date", "event_name"]).sort_values(["date", "event_name"]).reset_index(drop=True)
