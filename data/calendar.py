"""Calendar coordinates of the acquisitions.

An acquisition is located by its calendar year and its day of year (1..366).
The datasets store, for every acquisition,

    times = [year - reference_year, doy]

and, for every sample, the scalar `season = season_year - reference_year`.  The
season year is the year whose crops are labelled (PASTIS: 2019, TimeMatch: the
year of the tile).  The networks derive from these two numbers

    phase        2 pi (doy - 1) / 365.25    position on the annual cycle: the
                                            same day of year has the same phase
                                            in every year
    dy           year - season_year         keeps 2018 before 2019 inside a
                                            sample (-1, 0, +1)
    season_days  365.25 dy + doy - 1        days since 1 January of the season
                                            year (negative before it)

The reference year only fixes the origin of the "absolute" variants (encodings
that see the calendar year itself); with date_year="season" the reference
year has no influence at all.
"""

import datetime as dt
from typing import Iterable

import numpy as np

YEAR_DAYS = 365.25


def parse_date(value) -> dt.date:
    text = str(value).strip().replace("-", "")
    if len(text) >= 8 and text[:8].isdigit():
        return dt.date(int(text[:4]), int(text[4:6]), int(text[6:8]))
    raise ValueError(f"cannot parse date {value!r}")


def date_times(stamps: Iterable, reference_year: int) -> np.ndarray:
    """(T, 2) float32 array [year - reference_year, day of year]."""
    dates = [parse_date(s) for s in stamps]
    return np.array(
        [[d.year - reference_year, d.timetuple().tm_yday] for d in dates], dtype=np.float32
    ).reshape(-1, 2)


def daily_gdd(t_min, t_max, t_base: float = 0.0, t_cap: float = 30.0) -> np.ndarray:
    """Growing degree days of each day (TPE: base 0 degC, cap 30 degC)."""
    t_min, t_max = np.asarray(t_min, dtype=np.float64), np.asarray(t_max, dtype=np.float64)
    return np.maximum((np.minimum(t_max, t_cap) + np.maximum(t_min, t_base)) / 2.0 - t_base, 0.0)


def signed_cumulative_gdd(daily: np.ndarray, first_day: dt.date, season_year: int,
                          query_days: Iterable[dt.date]) -> np.ndarray:
    """GDD accumulated from 1 January of the season year.

    `daily[i]` is the GDD of day `first_day + i`.  A day on or after 1 January
    gets the sum from 1 January to that day (TPE when the series starts on
    1 January); a day before gets minus the sum of the days that follow it up to
    31 December, so the value keeps increasing with time across the year change.
    """
    cumulative = np.cumsum(np.asarray(daily, dtype=np.float64))
    jan1 = (dt.date(season_year, 1, 1) - first_day).days
    if jan1 < 0:
        raise ValueError(f"the temperature series starts on {first_day}, after 1 January {season_year}")
    offset = cumulative[jan1 - 1] if jan1 >= 1 else 0.0
    out = []
    for day in query_days:
        index = (day - first_day).days
        if not 0 <= index < len(cumulative):
            raise ValueError(f"no temperature for {day} (series starts {first_day})")
        out.append(cumulative[index] - offset)
    return np.asarray(out, dtype=np.float32)
