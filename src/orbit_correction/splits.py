"""Object and time splits for training, development and held-out evaluation.

Why a module of its own (and not a section of ``catalog.py``)
-------------------------------------------------------------
``catalog.py`` decides which element sets are usable at all; this module
decides who may *look* at them. The split is an instrument that guards the
held-out data, is driven by its own committed config
(``config/splits.toml``) and has its own test file, so a change to catalog
loading can never move an object across the held-out boundary by accident,
and the split can be reviewed on its own.

The locked rule (planning package, section 2): split by object and by time.
Test objects never appear in training; test epochs come after training epochs.

How it works
------------
1. **Objects.** Every NORAD ID gets a pseudo-random draw in [0, 1): the first
   8 bytes of SHA-256 of ``"<seed>:heldout:<id>"``, read as a big-endian unsigned
   integer and divided by 2**64 (:func:`object_draw`). The draw depends only on the
   seed and the ID, not on which other objects are in the catalog, so adding or
   removing objects never moves an existing object between sets. IDs listed as forced (the
   validation-case objects) are always held out. Of the rest, a draw below
   ``heldout_object_fraction`` holds the object out; a second, independent draw
   (salt ``dev`` in place of ``heldout``) below ``dev_object_fraction`` puts the
   object in ``dev``, so that share of the remaining objects is ``dev``.
2. **Rows.** Each (object, start epoch) row is labeled from its object's role,
   its start epoch and its prediction window ``[start, start + max_horizon]``:

   ================  =========================  ============================
   object role       start < cutoff             start >= cutoff
   ================  =========================  ============================
   held out          ``reserved_object``        ``test``
   train / dev       ``train`` / ``dev`` /      ``reserved_time``
                     ``dev_time``, or
                     ``excluded`` (see below)
   ================  =========================  ============================

   A training or dev row is ``excluded`` if its window ends less than
   ``embargo_before_days`` (41) before the cutoff (so no training target lies
   at or after the cutoff, or depends on flux observed after it), or if its
   window overlaps a validation event's exclusion window.
3. **Time blocks** (decided 2026-11-28). A few blocks of the training period are
   held out in time as well: a dev object's window lying wholly inside a block
   is ``dev_time`` (held out by object and by time), and a train object's window
   inside a block is ``excluded``. Around each block is an embargo: a train or
   dev window must end at least ``embargo_before_days`` before the block starts
   and start at least ``embargo_after_days`` after it ends, unless it lies
   wholly inside it; otherwise it is ``excluded``. Both are 41 days. A truth
   instant on UTC day D depends on observed F10.7 of days D - 40 to D + 40:
   Orekit 13.1.9 uses the centred 81-day mean of the instant's own UTC day only
   (measured 2026-11-28 on the installed jar; the next day's row has zero weight,
   although earlier text here said it was read too). Before a block starting at
   B, a window ending by B - 41 d has its last instants on day B - 42 (B - 41 only
   for a window ending exactly at midnight), so it reads flux up to day B - 2:
   one day of slack. After a block ending at E (exclusive), a window starting at
   E + 41 d starts its fitted truth 0.25 days earlier, on day E + 40, which reads
   back to day E, the first day after the block: 41 is the smallest whole number
   of days that works there. So no training target depends on flux observed
   inside a block, and no
   ``dev_time`` window shares a date with a training window. Other dev windows
   stay ``dev`` (held out by object only).
4. **Data end.** A row of *any* role is ``excluded`` if its window ends later
   than ``truth_data_end_margin_days`` (41) before the end of the last fully
   observed space-weather day. Past that day the file holds only forecasts, and
   the truth propagator's NRLMSISE-00 input is the *centred* 81-day F10.7 mean
   of the day containing each instant (Orekit 13.1.9
   ``CssiSpaceWeatherData.getAverageFlux``), which averages observed values up
   to 40 days ahead. With the margin, every F10.7 value the truth run averages
   is a measurement, with one day of slack. The day comes from
   :meth:`orbit_correction.spaceweather.SpaceWeather.last_fully_observed_date`
   at labeling time and should be recorded with any split that is generated.

What the labels allow
---------------------
* ``train`` rows are the only rows a model is fitted on.
* ``dev`` rows are for development evaluation (tuning, model choice): unseen
  objects on dates training also covers.
* ``dev_time`` rows are development evaluation held out by object and by time:
  unseen objects in time blocks no training window comes near. They are the
  development stand-in for the test condition (unseen objects at unseen dates).
* ``test`` rows are the held-out evaluation set, left unexamined until a
  confirmatory run.
* ``reserved_object`` and ``reserved_time`` rows enter **neither training nor
  evaluation**. They are held out on one axis only (a held-out object before
  the cutoff, or a training object after it), so using them for training would
  leak held-out objects or epochs, and using them for evaluation would mix
  partly seen data into the held-out result.
* ``excluded`` rows are not used at all.

Nothing here reads data: it only labels IDs and epochs it is given.
"""

from __future__ import annotations

import hashlib
import tomllib
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from orbit_correction.frames import utc_to_tt_seconds
from orbit_correction.types import SPLIT_LABELS

_DAY_S = 86400.0


@dataclass(frozen=True)
class ValidationEvent:
    """A validation case: a close approach whose objects are held out of training."""

    name: str
    tca_utc: str
    norad_ids: tuple[int, ...]

    @property
    def tca_tt_s(self) -> float:
        return float(utc_to_tt_seconds(self.tca_utc))


@dataclass(frozen=True)
class TimeBlock:
    """A block of the training period held out in time (``dev_time``; decided 2026-11-28).

    Attributes:
        phase: the solar phase the block stands for (``"declining"``, ...).
        phase_start_utc, phase_end_utc: that phase's span, ISO UTC, end exclusive.
            The block rule (``config/splits.toml``) picks the calendar quarter
            holding the span's midpoint, phase start plus half the span's length in
            days (declining 2016-01-01T12:00, minimum 2019-07-03T00:00, rise
            2022-01-01T00:00, maximum 2024-01-01T12:00; the config comment gives the
            minimum's as 2019-07-02, the same quarter), moved on to the next quarter
            while it overlaps a validation event's exclusion window. A quarter owns
            its first instant and not the next quarter's (``[start, end)``), so the
            rise phase's midpoint, exactly 2022-01-01T00:00, is in Q1 2022.
        start_utc, end_utc: the block, ISO UTC, end exclusive. A window lies wholly
            inside when ``start_utc <= window start`` and ``window end <= end_utc``.
    """

    phase: str
    phase_start_utc: str
    phase_end_utc: str
    start_utc: str
    end_utc: str

    @property
    def start_tt_s(self) -> float:
        return float(utc_to_tt_seconds(self.start_utc))

    @property
    def end_tt_s(self) -> float:
        return float(utc_to_tt_seconds(self.end_utc))


@dataclass(frozen=True)
class SplitConfig:
    """Split parameters. Values are instruments; see ``config/splits.toml``.

    Attributes:
        status: ``"approved <date>"`` once Kaitlin approves the values.
        seed: seed for the object draws.
        heldout_object_fraction: share of (non-forced) objects held out.
        dev_object_fraction: share of the remaining objects used for development
            evaluation instead of training.
        time_cutoff_utc: ISO UTC instant separating training epochs from test epochs.
        max_horizon_days: prediction window length; a training window must end
            at or before the cutoff.
        forced_heldout_norad_ids: always held out (validation-case objects).
        event_exclusion_days_before, event_exclusion_days_after: training and dev
            windows overlapping ``[tca - before, tca + after]`` of any validation
            event are excluded. 0 and 0 turn the rule off except at the TCA itself.
        truth_data_end_margin_days: windows must end at least this many days
            before the end of the last fully observed space-weather day.
        validation_events: the events, for the exclusion rule and the record.
        time_blocks: the blocks held out in time (``dev_time``), sorted, disjoint,
            ending before the cutoff. Empty: no time-held-out development set.
        embargo_before_days: train and dev windows end at least this long before a
            block starts and before the cutoff (whole UTC days for the integer part).
            0 keeps only the rule that windows end by the cutoff.
        embargo_after_days: train and dev windows start at least this long after a
            block ends.
    """

    status: str
    seed: int
    heldout_object_fraction: float
    dev_object_fraction: float
    time_cutoff_utc: str
    max_horizon_days: float
    forced_heldout_norad_ids: tuple[int, ...]
    event_exclusion_days_before: float
    event_exclusion_days_after: float
    truth_data_end_margin_days: float
    validation_events: tuple[ValidationEvent, ...]
    time_blocks: tuple[TimeBlock, ...] = ()
    embargo_before_days: float = 0.0
    embargo_after_days: float = 0.0

    def __post_init__(self) -> None:
        for name in ("heldout_object_fraction", "dev_object_fraction"):
            v = getattr(self, name)
            if not 0.0 <= v < 1.0:
                raise ValueError(f"{name} must be in [0, 1), got {v}")
        if self.max_horizon_days <= 0:
            raise ValueError("max_horizon_days must be positive")
        if self.event_exclusion_days_before < 0 or self.event_exclusion_days_after < 0:
            raise ValueError("event exclusion widths must be >= 0")
        if self.truth_data_end_margin_days < 0:
            raise ValueError("truth_data_end_margin_days must be >= 0")
        if self.embargo_before_days < 0 or self.embargo_after_days < 0:
            raise ValueError("embargo_before_days and embargo_after_days must be >= 0")
        prev_end = -np.inf
        for b in self.time_blocks:
            lo, hi = b.start_tt_s, b.end_tt_s
            if not lo < hi:
                raise ValueError(f"time block {b.phase!r}: start must be before end")
            if lo < prev_end:
                raise ValueError(f"time block {b.phase!r}: blocks must be sorted and disjoint")
            if hi > self.time_cutoff_tt_s:
                raise ValueError(f"time block {b.phase!r} ends after the time cutoff")
            prev_end = hi
        missing = {i for e in self.validation_events for i in e.norad_ids} - set(
            self.forced_heldout_norad_ids
        )
        if missing:
            raise ValueError(f"validation-event objects not in forced_heldout_norad_ids: {missing}")

    @property
    def time_cutoff_tt_s(self) -> float:
        return float(utc_to_tt_seconds(self.time_cutoff_utc))


def load_split_config(path: str | Path) -> SplitConfig:
    """Read ``[splits]``, its ``[[splits.validation_events]]`` and ``[[splits.time_blocks]]``.

    The embargo values and the time blocks must be stated in the file (an empty
    ``time_blocks`` list is allowed only if written out), so leaving them out by
    accident can't turn the rule off.
    """
    with open(path, "rb") as f:
        raw = dict(tomllib.load(f)["splits"])
    missing = [k for k in ("embargo_before_days", "embargo_after_days", "time_blocks")
               if k not in raw]
    if missing:
        raise ValueError(f"{path}: [splits] must state {missing}")
    events = tuple(
        ValidationEvent(e["name"], e["tca_utc"], tuple(int(i) for i in e["norad_ids"]))
        for e in raw.pop("validation_events", [])
    )
    blocks = tuple(TimeBlock(**b) for b in raw.pop("time_blocks"))
    raw["forced_heldout_norad_ids"] = tuple(int(i) for i in raw["forced_heldout_norad_ids"])
    return SplitConfig(validation_events=events, time_blocks=blocks, **raw)


# --------------------------------------------------------------------------------------
# Object roles
# --------------------------------------------------------------------------------------


def object_draw(norad_id: int, seed: int, salt: str = "heldout") -> float:
    """Deterministic pseudo-random number in [0, 1) for one object.

    SHA-256 of ``"<seed>:<salt>:<norad_id>"``, first 8 bytes as an unsigned
    integer divided by 2**64. Independent of every other object.
    """
    digest = hashlib.sha256(f"{seed}:{salt}:{int(norad_id)}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2.0**64


def object_roles(norad_ids: Iterable[int], cfg: SplitConfig) -> dict[int, str]:
    """Map each NORAD ID to ``"heldout"``, ``"dev"`` or ``"train"``."""
    forced = set(cfg.forced_heldout_norad_ids)
    roles: dict[int, str] = {}
    for nid in {int(i) for i in norad_ids}:
        if nid in forced or object_draw(nid, cfg.seed, "heldout") < cfg.heldout_object_fraction:
            roles[nid] = "heldout"
        elif object_draw(nid, cfg.seed, "dev") < cfg.dev_object_fraction:
            roles[nid] = "dev"
        else:
            roles[nid] = "train"
    return roles


# --------------------------------------------------------------------------------------
# Row labels
# --------------------------------------------------------------------------------------


def data_end_tt_s(last_observed_date_utc: str) -> float:
    """End of the last fully observed space-weather day (next 00:00 UTC), in TT seconds."""
    day = np.datetime64(last_observed_date_utc, "D") + np.timedelta64(1, "D")
    return float(utc_to_tt_seconds(f"{day}T00:00:00"))


def utc_shift_tt_s(utc_iso: str, days: float) -> float:
    """``utc_iso`` shifted by ``days``, in TT seconds: whole days in UTC, the rest in seconds.

    Whole days are counted on the UTC calendar, so a leap second inside the shift
    doesn't move the result off midnight; the fractional part is added in SI
    seconds. ``days`` may be negative.
    """
    whole = int(np.floor(days))
    t = np.datetime64(utc_iso, "us") + np.timedelta64(whole, "D")
    return float(utc_to_tt_seconds(str(t))) + (days - whole) * _DAY_S


def latest_window_end_tt_s(last_observed_date_utc: str, cfg: SplitConfig) -> float:
    """Latest allowed window end: :func:`data_end_tt_s` minus the truth margin.

    Computed in whole UTC days (the margin is applied to the date, then converted),
    so a leap second inside the margin doesn't shift it.
    """
    margin = cfg.truth_data_end_margin_days
    whole = int(np.floor(margin))
    day = np.datetime64(last_observed_date_utc, "D") + np.timedelta64(1 - whole, "D")
    return float(utc_to_tt_seconds(f"{day}T00:00:00")) - (margin - whole) * _DAY_S


def assign_split_labels(
    norad_ids: np.ndarray,
    start_epoch_tt_s: np.ndarray,
    cfg: SplitConfig,
    *,
    last_observed_date_utc: str,
) -> np.ndarray:
    """Label each (object, start epoch) row with one of :data:`SPLIT_LABELS`.

    Args:
        norad_ids: shape (N,), integer NORAD IDs.
        start_epoch_tt_s: shape (N,), prediction starts, TT seconds since J2000.0.
        cfg: the split configuration.
        last_observed_date_utc: last fully observed space-weather day
            (``YYYY-MM-DD``), normally ``SpaceWeather.last_fully_observed_date()``.
            Windows of any role ending after :func:`latest_window_end_tt_s` (the
            end of this day minus ``truth_data_end_margin_days``) are ``excluded``.
            Required, so the rule cannot be skipped by omission.

    Returns:
        Shape (N,) array of label strings (object dtype).
    """
    ids = np.asarray(norad_ids).astype(np.int64)
    start = np.asarray(start_epoch_tt_s, dtype=np.float64)
    if ids.shape != start.shape or ids.ndim != 1:
        raise ValueError("norad_ids and start_epoch_tt_s must be 1-D and the same length")
    roles = object_roles(np.unique(ids), cfg)
    role = np.array([roles[int(i)] for i in ids], dtype=object)

    cutoff = cfg.time_cutoff_tt_s
    end = start + cfg.max_horizon_days * _DAY_S
    after = start >= cutoff

    # train and dev windows end by the cutoff, and embargo_before_days before it
    crosses = (~after) & (end > cutoff)
    cutoff_embargo = end > utc_shift_tt_s(cfg.time_cutoff_utc, -cfg.embargo_before_days)
    near_event = np.zeros(ids.shape, dtype=bool)
    for ev in cfg.validation_events:
        lo = ev.tca_tt_s - cfg.event_exclusion_days_before * _DAY_S
        hi = ev.tca_tt_s + cfg.event_exclusion_days_after * _DAY_S
        near_event |= (start <= hi) & (end >= lo)
    # time blocks: wholly inside, or overlapping (start - before, end + after)
    inside_block = np.zeros(ids.shape, dtype=bool)
    near_block = np.zeros(ids.shape, dtype=bool)
    for b in cfg.time_blocks:
        lo = utc_shift_tt_s(b.start_utc, -cfg.embargo_before_days)
        hi = utc_shift_tt_s(b.end_utc, cfg.embargo_after_days)
        inside_block |= (start >= b.start_tt_s) & (end <= b.end_tt_s)
        near_block |= (end > lo) & (start < hi)

    labels = np.empty(ids.shape, dtype=object)
    held = role == "heldout"
    labels[held & after] = "test"
    labels[held & ~after] = "reserved_object"
    labels[~held & after] = "reserved_time"
    trainable = ~held & ~after
    labels[trainable] = role[trainable]
    dev_time = trainable & (role == "dev") & inside_block
    labels[dev_time] = "dev_time"
    labels[trainable & near_block & ~dev_time] = "excluded"
    labels[trainable & (crosses | cutoff_embargo | near_event)] = "excluded"
    labels[end > latest_window_end_tt_s(last_observed_date_utc, cfg)] = "excluded"
    assert set(labels.tolist()) <= set(SPLIT_LABELS)
    return labels


def split_summary(labels: np.ndarray, norad_ids: np.ndarray) -> dict[str, dict[str, int]]:
    """Row and object counts per label, for logging a split."""
    labels = np.asarray(labels)
    ids = np.asarray(norad_ids)
    out: dict[str, dict[str, int]] = {}
    for lab, n in sorted(Counter(labels.tolist()).items()):
        out[lab] = {"rows": int(n), "objects": int(np.unique(ids[labels == lab]).size)}
    return out
