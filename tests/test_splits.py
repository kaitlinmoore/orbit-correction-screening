"""Tests for ``orbit_correction.splits``. Synthetic IDs and epochs only; no real data."""

import dataclasses

import numpy as np
import pytest

from orbit_correction import splits as Sp
from orbit_correction.frames import utc_to_tt_seconds
from orbit_correction.types import SPLIT_LABELS

from .conftest import REPO

DAY = 86400.0
#: Data end for tests that are not about it: after every synthetic window.
LAST_OBS = "2026-11-22"


def label(ids, starts, cfg, last_observed_date_utc=LAST_OBS):
    return Sp.assign_split_labels(ids, starts, cfg, last_observed_date_utc=last_observed_date_utc)


@pytest.fixture
def cfg():
    return Sp.load_split_config(REPO / "config" / "splits.toml")


@pytest.fixture
def rows(cfg):
    """2000 synthetic objects (IDs 1..2000 plus the forced ones), 40 starts each, 2019-2026."""
    rng = np.random.default_rng(7)
    ids = np.concatenate([np.arange(1, 2001), np.array(cfg.forced_heldout_norad_ids)])
    t0 = utc_to_tt_seconds("2019-01-01T00:00:00")
    t1 = utc_to_tt_seconds("2026-06-01T00:00:00")
    norad = np.repeat(ids, 40)
    start = rng.uniform(t0, t1, size=norad.size)
    return norad, start


def test_config_is_approved_and_complete(cfg):
    assert cfg.status == "approved 2026-11-23; time blocks approved 2026-11-28"
    assert (cfg.seed, cfg.heldout_object_fraction, cfg.dev_object_fraction) == (
        20261123, 0.2, 0.15
    )
    assert cfg.time_cutoff_utc == "2025-01-01T00:00:00" and cfg.max_horizon_days == 7.0
    assert (cfg.event_exclusion_days_before, cfg.event_exclusion_days_after) == (7.0, 1.0)
    assert cfg.truth_data_end_margin_days == 41.0
    assert {26998, 22236, 13777, 2828, 19826, 36123, 7219, 26207} <= set(
        cfg.forced_heldout_norad_ids
    )
    assert len(cfg.validation_events) == 5
    assert (cfg.embargo_before_days, cfg.embargo_after_days) == (41.0, 41.0)
    assert [(b.phase, b.start_utc[:10], b.end_utc[:10]) for b in cfg.time_blocks] == [
        ("declining", "2016-01-01", "2016-04-01"),
        ("minimum", "2019-07-01", "2019-10-01"),
        ("rise", "2022-01-01", "2022-04-01"),
        ("maximum", "2024-04-01", "2024-07-01"),
    ]


def _quarter_start(day: np.datetime64) -> np.datetime64:
    y, m = int(str(day)[:4]), int(str(day)[5:7])
    return np.datetime64(f"{y:04d}-{3 * ((m - 1) // 3) + 1:02d}-01", "D")


def _next_quarter(q: np.datetime64) -> np.datetime64:
    return _quarter_start(q + np.timedelta64(100, "D"))


def test_time_blocks_follow_the_stated_rule(cfg):
    """Each block is the quarter holding its phase's midpoint, moved on past event windows."""
    for b in cfg.time_blocks:
        lo = np.datetime64(b.phase_start_utc, "s")
        hi = np.datetime64(b.phase_end_utc, "s")
        mid = lo + (hi - lo) // 2
        q = _quarter_start(mid.astype("datetime64[D]"))
        while True:
            q_lo = utc_to_tt_seconds(f"{q}T00:00:00")
            q_hi = utc_to_tt_seconds(f"{_next_quarter(q)}T00:00:00")
            clash = any(
                q_lo <= e.tca_tt_s + cfg.event_exclusion_days_after * DAY
                and q_hi >= e.tca_tt_s - cfg.event_exclusion_days_before * DAY
                for e in cfg.validation_events
            )
            if not clash:
                break
            q = _next_quarter(q)
        assert (b.start_utc, b.end_utc) == (f"{q}T00:00:00", f"{_next_quarter(q)}T00:00:00")
        # inside its phase and the training span
        assert b.phase_start_utc <= b.start_utc and b.end_utc <= b.phase_end_utc
    # the maximum's midpoint quarter (Q1 2024) holds the TIMED / Cosmos 2221 TCA
    assert cfg.time_blocks[-1].start_utc == "2024-04-01T00:00:00"


def test_labels_are_contract_labels(rows, cfg):
    labels = label(*rows, cfg)
    assert set(labels.tolist()) <= set(SPLIT_LABELS)
    assert set(SPLIT_LABELS) == set(labels.tolist())


def test_no_object_on_both_sides(rows, cfg):
    norad, start = rows
    labels = label(norad, start, cfg)
    training_side = set(norad[np.isin(labels, ["train", "dev", "dev_time"])].tolist())
    held_side = set(norad[np.isin(labels, ["test", "reserved_object"])].tolist())
    assert training_side and held_side
    assert not training_side & held_side
    # and train and dev objects are disjoint too; dev_time rows are on dev objects
    dev_objs = set(norad[np.isin(labels, ["dev", "dev_time"])].tolist())
    assert not set(norad[labels == "train"].tolist()) & dev_objs
    roles = Sp.object_roles(np.unique(norad), cfg)
    assert {roles[i] for i in norad[labels == "dev_time"].tolist()} == {"dev"}


@pytest.mark.parametrize("seed", [0, 1, 20261123, 987654321])
def test_forced_objects_always_held_out(rows, cfg, seed):
    c = dataclasses.replace(cfg, seed=seed, heldout_object_fraction=0.0)
    norad, start = rows
    labels = label(norad, start, c)
    forced = np.isin(norad, c.forced_heldout_norad_ids)
    assert set(labels[forced].tolist()) <= {"test", "reserved_object"}
    roles = Sp.object_roles(c.forced_heldout_norad_ids, c)
    assert set(roles.values()) == {"heldout"}


def test_no_training_epoch_at_or_after_cutoff(rows, cfg):
    norad, start = rows
    labels = label(norad, start, cfg)
    trainable = np.isin(labels, ["train", "dev", "dev_time"])
    cutoff = cfg.time_cutoff_tt_s
    assert np.all(start[trainable] < cutoff)
    # the whole prediction window ends by the cutoff, and 41 days before it
    assert np.all(start[trainable] + cfg.max_horizon_days * DAY <= cutoff)
    assert np.all(start[trainable] + cfg.max_horizon_days * DAY
                  <= utc_to_tt_seconds("2024-11-21T00:00:00"))
    # test rows are all at or after the cutoff
    assert np.all(start[labels == "test"] >= cutoff)


def test_cutoff_boundary_exact():
    c = Sp.SplitConfig(
        status="test", seed=1, heldout_object_fraction=0.0, dev_object_fraction=0.0,
        time_cutoff_utc="2025-01-01T00:00:00", max_horizon_days=7.0,
        forced_heldout_norad_ids=(5,), event_exclusion_days_before=0.0,
        event_exclusion_days_after=0.0, truth_data_end_margin_days=0.0, validation_events=(),
    )
    cut = c.time_cutoff_tt_s
    starts = np.array([cut - 7 * DAY, cut - 7 * DAY + 1e-3, cut - 1e-3, cut, cut, cut - 1.0])
    ids = np.array([1, 1, 1, 1, 5, 5])
    labels = label(ids, starts, c).tolist()
    assert labels == [
        "train", "excluded", "excluded", "reserved_time", "test", "reserved_object"
    ]


def test_event_window_excluded(cfg):
    # the event rule alone: TIMED's TCA is inside the embargo before the 2024 block
    cfg = dataclasses.replace(cfg, time_blocks=())
    timed = next(e for e in cfg.validation_events if e.name.startswith("TIMED"))
    tca = timed.tca_tt_s
    # pick a training object
    roles = Sp.object_roles(range(1, 200), cfg)
    obj = next(i for i, r in roles.items() if r == "train")
    starts = np.array([tca - 20 * DAY, tca - 3 * DAY, tca + 0.5 * DAY, tca + 2 * DAY])
    labels = label(np.full(4, obj), starts, cfg).tolist()
    # windows: [-20,-13] clear; [-3,+4] overlaps; [+0.5,+7.5] overlaps (after = 1 d); [+2,+9] clear
    assert labels == ["train", "excluded", "excluded", "train"]


def test_deterministic_and_stable(rows, cfg):
    norad, start = rows
    a = label(norad, start, cfg)
    b = label(norad, start, cfg)
    np.testing.assert_array_equal(a, b)
    # an object's role does not depend on which other objects are present
    full = Sp.object_roles(range(1, 2001), cfg)
    part = Sp.object_roles(range(1000, 1100), cfg)
    assert all(full[i] == part[i] for i in part)
    other = Sp.object_roles(range(1, 2001), dataclasses.replace(cfg, seed=cfg.seed + 1))
    assert other != full


def test_fractions_close_to_config(cfg):
    roles = Sp.object_roles(range(100_000, 120_000), cfg)
    vals = np.array(list(roles.values()))
    held = np.mean(vals == "heldout")
    dev_of_rest = np.mean(vals[vals != "heldout"] == "dev")
    assert held == pytest.approx(cfg.heldout_object_fraction, abs=0.01)
    assert dev_of_rest == pytest.approx(cfg.dev_object_fraction, abs=0.01)


def test_object_draw_known_value():
    """Pins the hash so a refactor cannot silently reshuffle the split."""
    assert Sp.object_draw(26998, 20261123) == pytest.approx(
        int.from_bytes(
            __import__("hashlib").sha256(b"20261123:heldout:26998").digest()[:8], "big"
        ) / 2.0**64
    )
    assert 0.0 <= Sp.object_draw(1, 0) < 1.0


def test_config_validation(cfg):
    with pytest.raises(ValueError, match="not in forced"):
        dataclasses.replace(cfg, forced_heldout_norad_ids=(26998,))
    with pytest.raises(ValueError, match="heldout_object_fraction"):
        dataclasses.replace(cfg, heldout_object_fraction=1.0)


def test_summary_counts(rows, cfg):
    norad, start = rows
    labels = label(norad, start, cfg)
    summ = Sp.split_summary(labels, norad)
    assert sum(v["rows"] for v in summ.values()) == norad.size


def test_windows_ending_after_data_end_are_excluded_in_every_split():
    """Any window ending after the last fully observed space-weather day is excluded.

    Margin 0 here, to test the data-end rule on its own; the 41-day truth margin
    is tested below.
    """
    c = Sp.SplitConfig(
        status="test", seed=1, heldout_object_fraction=0.0, dev_object_fraction=0.0,
        time_cutoff_utc="2025-01-01T00:00:00", max_horizon_days=7.0,
        forced_heldout_norad_ids=(5,), event_exclusion_days_before=0.0,
        event_exclusion_days_after=0.0, truth_data_end_margin_days=0.0, validation_events=(),
    )
    last_obs = "2026-11-22"
    end = Sp.data_end_tt_s(last_obs)
    assert end == pytest.approx(utc_to_tt_seconds("2026-11-23T00:00:00"))
    # object 1 trains (reserved_time after the cutoff); object 5 is held out (test)
    starts = np.array([end - 7 * DAY, end - 7 * DAY + 1e-3, end - 1 * DAY, end + DAY])
    for obj, before in ((1, "reserved_time"), (5, "test")):
        got = label(np.full(4, obj), starts, c, last_obs).tolist()
        assert got == [before, "excluded", "excluded", "excluded"], obj
    # before the cutoff too: training and reserved_object windows past the data end
    early_end = Sp.data_end_tt_s("2024-06-30")
    s2 = np.array([early_end - 8 * DAY, early_end - 3 * DAY])
    assert label(np.full(2, 1), s2, c, "2024-06-30").tolist() == ["train", "excluded"]
    assert label(np.full(2, 5), s2, c, "2024-06-30").tolist() == ["reserved_object", "excluded"]


def test_truth_margin_41_days_before_data_end(cfg):
    """With the approved margin, windows end >= 41 days before the end of the last observed day."""
    last_obs = "2026-11-22"
    c = dataclasses.replace(cfg, heldout_object_fraction=0.0, dev_object_fraction=0.0)
    assert c.truth_data_end_margin_days == 41.0
    latest = Sp.latest_window_end_tt_s(last_obs, c)
    # end of 2026-11-22 is 2026-11-23T00:00 UTC; 41 days earlier is 2026-10-13T00:00 UTC
    assert latest == pytest.approx(utc_to_tt_seconds("2026-10-13T00:00:00"))
    assert latest == pytest.approx(Sp.data_end_tt_s(last_obs) - 41 * DAY)  # no leap second inside
    roles = Sp.object_roles(range(1, 200), c)
    obj = next(i for i, r in roles.items() if r == "train")
    forced = c.forced_heldout_norad_ids[0]
    starts = np.array([latest - 7 * DAY, latest - 7 * DAY + 1e-3, latest - 3 * DAY])
    # after the 2025 cutoff, so a training object is reserved_time and a held-out one test
    assert label(np.full(3, obj), starts, c, last_obs).tolist() == [
        "reserved_time", "excluded", "excluded"
    ]
    got = label(np.full(3, forced), starts, c, last_obs).tolist()
    assert got == ["test", "excluded", "excluded"]
    # the same windows were allowed under the bare data-end rule
    c0 = dataclasses.replace(c, truth_data_end_margin_days=0.0)
    assert label(np.full(3, obj), starts, c0, last_obs).tolist() == ["reserved_time"] * 3
    # a leap second inside the margin is counted in UTC days, not 86400 s blocks
    leap = Sp.latest_window_end_tt_s("2017-01-30", c)
    assert leap == pytest.approx(utc_to_tt_seconds("2016-12-21T00:00:00"))
    with pytest.raises(ValueError, match="margin"):
        dataclasses.replace(c, truth_data_end_margin_days=-1.0)


def test_data_end_is_required(rows, cfg):
    with pytest.raises(TypeError):
        Sp.assign_split_labels(*rows, cfg)


# ----------------------------------------------------------------- time blocks and embargoes


def _role_objects(cfg):
    roles = Sp.object_roles(range(1, 400), cfg)
    train = next(i for i, r in sorted(roles.items()) if r == "train")
    dev = next(i for i, r in sorted(roles.items()) if r == "dev")
    held = next(i for i, r in sorted(roles.items()) if r == "heldout")
    return train, dev, held


def test_block_and_embargo_boundaries(cfg):
    """Each boundary of the 2019 block, for a train, a dev and a held-out object.

    Windows are 7 days. Before: a window may end exactly 41 days before the block
    starts. Inside: a dev window lying wholly inside is dev_time, from start = block
    start to end = block end. After: a window may start exactly 41 days after it ends.
    """
    train, dev, held = _role_objects(cfg)
    b = next(x for x in cfg.time_blocks if x.phase == "minimum")
    bs, be = b.start_tt_s, b.end_tt_s
    assert bs == utc_to_tt_seconds("2019-07-01T00:00:00")
    lo = utc_to_tt_seconds("2019-05-21T00:00:00")  # 41 days before the block start
    hi = utc_to_tt_seconds("2019-11-11T00:00:00")  # 41 days after the block end
    eps = 1e-3
    starts = np.array([
        lo - 7 * DAY,          # ends exactly at the embargo: allowed
        lo - 7 * DAY + eps,    # ends inside it
        bs - eps,              # starts just before the block, ends inside it
        bs,                    # first window wholly inside
        be - 7 * DAY,          # last window wholly inside (ends at the block end)
        be - 7 * DAY + eps,    # ends just after the block
        hi - eps,              # starts inside the after-embargo
        hi,                    # starts exactly at its end: allowed
    ])
    want = {
        train: ["train", "excluded", "excluded", "excluded", "excluded", "excluded",
                "excluded", "train"],
        dev: ["dev", "excluded", "excluded", "dev_time", "dev_time", "excluded",
              "excluded", "dev"],
        held: ["reserved_object"] * 8,
    }
    for obj, labels in want.items():
        assert label(np.full(starts.size, obj), starts, cfg).tolist() == labels, obj
    # without blocks, the same windows are all ordinary
    c0 = dataclasses.replace(cfg, time_blocks=())
    assert set(label(np.full(starts.size, dev), starts, c0).tolist()) == {"dev"}
    assert set(label(np.full(starts.size, train), starts, c0).tolist()) == {"train"}


def test_every_block_has_its_embargo(cfg):
    """For each block: dev_time inside, excluded across each embargo, clear beyond it."""
    train, dev, _ = _role_objects(cfg)
    for b in cfg.time_blocks:
        lo = Sp.utc_shift_tt_s(b.start_utc, -41.0)
        hi = Sp.utc_shift_tt_s(b.end_utc, 41.0)
        mid = 0.5 * (b.start_tt_s + b.end_tt_s)
        starts = np.array([lo - 7 * DAY, lo - 3 * DAY, mid, hi - DAY, hi])
        assert label(np.full(5, dev), starts, cfg).tolist() == [
            "dev", "excluded", "dev_time", "excluded", "dev"], b.phase
        assert label(np.full(5, train), starts, cfg).tolist() == [
            "train", "excluded", "excluded", "excluded", "train"], b.phase


def test_cutoff_embargo_41_days(cfg):
    """Train and dev windows end at least 41 days before 2025-01-01 (2024-11-21T00:00 UTC)."""
    train, dev, held = _role_objects(cfg)
    edge = utc_to_tt_seconds("2024-11-21T00:00:00")
    starts = np.array([edge - 7 * DAY, edge - 7 * DAY + 1e-3, edge, cfg.time_cutoff_tt_s - 8 * DAY])
    assert label(np.full(4, train), starts, cfg).tolist() == ["train"] + ["excluded"] * 3
    assert label(np.full(4, dev), starts, cfg).tolist() == ["dev"] + ["excluded"] * 3
    assert label(np.full(4, held), starts, cfg).tolist() == ["reserved_object"] * 4
    # with no embargo only the cutoff itself binds (the old rule)
    c0 = dataclasses.replace(cfg, embargo_before_days=0.0)
    assert label(np.full(4, train), starts, c0).tolist() == ["train"] * 4


def test_event_window_wins_over_dev_time(cfg):
    """A dev window inside a block but overlapping an event window is excluded."""
    _, dev, _ = _role_objects(cfg)
    timed = next(e for e in cfg.validation_events if e.name.startswith("TIMED"))
    block = Sp.TimeBlock("test", "2024-01-01T00:00:00", "2024-07-01T00:00:00",
                         "2024-01-01T00:00:00", "2024-04-01T00:00:00")
    c = dataclasses.replace(cfg, time_blocks=(block,))
    starts = np.array([timed.tca_tt_s - 3 * DAY, timed.tca_tt_s - 30 * DAY])
    assert label(np.full(2, dev), starts, c).tolist() == ["excluded", "dev_time"]


def test_block_shift_counts_utc_days_across_a_leap_second():
    """41 UTC days before 2017-01-01 is 2016-11-21T00:00 UTC, though 2016-12-31 had 86401 s."""
    got = Sp.utc_shift_tt_s("2017-01-01T00:00:00", -41.0)
    assert got == pytest.approx(utc_to_tt_seconds("2016-11-21T00:00:00"))
    assert got == pytest.approx(utc_to_tt_seconds("2017-01-01T00:00:00") - 41 * DAY - 1.0)
    assert Sp.utc_shift_tt_s("2016-04-01T00:00:00", 41.5) == pytest.approx(
        utc_to_tt_seconds("2016-05-12T12:00:00"))


def test_time_block_validation(cfg):
    a = Sp.TimeBlock("a", "2016-01-01T00:00:00", "2017-01-01T00:00:00",
                     "2016-04-01T00:00:00", "2016-07-01T00:00:00")
    b = Sp.TimeBlock("b", "2016-01-01T00:00:00", "2017-01-01T00:00:00",
                     "2016-06-01T00:00:00", "2016-09-01T00:00:00")
    with pytest.raises(ValueError, match="sorted and disjoint"):
        dataclasses.replace(cfg, time_blocks=(a, b))
    with pytest.raises(ValueError, match="sorted and disjoint"):
        dataclasses.replace(cfg, time_blocks=(b, a))
    late = Sp.TimeBlock("late", "2024-01-01T00:00:00", "2026-01-01T00:00:00",
                        "2024-12-01T00:00:00", "2025-03-01T00:00:00")
    with pytest.raises(ValueError, match="after the time cutoff"):
        dataclasses.replace(cfg, time_blocks=(late,))
    empty = Sp.TimeBlock("e", "2016-01-01T00:00:00", "2017-01-01T00:00:00",
                         "2016-04-01T00:00:00", "2016-04-01T00:00:00")
    with pytest.raises(ValueError, match="before end"):
        dataclasses.replace(cfg, time_blocks=(empty,))
    with pytest.raises(ValueError, match="embargo"):
        dataclasses.replace(cfg, embargo_after_days=-1.0)


@pytest.mark.parametrize("key", ["embargo_before_days", "embargo_after_days", "time_blocks"])
def test_config_must_state_the_embargo_and_blocks(tmp_path, key):
    text = (REPO / "config" / "splits.toml").read_text()
    if key == "time_blocks":
        text = text.split("[[splits.time_blocks]]")[0]
    else:
        text = "\n".join(x for x in text.splitlines() if not x.startswith(key))
    path = tmp_path / "splits.toml"
    path.write_text(text)
    with pytest.raises(ValueError, match=key):
        Sp.load_split_config(path)
