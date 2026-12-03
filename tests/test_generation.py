"""Tests for ``orbit_correction.generation``: candidates, TLE reading, pool, split,
sampling, drop statuses, chunked runs, resume and the manifest.

Fixtures: ``satcat_sample.csv`` and ``celestrak_gp_sample.json`` (CelesTrak extracts),
``spacetrack_gp_history_synthetic.json`` (synthetic, Space-Track layout),
``sw_celestrak_2024_extract.txt`` (CelesTrak space weather, observed through 2024).
TLE lines are written at test time from the CelesTrak element sets with the ``sgp4``
package's exporter. No Space-Track data is used.

Most run tests use a stand-in truth runner (truth = SGP4 plus a known residual), so
chunking, resume and the log are tested without Orekit. Two ``datagen`` tests use the
real truth propagator.
"""

from __future__ import annotations

import csv
import dataclasses
import importlib.util
import json
import math

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from orbit_correction import catalog
from orbit_correction import cheap_prop as C
from orbit_correction import frames as F
from orbit_correction import generation as G
from orbit_correction import residuals as R
from orbit_correction.spaceweather import parse_spaceweather
from orbit_correction.splits import load_split_config
from orbit_correction.truth_prop import TruthResult
from orbit_correction.types import Trajectory, validate_residual_table

from .conftest import FIXTURES, REPO

HAVE_OREKIT = all(importlib.util.find_spec(m) for m in ("orekit_jpype", "jdk4py", "orekitdata"))
DAY = 86400.0


@pytest.fixture(scope="module")
def filters():
    return catalog.load_filter_config(REPO / "config" / "catalog_filters.toml")


@pytest.fixture(scope="module")
def elsets():
    return catalog.load_celestrak_omm(FIXTURES / "celestrak_gp_sample.json")


@pytest.fixture(scope="module")
def sw():
    return parse_spaceweather(FIXTURES / "sw_celestrak_2024_extract.txt")


@pytest.fixture(scope="module")
def rcfg():
    return R.load_residual_config()


@pytest.fixture(scope="module")
def gcfg():
    return G.load_generation_config()


# ----------------------------------------------------------------- config


def test_generation_config_is_approved_and_has_the_decided_stages(gcfg):
    assert gcfg.status == ("approved 2026-11-25; dev_time_share approved 2026-11-28; "
                           "area-to-mass flags added 2026-11-29")
    assert gcfg.fit_rms_flag_m == 1000.0
    # 2026-11-29: flags above 1 m^2/kg for any object, 0.1 for payloads and
    # rocket bodies
    assert gcfg.area_flags == G.AreaToMassFlags(1.0, 0.1, ("PAY", "R/B"))
    assert G.AreaToMassFlags() == gcfg.area_flags  # the defaults are the configured values
    assert gcfg.stage_windows == {"pilot": 5000, "first_batch": 50000, "ceiling": 300000}
    assert gcfg.roles == ("train", "dev", "dev_time")
    assert gcfg.dev_time_share == 0.10
    assert gcfg.min_start_spacing_days == 7.0


def test_generation_config_refuses_test_roles_and_short_spacing(gcfg):
    with pytest.raises(ValueError, match="roles"):
        dataclasses.replace(gcfg, roles=("train", "test"))
    with pytest.raises(ValueError, match="roles"):
        dataclasses.replace(gcfg, roles=("dev_time",))
    with pytest.raises(ValueError, match="dev_time_share"):
        dataclasses.replace(gcfg, roles=("train", "dev"))  # a share with no dev_time
    with pytest.raises(ValueError, match="dev_time_share"):
        dataclasses.replace(gcfg, dev_time_share=0.0)  # dev_time with no share
    with pytest.raises(ValueError, match="dev_time_share"):
        dataclasses.replace(gcfg, dev_time_share=1.0)
    with pytest.raises(ValueError, match="at least 7"):
        dataclasses.replace(gcfg, min_start_spacing_days=6.9)


# ----------------------------------------------------------------- candidates


SATCAT_HEADER = ["OBJECT_NAME", "OBJECT_ID", "NORAD_CAT_ID", "OBJECT_TYPE", "OPS_STATUS_CODE",
                 "OWNER", "LAUNCH_DATE", "LAUNCH_SITE", "DECAY_DATE", "PERIOD", "INCLINATION",
                 "APOGEE", "PERIGEE", "RCS", "DATA_STATUS_CODE", "ORBIT_CENTER", "ORBIT_TYPE"]


def _satcat(tmp_path, rows):
    path = tmp_path / "satcat.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, SATCAT_HEADER)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in SATCAT_HEADER})
    return path


def _obj(nid, name="OBJ", otype="DEB", status="", launch="2010-01-01", decay="", apogee="800",
         perigee="700"):
    return dict(NORAD_CAT_ID=nid, OBJECT_NAME=name, OBJECT_TYPE=otype, OPS_STATUS_CODE=status,
                LAUNCH_DATE=launch, DECAY_DATE=decay, APOGEE=apogee, PERIGEE=perigee)


def test_candidate_rule_leaves_out_only_what_cannot_pass(tmp_path, filters):
    rows = [
        _obj(1),                                         # kept
        _obj(2, otype="UNK"),                            # object_type
        _obj(3, otype="PAY", status="+"),                # operational_payload
        _obj(4, otype="PAY", status="-"),                # dead payload: kept
        _obj(5, launch="2027-01-01"),                    # launched_after_span
        _obj(6, decay="2014-11-15"),                     # decayed more than 30 d before
        _obj(7, decay="2014-12-15"),                     # inside the 30-day margin: kept
        _obj(8, apogee="2101"),                          # apogee_above_leo
        _obj(9, apogee="2099"),                          # inside the 100 km margin: kept
        _obj(10, apogee="", perigee=""),                 # blank: kept, counted
        _obj(11, perigee="150", decay="2020-05-01"),     # low perigee now: kept (no perigee test)
        _obj(12, name="STARLINK-1007", otype="PAY", status="D"),   # name rule (payload)
        _obj(13, name="IRIDIUM 33 DEB"),                 # constellation debris: kept
        _obj(14, name="ORBCOMM FM5 R/B", otype="R/B"),   # constellation rocket body: kept
        _obj(15, otype="PAY", status="+", name="TIMED"), # operational, but forced
    ]
    res = G.candidate_ids_from_satcat(_satcat(tmp_path, rows), filters, "2015-01-01",
                                      "2026-11-24", forced_ids=[15])
    assert res.ids.tolist() == [1, 4, 7, 9, 10, 11, 13, 14, 15]
    assert res.dropped == {"object_type": 1, "operational_payload": 2, "launched_after_span": 1,
                           "decayed_before_span": 1, "apogee_above_leo": 1, "name_rule": 1}
    assert res.forced_added == (15,) and res.unknown_kept == {"launch_date": 0, "apogee": 1}
    assert res.n_satcat == len(rows)


def test_candidate_name_rule_only_when_the_filter_reads_satcat_names(tmp_path, filters):
    path = _satcat(tmp_path, [_obj(12, name="STARLINK-1007", otype="PAY", status="D")])
    assert G.candidate_ids_from_satcat(path, filters, "2015-01-01", "2026-01-01").ids.size == 0
    by_elset = dataclasses.replace(filters, name_rule_column="object_name")
    # the filter would read each element set's own name: SATCAT names can't decide it here
    assert G.candidate_ids_from_satcat(path, by_elset, "2015-01-01", "2026-01-01").ids.tolist() \
        == [12]


def test_candidates_are_a_superset_of_what_the_filters_keep(tmp_path, filters, elsets):
    """Every fixture object the filters keep is a candidate (and the forced ones are in)."""
    joined = catalog.attach_satcat(elsets, catalog.load_satcat(FIXTURES / "satcat_sample.csv"))
    kept = set(catalog.apply_filters(joined, filters).kept.column("norad_id").to_pylist())
    forced = load_split_config(REPO / "config" / "splits.toml").forced_heldout_norad_ids
    res = G.candidate_ids_from_satcat(FIXTURES / "satcat_sample.csv", filters, "2015-01-01",
                                      "2026-11-24", forced)
    assert kept <= set(res.ids.tolist())
    assert set(forced) <= set(res.ids.tolist())


def test_download_sample_is_seeded_and_disjoint_from_the_rest():
    ids = list(range(1000, 3000))
    a = G.download_sample_ids(ids, 50, seed=7)
    assert a.tolist() == G.download_sample_ids(reversed(ids), 50, seed=7).tolist()
    assert a.size == 50 and len(set(a.tolist())) == 50
    assert a.tolist() != G.download_sample_ids(ids, 50, seed=8).tolist()


# ----------------------------------------------------------------- TLE reading


def _tle_lines(row, elnum=999, revnum=12345):
    """TLE lines for a catalog row, written by the sgp4 package's exporter."""
    from sgp4.exporter import export_tle

    sat = C.satrec_from_row(row)
    sat.classification = "U"
    desig = row["intl_designator"] or "00000A"
    sat.intldesg = desig[2:4] + desig[5:] if "-" in desig else desig
    sat.elnum, sat.revnum = elnum, revnum
    return export_tle(sat)


def test_tle_checksum_and_alpha5():
    l1 = "1 25544U 98067A   08264.51782528 -.00002182  00000-0 -11606-4 0  2927"
    l2 = "2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.72125391563537"
    assert G.tle_checksum(l1) == 7 and G.tle_checksum(l2) == 7
    assert G.tle_norad_id(l1) == 25544
    assert G.tle_norad_id("1 A0001U") == 100001 and G.tle_norad_id("1 Z9999U") == 339999
    assert G.tle_norad_id("1 B1425U") == 111425


def test_tle_epoch_to_iso():
    assert G.tle_epoch_to_iso("08264.51782528") == "2008-09-20T12:25:40.104192"
    assert G.tle_epoch_to_iso("57001.00000000") == "1957-01-01T00:00:00.000000"
    assert G.tle_epoch_to_iso("56366.50000000") == "2056-12-31T12:00:00.000000"
    # a leap-second day counts 86,400 s, so the last fraction stays inside 23:59:59
    assert G.tle_epoch_to_iso("16366.99999999") == "2016-12-31T23:59:59.999136"
    # rounding to the microsecond: 0.00000001 d = 864 us exactly
    assert G.tle_epoch_to_iso("24001.00000001") == "2024-01-01T00:00:00.000864"


def test_tle_record_matches_the_omm_record_and_the_library_reader(elsets):
    """TLE -> record -> row gives the OMM element set, and SGP4 states agree to a millimetre."""
    from sgp4.api import WGS72, Satrec

    for row in elsets.to_pylist():
        l1, l2 = _tle_lines(row)
        rec = G.tle_to_record(l1, l2, name="X")
        got = catalog.records_to_table([rec], "spacetrack_bulk_tle").to_pylist()[0]
        assert got["norad_id"] == row["norad_id"]
        assert got["intl_designator"] == row["intl_designator"]
        assert got["object_name"] == "X" and got["element_set_no"] == 999
        assert got["rev_at_epoch"] == 12345 and got["ephemeris_type"] == 0
        # TLE fields carry fewer digits than CelesTrak's OMM, so compare at TLE precision
        assert abs(got["epoch_tt_s"] - row["epoch_tt_s"]) < 1e-3
        assert got["mean_motion_rev_per_day"] == pytest.approx(row["mean_motion_rev_per_day"],
                                                                abs=1e-8)
        assert got["eccentricity"] == pytest.approx(row["eccentricity"], abs=1e-7)
        for c in ("inclination_deg", "raan_deg", "arg_perigee_deg", "mean_anomaly_deg"):
            assert got[c] == pytest.approx(row[c], abs=1e-4), c
        assert got["bstar_per_earth_radii"] == pytest.approx(row["bstar_per_earth_radii"],
                                                              rel=1e-4, abs=1e-9)
        # the library's own reader on the same lines: same mean elements, and SGP4
        # states over a week agree to a millimetre (the epoch differs < 1 microsecond)
        lib = Satrec.twoline2rv(l1, l2, WGS72)
        ours = C.satrec_from_row(got)
        for a in ("no_kozai", "ecco", "inclo", "nodeo", "argpo", "mo", "bstar"):
            assert getattr(ours, a) == getattr(lib, a), a
        assert abs((ours.jdsatepoch + ours.jdsatepochF) - (lib.jdsatepoch + lib.jdsatepochF)) \
            * DAY < 1e-6
        for tmin in (0.0, 1440.0, 7 * 1440.0):
            e1, r1, _ = ours.sgp4_tsince(tmin)
            e2, r2, _ = lib.sgp4_tsince(tmin)
            if e1 == 0 and e2 == 0:
                assert np.linalg.norm(np.subtract(r1, r2)) < 1e-6  # km


def test_tle_reader_two_and_three_line_sets_bad_and_stray_lines(elsets):
    rows = elsets.to_pylist()
    a1, a2 = _tle_lines(rows[0])
    b1, b2 = _tle_lines(rows[1])
    c1, c2 = _tle_lines(rows[2])
    d1, d2 = _tle_lines(rows[3])
    bad2 = c2[:68] + str((int(c2[68]) + 1) % 10)  # checksum broken
    text = [
        "0 FIRST OBJECT", a1, a2,      # three-line set
        b1, b2,                        # two-line set
        "", c1, bad2,                  # bad checksum: counted, not yielded
        d1,                            # line 1 without its line 2
        "0 TITLE", d1, d2,             # then a full three-line set
        a2,                            # a lone line 2
    ]
    stats = G.TleReadStats()
    recs = list(G.iter_tle_records(text, stats))
    assert [r["NORAD_CAT_ID"] for r in recs] == [rows[0]["norad_id"], rows[1]["norad_id"],
                                                 rows[3]["norad_id"]]
    assert [r["OBJECT_NAME"] for r in recs] == ["FIRST OBJECT", None, "TITLE"]
    assert stats.tles == 4 and stats.bad == 1 and stats.stray_lines == 2
    assert "checksum" in stats.examples[0] and stats.lines == len(text)
    # unwanted IDs are skipped after reading only the number
    stats = G.TleReadStats()
    recs = list(G.iter_tle_records(text, stats, want_ids={rows[1]["norad_id"]}))
    assert [r["NORAD_CAT_ID"] for r in recs] == [rows[1]["norad_id"]]
    assert stats.skipped_id == 3 and stats.bad == 0


def test_bulk_file_quirks_backslash_and_missing_checksum(elsets):
    """Line 1s ending in a backslash are read; 68-character lines are counted, not read."""
    rows = elsets.to_pylist()
    a1, a2 = _tle_lines(rows[0])
    b1, b2 = _tle_lines(rows[1])
    nochk1, nochk2 = b1[:68], b2[:68]
    text = [a1 + "\\\n", a2 + "\n", nochk1, nochk2]
    stats = G.TleReadStats()
    recs = list(G.iter_tle_records(text, stats))
    assert [r["NORAD_CAT_ID"] for r in recs] == [rows[0]["norad_id"]]
    assert stats.trailing_backslash == 1 and stats.no_checksum == 1 and stats.bad == 0
    assert stats.epoch_days == {a1[18:23]: 1, b1[18:23]: 1} or a1[18:23] == b1[18:23]
    with pytest.raises(G.TleNoChecksumError):
        G.tle_to_record(nochk1, nochk2)
    assert G.tle_to_record(a1 + "\\", a2)["NORAD_CAT_ID"] == rows[0]["norad_id"]
    # accepted on layout checks when allowed (Space-Track's 2015-2020 files), flagged
    stats = G.TleReadStats()
    recs = list(G.iter_tle_records(text, stats, allow_no_checksum=True))
    assert [r["_checksum"] for r in recs] == [True, False] and stats.no_checksum == 1
    assert recs[1] == {**G.tle_to_record(b1, b2), "_checksum": False}
    # a 68-character line whose columns are shifted is bad, not accepted
    shifted = nochk1[:30] + " " + nochk1[30:67]
    stats = G.TleReadStats()
    assert list(G.iter_tle_records([shifted, nochk2], stats, allow_no_checksum=True)) == []
    assert stats.bad == 1 and "layout" in stats.examples[0]


def test_tle_with_mismatched_numbers_is_refused(elsets):
    rows = elsets.to_pylist()
    a1, _ = _tle_lines(rows[0])
    _, b2 = _tle_lines(rows[1])
    with pytest.raises(G.TleFormatError, match="numbers differ"):
        G.tle_to_record(a1, b2)


# ----------------------------------------------------------------- pool and split


def _history():
    return catalog.load_spacetrack_gp_history(FIXTURES / "spacetrack_gp_history_synthetic.json")


def _history_satcat(tmp_path):
    return catalog.load_satcat(_satcat(tmp_path, [
        _obj(90001, name="SYNTH A", otype="DEB"), _obj(90002, name="SYNTH B", otype="DEB")]))


def test_exact_duplicates_are_removed_and_same_epoch_changes_counted():
    h = _history()
    doubled = pa.concat_tables([h, h.slice(0, 3)])
    out, st = G.drop_exact_duplicates(doubled)
    assert out.equals(h) and st == G.DedupeStats(15, 3, 0)
    # a reissue: same object and epoch, different B*
    rec = h.slice(0, 1).to_pylist()[0]
    rec["bstar_per_earth_radii"] = 9e-4
    changed = pa.Table.from_pylist([rec], schema=h.schema)
    out, st = G.drop_exact_duplicates(pa.concat_tables([h, changed]))
    assert out.num_rows == 13 and st.exact_duplicates == 0 and st.same_epoch_different == 2


def _reissue(rec, *, dt_s=0.0, number=None, source=None, **changes):
    """A copy of an element-set record shifted by ``dt_s`` with some fields changed."""
    out = dict(rec)
    out["epoch_tt_s"] = rec["epoch_tt_s"] + dt_s
    if number is not None:
        out["element_set_no"] = number
    if source is not None:
        out["source"] = source
    out.update(changes)
    return out


def test_reissues_collapse_to_the_highest_element_set_number():
    h = _history()
    rows = h.to_pylist()
    base = rows[0]  # object 90001's first set
    a = _reissue(base, number=10)
    b = _reissue(base, dt_s=0.0, number=12, bstar_per_earth_radii=9e-4)   # same epoch, kept
    c = _reissue(base, dt_s=30.0, number=11, mean_motion_rev_per_day=15.01)  # 30 s later
    t = pa.Table.from_pylist([a, b, c, *rows[1:]], schema=h.schema)
    out, st = G.collapse_reissues(t)
    assert out.num_rows == t.num_rows - 2
    first = out.filter(pc.and_(
        pc.equal(out.column("epoch_tt_s"), base["epoch_tt_s"]),
        pc.equal(out.column("norad_id"), base["norad_id"])))
    assert first.num_rows == 1 and first.column("element_set_no")[0].as_py() == 12
    assert st.groups == 1 and st.rows_removed == 2 and st.near_simultaneous_groups == 1
    assert st.same_epoch_groups == 0 and st.max_group_span_s == 30.0 and st.tie_groups == 0
    # sets more than 60 s apart are separate element sets, untouched
    far = _reissue(base, dt_s=61.0, number=1)
    out, st = G.collapse_reissues(pa.Table.from_pylist([a, far], schema=h.schema))
    assert out.num_rows == 2 and st.groups == 0 and st.rows_removed == 0
    # chaining: 50 s steps join into one group spanning 100 s
    chain = [_reissue(base, dt_s=50.0 * k, number=k + 1) for k in range(3)]
    out, st = G.collapse_reissues(pa.Table.from_pylist(chain, schema=h.schema))
    assert out.num_rows == 1 and out.column("element_set_no")[0].as_py() == 3
    assert st.max_group_span_s == 100.0
    # other objects never join a group
    other = _reissue(base, number=99, norad_id=90002)
    out, st = G.collapse_reissues(pa.Table.from_pylist([a, other], schema=h.schema))
    assert out.num_rows == 2 and st.groups == 0


def test_reissue_ties_go_to_the_set_read_last():
    h = _history()
    base = h.to_pylist()[0]
    a = _reissue(base, number=7, source="first")
    b = _reissue(base, number=7, source="second", bstar_per_earth_radii=9e-4)
    out, st = G.collapse_reissues(pa.Table.from_pylist([a, b], schema=h.schema))
    assert out.column("source").to_pylist() == ["second"]
    assert st.tie_groups == 1 and st.same_epoch_groups == 1 and st.removed_by_source == {"first": 1}
    # a missing number counts lowest, and all-missing is a tie settled by read order
    out, _ = G.collapse_reissues(pa.Table.from_pylist(
        [_reissue(base, number=3, source="numbered"), {**b, "element_set_no": None}],
        schema=h.schema))
    assert out.column("source").to_pylist() == ["numbered"]
    out, st = G.collapse_reissues(pa.Table.from_pylist(
        [{**a, "element_set_no": None}, {**b, "element_set_no": None}], schema=h.schema))
    assert out.column("source").to_pylist() == ["second"] and st.tie_groups == 1
    # the last-read rule follows input position, not epoch: the later-read set wins
    # even when its epoch is earlier
    early_read_late_epoch = _reissue(base, dt_s=20.0, number=5, source="read_first")
    late_read_early_epoch = _reissue(base, number=5, source="read_second")
    out, _ = G.collapse_reissues(pa.Table.from_pylist(
        [early_read_late_epoch, late_read_early_epoch], schema=h.schema))
    assert out.column("source").to_pylist() == ["read_second"]


def test_collapsing_reissues_removes_a_noise_sma_rise(tmp_path, filters):
    """A same-epoch reissue with a 2 km higher SMA would trip the SMA-rise rule alone."""
    h = _history()
    keep_obj = h.filter(pc.equal(h.column("norad_id"), 90001))
    rows = keep_obj.to_pylist()
    last = rows[-1]
    a_km = last["semimajor_axis_km"]
    noisy = _reissue(last, dt_s=5.0, number=(last["element_set_no"] or 0) - 1,
                     semimajor_axis_km=a_km + 2.0)
    t = pa.Table.from_pylist([*rows[:-1], noisy, last], schema=h.schema)
    sat = _history_satcat(tmp_path)
    res = G.build_pool(t, sat, filters, "2000-01-01", "2026-01-01")
    assert res.reissues.rows_removed == 1
    assert res.objects_dropped_at_rule["no_sma_increase"] == 0
    assert set(res.table.column("norad_id").to_pylist()) == {90001}


def test_pool_keeps_an_object_with_one_spike_and_counts_it(tmp_path, filters):
    """A single set 2 km above both neighbours is left out of the history rules only."""
    h = _history()
    rows = h.filter(pc.equal(h.column("norad_id"), 90001)).to_pylist()
    rows[2] = {**rows[2], "semimajor_axis_km": rows[2]["semimajor_axis_km"] + 2.0}
    t = pa.Table.from_pylist(rows, schema=h.schema)
    sat = _history_satcat(tmp_path)
    res = G.build_pool(t, sat, filters, "2000-01-01", "2026-01-01")
    assert res.table.num_rows == len(rows)  # the spike set stays in the pool
    rise = res.history_rules["no_sma_increase"]
    assert rise == {"objects_flagged": 0, "trips": 0, "spike_sets_left_out": 1,
                    "objects_flagged_without_spike_rule": 1, "trips_without_spike_rule": 1}
    assert set(res.history_rules) == set(catalog.HISTORY_RULES)
    off = dataclasses.replace(filters, exclude_history_spikes=False)
    assert G.build_pool(t, sat, off, "2000-01-01", "2026-01-01").table.num_rows == 0


def test_pool_applies_filters_and_reports_each_rule(tmp_path, filters):
    h = _history()
    res = G.build_pool(pa.concat_tables([h, h]), _history_satcat(tmp_path), filters,
                       "2000-01-01", "2026-01-01")
    assert res.n_loaded == 24 and res.n_in_span == 24 and res.dedupe.exact_duplicates == 12
    # 90002 raises its orbit by ~37 km: the SMA-rise rule drops the whole object
    assert res.dropped_at_rule["no_sma_increase"] == 6
    assert res.objects_dropped_at_rule["no_sma_increase"] == 1
    assert sum(res.objects_dropped_at_rule.values()) == 1
    assert set(res.table.column("norad_id").to_pylist()) == {90001}
    assert res.n_objects_in == 2 and res.n_objects_kept == 1
    t = res.table.column("epoch_tt_s").to_numpy()
    assert np.all(np.diff(t) > 0)  # sorted by (object, epoch)
    narrow = G.build_pool(h, _history_satcat(tmp_path), filters, "1990-01-01", "1990-02-01")
    assert narrow.n_in_span == 0 and narrow.table.num_rows == 0


def test_label_pool_counts_by_label():
    cfg = load_split_config(REPO / "config" / "splits.toml")
    t = pa.table({"norad_id": [90001, 90001, 24946],
                  "epoch_tt_s": [F.utc_to_tt_seconds(x) for x in
                                 ("2020-03-01T00:00:00", "2026-06-01T00:00:00",
                                  "2020-03-01T00:00:00")]})
    labeled, summary, moved = G.label_pool(t, cfg, last_observed_date_utc="2026-11-22")
    lab = labeled.column("split").to_pylist()
    assert lab[2] == "reserved_object"  # Iridium 33 is forced held out
    assert lab[1] in ("reserved_time", "test")
    assert sum(v["rows"] for v in summary.values()) == 3 and moved == {}


def test_windows_must_end_within_the_downloaded_history():
    """History ends 2026-01-01: a 2025-12-28 start (ends 2026-01-04) is excluded, any role."""
    cfg = load_split_config(REPO / "config" / "splits.toml")
    starts = ("2025-06-01T00:00:00", "2025-12-24T23:59:59", "2025-12-28T00:00:00",
              "2025-12-28T00:00:00")
    t = pa.table({"norad_id": [90001, 90001, 90001, 24946],
                  "epoch_tt_s": [F.utc_to_tt_seconds(x) for x in starts]})
    plain, _, _ = G.label_pool(t, cfg, "2026-11-22")
    labeled, summary, moved = G.label_pool(t, cfg, "2026-11-22",
                                           history_end_utc="2026-01-01T00:00:00")
    before, after = plain.column("split").to_pylist(), labeled.column("split").to_pylist()
    assert after[:2] == before[:2] and before[2] != "excluded"
    assert after[2] == after[3] == "excluded"
    # 24946 is forced held out: its 2025 start is a test row before the rule
    assert before[3] == "test"
    want = {"test": 2} if before[2] == "test" else {before[2]: 1, "test": 1}
    assert moved == want


# ----------------------------------------------------------------- sampling


def _labeled_pool(n_obj=40, n_epochs=60, seed=1):
    """Synthetic labeled pool over 2020: train, dev, held-out roles, some excluded rows.

    Dev objects' epochs on days 100-190 are dev_time (a stand-in time block).
    """
    rng = np.random.default_rng(seed)
    ids, t, lab = [], [], []
    base = F.utc_to_tt_seconds("2020-01-01T00:00:00")
    for o in range(n_obj):
        times = np.sort(base + rng.uniform(0, 365 * DAY, n_epochs))
        role = ["train", "dev", "reserved_object", "test"][o % 4]
        for x in times:
            ids.append(10000 + o)
            t.append(float(x))
            r = role
            if role == "dev" and 100 * DAY <= x - base <= 190 * DAY:
                r = "dev_time"
            lab.append(r if rng.random() > 0.1 else "excluded")
    return pa.table({"norad_id": ids, "epoch_tt_s": t, "split": lab})


def test_sampling_spacing_roles_and_rounds(gcfg):
    pool = _labeled_pool()
    cfg = dataclasses.replace(gcfg, max_starts_per_object=5)
    w = G.sample_windows(pool, cfg)
    assert set(w.column("split").to_pylist()) == {"train", "dev", "dev_time"}
    ids, t = w.column("norad_id").to_numpy(), w.column("epoch_tt_s").to_numpy()
    for o in np.unique(ids):
        # spacing and the cap hold over an object's starts in both streams together
        ts = np.sort(t[ids == o])
        assert ts.size <= 5
        assert np.all(np.diff(ts) >= 7 * DAY)
    # in each stream, every object gets its first start before any gets a second
    rounds = w.column("start_round").to_numpy()
    split = np.array(w.column("split").to_pylist())
    for timed in (True, False):
        sel = (split == "dev_time") == timed
        r, o = rounds[sel], ids[sel]
        assert np.all(np.diff(r) >= 0)
        n_obj = np.unique(o).size
        assert np.unique(o[:n_obj]).size == n_obj
    assert w.column("window_index").to_pylist() == list(range(w.num_rows))


def test_sampling_without_dev_time_is_one_stream(gcfg):
    """With no dev_time share the rule is the single-stream rule of 2026-11-25."""
    pool = _labeled_pool()
    cfg = dataclasses.replace(gcfg, roles=("train", "dev"), dev_time_share=0.0,
                              max_starts_per_object=5)
    w = G.sample_windows(pool, cfg)
    assert set(w.column("split").to_pylist()) == {"train", "dev"}
    rounds = w.column("start_round").to_numpy()
    assert np.all(np.diff(rounds) >= 0)


def test_dev_time_share_is_exact_and_spread(gcfg):
    pool = _labeled_pool(n_obj=80)
    w = G.sample_windows(pool, gcfg, 200)
    is_time = np.array(w.column("split").to_pylist()) == "dev_time"
    # the first n windows hold floor(n * 0.1) dev_time windows, for every n
    for n in range(1, 201):
        assert is_time[:n].sum() == n // 10, n
    assert G._time_share_count(50_000, 0.1) == 5_000
    assert G._time_share_count(29, 0.1) == 2
    # the dev_time windows come only from dev objects' dev_time rows
    lab = {(r["norad_id"], r["epoch_tt_s"]): r["split"] for r in pool.to_pylist()}
    for r in w.filter(pa.array(is_time)).to_pylist():
        assert lab[(r["norad_id"], r["epoch_tt_s"])] == "dev_time"


def test_dev_time_stream_running_out_is_refused(gcfg):
    pool = _labeled_pool()
    big = dataclasses.replace(gcfg, dev_time_share=0.9)
    with pytest.raises(ValueError, match="dev_time stream runs out"):
        G.sample_windows(pool, big, 200)
    no_time = pool.filter(pc.not_equal(pool.column("split"), "dev_time"))
    with pytest.raises(ValueError, match="dev_time stream runs out"):
        G.sample_windows(no_time, gcfg, 30)


def test_sampling_is_seeded_and_stages_are_prefixes(gcfg):
    pool = _labeled_pool()
    small = G.sample_windows(pool, gcfg, 30)
    big = G.sample_windows(pool, gcfg, 120)
    assert small.equals(big.slice(0, 30))
    assert small.equals(G.sample_windows(pool, gcfg, 30))
    other = G.sample_windows(pool, dataclasses.replace(gcfg, seed=gcfg.seed + 1), 30)
    assert not small.equals(other)
    with pytest.raises(ValueError, match="asked for"):
        G.sample_windows(pool, gcfg, 10**6)


def test_dailyap_subsample_is_seeded_subset(gcfg):
    w = G.sample_windows(_labeled_pool(), gcfg, 100)
    a = G.dailyap_subsample(w, 10, gcfg.seed)
    assert a.num_rows == 10 and set(a.column("window_index").to_pylist()) <= set(range(100))
    assert np.all(np.diff(a.column("window_index").to_numpy()) > 0)
    assert a.equals(G.dailyap_subsample(w, 10, gcfg.seed))


def test_dailyap_draw_follows_window_identity_not_position(gcfg):
    w = G.sample_windows(_labeled_pool(), gcfg, 100)
    a = G.dailyap_subsample(w, 10, gcfg.seed)
    chosen = set(G.dailyap_window_keys(a))
    # reorder the sample and renumber window_index: the same windows are chosen
    perm = np.random.default_rng(7).permutation(w.num_rows)
    shuffled = w.take(pa.array(perm)).set_column(
        w.column_names.index("window_index"), "window_index",
        pa.array(np.arange(w.num_rows), type=pa.int64()))
    assert set(G.dailyap_window_keys(G.dailyap_subsample(shuffled, 10, gcfg.seed))) == chosen
    # drop half of the other windows: every chosen window still in the sample stays chosen
    keep = [k in chosen or i % 2 == 0 for i, k in enumerate(G.dailyap_window_keys(w))]
    part = w.filter(pa.array(keep))
    assert chosen <= set(G.dailyap_window_keys(G.dailyap_subsample(part, 10, gcfg.seed)))
    sub = w.slice(0, 40)  # a smaller stage is a prefix of a larger one
    in_sub = chosen & set(G.dailyap_window_keys(sub))
    assert in_sub <= set(G.dailyap_window_keys(G.dailyap_subsample(sub, 10, gcfg.seed)))
    # the key is the object and the start epoch
    row = w.slice(0, 1).to_pylist()[0]
    assert G.dailyap_window_keys(w)[0] == f"{row['norad_id']}:{float(row['epoch_tt_s'])!r}"
    other = G.dailyap_subsample(w, 10, gcfg.seed + 1)
    assert set(G.dailyap_window_keys(other)) != chosen


# ----------------------------------------------------------------- drop statuses


def _one(elsets, norad, epoch_utc="2024-06-15T00:00:00", **changes):
    i = elsets.column("norad_id").to_pylist().index(norad)
    rec = elsets.slice(i, 1).to_pylist()[0]
    rec.update(epoch_utc=epoch_utc, epoch_tt_s=float(F.elset_epoch_to_tt_seconds(epoch_utc)))
    rec.update(changes)
    return pa.Table.from_pylist([rec], schema=elsets.schema)


def _truth_with(sgp4, rtn, status="ok"):
    tr = sgp4.trajectory
    return TruthResult(norad_id=tr.norad_id, status=status, trajectory=Trajectory(
        norad_id=tr.norad_id, t_tt_s=tr.t_tt_s.copy(),
        r_gcrf_km=R.states_from_rtn(tr.r_gcrf_km, tr.v_gcrf_km_s, rtn),
        v_gcrf_km_s=tr.v_gcrf_km_s.copy(), source="truth"))


def test_rtn_domain_is_a_counted_drop_status(elsets, sw, rcfg):
    grid = R.horizon_grid(rcfg)
    el = _one(elsets, 25544)
    sg = C.propagate_sgp4_from_epoch(el, grid)[0]
    ok = _truth_with(sg, np.zeros((grid.size, 3)))
    tr = ok.trajectory
    flipped = dataclasses.replace(ok, trajectory=dataclasses.replace(tr, r_gcrf_km=-tr.r_gcrf_km))
    row = el.to_pylist()[0]
    res = G.window_result(row, sg, flipped, sw, "train", grid, rcfg)
    assert res.status == "rtn_domain" and res.causes == ("rtn_domain",) and res.table is None
    assert res.altitude_band == "400-600" and "RTNDomainError" in res.message
    assert R.count_windows([res]) == {("rtn_domain", "400-600", ">=150"): 1}
    assert "rtn_domain" in R.DROP_STATUSES and R.DROP_STATUSES[-1] == "rtn_domain"
    assert G.window_result(row, sg, ok, sw, "train", grid, rcfg).status == "ok"
    # a continuity break mid-window: du jumps by 2 rad between two horizons
    rc = np.linalg.norm(tr.r_gcrf_km, axis=1)
    rtn = np.zeros((grid.size, 3))
    rtn[100:, 1] = 2.0 * rc[100:]
    res = G.window_result(row, sg, _truth_with(sg, rtn), sw, "train", grid, rcfg)
    assert res.status == "rtn_domain" and "continuity break" in res.message


def test_large_fit_misfit_is_a_flag_not_a_drop():
    from types import SimpleNamespace as NS

    def truth(rms_m):
        return NS(start_fit=NS(rms_m=rms_m))

    assert G._flags(truth(999.0), 1000.0) == []
    assert G._flags(truth(1000.5), 1000.0) == ["fit_rms_above_threshold"]
    assert G._flags(None, 1000.0) == [] and G._flags(NS(start_fit=None), 1000.0) == []
    assert G._flags(truth(None), 1000.0) == []


def test_large_area_to_mass_is_a_flag_not_a_drop():
    from types import SimpleNamespace as NS

    flags = G.AreaToMassFlags(1.0, 0.1, ("PAY", "R/B"))

    def truth(a2m):
        return NS(start_fit=None, area_to_mass_m2_per_kg=a2m)

    any_, intact = "area_to_mass_above_threshold", "intact_area_to_mass_above_threshold"
    assert G._flags(truth(0.1), 1000.0, flags, "PAY") == []  # thresholds are exclusive
    assert G._flags(truth(0.2), 1000.0, flags, "PAY") == [intact]
    assert G._flags(truth(0.2), 1000.0, flags, "R/B") == [intact]
    assert G._flags(truth(0.2), 1000.0, flags, "DEB") == []
    assert G._flags(truth(1.5), 1000.0, flags, "DEB") == [any_]
    assert G._flags(truth(1.5), 1000.0, flags, "PAY") == [any_, intact]
    # no truth, no drag (A/m None), or no thresholds: no area-to-mass flag
    assert G._flags(None, 1000.0, flags, "PAY") == []
    assert G._flags(truth(None), 1000.0, flags, "PAY") == []
    assert G._flags(truth(5.0), 1000.0) == []
    assert set(G.LOG_FLAGS) == {"fit_rms_above_threshold", any_, intact}
    with pytest.raises(ValueError, match="positive"):
        G.AreaToMassFlags(intact_area_to_mass_flag_m2_per_kg=0.0)


def test_area_to_mass_log_fields():
    from types import SimpleNamespace as NS

    from orbit_correction import truth_prop as T

    tcfg = T.load_truth_config()
    cal = T.AreaToMassCalibration(
        rule=tcfg.area_to_mass_rule, area_to_mass_bstar_m2_per_kg=0.001,
        area_to_mass_m2_per_kg=0.03, factor=30.0, span_s=5760.0, n_samples=97,
        sgp4_side=-0.03, truth_side=-0.001, density_ratio=28.0, wall_s=0.04)
    out = G._area_to_mass_fields(NS(area_to_mass_m2_per_kg=0.03, area_to_mass_calibration=cal),
                                 tcfg)
    assert out == {"area_to_mass_rule": "bstar_decay_match_rev",
                   "area_to_mass_calibrated": True, "area_to_mass_m2_per_kg": 0.03,
                   "area_to_mass_factor": 30.0,
                   "area_to_mass_calibration": dataclasses.asdict(cal)}
    json.dumps(out)  # a log record is JSON
    bstar = dataclasses.replace(tcfg, area_to_mass_rule=T.BSTAR_AREA_TO_MASS_RULE)
    out = G._area_to_mass_fields(NS(area_to_mass_m2_per_kg=0.001,
                                    area_to_mass_calibration=None), bstar)
    assert out == {"area_to_mass_rule": "bstar", "area_to_mass_calibrated": None,
                   "area_to_mass_m2_per_kg": 0.001,
                   "area_to_mass_factor": None, "area_to_mass_calibration": None}
    assert G._area_to_mass_fields(None, tcfg)["area_to_mass_m2_per_kg"] is None
    assert G._area_to_mass_fields(None, tcfg)["area_to_mass_calibrated"] is None


def test_window_dropped_before_calibration_logs_no_calibration():
    """A window dropped before the calibration under a calibrated rule (a start below the
    re-entry altitude, or a failed job): no factor, no A/m, no A/m flags, and the record
    says no calibration was made, even if the truth result carries a B*-derived A/m."""
    from types import SimpleNamespace as NS

    from orbit_correction import truth_prop as T

    tcfg = T.load_truth_config()
    flags = G.AreaToMassFlags()
    dropped = NS(status="reentry", area_to_mass_m2_per_kg=5.0, area_to_mass_calibration=None,
                 start_fit=None)
    out = G._area_to_mass_fields(dropped, tcfg)
    assert out == {"area_to_mass_rule": "bstar_decay_match_rev",
                   "area_to_mass_calibrated": False, "area_to_mass_m2_per_kg": None,
                   "area_to_mass_factor": None, "area_to_mass_calibration": None}
    assert G._flags(dropped, 1000.0, flags, "PAY", tcfg) == []
    # without the config, the flags read the result itself (the earlier behaviour)
    assert G._flags(dropped, 1000.0, flags, "PAY") == [
        "area_to_mass_above_threshold", "intact_area_to_mass_above_threshold"]
    # under the B* rule the B* A/m is the A/m, and is flagged
    bstar = dataclasses.replace(tcfg, area_to_mass_rule=T.BSTAR_AREA_TO_MASS_RULE)
    assert G._area_to_mass_fields(dropped, bstar)["area_to_mass_m2_per_kg"] == 5.0
    assert G._flags(dropped, 1000.0, flags, "DEB", bstar) == ["area_to_mass_above_threshold"]


def test_start_below_the_floor_gets_its_own_status(elsets, sw, rcfg):
    # ISS elements at 16.6 rev/day: about 111 km, below the 120 km floor at the epoch
    el = _one(elsets, 25544, mean_motion_rev_per_day=16.6)
    start = C.sgp4_epoch_states(el)[0]
    assert start.trajectory is None and start.status.below_floor
    res = G.pre_truth_result(el.to_pylist()[0], start, sw, "train", rcfg)
    assert res.status == "start_below_floor" and res.truth_status == "not_run"
    assert set(G.PRE_TRUTH_STATUSES) <= set(G.generation_statuses())
    assert set(R.WINDOW_STATUSES) <= set(G.generation_statuses())


# ----------------------------------------------------------------- chunked runs


def _windows(elsets, gcfg):
    """Eight windows on fixture objects at 2024 epochs, labeled train/dev, sample order."""
    plan = [(25544, "2024-03-01T00:00:00"), (13777, "2024-03-05T06:00:00"),
            (19826, "2024-04-01T00:00:00"), (22236, "2024-05-01T12:00:00"),
            (25544, "2024-06-01T00:00:00"), (36123, "2024-06-20T00:00:00"),
            (2828, "2024-07-01T00:00:00"), (25544, "2024-08-01T00:00:00")]
    rows = [_one(elsets, n, e).to_pylist()[0] for n, e in plan]
    t = pa.Table.from_pylist(rows, schema=elsets.schema)
    t = t.append_column("split", pa.array(["train", "dev"] * 4))
    t = t.append_column("window_index", pa.array(np.arange(8), type=pa.int64()))
    t = t.append_column("start_round", pa.array([1] * 8, type=pa.int64()))
    t = t.append_column("object_type", pa.array(["PAY", "R/B", "DEB", "PAY"] * 2))
    return t


class FakeTruth:
    """Stand-in truth runner: SGP4 plus a known residual; some windows fail on purpose."""

    def __init__(self, windows, dt, fail=None):
        self.rows = {(r["norad_id"], r["epoch_tt_s"]): r for r in windows.to_pylist()}
        self.schema = windows.select(C.REQUIRED_COLUMNS).schema
        self.dt = dt
        self.fail = fail or {}
        self.calls = 0
        self.jobs = 0

    def __call__(self, jobs):
        self.calls += 1
        self.jobs += len(jobs)
        out = []
        for job in jobs:
            key = (job.initial.norad_id, float(job.initial.t_tt_s[0]))
            row = self.rows[key]
            assert np.array_equal(job.t_out_tt_s, row["epoch_tt_s"] + self.dt)
            # fitted start (the default): SGP4 samples over [epoch - 0.25 d, epoch]
            fs = job.fit_samples
            assert fs is not None and fs.norad_id == key[0]
            assert fs.t_tt_s[-1] == key[1] and fs.t_tt_s[0] == key[1] - 0.25 * DAY
            el = pa.Table.from_pylist([{c: row[c] for c in C.REQUIRED_COLUMNS}],
                                      schema=self.schema)
            sg = C.propagate_sgp4_from_epoch(el, self.dt)[0]
            kind = self.fail.get(key[1])
            if kind == "error":
                out.append(TruthResult(norad_id=key[0], status="error", message="boom"))
                continue
            if kind == "fit_failed":
                out.append(TruthResult(norad_id=key[0], status="fit_failed",
                                       message="not_converged"))
                continue
            rtn = np.column_stack([np.full(self.dt.size, 0.01), self.dt / DAY,
                                   np.zeros(self.dt.size)])
            res = _truth_with(sg, rtn)
            if kind == "far":
                tr = res.trajectory
                res = dataclasses.replace(
                    res, trajectory=dataclasses.replace(tr, r_gcrf_km=-tr.r_gcrf_km))
            out.append(dataclasses.replace(res, wall_s=0.001, n_evaluations=1, start_scale=1.0))
        return out


@pytest.fixture(scope="module")
def tcfg():
    from orbit_correction import truth_prop as T

    return T.load_truth_config()  # no JVM: reading the config only


def _run(tmp_path, elsets, sw, rcfg, gcfg, runner=None, chunk=3, windows=None, restart=None,
         truth_cfg=None, dt=None, plan_extra=None, area_flags=None):
    from orbit_correction import truth_prop as T

    w = windows if windows is not None else _windows(elsets, gcfg)
    if dt is None:
        dt = R.horizon_grid(rcfg)
        dt = dt[dt <= DAY]
    runner = runner or FakeTruth(w, dt)
    strata = G.window_strata(w, sw, rcfg, gcfg)
    settings = G.RunSettings(run_id="test", label="baseline", chunk_windows=chunk, n_workers=1,
                             area_flags=area_flags or G.AreaToMassFlags())
    man = G.run_generation(w, tmp_path / "run", settings, dt_s=dt, residual_cfg=rcfg,
                           space_weather=sw, strata=strata, truth_runner=runner,
                           truth_cfg=truth_cfg or T.load_truth_config(),
                           restart_runner=restart, manifest_extra={"inputs": {"x": 1}},
                           plan_extra={"space_weather_source_sha256": "a" * 64}
                           if plan_extra is None else plan_extra)
    return w, dt, runner, man


def _set(table, name, values):
    i = table.column_names.index(name)
    return table.set_column(i, table.schema.field(name), pa.array(values,
                                                                 table.schema.field(name).type))


def test_run_writes_chunks_log_and_manifest(tmp_path, elsets, sw, rcfg, gcfg):
    w = _windows(elsets, gcfg)
    dt = R.horizon_grid(rcfg)
    dt = dt[dt <= DAY]
    fail = {w.column("epoch_tt_s")[2].as_py(): "error", w.column("epoch_tt_s")[5].as_py(): "far",
            w.column("epoch_tt_s")[7].as_py(): "fit_failed"}
    runner = FakeTruth(w, dt, fail)
    _, _, _, man = _run(tmp_path, elsets, sw, rcfg, gcfg, runner=runner, windows=w)
    out = tmp_path / "run"
    assert sorted(p.name for p in out.glob("chunk_*.parquet")) == [
        "chunk_00000.parquet", "chunk_00001.parquet", "chunk_00002.parquet"]
    log = G.read_logs(out)
    assert [r["window_index"] for r in log] == list(range(8))  # every window, once
    st = {r["window_index"]: r["status"] for r in log}
    assert st[2] == "truth_error" and st[5] == "rtn_domain" and st[7] == "truth_fit_failed"
    assert all(st[i] == "ok" for i in (0, 1, 3, 4, 6))
    assert all(r["label"] == "baseline" and r["chunk_file"].startswith("chunk_") for r in log)
    # rows: only ok windows, contract-valid, labeled in the file metadata
    tables = [pq.read_table(p) for p in sorted(out.glob("chunk_*.parquet"))]
    for t in tables:
        validate_residual_table(t)
        assert t.schema.metadata[b"label"] == b"baseline"
    assert sum(t.num_rows for t in tables) == 5 * dt.size == man["n_rows"]
    assert man["status"] == {"ok": 5, "rtn_domain": 1, "truth_error": 1, "truth_fit_failed": 1}
    assert man["plan"]["start_rule"] == "fit_to_sgp4_before_epoch"
    assert man["plan"]["rtn_conversion"] == G.RTN_CONVERSION
    assert man["plan"]["fit_rms_flag_m"] == 1000.0 and man["flags"] == {}
    # the area-to-mass rule and flag thresholds are pinned in the plan; the log carries
    # the object type, the rule and the A/m (None here: the stand-in truth sets none)
    assert man["plan"]["area_to_mass_rule"] == "bstar_decay_match_rev"
    assert man["plan"]["area_to_mass_flags"] == {
        "area_to_mass_flag_m2_per_kg": 1.0, "intact_area_to_mass_flag_m2_per_kg": 0.1,
        "intact_object_types": ["PAY", "R/B"]}
    assert man["flags_by_object_type_band"] == {}
    assert [r["object_type"] for r in log] == ["PAY", "R/B", "DEB", "PAY"] * 2
    assert all(r["area_to_mass_rule"] == "bstar_decay_match_rev"
               and r["area_to_mass_calibrated"] in (None, False)
               and r["area_to_mass_m2_per_kg"] is None and r["area_to_mass_factor"] is None
               and r["area_to_mass_calibration"] is None for r in log)
    # the unwrapped angle's extent is logged for kept windows, None for dropped ones
    for r in log:
        if r["status"] == "ok":
            assert 0 < r["du_max_abs_rad"] < 1e-3 and 0 <= r["du_max_step_rad"] < 1e-4
        else:
            assert r["du_max_abs_rad"] is None and r["du_max_step_rad"] is None
        assert r["flags"] == []
    assert man["worker_pool_crashes"] == 0
    assert sum(man["counts_by_status_band_bin"].values()) == 8
    assert man["n_chunks"] == 3 and man["chunks_written_this_call"] == [0, 1, 2]
    assert man["inputs"] == {"x": 1} and "commit" in man["code"]
    assert json.loads((out / "run_manifest.json").read_text()) == man
    # fit samples: 361 at 60 s over [epoch - 6 h, epoch], logged per window
    for r in log:
        assert (r["fit_sample_first_offset_s"], r["fit_sample_last_offset_s"],
                r["fit_n_samples"]) == (-21600.0, 0.0, 361), r["window_index"]


def test_run_accepts_dev_time_and_refuses_other_labels(tmp_path, elsets, sw, rcfg, gcfg):
    w = _windows(elsets, gcfg)
    w = _set(w, "split", ["train", "dev", "dev_time", "dev"] * 2)
    _, _, _, man = _run(tmp_path, elsets, sw, rcfg, gcfg, windows=w)
    assert man["status_by_split"]["dev_time|ok"] >= 1
    assert G.RUN_LABELS == ("train", "dev", "dev_time")
    for bad in ("test", "reserved_object", "reserved_time", "excluded"):
        wb = _set(w, "split", ["train"] * 7 + [bad])
        with pytest.raises(ValueError, match="split labels"):
            _run(tmp_path / bad, elsets, sw, rcfg, gcfg, windows=wb)
        assert not (tmp_path / bad / "run").exists()  # refused before anything is written


def test_resume_skips_verified_chunks_and_redoes_damaged_ones(tmp_path, elsets, sw, rcfg, gcfg):
    w, dt, runner, man = _run(tmp_path, elsets, sw, rcfg, gcfg)
    first = runner.jobs
    out = tmp_path / "run"
    # a second call does nothing new
    _, _, runner2, man2 = _run(tmp_path, elsets, sw, rcfg, gcfg, runner=FakeTruth(w, dt))
    assert runner2.calls == 0 and man2["chunks_skipped_this_call"] == [0, 1, 2]
    assert man2["counts_by_status_band_bin"] == man["counts_by_status_band_bin"]
    # a damaged Parquet file and a missing marker: only those chunks are redone
    with open(out / "chunk_00001.parquet", "ab") as f:
        f.write(b"x")
    (out / "chunk_00002.done.json").unlink()
    runner3 = FakeTruth(w, dt)
    _, _, _, man3 = _run(tmp_path, elsets, sw, rcfg, gcfg, runner=runner3)
    assert man3["chunks_written_this_call"] == [1, 2] and runner3.jobs == first - 3
    assert len(G.read_logs(out)) == 8
    # a different chunk size is a different run
    with pytest.raises(ValueError, match="different run"):
        _run(tmp_path, elsets, sw, rcfg, gcfg, chunk=4)


def test_chunk_marker_names_its_windows(tmp_path, elsets, sw, rcfg, gcfg):
    w, _, _, man = _run(tmp_path, elsets, sw, rcfg, gcfg)
    out = tmp_path / "run"
    digest = G._ids_digest(w.slice(0, 3))
    assert G.chunk_is_complete(out, 0, digest)
    assert not G.chunk_is_complete(out, 0, G._ids_digest(w.slice(1, 3)))
    assert G.chunk_bounds(8, 3) == [(0, 3), (3, 6), (6, 8)]
    # markers record the plan's hash and the code
    marker = json.loads((out / "chunk_00000.done.json").read_text())
    assert marker["plan_sha256"] == man["plan_sha256"]
    assert marker["code"]["commit"] == man["plan"]["code"]["commit"]
    assert G.chunk_is_complete(out, 0, digest, man["plan_sha256"])
    assert not G.chunk_is_complete(out, 0, digest, "0" * 64)


def _resume_changed(tmp_path, elsets, sw, rcfg, gcfg, new_rcfg=None, before_resume=None,
                    **changes):
    """Run, drop chunk 2's marker, then resume with one input changed: must be refused."""
    w, dt, _, _ = _run(tmp_path, elsets, sw, rcfg, gcfg)
    (tmp_path / "run" / "chunk_00002.done.json").unlink()
    kw = {"windows": w, "dt": dt, **changes}
    if before_resume is not None:
        before_resume()
    with pytest.raises(ValueError, match="different run|another run plan") as exc:
        _run(tmp_path, elsets, sw, new_rcfg or rcfg, gcfg, **kw)
    # nothing was written for the missing chunk
    assert not (tmp_path / "run" / "chunk_00002.done.json").exists()
    return str(exc.value)


def test_resume_refuses_changed_band_edges(tmp_path, elsets, sw, rcfg, gcfg):
    r2 = dataclasses.replace(rcfg, altitude_edges_km=tuple(x + 1 for x in rcfg.altitude_edges_km))
    assert "residual_settings_sha256" in _resume_changed(tmp_path, elsets, sw, rcfg, gcfg,
                                                         new_rcfg=r2)


def test_resume_refuses_shifted_horizons(tmp_path, elsets, sw, rcfg, gcfg):
    dt = R.horizon_grid(rcfg)
    dt = dt[dt <= DAY]
    shifted = dt + np.r_[0.0, np.ones(dt.size - 1)]  # every horizon but t0 moved by 1 s
    msg = _resume_changed(tmp_path, elsets, sw, rcfg, gcfg, dt=shifted)
    assert "horizons_sha256" in msg


def _truth_variant(change: str, tmp_path):
    """The configured truth with its area-to-mass rule changed (or named nowhere)."""
    from orbit_correction import truth_prop as T

    cfg = T.load_truth_config()
    if change == "no_rule_in_file":
        # a file that names no rule (and so has no span setting) loads as "bstar"
        text = T.CONFIG_PATH.read_text()
        old = "\n".join(ln for ln in text.splitlines()
                        if not ln.startswith(("area_to_mass_rule", "decay_span")))
        (tmp_path / "old_truth.toml").write_text(old)
        return T.load_truth_config(tmp_path / "old_truth.toml")
    span = None if change == T.DECAY_MATCH_AREA_TO_MASS_RULE else cfg.decay_span_s
    return dataclasses.replace(cfg, area_to_mass_rule=change, decay_span_s=span)


@pytest.mark.parametrize("change", ["bstar", "bstar_density_ratio", "bstar_decay_match",
                                    "no_rule_in_file"])
def test_resume_refuses_another_area_to_mass_rule(tmp_path, elsets, sw, rcfg, gcfg, change):
    """The configured rule is pinned: resuming with any other rule, or with a config file
    that names none (the B* rule), is refused as a different run."""
    other = _truth_variant(change, tmp_path)
    assert other.area_to_mass_rule != "bstar_decay_match_rev"
    msg = _resume_changed(tmp_path, elsets, sw, rcfg, gcfg, truth_cfg=other)
    assert "area_to_mass_rule" in msg and "truth_settings_sha256" in msg


@pytest.mark.parametrize("flags", [
    G.AreaToMassFlags(area_to_mass_flag_m2_per_kg=2.0),
    G.AreaToMassFlags(intact_area_to_mass_flag_m2_per_kg=0.2),
    G.AreaToMassFlags(intact_object_types=("PAY",)),
], ids=["any_object", "intact", "intact_types"])
def test_resume_refuses_other_area_to_mass_flag_thresholds(tmp_path, elsets, sw, rcfg, gcfg,
                                                           flags):
    msg = _resume_changed(tmp_path, elsets, sw, rcfg, gcfg, area_flags=flags)
    assert "area_to_mass_flags" in msg


@pytest.mark.parametrize("column, edit", [
    ("split", lambda v: ["dev"] + v[1:]),                       # a label changed
    ("bstar_per_earth_radii", lambda v: v[:7] + [2 * v[7]]),    # B* doubled in chunk 2
])
def test_resume_refuses_changed_windows(tmp_path, elsets, sw, rcfg, gcfg, column, edit):
    w = _windows(elsets, gcfg)
    w2 = _set(w, column, edit(w.column(column).to_pylist()))
    assert G._ids_digest(w2) == G._ids_digest(w)  # same identities: only content changed
    msg = _resume_changed(tmp_path, elsets, sw, rcfg, gcfg, windows=w2)
    assert "windows_table_sha256" in msg


def test_resume_refuses_another_space_weather_source(tmp_path, elsets, sw, rcfg, gcfg):
    msg = _resume_changed(tmp_path, elsets, sw, rcfg, gcfg,
                          plan_extra={"space_weather_source_sha256": "b" * 64})
    assert "space_weather_source_sha256" in msg


def test_resume_refuses_changed_code(tmp_path, elsets, sw, rcfg, gcfg, monkeypatch):
    real = G.code_provenance()

    def edit_code():
        monkeypatch.setattr(G, "code_provenance",
                            lambda repo=None: {**real, "dirty": True, "worktree_sha256": "c" * 64})

    assert "'code'" in _resume_changed(tmp_path, elsets, sw, rcfg, gcfg, before_resume=edit_code)


def test_markers_of_another_plan_are_refused(tmp_path, elsets, sw, rcfg, gcfg):
    """Replacing the plan file doesn't let a resume adopt another run's chunks."""
    w, dt, _, _ = _run(tmp_path, elsets, sw, rcfg, gcfg)
    out = tmp_path / "run"
    (out / "run_plan.json").unlink()
    (out / "chunk_00002.done.json").unlink()
    w2 = _set(w, "bstar_per_earth_radii",
              [2 * x for x in w.column("bstar_per_earth_radii").to_pylist()])
    with pytest.raises(ValueError, match="another run plan"):
        _run(tmp_path, elsets, sw, rcfg, gcfg, windows=w2, dt=dt)
    assert not (out / "run_plan.json").exists()
    # the unchanged inputs still resume (the plan file is rewritten identically)
    _, _, runner, man = _run(tmp_path, elsets, sw, rcfg, gcfg, windows=w, dt=dt,
                             runner=FakeTruth(w, dt))
    assert man["chunks_written_this_call"] == [2]


def test_table_digest_sees_every_column_not_chunking(elsets, gcfg):
    w = _windows(elsets, gcfg)
    d = G.table_sha256(w)
    assert G.table_sha256(pa.concat_tables([w.slice(0, 3), w.slice(3)])) == d
    assert G.table_sha256(w.slice(0, 7)) != d
    mm = w.column("mean_motion_dot").to_pylist()
    assert G.table_sha256(_set(w, "mean_motion_dot", [None] + mm[1:])) != d


def test_code_provenance_counts_untracked_files_and_digests_changes(tmp_path):
    import subprocess

    def git(*a):
        subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c",
                        "user.email=t@example.invalid", *a], check=True, capture_output=True)

    git("init", "-q")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("x = 1\n")
    (tmp_path / "notes.txt").write_text("outside the code dirs\n")
    git("add", "src/a.py")
    git("commit", "-q", "-m", "init")
    p0 = G.code_provenance(tmp_path)
    assert p0["dirty"] is False and p0["untracked_files"] == 0 and p0["worktree_sha256"] is None
    (tmp_path / "src" / "b.py").write_text("y = 2\n")
    p1 = G.code_provenance(tmp_path)
    assert p1["untracked_files"] == 1 and p1["untracked_paths"] == ["src/b.py"]
    assert p1["dirty"] is False and p1["worktree_sha256"] is not None
    (tmp_path / "src" / "b.py").write_text("y = 3\n")
    assert G.code_provenance(tmp_path)["worktree_sha256"] != p1["worktree_sha256"]
    (tmp_path / "src" / "a.py").write_text("x = 2\n")
    p2 = G.code_provenance(tmp_path)
    assert p2["dirty"] is True and p2["commit"] == p0["commit"]


# ----------------------------------------------------------------- what the plan can't miss
# Each case a review found accepted on resume, or unchecked at the start, is a refusal.


def _git(repo, *a):
    import subprocess

    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c",
                           "user.email=t@example.invalid", *a], check=True,
                          capture_output=True, text=True).stdout


def _tiny_repo(path):
    """A clean git repo with one tracked file under src/."""
    path.mkdir(parents=True, exist_ok=True)
    _git(path, "init", "-q")
    (path / "src").mkdir()
    (path / "src" / "a.py").write_text("x = 1\n")
    _git(path, "add", "src/a.py")
    _git(path, "commit", "-q", "-m", "init")
    return path


def test_code_provenance_refuses_when_git_gives_no_answer(tmp_path, monkeypatch):
    # a tree without .git (an export): no repository above it either
    tree = tmp_path / "export"
    (tree / "src").mkdir(parents=True)
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    with pytest.raises(G.ProvenanceError, match="failed"):
        G.code_provenance(tree)
    # GIT_DIR pointing nowhere, on the real checkout
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "nowhere"))
    with pytest.raises(G.ProvenanceError, match="can't be pinned"):
        G.code_provenance()


def test_code_provenance_refuses_flagged_files(tmp_path):
    repo = _tiny_repo(tmp_path / "r")
    assert G.code_provenance(repo)["commit"]
    _git(repo, "update-index", "--skip-worktree", "src/a.py")
    with pytest.raises(G.ProvenanceError, match="skip-worktree"):
        G.code_provenance(repo)
    _git(repo, "update-index", "--no-skip-worktree", "src/a.py")
    _git(repo, "update-index", "--assume-unchanged", "src/a.py")
    with pytest.raises(G.ProvenanceError, match="assume-unchanged"):
        G.code_provenance(repo)
    _git(repo, "update-index", "--no-assume-unchanged", "src/a.py")
    assert G.code_provenance(repo)["dirty"] is False


def test_run_refuses_when_git_gives_no_answer(tmp_path, elsets, sw, rcfg, gcfg, monkeypatch):
    """Git failing on the first call: refused before the run directory exists."""
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "nowhere"))
    with pytest.raises(G.ProvenanceError):
        _run(tmp_path, elsets, sw, rcfg, gcfg)
    assert not (tmp_path / "run").exists()


def test_resume_refuses_when_git_gives_no_answer(tmp_path, elsets, sw, rcfg, gcfg, monkeypatch):
    """The review's case: a source edit while git answers on neither call was accepted.

    Now the first call already refuses (above); here git fails only on the resume.
    """
    msg = _resume_changed_raising(
        tmp_path, elsets, sw, rcfg, gcfg, G.ProvenanceError,
        before_resume=lambda: monkeypatch.setenv("GIT_DIR", str(tmp_path / "nowhere")))
    assert "can't be pinned" in msg


def _resume_changed_raising(tmp_path, elsets, sw, rcfg, gcfg, exc_type, before_resume,
                            **changes):
    """Like :func:`_resume_changed`, for a refusal of another exception type."""
    w, dt, _, _ = _run(tmp_path, elsets, sw, rcfg, gcfg)
    (tmp_path / "run" / "chunk_00002.done.json").unlink()
    before_resume()
    with pytest.raises(exc_type) as exc:
        _run(tmp_path, elsets, sw, rcfg, gcfg, windows=w, dt=dt, **changes)
    assert not (tmp_path / "run" / "chunk_00002.done.json").exists()
    return str(exc.value)


@pytest.mark.parametrize("hide", ["skip-worktree", "no-git"])
def test_resume_refuses_a_hidden_or_unpinnable_code_change(tmp_path, elsets, sw, rcfg, gcfg,
                                                           monkeypatch, hide):
    """A run pinned on a small repo; then an edit git is told to ignore, or `.git` removed."""
    import functools
    import shutil

    repo = _tiny_repo(tmp_path / "code")
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    monkeypatch.setattr(G, "code_provenance", functools.partial(G.code_provenance, repo))

    def change():
        if hide == "skip-worktree":
            _git(repo, "update-index", "--skip-worktree", "src/a.py")
        else:
            shutil.rmtree(repo / ".git")
        (repo / "src" / "a.py").write_text("x = 2\n")

    msg = _resume_changed_raising(tmp_path, elsets, sw, rcfg, gcfg, G.ProvenanceError,
                                  before_resume=change)
    assert ("skip-worktree" in msg) if hide == "skip-worktree" else ("failed" in msg)


def test_environment_provenance_pins_versions_and_the_eop_table():
    env = G.environment_provenance()
    assert set(env["packages"]) == set(G.ENVIRONMENT_PACKAGES)
    assert env["packages"]["numpy"] == np.__version__
    assert env["packages"]["pyarrow"] == pa.__version__
    assert env["python"]["version"].count(".") == 2
    assert set(env["orekit_stack"]) == {"orekit-jpype", "jpype1", "jdk4py", "orekitdata"}
    assert env["eop"] == F.eop_provenance()
    json.dumps(env)  # plan-ready


def test_run_plan_pins_the_environment_and_space_weather(tmp_path, elsets, sw, rcfg, gcfg):
    _, _, _, man = _run(tmp_path, elsets, sw, rcfg, gcfg)
    assert man["plan"]["environment"] == G.environment_provenance()
    assert man["plan"]["space_weather_parsed_sha256"] == G.space_weather_sha256(sw)
    assert man["plan"]["code"]["commit"]


@pytest.mark.parametrize("what", ["orekit_stack", "package"])
def test_resume_refuses_another_environment(tmp_path, elsets, sw, rcfg, gcfg, monkeypatch, what):
    from importlib import metadata

    from orbit_correction import truth_prop as T

    def change():
        if what == "orekit_stack":  # the review's simulation: other Orekit stack versions
            monkeypatch.setattr(T, "orekit_provenance", lambda: {
                "orekit-jpype": "99.0", "jpype1": "9", "jdk4py": "9",
                "orekitdata": "0+untagged.107.g2d6edc9"})
        else:  # another numpy than the plan recorded
            real = metadata.version
            monkeypatch.setattr(metadata, "version",
                                lambda n: "0.0.1" if n == "numpy" else real(n))

    assert "'environment'" in _resume_changed(tmp_path, elsets, sw, rcfg, gcfg,
                                              before_resume=change)


def test_space_weather_digest_sees_one_value(sw):
    d = G.space_weather_sha256(sw)
    assert G.space_weather_sha256(parse_spaceweather(
        FIXTURES / "sw_celestrak_2024_extract.txt")) == d
    name = "f107_obs"
    vals = sw.scalars[name].copy()
    vals[100] += 0.1
    sw2 = dataclasses.replace(sw, scalars={**sw.scalars, name: vals})
    assert G.space_weather_sha256(sw2) != d
    ap = sw.ap.copy()
    ap[5, 3] += 1
    assert G.space_weather_sha256(dataclasses.replace(sw, ap=ap)) != d


def test_resume_refuses_other_space_weather_values(tmp_path, elsets, sw, rcfg, gcfg):
    """The review's library-level case: same plan_extra, changed parsed values."""
    vals = sw.scalars["f107_obs"].copy()
    vals[np.isfinite(vals)] += 1.0
    sw2 = dataclasses.replace(sw, scalars={**sw.scalars, "f107_obs": vals})
    w, dt, _, _ = _run(tmp_path, elsets, sw, rcfg, gcfg)
    (tmp_path / "run" / "chunk_00002.done.json").unlink()
    with pytest.raises(ValueError, match="space_weather_parsed_sha256"):
        _run(tmp_path, elsets, sw2, rcfg, gcfg, windows=w, dt=dt)
    assert not (tmp_path / "run" / "chunk_00002.done.json").exists()


def test_check_same_checkout(tmp_path):
    G.check_same_checkout(REPO)
    G.check_same_checkout(G.REPO / "scripts" / "..")
    with pytest.raises(G.ProvenanceError, match="imported from"):
        G.check_same_checkout(tmp_path)


def test_script_from_another_checkout_is_refused(tmp_path):
    """The review's case: the script from one checkout, the package from another."""
    import shutil
    import subprocess
    import sys

    other = tmp_path / "other_checkout"
    (other / "scripts").mkdir(parents=True)
    shutil.copy(REPO / "scripts" / "generate_residuals.py", other / "scripts")
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, str(other / "scripts" / "generate_residuals.py"),
                        "--windows", str(tmp_path / "w.parquet"), "--space-weather",
                        str(FIXTURES / "sw_celestrak_2024_extract.txt"), "--out-root",
                        str(out), "--run-id", "x"], capture_output=True, text=True)
    assert r.returncode != 0
    assert "ProvenanceError" in r.stderr and "imported from" in r.stderr
    assert not out.exists()


SPLITS_TOML = REPO / "config" / "splits.toml"
LAST_OBS, HISTORY_END = "2026-11-22", "2026-01-01T00:00:00"


def _labeled_windows(elsets):
    """15 windows on the fixture's five train-role objects, labeled by the split code.

    Epochs between the 2024 block's embargo end (2024-08-11) and the cutoff embargo
    (2024-11-21), inside the fixture's observed space weather.
    """
    from orbit_correction import splits

    rows = []
    for e in ("2024-08-20T00:00:00", "2024-09-10T00:00:00", "2024-10-01T00:00:00"):
        for n in (44714, 19548, 44753, 902, 44058):
            rows.append(_one(elsets, n, e).to_pylist()[0])
    t = pa.Table.from_pylist(rows, schema=elsets.schema)
    t, _, _ = G.label_pool(t, splits.load_split_config(SPLITS_TOML), LAST_OBS, HISTORY_END)
    assert set(t.column("split").to_pylist()) == {"train"}
    t = t.append_column("window_index", pa.array(np.arange(t.num_rows), type=pa.int64()))
    t = t.append_column("object_type", pa.array(["PAY", "DEB", "R/B"] * 5))
    return t.append_column("start_round", pa.array([1] * t.num_rows, type=pa.int64()))


def test_check_window_labels_relabels_with_the_current_code(elsets, monkeypatch):
    from orbit_correction import splits

    cfg = splits.load_split_config(SPLITS_TOML)
    w = _labeled_windows(elsets)
    assert G.check_window_labels(w, cfg, LAST_OBS, HISTORY_END)["n_differ"] == 0
    # a stored label that is wrong
    bad = _set(w, "split", ["dev"] + w.column("split").to_pylist()[1:])
    with pytest.raises(ValueError, match="1 of 15 windows"):
        G.check_window_labels(bad, cfg, LAST_OBS, HISTORY_END)
    # the review's case: the split code changes, the config doesn't
    real = splits.assign_split_labels

    def changed_rule(*a, **k):
        out = real(*a, **k)
        out[3] = "excluded"
        return out

    monkeypatch.setattr(splits, "assign_split_labels", changed_rule)
    with pytest.raises(ValueError, match="current split code"):
        G.check_window_labels(w, cfg, LAST_OBS, HISTORY_END)


def _script_inputs(tmp_path, windows):
    """windows.parquet, its manifest and a pool manifest the script accepts."""
    d = tmp_path / "windows"
    d.mkdir(parents=True, exist_ok=True)
    wpath = d / "windows.parquet"
    pq.write_table(windows, wpath)
    pool_man = tmp_path / "pool_manifest.json"
    pool_man.write_text(json.dumps({
        "configs_sha256": {
            "catalog_filters.toml": G.file_sha256(REPO / "config" / "catalog_filters.toml"),
            "splits.toml": G.file_sha256(SPLITS_TOML)},
        "split": {"last_fully_observed_date_utc": LAST_OBS, "history_end_utc": HISTORY_END},
    }))
    (d / "windows_manifest.json").write_text(json.dumps({
        "windows_sha256": G.file_sha256(wpath), "seed": 1,
        "pool_manifest_path": str(pool_man), "pool_manifest_sha256": G.file_sha256(pool_man)}))
    return wpath


@pytest.fixture
def script(monkeypatch):
    """scripts/generate_residuals.py with a stand-in truth pool (no JVM)."""
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location(
        "generate_residuals_under_test", REPO / "scripts" / "generate_residuals.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    state = {}

    class Pool:
        def __init__(self, tcfg, copy, workers):
            state["copy"] = copy

        def __enter__(self):
            return self

        def __exit__(self, *e):
            return False

        def run(self, jobs):
            return state["fake"](jobs)

        def restart(self):
            pass

    monkeypatch.setattr(G, "TruthWorkerPool", Pool)
    monkeypatch.setattr(sys, "argv", ["generate_residuals.py"])
    return mod, state


def test_script_runs_resumes_and_refuses_relabeled_windows(tmp_path, elsets, rcfg, script):
    mod, state = script
    w = _labeled_windows(elsets)
    wpath = _script_inputs(tmp_path / "ok", w)
    state["fake"] = FakeTruth(w, R.horizon_grid(rcfg))
    argv = ["--windows", str(wpath), "--space-weather",
            str(FIXTURES / "sw_celestrak_2024_extract.txt"), "--out-root", str(tmp_path / "runs"),
            "--run-id", "ok", "--chunk-windows", "5", "--workers", "1"]
    assert mod.main(argv) == 0
    run = tmp_path / "runs" / "ok"
    man = json.loads((run / "run_manifest.json").read_text())
    assert man["n_windows"] == 15 and man["n_chunks"] == 3
    assert man["label_check"]["n_differ"] == 0 and man["label_check"]["n_windows"] == 15
    plan = man["plan"]
    assert plan["code"]["commit"] and plan["environment"] == G.environment_provenance()
    assert plan["space_weather_parsed_sha256"] == G.space_weather_sha256(
        parse_spaceweather(FIXTURES / "sw_celestrak_2024_extract.txt"))
    calls = state["fake"].calls
    assert mod.main(argv) == 0  # a clean resume: nothing new
    assert state["fake"].calls == calls
    # one wrong stored label: refused before the run directory is made
    bad = _set(w, "split", w.column("split").to_pylist()[:-1] + ["dev"])
    bpath = _script_inputs(tmp_path / "bad", bad)
    with pytest.raises(ValueError, match="current split code"):
        mod.main([*argv[:1], str(bpath), *argv[2:5], str(tmp_path / "runs_bad"), "--run-id",
                  "bad"])
    assert not (tmp_path / "runs_bad").exists()


def test_below_floor_start_makes_no_truth_job(tmp_path, elsets, sw, rcfg, gcfg):
    w = _windows(elsets, gcfg)
    i = w.column_names.index("mean_motion_rev_per_day")
    mm = w.column("mean_motion_rev_per_day").to_pylist()
    mm[4] = 16.6
    w = w.set_column(i, "mean_motion_rev_per_day", pa.array(mm))
    _, _, runner, man = _run(tmp_path, elsets, sw, rcfg, gcfg, windows=w)
    assert runner.jobs == 7 and man["status"]["start_below_floor"] == 1
    rec = [r for r in G.read_logs(tmp_path / "run") if r["window_index"] == 4][0]
    assert rec["truth_status"] == "not_run" and rec["truth_wall_s"] is None


def test_missing_fit_samples_make_no_truth_job(tmp_path, elsets, sw, rcfg, gcfg):
    """Start above 120 km, but the 0.25 days before it dip below: no job, no other start."""
    w = _windows(elsets, gcfg)
    rows = w.to_pylist()
    # eccentric orbit, epoch at apogee (about 750 km), perigee about 70 km
    rows[3].update(eccentricity=0.05, mean_anomaly_deg=180.0, mean_motion_rev_per_day=15.5)
    from orbit_correction import truth_prop as T

    fit = T.fit_samples_from_elsets(pa.Table.from_pylist(rows[3:4], schema=w.schema),
                                    T.load_truth_config())[0]
    assert not fit.status.ok
    w = pa.Table.from_pylist(rows, schema=w.schema)
    one = w.slice(3, 1)
    assert C.sgp4_epoch_states(one)[0].trajectory is not None
    _, _, runner, man = _run(tmp_path, elsets, sw, rcfg, gcfg, windows=w)
    assert runner.jobs == 7 and man["status"]["fit_samples_unavailable"] == 1
    rec = [r for r in G.read_logs(tmp_path / "run") if r["window_index"] == 3][0]
    assert rec["truth_status"] == "not_run" and rec["status"] == "fit_samples_unavailable"


def test_epoch_state_rule_passes_no_fit_samples(tmp_path, elsets, sw, rcfg, gcfg, tcfg):
    w = _windows(elsets, gcfg)
    dt = R.horizon_grid(rcfg)
    dt = dt[dt <= DAY]
    seen = []

    def runner(jobs):
        seen.extend(j.fit_samples for j in jobs)
        fake = FakeTruth(w, dt)
        out = []
        for j in jobs:
            row = fake.rows[(j.initial.norad_id, float(j.initial.t_tt_s[0]))]
            el = pa.Table.from_pylist([{c: row[c] for c in C.REQUIRED_COLUMNS}],
                                      schema=fake.schema)
            sg = C.propagate_sgp4_from_epoch(el, dt)[0]
            out.append(_truth_with(sg, np.zeros((dt.size, 3))))
        return out

    # an epoch-state rule has no SGP4 samples to calibrate from: it names the B* rule
    old_rule = dataclasses.replace(tcfg, start_rule="preserve_sgp4_mean_motion",
                                   area_to_mass_rule="bstar")
    _, _, _, man = _run(tmp_path, elsets, sw, rcfg, gcfg, runner=runner, truth_cfg=old_rule)
    assert seen and all(f is None for f in seen) and man["status"] == {"ok": 8}


def test_run_flags_large_area_to_mass_and_counts_the_flags(tmp_path, elsets, sw, rcfg, gcfg):
    """A/m from the truth result reaches the log and the flags; the manifest counts them."""
    from orbit_correction import truth_prop as T

    w = _windows(elsets, gcfg)  # object types PAY, R/B, DEB, PAY, ...
    dt = R.horizon_grid(rcfg)
    dt = dt[dt <= DAY]
    a2m = [0.05, 0.2, 0.5, 1.5, 0.01, 0.01, 0.01, 0.01]  # by window index
    fake = FakeTruth(w, dt)
    index = {(r["norad_id"], r["epoch_tt_s"]): r["window_index"] for r in w.to_pylist()}
    tcfg = T.load_truth_config()

    def runner(jobs):
        out = []
        for j, res in zip(jobs, fake(jobs), strict=True):
            i = index[(j.initial.norad_id, float(j.initial.t_tt_s[0]))]
            cal = T.AreaToMassCalibration(
                rule=tcfg.area_to_mass_rule, area_to_mass_bstar_m2_per_kg=a2m[i] / 10.0,
                area_to_mass_m2_per_kg=a2m[i], factor=10.0, span_s=5400.0, n_samples=91,
                sgp4_side=1.0, truth_side=0.1, density_ratio=9.0, wall_s=0.0)
            out.append(dataclasses.replace(res, area_to_mass_m2_per_kg=a2m[i],
                                           area_to_mass_calibration=cal))
        return out

    _, _, _, man = _run(tmp_path, elsets, sw, rcfg, gcfg, runner=runner, windows=w)
    log = {r["window_index"]: r for r in G.read_logs(tmp_path / "run")}
    assert log[0]["flags"] == []                                       # PAY 0.05
    assert log[1]["flags"] == ["intact_area_to_mass_above_threshold"]  # R/B 0.2
    assert log[2]["flags"] == []                                       # DEB 0.5
    assert log[3]["flags"] == ["area_to_mass_above_threshold",         # PAY 1.5
                               "intact_area_to_mass_above_threshold"]
    assert man["status"] == {"ok": 8}  # flags never drop a window
    assert man["flags"] == {"area_to_mass_above_threshold": 1,
                            "intact_area_to_mass_above_threshold": 2}
    assert set(man["flags_by_object_type_band"]) == {
        f"area_to_mass_above_threshold|PAY|{log[3]['altitude_band']}",
        f"intact_area_to_mass_above_threshold|R/B|{log[1]['altitude_band']}",
        f"intact_area_to_mass_above_threshold|PAY|{log[3]['altitude_band']}"}
    assert log[3]["area_to_mass_m2_per_kg"] == 1.5 and log[3]["area_to_mass_factor"] == 10.0
    assert log[3]["area_to_mass_calibration"]["area_to_mass_bstar_m2_per_kg"] == 0.15


def test_run_refuses_windows_without_object_type(tmp_path, elsets, sw, rcfg, gcfg):
    w = _windows(elsets, gcfg).drop_columns(["object_type"])
    with pytest.raises(ValueError, match="object_type"):
        _run(tmp_path, elsets, sw, rcfg, gcfg, windows=w)
    assert not (tmp_path / "run").exists()


class CrashingRunner(FakeTruth):
    """Raises BrokenProcessPool on the first ``n_crash`` calls for chunk 1's windows."""

    def __init__(self, windows, dt, n_crash):
        super().__init__(windows, dt)
        self.n_crash = n_crash
        self.restarts = 0
        self.crash_epochs = {r["epoch_tt_s"] for r in windows.to_pylist()[3:6]}

    def restart(self):
        self.restarts += 1

    def __call__(self, jobs):
        from concurrent.futures.process import BrokenProcessPool

        if self.n_crash and float(jobs[0].initial.t_tt_s[0]) in self.crash_epochs:
            self.n_crash -= 1
            raise BrokenProcessPool("a worker died")
        return super().__call__(jobs)


def test_broken_pool_retries_the_chunk_and_counts_the_crash(tmp_path, elsets, sw, rcfg, gcfg):
    w = _windows(elsets, gcfg)
    dt = R.horizon_grid(rcfg)
    dt = dt[dt <= DAY]
    runner = CrashingRunner(w, dt, n_crash=1)
    _, _, _, man = _run(tmp_path, elsets, sw, rcfg, gcfg, runner=runner, restart=runner.restart)
    assert runner.restarts == 1 and man["worker_pool_crashes"] == 1
    assert man["worker_pool_crash_records"][0]["chunk"] == 1
    assert man["status"]["ok"] == 8 and len(G.read_logs(tmp_path / "run")) == 8
    # a chunk that keeps breaking stops the run after three attempts, all counted
    stuck = CrashingRunner(w, dt, n_crash=10)
    with pytest.raises(RuntimeError, match="3 attempts"):
        _run(tmp_path / "b", elsets, sw, rcfg, gcfg, runner=stuck, restart=stuck.restart)
    crashes = (tmp_path / "b" / "run" / "crashes.jsonl").read_text().splitlines()
    assert len(crashes) == 3 and stuck.restarts == 2


# ----------------------------------------------------------------- real truth (datagen)


@pytest.fixture(scope="module")
def sw_copy(tmp_path_factory):
    from orbit_correction import truth_prop as T

    d = tmp_path_factory.mktemp("sw")
    return T.write_space_weather_copy(
        FIXTURES / "sw_celestrak_2024_extract.txt", d / "sw_orekit_2024-02-01_2024-11-15.txt",
        F.utc_to_tt_seconds("2024-02-01T00:00:00"), F.utc_to_tt_seconds("2024-11-15T00:00:00"))


@pytest.mark.datagen
@pytest.mark.skipif(not HAVE_OREKIT, reason="needs `uv sync --group datagen` (Orekit)")
def test_window_past_the_single_state_limit_is_kept_unwrapped(elsets, sw, rcfg, sw_copy):
    """The independent review's case: 350 km perigee, B* 0.01, 2024-06-15, real truth.

    Under the single-state limit (before 2026-11-25) this window was ``rtn_domain``:
    |du| passes pi/2 at about 6.7 days. With du unwrapped along the window it is kept,
    its targets go past a quarter orbit, and they invert to the truth positions.
    """
    from orbit_correction import truth_prop as T

    MU72, RE72 = 398600.8, 6378.135
    e, hp = 0.0003, 350.0
    a = (RE72 + hp) / (1 - e)
    n = math.sqrt(MU72 / a**3) * DAY / (2 * math.pi)
    el = _one(elsets, 44714, eccentricity=e, bstar_per_earth_radii=0.01,
              mean_motion_rev_per_day=n, perigee_alt_km=hp)
    grid = R.horizon_grid(rcfg)
    sg = C.propagate_sgp4_from_epoch(el, grid)[0]
    start = C.sgp4_epoch_states(el)[0].trajectory
    # the B* rule, named: under the calibrated rule this high-drag case (B* 0.01 at
    # 300 km) re-enters within the day, and the test is about the along-track angle
    tcfg = dataclasses.replace(T.load_truth_config(), area_to_mass_rule="bstar")
    fit = T.fit_samples_from_elsets(el, tcfg)[0].trajectory
    tr = T.propagate_truth(start, 0.01, el["epoch_tt_s"][0].as_py() + grid, tcfg, sw_copy,
                           fit_samples=fit)
    assert sg.status.ok and tr.status == "ok"
    res = G.window_result(el.to_pylist()[0], sg, tr, sw, "train", grid, rcfg)
    assert res.status == "ok" and res.altitude_band == "250-400"
    cheap = sg.trajectory
    rc = np.linalg.norm(cheap.r_gcrf_km, axis=1)
    du = res.table.column("target_t_km").to_numpy() / rc
    assert np.abs(du).max() > math.pi / 2  # past the single-state limit
    assert np.abs(np.diff(du)).max() < 0.5  # far from a continuity break
    rtn = np.column_stack([res.table.column(c).to_numpy()
                           for c in ("target_r_km", "target_t_km", "target_n_km")])
    back = R.states_from_rtn(cheap.r_gcrf_km, cheap.v_gcrf_km_s, rtn)
    assert np.max(np.linalg.norm(back - tr.trajectory.r_gcrf_km, axis=1)) < 1e-6
    with pytest.raises(R.RTNDomainError, match="along-track"):
        R.rtn_from_states(cheap.r_gcrf_km, cheap.v_gcrf_km_s, tr.trajectory.r_gcrf_km)


@pytest.mark.datagen
@pytest.mark.skipif(not HAVE_OREKIT, reason="needs `uv sync --group datagen` (Orekit)")
def test_run_with_spawned_truth_workers(tmp_path, elsets, sw, rcfg, gcfg, sw_copy):
    """Three windows through the worker pool: rows, log, and the parent never starts a JVM."""
    from orbit_correction import truth_prop as T

    # windows with positive B* (IRAS's negative B* is one the catalog filters drop)
    w = _windows(elsets, gcfg).take([0, 2, 4])
    dt = R.horizon_grid(rcfg)
    dt = dt[dt <= DAY / 4]
    tcfg = T.load_truth_config()
    before = T.jvm_started()  # another test in this session may have started one
    with G.TruthWorkerPool(tcfg, sw_copy, n_workers=2) as pool:
        strata = G.window_strata(w, sw, rcfg, gcfg)
        settings = G.RunSettings(run_id="real", label="baseline", chunk_windows=2, n_workers=2)
        man = G.run_generation(w, tmp_path / "real", settings, dt_s=dt, residual_cfg=rcfg,
                               space_weather=sw, strata=strata, truth_runner=pool.run,
                               truth_cfg=tcfg, restart_runner=pool.restart)
    assert man["status"] == {"ok": 3} and man["n_rows"] == 3 * dt.size
    assert T.jvm_started() == before  # the workers' JVMs are theirs, not this process's
    log = G.read_logs(tmp_path / "real")
    # the default fitted start: every job fitted and converged
    assert all(r["truth_wall_s"] > 0 and r["fit_status"] == "converged" for r in log)
    assert man["fit_status"] == {"converged": 3} and man["worker_pool_crashes"] == 0
