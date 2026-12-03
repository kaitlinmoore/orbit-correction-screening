# Methodology

Skeleton. Sections fill in as components land; the planning package's locked decisions are
summarised here once the README results exist.

## Question

How much does a learned correction reduce SGP4's position error against a high-fidelity
numerical propagator, and do corrected predictions screen LEO conjunctions better than
uncorrected SGP4 and classical geometric filters? Truth is a model (a numerical propagator),
not tracked positions.

## Data

- Element sets: CelesTrak GP (development, tests); Space-Track's yearly bulk TLE files for
  training and test epochs (decided 2026-11-24, following Space-Track's guidance to use the
  bulk files for many objects or long date ranges): the 2015 to 2025 files, element sets
  kept by epoch from 2015-01-01 to 2026-01-01 (the files are grouped by publication date,
  not epoch); and Space-Track `gp_history` from 2004-01-01 to 2026-11-23 for the ten
  validation-case objects only (one download, 148,602 element sets). **The test period is
  2025 for now**: windows of any role must end within the downloaded history (before
  2026-01-01). 2026 will be added when Space-Track publishes its 2026 file, as a
  test-period extension only (training epochs end at the 2025-01-01 cutoff either way).
  Loading and filtering: `src/orbit_correction/catalog.py`; the bulk TLE reader and the
  download list: `src/orbit_correction/generation.py`.
- Space weather: CelesTrak `SW-All.txt`, read by `src/orbit_correction/spaceweather.py`.
- Filters and their values: `config/catalog_filters.toml` (approved 2026-11-23). LEO
  (perigee >= 250 km, apogee <= 2000 km), 0 < B* <= 0.01 /ER, SGP4 element sets only,
  payloads, rocket bodies and debris. Non-maneuvering: operational payloads (current SATCAT
  status) and payloads of maneuvering constellations by their current SATCAT name are
  dropped (decided 2026-11-24: the name rule reads SATCAT names, since bulk TLEs carry
  none and an element set's own name can predate the object's naming, and it applies to
  payloads only, so constellation debris such as Iridium 33's is kept), and so is any object whose
  element history shows a mean semimajor-axis rise, a drop larger than drag explains, or an
  inclination step. Each rule's rejections are reported by name.

## Model inputs

The headline model sees the SGP4 element set (mean elements, B*, mean-motion derivative), the
time since the start, and exactly four space-weather values known at the start (approved
2026-11-23): the last complete day's observed F10.7, the trailing 81-day mean of observed
F10.7, the last complete day's daily Ap, and the last completed 3-hour ap. A day counts as
known from 00:00 UTC the next day and a 3-hour ap value from the end of its interval, with no
extra lag; only observed rows are read. Space weather observed over the prediction horizon
(`obs_*` columns) is optional and used only for a labeled comparison of how much perfect
space-weather foresight would add.

The list is explicit in `types.HEADLINE_MODEL_INPUTS` (decided 2026-11-28): `dt_s`, the six
SGP4 mean elements, B*, the mean-motion derivative and the four as-of values. The absolute
epoch is not an input: `elset_epoch_tt_s` and `start_epoch_tt_s` stay in the data as time
columns, and `check_feature_columns` refuses them. With the calendar date a model could key
on the date, and so on the realized space weather that training targets on that date
encode, and test dates lie outside the training range. The design's "epoch" input is read
as time since the epoch.

## Conventions

- Frame GCRF, time TT seconds since J2000.0, km and km/s (`src/orbit_correction/types.py`).
- SGP4 TEME output converted with astropy (`src/orbit_correction/frames.py`); EOP pinned via
  `astropy-iers-data`.
- Residual targets: curvilinear RTN, cheap minus truth, in the frame of the SGP4 state
  (definition in `types.py`, code in `residuals.py`).
- SGP4 Julian dates count every UTC day as 86,400 s; `frames.satrec_epoch_to_tt_seconds`
  reads them that way (midnight plus seconds), so epochs on leap-second days are exact. The
  day is taken from the pair's two parts separately: their float sum rounds to the next
  midnight within about 20 microseconds of the end of a day.
- Geodetic altitudes (the 120 km floor) are WGS-84, matching the truth propagator's body
  shape, although SGP4 itself uses WGS-72 constants.

## Splits

By object and by time (`src/orbit_correction/splits.py`, `config/splits.toml`, approved
2026-11-23):

- Objects: a seeded hash per NORAD ID (seed 20261123) holds out 20% of objects; 15% of the
  rest form a development set. The ten validation-case objects are always held out. The
  draw is the first 8 bytes of SHA-256 of `"<seed>:heldout:<NORAD ID>"`, read as a
  big-endian unsigned integer and divided by 2^64; an object is held out when it is below
  0.20. Of the rest, an object is in the development set when a second draw, with `dev`
  in place of `heldout`, is below 0.15 (`splits.object_draw`).
- Time: training and development windows (start plus 7 days) end at least 41 days before
  2025-01-01T00:00:00 UTC (by 2024-11-21T00:00 UTC; decided 2026-11-28, was: by the cutoff);
  test rows start at or after it. A truth target on UTC day D depends on observed F10.7 of
  days D - 40 to D + 40: Orekit 13.1.9 uses the centred 81-day mean of the instant's own
  UTC day only (measured 2026-11-28 on the installed jar; the next day's row has zero
  weight, although earlier versions of this text and `config/splits.toml` say it is read
  too). A window ending by the embargo has its last instants on day C - 42 at the latest
  (C - 41 only if it ends exactly at midnight), so it reads flux up to day C - 2: one day
  of slack. Without the embargo the last training targets would depend on flux observed
  in the test period, the same values that drive the first test windows.
- Time blocks (decided 2026-11-28, before any first-batch residual existed): four quarters of
  the training period are held out in time for development evaluation, one per solar phase:
  2016-01-01 to 2016-04-01 (declining, 2015-2016), 2019-07-01 to 2019-10-01 (minimum,
  2018-2020), 2022-01-01 to 2022-04-01 (rise, 2021-2022) and 2024-04-01 to 2024-07-01
  (maximum, 2023-2024). The rule: the calendar quarter holding the phase's midpoint, moved to
  the next quarter if it overlaps a validation event's exclusion window (Q1 2024 holds the
  TIMED / Cosmos 2221 TCA). The midpoint is the phase's start plus half its length in days:
  2016-01-01T12:00, 2019-07-03T00:00, 2022-01-01T00:00 and 2024-01-01T12:00. (The comment in
  `config/splits.toml` gives the minimum's as 2019-07-02, in the same quarter. It is
  corrected at the next pool rebuild, since the pool pins that file's hash.) A quarter runs
  from its first instant, inclusive, to the next quarter's first instant, exclusive. So the
  rise phase's midpoint, exactly 2022-01-01T00:00, falls in Q1 2022. A development object's window lying wholly inside a block is
  labeled `dev_time`; a training object's window there is `excluded`. Around each block, a
  training or development window must end at least 41 days before the block starts and
  start at least 41 days after it ends, or it is `excluded`. Before a block starting at B,
  a window's targets read flux up to day B - 2 at the latest (one day of slack, as for the
  cutoff). After a block ending at E, a window's fitted truth starts 0.25 days before the
  window, on day E + 40 at the earliest, and reads back to day E, the first day after the
  block. 41 is the smallest whole number of days that works there. So no training target depends on F10.7 observed inside a block, and no
  `dev_time` window shares a date with a training window. The 3-4 February 2022 and
  10-11 May 2024 geomagnetic storms fall inside blocks, so training contains neither (nor the
  41 days around them); `dev_time` error covers both.
- Training and development windows overlapping [TCA - 7 d, TCA + 1 d] of a validation event
  are excluded.
- Windows of any split that end later than 41 days before the end of the last fully observed
  space-weather day are excluded: beyond that day the file holds only forecasts, and the truth
  propagator's centred 81-day F10.7 mean reaches 40 days ahead (`truth_data_end_margin_days`).

Row labels: `train` (fitted on), `dev` (development evaluation on unseen objects, at dates
training also covers), `dev_time` (development evaluation on unseen objects at dates no
training window comes near: the development stand-in for the test condition), `test`
(held-out evaluation, unexamined until a confirmatory run), `reserved_object`,
`reserved_time` and `excluded`.
`reserved_object` rows (held-out objects before the cutoff) and `reserved_time` rows
(training objects after the cutoff) enter neither training nor evaluation: each is held out
on only one axis, so training on them would leak held-out objects or epochs, and evaluating on
them would mix partly seen data into the held-out result.

Development error is reported for `dev` and `dev_time` separately. `dev` windows share every
date with training windows (in the fourth pool's first-batch sample all of them started on a
day with training windows, and 79% shared the 3-hour as-of slot), so a model that learned
each date's realized atmosphere from training targets would look better there than it can
in the test period. `dev_time` removes that.

**What `dev_time` doesn't reproduce of the test condition** (noted 2026-11-28). The blocks
lie inside the training period, so anything that drifts over the years (the catalog's
population, tracking and element-set practice, the solar cycle) is interpolated for
`dev_time` and extrapolated for test. And about 22% of the day-weights in the centred
81-day means behind `dev_time` targets fall on days outside the block, which training
targets also average; for a year of test it is about 3% (arithmetic on a 91-day block and
a 365-day test period). Expect `dev_time` error to read a little better than test error,
and say so wherever `dev_time` numbers are reported.

**What "unseen object" means.** Held-out objects are unseen by NORAD ID: no row of theirs is
trained on. They are mostly not unseen by family: most held-out objects share a launch or
breakup with training objects, on near-identical orbits at the same dates. Declared before
any held-out result (2026-11-28), held-out results are also reported for a stratum of
held-out objects with no training object from the same launch: a held-out object is in it
when no object with rows in the training set has the same launch designator (the
`YYYY-NNN` part of the SATCAT `OBJECT_ID`, so debris from a breakup shares its parent's
launch). The stratum is defined by this rule; its size is counted when the training set is
fixed.

## Cheap propagator (SGP4)

`src/orbit_correction/cheap_prop.py`, a wrapper of the `sgp4` package (Vallado's C++ SGP4/SDP4
through its Python bindings; the theory and the propagation code are the library's).

- Constants and mode: WGS-72 and operation mode `'i'`, the constants element sets are fitted
  with and the mode of Vallado et al. (2006)'s verification output. The wrapper reproduces
  that output (`tcppver.out`, 33 cases, 2e-7 km and km/s, the package's own tolerance) and the
  error codes of its seven failing cases.
- Initialisation: the element-set fields are converted to SGP4's units exactly as the
  library's TLE reader converts them and passed to `Satrec.sgp4init`, so an OMM element set
  and the same TLE give the same propagation.
- Time: SGP4's time since epoch is `(t_TT - epoch_TT) / 60` minutes, with the epoch converted
  from its UTC string by astropy, so elapsed time is physical across leap seconds. Output
  trajectories are on a TT grid: one shared absolute grid (screening) or offsets from each
  element set's epoch (data generation).
- Errors: a trajectory keeps the states before SGP4's first error flag (1-4 invalid or
  out-of-range elements, 6 decayed: radius under one Earth radius) and nothing after; each
  object carries a status. Truncated and empty propagations are counted, not dropped
  silently. SGP4's decay flag only fires at one Earth radius, so states just before it can be
  far below any physical altitude; the wrapper therefore also truncates before the first
  state below a 120 km geodetic altitude, the truth propagator's re-entry altitude (status
  code -1, `altitude_floor`). Both tests are made at the requested times only, so where a
  trajectory is cut depends on the sampling grid; the status's `first_error_t_tt_s` is the
  first sampled time that failed, not a re-entry time.
- Frames: TEME -> GCRF with the exact astropy chain or an interpolated rotation
  (`frames.teme_to_gcrf_fast`, the default in the wrapper): exact rotations at nodes every
  6 h in TT, degree-5 Lagrange interpolation. Against the exact path over 7 days at 60 s it
  agrees to under a micrometre and a micrometre per second.
- Truth initial state: the SGP4 state at the element-set epoch, rotated to GCRF exactly
  (`sgp4_epoch_states`). Treating that SGP4 state as an osculating state is the project's
  deliberate conversion from mean elements.

## Truth propagation

Truth is a numerical model, not tracked positions (`src/orbit_correction/truth_prop.py`,
configuration in `config/truth.toml`). The settings below define it; they were decided on
2026-11-23 (decision 1 plus the truth-definition decisions after review).

- **Library behaviour:** Orekit 13.1.9 (through orekit-jpype) does the integration (DOP853),
  gravity (Holmes-Featherstone with EIGEN-6S from the pinned orekit-data bundle), the
  NRLMSISE-00 atmosphere and drag force, Earth orientation (IERS 2010, bundle EOP), the Sun
  (DE-440), the ephemeris output and the altitude event.
- **Project code:** the configuration and its checks; the B* to area-to-mass relation
  (A/m = 2 B* / (Cd rho0), Cd 2.2, rho0 = 0.15696615 kg/(m^2 ER)) and its calibration at the
  epoch (below); the start rule; the
  GCRF/TT/km boundary; reading space weather only from the copy `truth_prop.write_space_weather_copy`
  writes, and refusing windows outside the range that copy was checked for or inside the
  data-end margin; the re-entry status and initial-altitude guard; the JVM rules and the
  spawned worker pool.
- **Force model:** central body plus EIGEN-6S zonal harmonics (order 0) to degree 36;
  NRLMSISE-00 drag with mean local solar time and the 3-hourly ap array (switch 9 = -1); a
  cannonball with Cd 2.2. No tesserals, Sun or Moon gravity, radiation pressure, tides or
  relativity; truth is "zonal plus drag" by design.
- **Zonal degree 36 is a chosen truncation**, part of the truth definition, not a converged
  value. Against a degree-90 reference the omitted zonals move a 7-day trajectory by up to
  about 70 m at 300 km, 18 m at 500 km, 8 m at 800 km and 1 m at 1,200 km
  (`scripts/zonal_convergence.py`; background, see the changelog). At the 180 s step that
  script's own convergence rule (each degree within the truth setting's integration error
  of the reference) gives degree 48-64 at 800-1,200 km and no degree at 300 and 500 km, so
  its "chosen degree" is None (rerun 2026-11-24). That is consistent with degree 36 being
  chosen, not converged.
- **NRLMSISE-00 conventions.** Mean local solar time (UT + longitude/15) is what pymsis and
  brahe compute, which makes the density cross-checks possible (pymsis to 1.1e-5). The
  reference notes name the input local apparent solar time and call equation-of-time
  departures of minor importance; along real orbits apparent and mean differ in density by up
  to 6.8% (800 km, November 2024). Switch 9 = -1 feeds the 3-hourly ap history; daily Ap
  (+1) differs by up to 7.8% along an orbit and about 20% at storm points, up to 11 km at
  300 km over 7 days. Switch 9 stays configurable for a labeled daily-Ap sensitivity
  subsample in residual generation.
- **Initial state and start rule:** the SGP4 state at the element-set epoch, rotated TEME to
  GCRF by `frames.teme_to_gcrf`, is the deliberate conversion from mean elements; the start
  rule says how truth starts from it. **Since 2026-11-25 the configured rule is the fitted
  start, `fit_to_sgp4_before_epoch`, with a 0.25-day span at 60 s** (decided by Kaitlin from
  the comparison below; changelog). It replaced `preserve_sgp4_mean_motion`, which is kept
  for comparison and is reached only by naming it: a config built without a rule gets the
  fitted one, a config file without a rule is refused, and a truth job without SGP4 fit
  samples is refused rather than started from the epoch state (`tests/test_truth_prop.py`).
  Physics tests, the settings scripts and the brahe cross-check, which start from one shared
  state, name the epoch-state rule explicitly.
- **Epoch-state rule (`preserve_sgp4_mean_motion`, the default 2026-11-23 to 2026-11-25).**
  The SGP4 epoch state, used as an osculating state, scaled by k = (mu_truth / mu_WGS72)^(1/3)
  in position and velocity. SGP4 states are consistent with the WGS-72 GM
  (398600.8 km^3/s^2) and truth integrates with EIGEN-6S's (398600.4415); without the
  scaling the GM difference alone makes truth lag SGP4 by about 1.15 km per day, an artefact
  a model would learn trivially and that tracked orbits wouldn't have. The scaled state
  keeps the two-body period (each under its own GM), eccentricity and plane, and sits about
  2 m from the SGP4 state, so **under this rule** residuals at t0 are about 2 m, not zero.
  On eight sample objects (300-1,200 km, June 2024 start; `scripts/truth_settings_check.py`)
  the scaling moves the 7-day SGP4-minus-truth along-track difference by about 8 km in every
  band. What remains at 7 days under this rule is 170-970 km at 300 km and 35-86 km at
  500 km, where drag dominates, and 3-15 km at 800 and 1,200 km. The fitted-start
  comparison below splits the last figure: most of it is the start (the phase artifact)
  plus the drag-model difference, and only a few hundred metres is SGP4's theory.
- **Fitted start (`fit_to_sgp4_before_epoch`, the configured rule since 2026-11-25).** An
  independent review found that a start at one SGP4 state ties the truth orbit's mean
  motion to where in its orbit the object is at the epoch: SGP4's short-periodic terms
  make that state's osculating period differ from the period SGP4 keeps, by an amount
  that depends on the phase. Truth then drifts along-track against SGP4 by a
  phase-dependent amount that tracked element sets, fitted over a span, would not show,
  and that a model would learn from its inputs. The fitted rule fits the six-number epoch
  state by unweighted least squares to SGP4's GCRF positions at 60 s spacing over
  [epoch - span, epoch] (`truth_prop.fit_start_to_sgp4`). Each Gauss-Newton pass
  propagates backwards from the epoch with the full truth force model and Orekit's state
  transition matrix; it stops when the correction is below 1 mm and 1 micrometre/s
  (typically 3 passes). **Only SGP4 states at or before the epoch enter the fit**, so no
  information from the prediction window shapes the start; the code refuses later
  samples and a test runs the whole path under a spy on SGP4. The GM rescale is not
  needed: the fit finds the state that matches SGP4 under the truth GM. A fit that does
  not converge is a truth status (`fit_failed`), never a fallback. Project code: the fit,
  its convergence rule and its record; Orekit's: the integration and the variational
  equations. Measured with `scripts/fitted_start_comparison.py` (2026-11-24; synthetic
  phases and moved epochs on real train/dev orbits, details in the changelog; the phase,
  strata and sample-object parts ran at a 1-day span, the span part at 0.125-2 days):
  - On the review's gravity-only cases (800 km, B* 1e-7, e 0.001 to 0.07) the epoch-state
    rule's 7-day T of up to 678 km becomes at most 0.32 km.
  - On 360 stratified windows with drag (five perigee bands, three eccentricities up to
    90% of the apogee limit, three solar bins, four phases), the spread of 7-day T across
    the four phases falls by a factor of 8 to 2,700 per stratum (medians). Above 800 km the
    fitted start leaves a 7-day T of about 1 km (800-1,200 km) and 0.3 km
    (1,200-2,000 km), the same in every solar bin.
  - **Gravity-only split at 800-1,200 km.** On the four truth sample objects there, the
    epoch-state rule leaves 3-15 km at 7 days. Run gravity-only on both sides (B* 0 in
    SGP4, no drag in truth), the fitted start leaves 0.18-0.28 km on all four, against
    3.5-13.3 km under the epoch-state rule: that is SGP4's gravity theory against the
    degree-36 zonals. With drag, the fitted start leaves 0.5 km on the one with low B*
    (the stratified windows: 0.69 km median at 800-1,200 km) and 4-11 km on the
    three whose B* is large for their altitude (6.7e-5 at 800 km, 7.7e-4 to 1.1e-3 at
    1,200 km), which is the drag-model difference. So the 3-15 km is
    mostly the start plus the drag-model difference, not SGP4's theory.
  - Below 600 km, where the drag models differ, the fit also absorbs part of that
    difference over the span into the start. The 7-day T of near-circular orbits at
    250-400 km grows by about 2.5% (0.125-day span), 4.6% (0.25 d) and 17% (1 d) against
    the epoch-state rule, and T at 1 h from about 0.09 km to 0.06, 0.14 and 1.3 km. Shorter
    spans absorb less; two revolutions already average the short-periodic terms.
  - **Residuals at t0 under the fitted rule** are the fitted state's offset from the SGP4
    epoch state, not the epoch-state rule's 2 m. At the configured 0.25-day span: median
    10 / 21 / 56 m in R / T / N, p95 71 / 137 / 1,006 m (60 span-test windows at solar
    maximum). At a 1-day span: median 31 / 45 / 21 m, p95 |T| about 1.2 km (360
    stratified windows). The largest offsets are at 250-400 km.
  - Truth compute per window, with the rules interleaved on 60 windows at one worker
    count, is 1.47 times the epoch-state rule's at a 0.25-day span and 2.69 times at
    1 day (2.57 times at 1 day over the 360 stratified windows).
  - Why 0.25 days: the phase spread is about 0.9 km (median) against 0.8 km at 1 day,
    with a quarter of the 1-day span's drag absorption at 250-400 km and just over half of
    its compute.
- **Integrator:** DOP853, 1 m position tolerance, 180 s maximum step. At this cap DOP853 runs
  at the step limit, so the step sets the integration error. Against a converged run (1 mm, 30 s) its
  7-day error on the eight sample objects is 0.8-7.3 m at 300 km, 0.12-0.18 m at 500 km,
  0.13-0.15 m at 800 km and 0.06 m at 1,200 km (at the earlier 300 s step: 92-195, 53, 17-22
  and 8 m), for 50,447 right-hand-side evaluations per object-week instead of 30,302. This is part
  of the truth definition and is reported as a limit.
- **Reproducibility:** the same job gives the same trajectory to about a millimetre, not bit
  for bit: Orekit's interpolated frame transforms depend on the first date a JVM requests, so
  job order within a worker can change a trajectory by ~1e-4 m over days. At 300 km with drag,
  runs at a 120 s maximum step and below stop converging at about 1-18 m over 7 days for a
  high-drag object (cause not identified); that is the reproducibility floor there.
- **Space weather:** Orekit's NRLMSISE-00 input is the previous day's observed F10.7, the
  centred 81-day observed mean for the day containing each instant, and the Ap history
  (Orekit source, `CssiSpaceWeatherData`). Windows therefore end at least 41 days before
  the end of the last fully observed space-weather day (see Splits). The rule is enforced
  twice: in the split labels and in `truth_prop`, which refuses to write a copy for, or
  propagate, a window ending inside the margin, whatever the labels say. Each copy records
  the dates it was checked for; a window outside them is refused, because outside them the
  copy holds forecasts or zero placeholders.
- **Time scale of NRLMSISE-00's time of day** (recorded 2026-12-02, no change): `truth_prop`
  builds Orekit's `NRLMSISE00` with the UT1 time scale in the argument Orekit's constructor
  names UTC, the scale in which a date becomes the model's day of year and seconds of day
  (and, with the mean local solar time, its local time). |UT1 - UTC| < 0.9 s, so the time
  of day the model sees differs from UTC's by under a second. A separately written
  calibration with its own atmosphere built with UTC gives the same factor to 2e-5 on the
  breakdown's 600 windows. The calibration and the truth run use the same atmosphere
  object, so they agree with each other.
- **Area-to-mass (since 2026-12-01): calibrated to SGP4's own decay over the last
  revolution** (`[truth.drag] area_to_mass_rule = "bstar_decay_match_rev"`,
  `[truth.drag.calibration] decay_span = "revolution"`). The A/m from B* is scaled by k,
  SGP4's mean semimajor-axis decay over the last revolution before the epoch (exactly one
  SGP4 mean-motion period ending at the epoch: the fitted start's 60 s samples within it,
  plus SGP4's state one period before the epoch, an extra evaluation the fit doesn't see)
  over truth's drag-induced decay over the same revolution at the
  B*-derived A/m: A/m = k * 2 B* / (Cd rho0). SGP4's decay is read from the `sgp4`
  library's mean semimajor axis (`Satrec.am`); truth's is Gauss's equation, the integral
  of 2 a^2 / mu (v . a_D) with NRLMSISE-00, the co-rotating atmosphere and the run's space
  weather, along SGP4's states (formula and checks under "Calibrated truth drag" below).
  Only SGP4 states and mean elements at or before the epoch enter; the fitted start and
  the forward run fly the calibrated A/m, and from there NRLMSISE-00 driven by the
  space-weather copy sets how drag changes. Reason for calibrating at all: with A/m from
  B* alone, truth reproduced 40-90 times less drag than SGP4 above 600 km (the breakdown
  below), so the target was mostly SGP4's own B* term and SGP4 with B* = 0 beat SGP4 in
  most windows; calibrated, truth's drag displacement is 0.96-1.02 of SGP4's in every band
  and what is left tracks the change in space weather during the window. Reason for this
  rule: B* is fitted through SGP4's own analytic theory, so the decay the element set is
  evidence for is SGP4's own mean decay. Rule A below matched SGP4's power-law density
  along SGP4's osculating states instead, which is not SGP4's decay rate for eccentric
  orbits (the factors differ by 0.91-1.09 at e >= 0.02 in the lowest band, within 1% for
  e < 0.001).
  - *Kept for comparison:* rule A, `config/truth_variants/drag_density_ratio.toml` (its
    parsed settings equal those of the rule-A runs of 2026-11-29, checked by
    `tests/test_breakdown.py`); the B* rule, `config/truth_variants/drag_bstar.toml`, the
    truth of every run before 2026-11-29 (the first batch `first_batch_v5`, the pilots,
    the breakdown); and the decay match over a fixed 0.25-day span,
    `drag_decay_match.toml`. A config file that names no rule loads as the B* rule, so
    saved configs keep their meaning; every config file in the repo names its rule
    (`tests/test_truth_prop.py`), and a file that sets a decay span under the B* rule
    (named, or by naming no rule) is refused rather than loaded with the span carried
    (since 2026-12-02; no saved config has a span setting). The calibration needs the
    fitted start; the settings
    scripts and physics tests that start from one state name the B* rule. The
    calibration refuses SGP4 samples that don't cover its span (a fit span shorter than a
    revolution, or a gap wider than one sample step).
  - *Recorded per window* in the generation log: the rule, whether a calibration was
    made (`area_to_mass_calibrated`), the A/m truth flew (`area_to_mass_m2_per_kg`), the
    factor (`area_to_mass_factor`) and the whole calibration record
    (`area_to_mass_calibration`: the B*-derived A/m, k, span, samples, the two sides of
    k, the plain density ratio), plus the SATCAT object type. A window dropped before the
    calibration (a start below the re-entry altitude) logs `area_to_mass_calibrated`
    false and no A/m, factor or A/m flags, rather than the B*-derived value under the
    rule's name.
  - *Space weather the calibration reads:* the factor is a truth-side quantity. It reads
    space weather exactly as truth does at the sampled instants before the epoch: the
    epoch day's centred 81-day F10.7 mean (40 days ahead, as all of truth does) and the
    3-hour ap slot containing each instant, which for the last samples is the slot
    containing the epoch and runs up to 3 hours past it. The model's as-of input is the
    last *completed* 3-hour slot, one earlier. k and the calibrated A/m are never model
    inputs; the residual rows don't carry them. Tested for every calibrated rule
    (`tests/test_truth_prop.py`, since 2026-12-02): k is the same to the bit when the
    copy's later days and the epoch day's later 3-hour slots (and its daily Kp sum and Ap)
    are altered, and changes when the ap of the slot containing the epoch is.
  - *Flags, not caps or drops* (`config/generation.toml [generation.flags]`): A/m above
    1 m^2/kg for any object (`area_to_mass_above_threshold`), and above 0.1 m^2/kg for
    payloads and rocket bodies (`intact_area_to_mass_above_threshold`). The run manifest
    counts them, overall and by flag, object type and altitude band. Results are reported
    with and without flagged windows. In the breakdown's sample 16 of 600 windows were
    above 1 m^2/kg (all debris, 11 at 1,200-2,000 km) and 4 payloads above 0.1 m^2/kg. The
    B* filter (0 < B* <= 0.01) stays an SGP4-side filter; under calibration it no longer
    bounds A/m (up to 4.2 m^2/kg in the sample, against 0.058 under the B* rule).
- **Area-to-mass, 2026-11-29 to 2026-12-01: rule A, the density ratio**
  (`bstar_density_ratio`, now `config/truth_variants/drag_density_ratio.toml`). The A/m
  from B* was scaled by k, the ratio of orbit-averaged drag power over the last revolution
  before the epoch under SGP4's density model (no atmospheric rotation) and under
  NRLMSISE-00 with the co-rotating atmosphere, both along SGP4's states with the run's
  space weather. It was chosen over the fixed-span decay match (the same target,
  k_A / k_B 0.99-1.01 median) as simpler and slightly closer at 1 day; no batch was
  generated under it.
- **Drag in the residual.** For an object whose A/m comes from B*, Cd has no effect: the
  drag acceleration depends on Cd A/m = 2 B* / rho0 whatever Cd is (Cd matters only when A/m
  is given directly); under the calibration, likewise, as k multiplies the same product.
  Under the B* rule truth drag is SGP4's own ballistic coefficient flown through
  NRLMSISE-00, so the drag part of the residual is largely the ratio of NRLMSISE-00 density
  to the density SGP4's theory assumes. That ratio depends on altitude and solar activity: it
  runs from about 1.6 (300 km, November 2024) to 0.01 (650 km and above, 2019), and a model
  would learn this function of altitude and F10.7 as much as anything about real drag. The
  calibration removes that ratio at the epoch; the drag part left is how NRLMSISE-00's
  response to altitude and space weather over the window departs from SGP4's static power
  law (a model-world difference, not one from real decay).
- **Re-entry:** a window in which the geodetic altitude falls below 120 km returns status
  `reentry` with the truth trajectory up to the crossing, so close approaches before
  re-entry stay usable. A start below 120 km returns `reentry` at once, without propagating.
  The matching floor for SGP4 belongs to the cheap propagator.
- **Checks** (`tests/test_truth_prop.py`): two-body energy and angular momentum over 7 days;
  J2 node, perigee and mean-anomaly rates against first-order theory over 12 days; zonal
  truncation (no tesseral terms; degree 4 equal to closed-form J2-J4 to 1e-13); the
  configured degree, order 0 and Earth-fixed frame on the built force model; drag work
  equal to the energy lost; circular decay under an exponential atmosphere against the
  analytic rate (6e-6); NRLMSISE-00 against pymsis (msis00) to 1.1e-5; Orekit's
  space-weather values against `spaceweather.observed`; Orekit's TEME to GCRF against
  `frames.teme_to_gcrf` (0.5-1.1 m); the epoch-state start rule's period in a two-body run; the
  integration error of the truth setting per case; the range and margin guards; the
  re-entry outputs; reproducibility to 1 mm across workers and job order. A library check
  compares Orekit's TLEPropagator with the sgp4 package (9 micrometres); the project doesn't
  use the former.
- **Independent check:** brahe 1.9.0 with a shared static zonal set (`scripts/crosscheck_brahe.py`).
  Without drag the two agree to millimetres at 7 days (tolerance 0.1 m). With drag they
  agree once both use the same NRLMSISE-00 conventions (daily Ap, mean solar time), within
  per-band tolerances of 10 m at 300 km, 1 m at 500 km and 0.1 m at 800 km and above.
  Rerun on all eight sample objects with the epoch-state start rule and the 180 s setting
  (2026-11-23): no drag at most 5.1 mm; drag with matched conventions at most 4.1 m at
  300 km, 0.058 m at 500 km, 4.8 mm at 800 km and 1.8 mm at 1,200 km. With the project's
  ap-array setting brahe differs by up to 11 km at 300 km, a convention difference.

## Residual dataset

`src/orbit_correction/residuals.py`, configuration in `config/residuals.toml` (bins and
horizon grid approved 2026-11-24 for the pilot). Contract: `RESIDUAL_SCHEMA` in `types.py`.

- **Window.** One element set, propagated from its epoch (the prediction start in v1) by
  SGP4 and by truth on the same TT instants, `epoch + dt_s`. The row builder refuses a
  trajectory whose times differ from those by any amount, so the two propagators are
  never compared at different instants.
- **Targets.** The curvilinear RTN residual, cheap minus truth, in the frame of the SGP4
  state (definition in `types.py`): R is the difference of radii, T the along-track angle
  times the SGP4 radius, N the out-of-plane angle times the SGP4 radius. Because T is an
  arc, a large along-track error does not leak into R: a 1,045 km along-track error at
  342 km altitude shows up as about 81 km of spurious radial error in rectilinear RTN and
  none here. At small separations the two agree to `s^2 / (2 r)`. The inverse rebuilds a
  position from the SGP4 state and (R, T, N); it is how a model's prediction becomes a
  corrected position in screening. Round trip on 20,000 random LEO states (e up to 0.3,
  along-track up to 2,000 km): 8e-12 km.
- **Domain.** At one instant the along-track angle is defined modulo a full turn, so the
  single-state conversion (`rtn_from_states`) refuses angles above pi/2 (about 10,500 km
  of along-track error in LEO) rather than wrap. That limit is reachable at the low,
  high-drag edge of the catalog with both propagators still `ok`: with real truth on
  synthetic element sets at 2024-06-15, 350 km perigee with B* = 0.01 /ER passes it at
  6.7 days (T = 11,600 km at 7 days), and on the first pilot it refused 51 of the 448
  windows in 250-400 km (11%), that band's largest errors. **Targets are therefore built
  per window with the angle unwrapped (decided 2026-11-25).** `rtn_from_window` follows
  the angle in time from the start, where it is near 0: the first horizon must be within
  pi/2, and each step between consecutive horizons (wrapped to (-pi, pi]) must be at most
  pi/2, otherwise the window is refused as a continuity break (`rtn_domain`). T can then
  exceed a quarter orbit. Within (-pi, pi] the targets are bit-identical to the
  single-state conversion. The conversion also refuses truth positions more than pi/4 out
  of the SGP4 orbit plane and SGP4 states with (near-)radial velocity (limits approved
  2026-11-24), both far from anything measured. The inverse accepts any along-track angle
  (cos and sin ignore whole turns) and one float64 step above the pi/4 limit, so every
  residual a forward conversion returns can be inverted. The single-state conversion keeps
  its pi/2 limit for states with no history.
- **Features.** The element set's mean elements, B* and mean-motion derivative; the four
  start-of-prediction space-weather values (see Model inputs). The `obs_*` columns, when
  computed, take each row's UTC day from OBSERVED rows only; a day without an observed row
  stays null.
- **Labels.** Altitude band from the element set's perigee altitude (edges 250, 400, 600,
  800, 1,200 and 2,000 km); solar-activity bin from the trailing 81-day observed F10.7
  mean known at the start (edges 90 and 150 sfu; a missing mean is labeled `unknown`).
  Both are constant over a window. Approved 2026-11-24 for the pilot.
- **Horizon grid.** Approved 2026-11-24 for the pilot: 100 log-spaced horizons from 60 s
  to 7 days plus 100 evenly spaced every 6,048 s, rounded to whole seconds: 199 rows per
  window, about 41 kB in memory and 7.7 kB as zstd Parquet. Dense early horizons follow
  the fast initial growth of the residual; the uniform part covers the screening window
  evenly. dt = 0 is left out.
- **Drop rule (120 km).** One 120 km geodetic floor for both propagators: truth stops and
  returns `reentry`; SGP4 is truncated before its first state below 120 km. SGP4's
  altitude is WGS-84 from the TEME position, which ignores polar motion at a cost of
  under 10 cm (at most (a - b) x the pole offset, 7 cm at the largest offsets in the EOP
  table); on sampled states it is within 5 cm of Orekit's. A window gives no rows if truth
  returned `reentry` or `error`, or SGP4 stopped early for any reason (its own error codes
  or the floor). Dropped windows keep their altitude band and solar bin and are counted by
  status (`count_windows`), so the drop rate by stratum is reported, never hidden. SGP4's
  floor is tested at the window's horizons only and truth's continuously, so on the
  199-horizon grid the rule leans on truth, and the time at which SGP4 was cut depends on
  the grid.

Measured on six fixture objects moved to 2024-06-15 (solar maximum), with truth under the
epoch-state start rule (before the fitted start became the default): the residual at 60 s
is 1.8-2.8 m (that rule's start offset), and the 7-day along-track residual runs from 9.7 km
(770 km altitude) to 963 km (355 km), with R and N within a few km. These are code checks,
not results: the six include four objects that are held out by role (TIMED, Iridium 33,
Cosmos 2004 and the ISS), on current element sets moved to 2024-06-15, with no test-role row
and no pre-event element set involved. The test fixtures hold the ten validation objects
and the ISS among 17 CelesTrak objects and are used only to check code; any diagnostic that
informs the model uses train-role objects.

## Residual generation

Code: `src/orbit_correction/generation.py`; scripts `build_candidate_ids.py`,
`extract_bulk_tle.py`, `build_pool.py`, `sample_windows.py`, `generate_residuals.py`,
`pilot_report.py`; settings in `config/generation.toml` (approved 2026-11-25; the
`dev_time` share 2026-11-28).

- **Download list.** A superset of the objects the filters can keep, from SATCAT alone:
  allowed object types and not an operational payload (both exact, the filter reads the
  same columns), not launched after the span, not decayed more than 30 days before it,
  SATCAT apogee at most 2,100 km (the LEO bound plus 100 km: apogee only falls under drag,
  so the one assumption is that no object raised its orbit after the span; the margin also
  covers SATCAT apogees 39 km below to 97 km above the loader's values), and the name rule
  (exact, since the filter reads the same SATCAT names). No perigee test: perigee falls
  under drag, so an object low now may have been above 250 km earlier. The validation-case
  objects are always added.
- **Bulk TLE reading.** TLE fields are read with the `sgp4` package's column layout and
  arithmetic, so each element set gives the same `Satrec` as the library's reader except
  for the epoch, which is converted to an ISO string rounded to the microsecond (the TLE
  resolves 0.864 ms). Bad pairs (checksum, layout) and stray lines are counted per file.
  File quirks: the 2015 file ends every line 1 with a backslash (removed and counted) and
  carries macOS `__MACOSX` members (skipped). Most of the 2015-2020 files' element sets are
  68-character lines with no checksum column (19.3 M of the 32.6 M kept from those files;
  none from 2021 on): they are read when they pass the library reader's column-separator
  checks and tagged `source = "spacetrack_bulk_tle_nochecksum"` (decided 2026-11-25),
  since they are not duplicates and sit on the same orbit histories as the checksummed
  sets. Pairs with a wrong checksum or layout are counted and left out. Each file's epoch
  coverage by day is recorded: every year is covered through 31 December (31 December
  2024 at 64% of that year's daily median, since the 2025 file holds 2025 epochs only).
- **Pool.** Element sets in the span, exact duplicates removed (same object, epoch and
  elements), reissues collapsed (decided 2026-11-25: an object's sets whose epochs are at
  most 60 s apart, consecutive gaps chained, become the one with the highest element-set
  number, ties to the set read last; groups, rows removed and ties are counted), SATCAT
  attached, the
  catalog filters applied with rows and objects removed reported per rule. The pool is
  built per group of NORAD IDs, which changes nothing because every rule is per object.
  The pool manifest records the hash of every extract file read (from the fifth pool on),
  checked against the extract manifest's output hashes where it records them.
- **Spike rule in the element-history rules (decided 2026-11-27).** Each history rule
  skips a single element set that departs from both of its neighbours by more than that
  rule's threshold, in opposite directions (out and back), and compares the neighbours
  with each other over the combined gap. The set stays in the pool, and each rule finds
  its own spikes. For the SMA-drop rule the falling leg must exceed the pair's drag
  allowance plus the floor and the rising leg the floor alone, since drag never raises
  the orbit (decided 2026-11-27, from the fourth pool on). Only isolated spikes are skipped: two bad sets in a row, or an
  oscillation, still trip the rule. A maneuver is a step that later sets keep; a set
  that comes straight back is a bad element set. The pool manifest gives each rule's
  trips and flagged objects with and without the spike rule.
- **Limits of the element-history rules.** Thresholds are fixed per pair, whatever the
  gap: over long gaps slow natural drift can trip the inclination rule, over short gaps
  fit noise can trip the SMA rules, and many flagged objects trip once, just past a
  threshold. A gap-aware threshold or a margin for near-threshold trips would keep more
  objects, at the cost of missing more small maneuvers; neither is applied. A maneuver
  undone at the very next element set looks like a spike and is missed, and a bad first
  or last set of a history still trips its rule.
- **Split.** Every pool element set is labeled as a window start with
  `splits.assign_split_labels`; the last fully observed space-weather day, the seed and
  the config hashes are recorded with it. Then one rule of the download (decided
  2026-11-25): a window of any role ending after the end of the downloaded history
  (2026-01-01 today) is labeled `excluded`, counted by its original label. Only counts per
  label are reported.
- **Window sampling (approved 2026-11-25).** Starts at element-set epochs, train and dev rows only.
  Per object, its eligible epochs are tried in a seeded random order and a start is kept
  if it is at least 7 days from the object's other starts, up to a cap. Across objects,
  round k takes every object's k-th start (objects in a seeded order), so every object
  has one start before any has two, and a smaller stage is the first part of a larger one.
  Uniform over element sets means better-tracked periods get more starts; coverage is
  reported by year, altitude band, solar bin, eccentricity bin and split. The start draw
  hashes `"<seed>:start:<NORAD ID>:<epoch>"` with the epoch written as numpy's `repr` of a
  float64, `np.float64(784067597.87968)` under numpy 2. Numpy 1.x writes the bare number,
  so the same code under numpy 1.x would draw a different sample without saying so. The
  key is kept, since changing it changes every sample; the lock pins numpy 2.5.5, and run
  plans pin the installed version. The daily-Ap draw writes the plain float.
- **dev_time stream (2026-11-28; share approved 2026-11-28).** `dev_time` windows are drawn as their
  own stream, to a fixed share of each stage (`dev_time_share = 0.10`): position i of a
  sample is a `dev_time` window when floor((i + 1) x share) > floor(i x share), so the first
  n windows hold floor(n x share) of them and a smaller stage is still the first part of a
  larger one. Each object keeps one start list over all its labels, so spacing and the cap
  hold across both streams; within each stream, rounds work as above. Without the quota a
  uniform draw would give few: `dev_time` starts are about 1% of eligible starts.
- **Runs.** Chunks of windows: SGP4, its epoch states and, under the fitted start, the SGP4
  samples over the 0.25 days before each epoch (`truth_prop.fit_samples_from_elsets`) in
  the parent process (no JVM), passed to each truth job; truth in spawned workers that
  keep their JVM for the whole run, rows from
  `build_window_rows`, one zstd Parquet file per chunk. A chunk is done when its marker,
  written last, names the same windows and both of its files still hash to what the
  marker recorded; a rerun skips done chunks and redoes the rest. One space-weather copy
  covers the run from the earliest epoch minus the fit span to the latest window end,
  checked by the existing range and 41-day margin guards (from each job's first fit
  sample). A worker that dies breaks the pool (`BrokenProcessPool`): nothing of that chunk
  has been written, the chunk is retried on a fresh pool up to three attempts, and every
  crash is recorded (`crashes.jsonl`, counted in the manifest).
- **Resume guard (2026-11-28).** A run's plan pins everything its rows depend on: the
  window table's whole content (labels and elements included), the horizon values, the
  residual and truth settings, the code (commit, uncommitted changes and untracked files
  under `src/`, `scripts/` and `config/`), the hashes of every config, the space-weather
  source and its Orekit copy, the windows file and its manifest, and the pool manifest. A
  resume that differs in any of them is refused, and every chunk marker records the plan's
  hash, so a replaced plan file can't adopt another run's chunks. Before anything runs, the
  windows file must be one its sampling manifest records, the pool manifest must hash to
  what the sampling manifest records, and the pool's filter and split configs must be the
  repo's current ones. The space-weather copy is written once; a rerun keeps an existing
  copy with the same bytes. Runs accept `train`, `dev` and `dev_time` windows only.
- **Further refusals (2026-11-28).** The plan also pins the software environment (Python,
  the versions of numpy, scipy, pyarrow, sgp4, astropy, astropy-iers-data, pyerfa and the
  Orekit stack, and the Earth-orientation table in use: `generation.environment_provenance`),
  and a hash of the parsed space-weather values, computed by `run_generation` itself, so a
  direct library call is covered too. A run is refused before anything is written when git
  gives no answer for the checkout (a failed call, no repository, no commit), when a
  tracked file carries git's skip-worktree or assume-unchanged flag (git would not see an
  edit to it), or when the script and the package it imports are in different checkouts.
  And every window is relabeled at run start with the current split code, the pool's last
  observed day and its history end. Any difference from the stored label is refused, so
  a rule change in the code with no config change can't pass.
- **Window fates.** Every sampled window gets one log record and one status: `ok`, the
  row builder's drops (`truth_error`, `truth_fit_failed` for a fitted start that did not
  converge, `sgp4_error`, `truth_reentry`, `sgp4_floor`), the conversion's refusal
  (`rtn_domain`), or one of three statuses for windows that get no truth job: no SGP4
  state at the epoch (`start_below_floor`, `start_sgp4_error`), or no usable SGP4 samples
  over the fit span (`fit_samples_unavailable`). A window without fit samples is never
  started some other way. The log also carries each fit's status, passes and misfit (a
  flag, `fit_rms_above_threshold`, for an RMS misfit above 1 km: kept, not dropped), and
  each kept window's largest along-track angle and angle step, and the first and last
  fit-sample offsets from the epoch (-21,600 s and 0 s under the fitted start). Counts by
  status, altitude band and solar bin go into the run manifest, with the code commit,
  config hashes, orekit-data commit, the space-weather copy's hash and range, the last
  observed day and the seed.
- **Daily-Ap sensitivity.** A run option sets NRLMSISE-00 switch 9 to +1 (daily Ap) for a
  subsample of the same windows and labels every output `dailyap`; `config/truth.toml`
  is not changed. The subsample is the 200 windows with the smallest seeded hash of
  their identity, (NORAD ID, start epoch) (decided 2026-11-27), so a window's draw does
  not depend on the rest of the sample; the two pilots' subsamples were drawn by
  position.

**Pilot run directories set aside (2026-11-28).** The residual rows of both pilots, with
their daily-Ap runs (`pilot_baseline`, `pilot_dailyap`, `pilot_v2`, `pilot_v2_dailyap`),
carry split labels from before the time blocks: under the current rule some of their
`train` windows are `excluded` (inside a block or its embargo) and some `dev` windows are
`dev_time`. They are moved, not deleted, to `data/derived/residuals/_superseded/` and are
never pooled with later runs. Their figures below stay as exploratory records of the
pipeline. How the training loader keeps such runs out is settled with the model step.

**Pilot (exploratory, 2026-11-25; train and dev rows only).**
- **Pool and split:**
  - 75.3 M element sets of the candidate objects in the span, 8.05 M exact duplicates removed; the filters keep 54.4 M sets of 17,565 objects.
  - The SMA-rise rule removes the most objects (1,594), often on a single rise of a few km between sets seconds apart.
  - Train has 32.8 M rows on 11,821 objects; dev 5.8 M rows on 2,099 objects.
- **Sample:** 5,000 windows, one each on 5,000 objects, from 2015 to 2024.
- **Window fates:**
  - 4,934 `ok`;
  - 51 `rtn_domain`, all in the 250-400 km band: 11% of that band's windows, its largest errors;
  - 10 `truth_reentry` and 5 `sgp4_floor`;
  - every fitted start converged.
- **SGP4 minus truth, median |T| at 7 days by band:** 2,216 km (250-400 km, p95 8,313 km), 264 km (400-600), 28 km (600-800), 8.8 km (800-1,200) and 0.82 km (1,200-2,000). |R| and |N| stay within a few km.
- **Daily-Ap (switch 9 = +1) minus 3-hour ap truth** on 198 windows: median |T| at 7 days 3 m overall; 5.8 km median (p95 42 km) at 250-400 km; 0.38 km (p95 19 km) at 400-600 km.
- **Cost and size:** 5,602 bytes per window on disk; 4.9 windows/s on 22 workers. A truth job (fit included) takes 4.1 s median.

**Second pilot (exploratory, 2026-11-27; train and dev rows only)**, with reissues collapsed and the along-track angle unwrapped per window (`pool_v2`, run `pilot_v2`):
- **Pool:** collapsing reissues removes 445,436 element sets in 435,703 groups (widest 173 s, since gaps chain); the filters keep 54.7 M sets of 17,873 objects. The history rules drop fewer objects: SMA rise 1,357 (was 1,594), SMA drop 319 (380), inclination jump 397 (409). No remaining trip is between sets 60 s or less apart.
- **Sample:** 5,000 windows on 5,000 objects; 4,909 of them are in the first pilot, including all 51 it refused as `rtn_domain`.
- **Window fates:** 4,986 `ok`, 0 `rtn_domain`, 9 `truth_reentry`, 5 `sgp4_floor` (the same 14 windows as in the first pilot). 53 kept windows have |du| above pi/2, all at 250-400 km, up to 9.4 rad; the largest step between horizons is 0.28 rad.
- **250-400 km, median (p95) |T| at 7 days:** 2,780 km (17,380 km) with every kept window; 2,217 km (8,528 km) without the 51 windows the first pilot refused; 16,657 km (42,465 km) for those 51 alone. The other bands are unchanged.
- **Fit misfit (RMS, m), median / p99 / max by band:** 275 / 3,062 / 3,716 (250-400 km), 60 / 558 / 829 (400-600), 28 / 302 / 623 (600-800), 22 / 197 / 524 (800-1,200), 17 / 123 / 270 (1,200-2,000). The 49 windows above 1 km (flagged, not dropped) are all at 250-400 km; 34 of them are kept windows with |du| above pi/2.
- **Daily-Ap minus 3-hour ap truth** on 200 windows (all `ok`; a new draw, 11 shared with the first subsample): median (p95) |T| at 7 days 9.9 km (59 km) at 250-400 km, 0.84 km (8.1 km) at 400-600 km, 6 m (0.81 km) at 600-800 km.
- **Cost:** 5.5 windows/s on 22 workers; truth job 3.75 s median; 5,664 bytes per window. Memory in use on the machine rose from 1.5 GB idle to about 25 GB during the run (22 JVM workers and the parent; the largest single process peaked at 1.4 GB).

## SGP4 minus truth: what the residual is made of (exploratory)

Exploratory, 2026-11-29, train-role windows only. Code: `scripts/breakdown_sample.py`,
`scripts/breakdown_analysis.py`, truth variants in `config/truth_variants/`; figures in
`notebooks/sgp4_truth_breakdown.ipynb`; outputs in `data/derived/breakdown/`.

**Sample.** 600 windows of the first batch (`first_batch_v5`), train role and kept by the
baseline run (status `ok`), 10 in each altitude band x solar bin x eccentricity bin cell (60
cells), one window per object (600 objects), seed 20261129 on a hash of each window's
identity. Pooled figures (all, by solar bin, by eccentricity bin) weight every cell equally,
not as the population does. Windows the baseline dropped (re-entry, the SGP4 floor, two
failed fits; 0.2% of the batch) have no residual and are not in it.

**Runs.** Every variant runs through `generate_residuals.py --truth-config` into its own run
id, with its own manifest and resume guard; each variant file changes only the zonal degree
and the atmosphere of `config/truth.toml` (a test checks it), and keeps the fitted start.

| run | SGP4 | truth | fitted to |
|---|---|---|---|
| baseline (the first batch's rows) | with B* | zonals to 36 + NRLMSISE-00 | SGP4 with B* |
| no drag | with B* | zonals to 36 | SGP4 with B* |
| low-order, no drag | with B* | J2-J4 | SGP4 with B* |
| low-order with drag | with B* | J2-J4 + NRLMSISE-00 | SGP4 with B* |
| no drag, gravity-only | B* = 0 | zonals to 36 | SGP4 with B* = 0 |
| low-order, gravity-only | B* = 0 | J2-J4 | SGP4 with B* = 0 |

The gravity-only runs read a copy of the sample with B* set to 0 (SGP4 reads drag only
through B*). They are analysis inputs; their B* column is not the element set's. All 600
windows are `ok` in every run. Regenerating the first 60 windows with the configured truth
reproduces the first batch's rows to 0.2 mm (the reproducibility floor).

**Two splits.** Residuals are SGP4 minus truth in curvilinear RTN, in the frame of the SGP4
state each run used. In one frame, differences of residuals are differences of the truth
positions' curvilinear coordinates, so splits telescope exactly. The gravity-only runs are
measured against SGP4 without drag; their truth positions are rebuilt with
`residuals.states_from_rtn` (round trip 5e-12 km) and measured against SGP4 with B*, so
every part below is in that one frame.

- *As differences of truth variants* (SGP4 keeps B* throughout): drag part = baseline - no
  drag; higher-zonal part = no drag - low-order; SGP4 against low-order gravity = the
  low-order residual. This split is exact, but its third part is not SGP4's gravity theory:
  it also holds SGP4's own drag displacement (its B* term) and the drag that the no-drag fit
  absorbs from SGP4's decay over the fit span. At 7 days and 250-400 km its median |T| is
  3,181 km against the baseline's 1,349 km, and its drag part has the opposite sign to the
  baseline (signed medians -1,188 and +1,215 km).
- *Gravity-only on both sides* (the definition of the fitted-start comparison's gravity-only
  split, B* 0 in SGP4 and no drag in truth): **SGP4 gravity theory against J2-J4**; **higher
  zonals J5-J36**; and the **drag-model difference**, the rest of the baseline: SGP4's own drag
  displacement minus truth's drag effect, each with what its fitted start does with drag.
  This is the split reported below.

**Results** (median |.| over 120 windows per band at 7 days, km; p95 and the other horizons,
solar bins and eccentricity bins in `breakdown.md`):

| band (km) | baseline T | gravity theory T | higher zonals T | drag-model difference T | SGP4's own drag T | truth's drag T |
|---|---|---|---|---|---|---|
| 250-400 | 1,349 | 0.069 | 0.57 | 1,349 | 3,072 | 1,062 |
| 400-600 | 243 | 0.071 | 0.64 | 243 | 352 | 46 |
| 600-800 | 35 | 0.052 | 0.40 | 35 | 35 | 0.87 |
| 800-1,200 | 10.0 | 0.053 | 0.34 | 9.7 | 9.5 | 0.14 |
| 1,200-2,000 | 0.96 | 0.096 | 0.14 | 0.85 | 0.84 | 0.009 |

- **Along-track is drag; the drag is mostly SGP4's.** The drag-model difference is the largest
  part (position norm) in every window at 7 days below 600 km, in 94-99% at 600-1,200 km and
  in 70% at 1,200-2,000 km. At 1 day it is the largest in 89-99% of windows below 800 km and
  65% at 800-1,200 km. Above 600 km truth's drag effect is 40-90 times smaller than SGP4's own
  drag displacement (medians), so the drag part of the target there is mostly SGP4's B* term,
  which truth, flying the same B* through NRLMSISE-00, does not reproduce (the density ratio
  under "Drag in the residual" above). Consequence: **SGP4 with B* set to 0** is closer to
  truth than SGP4 is above 400 km: its 7-day median |T| is 46 km (400-600), 1.1 km (600-800),
  0.50 km (800-1,200) and 0.30 km (1,200-2,000) against SGP4's 243, 35, 10 and 0.96 km; at
  250-400 km, 1,061 km against 1,349 km.
- **Space weather enters through truth's drag below 800 km.** Truth's drag effect at 7 days
  moves with the solar bin by one to three orders of magnitude (400-600 km: 0.40 / 63 /
  273 km in the < 90 / 90-150 / >= 150 sfu bins; 600-800 km: 0.59 / 0.45 / 6.9 km). SGP4's own
  drag displacement also differs by bin (400-600 km: 37 / 544 / 626 km), but through B*,
  which the element set carries at the start.
- **Gravity is the short-horizon part and the cross-track part.** At 1 hour the gravity
  theory part is the largest in 44-71% of windows from 600 km up. SGP4's gravity theory
  against J2-J4 is small: at 7 days about 10 m in R, 50-100 m in T and 20-36 m in N
  (medians), growing with eccentricity (T 47 m at e < 0.001, 245 m at e >= 0.02). The higher
  zonals J5-J36 are larger: 7-day medians of 0.06-0.31 km in R and 0.04-0.11 km in N. At 7 days
  they are the largest part of R from 600 km up and of N from 400 km up. SGP4 against the
  degree-36 zonals (the sum of the two) leaves 0.36 km median |T| at 800-1,200 km (p95 0.95 km),
  the same order as the 0.18-0.28 km the fitted-start comparison found on four objects there.
- **How well the parts add up.** Both splits close to rounding (|baseline - sum of parts|
  below 5e-13 km), because every part is measured in one frame. What is not additive:
  - *Order (gravity field and drag):* the truth drag effect under degree-36 zonals minus the
    same under J2-J4 is 0.62 km median |T| at 7 days at 250-400 km (p95 8.7 km), 25 m at
    400-600 km and under 0.3 m above 600 km. That is 0.05% of the drag part, but at
    250-400 km it is as large as the higher-zonal part, so there the higher zonals are not
    separable from drag at their own size.
  - *The fit:* the J2-J4 no-drag truth fitted to SGP4 with B* differs from the same fitted to
    SGP4 without by 107 / 12.6 / 1.2 / 0.34 / 0.03 km (7-day median |T|, by band), about 3.5% of
    SGP4's own drag displacement in every band, consistent with the fit span's 0.25 days
    against a 7-day window (3.6%): for an along-track drift a t^2, a drag-free state
    fitted over a span tau before the epoch picks up a rate error of order a tau, which over a
    7-day window is of order tau / 7 days of the drift. This, with SGP4's own drag displacement, is what
    the as-specified split's third part holds besides gravity.
  - *Frame:* the gravity theory part measured against SGP4 with B* and against SGP4 without
    differs by 6 m at the 95th percentile (7 days, 250-400 km), 0.1 m median.
  - *Magnitudes:* the per-window ratio |baseline| / sum of |part| (position norms) has a
    median of 0.98-1.0 at 7 days below 1,200 km (the parts barely cancel) and 0.68-0.90 at
    1 hour (they partly do).
- **Cross-track offset at the first horizon.** At 60 s and 250-400 km, |N| is 34 m median
  (p95 0.74 km) in the baseline, the same with no drag in truth, and the same gravity-only
  on both sides; with J2-J4 instead of degree 36 the median is 16 m and the p95 is unchanged.
  So it is neither drag nor the drag-absorbing fit. The tail is the eccentric orbits: in
  the e >= 0.02 bin the median is 143 m and the p95 0.97 km in every run, and per window
  |N| at 60 s rises with eccentricity to about 1 km at e = 0.1 in every band below 800 km
  (notebook, figure 4). At low eccentricity most of the small offset is the higher zonals
  (e < 0.001: 19 m with degree 36, 3.6 m with J2-J4). It is the fitted start meeting a
  cross-track motion of SGP4's that no zonal truth here follows; which SGP4 term is not
  identified. The span test of the fitted-start comparison (synthetic phases and moved
  epochs, solar maximum) gave larger median offsets than these real windows. R and T at 60 s,
  by contrast, are drag: 62 m and 276 m median at 250-400 km in the baseline, 12 m and 8 m
  gravity-only.
- **Fit misfit.** The fitted start's RMS misfit at 250-400 km is 171 m median (p90 680 m) in
  the baseline, 384 m when truth has no drag but SGP4 keeps B*, and 26 m gravity-only on both
  sides; from 600 km up it is 18-28 m in every run. Its rank correlation with the
  drag-model difference at 1 day is 0.75 (0.73 at 7 days), with B* 0.69, and with the
  gravity-only misfit 0.25. The `fit_rms_above_threshold` flag (5 of the sample's windows in
  the baseline, none gravity-only) therefore marks windows where the two drag models decay
  most differently over the fit span. It is computed from truth, so it is not available at
  prediction time.

**Limits.** 600 windows, 120 per band and 40 per band x solar bin; percentiles of the cells
are rough. Train-role windows of one generated batch, kept windows only. "SGP4's gravity" is
compared with EIGEN-6S J2-J4 (with its time-variable low-degree terms), not with the WGS-72
J2, J3 and J4 SGP4 uses, so the gravity theory part includes that constant difference. The
parts are defined against this project's truth: what is called drag-model difference is the
difference from NRLMSISE-00 with A/m from B*, not from real decay.

## Calibrated truth drag (exploratory)

Exploratory, 2026-11-29, train-role windows only. The measurement behind the area-to-mass
rule (see Truth propagation): when it ran, `config/truth.toml`'s rule was A/m from B*
("current" below, now `config/truth_variants/drag_bstar.toml`); on 2026-11-29 the truth
adopted rule A, and on 2026-12-01 the one-revolution decay match (below, "The
one-revolution decay match"). The first batch has not been regenerated under either. Code: the rules in
`truth_prop` (`[truth.drag] area_to_mass_rule`, `calibrate_area_to_mass`), the variants
`config/truth_variants/drag_density_ratio.toml` and `drag_decay_match.toml`,
`scripts/dragcal_area_to_mass.py` and `scripts/dragcal_analysis.py`; outputs in
`data/derived/dragcal/`.

**Why.** With A/m from B*, truth flies SGP4's ballistic coefficient through NRLMSISE-00. B*
was fitted with SGP4's own density model, so where that model's density exceeds NRLMSISE-00's
truth decays far more slowly than the element set implies (the breakdown above: 40-90 times
less drag displacement above 600 km). The calibrated rules scale the B*-derived A/m by a
factor k, so that truth's drag at the start matches the drag the element set implies, and
then let it respond to altitude and space weather through NRLMSISE-00:

    A/m = k * 2 B* / (Cd rho0)

**Two rules** (both from SGP4 states at or before the epoch only; the fitted start and the
forward run then use the calibrated A/m):

- *Density ratio (A, `bstar_density_ratio`).* SGP4's theory assumes the density
  rho_SGP4(r) = rho0 ((q0 - s) / (h - s))^4, with h = r - 6378.135 km above its spherical
  Earth, q0 = 120 km, s = 78 km (SGP4's own adjustment for perigees below 156 km) and rho0
  the B* reference density (2.461e-8 kg/m^3), and no atmospheric rotation. The drag power
  per unit mass is P = v . a_D = -1/2 Cd (A/m) rho |v_rel| (v_rel . v), and the semimajor
  axis falls at da/dt = 2 a^2 P / mu. Equal orbit-averaged power under the two models
  needs

      k_A = integral rho_SGP4 |v|^3 dt / integral rho_NRLMSISE |v_rel| (v_rel . v) dt,

  taken over the last revolution before the epoch (one SGP4 mean-motion period) along
  SGP4's GCRF states at 60 s, with NRLMSISE-00 and the co-rotating atmosphere velocity as
  Orekit gives them for truth (the run's space weather at those times). It is the
  v^3-weighted density ratio times the atmosphere-rotation factor.
- *Decay match (B, `bstar_decay_match`).* k_B = (SGP4's mean semimajor-axis decay over the
  span) / (truth's drag-induced decay over the span at the B*-derived A/m). SGP4's decay is
  read from its own mean elements (the `sgp4` library's `Satrec.am` at each sample time);
  zonal gravity changes no mean semimajor axis, so this is SGP4's drag alone. Truth's is
  Gauss's equation, the integral of 2 a^2 / mu (v . a_D) with truth's drag along the same
  SGP4 states; it is linear in A/m. The span is the fit span, 0.25 days (the pipeline's
  samples and space-weather copy cover only that).

What is library behaviour: Orekit's NRLMSISE-00 density and atmosphere velocity; the
`sgp4` library's mean elements. What is the project's: both formulas, the sampling, and
evaluating truth's drag along SGP4's states rather than along a truth trajectory (they sit
within about a kilometre of each other over the span, far inside a density scale height).
The generation log of these runs does not record the A/m they used (it does from
2026-11-29); `dragcal_area_to_mass.py` recomputes it with the same function (equal to 5e-14
against the runs' own space-weather copies).

**Checks** (`tests/test_truth_prop.py`, `tests/test_dragcal.py`): closed-form cases for both
factors (a known density ratio; the co-rotating equatorial case; circular decay at constant
density); the drag the decay match integrates equals Orekit's `DragForce` to 1e-12;
independently of the Gauss integral, truth integrated back over the span with the
calibrated A/m and without drag decays as SGP4's mean elements do to 0.03-2.1% (four
cases, 350-700 km); SGP4 states after the epoch poisoned, the calibration and the run are
unchanged, and every SGP4 time read is at or before the epoch.

**Runs.** The breakdown's sample (600 windows) through `generate_residuals.py
--truth-config` into `baseline_rerun` (the current truth, for timing and reproduction),
`drag_density_ratio` and `drag_decay_match`, 16 workers each. The rerun reproduces the
first batch's rows to 0.3 mm. Under A one window ends in re-entry within the 7 days, under
B two (a 269 km debris object, k 3.0, A/m 0.055 m^2/kg; and a 358 km payload with B* 9.5e-3,
k 6.3, A/m 0.35 m^2/kg); comparisons use the 598 windows every truth kept. The drag-free
runs of the breakdown are reused (they don't depend on the rule).

**Factor and A/m** (median, with 5-95th percentiles, by band):

| band (km) | k_B | A/m from B* (m^2/kg) | calibrated A/m, B (m^2/kg) |
|---|---|---|---|
| 250-400 | 2.9 (1.0-10.7) | 0.0076 | 0.014 |
| 400-600 | 6.8 (1.4-62) | 0.0049 | 0.023 |
| 600-800 | 30 (5.3-89) | 0.0031 | 0.11 |
| 800-1,200 | 34 (7.7-107) | 0.0019 | 0.077 |
| 1,200-2,000 | 37 (16-88) | 0.0014 | 0.050 |

k falls with solar activity (median 67 / 23 / 7.6 in the < 90 / 90-150 / >= 150 sfu bins).
A and B agree: k_A / k_B has a median of 0.99-1.01 in every band and a 5-95th percentile
range of 0.91-1.13, the widest at e >= 0.02. SGP4's analytic decay follows its own density
law closely, so the decay match adds little over the density ratio beyond averaging over
the span. Over 1 and 3 days instead of 0.25, k_B changes by a median of under 2% and a
5-95th percentile range of 0.86-1.14 (1 day) and 0.81-1.27 (3 days): the span sets how much
recent space weather k averages, not whether drag is observable, because both decays are
computed, not fitted. A decay match fitted to SGP4 *positions* would need a span long enough
for SGP4's drag drift, less what a fitted state absorbs, to exceed the gravity-only fit
misfit: an order-of-magnitude estimate gives median 0.1 / 0.23 / 0.65 / 1.4 / 3.9 days by
band from 250 km up, and up to 15 days at the 95th percentile at 1,200-2,000 km.

**What the target becomes** (median |T|, km; p95 and R, N, solar and eccentricity bins in
`data/derived/dragcal/report/dragcal.md`):

| band (km) | 1 h current / B | 1 d current / B | 7 d current / A / B | 7 d p95 current / B |
|---|---|---|---|---|
| 250-400 | 0.53 / 0.048 | 32 / 2.0 | 1,249 / 110 / 164 | 8,684 / 1,293 |
| 400-600 | 0.094 / 0.020 | 5.8 / 0.32 | 243 / 28 / 25 | 1,879 / 366 |
| 600-800 | 0.020 / 0.010 | 0.94 / 0.10 | 35 / 3.8 / 4.2 | 343 / 73 |
| 800-1,200 | 0.010 / 0.009 | 0.24 / 0.058 | 10.0 / 0.79 / 0.77 | 98 / 13 |
| 1,200-2,000 | 0.008 / 0.008 | 0.054 / 0.045 | 0.96 / 0.32 / 0.32 | 20 / 1.2 |

- **Truth's drag now follows SGP4's.** Truth's along-track drag displacement over SGP4's own
  has a median of 0.96-1.02 at 1-7 days in every band under both rules (5-95th percentiles
  0.75-1.33 at 7 days), against 0.32 at 250-400 km and -0.01 to 0.12 above 400 km under the
  current rule (7 days).
- **The target shrinks** in T by 8-13 times at 7 days below 1,200 km and 3 times above; at
  1 hour 11 times at 250-400 km, where the fitted start no longer absorbs a large drag
  mismatch. R and N shrink at 250-600 km (7-day medians at 250-400 km: R 5.95 to 1.24 km, N
  0.52 to 0.21 km); above 600 km they are unchanged, and so are the gravity parts. The fitted start's misfit falls at 250-400 km (median
  171 to 54 m) and 400-600 km (58 to 31 m); no window is flagged (5 before).
- **What is left is the drag-model difference after the start**, now 5-12% of SGP4's own
  drag displacement at 7 days under B (4-10% under A; median |m|, m = drag-model
  difference T / SGP4's own drag T), and it tracks space weather: m's rank correlation
  with the change in 3-hour ap during the window, against the fit span, is -0.46 to -0.72
  at 3-7 days in every band, and with the change in F10.7 -0.18 to -0.59. Under the current rule both are within +-0.21. The
  spread of the target's median across solar bins is not a clean measure of this, because
  B* itself varies with solar activity; at 7 days it grows at 400-600 km (26-28 times across
  bins, against 12) and 600-800 km (5.3-7.0, against 3.6), shrinks at 800-1,200 km (1.5-1.7,
  against 3.5) and stays similar elsewhere.
- **Which part dominates.** At 7 days the drag-model difference is still the largest part
  (position norm) in 78-100% of windows below 800 km, in about half at 800-1,200 km, and
  in 14-15% at 1,200-2,000 km, where the higher zonals lead (62%). At 1 day it leads in 86%
  at 250-400 km, 55-64% at 400-600 km and in a third or fewer above.
- **SGP4 with B* = 0 no longer beats SGP4.** From 1 day on it is closer to truth than SGP4
  in 0-8% of windows below 800 km, 3-18% at 800-1,200 km and 24-42% at 1,200-2,000 km
  (69-98% under the current rule); at 1 hour, where B* hardly matters, 23-46%.
- **Cost.** Truth compute per window is unchanged within the timing noise: median 5.29 s
  (A) and 5.33 s (B) against 5.22 s for the current rule in the same session (means 5.89,
  5.89 and 5.93 s), the same median number of force evaluations (50,447; the step cap sets
  it) and fit passes (3). The calibration itself takes a median 0.03 s (A) and 0.05 s (B)
  per window.

**Physical sanity.** Under the B* rule the sample's payloads have a median A/m of 0.0013
m^2/kg and its rocket bodies 0.00056, an order of magnitude below what intact objects usually
have (of order 0.01, not checked against a reference here). Calibrated (B): payloads 0.012
(p95 0.052), rocket bodies 0.0083 (p95 0.045), debris 0.083 (p95 0.84). The tail is debris:
16 windows above 1 m^2/kg, all debris, 11 of them at 1,200-2,000 km, and the largest
(4.2 m^2/kg) a 1,434 km fragment with B* 8e-3, near the filter's limit. Four payloads exceed
0.1 m^2/kg: a 358 km cubesat with a drag sail (0.35, plausible), a 391 km probe (0.28), and
two at 1,239 and 1,578 km (0.87 and 0.22, implausible for those satellites). Where tracking
barely constrains drag, B* carries other errors, and calibration multiplies them by k (up
to 135). The B* filter (0 < B* <= 0.01, A/m <= 0.058 m^2/kg under the B* rule) therefore no
longer bounds A/m under a calibrated rule.

**Limits.** 598 windows of one sample, 120 per band, 40 per band x solar bin. The
calibration matches truth's drag to the element set at the start only; afterwards truth
follows NRLMSISE-00, so what remains is a difference between NRLMSISE-00's response and
SGP4's static power law, not a difference from real decay. Calibrated truth inherits B*'s
errors at high altitude. The interaction check of the breakdown (drag under J2-J4) was not
rerun with calibrated drag. The decay span is limited to the fit span by the pipeline.

### The one-revolution decay match (since 2026-12-01)

Exploratory, 2026-12-01, the same 600 train-role windows. Code: the rule
`bstar_decay_match_rev` in `truth_prop` (`calibrate_area_to_mass`, `decay_match_factor`,
`calibration_span_samples`, `calibration_span_states`), `config/truth.toml`, and
`scripts/dragcal_decay_rev.py`; outputs in `data/derived/dragcal/decay_rev_exact/` and the
runs `drag_decay_match_rev_exact` and `drag_density_ratio_rerun` in
`data/derived/dragcal/runs/`; the decay after the epoch at whole periods, and the paired
bootstrap of the targets' medians, in `data/derived/dragcal/decay_rev_periods/` (2026-12-02,
the same factors and targets). The rule was first measured with its span cut to whole 60 s
samples (`decay_rev/`, run `drag_decay_match_rev`); "Exact span" below says what changed.

**Why rule A was replaced.** SGP4's secular drag terms integrate its power-law density
analytically over the *mean* ellipse (with a J2 term). Rule A evaluates the power law
along SGP4's *osculating* states, whose perigee sits up to about 10 km from the
mean-element perigee (J3 long-period and J2 short-period terms). For near-circular orbits
the two agree within about 1%; for eccentric ones, where the density at perigee dominates,
they don't. B* is fitted so that SGP4's analytic decay matches tracking, so the decay the
element set is evidence for is SGP4's own mean decay, and a target built on rule A would
carry a correction of up to about 10% that tracked orbits don't show.

**The rule.** The decay match (B above) over the last revolution before the epoch:

    k = (a_SGP4(t0) - a_SGP4(t0 - P)) / integral_{t0 - P}^{t0} 2 a^2 / mu (v . a_D(A/m_B*)) dt

with a_SGP4 SGP4's mean semimajor axis from the `sgp4` library (`Satrec.am`), P one SGP4
mean-motion period from SGP4's mean semimajor axis at the epoch, and truth's drag a_D at
the B*-derived A/m along SGP4's GCRF states, integrated by the trapezoid rule over the
fitted start's 60 s samples within P of the epoch plus SGP4's state at t0 - P. P is not a
whole number of steps, so the samples alone start up to 60 s after t0 - P; the state at
t0 - P (and `Satrec.am` there) closes that partial first interval, so the span is exactly
P. It is one more SGP4 evaluation before the epoch, carried beside the samples
(`Sgp4FitSamples.span_start`) and never seen by the fit. Rule A uses the same samples
without it (its span cut to whole samples, 0.99-1.0 of P). The span setting accepts
`"revolution"` as well as a number of days (`[truth.drag.calibration] decay_span`); the
fixed 0.25-day decay match stays as `drag_decay_match.toml`, unchanged.

**Checks.**
- *SGP4 side against the theory.* `truth_prop.sgp4_epoch_decay_rate_km_s` writes out
  sgp4init's drag initialisation (C1, C2 with the J2 term; Hoots and Roehrich 1980; Vallado
  et al. 2006) and gives da/dt = -2 a0 C1 at the epoch. On the 600 windows the library's
  rate at the epoch equals it to 1e-5 (5-95%; largest 0.8% on a 1,200-2,000 km window,
  where the 30 s difference of `Satrec.am` is near round-off), and the library's mean decay
  over the calibration revolution equals that rate times the span to 0.07% (5-95%; largest
  0.46% at 250-400 km, the t^2 terms over one revolution).
- *Exactly one period* (`tests/test_truth_prop.py`): the span equals P to round-off; with
  perigee placed in the partial first interval, k from the 60 s samples plus the state at
  t0 - P equals k from 1 s samples of the same revolution to 1e-3 (measured 6e-5 to 1.5e-4
  for a two-body orbit in an exponential atmosphere at 300 km, e = 0.05 and 0.08, where the
  span cut to whole samples is off by 4.8%; 3.7e-4 along SGP4 with NRLMSISE-00 at 300 km,
  e = 0.05); the fitted start is the same with and without the extra state; a period
  longer than the fit span gets no start state and the window is refused.
- *Truth decays as SGP4 does* (`tests/test_truth_prop.py`, independent of the Gauss
  integral): truth flown with the calibrated A/m against a drag-free twin from the same
  state. Over the calibration revolution truth's decay over SGP4's is 1.003-1.010 at 450 km
  (e = 0.001), 350 km (e = 0.03) and 300 km (e = 0.08), tolerance 2%; over the next two
  revolutions 0.989-0.994, tolerance 3%.
- *Nothing after the epoch:* SGP4 states after the epoch poisoned and mean-element times
  checked, for every calibrated rule; the run is ok and k is unchanged.
- *Discretisation:* k on the configured 60 s samples plus the state at t0 - P against k
  on 721 samples over exactly one period: 5-95% 0.9999-1.0001, range 0.9978-1.0008, in
  every band and eccentricity bin.

**Factor.** k_new / k_A (median, 5-95%, range):

| group | median | 5-95% | range |
|---|---|---|---|
| e < 0.001 | 1.000 | 0.992-1.005 | 0.986-1.007 |
| e 0.001-0.005 | 1.001 | 0.985-1.008 | 0.968-1.014 |
| e 0.005-0.02 | 1.000 | 0.967-1.031 | 0.920-1.081 |
| e >= 0.02 | 1.004 | 0.949-1.061 | 0.908-1.101 |
| e >= 0.02, perigee < 600 km | 1.010 | 0.921-1.081 | 0.908-1.101 |
| 250-400 km | 0.997 | 0.936-1.070 | 0.908-1.101 |
| 1,200-2,000 km | 1.001 | 0.996-1.007 | 0.989-1.012 |

**Decay after the epoch** (`decay_rev_periods/`, 2026-12-02). For each window and rule, a
one-day truth run as configured and a drag-free twin from truth's epoch state: the
difference of their osculating semimajor axes is truth's drag decay, and SGP4's mean
semimajor axis over the same times is SGP4's. Both are read at whole periods P (one SGP4
mean-motion period, the calibration's span). At 2 and 4 revolutions, at exactly 2P and 4P
after the epoch, when truth and SGP4 have both had the same number of perigee passes
whatever the phase of perigee at the epoch. At one day, as each decay's average over the
last whole revolution within the day, [(N - 1) P, N P] with N = floor(1 day / P) (11 to 16
here): the average takes out the twice-per-revolution J2 term that the twin difference
picks up once truth and twin drift apart along track, which a single reading at N P
carries. Truth's drag decay over SGP4's mean decay, mean |ratio - 1| (median in
brackets), rule A / new rule:

| group | n | 2 rev, A / new | 4 rev, A / new | 1 day, A / new |
|---|---|---|---|---|
| all | 600 | 0.029 / 0.025 (0.997 / 0.996) | 0.040 / 0.037 (0.994 / 0.994) | 0.053 / 0.050 (0.996 / 0.997) |
| 250-400 km | 120 | 0.033 / 0.019 (1.000 / 0.996) | 0.040 / 0.028 (0.994 / 0.997) | 0.056 / 0.042 (0.997 / 0.997) |
| 400-600 km | 120 | 0.035 / 0.031 (1.002 / 0.999) | 0.044 / 0.041 (1.008 / 1.003) | 0.060 / 0.057 (1.000 / 0.999) |
| 600-800 km | 120 | 0.030 / 0.029 (0.996 / 0.993) | 0.043 / 0.043 (0.984 / 0.986) | 0.068 / 0.067 (0.979 / 0.978) |
| 800-1,200 km | 120 | 0.024 / 0.025 (0.997 / 0.996) | 0.039 / 0.040 (0.993 / 0.992) | 0.051 / 0.050 (1.000 / 1.002) |
| 1,200-2,000 km | 120 | 0.021 / 0.020 (0.997 / 0.998) | 0.033 / 0.032 (0.994 / 0.996) | 0.033 / 0.032 (0.999 / 1.001) |
| e < 0.001 | 150 | 0.025 / 0.025 (0.997 / 0.997) | 0.036 / 0.036 (0.996 / 0.994) | 0.053 / 0.053 (0.994 / 0.991) |
| e 0.001-0.005 | 150 | 0.025 / 0.024 (0.996 / 0.996) | 0.039 / 0.038 (0.996 / 0.995) | 0.050 / 0.049 (1.001 / 0.999) |
| e 0.005-0.02 | 150 | 0.030 / 0.026 (0.997 / 0.994) | 0.041 / 0.038 (0.990 / 0.989) | 0.056 / 0.052 (0.997 / 0.998) |
| e >= 0.02 | 150 | 0.034 / 0.025 (1.003 / 1.001) | 0.044 / 0.036 (0.996 / 0.999) | 0.055 / 0.045 (0.995 / 0.999) |
| e >= 0.02, perigee < 600 km | 60 | 0.046 / 0.026 (1.003 / 1.002) | 0.052 / 0.035 (1.003 / 1.003) | 0.078 / 0.057 (0.986 / 1.001) |

5-95% of the ratio over all windows (A / new): 0.94-1.06 / 0.95-1.06 at 2 revolutions,
0.92-1.09 / 0.92-1.09 at 4, 0.89-1.13 / 0.90-1.12 at one day. Under the new rule the
spread is the same in every eccentricity bin at every horizon; under rule A it grows with
eccentricity, most in the eccentric low group (0.046 against 0.026 at 2 revolutions).
Against the gap between the rules, x = k_A / k_new, the ratio under rule A has
correlation +0.47, +0.34 and +0.32 (2 revolutions, 4, one day) and a slope of
(ratio - 1) on (x - 1) of 0.94, 0.90 and 1.24: rule A's factor carried its gap into the
decay, which is what the new rule removes. Under the new rule the correlation is -0.04,
-0.04 and +0.06. What is left, about 2.5% per window at 2 revolutions growing to 5% at
one day, is the same size in every eccentricity bin: the atmosphere after the
calibration revolution (space weather, and density along the orbit), which a factor
fitted over the revolution before the epoch can't anticipate. The 600-800 km band's
median sits at 0.978 at one day under both rules (not traced).

The one-day average still depends a little on where perigee falls after the epoch for
eccentric orbits. Truth's drag arrives in steps at perigee and SGP4's mean decay is a
ramp, so an average over one revolution can be off by up to 1/(2N) depending on where
the step falls in it. At e >= 0.02 the new rule's median ratio by tercile of the first
perigee's phase after the epoch (0-1/3, 1/3-2/3, 2/3-1 of P) is 1.018, 0.989 and 0.993 at
one day, against 0.996, 0.997 and 1.008 at 2 revolutions. In this sample perigee phase
and the gap are correlated (-0.52 at e >= 0.02), which is where the new rule's small
one-day correlation with the gap comes from (+0.15 at e >= 0.02, against 0.00 at 2
revolutions).

*The earlier estimator* (the table of 2026-12-01): the ratio of least-squares slopes
through the epoch over 2P, 4P and N P on the 60 s grid. For eccentric orbits it depends
strongly on perigee phase. At e >= 0.02 the new rule's median by tercile is 1.120, 1.005
and 0.850 at 2 revolutions and 1.064, 1.000 and 0.935 at 4, so it overstated the spread
there under both rules (mean |ratio - 1| at e >= 0.02, 2 revolutions: 0.128 / 0.111,
against 0.034 / 0.025 at whole periods). Through the phase it also made the new rule's
ratio look correlated with the gap (+0.59 at 2 revolutions). Its overall figures were
0.072 / 0.065 at 2 revolutions, 0.049 / 0.042 at 4 and 0.049 / 0.045 at one day. The
script keeps it as a labelled secondary column (`slope_*`), with both estimators by phase
tercile.

**Targets** (median and p95 of |T|, km; runs through `generate_residuals.py`, 599 windows
kept by both, one re-entry in each):

| group | 1 day A | 1 day new | 7 days A | 7 days new |
|---|---|---|---|---|
| all | 0.090 / 5.5 | 0.087 / 3.3 | 2.9 / 512 | 2.8 / 460 |
| 250-400 km | 1.66 / 12.0 | 1.02 / 8.3 | 110 / 1,515 | 114 / 1,115 |
| 400-600 km | 0.23 / 2.5 | 0.20 / 3.1 | 28 / 355 | 27 / 326 |
| 600-800 km | 0.10 / 0.43 | 0.097 / 0.49 | 3.8 / 76 | 3.7 / 75 |
| 800-1,200 km | 0.051 / 0.16 | 0.050 / 0.15 | 0.79 / 10.5 | 0.76 / 8.7 |
| 1,200-2,000 km | 0.044 / 0.11 | 0.044 / 0.11 | 0.32 / 1.22 | 0.31 / 1.21 |
| e >= 0.02, perigee < 600 km | 1.06 / 12.0 | 0.27 / 4.6 | 48 / 846 | 59 / 680 |

How far the targets move between the rules (| |T|_new - |T|_A |, median / p95, km): at
7 days 35 / 532 at 250-400 km, 1.6 / 83 at 400-600 km, 0.15 / 2.2 at 600-800 km, 0.03 /
0.43 at 800-1,200 km and 0.002 / 0.06 at 1,200-2,000 km; by eccentricity 0.06 / 61 (e <
0.001) and 0.27 / 229 (e >= 0.02). The signed change has a median near zero in every
group (-3.9 km at 250-400 km). At 250-400 km truth's 7-day drag displacement is thousands
of km, so even the 0.5-1% change in k of near-circular windows moves their 7-day T by tens
of km, and the band's median |T| moves by as much between nearly equal rules: 133 km with
the span cut to whole samples, 114 km with the exact span, 110 km under rule A. The
change from rule A to the new rule, +3.9 km, is within sampling noise: its paired
bootstrap 95% interval (windows resampled with both rules' values together, 20,000
resamples) is -35 to +64 km. The paired change points the other way: |T| is smaller under
the new rule in 61% of the band's 119 windows (sign test z = -2.5), and the median paired
change is -3.9 km. At one day the band's median |T| falls from 1.66 to 1.02 km, interval
-1.21 to -0.16 km. In the other bands the 7-day change is within its interval too
(400-600 km: -1.5 km, -6.2 to +2.4 km).

**Exact span.** First measured with the span cut to whole 60 s samples (0.99-1.0 of P),
the same samples rule A uses. That cut matters more for this rule than for rule A: SGP4's
mean decay is uniform in time while truth's drag is concentrated near perigee, so a
perigee pass in the up to 60 s left out moved k by up to 4.7% (0.995-1.007 at 5-95%
against the 721-sample reference; 95th percentile 1.021 at e >= 0.02 below 600 km). With
the exact span, k against the span cut to whole samples is 0.993-1.005 (5-95%; 0.955-1.010
overall; 0.979-1.008 at e >= 0.02 below 600 km). Rule A's k and the 721-sample reference
are unchanged, to the bit. The decay after the epoch is the same within 0.002 in mean
|ratio - 1| in every group, because few windows moved by more than 1% and space weather
after the calibration revolution dominates the spread (slope estimator; the whole-period
figures above are for the exact span). Most targets moved little: at 7
days | |T|_exact - |T|_cut | is 4.3 / 63 km (median / p95) at 250-400 km, 0.48 / 10 km at
400-600 km and under 0.06 / 1.2 km above 600 km.

**Reproduction.** The rule-A variant file reruns the rule-A run of 2026-11-29 to 0.26 mm
(largest R, T or N difference over 599 windows and every horizon), and its parsed
settings hash equals that run's. The exact span changed code, not settings: the runs
`drag_decay_match_rev` and `drag_decay_match_rev_exact` have the same truth-settings
hash, and their plans' code commits tell them apart.

**Limits.** One sample of 600 windows; the eccentric low-altitude group has 60. The
decay check uses SGP4's mean elements after the epoch (a check, never a factor). Truth's
decay is integrated by the trapezoid rule on 60 s samples: k is within 0.01% (5-95%) and
at most 0.22% of k on 721 samples over the same period.

## Models

Model v1 (PhysicsNeMo) and v2 are still to come (build steps 4 and 7). What exists is the
groundwork below: the loader, the development metrics, the baselines and a plain network.

### Model inputs, targets and evaluation (development, exploratory)

Code: `src/orbit_correction/dataset.py` (loader, input encoding, target scalings),
`evaluation.py` (metrics), `baselines.py` (baselines, plain MLP, training loop); scripts
`train_baselines.py`, `train_mlp.py`, `learning_curve.py`. Experiment records (config,
seed, data run and hashes, code commit, metrics, predictions) under `data/derived/models/`.
The network code, the loader, the metrics and the baselines are this project's own; the
network layers, Adam and the learning-rate scheduler are PyTorch's.

- **Data served.** A residual run is read only if its plan pins the current
  `config/splits.toml` and `config/residuals.toml`, it is not under `_superseded/`, it is
  the baseline truth (not `dailyap`), and every chunk verifies against its marker. The
  `split` column is read alone first: any label but `train`, `dev` or `dev_time` refuses
  the run before a feature or target is read. Windows are relabeled with the current
  split code at load and any difference is refused. A model receives a table of exactly
  the columns it declares, after `types.check_headline_feature_columns`. The pilots' runs
  are kept out twice over (location and an older `splits.toml`). All results below are
  on `first_batch_v5`: 38,076 train, 6,832 `dev` and 4,987 `dev_time` windows (770, 892,
  2,027 and 1,298 in the declining, minimum, rise and maximum blocks), 199 horizons each.
  No test-role or held-out row is read.
- **Inputs.** The 13 headline inputs, encoded for the network: dt as dt / 7 d and
  log(dt / 60 s); RAAN, argument of perigee and mean anomaly as sine and cosine;
  log10 B*; asinh of the mean-motion derivative over its train median magnitude; the
  rest as is; all standardised on train (17 columns). The encoding is part of the
  headline inputs (2026-12-01): it transforms the 13 inputs and adds no information, so
  a model using it still reads only `types.HEADLINE_MODEL_INPUTS`. A derived input such
  as the orbital phase (M + n dt) is not part of it; if tried, it is a labelled ablation.
  The log of dt means the network's inputs are undefined at dt = 0 exactly (every grid
  horizon is above zero).
- **Targets.** R, T, N in km (cheap minus truth). Four target scalings for the loss were
  compared, each fitted on train: `raw_km` (raw-km MSE), `band_horizon` (mean and sd per
  altitude band x horizon x component; the band recomputed from mean motion and
  eccentricity, so it is available without labels), `asinh` (asinh(y / s), s the train
  median |y| per component, then standardised) and `horizon_norm` (y over the train RMS
  per horizon and component). Predictions go back to km before any metric. **Default
  (2026-12-01): `asinh`, the loss the MSE in its scaled space** (`dataset.DEFAULT_SCALING`;
  the others stay selectable). Reasons, from the comparison below: from 1 d on it is
  best, or within the intervals of the best, in every band but one cell; with the clip
  it makes the fewest windows worse than SGP4; and its loss weights relative error, so
  the 250-400 km band's thousands of km don't swamp the high bands' tens of metres. It
  is to be rechecked on the regenerated batch, whose targets are smaller (Calibrated
  truth drag).
- **Prediction clip.** A trained network clips its km predictions to the range of its
  fitting part's train targets (`dataset.TargetClip`, stored with the model, on by
  default, switchable off for evaluation). Reason: under `asinh` the inverse is `sinh`,
  so a modest overshoot in scaled space becomes an enormous residual (up to 8e8 km on one
  `dev` window); a residual outside every train target's range is not a correction the
  data supports. Two granularities: `global`, one range per component over all rows (the
  default for now), and `band_horizon`, a range per altitude band, horizon and component,
  interpolated linearly in log dt between grid horizons and held at the ends, so any dt
  works; a band without train windows gets the global range. The clip is in km. For
  scalings that are one monotone map per component (`raw_km`, `asinh`) that is the same
  as clipping the scaled output; for `band_horizon` and `horizon_norm` it is not, since
  their scaled ranges differ per cell or per horizon.
- **Misfit flag.** Windows whose fitted truth start misfits SGP4 by more than 1 km RMS
  (171 of 49,895 in `first_batch_v5`) are kept with weight 1 (`keep`, the loader's
  default; `downweight` and `exclude` exist and were not compared). Every result here
  uses `keep`.
- **Error of a correction.** e = y - y_hat, as |e_R|, |e_T|, |e_N| and the curvilinear
  norm. **These are curvilinear RTN errors, not Cartesian miss distances**: T and N are
  arcs at the SGP4 radius, so for large along-track errors the norm exceeds the chord
  between corrected and truth positions. Miss distances, and what a correction does to
  screening, come with the screening step.
- **Statistics.** Median, 95th percentile and maximum of the norm, median of each
  component, and the share of windows a correction makes worse than SGP4 (|e| > |y|),
  at the grid horizons nearest 1 h, 1 d, 3 d and 7 d, by altitude band, solar bin and
  eccentricity bin. `dev_time` is reported per block and block-averaged (the mean over
  the blocks holding the stratum), and `dev` beside it. In `first_batch_v5` each block
  falls in one solar bin (declining and rise: 90-150 sfu; minimum: <90; maximum:
  >=150), so on `dev_time` the solar-bin strata are the blocks themselves, and solar
  activity and the block's other traits (its years, its population) can't be told
  apart. 95% bootstrap intervals resample objects with replacement (500 draws, the same
  for every model, so paired ratios between models use the same resamples). Three
  training seeds per configuration: the value is the seed mean, with the spread over
  seeds and the interval of the seed mean.
- **Baselines.**
  - Zero correction (SGP4).
  - **Constant along-track drift rate** (planning package section 5), T = c dt, one rate
    per altitude band x solar bin x eccentricity bin, fitted on train as the median of
    each window's own least-squares rate, a cell without train windows taking its
    band's rate (2026-12-01). Of the forms tried it is the closest to "a constant drift
    rate" that the tail doesn't dominate. The pooled least-squares rate is in code but not
    in the tables: it is worse than SGP4 at every band and horizon (all windows at 1 d:
    6.8 km against 0.75 km), pulled by the heavy tail.
  - **SGP4 with B* = 0** (2026-12-01; `baselines.Sgp4ZeroBstar`): the element set
    propagated again with B* set to 0, taken as the truth estimate; the predicted
    residual is SGP4 as published minus SGP4 with B* = 0, in the published state's
    curvilinear RTN frame, built with the conversion the targets use. It reads the
    element set only (dt, the six mean elements, B*), no truth, no fitting. The
    element-set epoch is not needed: for near-Earth element sets SGP4 uses it only in
    the deep-space terms (deep-space sets are refused). The breakdown showed that above
    600 km the target was mostly SGP4's own B* drag, which this baseline removes
    exactly; it asks whether a learned model does better than switching SGP4's drag off.
    The states are compared in TEME (the RTN residual doesn't depend on the inertial
    frame); a test checks it against the GCRF path of generation (agreement within 0.1 m;
    27 mm after 7 days and 6,800 km of along-track residual in its draggiest case).
  - A labelled extra: a constant along-track acceleration, T = a dt^2 (median of
    per-window fits), the shape a constant mean-motion error gives; not the planning
    package's baseline.
  - A plain PyTorch MLP (4 x 256, SiLU, 202,755 parameters) with no PhysicsNeMo parts.
- **Training.** Adam, lr 1e-3, batches of 16,384 rows. Each run holds out a seeded 10%
  of its own train objects for early stopping (by object; by hash, so nested subsets keep
  nested fitting parts) and fits the scalings, the clip and the network on the rest.
  Validation every 2,000 steps, learning rate x0.3 after 2 evaluations without a 0.1%
  improvement, stop after 6, best checkpoint kept. `dev` and `dev_time` are scored only.
  Each record gives the stopping step and whether the cap was hit. The step cap is
  200,000 from 2026-12-01: the `asinh` and `band_horizon` runs below stopped at
  80,000-100,000 steps, and two of 24 reached the cap of 100,000 they were trained with,
  so the cap, not the stopping rule, ended them. Those runs were not rerun.

**Results (exploratory).** All results in this section use `first_batch_v5`, generated
with the previous truth drag rule (area-to-mass from B* alone, Calibrated truth drag),
under which truth reproduces 40-90 times less drag than SGP4 above 600 km. They will be
replaced by results on the batch regenerated under the calibrated rule, where the 7-day
along-track target is 8-13 times smaller below 1,200 km; the scaling ranking and every
comparison with SGP4 with B* = 0 are to be rechecked there. Network runs were trained
once (commits recorded in each run's record) and rescored from their saved predictions
on 2026-12-01, which also added the clips and the B* = 0 baseline; earlier rows
reproduce exactly.

`dev_time` block-averaged median of the curvilinear norm, km; mean ± sd over three
seeds; intervals in `data/derived/models/*/report.md`:

| band (km) | horizon | SGP4 | drift (median) | SGP4, B* = 0 | MLP raw_km | MLP band_horizon | MLP asinh, clipped | MLP horizon_norm |
|---|---|---|---|---|---|---|---|---|
| 250-400 | 1 h | 0.54 | 6.75 | 0.49 | 2.6 ± 0.5 | 0.12 ± 0.003 | 0.086 ± 0.004 | 0.089 ± 0.01 |
| 250-400 | 1 d | 28.3 | 145 | 17.8 | 7.1 ± 0.8 | 6.8 ± 0.3 | 4.2 ± 0.9 | 4.6 ± 0.3 |
| 250-400 | 7 d | 1,124 | 1,014 | 1,239 | 188 ± 2 | 383 ± 30 | 225 ± 50 | 193 ± 26 |
| 400-600 | 1 d | 4.29 | 27.3 | 0.79 | 2.3 ± 0.6 | 0.56 ± 0.03 | 0.34 ± 0.03 | 0.72 ± 0.09 |
| 400-600 | 7 d | 167 | 159 | 49.8 | 13 ± 1 | 28 ± 2 | 15 ± 2 | 38 ± 4 |
| 600-800 | 1 d | 0.94 | 4.6 | 0.20 | 1.9 ± 0.8 | 0.094 ± 0.001 | 0.093 ± 0.004 | 0.40 ± 0.08 |
| 600-800 | 7 d | 36.3 | 29.2 | 2.40 | 3.9 ± 1.2 | 3.0 ± 0.4 | 1.5 ± 0.2 | 25 ± 13 |
| 800-1200 | 7 d | 8.47 | 7.79 | 0.61 | 2.8 ± 1.5 | 0.71 ± 0.05 | 0.51 ± 0.07 | 22 ± 18 |
| 1200-2000 | 1 h | 0.019 | 0.019 | 0.019 | 2.4 ± 1.0 | 0.0025 ± 0.0001 | 0.012 ± 0.003 | 0.016 ± 0.003 |
| 1200-2000 | 7 d | 0.77 | 0.61 | 0.34 | 3.7 ± 2.4 | 0.36 ± 0.01 | 0.34 ± 0.02 | 25 ± 22 |
| all | 1 h | 0.040 | 0.20 | 0.039 | 2.1 ± 0.8 | 0.0040 ± 0.0001 | 0.012 ± 0.001 | 0.018 ± 0.005 |
| all | 1 d | 0.75 | 3.06 | 0.17 | 2.1 ± 0.9 | 0.096 ± 0.002 | 0.089 ± 0.005 | 0.44 ± 0.1 |
| all | 7 d | 29.6 | 22.2 | 1.47 | 4.1 ± 1.5 | 2.4 ± 0.2 | 1.46 ± 0.05 | 26 ± 14 |

The networks' columns are their own output (`raw_km`, `band_horizon`, `horizon_norm`)
and `asinh` with the global clip; the clip changes no median of `asinh` in this table.

- **SGP4 with B* = 0 is the strong baseline on this batch.** It removes most of SGP4's
  error from 1 d on at 400-1,200 km and about half at 7 d above 1,200 km (all windows at
  7 d: 1.47 km against 29.6 km; it makes 6% of windows worse than SGP4 at 7 d), and
  almost nothing at 1 h, where drag has barely acted. At 250-400 km it is worse than SGP4 at 7 d (1,239 against 1,124 km on
  `dev_time`; better on `dev`, 1,357 against 2,051 km), because there truth's own drag
  is large. The plain MLP (`asinh`, clipped) beats it at every band from 1 h to 3 d
  (paired ratio, all windows, `dev_time`: 0.31 [0.30, 0.33] at 1 h, 0.52 [0.49, 0.54] at
  1 d, 0.62 [0.59, 0.66] at 3 d) and at 7 d below 1,200 km (0.18 to 0.84), but not at 7 d
  overall (0.99 [0.89, 1.11]) or at 1,200-2,000 km (1.00 [0.97, 1.05]). On `dev` at 7 d
  the MLP is worse overall (1.23 [1.14, 1.30]), mostly at 600-800 km (1.10 [1.00, 1.19]).
  Read with the truth caveat above: on this batch much of what the network learned at
  long horizons above 600 km is SGP4's B* term, which a drag-free SGP4 removes for free.
- **The constant-drift baseline barely helps.** The median rate is better than SGP4
  only at 7 d (22.2 against 29.6 km, all windows) and worse at short horizons, where a
  linear drift overshoots a residual that grows faster than linearly. The quadratic
  extra tracks SGP4 at short horizons and is a little better from 1 d (26.0 km at 7 d).
  After the fitted start, the residual is not a constant drift.
- **The scaling sets which rows the network serves.** `raw_km` and `horizon_norm`
  leave high orbits worse than SGP4 (at 1,200-2,000 km and 7 d, 3.7 and 25 km against
  0.77 km; `raw_km` is worse than SGP4 at 1 h in every band), because the low band's
  large residuals dominate the loss. `band_horizon` is best at 1 h (0.004 km against
  0.012 for `asinh`, all windows); from 1 d on `asinh` is best, or within the intervals
  of the best, in every band, except at 7 d in 250-400 km and 400-600 km, where `raw_km`
  leads (188 and 13 km against 225 and 15 km) with overlapping intervals. With the clip,
  `asinh` makes the fewest windows worse than SGP4: 2.7% at 7 d on `dev_time`, against
  11% for `band_horizon`, 20% for `raw_km` and 49% for `horizon_norm`.
- **The clip, global against per band and horizon** (saved predictions of the 12
  scaling runs and the 12 learning-curve runs, both clips fitted on each run's fitting
  part). For `asinh` at full size neither clip changes a median at 1 h, 1 d or 7 d on
  either set. Both remove the `sinh` blow-ups: the largest 7-day norm on `dev` falls from
  2.8e8 km (seed mean) to 1.7e4 km, on `dev_time` from 1.5e5 to 6.9e3 km, against
  5.0e4 and 2.0e4 km for SGP4. The per-cell clip also trims short-horizon tails the
  global one can't reach (largest 1-hour norm on `dev` 2.35 against 4.4 km; at 7 d,
  600-800 km, 485 against 548 km) and is better in 310 of 2,324 reported cells and worse
  in 2, each by under 3%. For the other scalings it matters much more: `raw_km`'s 1-hour
  median falls from 2.05 to 0.51 km, `horizon_norm`'s 7-day median from 26 to 17 km. Its
  hazard is sparse cells: trained on 5,000 windows, it is worse than the global clip in
  72 cells (largest norms up to 26% higher), where a narrow cell range clips a genuine
  extreme. The default stays `global` until the choice is made; the per-cell clip is the
  candidate, to be rechecked on the regenerated batch.
- **dev against dev_time.** As a ratio to SGP4 on the same windows, `asinh` (clipped)
  leaves 4.9% of SGP4's 7-day median error on both sets, and 16% on `dev` against 12%
  on `dev_time` at 1 d. These medians show no sign of the date memorisation the time
  blocks guard against. The sets differ in population (the rise and maximum blocks hold
  most of the `dev_time` windows), so raw values are not comparable across them.
- **Learning curve** (`asinh`, nested subsets of 5,000, 10,000, 25,000 and 38,076 train
  windows, three seeds; paired ratios of the clipped medians on the same object
  resamples). From 10,000 to 25,000 windows, `dev_time` 7-day error falls by a third
  (ratio 0.63 [0.61, 0.68]). From 25,000 to 38,076 it is flat at 1 d (1.00 [0.98, 1.02])
  and still falling slowly at 7 d (0.92 [0.87, 0.96]), mostly at 400-800 km; 250-400 km
  is too noisy to say (0.90 [0.72, 1.61]). The top point is possibly undertrained: one of
  its three seeds stopped at the 100,000-step cap (as did one seed at 25,000), which
  would understate the gain. The intervals reflect object resampling only: the spread
  over seeds at 25,000 windows (sd 0.43 km on 1.59 km at 7 d) is of the same size as the
  change. `dev` shows the same pattern (0.93 [0.90, 0.96] at 7 d). Either clip gives the
  same ratios to two decimals. The curve is to be rerun on the regenerated batch with the
  200,000-step cap.
- **Limits.** One batch, made with a truth drag rule since replaced; one network size,
  one recipe, three seeds; early stopping on a loss in each scaling's own space, so the
  scalings also differ in what stopping optimised. The clips and the B* = 0 baseline were
  scored after training, on predictions already saved. `dev_time` is small (4,987
  windows, 253 at 250-400 km) and is expected to read a little better than test (Splits).

## Screening and metrics

Engine, classical filters and metric functions: `src/orbit_correction/screening.py`, tested
on synthetic encounters with known answers (`tests/test_screening.py`) and checked against
an external answer key (the Aerospace / Department of Commerce test set, below). The
screening comparison itself (truth vs SGP4 vs corrected vs classical filters) has not been
run yet.

**Event.** A local minimum of the range between two objects, with miss distance within the
threshold at its TCA and TCA inside the window. A pair can have several events; a pair
inside the threshold at the window edge with its range still falling has none there. This
is the Aerospace / Department of Commerce test-set definition. Pairs are unordered.

**Threshold.** Truth screens use the truth threshold (5 km headline; 1 and 10 km
sensitivity). Cheap screens use truth threshold + pad(tau), with tau the time from the
screening epoch to TCA. The engine takes the threshold as a function of tau, through a
two-method volume interface that an RTN volume could implement later without changing the
event table. The pad rule is open.

**Engine.** Cubic Hermite interpolation of each trajectory's 60 s states. k-d tree candidate
search at two sub-samples per interval, with search radius = local threshold + V h/4 + 1 m.
V bounds the relative speed on the intervals next to the sub-sample. It comes from the
interpolant, not from orbital physics: each object's interpolated velocity on an interval
is a quadratic Bezier curve with control points v_k, 3 (r_k+1 - r_k)/h - v_k - v_k+1 and
v_k+1, so its speed is at most the largest of their norms, and V is the sum of the two
largest such bounds over all objects (about 15 km/s in LEO). The bound holds for any state
sequence, including states whose velocities don't match their positions. Any minimum is
within h/4 of a sub-sample and a pair closes at most V h/4 in that time, so no
between-sample minimum of the interpolated motion under the threshold is skipped, at any
relative speed. The threshold must not peak between sub-samples (constants, ramps and steps
are safe); a narrow bump between two sub-samples can lose the event under it. Each
candidate interval gets a convex-hull lower bound on its range; survivors have their range
minima located from sign changes of the degree-5 range-rate polynomial (16-point bracket,
bisection). Accuracy at 60 s sampling: straight-line encounters exact; 40 random LEO
encounters (e <= 0.05) within 7 us in TCA and 2.6 cm in miss distance of a dense
minimisation of the closed-form range. Limit: a range minimum within 3.75 s of a range
maximum (near-zero relative speed) can be missed.

An independent review compared the engine with a dense brute-force screen (1 s sampling,
every pair, no k-d tree or speed bound) on 10 synthetic catalogs and 10 threshold shapes:
111,322 of 111,322 events matched, none unmatched on either side. After the change to the
speed bound, three of those catalogs were rerun (8,233 events, all matched) and the event
tables were unchanged. A smaller version of the check (40 objects, 1 day, ramped threshold)
is a committed test.

**Classical filters** (Hoots, Crawford and Roehrich 1984, as described by Woodburn,
Coppola and Stoner 2009 and Alfano and Finkleman 2013; the 1984 paper itself was not
read). All work from orbital elements, with a distance pad each:

- Apogee/perigee: prune when the radial shells are further apart than threshold + pad.
  Perigee and apogee from elements (one or more epochs) or from the sampled radius of each
  trajectory.
- Orbit path: prune when the minimum distance between the orbit ellipses exceeds
  threshold + pad at every sample time (Newton iteration from the two relative-node
  points). Pairs are kept without a distance when they are near-coplanar (under 0.057 deg)
  or when sin I < 1.5 (e1 + e2). In that regime Newton from the nodes can settle on a
  local minimum and overstate the distance by hundreds of km. In a sweep against a global
  search over about 5,700 LEO pairs it did so only below sin I / (e1 + e2) = 0.83.
- Time filter: prune when the times each object spends within threshold + pad of the
  other's orbit plane, near the same relative node, never overlap. Windows come from
  Kepler's equation with J2 secular rates. The geometry is recomputed from the same
  elements every hour and held fixed in between (it is not checked against the
  trajectory), and a time pad widens the windows.

What the filters lose when the elements describe the motion exactly:

- With pure two-body motion, none of the three loses an encounter at zero pad.
- With J2 secular drift, over 7 days, the orbit-path filter (sampled at the start, middle
  and end) and the time filter (3,600 s segments) both lose a few encounters at zero pad,
  because the geometry moves between samples or within a segment. The review found, for
  example, 1 of 33 events at 5 km on this project's generator for each, and 16 of 67
  (orbit path) and 7 of 67 (time filter) at 5 km on a 60 km thick shell with e <= 0.02
  (rerun with the current code: same counts). Some orbit-path losses remain at a 30 km
  pad; the time-filter losses went away with 2-10 km of distance pad or a 10 s time pad.
- The committed test of exact elements covers 1 day only; it is a check of the
  geometry, not a lossless guarantee.

Misses from what the elements leave out come on top of these. The tests document one per
filter (drag decay for apogee/perigee and orbit path, drag-driven timing drift for the
time filter). Pads are an open decision.

**Metrics.** Event recall (reference events matched one to one by a candidate event of the
same pair with |dTCA| <= a tolerance) and pair recall (reference pairs with at least one
matched event); false alarms per event and per pair; recall for reference events with
TCA within 1, 3 and 7 days; for filters, event and pair recall (an event survives if its
pair does) and the fraction of pairs pruned; wall-clock cost of each run. The headline
counting rule and the TCA tolerance are open decisions.

**Scaling** (synthetic LEO catalog, two-body plus J2 secular motion, 7 days at 60 s, one
process, Intel Core Ultra 9 275HX, 24 logical CPUs; `scripts/benchmark_screening.py`). Run
with the control-polygon speed bound on a nearly idle machine (1-minute load 0.1-0.9):

| Objects | Threshold | Engine wall time | Peak memory | Events |
|---|---|---|---|---|
| 500 | 5 km | 5.3 s | 657 MiB | 103 |
| 500 | 5 km + (1 + 6 km/day x tau) | 5.3 s | 658 MiB | 3,722 |
| 2,000 | 5 km | 28.0 s | 1,475 MiB (1,077 MiB of it the trajectories) | 1,702 |
| 2,000 | 5 km + (1 + 6 km/day x tau) | 28.3 s | 1,474 MiB | 57,938 |

The engine is single-threaded (CPU time about equal to wall time). Event counts match the
runs with the previous speed bound, which took 4-5 s and 31-49 s with other jobs running
(1-minute load 5-13); the new bound lists 9% fewer candidate intervals at 2,000 objects.

At 2,000 objects the classical filters as implemented (numpy) took 0.1-0.4 s (apogee/
perigee), 42-71 s (orbit path, on the pairs apogee/perigee kept) and 123-150 s (time filter,
on the pairs orbit path kept), longer than the engine itself. Their compute cost reflects
this implementation, not an optimised one. Engine cost grows roughly as n^2 at this size;
trajectory memory is 0.565 MB (0.538 MiB) per object per 7-day set, time arrays included
(1.13 GB for 2,000 objects).

**External check: the Aerospace / Department of Commerce test set.** The Aerospace
Corporation and the Department of Commerce released a conjunction-assessment verification
set (Auman, Murphy and George, user's guide March 2026; CC0-1.0). It contains OCM
ephemerides of 26,811 objects for the first week of January 2025, and an answer key from
Aerospace's CSieve tool: 913,330 events from an all-vs-all screen with a 10 km sphere,
2025-01-01T12:00 to 2025-01-08T12:00 UTC. The sphere applies to miss distance alone. The
0.5 m hard-body radius is used only for collision probability. The guide's event
definition is this engine's: a local range minimum within the volume, with TCA inside
the window. `scripts/compare_aerospace_testset.py` runs `screen` on the set's own
ephemerides and compares the events with the key. Neither side uses the other's code or
this project's propagators, so this checks the engine alone.

- *Subset* (seed 20261124, hash sampling per object, so it was applied while the 22 GB
  archive streamed past once):
  - **main:** 10% of the TLE-derived objects whose first state has a two-body
    semimajor-axis altitude of 500-600 km. That gives 550 objects, all covering the whole
    window on a single 60 s grid.
  - **maneuver:** the 87 purpose-built maneuvering ephemerides and victims (IDs
    90006-90190). Most have three TRAJ blocks (coast, finite burn, coast), and many start
    or stop inside the window.
  - **fictitious:** the 9 purpose-built fictitious objects (IDs 99000-99008) and the 81
    objects the key pairs them with.

  Each group is screened among itself, and the key is restricted to rows with both files
  in the group. That restriction is valid because a sphere is pair-local. Objects with
  partial spans are screened on each pair's USEABLE overlap. All 727 files matched the
  archive's own MD5 list. None failed the guide's 14-day OD-epoch rule.
- *Reading* (`scripts/aerospace_ocm.py`):
  - **Time:** UTC to TT is TT - UTC = 69.184 s. No leap second falls in the window, and
    the reader refuses a block that spans one.
  - **Frame:** EME2000 to GCRF uses the constant IAU 2006 frame bias (0.0230 arcsec,
    about 0.8 m at LEO radius). A rotation cannot change any range.
  - **Resampling:** onto a uniform TT grid, at 60 s over the window, and at the largest
    step of at most 60 s that spans a partial overlap exactly. The interpolant is
    8-point Lagrange on positions, with velocity from its derivative. On held-back
    samples its error is 2.8 mm median and 8 mm maximum in the main group, and 2 mm
    median in the maneuver group. The worst cases are a 1.6 m maximum in the maneuver
    group and 213 m in one fictitious-group file whose single TRAJ block contains a
    maneuver.
- *Result:* every event matched, in both directions, at a 1 s TCA tolerance:

  | Group | Objects | Key events | Matched | Key only | Engine only | TCA diff., max | Miss diff., median / p95 / max |
  |---|---|---|---|---|---|---|---|
  | main | 550 | 3,815 | 3,815 | 0 | 0 | 0.44 ms | 0.7 mm / 3.7 mm / 25 mm |
  | maneuver | 87 | 111 | 111 | 0 | 0 | 86 ms | 0.3 mm / 10 mm / 0.33 m |
  | fictitious | 90 | 237 | 237 | 0 | 0 | 24 ms | 2.4 mm / 0.10 m / 0.39 m |

  There are no unmatched events, so none needed explaining. Two checks of the check:
  - The key's own J2000 states at its TCAs match the files resampled there to 2-4 mm
    (median). That is a test of the time and frame handling that involves no screening.
  - A dense re-check finds the range minimum straight from the file samples, without the
    60 s grid. It agrees with the key to 0.2 mm (median) in the main group.

  The engine's relative speeds differ from the key's by 14 mm/s (median) in the main
  group and up to 15 m/s in the maneuver group. The key's velocities are the files' own,
  and those are not the derivatives of the files' positions (next point).
- *Velocities in the files are not the derivatives of their positions:* by 16 mm/s
  (median; up to 0.37 m/s) in the TLE-derived files and 4.6 m/s (median; up to 9.5 m/s)
  in the maneuvering ones. SGP4 itself shows 5-55 mm/s on the project's fixture objects.
  The engine's cubic Hermite uses velocities between grid points.
  - Rerun with the files' velocities (`--velocity file`), the main group still matches
    3,815 of 3,815, but miss differences grow to 2 cm median (0.45 m maximum).
  - In the maneuver group, miss differences reach 54 m, and one key event (9.988 km) is
    lost: the engine's grid puts that minimum just above 10 km.

  For screening SGP4 or corrected trajectories, this means between-sample accuracy
  depends on how consistent their velocities are with their positions.
- *Limits:*
  - **What the agreement shows:** the two tools find the same range minima of the same
    sampled motion. It says nothing about the physical encounters.
  - **Coverage:** one altitude band of TLE-derived objects and two purpose-built groups.
    Not covered: the historical-CDM objects (95000-95407; a sample would need thousands
    of partners), Osiris-REx, the candidate maneuver OCMs of 43476, and the SFSH
    rectangular-volume key.
  - **The threshold edge is barely exercised:** only 6 key events in the subset lie
    within 10 m of 10 km, all in the main group, and all matched.
  - **Unknowns:** CSieve's interpolation method is not documented, and the guide states
    that its key may not be exhaustive.

Implemented here vs library: the k-d tree is `scipy.spatial.cKDTree` and tables are
pyarrow. Interpolation, search bound, minimum finding, element conversions, filters and
metrics are this project's code, written with AI assistance and checked by the tests above.

**Third pool and first-batch sample (exploratory, 2026-11-27; counts only, no generation run)**, with the spike rule (`pool_v3`, sample `first_batch`):
- **Pool:** the spike rule skips 894 sets for the SMA-rise rule, 360 for the SMA-drop rule and 319 for the inclination rule (all stay in the pool). Objects dropped: SMA rise 770 (1,357 in `pool_v2`), SMA drop 426 (319), inclination jump 264 (397). The SMA-drop count rises because 107 objects the SMA-rise rule used to drop now reach it and trip it. The filters keep 56.6 M sets of 18,486 objects (`pool_v2`: 54.7 M, 17,873); no object kept in `pool_v2` is dropped.
- **Sample:** 50,000 train and dev windows on 14,636 objects (every eligible object), in rounds 1-4 (14,636 / 14,397 / 14,242 / 6,725 windows). It contains all 5,000 `pilot_v2` windows, every one in round 1.

**Fourth pool and first-batch sample (exploratory, 2026-11-27; counts only, no generation run)**, with the SMA-drop spike rule's rising leg tested against the floor alone (`pool_v4`, sample `first_batch_v4`):
- **Pool:** objects dropped: SMA rise 770 (unchanged), SMA drop 352 (426 in `pool_v3`), inclination jump 266 (264). The filters keep 57.0 M sets of 18,558 objects (`pool_v3`: 56.6 M, 18,486): 72 objects more (38 PAY, 17 R/B, 17 DEB), none lost.
- **Sample:** 50,000 train and dev windows on 14,690 objects (every eligible object), in rounds 1-4 (14,690 / 14,451 / 14,295 / 6,564 windows). It shares 49,808 windows with `first_batch` and contains all 5,000 `pilot_v2` windows, every one in round 1. Its daily-Ap subsample is the same 200 windows as `first_batch`'s.

**Fifth pool and first-batch sample (exploratory, 2026-11-28; counts only, no generation run)**, relabeled under the time blocks and the 41-day embargoes (`pool_v5`, sample `first_batch_v5`):
- **Pool:** the same 57.0 M element sets of 18,558 objects as `pool_v4` (every column but `split` identical; filters unchanged). Rows by label (`pool_v4` in brackets): train 26.9 M (34.5 M), dev 4.85 M (6.21 M), dev_time 0.62 M on 1,988 objects (none), excluded 9.09 M (0.83 M). Newly excluded train rows: 3.41 M inside a block, 3.68 M in a block's embargo, 0.43 M in the embargo before the cutoff; dev rows: 0.66 M in a block's embargo, 0.08 M before the cutoff. Held-out labels (test, reserved_object, reserved_time) are unchanged. An independent recomputation of the rule agrees on every row.
- **Sample:** 50,000 windows on 14,033 objects (every eligible object): 38,156 train, 6,844 dev and 5,000 dev_time (every tenth position). dev_time by block: 770 (2016), 892 (2019), 2,035 (2022) and 1,303 (2024); each block sits in one solar bin, so dev_time's `<90` sfu windows all come from 2019 and its `>=150` sfu windows all from 2024. Latest start 2024-11-13, so every window ends at least 41 days before the cutoff. No validation object, no window inside an event window, a block's embargo or the cutoff embargo, and spacing at least 7 days per object over all labels. It shares 36,382 windows with `first_batch_v4` and contains 3,689 of the 5,000 `pilot_v2` windows.

## Limitations

- **Calibrated drag is model-world.** Truth's A/m is set at the epoch from B* through SGP4's
  density model, so truth inherits B*'s errors, multiplied by k (up to about 135 at high
  altitude, where tracking barely constrains drag); a few calibrated A/m values are
  implausible for the object (flagged, see Truth propagation). After the epoch truth
  follows NRLMSISE-00, so the drag part of the target measures NRLMSISE-00 against SGP4's
  power law over the window, not real decay.
- **Hindsight selection.** The non-maneuvering set is defined with hindsight over the whole
  2015-2025 history, the test period included, and payloads by their SATCAT status of
  2026-11-23. An operator could apply the history rules only up to the screening date. In
  the fourth pool, 47 objects are excluded only by element sets at or after the cutoff, 10 of
  them held out (498 test-eligible element sets before their first trip). Truth is
  propagated from each element set, so a later maneuver doesn't change a window's target;
  the effect is on which objects are in. Results describe objects with no detected maneuver
  or unexplained jump anywhere in 2015-2025.
- **History rules judge out-of-regime sets.** The element-history rules compare all of an
  object's element sets, including sets the row rules reject (B* outside (0, 0.01], perigee
  below 250 km, apogee above 2,000 km). In the fourth pool 612 of the 1,388 objects they drop
  have no trip between two in-regime sets. Negative B* often accompanies real orbit raising,
  so many are probably genuine maneuvers; trips on sets in terminal decay (perigee below
  250 km) are probably noise, and remove objects about to re-enter, in the test period too.
  Not changed.
- **Unseen objects are unseen IDs.** Most held-out objects have siblings from the same
  launch or breakup in training (see Splits for the declared no-sibling stratum).
- **dev_time is small and close to its edges.** Four quarters of development-role objects
  (15% of the non-held-out objects). A `dev_time` window near a block's start averages
  centred-mean F10.7 days just before the block that training targets ending 41 days
  earlier also average; the embargo keeps block-period flux out of training targets, not
  pre-block flux out of `dev_time` targets. About 22% of the day-weights behind `dev_time`
  targets fall outside the blocks, against about 3% for a year of test (see Splits), so
  `dev_time` error is expected to read a little better than test error.
- **Fixtures** include held-out objects and are used only for code checks (see Residual
  dataset).
