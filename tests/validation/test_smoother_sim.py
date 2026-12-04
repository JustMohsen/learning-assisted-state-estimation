"""RTS smoother on a simulated session (WP6): at least as accurate as the filter, consistent."""

import datetime as dt
from dataclasses import replace

import numpy as np

from lase.data.calibration import load_calibration
from lase.evaluation.consistency import position_nees
from lase.evaluation.estimate import reference_samples
from lase.evaluation.metrics import compute_errors
from lase.filter.params import FilterConfig, FilterParams
from lase.filter.runner import initial_condition_from_reference, run_filter
from lase.filter.smoother import SegmentSmoother
from lase.filter.validation import match_scenario
from lase.sim.config import load_scenario
from lase.sim.simulate import simulate_session

DATE = dt.date(2013, 1, 10)


def test_smoother_beats_the_filter_on_the_matched_scenario() -> None:
    sim_cfg = load_scenario("matched")
    cfg = match_scenario(FilterConfig(), sim_cfg)
    run = simulate_session(DATE, sim_cfg)
    params = replace(
        FilterParams.build(load_calibration(), cfg), wheel_scale=run.truth.wheel_speed_scale
    )
    ic = initial_condition_from_reference(run.reference)
    t0 = ic.t_us + 60_000_000  # after the start transient
    seg = (t0, t0 + 300_000_000)
    sm = SegmentSmoother([seg], l_imu=params.l_imu.numpy())
    run_filter(run.streams, ic, cfg, params, t_end_us=seg[1] + 1_000_000, recorder=sm)
    (s,) = sm.finish()
    # compare where the smoother has future data: the first 4 of the 5 minutes
    ref = reference_samples(run.reference, "dense", t_window=(seg[0], seg[0] + 240_000_000))
    ef, es = compute_errors(s.filtered, ref), compute_errors(s.smoothed, ref)
    rf = np.sqrt(np.nanmean(ef.pos_err_norm**2))
    rs = np.sqrt(np.nanmean(es.pos_err_norm**2))
    assert rs < 0.9 * rf, (rs, rf)
    nees = position_nees(s.smoothed, es)
    assert 0.5 < nees.mean < 4.0, nees
