import numpy as np
import pytest

from bondval import mbs
from bondval.bond import Bond
from bondval.curve import SpotCurve
from bondval.embedded_options import RateTree, effective_risk

TENORS = [0.5, 1, 2, 3, 5, 7, 10]
PAR = [0.040, 0.041, 0.042, 0.043, 0.045, 0.046, 0.047]


@pytest.fixture
def curve():
    return SpotCurve.from_par_yields(TENORS, PAR)


# Bond mathematics
def test_par_bond_prices_at_par():
    assert Bond(0.05, 10).clean_price(0.05) == pytest.approx(100)


def test_known_price():
    # 6% semiannual, 3 years, 5% yield: 3 x annuity(6, 2.5%) + 100 / 1.025^6
    expected = 3 * (1 - 1.025**-6) / 0.025 + 100 / 1.025**6
    assert Bond(0.06, 3).clean_price(0.05) == pytest.approx(expected)


def test_yield_round_trip_between_coupon_dates():
    bond = Bond(0.0375, 7, accrued_fraction=0.4)
    assert bond.ytm(bond.clean_price(0.0512)) == pytest.approx(0.0512)


def test_zero_coupon_duration_equals_maturity():
    assert Bond(0.0, 8).macaulay_duration(0.04) == pytest.approx(8)


def test_duration_and_convexity_match_finite_differences():
    bond, y, h = Bond(0.045, 10), 0.05, 1e-4
    p0, up, down = (bond.dirty_price(y + d) for d in (0, h, -h))
    assert bond.modified_duration(y) == pytest.approx((down - up) / (2 * p0 * h), rel=1e-5)
    assert bond.convexity(y) == pytest.approx((up + down - 2 * p0) / (p0 * h**2), rel=1e-4)
    assert bond.dv01(y) == pytest.approx((down - up) / 2, rel=1e-5)


# Curve
def test_bootstrap_reprices_par_bonds(curve):
    for tenor, rate in zip(TENORS, PAR):
        assert curve.price(Bond(rate, tenor)) == pytest.approx(100)


def test_forwards_compound_to_spot(curve):
    growth = np.cumprod(1 + curve.forward_rates / 2)
    assert growth == pytest.approx(1 / curve.df)


def test_z_spread_round_trip(curve):
    bond = Bond(0.055, 5)
    assert curve.z_spread(bond, curve.price(bond, 0.0125)) == pytest.approx(0.0125)


# Embedded options
def test_tree_matches_curve_for_option_free_bond(curve):
    bond = Bond(0.05, 10)
    assert RateTree(curve, 0.15).price(bond) == pytest.approx(curve.price(bond))


def test_option_values_have_the_right_sign(curve):
    bond, dates = Bond(0.05, 10), {t / 2: 100 for t in range(6, 20)}
    tree = RateTree(curve, 0.15)
    straight = tree.price(bond)
    assert tree.price(bond, call_schedule=dates) < straight < tree.price(bond, put_schedule=dates)


def test_higher_volatility_lowers_callable_value(curve):
    bond, dates = Bond(0.05, 10), {t / 2: 100 for t in range(6, 20)}
    values = [RateTree(curve, v).price(bond, call_schedule=dates) for v in (0.05, 0.15, 0.25)]
    assert values[0] > values[1] > values[2]


def test_oas_round_trip(curve):
    bond, dates = Bond(0.055, 7), {3.0: 100, 5.0: 100}
    tree = RateTree(curve, 0.12)
    target = tree.price(bond, call_schedule=dates, spread=0.008)
    assert tree.oas(bond, target, call_schedule=dates) == pytest.approx(0.008)


def test_callable_has_shorter_duration_and_negative_convexity(curve):
    bond, dates = Bond(0.05, 10), {t / 2: 100 for t in range(2, 20)}
    straight = effective_risk(curve, 0.15, bond)
    callable_ = effective_risk(curve, 0.15, bond, call_schedule=dates)
    assert callable_["effective_duration"] < straight["effective_duration"]
    assert callable_["effective_convexity"] < 0 < straight["effective_convexity"]


# MBS
def test_psa_ramp():
    assert mbs.psa_cpr([1, 15, 30, 200]) == pytest.approx([0.002, 0.03, 0.06, 0.06])
    assert mbs.psa_cpr(30, psa=165) == pytest.approx(0.099)


@pytest.mark.parametrize("speed", [0, 100, 300])
def test_all_principal_is_returned(speed):
    flows = mbs.cash_flows(1e6, 0.065, 0.06, 360, psa=speed)
    assert flows["principal"].sum() == pytest.approx(1e6)
    assert flows["balance"][-1] == pytest.approx(0, abs=1e-4)


def test_price_is_par_when_yield_equals_coupon():
    for speed in (50, 200):
        flows = mbs.cash_flows(1e6, 0.065, 0.06, 360, psa=speed)
        assert mbs.price(flows, 0.06, 1e6) == pytest.approx(100)


def test_faster_prepayment_shortens_life():
    lives = [mbs.weighted_average_life(mbs.cash_flows(1e6, 0.065, 0.06, 360, psa=s)) for s in (0, 100, 300)]
    assert lives[0] > lives[1] > lives[2]


def test_cash_flow_yield_round_trip():
    flows = mbs.cash_flows(1e6, 0.065, 0.06, 348, psa=150, age=12)
    assert mbs.cash_flow_yield(flows, mbs.price(flows, 0.0525, 1e6), 1e6) == pytest.approx(0.0525)


# External benchmark
def test_published_binomial_example():
    """Four-year example from Fabozzi's fixed income textbooks, which apply the
    method of Kalotay, Williams and Fabozzi (1993): 10% volatility, 6.5% annual
    coupon, callable at par from year 1. Published values are 104.643
    option-free and 102.899 callable."""
    curve = SpotCurve.from_par_yields([1, 2, 3, 4], [0.035, 0.042, 0.047, 0.052], freq=1)
    tree, bond = RateTree(curve, 0.10), Bond(0.065, 4, freq=1)
    assert tree.price(bond) == pytest.approx(104.643, abs=0.001)
    assert tree.price(bond, call_schedule={1: 100, 2: 100, 3: 100}) == pytest.approx(102.899, abs=0.001)
