"""Worked example. Every input below is illustrative, not a market quote."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bondval import mbs  # noqa: E402
from bondval.bond import Bond  # noqa: E402
from bondval.curve import SpotCurve  # noqa: E402
from bondval.embedded_options import RateTree, effective_risk  # noqa: E402


def main():
    print("1. Option-free bond: 4.50% coupon, 10 years, clean price 97.25")
    bond = Bond(0.045, 10)
    y = bond.ytm(97.25)
    print(f"   Yield {y:.3%} | modified duration {bond.modified_duration(y):.2f} | "
          f"convexity {bond.convexity(y):.1f} | DV01 {bond.dv01(y):.4f}")
    for shock in (-0.01, 0.01):
        actual = bond.dirty_price(y + shock) / bond.dirty_price(y) - 1
        print(f"   {shock * 1e4:+.0f} bp: estimate {bond.price_change_estimate(y, shock):+.2%}, actual {actual:+.2%}")

    print("\n2. Spot curve bootstrapped from illustrative par yields")
    curve = SpotCurve.from_par_yields([0.5, 1, 2, 3, 5, 7, 10], [0.040, 0.041, 0.042, 0.043, 0.045, 0.046, 0.047])
    for tenor in (1, 2, 5, 10):
        i = tenor * 2 - 1
        print(f"   {tenor:>2}y  spot {curve.spot_rates[i]:.3%}  six-month forward {curve.forward_rates[i]:.3%}")
    print(f"   Z-spread of the bond at 97.25: {curve.z_spread(bond, 97.25) * 1e4:.0f} bp")

    print("\n3. Agency-style bond: 5.00% coupon, 10 years, callable at par from year 3, 15% volatility")
    agency, calls = Bond(0.05, 10), {t / 2: 100 for t in range(6, 20)}
    tree = RateTree(curve, 0.15)
    straight, callable_ = tree.price(agency), tree.price(agency, call_schedule=calls)
    print(f"   Option-free {straight:.2f} | callable {callable_:.2f} | call option {straight - callable_:.2f}")
    for label, schedule in (("Option-free", None), ("Callable", calls)):
        risk = effective_risk(curve, 0.15, agency, call_schedule=schedule)
        print(f"   {label:<12} effective duration {risk['effective_duration']:.2f}, "
              f"effective convexity {risk['effective_convexity']:.0f}")
    print(f"   OAS of the callable at 97.75: {tree.oas(agency, 97.75, call_schedule=calls) * 1e4:.0f} bp")

    print("\n4. 30-year pass-through: 6.00% coupon, 6.50% WAC, priced at a 5.50% cash flow yield")
    for speed in (100, 200, 400):
        flows = mbs.cash_flows(1e6, 0.065, 0.06, 360, psa=speed)
        print(f"   {speed} PSA: price {mbs.price(flows, 0.055, 1e6):.2f}, "
              f"average life {mbs.weighted_average_life(flows):.1f} years")


if __name__ == "__main__":
    main()
