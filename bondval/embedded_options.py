"""Callable and putable bonds on a calibrated binomial interest rate tree.

The short rate is lognormal with constant volatility. At each step the tree is
solved so that it reprices the zero-coupon curve exactly, which makes the
option-free value from the tree equal to the value from the curve.
"""

import numpy as np
from scipy.optimize import brentq

from .bond import Bond
from .curve import SpotCurve


class RateTree:
    """Recombining lognormal short-rate tree calibrated to a spot curve."""

    def __init__(self, curve: SpotCurve, volatility: float):
        if volatility < 0:
            raise ValueError("volatility cannot be negative")
        self.freq = curve.freq
        self.rates = []
        spacing = np.exp(2 * volatility / np.sqrt(curve.freq))
        state_prices = np.array([1.0])  # value today of 1 paid in each node
        for step, target in enumerate(curve.df):
            shape = spacing ** np.arange(step + 1)

            def mispricing(low, shape=shape, prices=state_prices, target=target):
                return np.sum(prices / (1 + low * shape / self.freq)) - target

            low = brentq(mispricing, 1e-12, 5.0, xtol=1e-16, rtol=1e-14)
            rates = low * shape
            self.rates.append(rates)
            flow = 0.5 * state_prices / (1 + rates / self.freq)
            state_prices = np.append(flow, 0.0) + np.append(0.0, flow)

    def price(self, bond: Bond, call_schedule=None, put_schedule=None, spread: float = 0.0) -> float:
        """Value a bond by backward induction.

        Schedules map years from today to the exercise price per 100 face, for
        example {3.0: 100, 3.5: 100}. Exercise takes place on coupon dates,
        after the coupon is paid.
        """
        calls = {round(t * self.freq): k for t, k in (call_schedule or {}).items()}
        puts = {round(t * self.freq): k for t, k in (put_schedule or {}).items()}
        n = len(bond.cash_flows)
        if bond.freq != self.freq or n > len(self.rates) or bond.accrued_fraction:
            raise ValueError("bond must settle on a coupon date and fit the tree")
        coupon = bond.face * bond.coupon / bond.freq
        values = np.full(n + 1, bond.face)  # ex-coupon value at maturity
        for step in range(n - 1, -1, -1):
            expected = 0.5 * (values[1:] + values[:-1]) + coupon
            values = expected / (1 + (self.rates[step] + spread) / self.freq)
            if step in calls:
                values = np.minimum(values, calls[step])
            if step in puts:
                values = np.maximum(values, puts[step])
        return float(values[0])

    def oas(self, bond: Bond, market_price: float, call_schedule=None, put_schedule=None) -> float:
        """Option-adjusted spread: added to every rate to match the price."""
        return brentq(
            lambda s: self.price(bond, call_schedule, put_schedule, s) - market_price, -0.05, 1.0, xtol=1e-12
        )


def effective_risk(curve: SpotCurve, volatility: float, bond: Bond, call_schedule=None,
                   put_schedule=None, spread: float = 0.0, shift: float = 0.0025) -> dict:
    """Effective duration and convexity from parallel curve shifts at constant OAS."""
    def value(move):
        return RateTree(curve.shifted(move), volatility).price(bond, call_schedule, put_schedule, spread)

    base, up, down = value(0.0), value(shift), value(-shift)
    return {
        "price": base,
        "effective_duration": (down - up) / (2 * base * shift),
        "effective_convexity": (down + up - 2 * base) / (base * shift**2),
    }
