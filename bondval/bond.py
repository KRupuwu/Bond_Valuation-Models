"""Option-free fixed-rate bonds: price, yield, duration, convexity and DV01.

Conventions: prices are per 100 of face value, rates are decimals, and yields
are bond-equivalent (compounded `freq` times a year). Valuation is on a coupon
date unless `accrued_fraction` is given.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq


@dataclass(frozen=True)
class Bond:
    """A fixed-rate bullet bond.

    coupon            annual coupon rate, for example 0.045
    maturity          years from the last coupon date to maturity
    freq              coupons per year
    accrued_fraction  share of the current coupon period already elapsed
    """

    coupon: float
    maturity: float
    freq: int = 2
    face: float = 100.0
    accrued_fraction: float = 0.0

    def __post_init__(self):
        periods = self.maturity * self.freq
        if periods < 1 or abs(periods - round(periods)) > 1e-9:
            raise ValueError("maturity must be a whole number of coupon periods")
        if not 0 <= self.accrued_fraction < 1:
            raise ValueError("accrued_fraction must be in [0, 1)")

    @property
    def cash_flows(self) -> np.ndarray:
        flows = np.full(round(self.maturity * self.freq), self.face * self.coupon / self.freq)
        flows[-1] += self.face
        return flows

    @property
    def periods(self) -> np.ndarray:
        """Coupon periods from settlement to each cash flow."""
        return np.arange(1, len(self.cash_flows) + 1) - self.accrued_fraction

    @property
    def accrued_interest(self) -> float:
        return self.face * self.coupon / self.freq * self.accrued_fraction

    def dirty_price(self, ytm: float) -> float:
        """Full (invoice) price at a given yield."""
        return float(np.sum(self.cash_flows / (1 + ytm / self.freq) ** self.periods))

    def clean_price(self, ytm: float) -> float:
        """Quoted price: full price less accrued interest."""
        return self.dirty_price(ytm) - self.accrued_interest

    def ytm(self, clean_price: float) -> float:
        """Yield to maturity implied by a clean price."""
        if clean_price <= 0:
            raise ValueError("price must be positive")
        return brentq(lambda y: self.clean_price(y) - clean_price, -0.99 * self.freq, 10.0, xtol=1e-12)

    def macaulay_duration(self, ytm: float) -> float:
        """Present-value-weighted time to cash flows, in years."""
        pv = self.cash_flows / (1 + ytm / self.freq) ** self.periods
        return float(np.sum(pv * self.periods) / pv.sum() / self.freq)

    def modified_duration(self, ytm: float) -> float:
        """Percentage price change for a 100 bp yield change, first order."""
        return self.macaulay_duration(ytm) / (1 + ytm / self.freq)

    def convexity(self, ytm: float) -> float:
        """Second derivative of price with respect to yield, divided by price."""
        t = self.periods
        pv = self.cash_flows / (1 + ytm / self.freq) ** t
        return float(np.sum(pv * t * (t + 1)) / (pv.sum() * self.freq**2 * (1 + ytm / self.freq) ** 2))

    def dv01(self, ytm: float) -> float:
        """Price change per 100 face for a one basis point fall in yield."""
        return self.modified_duration(ytm) * self.dirty_price(ytm) * 0.0001

    def price_change_estimate(self, ytm: float, shock: float) -> float:
        """Estimated percentage price change from duration and convexity."""
        return -self.modified_duration(ytm) * shock + 0.5 * self.convexity(ytm) * shock**2
