"""Spot curve bootstrapped from par yields, with forwards and Z-spread."""

import numpy as np
from scipy.optimize import brentq

from .bond import Bond


class SpotCurve:
    """Discount factors on an evenly spaced coupon grid.

    Zero rates are quoted with `freq` compounding periods a year.
    """

    def __init__(self, discount_factors, freq: int = 2):
        self.df = np.asarray(discount_factors, dtype=float)
        self.freq = freq
        if self.df.ndim != 1 or len(self.df) == 0 or np.any(self.df <= 0):
            raise ValueError("discount factors must be a non-empty list of positive numbers")

    @classmethod
    def from_par_yields(cls, tenors, par_yields, freq: int = 2) -> "SpotCurve":
        """Bootstrap from par yields.

        Yields between the quoted tenors are interpolated linearly. That is a
        simplification: production curves use splines or on-the-run bonds.
        """
        tenors, par_yields = np.asarray(tenors, float), np.asarray(par_yields, float)
        if np.any(np.diff(tenors) <= 0):
            raise ValueError("tenors must be increasing")
        grid = np.arange(1, round(tenors[-1] * freq) + 1) / freq
        coupons = np.interp(grid, tenors, par_yields) / freq
        factors = []
        for coupon in coupons:
            # A par bond is worth 1: coupon * sum(df) + (1 + coupon) * df_n = 1
            factors.append((1 - coupon * sum(factors)) / (1 + coupon))
        return cls(factors, freq)

    @property
    def tenors(self) -> np.ndarray:
        return np.arange(1, len(self.df) + 1) / self.freq

    @property
    def spot_rates(self) -> np.ndarray:
        n = np.arange(1, len(self.df) + 1)
        return self.freq * (self.df ** (-1 / n) - 1)

    @property
    def forward_rates(self) -> np.ndarray:
        """One-period forward rates; the first equals the first spot rate."""
        previous = np.concatenate(([1.0], self.df[:-1]))
        return self.freq * (previous / self.df - 1)

    def shifted(self, shift: float) -> "SpotCurve":
        """Curve after a parallel shift in spot rates."""
        n = np.arange(1, len(self.df) + 1)
        return SpotCurve((1 + (self.spot_rates + shift) / self.freq) ** -n, self.freq)

    def price(self, bond: Bond, spread: float = 0.0) -> float:
        """Price a bond off the curve plus a constant spread to spot rates."""
        flows = bond.cash_flows
        if bond.freq != self.freq or len(flows) > len(self.df) or bond.accrued_fraction:
            raise ValueError("bond must settle on a coupon date and match the curve grid")
        curve = self.shifted(spread) if spread else self
        return float(flows @ curve.df[: len(flows)])

    def z_spread(self, bond: Bond, market_price: float) -> float:
        """Constant spread over spot rates that reproduces the market price."""
        return brentq(lambda s: self.price(bond, s) - market_price, -0.05, 1.0, xtol=1e-12)
