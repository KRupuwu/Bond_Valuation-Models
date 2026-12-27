"""Agency pass-through MBS cash flows under the PSA prepayment convention."""

import numpy as np
from scipy.optimize import brentq


def psa_cpr(age_months, psa: float = 100.0):
    """Annual prepayment rate: 100 PSA rises 0.2% a month to 6% at month 30."""
    return np.minimum(np.asarray(age_months, dtype=float) / 30, 1.0) * 0.06 * psa / 100


def cpr_to_smm(cpr):
    """Convert an annual prepayment rate to a single monthly mortality rate."""
    return 1 - (1 - np.asarray(cpr)) ** (1 / 12)


def cash_flows(balance: float, wac: float, coupon: float, wam: int, psa: float = 100.0, age: int = 0) -> dict:
    """Project monthly pass-through cash flows.

    wac     weighted average mortgage rate paid by borrowers
    coupon  pass-through rate paid to investors (wac less servicing and guarantee fees)
    wam     weighted average remaining maturity in months
    age     weighted average loan age in months at the start
    """
    smm = cpr_to_smm(psa_cpr(age + np.arange(1, wam + 1), psa))
    if np.any(~np.isfinite(smm)):
        raise ValueError("PSA speed implies an annual prepayment rate above 100%")
    rate = wac / 12
    interest, scheduled, prepaid, balances = (np.zeros(wam) for _ in range(4))
    for m in range(wam):
        remaining = wam - m
        payment = balance * rate / (1 - (1 + rate) ** -remaining) if rate else balance / remaining
        scheduled[m] = min(payment - balance * rate, balance)
        prepaid[m] = (balance - scheduled[m]) * smm[m]
        interest[m] = balance * coupon / 12
        balance -= scheduled[m] + prepaid[m]
        balances[m] = balance
    principal = scheduled + prepaid
    return {"interest": interest, "scheduled": scheduled, "prepaid": prepaid,
            "principal": principal, "total": interest + principal, "balance": balances}


def weighted_average_life(flows: dict) -> float:
    """Average time to receipt of principal, in years."""
    months = np.arange(1, len(flows["principal"]) + 1)
    return float(np.sum(months * flows["principal"]) / flows["principal"].sum() / 12)


def price(flows: dict, annual_yield: float, face: float) -> float:
    """Price per 100 at a nominal annual yield compounded monthly (no payment delay)."""
    months = np.arange(1, len(flows["total"]) + 1)
    return float(np.sum(flows["total"] / (1 + annual_yield / 12) ** months) / face * 100)


def cash_flow_yield(flows: dict, market_price: float, face: float) -> float:
    """Monthly-compounded yield that equates projected cash flows to the price."""
    return brentq(lambda y: price(flows, y, face) - market_price, -0.5, 2.0, xtol=1e-12)


def bond_equivalent_yield(monthly_yield: float) -> float:
    """Convert a monthly-compounded yield to a semiannual bond-equivalent yield."""
    return 2 * ((1 + monthly_yield / 12) ** 6 - 1)
