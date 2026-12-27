# Bond Valuation Models

Fixed-income valuation in Python: option-free bonds, spot curves, callable and putable bonds on a calibrated rate tree, and agency MBS cash flows.

| Module | Contents |
|---|---|
| [`bond.py`](bondval/bond.py) | Clean and dirty price, yield to maturity, Macaulay and modified duration, convexity, DV01 |
| [`curve.py`](bondval/curve.py) | Spot curve bootstrapped from par yields, forward rates, Z-spread |
| [`embedded_options.py`](bondval/embedded_options.py) | Binomial tree calibrated to the curve, callable and putable bonds, option-adjusted spread, effective duration and convexity |
| [`mbs.py`](bondval/mbs.py) | PSA prepayment model, pass-through cash flows, average life, cash flow yield |

## Quick start

```bash
git clone https://github.com/KRupuwu/Bond_Valuation_Models.git
cd Bond_Valuation_Models
pip install -r requirements.txt
python examples/demo.py
pytest
```

```python
from bondval.bond import Bond
from bondval.curve import SpotCurve
from bondval.embedded_options import RateTree

curve = SpotCurve.from_par_yields([0.5, 1, 2, 3, 5, 7, 10],
                                  [0.040, 0.041, 0.042, 0.043, 0.045, 0.046, 0.047])
bond = Bond(coupon=0.05, maturity=10)
tree = RateTree(curve, volatility=0.15)
calls = {t / 2: 100 for t in range(6, 20)}   # callable at par from year 3

tree.price(bond)                             # option-free: 102.39
tree.price(bond, call_schedule=calls)        # callable:     98.94
```

Example inputs are illustrative and are not market quotes.

## What the example shows

With the inputs above, the call option is worth 3.44 points to the issuer. It shortens effective duration from 7.82 to 5.55 and turns effective convexity negative, which is why a callable agency bond gains less than a bullet when yields fall.

## Validation

- The rate tree reproduces the four-year callable bond example in Fabozzi's textbooks: 104.643 option-free and 102.899 callable
- An option-free bond has the same value on the tree and on the spot curve
- Duration, convexity and DV01 match finite differences
- The bootstrapped curve reprices every par bond used to build it
- MBS principal is returned in full at every prepayment speed

## Limitations

- The tree is a one-factor lognormal model with constant volatility
- Par yields between quoted tenors are interpolated linearly
- Curve and tree valuation assume settlement on a coupon date
- PSA is a fixed prepayment path and does not respond to rates. MBS option-adjusted spread needs a rate-dependent prepayment model and simulation, which are not included
- MBS prices omit the payment delay

## License

[MIT](LICENSE). For education only; not investment advice.
