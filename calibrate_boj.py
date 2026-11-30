"""Calibrate Ryan's two-period structural IS-LM model (one period = one quarter).

Run: python calibrate_boj.py BOJ_Master_Dataset.csv --date 2026-01-01
Dataset.zip also works. With no overrides this is ILLUSTRATIVE: government
and labor shares and literature parameters must be documented before use.
--help lists overrides. Rates supplied by the user are in percent.
"""
import argparse
import csv
import io
import json
import math
from dataclasses import asdict
from datetime import date
from pathlib import Path
from zipfile import ZipFile

from model import Parameters, baseline_checks, solve


def read_rows(path):
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as z:
            names = [n for n in z.namelist() if Path(n).name == "BOJ_Master_Dataset.csv"]
            if len(names) != 1:
                raise ValueError("Expected exactly one BOJ_Master_Dataset.csv")
            data = z.read(names[0]).decode("utf-8-sig")
    else:
        data = path.read_text(encoding="utf-8-sig")
    rows = {}
    for row in csv.DictReader(io.StringIO(data)):
        dt = date(*map(int, row["Date"].replace("/", "-").split("-")))
        if dt in rows:
            raise ValueError(f"Duplicate observation: {dt}")
        rows[dt] = row
    return rows


def quarter_rate(annual_pct):
    """Equivalent quarterly rate; treats the annual quote as effective annual."""
    return math.expm1(math.log1p(annual_pct / 100) / 4)


def calibrate(rows, a):
    t = a.date
    if t not in rows or t.month not in (1, 4, 7, 10) or t.day != 1:
        raise ValueError("Choose an available quarter-start date (YYYY-MM-DD)")
    prev = date(t.year - int(t.month == 1), (t.month - 4) % 12 + 1, 1)
    r = rows[t]
    y = price = 1.0  # Real GDP and CPI indexed to their own base-quarter values.
    y_base, cpi_base = float(r["Real_GDP"]), float(r["CPI"])
    i = quarter_rate(float(r["BOJ_Policy_Rate_Proxy"]))
    if a.expected_annual_pct is None and prev not in rows:
        raise ValueError("Previous quarter missing: supply --expected-annual-pct")
    pi = quarter_rate(float(rows[prev]["Inflation_YoY"]) if a.expected_annual_pct is None
                      else a.expected_annual_pct)
    if not (0 < a.labor_share < 1 and 0 <= a.gov_share < 1 and
            0 < a.beta <= 1 and a.eta > 1 and 0 < a.mu < 1 and a.money > 0
            and y_base > 0 and cpi_base > 0 and 1+i-pi > 0):
        raise ValueError("Invalid structural inputs, baseline indices or gross real rate")
    g = y * a.gov_share
    a1 = y / a.labor_share
    a2 = 4 * (1+i-pi) * math.sqrt(a.beta*(y-g)/(2+a.beta))
    k = (y-g)*a.beta/(2+a.beta)
    c = y-g-k
    p = Parameters(beta=a.beta, eta=a.eta, mu=a.mu, a1=a1, a2=a2,
                   money=a.money, g=g, pi_e=pi, p_sticky=price,
                   lam=a.money*(1+i)/(price*y),
                   chi=(a.eta-1)/a.eta*(a1-y)/c)
    eq = solve(p, reference_y=y)
    errors = baseline_checks(p, eq)
    targets = {"y": y, "i": i, "p": price, "labor": a.labor_share}
    if not all(math.isclose(getattr(eq,key),val,abs_tol=1e-8) for key,val in targets.items()
               ) or not all(abs(v)<1e-8 for v in errors.values()):
        raise ValueError("Equilibrium failed baseline checks")
    return {"date": t.isoformat(), "model_period": "quarter",
            "assumptions": "Default beta, eta, mu are demo values; G/Y and labor are illustrative unless sourced. Money is normalized. Baseline fit is by construction.",
            "expectations_source": "prior-quarter YoY CPI proxy" if a.expected_annual_pct is None else "user supplied annual rate",
            "gdp_index_base": y_base, "cpi_index_base": cpi_base,
            "annual_policy_rate_pct": float(r["BOJ_Policy_Rate_Proxy"]),
            "parameters": asdict(p), "equilibrium_quarterly_decimal_rates": asdict(eq),
            "targets": targets, "residuals": errors}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=Path)
    ap.add_argument("--date", type=date.fromisoformat, default=date(2026,1,1))
    ap.add_argument("--beta", type=float, default=0.9975, help="quarterly discount factor")
    ap.add_argument("--eta", type=float, default=7, help="elasticity (>1)")
    ap.add_argument("--mu", type=float, default=.65, help="sticky share, strictly between 0 and 1")
    ap.add_argument("--gov-share", type=float, default=.10, help="G/GDP as a fraction; illustrative default 0.10")
    ap.add_argument("--labor-share", type=float, default=.50, help="hours / time endowment; illustrative default 0.50")
    ap.add_argument("--money", type=float, default=1, help="normalized nominal money stock")
    ap.add_argument("--expected-annual-pct", type=float, help="override lagged CPI proxy")
    args = ap.parse_args()
    print(json.dumps(calibrate(read_rows(args.data), args), indent=2, allow_nan=False))
