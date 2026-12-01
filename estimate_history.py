"""Historical calibration for Ryan's two-period BOJ model; see HISTORICAL.md."""
import argparse
import csv
import io
import json
import math
import re
import statistics
from pathlib import Path
from zipfile import ZipFile


def quarter(value):
    m = re.fullmatch(r'(\d{4})Q([1-4])', value.upper().strip())
    if m:
        return f'{m[1]}Q{m[2]}'
    y, month, day = map(int, re.split(r'[-/]', value.strip()))
    from datetime import date
    date(y, month, day)
    return f'{y}Q{(month-1)//3+1}'


def load(path):
    if path.suffix.lower() == '.zip':
        with ZipFile(path) as z:
            names = [n for n in z.namelist() if Path(n).name == 'BOJ_Master_Dataset.csv']
            if len(names) != 1:
                raise ValueError('Expected exactly one BOJ_Master_Dataset.csv inside ZIP')
            data = z.read(names[0]).decode('utf-8-sig')
    else:
        data = path.read_text(encoding='utf-8-sig')
    rows = {}
    for row in csv.DictReader(io.StringIO(data)):
        q = quarter(row.pop('Date'))
        if q in rows:
            raise ValueError(f'Duplicate quarter: {q}')
        rows[q] = row
    return rows


def num(row, key, positive=False):
    s = row.get(key)
    if s is None or not s.strip() or s.strip().lower() in {'nan', 'na', 'n/a'}:
        return None
    v = float(s)
    if not math.isfinite(v) or (positive and v <= 0):
        raise ValueError(f'Invalid {key}: {s}')
    return v


def fit(points, transform):
    if len(points) < 2:
        return {'status': 'insufficient data', 'usable_quarters': len(points)}
    b = sum(x*y for _, x, y in points)/sum(x*x for _, x, y in points)
    return dict(estimate=transform(b), slope=b, n=len(points), first=points[0][0],
                last=points[-1][0], regressor_range=[min(x for _,x,_ in points),
                max(x for _,x,_ in points)], rmse=math.sqrt(statistics.mean(
                (y-b*x)**2 for _,x,y in points)))


def estimate(rows, base, eta, end, price):
    if base not in rows or (end and base > end):
        raise ValueError('Reference quarter must exist and be within the estimation cutoff')
    ref = rows[base]
    y0, p0, m0 = [num(ref,k,True) for k in ('Real_GDP',price,'Money_Stock')]
    if y0 is None:
        raise ValueError('Reference Real_GDP required')
    lm, inv = [], []
    qs = sorted(q for q in rows if not end or q <= end)
    for q in qs:
        row = rows[q]
        rate = num(row,'BOJ_Policy_Rate_Proxy')
        if rate is None:
            continue
        i = rate/400  # annual quoted percent, simple quarterly equivalent
        y,p,m,k = [num(row,s,True) for s in ('Real_GDP',price,'Money_Stock','Real_Investment')]
        pi = num(row,'Expected_Inflation_QoQ_pct')
        if 1+i <= 0:
            raise ValueError(f'Invalid gross nominal rate at {q}')
        if all(v is not None for v in (y,p,m,p0,m0)):
            lm.append((q,(y/y0)/(1+i),(m/m0)/(p/p0)))
        if k is not None and pi is not None:
            gross = 1+i-pi/100
            if gross <= 0:
                raise ValueError(f'Invalid gross real rate at {q}')
            inv.append((q,1/gross**2,k/y0))
    c,l = [num(ref,s,True) for s in ('Real_Consumption','Labor_Fraction')]
    if l is not None and l >= 1:
        raise ValueError('Labor_Fraction must be strictly between zero and one')
    if not math.isfinite(eta) or eta <= 1:
        raise ValueError('eta must exceed one')
    def missing(cols):
        return [key for key in cols if not any(num(rows[q],key) is not None for q in qs)]
    return dict(reference=base, first=qs[0], last=qs[-1], quarters=len(qs),
                price_series=price, eta=eta,
                lam={**fit(lm,lambda b:b),'missing_series':missing(['Money_Stock',price,'Real_GDP','BOJ_Policy_Rate_Proxy']),
                     'missing_at_reference':[k for k in ('Money_Stock',price) if num(ref,k) is None]},
                A2={**fit(inv,lambda b:4*math.sqrt(b)), 'missing_series':missing(
                    ['Real_Investment','Expected_Inflation_QoQ_pct','BOJ_Policy_Rate_Proxy'])},
                chi={'estimate':((eta-1)/eta)*(1/l-1)/(c/y0) if c and l else None,
                     'missing_at_reference':[k for k in ('Real_Consumption','Labor_Fraction') if num(ref,k) is None]})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('master', type=Path)
    p.add_argument('--extra', type=Path)
    p.add_argument('--base', default='2026Q1', type=quarter)
    p.add_argument('--end', type=quarter)
    p.add_argument('--eta', type=float, required=True)
    p.add_argument('--price', choices=['CPI','GDP_Deflator'], default='GDP_Deflator')
    a = p.parse_args()
    rows = load(a.master)
    if a.extra:
        for q, extra in load(a.extra).items():
            if q not in rows or set(extra) & set(rows[q]):
                p.error(f'{q}: supplemental date outside master or duplicate column')
            rows[q].update(extra)
    print(json.dumps(estimate(rows,a.base,a.eta,a.end,a.price),indent=2,allow_nan=False))
