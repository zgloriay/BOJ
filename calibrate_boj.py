"""Run beside textbook_model.py: python calibrate_boj.py path/to/Dataset.zip"""
import argparse
import csv
import io
import math
import zipfile
from pathlib import Path
from dataclasses import replace
from datetime import date
from textbook_model import CourseParameters, solve_course


def read_data(path):
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            matches = [n for n in archive.namelist() if n.endswith("/BOJ_Master_Dataset.csv")]
            if len(matches) != 1:
                raise ValueError("Expected one BOJ_Master_Dataset.csv in archive")
            contents = archive.read(matches[0]).decode("utf-8-sig")
    else:
        contents = path.read_text(encoding="utf-8-sig")
    rows = {}
    for row in csv.DictReader(io.StringIO(contents)):
        y, m, d = map(int, row["Date"].replace("-", "/").split("/"))
        rows[date(y, m, d)] = row
    return rows


def calibrate(rows, when):
    row = rows[when]
    prev = date(when.year - (when.month == 1), (when.month - 4) % 12 + 1, 1)
    # Annual-horizon classroom model observed quarterly. Last quarter's YoY CPI
    # proxies expected annual inflation; it is not a survey expectation.
    expectation = float(rows[prev]["Inflation_YoY"]) / 100
    rate = float(row["BOJ_Policy_Rate_Proxy"]) / 100
    gap = float(row["Output_Gap"]) / 100
    p = CourseParameters(expected_future_pi=expectation)
    target_y = p.y_n * (1 + gap)
    gross = 1 + rate - expectation
    if gross <= 0:
        raise ValueError("Outside IS domain")
    beta = 2 / (16 * (target_y - p.g) * gross**2 - 1)
    price = p.p1 * math.exp(p.price_pc_slope * (target_y - p.y_n))
    lam = (1 + rate) * p.money_supply / (price * target_y)
    fitted = replace(p, beta=beta, lam=lam)
    result = solve_course(fitted)
    if not (math.isclose(result["Y1"], target_y, abs_tol=1e-8)
            and math.isclose(result["i"], rate, abs_tol=1e-8)):
        raise ValueError("Solver failed to reproduce the calibration targets")
    return fitted, rate, gap


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path)
    ap.add_argument("--date", type=date.fromisoformat, default=date(2026, 1, 1),
                    help="Quarter start; default fits Q1 and reserves Q2 for comparison")
    args = ap.parse_args()
    rows = read_data(args.data)
    p, rate, gap = calibrate(rows, args.date)
    print(f"Base {args.date}: beta={p.beta:.7f}, lambda={p.lam:.7f}, expected inflation={100*p.expected_future_pi:.4f}%")
    print("case                 rate (%)    output gap (% of natural output)")
    def show(label, params):
        r = solve_course(params)
        print(f"{label:20s} {100*r['i']:9.4f} {100*r['output_gap']/params.y_n:13.4f}")
    print(f"{'Base observed':20s} {100*rate:9.4f} {100*gap:13.4f}")
    show("App defaults", CourseParameters())
    show("Calibrated", p)
    for t in sorted(k for k in rows if k > args.date):
        prev = date(t.year - (t.month == 1), (t.month - 4) % 12 + 1, 1)
        q = replace(p, expected_future_pi=float(rows[prev]["Inflation_YoY"])/100)
        show(str(t)+" model", q)
        print(f"{str(t)+' observed':20s} {float(rows[t]['BOJ_Policy_Rate_Proxy']):9.4f} {float(rows[t]['Output_Gap']):13.4f}")


if __name__ == "__main__":
    main()
