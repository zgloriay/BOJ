This is a standalone diagnostic replacement for Ryan's config.py. Copy config.py from this directory beside model.py in a local checkout of ryan15359350604-hue/BOJ. It exports the three names already imported by app.py; it needs no CSV or network at runtime. It freezes the 2000–2026 calibration snapshot from Gloria's main branch. Update the snapshot explicitly after re-estimating.

For a zero-shock check, run this from that checkout:
`python -c "from config import get_baseline; from model import solve, baseline_checks; p=get_baseline(); e=solve(p); print(e,baseline_checks(p,e))"`

This is not a validated Japan equilibrium. The historical estimates and reference-quarter observations do not jointly clear all equations at the targets. In particular, at P=M=Y=1 the LM equation alone implies i=lambda-1=-0.11094 instead of 0.00182. The zero-shock joint solution gives Y=1.11260 and quarterly i=-0.22978. Reconcile the baseline moment targets and structural assumptions before presenting shock results. Changing only lambda cannot guarantee IS or price-setting fit.
