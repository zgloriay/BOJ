"""Candidate config for Ryan's app. Copy beside model.py for a local fit test."""
from model import Parameters

BASELINE_LABEL = "Japan historical estimates — diagnostic fit"
BASELINE_PERIOD = "2026 Q1 (quarterly model)"


def get_baseline():
    # Scale output, M2, and the preset price to one at the reference quarter.
    # Investment excludes public capital; G includes consumption and public investment.
    # ESRI chain-volume components give an approximate real spending share.
    return Parameters(
        beta=0.9975, mu=0.65, eta=7.0,  # Ryan's assumed values, not newly estimated
        a1=1.0 / (391.1 / (90 * 16)),
        a2=1.635192527270435, lam=0.8890619513589364, chi=1.8123517447589053,
        money=1.0, p_sticky=1.0, g=(123245.0 + 27720.6) / 597012.4,
        pi_e=0.5946743746348293 / 100,  # quarterly percent -> decimal
    )
