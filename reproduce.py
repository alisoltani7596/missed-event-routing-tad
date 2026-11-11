"""Reproduce the S, 1 - C, RANDOM and Oracle rows of Table 1 from the packs."""
import argparse
import os
import sys

import numpy as np

import mer

PAIRS = {"af_thumos14": "AF/THUMOS14", "td_thumos14": "TD/THUMOS14", "af_anet": "AF/ANet-1.3", "td_anet": "TD/ANet-1.3"}
EXPECTED = {
    "Table 1: review budget k(tau), % of windows (lower is better)": {
        "S (ours)": ["26.90", "33.94", "32.41", "32.34"],
        "1 - C": ["70.29", "67.98", "37.44", "35.69"],
        "RANDOM": ["50.35", "50.12", "44.18", "44.50"],
        "Oracle": ["8.93", "11.30", "6.57", "6.50"],
    },
    "Cohorts: windows and GT events per category": {
        "windows |W|": ["20855", "20855", "27909", "27909"],
        "COVERED": ["1981", "1681", "3826", "3826"],
        "BOUNDARY": ["152", "222", "1597", "1605"],
        "MISSED": ["1225", "1455", "2228", "2220"],
        "reachable MISSED %": ["97.5", "95.9", "99.96", "99.95"],
    },
}


def evaluate(path, tau):
    """All Table 1 quantities for one pack."""
    z = np.load(path)
    f, C, g, t0, t1 = (z[k].astype(np.float64) for k in ("f", "C", "g", "t0", "t1"))
    touches = mer.touched(z["vid"], t0, t1, z["missed_vid"], z["missed_t0"].astype(np.float64),
                          z["missed_t1"].astype(np.float64))
    n, n_missed = len(f), len(z["missed_vid"])
    noise = lambda: np.random.default_rng(mer.CONFIG["seed"]).random(n)
    pct = lambda s: 100.0 * mer.k_at_tau(s, touches, tau) / n
    oracle = np.array([len(t) > 0 for t in touches], np.float64) + noise() * 1e-9
    return {"S (ours)": pct(mer.score_S(f, C, g)), "1 - C": pct(1.0 - C), "RANDOM": pct(noise()),
            "Oracle": pct(oracle), "windows |W|": n, "COVERED": int(z["n_covered"]),
            "BOUNDARY": int(z["n_boundary"]), "MISSED": n_missed,
            "reachable MISSED %": 100.0 * len({i for t in touches for i in t}) / n_missed}


def fmt(value, like):
    """Format value with the precision of the expected string."""
    return f"{value:.{len(like.split('.')[1]) if '.' in like else 0}f}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--packs", default="packs")
    ap.add_argument("--check", action="store_true", help="exit non-zero unless every value matches the paper")
    args = ap.parse_args()
    res = [evaluate(os.path.join(args.packs, f"{p}.npz"), mer.CONFIG[p.split("_")[1]]["tau"]) for p in PAIRS]
    failed = 0
    for i, (title, rows) in enumerate(EXPECTED.items()):
        print(("\n" if i else "") + title)
        print(f"{'':20s}" + "".join(f"{h:>13s}" for h in PAIRS.values()))
        for row, want in rows.items():
            got = [fmt(r[row], w) for r, w in zip(res, want)]
            bad = [g != w for g, w in zip(got, want)]
            failed += sum(bad)
            print(f"{row:20s}" + "".join(f"{g + ('*' if b and args.check else ''):>13s}" for g, b in zip(got, bad)))
    if args.check:
        print("check:", "all values match" if not failed else f"{failed} value(s) differ (marked *)")
        sys.exit(1 if failed else 0)
