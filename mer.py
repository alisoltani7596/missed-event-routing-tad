"""Missed-event routing: windows, f, C, g, taxonomy, S and k(tau)."""
import numpy as np

CONFIG = {
    "beta": 4.0,
    "eps": 1e-12,  # added before every power in S
    "seed": 0,  # RANDOM draw and Oracle tie-break
    "thumos14": {"sec_per_step": 4 / 30, "window": 32, "stride": 16, "tau": 0.90},
    "anet": {"sec_per_step": 16 / 15, "window": 36, "stride": 18, "tau": 0.70},
    # Proposal score floor for the taxonomy (and for g on THUMOS14): the score at which
    # tIoU >= 0.5 event recall first reaches 0.50 (THUMOS14 swept on a 0.04 grid).
    "floor": {"af_thumos14": 0.46, "td_thumos14": 0.46,
              "af_anet": 0.3527032434940338, "td_anet": 0.34171175956726074},
}


def window_starts(T, w, stride):
    """Window start steps; the last window always ends at T."""
    if T <= w:
        return [0] if T > 0 else []
    s = list(range(0, T - w + 1, stride))
    return s if s[-1] == T - w else s + [T - w]


def norm01(x):
    """Per-video min-max normalisation."""
    x = x.astype(np.float32)
    lo, hi = float(x.min()), float(x.max())
    return np.zeros_like(x) if hi - lo <= 1e-12 else (x - lo) / (hi - lo + 1e-8)


def iou(a0, a1, b0, b1):
    """tIoU of segment (a0, a1) against segments (b0, b1)."""
    inter = np.maximum(0.0, np.minimum(a1, b1) - np.maximum(a0, b0))
    union = np.maximum(a1, b1) - np.minimum(a0, b0)
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def step_confidence(t_start, t_end, score, T, sec):
    """Per-step max score of the proposals containing each step; 0 if none."""
    c = np.zeros(T, np.float32)
    for s, e, sc in zip(t_start, t_end, score):
        fs, fe = max(0, int(s / sec)), min(int(e / sec) + 1, T)
        if fs < T and fe > fs:
            c[fs:fe] = np.maximum(c[fs:fe], sc)
    return c


def video_windows(feats, conf, g_start, g_end, data):
    """Per-window (t0, t1, f, C, g) for one video."""
    T = min(len(feats), len(conf))
    fn = norm01(np.linalg.norm(feats.reshape(len(feats), -1).astype(np.float32), axis=-1))
    sec, w = data["sec_per_step"], data["window"]
    rows = []
    for fs in window_starts(T, w, data["stride"]):
        fe = min(fs + w, T)
        t0, t1 = fs * sec, fe * sec
        g = 1.0 - float(iou(t0, t1, g_start, g_end).max()) if len(g_start) else 1.0
        rows.append((t0, t1, float(fn[fs:fe].max()), float(conf[fs:fe].mean()), g))
    return rows


def rho(event, props, class_aware):
    """Max tIoU between a GT event (t0, t1, label) and proposals (t0, t1, label)."""
    t0, t1, label = event
    if class_aware:
        props = props[props[:, 2] == label]
    return float(iou(t0, t1, props[:, 0], props[:, 1]).max()) if len(props) else 0.0


def kind(r):
    """COVERED / BOUNDARY / MISSED from an event's rho."""
    return "COVERED" if r >= 0.5 else "BOUNDARY" if r >= 0.1 else "MISSED"


def score_S(f, C, g):
    """S(x) = f * C * (1 - C)^beta * g."""
    p = lambda x, e: np.power(np.clip(np.asarray(x, np.float64), 0.0, None) + CONFIG["eps"], e)
    return p(f, 1.0) * p(C, 1.0) * p(1.0 - C, CONFIG["beta"]) * p(g, 1.0)


def touched(vid, t0, t1, ev_vid, ev_t0, ev_t1):
    """Per window, the MISSED events it touches (closed intervals)."""
    by_vid = {}
    for i, v in enumerate(ev_vid):
        by_vid.setdefault(v, []).append(i)
    return [[i for i in by_vid.get(v, []) if ev_t1[i] >= a and ev_t0[i] <= b]
            for v, a, b in zip(vid, t0, t1)]


def k_at_tau(score, touches, tau):
    """Smallest k (windows) whose top-k reach recall >= tau over reachable MISSED events."""
    target = int(np.ceil(tau * len({i for t in touches for i in t})))
    seen = set()
    for r, w in enumerate(np.argsort(-score, kind="stable")):
        seen.update(touches[w])
        if len(seen) >= target:
            return r + 1
    return None
