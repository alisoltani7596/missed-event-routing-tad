"""Build one pack per detector/dataset pair from features, proposals and annotations."""
import argparse
import json
import os
import pickle

import numpy as np

import mer


def load_proposals(path, dtype):
    """Post-NMS proposals per video as rows (t0, t1, label, score)."""
    d = pickle.load(open(path, "rb"))
    vid = np.asarray([str(v) for v in d["video-id"]])
    rows = np.stack([np.asarray(d[k], dtype) for k in ("t-start", "t-end", "label", "score")], 1)
    order = np.argsort(vid, kind="stable")
    names, first = np.unique(vid[order], return_index=True)
    return dict(zip(names, np.split(rows[order], first[1:])))


def load_events(path, dataset):
    """Evaluation videos and their GT events (video, t0, t1, label)."""
    db = json.load(open(path))["database"]
    videos, events = [], []
    for v in sorted(db):
        info = db[v]
        if dataset == "thumos14" and info["subset"] == "test":
            videos.append(v)
            events += [(v, float(a["segment"][0]), float(a["segment"][1]), int(a["label_id"]))
                       for a in info["annotations"]]
        elif dataset == "anet" and info["subset"] == "validation":
            dur, segs = float(info["duration"]), []
            for a in info.get("annotations", []):
                s, e = (min(max(x, 0.0), dur) for x in sorted(map(float, a["segment"])))
                if e > s:
                    segs.append((v, s, e, 0))
            if segs:
                videos.append(v)
                events += segs
    return videos, events


def build(pair, inputs, out):
    """Write <out>/<pair>.npz with the windows, their f, C, g and the MISSED events."""
    det, dataset = pair.split("_")
    data, floor, thumos = mer.CONFIG[dataset], mer.CONFIG["floor"][pair], dataset == "thumos14"
    root = os.path.join(inputs, dataset)
    videos, events = load_events(os.path.join(root, "annotations.json"), dataset)
    # ActivityNet proposals stay float32, as in the evaluation dump the paper used.
    props = load_proposals(os.path.join(root, f"{det}_proposals.pkl"), np.float64 if thumos else np.float32)
    none = np.zeros((0, 4))
    above = {v: p[p[:, 3] >= floor] for v, p in props.items()}
    kinds = [mer.kind(mer.rho((t0, t1, lab), above.get(v, none)[:, :3], thumos)) for v, t0, t1, lab in events]
    # THUMOS14 C comes from the detectors' saved per-step confidence; ActivityNet C from the proposals.
    conf = np.load(os.path.join(root, f"{det}_confidence.npy"), allow_pickle=True).item() if thumos else props
    rows, vids = [], []
    for v in videos:
        path = os.path.join(root, "features", f"{v}.npy" if thumos else f"v_{v}.npy")
        if v not in conf or not os.path.exists(path):
            continue
        feats = np.load(path)
        p = props[v]
        c = conf[v] if thumos else mer.step_confidence(p[:, 0], p[:, 1], p[:, 3], len(feats), data["sec_per_step"])
        gp = above.get(v, none) if thumos else p
        r = mer.video_windows(feats, np.asarray(c, np.float32), gp[:, 0], gp[:, 1], data)
        rows += r
        vids += [v] * len(r)
    t0, t1, f, C, g = (np.asarray(x, np.float32) for x in zip(*rows))
    missed = [e for e, k in zip(events, kinds) if k == "MISSED"]
    np.savez_compressed(os.path.join(out, f"{pair}.npz"), vid=np.asarray(vids), t0=t0, t1=t1, f=f, C=C, g=g,
                        missed_vid=np.asarray([e[0] for e in missed]),
                        missed_t0=np.asarray([e[1] for e in missed], np.float32),
                        missed_t1=np.asarray([e[2] for e in missed], np.float32),
                        n_covered=kinds.count("COVERED"), n_boundary=kinds.count("BOUNDARY"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inputs", default="inputs")
    ap.add_argument("--out", default="packs")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for pair in mer.CONFIG["floor"]:
        build(pair, args.inputs, args.out)
        print("built", pair)
