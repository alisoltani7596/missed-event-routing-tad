<div align="center">

# Missed-Event Routing for Temporal Action Detection

Ali Soltaninezhad · Melissa Cote · Alejandro Rico Espinosa · Tunai Porto Marques · Alexandra Branzan Albu

Electrical and Computer Engineering, University of Victoria, Victoria, BC, Canada

**WACV 2027**

[![WACV 2027](https://img.shields.io/badge/WACV-2027-0071E3)](#citation)
[![Packs](https://img.shields.io/badge/packs-v1-5E5CE6)](https://github.com/alisoltani7596/missed-event-routing-tad/releases/tag/v1)
[![License: PolyForm Noncommercial 1.0.0](https://img.shields.io/badge/license-PolyForm_Noncommercial_1.0.0-6E6E73)](LICENSE.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/teaser-dark.gif">
  <img src="assets/teaser.gif" width="800" alt="Schematic example: a detector covers one event, gets the timing of a second wrong and misses a third entirely. The routing score peaks at the missed event, so the reviewer checks those windows first.">
</picture>

</div>

## Overview

A temporal action detector misses some events entirely: none of its outputs overlaps them. When a reviewer can check only a small share of the footage, which windows should they look at to recover those events? We separate missed events from boundary errors and rank windows with a training-free score:

$$S(x) = f(x)\cdot C(x)\,\bigl(1 - C(x)\bigr)^{\beta}\cdot g(x),\qquad \beta = 4$$

| Term | Meaning | Computed as |
|---|---|---|
| $f(x)$ | something is happening | max over the window of the per-video min-max normalized feature L2 norm |
| $C(x)\,(1 - C(x))^{\beta}$ | the detector is unsure | $C(x)$ is the window mean of the per-step max proposal score |
| $g(x)$ | little is covered | $1 -$ max tIoU between the window and the detector's proposals |

Each ground-truth event is COVERED (max tIoU $\rho \ge 0.5$ with the detector's proposals), BOUNDARY ($0.1 \le \rho < 0.5$) or MISSED ($\rho < 0.1$). Only MISSED events are routing targets. The score needs no training and no failure labels.

## Results

Review budget $k(\tau)$, in % of windows, needed to reach missed-event recall $\tau$ (0.90 on THUMOS14, 0.70 on ActivityNet-1.3). Lower is better. These are the rows of Table 1 that this repository reproduces.

| Method | AF/THUMOS14 | TD/THUMOS14 | AF/ANet-1.3 | TD/ANet-1.3 |
|---|:---:|:---:|:---:|:---:|
| **S (ours)** | **26.90** | **33.94** | **32.41** | **32.34** |
| $1 - C(x)$, selective classification | 70.29 | 67.98 | 37.44 | 35.69 |
| Random | 50.35 | 50.12 | 44.18 | 44.50 |
| Oracle (uses ground truth) | 8.93 | 11.30 | 6.57 | 6.50 |

AF = ActionFormer, TD = TriDet. Random is one draw (seed 0). The other Table 1 rows (ablations and supervised routers) are not part of this release.

<details>
<summary>Cohort statistics</summary>

| | AF/THUMOS14 | TD/THUMOS14 | AF/ANet-1.3 | TD/ANet-1.3 |
|---|:---:|:---:|:---:|:---:|
| Windows $\lvert W\rvert$ | 20,855 | 20,855 | 27,909 | 27,909 |
| COVERED events | 1,981 | 1,681 | 3,826 | 3,826 |
| BOUNDARY events | 152 | 222 | 1,597 | 1,605 |
| MISSED events | 1,225 | 1,455 | 2,228 | 2,220 |
| MISSED events touched by a window | 1,194 (97.5%) | 1,395 (95.9%) | 2,227 (99.96%) | 2,219 (99.95%) |

Recall is measured against the MISSED events that at least one window touches.

</details>

## Getting started

```bash
git clone https://github.com/alisoltani7596/missed-event-routing-tad
cd missed-event-routing-tad
pip install -r requirements.txt
```

Download the per-window packs (1 MB) and reproduce the table:

```bash
curl -LO https://github.com/alisoltani7596/missed-event-routing-tad/releases/download/v1/packs_v1.zip
unzip packs_v1.zip -d packs
python reproduce.py --check
```

The SHA-256 of `packs_v1.zip` is `b86c4ad4cf51d0ee3e144b89ccbc828f6673a94a65a15a1c9c5938abbdecf502`. The script prints the results and cohort tables above and ends with `check: all values match`. Each pack holds, per window, the video id, start and end time and f, C and g, plus the MISSED events.

## Rebuild the packs (optional)

Only needed to recompute the packs from detector outputs. Bit-exact rebuilding needs `numpy<2` (tested with 1.26.4).

```bash
python build_packs.py --inputs inputs --out packs
```

| Path under `inputs/` | Contents |
|---|---|
| `thumos14/annotations.json` | THUMOS14 annotations (ActionFormer format, subset "test") |
| `thumos14/features/<video>.npy` | I3D features, 4 frames per step at 30 fps |
| `thumos14/{af,td}_proposals.pkl` | post-NMS test proposals (`video-id`, `t-start`, `t-end`, `label`, `score`) |
| `thumos14/{af,td}_confidence.npy` | per-step confidence: a dict from video to array (max score of the post-NMS segments covering each step) |
| `anet/annotations.json` | ActivityNet-1.3 annotations (TSP-filtered, subset "validation") |
| `anet/features/v_<video>.npy` | TSP features, 16 frames per step at 15 fps |
| `anet/{af,td}_proposals.pkl` | post-NMS validation proposals, before external score fusion |

**Detectors.** All four are our own training runs of [ActionFormer](https://github.com/happyharrycn/actionformer_release) and [TriDet](https://github.com/dingfengshi/TriDet) with the repositories' configs:

- AF/THUMOS14: `thumos_i3d.yaml`, epoch 35, EMA weights. Proposals use multiclass NMS and no external class scores. The per-step confidence comes from the non-EMA weights with class-agnostic NMS (`multiclass_nms: False`).
- TD/THUMOS14: `thumos_i3d.yaml` with `default_fps: 30`, epoch 39, EMA weights, multiclass NMS and no external class scores, for both proposals and per-step confidence. With `default_fps: 30`, proposals in the six 24/25 fps test videos are time-scaled by fps/30. The paper's numbers use these proposals.
- AF/ANet-1.3 and TD/ANet-1.3: `anet_tsp.yaml`, epochs 15 and 14, proposals saved with `eval.py --saveonly` (before external score fusion).
- Both repositories build an NMS extension named `nms_1d_cpu` from identical C++ source, so either build gives the same proposals.

**Pack details.**

- Windows are 32 feature steps (4.27 s) on THUMOS14 and 36 steps (38.4 s) on ActivityNet-1.3, with a stride of half a window plus one window that ends at the last step.
- The taxonomy uses only proposals scoring at or above a per-pair floor: the score at which tIoU ≥ 0.5 event recall first reaches 0.5 (0.46 on THUMOS14; 0.353 and 0.342 on ActivityNet-1.3). THUMOS14 matches events to same-class proposals; ActivityNet-1.3 is class-agnostic.
- $g(x)$ uses the same floor on THUMOS14 and all proposals on ActivityNet-1.3. $C(x)$ uses all proposals.

## Repository structure

| File | Contents |
|---|---|
| `mer.py` | windows, the signals f, C and g, the taxonomy, the score S and the budget metric k(τ) |
| `build_packs.py` | builds one pack per detector/dataset pair from features, proposals and annotations |
| `reproduce.py` | computes the results and cohort tables from the packs; `--check` compares them with the paper |

## Citation

```bibtex
@inproceedings{soltaninezhad2027missed,
  author    = {Soltaninezhad, Ali and Cote, Melissa and Rico Espinosa, Alejandro and Porto Marques, Tunai and Branzan Albu, Alexandra},
  title     = {Missed-Event Routing for Temporal Action Detection},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2027}
}
```

## Acknowledgments

This work builds on [ActionFormer](https://github.com/happyharrycn/actionformer_release) and [TriDet](https://github.com/dingfengshi/TriDet). We thank their authors for releasing their code.

## License and contact

The code is released under the [PolyForm Noncommercial License 1.0.0](LICENSE.md): free to use, modify and share for research, teaching and other noncommercial purposes. Commercial use is not covered by this license.

For questions, open an issue or email alisoltaninezhad@uvic.ca.
