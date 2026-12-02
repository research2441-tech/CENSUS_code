# CENSUS — identity-free N-mixture recounts for unseen blossoms in drone orchard mapping

Code for the manuscript "Occlusion-Geometry N-Mixture Recounts for Unbiased Estimation of Unseen
Blossoms and Pollination Coverage in Multi-Pass Drone Orchard Mapping".

## Files
- `census.py` — procedural orchard simulator (leaf-area field, blossom clusters, multi-pass RGB-D
  detections), ray-marched transmittance, pose-bias ICP + Hungarian association, reality weights,
  flower-level Huggins capture-recapture (baseline), and the CENSUS zero-truncated N-mixture
  estimator on identity-free cluster recounts (`ClusterCensus`).
- `experiments.py` — every experiment in the paper (main, flights, robust, assoc, shift, layer,
  planner, scaling, cover, sens, fail). Results are written to `results/*.pkl`.
- `analyze.py` — turns the result files into `numbers.json` (all values quoted in the paper) and the
  statistical tests.
- `figs.py` — grayscale figures (`figs/`).

## Reproduce
```
pip install -r requirements.txt
python experiments.py main flights robust assoc shift
python experiments.py layer planner scaling cover
python experiments.py sens
python experiments.py fail
python analyze.py
python figs.py
```
All runs use two CPU processes; the full suite takes about one hour on a laptop. Seeds are fixed;
tuning seeds (11-18, 860-863), calibration seeds (999, 901-905) and test seeds (>=100) are disjoint.

## Minimal use of the estimator
```python
from census import *
o = Orchard(seed=1, density=1.0)
c = Campaign(o, seed=2)
for j in range(5):
    c.fly([FIXED_ORDER[j]] * o.rows)
tm = associate([f['det'] for f in c.flights])
R = Reality().fit(tm)            # in practice: fit on one hand-scored calibration orchard
cc = ClusterCensus().setup(c, tm, R, o.noisy_map(0.3, 3)).fit()
est = cc.estimate()              # est['N'], est['se'], est['groups'] (per tree)
```
