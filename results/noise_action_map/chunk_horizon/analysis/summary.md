# `chunk_horizon`: chunk horizon

Probe: `runs/noise_action_map/chunk_horizon/probe/probe.npz`  states: 50  H=50  executed per branch K=50  rollout advance=10  segment length=5

## 5a. Different things in one chunk (segmented prompts)

own = cosine with this segment's direction; other = with the other segment's direction. A chunk does different things when own >> other for every segment.

| Editor | Prompt | Segment | Rows | Action cos own | other | Robot cm along own | Robot hit | Noise cos with single own | other |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| direct | +x>+z | 0: +x | 0-4 | 1.000 | 0.000 | 1.09 | 100% | n/a | n/a |
| direct | +x>+z | 1: +z | 5-49 | 1.000 | 0.000 | 15.02 | 100% | n/a | n/a |
| direct | +z>+x | 0: +z | 0-4 | 1.000 | 0.000 | 1.41 | 100% | n/a | n/a |
| direct | +z>+x | 1: +x | 5-49 | 1.000 | 0.000 | 11.74 | 100% | n/a | n/a |
| direct | +x>-x | 0: +x | 0-4 | 1.000 | -1.000 | 1.09 | 100% | n/a | n/a |
| direct | +x>-x | 1: -x | 5-49 | 1.000 | -1.000 | 13.26 | 100% | n/a | n/a |
| direct | +y>-y | 0: +y | 0-4 | 1.000 | -1.000 | 1.35 | 100% | n/a | n/a |
| direct | +y>-y | 1: -y | 5-49 | 1.000 | -1.000 | 9.18 | 94% | n/a | n/a |
| inv:flowdagger | +x>+z | 0: +x | 0-4 | 1.000 | 0.002 | 1.09 | 100% | 0.727 | -0.113 |
| inv:flowdagger | +x>+z | 1: +z | 5-49 | 1.000 | -0.000 | 15.01 | 100% | 0.865 | -0.073 |
| inv:flowdagger | +z>+x | 0: +z | 0-4 | 1.000 | -0.001 | 1.41 | 100% | 0.722 | -0.084 |
| inv:flowdagger | +z>+x | 1: +x | 5-49 | 1.000 | -0.000 | 11.74 | 100% | 0.899 | -0.070 |
| inv:flowdagger | +x>-x | 0: +x | 0-4 | 1.000 | -1.000 | 1.09 | 100% | 0.633 | -0.492 |
| inv:flowdagger | +x>-x | 1: -x | 5-49 | 1.000 | -1.000 | 13.23 | 100% | 0.894 | -0.656 |
| inv:flowdagger | +y>-y | 0: +y | 0-4 | 1.000 | -1.000 | 1.35 | 100% | 0.672 | -0.619 |
| inv:flowdagger | +y>-y | 1: -y | 5-49 | 1.000 | -1.000 | 9.20 | 94% | 0.914 | -0.680 |

## 5b. Which k to execute

Displacement of the edited branch relative to the base branch after k executed steps (same start state, open loop). Steering grows with k, but so does drift and the time without new observations.

| Editor | k | Hit | Along asked [cm] | Sideways [cm] | cm per step |
|---|---:|---:|---:|---:|---:|
| direct | 1 | 100% | 0.13 | 0.01 | 0.131 |
| direct | 2 | 100% | 0.39 | 0.03 | 0.193 |
| direct | 5 | 100% | 1.28 | 0.11 | 0.255 |
| direct | 10 | 100% | 2.86 | 0.19 | 0.286 |
| direct | 20 | 100% | 6.09 | 0.31 | 0.305 |
| direct | 50 | 97% | 14.12 | 1.37 | 0.282 |
| inv:flowdagger | 1 | 100% | 0.13 | 0.01 | 0.127 |
| inv:flowdagger | 2 | 100% | 0.38 | 0.04 | 0.189 |
| inv:flowdagger | 5 | 100% | 1.28 | 0.11 | 0.255 |
| inv:flowdagger | 10 | 100% | 2.86 | 0.19 | 0.286 |
| inv:flowdagger | 20 | 100% | 6.09 | 0.31 | 0.304 |
| inv:flowdagger | 50 | 97% | 14.11 | 1.36 | 0.282 |

Inverted chunk vs prompt, difference rate ||a_k - ref_k|| / ||ref_k|| at chunk row k:

| Editor | row 1 | row 2 | row 5 | row 10 | row 20 | row 50 |
|---|---:|---:|---:|---:|---:|---:|
| inv:flowdagger | 1.6% | 1.2% | 1.1% | 1.0% | 1.0% | 1.1% |

Baseline success vs executed steps per chunk (`baseline` evaluations):

| Task | k (exec steps) | Success | Episodes | Mean env steps |
|---:|---:|---:|---:|---:|
| 0 | 1 | 80% | 10 | 172 |
| 0 | 5 | 100% | 10 | 133 |
| 0 | 10 | 90% | 10 | 146 |
| 0 | 25 | 80% | 10 | 172 |
| 0 | 50 | 90% | 10 | 165 |

## 5c. Which k to analyze in noise space

dz[:k] with dims=act. Same-direction cross-state cosine and leave-one-episode-out nearest-centroid accuracy; pick the smallest k at the plateau.

| Editor | k | same-dir cos | other-dir cos | accuracy | chance |
|---|---:|---:|---:|---:|---:|
| inv:flowdagger | 1 | 0.945 | -0.186 | 100.0% | 16.7% |
| inv:flowdagger | 2 | 0.919 | -0.181 | 100.0% | 16.7% |
| inv:flowdagger | 5 | 0.870 | -0.170 | 100.0% | 16.7% |
| inv:flowdagger | 10 | 0.851 | -0.165 | 100.0% | 16.7% |
| inv:flowdagger | 20 | 0.831 | -0.161 | 100.0% | 16.7% |
| inv:flowdagger | 50 | 0.795 | -0.154 | 100.0% | 16.7% |
