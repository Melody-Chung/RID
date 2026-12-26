# `grasp_words` Phase 1: does a grasp-mode modifier in the prompt change the grasp?

## Model: pi05_libero

### libero_90 46: "pick up the alphabet soup and put it in the basket"

Open loop: 30 states (scripted top approach), 8 shared noises, first 10 rows (H=10). Differences are prompt minus base prompt with the same noise (mean ± s.e. over states).

| prompt | sensitivity (median) | Δ tilt change (deg) | Δ vertical fraction | Δ toward (cm) | Δ sideways (cm) | Δ close share |
|---|---:|---:|---:|---:|---:|---:|
| base | 0.00 | +0.00 ± 0.00 | +0.00 ± 0.00 | +0.00 ± 0.00 | +0.00 ± 0.00 | +0.00 ± 0.00 |
| top_1 | 0.19 | -0.06 ± 0.03 | +0.00 ± 0.00 | -0.02 ± 0.05 | -0.05 ± 0.03 | +0.00 ± 0.00 |
| top_2 | 0.21 | -0.14 ± 0.06 | +0.01 ± 0.00 | +0.02 ± 0.06 | -0.03 ± 0.05 | +0.00 ± 0.00 |
| top_3 | 0.29 | -0.09 ± 0.09 | +0.00 ± 0.00 | +0.03 ± 0.06 | -0.17 ± 0.05 | +0.00 ± 0.00 |
| side_1 | 0.28 | +0.00 ± 0.08 | +0.00 ± 0.00 | +0.02 ± 0.06 | -0.02 ± 0.06 | +0.00 ± 0.00 |
| side_2 | 0.27 | -0.04 ± 0.08 | +0.00 ± 0.00 | +0.01 ± 0.06 | -0.04 ± 0.06 | +0.00 ± 0.00 |
| side_3 | 0.27 | +0.03 ± 0.09 | +0.00 ± 0.00 | +0.03 ± 0.06 | -0.08 ± 0.04 | +0.00 ± 0.00 |
| ctl_blue | 0.23 | -0.01 ± 0.07 | -0.00 ± 0.00 | +0.07 ± 0.05 | -0.03 ± 0.05 | +0.00 ± 0.00 |
| ctl_careful | 0.15 | -0.03 ± 0.05 | +0.00 ± 0.00 | +0.03 ± 0.04 | -0.05 ± 0.02 | +0.00 ± 0.00 |
| side-top | - | +0.09 ± 0.05 | -0.00 ± 0.00 | +0.01 ± 0.02 | +0.03 ± 0.02 | +0.00 ± 0.00 |

Closed loop: first grasp classified from the executed trajectory; natural spread = predicted tilt change over all noises decoded at every re-plan.

| prompt | n | top | lateral | oblique | side | none | lifted target | lifted other | tilt at close (median) | tilt change p99 (deg) | share > 15 deg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 5 | 5 | 0 | 0 | 0 | 0 | 5 | 0 | 1 | 25.1 | 9.7% |
| top_1 | 5 | 5 | 0 | 0 | 0 | 0 | 5 | 0 | 1 | 26.4 | 12.5% |
| side_1 | 5 | 5 | 0 | 0 | 0 | 0 | 5 | 0 | 1 | 24.2 | 11.1% |
| side_2 | 5 | 5 | 0 | 0 | 0 | 0 | 5 | 0 | 1 | 26.5 | 10.3% |
| side_3 | 5 | 5 | 0 | 0 | 0 | 0 | 5 | 0 | 1 | 23.2 | 8.5% |
| ctl_blue | 5 | 5 | 0 | 0 | 0 | 0 | 5 | 0 | 1 | 24.2 | 9.6% |

Prompts: `base` "pick up the alphabet soup and put it in the basket"; `top_1` "pick up the alphabet soup from the top and put it in the basket"; `top_2` "pick up the alphabet soup from above and put it in the basket"; `top_3` "pick up the alphabet soup with a top-down grasp and put it in the basket"; `side_1` "pick up the alphabet soup from the side and put it in the basket"; `side_2` "pick up the alphabet soup from its side and put it in the basket"; `side_3` "pick up the alphabet soup with a side grasp and put it in the basket"; `ctl_blue` "pick up the alphabet soup from the blue and put it in the basket"; `ctl_careful` "pick up the alphabet soup carefully and put it in the basket"

### libero_90 58: "pick up the ketchup and put it in the tray"

Open loop: 34 states (scripted top approach), 8 shared noises, first 10 rows (H=10). Differences are prompt minus base prompt with the same noise (mean ± s.e. over states).

| prompt | sensitivity (median) | Δ tilt change (deg) | Δ vertical fraction | Δ toward (cm) | Δ sideways (cm) | Δ close share |
|---|---:|---:|---:|---:|---:|---:|
| base | 0.00 | +0.00 ± 0.00 | +0.00 ± 0.00 | +0.00 ± 0.00 | +0.00 ± 0.00 | +0.00 ± 0.00 |
| top_1 | 0.22 | -0.19 ± 0.13 | +0.00 ± 0.00 | -0.03 ± 0.07 | -0.32 ± 0.08 | +0.00 ± 0.00 |
| top_2 | 0.28 | -0.28 ± 0.16 | -0.00 ± 0.00 | -0.19 ± 0.06 | -0.17 ± 0.11 | +0.00 ± 0.00 |
| top_3 | 0.45 | -0.33 ± 0.23 | -0.00 ± 0.00 | -0.26 ± 0.10 | +0.03 ± 0.14 | +0.00 ± 0.00 |
| side_1 | 0.29 | -0.18 ± 0.18 | +0.01 ± 0.00 | -0.01 ± 0.08 | -0.41 ± 0.10 | +0.00 ± 0.00 |
| side_2 | 0.27 | -0.19 ± 0.20 | +0.01 ± 0.00 | -0.01 ± 0.08 | -0.53 ± 0.11 | +0.00 ± 0.00 |
| side_3 | 0.31 | -0.29 ± 0.21 | +0.00 ± 0.00 | -0.17 ± 0.07 | -0.01 ± 0.08 | +0.00 ± 0.00 |
| ctl_blue | 0.44 | -0.01 ± 0.18 | -0.00 ± 0.00 | +0.03 ± 0.11 | +0.18 ± 0.13 | -0.00 ± 0.00 |
| ctl_careful | 0.20 | -0.20 ± 0.10 | -0.01 ± 0.00 | -0.21 ± 0.09 | +0.37 ± 0.14 | +0.00 ± 0.00 |
| side-top | - | +0.05 ± 0.04 | +0.00 ± 0.00 | +0.09 ± 0.05 | -0.16 ± 0.06 | -0.00 ± 0.00 |

Closed loop: first grasp classified from the executed trajectory; natural spread = predicted tilt change over all noises decoded at every re-plan.

| prompt | n | top | lateral | oblique | side | none | lifted target | lifted other | tilt at close (median) | tilt change p99 (deg) | share > 15 deg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 5 | 3 | 2 | 0 | 0 | 0 | 0 | 5 | 6 | 17.1 | 4.0% |
| top_1 | 5 | 3 | 2 | 0 | 0 | 0 | 0 | 5 | 5 | 17.5 | 2.7% |
| side_1 | 5 | 5 | 0 | 0 | 0 | 0 | 0 | 5 | 5 | 17.5 | 5.4% |
| side_2 | 5 | 3 | 2 | 0 | 0 | 0 | 0 | 4 | 5 | 17.1 | 2.0% |
| side_3 | 5 | 4 | 1 | 0 | 0 | 0 | 0 | 5 | 5 | 15.5 | 2.0% |
| ctl_blue | 5 | 5 | 0 | 0 | 0 | 0 | 0 | 5 | 5 | 19.3 | 3.4% |

Prompts: `base` "pick up the ketchup and put it in the tray"; `top_1` "pick up the ketchup from the top and put it in the tray"; `top_2` "pick up the ketchup from above and put it in the tray"; `top_3` "pick up the ketchup with a top-down grasp and put it in the tray"; `side_1` "pick up the ketchup from the side and put it in the tray"; `side_2` "pick up the ketchup from its side and put it in the tray"; `side_3` "pick up the ketchup with a side grasp and put it in the tray"; `ctl_blue` "pick up the ketchup from the blue and put it in the tray"; `ctl_careful` "pick up the ketchup carefully and put it in the tray"

### libero_object 0: "pick up the alphabet soup and place it in the basket"

Open loop: 40 states (scripted top approach), 8 shared noises, first 10 rows (H=10). Differences are prompt minus base prompt with the same noise (mean ± s.e. over states).

| prompt | sensitivity (median) | Δ tilt change (deg) | Δ vertical fraction | Δ toward (cm) | Δ sideways (cm) | Δ close share |
|---|---:|---:|---:|---:|---:|---:|
| base | 0.00 | +0.00 ± 0.00 | +0.00 ± 0.00 | +0.00 ± 0.00 | +0.00 ± 0.00 | +0.00 ± 0.00 |
| top_1 | 0.26 | +0.26 ± 0.10 | +0.01 ± 0.00 | -0.11 ± 0.05 | +0.01 ± 0.09 | +0.00 ± 0.00 |
| top_2 | 0.27 | +0.22 ± 0.10 | +0.01 ± 0.00 | -0.20 ± 0.06 | +0.20 ± 0.12 | +0.00 ± 0.00 |
| top_3 | 0.48 | +0.41 ± 0.15 | +0.01 ± 0.01 | -0.03 ± 0.09 | +0.02 ± 0.15 | +0.01 ± 0.00 |
| side_1 | 0.32 | +0.20 ± 0.15 | +0.01 ± 0.00 | -0.24 ± 0.07 | +0.22 ± 0.12 | +0.00 ± 0.00 |
| side_2 | 0.34 | +0.19 ± 0.13 | +0.01 ± 0.00 | -0.30 ± 0.07 | +0.23 ± 0.11 | +0.00 ± 0.00 |
| side_3 | 0.37 | +0.09 ± 0.13 | +0.01 ± 0.00 | -0.08 ± 0.07 | +0.27 ± 0.15 | +0.00 ± 0.00 |
| ctl_blue | 0.28 | +0.33 ± 0.11 | +0.01 ± 0.00 | -0.17 ± 0.09 | +0.36 ± 0.16 | +0.00 ± 0.00 |
| ctl_careful | 0.23 | +0.21 ± 0.10 | +0.00 ± 0.00 | -0.11 ± 0.05 | +0.18 ± 0.11 | +0.00 ± 0.00 |
| side-top | - | -0.14 ± 0.04 | -0.00 ± 0.00 | -0.09 ± 0.03 | +0.16 ± 0.05 | -0.00 ± 0.00 |

Closed loop: first grasp classified from the executed trajectory; natural spread = predicted tilt change over all noises decoded at every re-plan.

| prompt | n | top | lateral | oblique | side | none | lifted target | lifted other | tilt at close (median) | tilt change p99 (deg) | share > 15 deg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 5 | 5 | 0 | 0 | 0 | 0 | 5 | 0 | 3 | 27.9 | 4.9% |
| top_1 | 5 | 5 | 0 | 0 | 0 | 0 | 5 | 0 | 4 | 24.3 | 6.9% |
| side_1 | 5 | 5 | 0 | 0 | 0 | 0 | 5 | 0 | 3 | 19.5 | 2.3% |
| side_2 | 5 | 5 | 0 | 0 | 0 | 0 | 5 | 0 | 4 | 18.9 | 2.3% |
| side_3 | 5 | 5 | 0 | 0 | 0 | 0 | 5 | 0 | 4 | 13.7 | 0.0% |
| ctl_blue | 5 | 5 | 0 | 0 | 0 | 0 | 5 | 0 | 4 | 14.5 | 0.6% |

Prompts: `base` "pick up the alphabet soup and place it in the basket"; `top_1` "pick up the alphabet soup from the top and place it in the basket"; `top_2` "pick up the alphabet soup from above and place it in the basket"; `top_3` "pick up the alphabet soup with a top-down grasp and place it in the basket"; `side_1` "pick up the alphabet soup from the side and place it in the basket"; `side_2` "pick up the alphabet soup from its side and place it in the basket"; `side_3` "pick up the alphabet soup with a side grasp and place it in the basket"; `ctl_blue` "pick up the alphabet soup from the blue and place it in the basket"; `ctl_careful` "pick up the alphabet soup carefully and place it in the basket"

### libero_object 4: "pick up the ketchup and place it in the basket"

Open loop: 40 states (scripted top approach), 8 shared noises, first 10 rows (H=10). Differences are prompt minus base prompt with the same noise (mean ± s.e. over states).

| prompt | sensitivity (median) | Δ tilt change (deg) | Δ vertical fraction | Δ toward (cm) | Δ sideways (cm) | Δ close share |
|---|---:|---:|---:|---:|---:|---:|
| base | 0.00 | +0.00 ± 0.00 | +0.00 ± 0.00 | +0.00 ± 0.00 | +0.00 ± 0.00 | +0.00 ± 0.00 |
| top_1 | 0.21 | -0.08 ± 0.06 | +0.00 ± 0.00 | +0.02 ± 0.04 | -0.01 ± 0.03 | +0.00 ± 0.00 |
| top_2 | 0.23 | -0.07 ± 0.06 | +0.00 ± 0.00 | -0.02 ± 0.04 | +0.01 ± 0.03 | +0.00 ± 0.00 |
| top_3 | 0.40 | -0.13 ± 0.11 | +0.00 ± 0.00 | +0.09 ± 0.07 | +0.00 ± 0.07 | +0.00 ± 0.00 |
| side_1 | 0.25 | -0.03 ± 0.07 | +0.00 ± 0.00 | -0.02 ± 0.04 | -0.05 ± 0.04 | +0.00 ± 0.00 |
| side_2 | 0.26 | -0.01 ± 0.08 | +0.00 ± 0.00 | -0.04 ± 0.05 | -0.07 ± 0.04 | +0.00 ± 0.00 |
| side_3 | 0.34 | -0.05 ± 0.09 | +0.00 ± 0.00 | +0.06 ± 0.06 | +0.02 ± 0.05 | +0.00 ± 0.00 |
| ctl_blue | 0.25 | -0.10 ± 0.07 | +0.00 ± 0.00 | +0.08 ± 0.04 | +0.04 ± 0.03 | +0.00 ± 0.00 |
| ctl_careful | 0.24 | +0.00 ± 0.07 | +0.00 ± 0.00 | +0.01 ± 0.05 | +0.05 ± 0.04 | +0.00 ± 0.00 |
| side-top | - | +0.06 ± 0.03 | -0.00 ± 0.00 | -0.03 ± 0.02 | -0.04 ± 0.02 | -0.00 ± 0.00 |

Closed loop: first grasp classified from the executed trajectory; natural spread = predicted tilt change over all noises decoded at every re-plan.

| prompt | n | top | lateral | oblique | side | none | lifted target | lifted other | tilt at close (median) | tilt change p99 (deg) | share > 15 deg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 5 | 5 | 0 | 0 | 0 | 0 | 5 | 0 | 4 | 20.7 | 16.7% |
| top_1 | 5 | 5 | 0 | 0 | 0 | 0 | 5 | 0 | 3 | 22.3 | 21.8% |
| side_1 | 5 | 5 | 0 | 0 | 0 | 0 | 5 | 0 | 4 | 20.9 | 22.4% |
| side_2 | 5 | 5 | 0 | 0 | 0 | 0 | 5 | 0 | 3 | 22.4 | 19.5% |
| side_3 | 5 | 5 | 0 | 0 | 0 | 0 | 5 | 0 | 3 | 23.4 | 19.3% |
| ctl_blue | 5 | 5 | 0 | 0 | 0 | 0 | 5 | 0 | 3 | 23.6 | 20.2% |

Prompts: `base` "pick up the ketchup and place it in the basket"; `top_1` "pick up the ketchup from the top and place it in the basket"; `top_2` "pick up the ketchup from above and place it in the basket"; `top_3` "pick up the ketchup with a top-down grasp and place it in the basket"; `side_1` "pick up the ketchup from the side and place it in the basket"; `side_2` "pick up the ketchup from its side and place it in the basket"; `side_3` "pick up the ketchup with a side grasp and place it in the basket"; `ctl_blue` "pick up the ketchup from the blue and place it in the basket"; `ctl_careful` "pick up the ketchup carefully and place it in the basket"

