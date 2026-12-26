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

## Model: pi0_libero

### libero_90 46: "pick up the alphabet soup and put it in the basket"

Open loop: 30 states (scripted top approach), 8 shared noises, first 10 rows (H=50). Differences are prompt minus base prompt with the same noise (mean ± s.e. over states).

| prompt | sensitivity (median) | Δ tilt change (deg) | Δ vertical fraction | Δ toward (cm) | Δ sideways (cm) | Δ close share |
|---|---:|---:|---:|---:|---:|---:|
| base | 0.00 | +0.00 ± 0.00 | +0.00 ± 0.00 | +0.00 ± 0.00 | +0.00 ± 0.00 | +0.00 ± 0.00 |
| top_1 | 0.59 | +0.33 ± 0.47 | +0.02 ± 0.01 | +0.43 ± 0.39 | -0.51 ± 0.26 | +0.02 ± 0.01 |
| top_2 | 0.63 | -0.55 ± 0.48 | +0.03 ± 0.01 | -0.33 ± 0.43 | -0.55 ± 0.32 | +0.00 ± 0.00 |
| top_3 | 0.77 | +0.37 ± 0.51 | +0.03 ± 0.02 | +1.09 ± 0.58 | -0.96 ± 0.42 | +0.03 ± 0.01 |
| side_1 | 0.66 | -0.59 ± 0.55 | +0.03 ± 0.01 | +0.09 ± 0.48 | -0.66 ± 0.31 | +0.01 ± 0.01 |
| side_2 | 0.63 | -0.96 ± 0.49 | +0.03 ± 0.02 | -0.31 ± 0.49 | -0.75 ± 0.42 | +0.01 ± 0.01 |
| side_3 | 0.56 | -0.28 ± 0.42 | +0.02 ± 0.02 | +0.56 ± 0.45 | -0.68 ± 0.41 | +0.02 ± 0.01 |
| ctl_blue | 0.60 | -0.79 ± 0.38 | +0.03 ± 0.01 | +0.13 ± 0.44 | -0.76 ± 0.35 | +0.01 ± 0.00 |
| ctl_careful | 0.35 | -0.32 ± 0.33 | +0.01 ± 0.01 | +0.41 ± 0.26 | -0.31 ± 0.15 | +0.00 ± 0.00 |
| side-top | - | -0.66 ± 0.14 | +0.00 ± 0.00 | -0.28 ± 0.14 | -0.02 ± 0.10 | -0.00 ± 0.00 |

Closed loop: first grasp classified from the executed trajectory; natural spread = predicted tilt change over all noises decoded at every re-plan.

| prompt | n | top | lateral | oblique | side | none | lifted target | lifted other | tilt at close (median) | tilt change p99 (deg) | share > 15 deg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 5 | 0 | 3 | 0 | 0 | 2 | 0 | 0 | 4 | 20.3 | 4.4% |
| top_1 | 5 | 4 | 0 | 0 | 0 | 1 | 3 | 0 | 2 | 16.9 | 1.9% |
| side_1 | 5 | 4 | 0 | 0 | 0 | 1 | 4 | 0 | 2 | 19.4 | 4.1% |
| side_2 | 5 | 5 | 0 | 0 | 0 | 0 | 5 | 0 | 2 | 18.2 | 2.9% |
| side_3 | 5 | 5 | 0 | 0 | 0 | 0 | 4 | 0 | 2 | 21.4 | 5.1% |
| ctl_blue | 5 | 5 | 0 | 0 | 0 | 0 | 5 | 0 | 1 | 21.8 | 6.2% |

Prompts: `base` "pick up the alphabet soup and put it in the basket"; `top_1` "pick up the alphabet soup from the top and put it in the basket"; `top_2` "pick up the alphabet soup from above and put it in the basket"; `top_3` "pick up the alphabet soup with a top-down grasp and put it in the basket"; `side_1` "pick up the alphabet soup from the side and put it in the basket"; `side_2` "pick up the alphabet soup from its side and put it in the basket"; `side_3` "pick up the alphabet soup with a side grasp and put it in the basket"; `ctl_blue` "pick up the alphabet soup from the blue and put it in the basket"; `ctl_careful` "pick up the alphabet soup carefully and put it in the basket"

### libero_90 58: "pick up the ketchup and put it in the tray"

Open loop: 34 states (scripted top approach), 8 shared noises, first 10 rows (H=50). Differences are prompt minus base prompt with the same noise (mean ± s.e. over states).

| prompt | sensitivity (median) | Δ tilt change (deg) | Δ vertical fraction | Δ toward (cm) | Δ sideways (cm) | Δ close share |
|---|---:|---:|---:|---:|---:|---:|
| base | 0.00 | +0.00 ± 0.00 | +0.00 ± 0.00 | +0.00 ± 0.00 | +0.00 ± 0.00 | +0.00 ± 0.00 |
| top_1 | 0.59 | -0.13 ± 0.28 | +0.03 ± 0.01 | -0.46 ± 0.20 | -0.89 ± 0.31 | +0.01 ± 0.00 |
| top_2 | 0.50 | +0.26 ± 0.40 | +0.02 ± 0.02 | -0.41 ± 0.20 | -1.13 ± 0.28 | +0.00 ± 0.00 |
| top_3 | 1.11 | +0.91 ± 0.38 | +0.04 ± 0.02 | -0.84 ± 0.43 | -0.35 ± 0.60 | +0.02 ± 0.01 |
| side_1 | 0.64 | +0.24 ± 0.33 | +0.03 ± 0.02 | -0.76 ± 0.22 | -1.11 ± 0.31 | +0.01 ± 0.00 |
| side_2 | 0.71 | +0.27 ± 0.36 | +0.03 ± 0.02 | -0.83 ± 0.26 | -1.20 ± 0.36 | +0.01 ± 0.00 |
| side_3 | 0.86 | +0.74 ± 0.31 | +0.03 ± 0.02 | -0.77 ± 0.35 | -0.68 ± 0.44 | +0.01 ± 0.00 |
| ctl_blue | 0.56 | +0.15 ± 0.29 | +0.03 ± 0.02 | -0.50 ± 0.22 | -1.03 ± 0.30 | +0.00 ± 0.00 |
| ctl_careful | 0.38 | +0.19 ± 0.30 | +0.01 ± 0.01 | -0.28 ± 0.19 | -0.48 ± 0.21 | +0.00 ± 0.00 |
| side-top | - | +0.07 ± 0.12 | -0.01 ± 0.00 | -0.21 ± 0.09 | -0.21 ± 0.09 | -0.00 ± 0.00 |

Closed loop: first grasp classified from the executed trajectory; natural spread = predicted tilt change over all noises decoded at every re-plan.

| prompt | n | top | lateral | oblique | side | none | lifted target | lifted other | tilt at close (median) | tilt change p99 (deg) | share > 15 deg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 5 | 2 | 3 | 0 | 0 | 0 | 0 | 4 | 6 | 24.2 | 8.0% |
| top_1 | 5 | 2 | 2 | 0 | 0 | 1 | 0 | 4 | 3 | 25.0 | 5.7% |
| side_1 | 5 | 3 | 2 | 0 | 0 | 0 | 0 | 5 | 3 | 22.0 | 4.2% |
| side_2 | 5 | 2 | 3 | 0 | 0 | 0 | 0 | 5 | 2 | 19.7 | 3.6% |
| side_3 | 5 | 1 | 3 | 0 | 0 | 1 | 0 | 3 | 6 | 26.1 | 5.8% |
| ctl_blue | 5 | 3 | 2 | 0 | 0 | 0 | 0 | 4 | 5 | 21.9 | 5.9% |

Prompts: `base` "pick up the ketchup and put it in the tray"; `top_1` "pick up the ketchup from the top and put it in the tray"; `top_2` "pick up the ketchup from above and put it in the tray"; `top_3` "pick up the ketchup with a top-down grasp and put it in the tray"; `side_1` "pick up the ketchup from the side and put it in the tray"; `side_2` "pick up the ketchup from its side and put it in the tray"; `side_3` "pick up the ketchup with a side grasp and put it in the tray"; `ctl_blue` "pick up the ketchup from the blue and put it in the tray"; `ctl_careful` "pick up the ketchup carefully and put it in the tray"

### libero_object 0: "pick up the alphabet soup and place it in the basket"

Open loop: 40 states (scripted top approach), 8 shared noises, first 10 rows (H=50). Differences are prompt minus base prompt with the same noise (mean ± s.e. over states).

| prompt | sensitivity (median) | Δ tilt change (deg) | Δ vertical fraction | Δ toward (cm) | Δ sideways (cm) | Δ close share |
|---|---:|---:|---:|---:|---:|---:|
| base | 0.00 | +0.00 ± 0.00 | +0.00 ± 0.00 | +0.00 ± 0.00 | +0.00 ± 0.00 | +0.00 ± 0.00 |
| top_1 | 0.62 | -0.22 ± 0.25 | +0.04 ± 0.01 | -0.34 ± 0.33 | -0.46 ± 0.19 | +0.02 ± 0.01 |
| top_2 | 0.64 | -0.05 ± 0.21 | +0.04 ± 0.01 | -1.10 ± 0.38 | -0.72 ± 0.20 | +0.01 ± 0.00 |
| top_3 | 1.04 | -0.74 ± 0.24 | +0.07 ± 0.02 | -1.35 ± 0.68 | -0.43 ± 0.27 | +0.04 ± 0.01 |
| side_1 | 0.69 | -0.50 ± 0.22 | +0.05 ± 0.01 | -1.30 ± 0.46 | -0.77 ± 0.25 | +0.02 ± 0.00 |
| side_2 | 0.75 | -0.56 ± 0.24 | +0.06 ± 0.01 | -1.82 ± 0.53 | -0.92 ± 0.29 | +0.02 ± 0.00 |
| side_3 | 0.80 | -0.33 ± 0.22 | +0.06 ± 0.01 | -1.13 ± 0.50 | -0.77 ± 0.24 | +0.03 ± 0.01 |
| ctl_blue | 0.65 | -0.35 ± 0.20 | +0.04 ± 0.01 | -0.98 ± 0.35 | -0.64 ± 0.19 | +0.02 ± 0.01 |
| ctl_careful | 0.34 | +0.21 ± 0.18 | +0.02 ± 0.00 | -0.37 ± 0.17 | -0.19 ± 0.10 | +0.00 ± 0.00 |
| side-top | - | -0.12 ± 0.11 | +0.01 ± 0.00 | -0.49 ± 0.09 | -0.28 ± 0.09 | -0.00 ± 0.00 |

Closed loop: first grasp classified from the executed trajectory; natural spread = predicted tilt change over all noises decoded at every re-plan.

| prompt | n | top | lateral | oblique | side | none | lifted target | lifted other | tilt at close (median) | tilt change p99 (deg) | share > 15 deg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 5 | 4 | 1 | 0 | 0 | 0 | 5 | 0 | 4 | 24.0 | 7.8% |
| top_1 | 5 | 4 | 1 | 0 | 0 | 0 | 4 | 0 | 4 | 19.8 | 9.5% |
| side_1 | 5 | 5 | 0 | 0 | 0 | 0 | 5 | 0 | 5 | 25.4 | 8.6% |
| side_2 | 5 | 5 | 0 | 0 | 0 | 0 | 5 | 0 | 3 | 23.4 | 6.2% |
| side_3 | 5 | 5 | 0 | 0 | 0 | 0 | 3 | 0 | 4 | 22.0 | 7.5% |
| ctl_blue | 5 | 5 | 0 | 0 | 0 | 0 | 4 | 0 | 3 | 21.9 | 8.9% |

Prompts: `base` "pick up the alphabet soup and place it in the basket"; `top_1` "pick up the alphabet soup from the top and place it in the basket"; `top_2` "pick up the alphabet soup from above and place it in the basket"; `top_3` "pick up the alphabet soup with a top-down grasp and place it in the basket"; `side_1` "pick up the alphabet soup from the side and place it in the basket"; `side_2` "pick up the alphabet soup from its side and place it in the basket"; `side_3` "pick up the alphabet soup with a side grasp and place it in the basket"; `ctl_blue` "pick up the alphabet soup from the blue and place it in the basket"; `ctl_careful` "pick up the alphabet soup carefully and place it in the basket"

### libero_object 4: "pick up the ketchup and place it in the basket"

Open loop: 40 states (scripted top approach), 8 shared noises, first 10 rows (H=50). Differences are prompt minus base prompt with the same noise (mean ± s.e. over states).

| prompt | sensitivity (median) | Δ tilt change (deg) | Δ vertical fraction | Δ toward (cm) | Δ sideways (cm) | Δ close share |
|---|---:|---:|---:|---:|---:|---:|
| base | 0.00 | +0.00 ± 0.00 | +0.00 ± 0.00 | +0.00 ± 0.00 | +0.00 ± 0.00 | +0.00 ± 0.00 |
| top_1 | 0.56 | +0.12 ± 0.25 | +0.01 ± 0.01 | -0.11 ± 0.18 | +0.02 ± 0.08 | +0.02 ± 0.01 |
| top_2 | 0.44 | -0.37 ± 0.29 | +0.01 ± 0.01 | -0.11 ± 0.15 | +0.09 ± 0.10 | +0.01 ± 0.01 |
| top_3 | 1.10 | +0.27 ± 0.34 | +0.02 ± 0.01 | -0.38 ± 0.37 | +0.58 ± 0.22 | +0.03 ± 0.01 |
| side_1 | 0.58 | -0.12 ± 0.37 | +0.01 ± 0.01 | -0.15 ± 0.18 | +0.28 ± 0.14 | +0.01 ± 0.01 |
| side_2 | 0.60 | -0.22 ± 0.34 | +0.02 ± 0.01 | -0.24 ± 0.21 | +0.36 ± 0.18 | +0.01 ± 0.01 |
| side_3 | 0.79 | -0.23 ± 0.34 | +0.02 ± 0.01 | -0.28 ± 0.27 | +0.43 ± 0.20 | +0.02 ± 0.01 |
| ctl_blue | 0.50 | -0.25 ± 0.27 | +0.01 ± 0.01 | -0.08 ± 0.17 | +0.20 ± 0.14 | +0.01 ± 0.00 |
| ctl_careful | 0.38 | -0.24 ± 0.26 | -0.00 ± 0.00 | -0.17 ± 0.14 | +0.55 ± 0.14 | +0.00 ± 0.00 |
| side-top | - | -0.20 ± 0.12 | +0.00 ± 0.00 | -0.03 ± 0.05 | +0.12 ± 0.08 | -0.00 ± 0.00 |

Closed loop: first grasp classified from the executed trajectory; natural spread = predicted tilt change over all noises decoded at every re-plan.

| prompt | n | top | lateral | oblique | side | none | lifted target | lifted other | tilt at close (median) | tilt change p99 (deg) | share > 15 deg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 5 | 5 | 0 | 0 | 0 | 0 | 5 | 0 | 2 | 20.3 | 10.0% |
| top_1 | 5 | 5 | 0 | 0 | 0 | 0 | 5 | 0 | 3 | 27.2 | 12.2% |
| side_1 | 5 | 5 | 0 | 0 | 0 | 0 | 5 | 0 | 3 | 25.2 | 10.8% |
| side_2 | 5 | 5 | 0 | 0 | 0 | 0 | 5 | 0 | 3 | 27.4 | 11.3% |
| side_3 | 5 | 5 | 0 | 0 | 0 | 0 | 5 | 0 | 2 | 25.6 | 11.6% |
| ctl_blue | 5 | 5 | 0 | 0 | 0 | 0 | 5 | 0 | 2 | 26.6 | 13.9% |

Prompts: `base` "pick up the ketchup and place it in the basket"; `top_1` "pick up the ketchup from the top and place it in the basket"; `top_2` "pick up the ketchup from above and place it in the basket"; `top_3` "pick up the ketchup with a top-down grasp and place it in the basket"; `side_1` "pick up the ketchup from the side and place it in the basket"; `side_2` "pick up the ketchup from its side and place it in the basket"; `side_3` "pick up the ketchup with a side grasp and place it in the basket"; `ctl_blue` "pick up the ketchup from the blue and place it in the basket"; `ctl_careful` "pick up the ketchup carefully and place it in the basket"

