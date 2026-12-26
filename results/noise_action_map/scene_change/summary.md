# `scene_change`: the noise map under new lighting, a moved camera and distractors

pi0-LIBERO, libero_goal 0, 50 held-out states of 13 episodes; templates from `direction_templates` (clean pictures, other initial states). Checks: {'determinism': 0.0, 'look_clean_vs_obs': 0.004118835034013606}

| scene | 14 directions told apart (chance 0.07) | template push moves the right way | same offset on the actions | push size, noise / action | cos to own template | pi0's own move changes by | (another noise: ) | pi0 alone succeeds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| as trained | 0.971 | 0.926 | 0.929 | 1.01 | 0.91 | 0.00 cm | 0.96 cm | 18/20 |
| darker, light moved | 0.966 | 0.923 | 0.929 | 1.02 | 0.91 | 0.33 cm | 1.01 cm | 18/20 |
| camera moved | 0.967 | 0.926 | 0.929 | 1.02 | 0.91 | 0.63 cm | 1.05 cm | 17/20 |
| 4 more objects | 0.967 | 0.916 | 0.929 | 1.01 | 0.91 | 0.48 cm | 0.97 cm | 17/20 |

| scene | told apart, change from clean [95 %] | right way, change from clean [95 %] | rule |
|---|---:|---:|---|
| darker, light moved | -0.006 [-0.014, +0.003] | -0.003 [-0.007, +0.000] | **holds** |
| camera moved | -0.004 [-0.014, +0.007] | +0.000 [-0.004, +0.004] | **holds** |
| 4 more objects | -0.004 [-0.014, +0.006] | -0.010 [-0.018, -0.003] | **holds** |

Rule (DESIGN.md): holds if both intervals stay above -0.10; breaks if one lies fully below. Intervals: paired bootstrap over episodes.

| direction | as trained: apart / right way | darker, light moved: apart / right way | camera moved: apart / right way | 4 more objects: apart / right way |
|---|---:|---:|---:|---:|
| +x | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| -x | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| +y | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| -y | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| +z | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| -z | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| +rx | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| -rx | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| +ry | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| -ry | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| +rz | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| -rz | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| +g | 1.00 / 0.96 | 1.00 / 0.92 | 1.00 / 0.96 | 1.00 / 0.82 |
| -g | 0.60 / 0.00 | 0.52 / 0.00 | 0.54 / 0.00 | 0.54 / 0.00 |
