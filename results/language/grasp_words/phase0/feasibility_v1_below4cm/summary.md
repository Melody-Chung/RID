# `grasp_words` Phase 0c: scripted grasp feasibility (no policy)

Suite libero_90, tasks [46, 58], seeds 100-109. Classifier: side if tilt >= 60 deg, oblique if >= 30, else lateral if entry height <= 3 cm, else top.

| task | mode | n | lifted | classifier labels | label = mode | tilt deg (median) | entry cm (median) | pushed cm (median, max) | unreached waypoints |
|---:|---|---:|---:|---|---:|---:|---:|---|---|
| 46 | top | 10 | 10/10 | top 10 | 10/10 | 3.2 | 12.4 | 0.0, 0.0 | - |
| 46 | lateral | 10 | 10/10 | lateral 10 | 10/10 | 3.2 | -0.1 | 0.0, 0.0 | - |
| 46 | side | 10 | 2/10 | none 8, side 2 | 2/10 | 92.7 | 14.5 | 0.0, 0.1 | descend x10, approach x10, move x4 |
| 46 | side75 | 10 | 5/10 | side 6, none 4 | 6/10 | 77.1 | 3.5 | 0.0, 0.1 | descend x10, approach x10 |
| 58 | top | 10 | 10/10 | top 10 | 10/10 | 3.3 | 12.9 | 0.6, 0.6 | descend x10 |
| 58 | lateral | 10 | 1/10 | lateral 10 | 10/10 | 3.3 | -0.2 | 2.1, 2.3 | approach x1 |
| 58 | side | 10 | 10/10 | side 10 | 10/10 | 86.6 | -0.0 | 0.0, 0.0 | - |
| 58 | side75 | 10 | 10/10 | side 10 | 10/10 | 71.5 | -0.0 | 0.0, 0.0 | - |
