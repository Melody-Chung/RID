# `grasp_words` Phase 0c: scripted grasp feasibility (no policy)

Suite libero_90, tasks [58, 46], seeds 100-104. Classifier: side if tilt >= 60 deg, oblique if >= 30, else lateral if entry height <= 3 cm, else top.

| task | mode | n | lifted | classifier labels | label = mode | tilt deg (median) | entry cm (median) | pushed cm (median, max) | unreached waypoints |
|---:|---|---:|---:|---|---:|---:|---:|---|---|
| 58 | lateral | 5 | 1/5 | lateral 5 | 5/5 | 3.2 | -0.1 | 2.0, 2.1 | approach x1 |
| 58 | top | 5 | 5/5 | top 5 | 5/5 | 3.4 | 12.7 | 0.0, 0.0 | - |
| 46 | lateral | 5 | 5/5 | lateral 5 | 5/5 | 3.2 | -0.1 | 0.0, 0.0 | - |
| 46 | top | 5 | 5/5 | top 5 | 5/5 | 3.2 | 12.5 | 0.0, 0.0 | - |
