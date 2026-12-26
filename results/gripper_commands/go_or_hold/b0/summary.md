# `go_or_hold` B0: pi0.5-DROID alone in the DROID-like LIBERO scene (libero_object 0)

- episodes 10; success 0; hand within 5 cm of the object 0; object lifted 3 cm 0
- **gate (>= 5 of 10 near, >= 2 of 10 lifted): FAIL**
- go / hold split (K = 16) at 250 of 400 chunks (62%), in 10 episodes; the executed sample was a hold in 128 of 250
- chunks in which the hand moved less than 1 cm: 13%; runs of such chunks: n 36, median 1, longest 7 (one chunk = 8 steps = 0.53 s)
- stuck before the first lift (3 or more such chunks in a row): 2 of 10 episodes; a go sample exists in 9 of these 12 chunks
- **part B arms: DO NOT RUN** (gate, >= 3 stuck episodes, go sample in >= 1/3 of the stuck chunks)
- closest distance per episode, cm: 30, 36, 35, 39, 30, 38, 37, 35, 37, 44; lift, cm: 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
