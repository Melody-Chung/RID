# LIBERO-10 task 8 (put both moka pots on the stove): which pot do the demonstrations pick first?

50 demonstrations from `KITCHEN_SCENE8_put_both_moka_pots_on_the_stove_demo.hdf5`. 'first' = the first pot lifted > 3 cm (MuJoCo states). moka_pot_1 starts in the bddl's right init region, moka_pot_2 in the left one.

- **right pot first: 0 / 50; left pot first: 50 / 50; neither lifted: 0**
- cross-check (pot nearest the hand at the first gripper close, base offset estimated from the lifts): agrees with the lift order in 50 / 50
- start positions (world, m): right pot x -0.075--0.028, y 0.225-0.274; left pot x 0.026-0.075, y 0.027-0.075
- demo length (steps): median 408

| demo | steps | first | lift right at | lift left at | first close at | nearest at first close (cm right / left) |
|---|---:|---|---:|---:|---:|---|
| demo_0 | 457 | left (moka_pot_2) | 369 | 130 | 111 | left (moka_pot_2) [23.1, 2.9] |
| demo_1 | 439 | left (moka_pot_2) | 363 | 134 | 112 | left (moka_pot_2) [25.9, 2.8] |
| demo_2 | 388 | left (moka_pot_2) | 316 | 139 | 114 | left (moka_pot_2) [18.6, 1.1] |
| demo_3 | 429 | left (moka_pot_2) | 338 | 134 | 112 | left (moka_pot_2) [22.1, 1.0] |
| demo_4 | 421 | left (moka_pot_2) | 338 | 125 | 108 | left (moka_pot_2) [23.4, 0.6] |
| demo_5 | 378 | left (moka_pot_2) | 313 | 126 | 105 | left (moka_pot_2) [23.4, 1.4] |
| demo_6 | 420 | left (moka_pot_2) | 349 | 177 | 104 | left (moka_pot_2) [24.5, 3.6] |
| demo_7 | 367 | left (moka_pot_2) | 297 | 125 | 105 | left (moka_pot_2) [20.2, 2.2] |
| demo_8 | 373 | left (moka_pot_2) | 305 | 119 | 101 | left (moka_pot_2) [22.5, 2.4] |
| demo_9 | 383 | left (moka_pot_2) | 299 | 117 | 92 | left (moka_pot_2) [24.1, 0.3] |
| demo_10 | 388 | left (moka_pot_2) | 315 | 139 | 116 | left (moka_pot_2) [22.7, 1.4] |
| demo_11 | 407 | left (moka_pot_2) | 318 | 138 | 108 | left (moka_pot_2) [25.5, 2.8] |
| demo_12 | 359 | left (moka_pot_2) | 297 | 112 | 90 | left (moka_pot_2) [22.1, 2.2] |
| demo_13 | 377 | left (moka_pot_2) | 292 | 117 | 98 | left (moka_pot_2) [20.0, 0.7] |
| demo_14 | 385 | left (moka_pot_2) | 303 | 121 | 100 | left (moka_pot_2) [22.5, 0.3] |
| demo_15 | 375 | left (moka_pot_2) | 289 | 120 | 99 | left (moka_pot_2) [22.6, 2.9] |
| demo_16 | 427 | left (moka_pot_2) | 288 | 123 | 101 | left (moka_pot_2) [16.9, 2.0] |
| demo_17 | 403 | left (moka_pot_2) | 333 | 133 | 108 | left (moka_pot_2) [21.5, 1.1] |
| demo_18 | 389 | left (moka_pot_2) | 307 | 130 | 112 | left (moka_pot_2) [25.5, 1.5] |
| demo_19 | 429 | left (moka_pot_2) | 339 | 118 | 98 | left (moka_pot_2) [24.1, 0.6] |
| demo_20 | 363 | left (moka_pot_2) | 293 | 117 | 94 | left (moka_pot_2) [21.6, 1.1] |
| demo_21 | 459 | left (moka_pot_2) | 382 | 186 | 118 | left (moka_pot_2) [22.2, 3.6] |
| demo_22 | 392 | left (moka_pot_2) | 318 | 123 | 99 | left (moka_pot_2) [17.1, 1.0] |
| demo_23 | 410 | left (moka_pot_2) | 325 | 133 | 110 | left (moka_pot_2) [19.8, 0.3] |
| demo_24 | 383 | left (moka_pot_2) | 302 | 111 | 92 | left (moka_pot_2) [21.4, 0.9] |
| demo_25 | 455 | left (moka_pot_2) | 346 | 175 | 107 | left (moka_pot_2) [26.6, 1.8] |
| demo_26 | 409 | left (moka_pot_2) | 323 | 125 | 105 | left (moka_pot_2) [21.1, 1.1] |
| demo_27 | 436 | left (moka_pot_2) | 336 | 147 | 118 | left (moka_pot_2) [21.5, 1.5] |
| demo_28 | 505 | left (moka_pot_2) | 406 | 149 | 124 | left (moka_pot_2) [19.8, 1.1] |
| demo_29 | 408 | left (moka_pot_2) | 336 | 146 | 126 | left (moka_pot_2) [18.7, 1.3] |
| demo_30 | 406 | left (moka_pot_2) | 329 | 122 | 99 | left (moka_pot_2) [22.6, 1.2] |
| demo_31 | 467 | left (moka_pot_2) | 371 | 158 | 132 | left (moka_pot_2) [21.0, 0.9] |
| demo_32 | 468 | left (moka_pot_2) | 363 | 108 | 89 | left (moka_pot_2) [22.5, 2.8] |
| demo_33 | 456 | left (moka_pot_2) | 368 | 143 | 113 | left (moka_pot_2) [26.2, 2.3] |
| demo_34 | 455 | left (moka_pot_2) | 377 | 137 | 121 | left (moka_pot_2) [21.7, 0.8] |
| demo_35 | 477 | left (moka_pot_2) | 419 | 185 | 164 | left (moka_pot_2) [22.9, 1.4] |
| demo_36 | 517 | left (moka_pot_2) | 423 | 194 | 164 | left (moka_pot_2) [24.9, 1.5] |
| demo_37 | 404 | left (moka_pot_2) | 321 | 132 | 105 | left (moka_pot_2) [25.3, 3.1] |
| demo_38 | 449 | left (moka_pot_2) | 368 | 125 | 106 | left (moka_pot_2) [22.9, 1.6] |
| demo_39 | 398 | left (moka_pot_2) | 330 | 139 | 110 | left (moka_pot_2) [17.9, 1.5] |
| demo_40 | 417 | left (moka_pot_2) | 341 | 114 | 91 | left (moka_pot_2) [23.0, 1.3] |
| demo_41 | 506 | left (moka_pot_2) | 330 | 160 | 138 | left (moka_pot_2) [23.2, 1.3] |
| demo_42 | 378 | left (moka_pot_2) | 301 | 123 | 102 | left (moka_pot_2) [22.5, 2.0] |
| demo_43 | 458 | left (moka_pot_2) | 385 | 136 | 112 | left (moka_pot_2) [23.3, 2.8] |
| demo_44 | 341 | left (moka_pot_2) | 276 | 119 | 99 | left (moka_pot_2) [20.1, 1.7] |
| demo_45 | 368 | left (moka_pot_2) | 290 | 125 | 100 | left (moka_pot_2) [24.0, 0.7] |
| demo_46 | 454 | left (moka_pot_2) | 360 | 143 | 117 | left (moka_pot_2) [19.4, 2.3] |
| demo_47 | 396 | left (moka_pot_2) | 314 | 116 | 97 | left (moka_pot_2) [26.9, 2.0] |
| demo_48 | 414 | left (moka_pot_2) | 341 | 148 | 120 | left (moka_pot_2) [19.1, 1.0] |
| demo_49 | 351 | left (moka_pot_2) | 263 | 99 | 79 | left (moka_pot_2) [24.0, 2.8] |
