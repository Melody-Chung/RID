# `prompt_steering` D: noun swap (does pi0 read the object noun?)

Model config: pi05_libero, horizon 10

## Task 58: "pick up the ketchup and put it in the tray"

Objects: alphabet_soup_1, cream_cheese_1, tomato_sauce_1, ketchup_1, butter_1; true target ketchup_1

### Open loop: object nearest to pi0's predicted 50-step endpoint (share of 10 init states x 16 noises)

| prompt noun | phrasing | alphabet soup | cream cheese | tomato sauce | ketchup | butter | follows noun |
|---|---|---:|---:|---:|---:|---:|---:|
| alphabet soup | own | 10% | 0% | 74% | 0% | 16% | no |
| alphabet soup | suite | 10% | 0% | 71% | 0% | 19% | no |
| cream cheese | own | 10% | 0% | 51% | 0% | 39% | no |
| cream cheese | suite | 10% | 0% | 49% | 0% | 41% | no |
| tomato sauce | own | 10% | 0% | 59% | 0% | 31% | yes |
| tomato sauce | suite | 10% | 0% | 58% | 0% | 32% | yes |
| ketchup | own | 11% | 0% | 78% | 0% | 12% | no |
| ketchup | suite | 10% | 0% | 73% | 0% | 17% | no |
| butter | own | 10% | 0% | 53% | 0% | 37% | no |
| butter | suite | 10% | 0% | 52% | 0% | 38% | no |

### Open loop (horizon-free): object best aligned with the first 10 predicted steps (horizontal direction)

| prompt noun | phrasing | alphabet soup | cream cheese | tomato sauce | ketchup | butter | follows noun |
|---|---|---:|---:|---:|---:|---:|---:|
| alphabet soup | own | 1% | 99% | 0% | 0% | 0% | no |
| alphabet soup | suite | 0% | 100% | 0% | 0% | 0% | no |
| cream cheese | own | 0% | 98% | 0% | 0% | 2% | yes |
| cream cheese | suite | 0% | 98% | 0% | 0% | 2% | yes |
| tomato sauce | own | 0% | 76% | 0% | 0% | 24% | no |
| tomato sauce | suite | 0% | 85% | 0% | 0% | 15% | no |
| ketchup | own | 0% | 100% | 0% | 0% | 0% | no |
| ketchup | suite | 0% | 100% | 0% | 0% | 0% | no |
| butter | own | 0% | 99% | 0% | 0% | 1% | no |
| butter | suite | 0% | 99% | 0% | 0% | 1% | no |

### Closed loop: object pi0 actually lifted (> 5 cm), max 200 steps, seeds [100, 101, 102]

| prompt noun | phrasing | lifted per seed | correct |
|---|---|---|---:|
| alphabet soup | own | alphabet soup, alphabet soup, alphabet soup | 3/3 |
| alphabet soup | suite | alphabet soup, alphabet soup, alphabet soup | 3/3 |
| cream cheese | own | cream cheese, cream cheese, cream cheese | 3/3 |
| cream cheese | suite | cream cheese, cream cheese, cream cheese | 3/3 |
| tomato sauce | own | alphabet soup, tomato sauce, alphabet soup | 1/3 |
| tomato sauce | suite | alphabet soup, tomato sauce, alphabet soup | 1/3 |
| ketchup | own | alphabet soup, tomato sauce, alphabet soup | 0/3 |
| ketchup | suite | alphabet soup, alphabet soup, alphabet soup | 0/3 |
| butter | own | cream cheese, cream cheese, cream cheese | 0/3 |
| butter | suite | cream cheese, cream cheese, cream cheese | 0/3 |

## Task 46: "pick up the alphabet soup and put it in the basket"

Objects: alphabet_soup_1, cream_cheese_1, tomato_sauce_1, ketchup_1; true target alphabet_soup_1

### Open loop: object nearest to pi0's predicted 50-step endpoint (share of 10 init states x 16 noises)

| prompt noun | phrasing | alphabet soup | cream cheese | tomato sauce | ketchup | follows noun |
|---|---|---:|---:|---:|---:|---:|
| alphabet soup | own | 50% | 50% | 0% | 0% | yes |
| alphabet soup | suite | 51% | 49% | 0% | 0% | yes |
| cream cheese | own | 40% | 60% | 0% | 0% | yes |
| cream cheese | suite | 40% | 60% | 0% | 0% | yes |
| tomato sauce | own | 64% | 36% | 0% | 0% | no |
| tomato sauce | suite | 64% | 36% | 0% | 0% | no |
| ketchup | own | 52% | 48% | 0% | 0% | no |
| ketchup | suite | 52% | 48% | 0% | 0% | no |

### Open loop (horizon-free): object best aligned with the first 10 predicted steps (horizontal direction)

| prompt noun | phrasing | alphabet soup | cream cheese | tomato sauce | ketchup | follows noun |
|---|---|---:|---:|---:|---:|---:|
| alphabet soup | own | 81% | 0% | 19% | 0% | yes |
| alphabet soup | suite | 81% | 0% | 19% | 0% | yes |
| cream cheese | own | 88% | 1% | 11% | 0% | no |
| cream cheese | suite | 89% | 0% | 11% | 0% | no |
| tomato sauce | own | 100% | 0% | 0% | 0% | no |
| tomato sauce | suite | 100% | 0% | 0% | 0% | no |
| ketchup | own | 56% | 0% | 44% | 0% | no |
| ketchup | suite | 55% | 0% | 45% | 0% | no |

### Closed loop: object pi0 actually lifted (> 5 cm), max 200 steps, seeds [100, 101, 102]

| prompt noun | phrasing | lifted per seed | correct |
|---|---|---|---:|
| alphabet soup | own | alphabet soup, alphabet soup, alphabet soup | 3/3 |
| alphabet soup | suite | alphabet soup, alphabet soup, alphabet soup | 3/3 |
| cream cheese | own | alphabet soup, alphabet soup, alphabet soup | 0/3 |
| cream cheese | suite | alphabet soup, alphabet soup, alphabet soup | 0/3 |
| tomato sauce | own | alphabet soup, alphabet soup, alphabet soup | 0/3 |
| tomato sauce | suite | alphabet soup, alphabet soup, alphabet soup | 0/3 |
| ketchup | own | alphabet soup, alphabet soup, alphabet soup | 0/3 |
| ketchup | suite | alphabet soup, alphabet soup, alphabet soup | 0/3 |

