# `prompt_steering` D: noun swap (does pi0 read the object noun?)

## Task 58: "pick up the ketchup and put it in the tray"

Objects: alphabet_soup_1, cream_cheese_1, tomato_sauce_1, ketchup_1, butter_1; true target ketchup_1

### Open loop: object nearest to pi0's predicted 50-step endpoint (share of 10 init states x 16 noises)

| prompt noun | phrasing | alphabet soup | cream cheese | tomato sauce | ketchup | butter | follows noun |
|---|---|---:|---:|---:|---:|---:|---:|
| alphabet soup | own | 100% | 0% | 0% | 0% | 0% | yes |
| alphabet soup | suite | 100% | 0% | 0% | 0% | 0% | yes |
| cream cheese | own | 3% | 62% | 0% | 0% | 34% | yes |
| cream cheese | suite | 1% | 61% | 0% | 0% | 38% | yes |
| tomato sauce | own | 28% | 19% | 0% | 0% | 52% | no |
| tomato sauce | suite | 18% | 22% | 0% | 0% | 60% | no |
| ketchup | own | 100% | 0% | 0% | 0% | 0% | no |
| ketchup | suite | 100% | 0% | 0% | 0% | 0% | no |
| butter | own | 100% | 0% | 0% | 0% | 0% | no |
| butter | suite | 100% | 0% | 0% | 0% | 0% | no |

### Closed loop: object pi0 actually lifted (> 5 cm), max 200 steps, seeds [100, 101, 102]

| prompt noun | phrasing | lifted per seed | correct |
|---|---|---|---:|
| alphabet soup | own | -, cream cheese, cream cheese | 0/3 |
| alphabet soup | suite | cream cheese, cream cheese, cream cheese | 0/3 |
| cream cheese | own | cream cheese, butter, - | 1/3 |
| cream cheese | suite | -, -, cream cheese | 1/3 |
| tomato sauce | own | -, -, - | 0/3 |
| tomato sauce | suite | -, -, - | 0/3 |
| ketchup | own | alphabet soup, alphabet soup, alphabet soup | 0/3 |
| ketchup | suite | alphabet soup, alphabet soup, alphabet soup | 0/3 |
| butter | own | cream cheese, cream cheese, cream cheese | 0/3 |
| butter | suite | cream cheese, cream cheese, cream cheese | 0/3 |

## Task 46: "pick up the alphabet soup and put it in the basket"

Objects: alphabet_soup_1, cream_cheese_1, tomato_sauce_1, ketchup_1; true target alphabet_soup_1

### Open loop: object nearest to pi0's predicted 50-step endpoint (share of 10 init states x 16 noises)

| prompt noun | phrasing | alphabet soup | cream cheese | tomato sauce | ketchup | follows noun |
|---|---|---:|---:|---:|---:|---:|
| alphabet soup | own | 100% | 0% | 0% | 0% | yes |
| alphabet soup | suite | 100% | 0% | 0% | 0% | yes |
| cream cheese | own | 100% | 0% | 0% | 0% | no |
| cream cheese | suite | 100% | 0% | 0% | 0% | no |
| tomato sauce | own | 100% | 0% | 0% | 0% | no |
| tomato sauce | suite | 100% | 0% | 0% | 0% | no |
| ketchup | own | 97% | 0% | 0% | 3% | no |
| ketchup | suite | 97% | 0% | 0% | 3% | no |

### Closed loop: object pi0 actually lifted (> 5 cm), max 200 steps, seeds [100, 101, 102]

| prompt noun | phrasing | lifted per seed | correct |
|---|---|---|---:|
| alphabet soup | own | -, -, tomato sauce | 0/3 |
| alphabet soup | suite | -, -, - | 0/3 |
| cream cheese | own | alphabet soup, alphabet soup, - | 0/3 |
| cream cheese | suite | alphabet soup, alphabet soup, alphabet soup | 0/3 |
| tomato sauce | own | alphabet soup, alphabet soup, - | 0/3 |
| tomato sauce | suite | alphabet soup, -, alphabet soup | 0/3 |
| ketchup | own | -, -, - | 0/3 |
| ketchup | suite | -, -, - | 0/3 |

