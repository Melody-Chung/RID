# `prompt_steering` D: noun swap (does pi0 read the object noun?)

Model config: pi0_libero, horizon 50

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

### Open loop (horizon-free): object best aligned with the first 10 predicted steps (horizontal direction)

| prompt noun | phrasing | alphabet soup | cream cheese | tomato sauce | ketchup | butter | follows noun |
|---|---|---:|---:|---:|---:|---:|---:|
| alphabet soup | own | 8% | 89% | 0% | 0% | 4% | no |
| alphabet soup | suite | 8% | 90% | 0% | 0% | 2% | no |
| cream cheese | own | 1% | 69% | 0% | 0% | 31% | yes |
| cream cheese | suite | 1% | 57% | 0% | 0% | 42% | yes |
| tomato sauce | own | 0% | 44% | 0% | 0% | 56% | no |
| tomato sauce | suite | 0% | 42% | 0% | 0% | 57% | no |
| ketchup | own | 7% | 88% | 0% | 0% | 5% | no |
| ketchup | suite | 9% | 89% | 0% | 0% | 2% | no |
| butter | own | 3% | 91% | 0% | 0% | 6% | no |
| butter | suite | 1% | 92% | 0% | 0% | 7% | no |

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

### Open loop (horizon-free): object best aligned with the first 10 predicted steps (horizontal direction)

| prompt noun | phrasing | alphabet soup | cream cheese | tomato sauce | ketchup | follows noun |
|---|---|---:|---:|---:|---:|---:|
| alphabet soup | own | 99% | 0% | 1% | 0% | yes |
| alphabet soup | suite | 99% | 0% | 1% | 0% | yes |
| cream cheese | own | 100% | 0% | 0% | 0% | no |
| cream cheese | suite | 100% | 0% | 0% | 0% | no |
| tomato sauce | own | 100% | 0% | 0% | 0% | no |
| tomato sauce | suite | 100% | 0% | 0% | 0% | no |
| ketchup | own | 98% | 0% | 2% | 0% | no |
| ketchup | suite | 99% | 0% | 1% | 0% | no |

