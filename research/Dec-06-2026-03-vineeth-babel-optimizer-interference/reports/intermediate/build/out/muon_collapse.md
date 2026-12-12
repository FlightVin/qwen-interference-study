# Muon collapse check (post hoc, exploratory)

Math update = u_norm (math-only runs) or the exact math part uH_norm_attr (separate-state runs); not available for Muon shared-state runs. Zero step = no math answer with a nonzero advantage. Lead/lag = Spearman correlation over 8-round blocks (descriptive).

## Pooled over all valid steps

| run | steps without / with math gradient | math update, without | with | ratio |
|---|---|---|---|---|
| A-muon-H-s0 | 297 / 215 | 0.0742 | 0.0762 | 0.97 |
| A-muon-H-s1 | 222 / 290 | 0.0768 | 0.0768 | 1.00 |
| A-muon-HRsep-s0 | 304 / 120 | 0.0756 | 0.0770 | 0.98 |
| A-muon-HRsep-s1 | 237 / 207 | 0.0726 | 0.0772 | 0.94 |
| A-muon-HR-s0 | 212 / 300 | n/a | n/a | n/a |
| A-muon-HR-s1 | 208 / 304 | n/a | n/a | n/a |
| A-adam-H-s0 | 100 / 412 | 0.0163 | 0.0182 | 0.89 |
| A-adam-H-s1 | 105 / 407 | 0.0163 | 0.0189 | 0.86 |
| A-soap-H-s0 | 95 / 417 | 0.0257 | 0.0314 | 0.82 |
| A-soap-H-s1 | 92 / 420 | 0.0257 | 0.0309 | 0.83 |

## Per 16-round block

| run | rounds | zero-gradient steps % | update ratio (without/with) | math truncated % | math tokens | math success % |
|---|---|---|---|---|---|---|
| A-muon-H-s0 | 1-16 | 31 | 1.00 | 2 | 2604 | 7.1 |
| A-muon-H-s0 | 17-32 | 38 | 1.00 | 12 | 4095 | 9.5 |
| A-muon-H-s0 | 33-48 | 47 | 1.01 | 14 | 3997 | 8.3 |
| A-muon-H-s0 | 49-64 | 53 | 1.01 | 12 | 3670 | 9.5 |
| A-muon-H-s0 | 65-80 | 62 | 1.03 | 37 | 4745 | 5.9 |
| A-muon-H-s0 | 81-96 | 78 | 1.03 | 42 | 4796 | 5.0 |
| A-muon-H-s0 | 97-112 | 88 | 1.07 | 59 | 5667 | 3.1 |
| A-muon-H-s0 | 113-128 | 67 | 1.03 | 20 | 2598 | 6.6 |
| A-muon-H-s1 | 1-16 | 31 | 1.01 | 2 | 2463 | 6.7 |
| A-muon-H-s1 | 17-32 | 23 | 1.01 | 18 | 4144 | 11.7 |
| A-muon-H-s1 | 33-48 | 39 | 1.01 | 37 | 5510 | 12.8 |
| A-muon-H-s1 | 49-64 | 39 | 1.01 | 43 | 6075 | 10.4 |
| A-muon-H-s1 | 65-80 | 44 | 1.01 | 43 | 5886 | 8.6 |
| A-muon-H-s1 | 81-96 | 58 | 1.02 | 48 | 5876 | 9.5 |
| A-muon-H-s1 | 97-112 | 55 | 1.02 | 34 | 5319 | 8.0 |
| A-muon-H-s1 | 113-128 | 58 | 1.03 | 21 | 4496 | 9.3 |
| A-muon-HRsep-s0 | 1-16 | 41 | 1.00 | 1 | 1911 | 5.1 |
| A-muon-HRsep-s0 | 17-32 | 39 | 1.01 | 5 | 2946 | 10.8 |
| A-muon-HRsep-s0 | 33-48 | 52 | 1.02 | 16 | 4357 | 11.3 |
| A-muon-HRsep-s0 | 49-64 | 81 | 1.01 | 58 | 6347 | 2.7 |
| A-muon-HRsep-s0 | 65-80 | 100 | n/a | 94 | 7877 | 0.0 |
| A-muon-HRsep-s0 | 81-96 | 100 | n/a | 95 | 7938 | 0.0 |
| A-muon-HRsep-s0 | 97-106 | 100 | n/a | 90 | 7631 | 0.0 |
| A-muon-HRsep-s1 | 1-16 | 23 | 1.02 | 2 | 2522 | 7.2 |
| A-muon-HRsep-s1 | 17-32 | 28 | 1.01 | 5 | 3224 | 14.4 |
| A-muon-HRsep-s1 | 33-48 | 39 | 1.01 | 10 | 3473 | 15.8 |
| A-muon-HRsep-s1 | 49-64 | 45 | 1.01 | 13 | 3741 | 9.9 |
| A-muon-HRsep-s1 | 65-80 | 62 | 1.01 | 42 | 5826 | 5.3 |
| A-muon-HRsep-s1 | 81-96 | 83 | 1.03 | 79 | 7437 | 2.1 |
| A-muon-HRsep-s1 | 97-111 | 95 | 1.04 | 77 | 7553 | 0.9 |
| A-muon-HR-s0 | 1-16 | 28 | n/a | 1 | 2063 | 6.1 |
| A-muon-HR-s0 | 17-32 | 39 | n/a | 4 | 2516 | 10.1 |
| A-muon-HR-s0 | 33-48 | 31 | n/a | 6 | 2816 | 15.0 |
| A-muon-HR-s0 | 49-64 | 36 | n/a | 19 | 4027 | 14.7 |
| A-muon-HR-s0 | 65-80 | 48 | n/a | 23 | 4148 | 16.7 |
| A-muon-HR-s0 | 81-96 | 47 | n/a | 16 | 3323 | 16.2 |
| A-muon-HR-s0 | 97-112 | 48 | n/a | 12 | 3157 | 18.4 |
| A-muon-HR-s0 | 113-128 | 53 | n/a | 7 | 2453 | 14.1 |
| A-muon-HR-s1 | 1-16 | 25 | n/a | 2 | 2302 | 9.0 |
| A-muon-HR-s1 | 17-32 | 16 | n/a | 4 | 2890 | 16.2 |
| A-muon-HR-s1 | 33-48 | 38 | n/a | 23 | 4319 | 17.2 |
| A-muon-HR-s1 | 49-64 | 30 | n/a | 32 | 4600 | 17.9 |
| A-muon-HR-s1 | 65-80 | 41 | n/a | 34 | 5039 | 20.7 |
| A-muon-HR-s1 | 81-96 | 58 | n/a | 30 | 4778 | 19.6 |
| A-muon-HR-s1 | 97-112 | 58 | n/a | 32 | 4728 | 17.5 |
| A-muon-HR-s1 | 113-128 | 61 | n/a | 30 | 4714 | 13.3 |
| A-adam-H-s0 | 1-16 | 27 | 0.83 | 1 | 1838 | 5.1 |
| A-adam-H-s0 | 17-32 | 38 | 0.83 | 1 | 1863 | 8.2 |
| A-adam-H-s0 | 33-48 | 25 | 0.89 | 3 | 2608 | 13.1 |
| A-adam-H-s0 | 49-64 | 19 | 0.93 | 10 | 3650 | 20.6 |
| A-adam-H-s0 | 65-80 | 14 | 0.90 | 16 | 4198 | 25.2 |
| A-adam-H-s0 | 81-96 | 9 | 0.83 | 17 | 4053 | 27.6 |
| A-adam-H-s0 | 97-112 | 12 | 0.93 | 15 | 3837 | 30.6 |
| A-adam-H-s0 | 113-128 | 12 | 0.94 | 18 | 3869 | 36.2 |
| A-adam-H-s1 | 1-16 | 25 | 0.71 | 1 | 2140 | 5.5 |
| A-adam-H-s1 | 17-32 | 23 | 0.81 | 2 | 2685 | 11.1 |
| A-adam-H-s1 | 33-48 | 20 | 0.86 | 8 | 3588 | 17.7 |
| A-adam-H-s1 | 49-64 | 20 | 0.98 | 16 | 4215 | 23.8 |
| A-adam-H-s1 | 65-80 | 22 | 0.90 | 17 | 4210 | 26.8 |
| A-adam-H-s1 | 81-96 | 17 | 0.91 | 15 | 4081 | 26.9 |
| A-adam-H-s1 | 97-112 | 17 | 0.88 | 20 | 4419 | 29.9 |
| A-adam-H-s1 | 113-128 | 19 | 0.86 | 30 | 4930 | 30.6 |
| A-soap-H-s0 | 1-16 | 31 | 0.74 | 1 | 1747 | 4.3 |
| A-soap-H-s0 | 17-32 | 31 | 0.85 | 1 | 1985 | 9.7 |
| A-soap-H-s0 | 33-48 | 23 | 0.86 | 1 | 2160 | 16.4 |
| A-soap-H-s0 | 49-64 | 12 | 0.79 | 2 | 2285 | 22.2 |
| A-soap-H-s0 | 65-80 | 12 | 0.82 | 4 | 2687 | 30.5 |
| A-soap-H-s0 | 81-96 | 9 | 0.87 | 5 | 2768 | 37.1 |
| A-soap-H-s0 | 97-112 | 12 | 0.92 | 5 | 2916 | 39.7 |
| A-soap-H-s0 | 113-128 | 16 | 0.86 | 8 | 3117 | 42.2 |
| A-soap-H-s1 | 1-16 | 23 | 0.84 | 1 | 2232 | 6.3 |
| A-soap-H-s1 | 17-32 | 20 | 0.90 | 1 | 2481 | 12.9 |
| A-soap-H-s1 | 33-48 | 16 | 0.81 | 4 | 2888 | 19.1 |
| A-soap-H-s1 | 49-64 | 20 | 0.82 | 7 | 3293 | 26.5 |
| A-soap-H-s1 | 65-80 | 16 | 0.84 | 8 | 3048 | 31.2 |
| A-soap-H-s1 | 81-96 | 14 | 0.83 | 6 | 2877 | 35.5 |
| A-soap-H-s1 | 97-112 | 17 | 0.80 | 6 | 2658 | 39.4 |
| A-soap-H-s1 | 113-128 | 17 | 0.83 | 8 | 2846 | 42.6 |

## Lead/lag over 8-round blocks (Spearman)

| run | blocks | zero share vs truncation (level) | zero share -> later truncation change | truncation -> later zero-share change |
|---|---|---|---|---|
| A-muon-H-s0 | 16 | 0.83 | -0.19 | 0.12 |
| A-muon-H-s1 | 16 | 0.37 | -0.64 | 0.22 |
| A-muon-HRsep-s0 | 14 | 0.85 | -0.51 | -0.12 |
| A-muon-HRsep-s1 | 14 | 0.95 | 0.05 | 0.10 |
| A-muon-HR-s0 | 16 | 0.46 | -0.49 | 0.02 |
| A-muon-HR-s1 | 16 | 0.39 | -0.23 | 0.29 |
| A-adam-H-s0 | 16 | -0.75 | 0.09 | 0.25 |
| A-adam-H-s1 | 16 | -0.18 | -0.30 | 0.19 |
| A-soap-H-s0 | 16 | -0.55 | -0.47 | 0.40 |
| A-soap-H-s1 | 16 | -0.35 | 0.32 | 0.19 |
