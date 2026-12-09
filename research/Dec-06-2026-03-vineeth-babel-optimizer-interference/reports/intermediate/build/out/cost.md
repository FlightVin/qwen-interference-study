# Cost per run

GPU-hours = (round seconds + held-out eval seconds) / 3600, one GPU per run; start-up and checkpoint time are not included. Valid = rounds kept by the validity rule; logged = all rounds run so far, including dropped ones.

| run | status | valid rounds | gen tokens / round | seconds / round | math tokens / answer | puzzle tokens / answer | GPU-h (valid) | GPU-h (logged incl. dropped) | job starts |
|---|---|---|---|---|---|---|---|---|---|
| A-sgd-H-s0 | incomplete | 105 | 530924 | 418 | 4148 | n/a | 19.81 | 19.81 | 1 |
| A-sgd-HR-s0 | DONE | 128 | 413810 | 347 | 2172 | 1060 | 18.63 | 18.63 | 1 |
| A-sgd-HR-s1 | incomplete | 80 | 604160 | 478 | 3218 | 1502 | 16.42 | 18.85 | 2 |
| A-adam-H-s1 | no valid rounds | 0 | n/a | n/a | n/a | n/a | 0.00 | 0.77 | 1 |
| A-adam-HR-s0 | incomplete | 64 | 522874 | 425 | 3027 | 1058 | 10.98 | 14.34 | 3 |
| A-adam-HR-s1 | incomplete | 111 | 541197 | 472 | 3036 | 1192 | 19.08 | 19.08 | 1 |
| A-adam-HRsep-s0 | incomplete | 99 | 537931 | 450 | 2983 | 1220 | 17.16 | 17.16 | 3 |
| A-adam-HRsep-s1 | no valid rounds | 0 | n/a | n/a | n/a | n/a | 0.00 | 12.80 | 2 |
| A-soap-H-s0 | DONE | 128 | 314641 | 273 | 2458 | n/a | 14.19 | 14.19 | 1 |
| A-soap-H-s1 | incomplete | 80 | 356926 | 299 | 2788 | n/a | 9.57 | 12.56 | 2 |
| A-soap-HR-s0 | incomplete | 109 | 479027 | 476 | 3059 | 683 | 17.80 | 17.80 | 1 |
| A-soap-HR-s1 | incomplete | 48 | 594639 | 511 | 2956 | 1689 | 9.07 | 14.87 | 2 |
| A-soap-HRsep-s0 | incomplete | 32 | 348867 | 346 | 2192 | 534 | 3.68 | 3.68 | 1 |
| A-soap-HRsep-s1 | incomplete | 3 | 318867 | 389 | 2036 | 455 | 0.32 | 0.32 | 1 |
| A-muon-H-s0 | incomplete | 103 | 521384 | 409 | 4073 | n/a | 18.64 | 18.64 | 1 |
| A-muon-H-s1 | DONE | 128 | 636286 | 583 | 4971 | n/a | 31.54 | 31.54 | 2 |
| A-muon-HR-s0 | incomplete | 95 | 625858 | 504 | 3152 | 1738 | 18.74 | 18.74 | 1 |
| A-muon-HR-s1 | incomplete | 64 | 707795 | 607 | 3528 | 2002 | 17.44 | 24.33 | 2 |

Total GPU-hours (valid): 243.1; logged incl. dropped: 278.1.
Representative optimizer for the tokens figure: soap.
