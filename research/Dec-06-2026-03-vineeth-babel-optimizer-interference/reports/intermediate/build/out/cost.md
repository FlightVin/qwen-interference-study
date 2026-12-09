# Cost per run

GPU-hours = (round seconds + held-out eval seconds) / 3600, one GPU per run; start-up and checkpoint time are not included. Valid = rounds kept by the validity rule; logged = all rounds run so far, including dropped ones.

| run | status | valid rounds | gen tokens / round | seconds / round | math tokens / answer | puzzle tokens / answer | GPU-h (valid) | GPU-h (logged incl. dropped) | job starts |
|---|---|---|---|---|---|---|---|---|---|
| A-sgd-H-s0 | incomplete | 111 | 548517 | 433 | 4285 | n/a | 20.99 | 20.99 | 1 |
| A-sgd-HR-s0 | DONE | 128 | 413810 | 347 | 2172 | 1060 | 18.63 | 18.63 | 1 |
| A-sgd-HR-s1 | incomplete | 80 | 604160 | 478 | 3218 | 1502 | 16.42 | 18.85 | 2 |
| A-adam-H-s0 | incomplete | 63 | 314429 | 229 | 2456 | n/a | 4.94 | 4.94 | 1 |
| A-adam-H-s1 | incomplete | 36 | 316748 | 218 | 2475 | n/a | 2.98 | 2.98 | 2 |
| A-adam-HR-s0 | incomplete | 67 | 525618 | 429 | 3054 | 1052 | 11.40 | 11.40 | 4 |
| A-adam-HR-s1 | DONE | 128 | 564204 | 498 | 3183 | 1225 | 25.92 | 25.92 | 1 |
| A-adam-HRsep-s0 | incomplete | 127 | 579237 | 488 | 3218 | 1307 | 23.01 | 23.01 | 3 |
| A-adam-HRsep-s1 | incomplete | 7 | 312842 | 229 | 1935 | 509 | 0.45 | 0.45 | 3 |
| A-soap-H-s0 | DONE | 128 | 314641 | 273 | 2458 | n/a | 14.19 | 14.19 | 1 |
| A-soap-H-s1 | incomplete | 80 | 356926 | 299 | 2788 | n/a | 9.57 | 12.56 | 2 |
| A-soap-HR-s0 | DONE | 128 | 507410 | 503 | 3225 | 739 | 24.37 | 24.37 | 1 |
| A-soap-HR-s1 | incomplete | 48 | 594639 | 511 | 2956 | 1689 | 9.07 | 14.87 | 2 |
| A-soap-HRsep-s0 | incomplete | 63 | 473771 | 485 | 2954 | 747 | 9.77 | 9.77 | 1 |
| A-soap-HRsep-s1 | incomplete | 43 | 540398 | 536 | 2640 | 1582 | 7.74 | 7.74 | 1 |
| A-muon-H-s0 | DONE | 128 | 514742 | 406 | 4021 | n/a | 23.05 | 23.05 | 1 |
| A-muon-H-s1 | DONE | 128 | 636286 | 583 | 4971 | n/a | 31.54 | 31.54 | 2 |
| A-muon-HR-s0 | incomplete | 118 | 688424 | 552 | 3093 | 2286 | 25.93 | 25.93 | 1 |
| A-muon-HR-s1 | incomplete | 64 | 707795 | 607 | 3528 | 2002 | 17.44 | 24.33 | 2 |

Total GPU-hours (valid): 297.4; logged incl. dropped: 315.5.
Representative optimizer for the tokens figure: soap.
