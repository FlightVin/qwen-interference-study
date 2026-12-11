# Cost per run

GPU-hours = (round seconds + held-out eval seconds) / 3600, one GPU per run; start-up and checkpoint time are not included. Valid = rounds kept by the validity rule; logged = all rounds run so far, including dropped ones.

| run | status | valid rounds | gen tokens / round | seconds / round | math tokens / answer | puzzle tokens / answer | GPU-h (valid) | GPU-h (logged incl. dropped) | job starts |
|---|---|---|---|---|---|---|---|---|---|
| A-sgd-H-s0 | incomplete | 111 | 548517 | 433 | 4285 | n/a | 20.99 | 20.99 | 1 |
| A-sgd-HR-s0 | DONE | 128 | 413810 | 347 | 2172 | 1060 | 18.63 | 18.63 | 1 |
| A-sgd-HR-s1 | incomplete | 80 | 604160 | 478 | 3218 | 1502 | 16.42 | 18.85 | 2 |
| A-adam-H-s0 | DONE | 128 | 414664 | 338 | 3240 | n/a | 18.58 | 18.58 | 1 |
| A-adam-H-s1 | DONE | 128 | 484273 | 403 | 3783 | n/a | 23.31 | 23.31 | 2 |
| A-adam-HR-s0 | DONE | 128 | 645656 | 558 | 3651 | 1393 | 29.09 | 29.09 | 5 |
| A-adam-HR-s1 | DONE | 128 | 564204 | 498 | 3183 | 1225 | 25.92 | 25.92 | 1 |
| A-adam-HRsep-s0 | DONE | 128 | 580661 | 491 | 3232 | 1304 | 25.75 | 25.75 | 3 |
| A-adam-HRsep-s1 | incomplete | 127 | 700503 | 625 | 4096 | 1377 | 30.21 | 30.21 | 6 |
| A-soap-H-s0 | DONE | 128 | 314641 | 273 | 2458 | n/a | 14.19 | 14.19 | 1 |
| A-soap-H-s1 | DONE | 128 | 357182 | 309 | 2790 | n/a | 16.26 | 16.26 | 3 |
| A-soap-HR-s0 | DONE | 128 | 507410 | 503 | 3225 | 739 | 24.37 | 24.37 | 1 |
| A-soap-HR-s1 | incomplete | 95 | 722447 | 645 | 3533 | 2111 | 22.94 | 22.94 | 5 |
| A-soap-HRsep-s0 | DONE | 128 | 610554 | 623 | 3795 | 975 | 31.04 | 31.04 | 1 |
| A-soap-HRsep-s1 | incomplete | 96 | 460735 | 459 | 2539 | 1060 | 15.56 | 15.56 | 4 |
| A-muon-H-s0 | DONE | 128 | 514742 | 406 | 4021 | n/a | 23.05 | 23.05 | 1 |
| A-muon-H-s1 | DONE | 128 | 636286 | 583 | 4971 | n/a | 31.54 | 31.54 | 2 |
| A-muon-HR-s0 | DONE | 128 | 703801 | 564 | 3063 | 2436 | 30.51 | 30.51 | 1 |
| A-muon-HR-s1 | DONE | 128 | 817757 | 689 | 4171 | 2217 | 37.71 | 37.71 | 3 |
| A-muon-HRsep-s0 | incomplete | 76 | 754049 | 630 | 4514 | 1377 | 19.39 | 19.39 | 4 |
| A-muon-HRsep-s1 | incomplete | 79 | 729015 | 607 | 3725 | 1970 | 17.81 | 17.81 | 2 |
| A-adam-H-s0-rep | DONE | 128 | 337638 | 265 | 2638 | n/a | 13.70 | 13.70 | 1 |

Total GPU-hours (valid): 507.0; logged incl. dropped: 509.4.
Representative optimizer for the tokens figure: adam.
