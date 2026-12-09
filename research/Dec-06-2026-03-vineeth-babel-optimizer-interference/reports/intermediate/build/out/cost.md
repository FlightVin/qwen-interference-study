# Cost per run

GPU-hours = (round seconds + held-out eval seconds) / 3600, one GPU per run; start-up and checkpoint time are not included. Valid = rounds kept by the validity rule; logged = all rounds run so far, including dropped ones.

| run | status | valid rounds | gen tokens / round | seconds / round | math tokens / answer | puzzle tokens / answer | GPU-h (valid) | GPU-h (logged incl. dropped) | job starts |
|---|---|---|---|---|---|---|---|---|---|
| A-sgd-H-s0 | incomplete | 65 | 411289 | 298 | 3213 | n/a | 9.85 | 9.85 | 1 |
| A-sgd-HR-s0 | incomplete | 83 | 359991 | 275 | 1956 | 856 | 8.62 | 8.62 | 1 |
| A-sgd-HR-s1 | incomplete | 80 | 604160 | 478 | 3218 | 1502 | 16.42 | 18.85 | 2 |
| A-adam-H-s1 | no valid rounds | 0 | n/a | n/a | n/a | n/a | 0.00 | 0.77 | 1 |
| A-adam-HR-s0 | incomplete | 64 | 522874 | 425 | 3027 | 1058 | 10.98 | 14.34 | 3 |
| A-adam-HR-s1 | incomplete | 63 | 454352 | 389 | 2591 | 959 | 8.11 | 8.11 | 1 |
| A-adam-HRsep-s0 | incomplete | 58 | 452622 | 371 | 2583 | 953 | 7.29 | 7.29 | 3 |
| A-adam-HRsep-s1 | no valid rounds | 0 | n/a | n/a | n/a | n/a | 0.00 | 12.80 | 2 |
| A-soap-H-s0 | incomplete | 91 | 287566 | 247 | 2247 | n/a | 8.15 | 8.15 | 1 |
| A-soap-H-s1 | incomplete | 80 | 356926 | 299 | 2788 | n/a | 9.57 | 12.56 | 2 |
| A-soap-HR-s0 | incomplete | 63 | 399978 | 399 | 2533 | 592 | 7.98 | 7.98 | 1 |
| A-soap-HR-s1 | incomplete | 48 | 594639 | 511 | 2956 | 1689 | 9.07 | 14.87 | 2 |
| A-muon-H-s0 | incomplete | 63 | 457534 | 347 | 3574 | n/a | 8.15 | 8.15 | 1 |
| A-muon-H-s1 | DONE | 128 | 636286 | 583 | 4971 | n/a | 31.54 | 31.54 | 2 |
| A-muon-HR-s0 | incomplete | 62 | 500890 | 415 | 2808 | 1105 | 8.68 | 8.68 | 1 |
| A-muon-HR-s1 | incomplete | 64 | 707795 | 607 | 3528 | 2002 | 17.44 | 24.33 | 2 |

Total GPU-hours (valid): 161.9; logged incl. dropped: 196.9.
Representative optimizer for the tokens figure: muon.
