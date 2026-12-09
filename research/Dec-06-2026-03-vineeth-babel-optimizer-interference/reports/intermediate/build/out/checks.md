# Data checks

- A-adam-H-s1: 11 logged rounds after round 0 dropped (validity rule).
- A-adam-HR-s0: 16 logged rounds after round 64 dropped (validity rule).
- A-adam-HR-s0: ckpt_log.jsonl records checkpoint writes at rounds [80], after the valid round 64 given in validity.json (validity value applied as given).
- A-adam-HR-s1: 4 steps logged for a round without a round record (live partial round); dropped.
- A-adam-HRsep-s0: 2 steps logged for a round without a round record (live partial round); dropped.
- A-adam-HRsep-s1: 64 logged rounds after round 0 dropped (validity rule).
- A-adam-HRsep-s1: ckpt_log.jsonl records checkpoint writes at rounds [16, 32, 48, 64], after the valid round 0 given in validity.json (validity value applied as given).
- A-muon-H-s0: 4 steps logged for a round without a round record (live partial round); dropped.
- A-muon-HR-s1: 16 logged rounds after round 64 dropped (validity rule).
- A-muon-HR-s1: ckpt_log.jsonl records checkpoint writes at rounds [80], after the valid round 64 given in validity.json (validity value applied as given).
- A-sgd-HR-s1: 6 logged rounds after round 80 dropped (validity rule).
- A-soap-H-s1: 16 logged rounds after round 80 dropped (validity rule).
- A-soap-H-s1: ckpt_log.jsonl records checkpoint writes at rounds [96], after the valid round 80 given in validity.json (validity value applied as given).
- A-soap-HR-s0: 4 steps logged for a round without a round record (live partial round); dropped.
- A-soap-HR-s1: 16 logged rounds after round 48 dropped (validity rule).
- A-soap-HR-s1: ckpt_log.jsonl records checkpoint writes at rounds [64], after the valid round 48 given in validity.json (validity value applied as given).
