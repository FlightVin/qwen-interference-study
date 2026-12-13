# Training success per 16-round block (%)

Mean over the block's valid rounds of per-round success on the round's training answers (math: 128 answers; puzzle: 128 answers in mixed runs). Math truncated = share of math training answers at the token limit.

| run | rounds | math success % | puzzle success % | math truncated % | note |
|---|---|---|---|---|---|
| A-sgd-H-s0 | 1-16 | 5.4 | n/a | 1.0 |  |
| A-sgd-H-s0 | 17-32 | 4.5 | n/a | 2.4 |  |
| A-sgd-H-s0 | 33-48 | 5.4 | n/a | 11.3 |  |
| A-sgd-H-s0 | 49-64 | 5.6 | n/a | 22.3 |  |
| A-sgd-H-s0 | 65-80 | 5.2 | n/a | 35.2 |  |
| A-sgd-H-s0 | 81-96 | 3.6 | n/a | 55.0 |  |
| A-sgd-H-s0 | 97-111 | 3.0 | n/a | 76.4 | partial |
| A-sgd-HR-s0 | 1-16 | 4.2 | 4.6 | 1.4 |  |
| A-sgd-HR-s0 | 17-32 | 3.0 | 8.9 | 1.3 |  |
| A-sgd-HR-s0 | 33-48 | 3.0 | 14.4 | 1.4 |  |
| A-sgd-HR-s0 | 49-64 | 2.9 | 28.0 | 0.8 |  |
| A-sgd-HR-s0 | 65-80 | 3.0 | 35.4 | 4.5 |  |
| A-sgd-HR-s0 | 81-96 | 2.7 | 41.5 | 5.9 |  |
| A-sgd-HR-s0 | 97-112 | 2.7 | 45.5 | 9.7 |  |
| A-sgd-HR-s0 | 113-128 | 2.9 | 49.9 | 16.7 |  |
| A-sgd-HR-s1 | 1-16 | 4.7 | 8.9 | 1.3 |  |
| A-sgd-HR-s1 | 17-32 | 4.3 | 18.0 | 2.8 |  |
| A-sgd-HR-s1 | 33-48 | 4.7 | 29.2 | 6.5 |  |
| A-sgd-HR-s1 | 49-64 | 4.5 | 36.3 | 10.0 |  |
| A-sgd-HR-s1 | 65-80 | 4.6 | 36.9 | 23.6 |  |
| A-adam-H-s0 | 1-16 | 5.1 | n/a | 0.7 |  |
| A-adam-H-s0 | 17-32 | 8.2 | n/a | 0.7 |  |
| A-adam-H-s0 | 33-48 | 13.1 | n/a | 3.1 |  |
| A-adam-H-s0 | 49-64 | 20.6 | n/a | 10.3 |  |
| A-adam-H-s0 | 65-80 | 25.2 | n/a | 16.4 |  |
| A-adam-H-s0 | 81-96 | 27.6 | n/a | 17.3 |  |
| A-adam-H-s0 | 97-112 | 30.6 | n/a | 15.1 |  |
| A-adam-H-s0 | 113-128 | 36.2 | n/a | 18.5 |  |
| A-adam-H-s1 | 1-16 | 5.5 | n/a | 0.9 |  |
| A-adam-H-s1 | 17-32 | 11.1 | n/a | 1.8 |  |
| A-adam-H-s1 | 33-48 | 17.7 | n/a | 8.2 |  |
| A-adam-H-s1 | 49-64 | 23.8 | n/a | 15.6 |  |
| A-adam-H-s1 | 65-80 | 26.8 | n/a | 17.4 |  |
| A-adam-H-s1 | 81-96 | 26.9 | n/a | 14.9 |  |
| A-adam-H-s1 | 97-112 | 29.9 | n/a | 20.2 |  |
| A-adam-H-s1 | 113-128 | 30.6 | n/a | 30.5 |  |
| A-adam-HR-s0 | 1-16 | 4.8 | 11.1 | 0.5 |  |
| A-adam-HR-s0 | 17-32 | 8.3 | 34.9 | 2.3 |  |
| A-adam-HR-s0 | 33-48 | 12.5 | 53.9 | 5.5 |  |
| A-adam-HR-s0 | 49-64 | 15.4 | 64.4 | 9.5 |  |
| A-adam-HR-s0 | 65-80 | 19.2 | 70.5 | 11.6 |  |
| A-adam-HR-s0 | 81-96 | 25.3 | 72.2 | 16.7 |  |
| A-adam-HR-s0 | 97-112 | 27.1 | 72.9 | 21.3 |  |
| A-adam-HR-s0 | 113-128 | 29.7 | 77.9 | 24.2 |  |
| A-adam-HR-s1 | 1-16 | 4.9 | 9.8 | 0.9 |  |
| A-adam-HR-s1 | 17-32 | 7.3 | 25.8 | 1.8 |  |
| A-adam-HR-s1 | 33-48 | 9.2 | 41.6 | 4.1 |  |
| A-adam-HR-s1 | 49-64 | 12.9 | 54.1 | 6.3 |  |
| A-adam-HR-s1 | 65-80 | 18.9 | 63.5 | 8.3 |  |
| A-adam-HR-s1 | 81-96 | 22.4 | 71.8 | 9.1 |  |
| A-adam-HR-s1 | 97-112 | 26.3 | 77.6 | 13.2 |  |
| A-adam-HR-s1 | 113-128 | 29.7 | 78.8 | 18.7 |  |
| A-adam-HRsep-s0 | 1-16 | 5.6 | 13.4 | 1.0 |  |
| A-adam-HRsep-s0 | 17-32 | 7.1 | 34.9 | 1.4 |  |
| A-adam-HRsep-s0 | 33-48 | 15.2 | 50.5 | 3.6 |  |
| A-adam-HRsep-s0 | 49-64 | 16.8 | 56.5 | 6.7 |  |
| A-adam-HRsep-s0 | 65-80 | 22.6 | 61.9 | 8.3 |  |
| A-adam-HRsep-s0 | 81-96 | 21.7 | 60.5 | 14.4 |  |
| A-adam-HRsep-s0 | 97-112 | 20.2 | 66.2 | 16.3 |  |
| A-adam-HRsep-s0 | 113-128 | 24.2 | 64.7 | 16.7 |  |
| A-adam-HRsep-s1 | 1-16 | 5.8 | 10.4 | 1.2 |  |
| A-adam-HRsep-s1 | 17-32 | 12.7 | 29.2 | 3.9 |  |
| A-adam-HRsep-s1 | 33-48 | 18.0 | 50.0 | 11.6 |  |
| A-adam-HRsep-s1 | 49-64 | 24.7 | 59.1 | 19.2 |  |
| A-adam-HRsep-s1 | 65-80 | 26.9 | 58.8 | 23.8 |  |
| A-adam-HRsep-s1 | 81-96 | 28.6 | 65.7 | 23.2 |  |
| A-adam-HRsep-s1 | 97-112 | 30.6 | 65.1 | 19.5 |  |
| A-adam-HRsep-s1 | 113-128 | 29.3 | 65.9 | 23.1 |  |
| A-soap-H-s0 | 1-16 | 4.3 | n/a | 0.6 |  |
| A-soap-H-s0 | 17-32 | 9.7 | n/a | 0.7 |  |
| A-soap-H-s0 | 33-48 | 16.4 | n/a | 1.1 |  |
| A-soap-H-s0 | 49-64 | 22.2 | n/a | 1.6 |  |
| A-soap-H-s0 | 65-80 | 30.5 | n/a | 4.4 |  |
| A-soap-H-s0 | 81-96 | 37.1 | n/a | 4.5 |  |
| A-soap-H-s0 | 97-112 | 39.7 | n/a | 5.4 |  |
| A-soap-H-s0 | 113-128 | 42.2 | n/a | 7.5 |  |
| A-soap-H-s1 | 1-16 | 6.3 | n/a | 0.8 |  |
| A-soap-H-s1 | 17-32 | 12.9 | n/a | 1.3 |  |
| A-soap-H-s1 | 33-48 | 19.1 | n/a | 3.5 |  |
| A-soap-H-s1 | 49-64 | 26.5 | n/a | 7.1 |  |
| A-soap-H-s1 | 65-80 | 31.2 | n/a | 7.5 |  |
| A-soap-H-s1 | 81-96 | 35.5 | n/a | 6.4 |  |
| A-soap-H-s1 | 97-112 | 39.4 | n/a | 5.9 |  |
| A-soap-H-s1 | 113-128 | 42.6 | n/a | 7.7 |  |
| A-soap-HR-s0 | 1-16 | 4.7 | 6.0 | 0.4 |  |
| A-soap-HR-s0 | 17-32 | 8.0 | 30.3 | 1.1 |  |
| A-soap-HR-s0 | 33-48 | 13.3 | 47.9 | 1.5 |  |
| A-soap-HR-s0 | 49-64 | 19.7 | 61.7 | 4.2 |  |
| A-soap-HR-s0 | 65-80 | 24.9 | 68.7 | 6.9 |  |
| A-soap-HR-s0 | 81-96 | 29.0 | 76.0 | 10.6 |  |
| A-soap-HR-s0 | 97-112 | 35.6 | 79.9 | 13.1 |  |
| A-soap-HR-s0 | 113-128 | 41.1 | 84.2 | 16.8 |  |
| A-soap-HR-s1 | 1-16 | 5.6 | 9.7 | 0.8 |  |
| A-soap-HR-s1 | 17-32 | 11.5 | 28.3 | 2.9 |  |
| A-soap-HR-s1 | 33-48 | 21.4 | 46.1 | 8.8 |  |
| A-soap-HR-s1 | 49-64 | 27.8 | 53.0 | 12.6 |  |
| A-soap-HR-s1 | 65-80 | 33.6 | 56.2 | 14.2 |  |
| A-soap-HR-s1 | 81-96 | 38.7 | 58.5 | 15.7 |  |
| A-soap-HR-s1 | 97-112 | 41.4 | 63.3 | 21.8 |  |
| A-soap-HR-s1 | 113-128 | 42.4 | 64.6 | 25.5 |  |
| A-soap-HRsep-s0 | 1-16 | 5.5 | 10.0 | 0.5 |  |
| A-soap-HRsep-s0 | 17-32 | 11.5 | 38.8 | 0.9 |  |
| A-soap-HRsep-s0 | 33-48 | 20.6 | 59.3 | 3.7 |  |
| A-soap-HRsep-s0 | 49-64 | 27.4 | 67.0 | 13.7 |  |
| A-soap-HRsep-s0 | 65-80 | 31.8 | 70.0 | 17.4 |  |
| A-soap-HRsep-s0 | 81-96 | 36.2 | 72.4 | 22.7 |  |
| A-soap-HRsep-s0 | 97-112 | 40.5 | 74.3 | 25.7 |  |
| A-soap-HRsep-s0 | 113-128 | 41.2 | 74.1 | 24.0 |  |
| A-soap-HRsep-s1 | 1-16 | 5.4 | 6.4 | 1.2 |  |
| A-soap-HRsep-s1 | 17-32 | 12.9 | 16.4 | 2.0 |  |
| A-soap-HRsep-s1 | 33-48 | 20.8 | 28.0 | 2.6 |  |
| A-soap-HRsep-s1 | 49-64 | 26.3 | 38.5 | 3.6 |  |
| A-soap-HRsep-s1 | 65-80 | 30.8 | 43.1 | 4.7 |  |
| A-soap-HRsep-s1 | 81-96 | 33.9 | 43.2 | 8.0 |  |
| A-soap-HRsep-s1 | 97-112 | 40.6 | 45.6 | 8.4 |  |
| A-soap-HRsep-s1 | 113-128 | 43.6 | 49.0 | 10.9 |  |
| A-muon-H-s0 | 1-16 | 7.1 | n/a | 2.3 |  |
| A-muon-H-s0 | 17-32 | 9.5 | n/a | 12.4 |  |
| A-muon-H-s0 | 33-48 | 8.3 | n/a | 14.3 |  |
| A-muon-H-s0 | 49-64 | 9.5 | n/a | 12.2 |  |
| A-muon-H-s0 | 65-80 | 5.9 | n/a | 37.0 |  |
| A-muon-H-s0 | 81-96 | 5.0 | n/a | 42.3 |  |
| A-muon-H-s0 | 97-112 | 3.1 | n/a | 59.4 |  |
| A-muon-H-s0 | 113-128 | 6.6 | n/a | 20.3 |  |
| A-muon-H-s1 | 1-16 | 6.7 | n/a | 2.3 |  |
| A-muon-H-s1 | 17-32 | 11.7 | n/a | 18.1 |  |
| A-muon-H-s1 | 33-48 | 12.8 | n/a | 37.4 |  |
| A-muon-H-s1 | 49-64 | 10.4 | n/a | 43.1 |  |
| A-muon-H-s1 | 65-80 | 8.6 | n/a | 42.9 |  |
| A-muon-H-s1 | 81-96 | 9.5 | n/a | 48.4 |  |
| A-muon-H-s1 | 97-112 | 8.0 | n/a | 34.2 |  |
| A-muon-H-s1 | 113-128 | 9.3 | n/a | 21.1 |  |
| A-muon-HR-s0 | 1-16 | 6.1 | 11.7 | 0.9 |  |
| A-muon-HR-s0 | 17-32 | 10.1 | 34.7 | 4.0 |  |
| A-muon-HR-s0 | 33-48 | 15.0 | 44.5 | 5.8 |  |
| A-muon-HR-s0 | 49-64 | 14.7 | 43.0 | 18.8 |  |
| A-muon-HR-s0 | 65-80 | 16.7 | 41.8 | 23.1 |  |
| A-muon-HR-s0 | 81-96 | 16.2 | 38.1 | 15.6 |  |
| A-muon-HR-s0 | 97-112 | 18.4 | 41.1 | 12.2 |  |
| A-muon-HR-s0 | 113-128 | 14.1 | 34.2 | 7.3 |  |
| A-muon-HR-s1 | 1-16 | 9.0 | 17.1 | 1.8 |  |
| A-muon-HR-s1 | 17-32 | 16.2 | 48.6 | 4.5 |  |
| A-muon-HR-s1 | 33-48 | 17.2 | 52.3 | 23.2 |  |
| A-muon-HR-s1 | 49-64 | 17.9 | 48.5 | 32.2 |  |
| A-muon-HR-s1 | 65-80 | 20.7 | 58.3 | 34.2 |  |
| A-muon-HR-s1 | 81-96 | 19.6 | 59.1 | 29.8 |  |
| A-muon-HR-s1 | 97-112 | 17.5 | 56.2 | 31.6 |  |
| A-muon-HR-s1 | 113-128 | 13.3 | 51.3 | 29.8 |  |
| A-muon-HRsep-s0 | 1-16 | 5.1 | 14.9 | 0.8 |  |
| A-muon-HRsep-s0 | 17-32 | 10.8 | 25.1 | 5.1 |  |
| A-muon-HRsep-s0 | 33-48 | 11.3 | 28.9 | 16.2 |  |
| A-muon-HRsep-s0 | 49-64 | 2.7 | 32.0 | 57.5 |  |
| A-muon-HRsep-s0 | 65-80 | 0.0 | 29.8 | 94.4 |  |
| A-muon-HRsep-s0 | 81-96 | 0.0 | 30.0 | 95.3 |  |
| A-muon-HRsep-s0 | 97-112 | 0.0 | 22.9 | 89.6 |  |
| A-muon-HRsep-s0 | 113-128 | 0.0 | 20.0 | 84.9 |  |
| A-muon-HRsep-s1 | 1-16 | 7.2 | 13.3 | 2.4 |  |
| A-muon-HRsep-s1 | 17-32 | 14.4 | 31.2 | 5.1 |  |
| A-muon-HRsep-s1 | 33-48 | 15.8 | 36.6 | 10.3 |  |
| A-muon-HRsep-s1 | 49-64 | 9.9 | 27.4 | 12.8 |  |
| A-muon-HRsep-s1 | 65-80 | 5.3 | 28.0 | 42.1 |  |
| A-muon-HRsep-s1 | 81-96 | 2.1 | 27.8 | 79.3 |  |
| A-muon-HRsep-s1 | 97-112 | 0.9 | 36.9 | 75.5 |  |
| A-muon-HRsep-s1 | 113-128 | 2.3 | 38.8 | 54.9 |  |
| A-adam-H-s0-rep | 1-16 | 6.3 | n/a | 0.9 |  |
| A-adam-H-s0-rep | 17-32 | 12.1 | n/a | 1.4 |  |
| A-adam-H-s0-rep | 33-48 | 19.8 | n/a | 2.4 |  |
| A-adam-H-s0-rep | 49-64 | 24.7 | n/a | 2.1 |  |
| A-adam-H-s0-rep | 65-80 | 29.4 | n/a | 4.0 |  |
| A-adam-H-s0-rep | 81-96 | 35.3 | n/a | 4.1 |  |
| A-adam-H-s0-rep | 97-112 | 37.5 | n/a | 5.8 |  |
| A-adam-H-s0-rep | 113-128 | 40.3 | n/a | 5.7 |  |

## Noise reference: same-seed replicate (Adam, math-only, seed 0)

The replicate repeats A-adam-H-s0 with the same seed, items, code and GPU type. Only GPU run-to-run nondeterminism differs. The gap is replicate minus original, over the rounds both runs have in the block. A one-seed difference between conditions that is not larger than this gap cannot be told apart from noise.

| rounds | original math % | replicate math % | gap (points) | note |
|---|---|---|---|---|
| 1-16 | 5.1 | 6.3 | +1.2 |  |
| 17-32 | 8.2 | 12.1 | +3.9 |  |
| 33-48 | 13.1 | 19.8 | +6.7 |  |
| 49-64 | 20.6 | 24.7 | +4.1 |  |
| 65-80 | 25.2 | 29.4 | +4.2 |  |
| 81-96 | 27.6 | 35.3 | +7.7 |  |
| 97-112 | 30.6 | 37.5 | +6.9 |  |
| 113-128 | 36.2 | 40.3 | +4.2 |  |
