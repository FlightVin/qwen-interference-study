#EXP gpu=H100 cpu=8 mem=64G time=10:00:00 env=base
# HYPOTHESIS: mx refuses this run: 10 h on an H100 costs more than the study budget of $0.25.
phase x "false" "true"
