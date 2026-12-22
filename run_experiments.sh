#!/usr/bin/env bash
set -e

# Run from the repository root after activating your Python environment.
# Replace the trial IDs with your saved model trial IDs.
python3 src/main.py \
    --modality audio_t1 \
    --trial-num REPLACE_WITH_T1_TRIAL_ID \
    --run-mode interpretability

python3 src/main.py \
    --modality audio_t2 \
    --trial-num REPLACE_WITH_T2_TRIAL_ID \
    --run-mode interpretability
