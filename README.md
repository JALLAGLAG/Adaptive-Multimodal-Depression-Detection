# Adaptive Multimodal Depression Detection

**Repository author:** Achraf Jallaglag — Sidi Mohamed Ben Abdellah University, Fez, Morocco.

Version 0.1.0 — preliminary research reimplementation of *An Adaptive Multimodal Deep Learning Framework for Depression Detection via Modality-Level Attention Fusion*. Not the original experimental source code; not validated against the manuscript results. Research only, not a clinical diagnostic tool.

## Setup

Python 3.10+ recommended. `pip install -r requirements.txt` then `python smoke_test.py`.

## Data

Request DAIC-WOZ and E-DAIC access from https://dcapswoz.ict.usc.edu/. Follow the applicable agreements. No data, trained weights or participant predictions are included. Do not upload these materials to GitHub.

Prepare an authorized local NPZ file with one row per participant: `participant_id` (unique strings), `phq8` (numeric), `split` (train/val/test strings), `audio` (N,S,T,79), `visual` (N,Tv,D), `behavioral` (N,198), `text` (N,768), optionally `visual2` (N,Tv,D2) for E-DAIC. Use fixed-length sequences; padding/masking and raw dataset CSV mapping must be finalized locally. Use participant partitions before segmentation. Feature helpers are in preprocessing.py. Behavioral pooling assumes 33 selected descriptors; confirm the original selection and statistics. Fit behavioral normalization on training data only.

Run `python train.py /private/path/features.npz --mode attention --seed 42`. Alternatives: `--mode early`, `--mode late`, or `--modalities 3` (text only). Repeat with seeds 42, 123, 2024, 3407, 999. Outputs are aggregate metrics only. Threshold selected on validation and fixed for test.

## Before final release

Verify original feature column mappings, segmentation/padding, pooling, backbone training, loss coefficients, hyperparameters and participant splits. Defaults and architectural details not fully specified in the manuscript are provisional. The cross-dataset protocol (domain-specific supervised visual front ends and frozen transfer components) is not implemented in this initial version. No claim of reproducing published scores is made. Confirm authorship and licensing before public release.
