#!/bin/bash
# Run from the repository root.
set -e
python VDP-prediction.py -tdt HP_gas_vent_lung/dataset/training/labels/training_labels.csv \
    -vdt HP_gas_vent_lung/dataset/validation/labels/validation_labels.csv \
    -sdt HP_gas_vent_lung/dataset/testing/labels/testing_labels.csv "$@"
