# Direct VDP Prediction

Code and trained model to predict the ventilation defect percentage (VDP) directly from paired 129Xe MRI and
1H MRI scans using an uncertainty-aware convolutional neural network.

## Installation

```bash
git lfs install
git clone https://github.com/josh-astleyK/Direct-VDP-Prediction.git
cd Direct-VDP-Prediction
conda env create -f environment.yml
conda activate direct-vdp
```

Installation, prediction and a short training run were checked on Linux (CPU) with synthetic images.

## Input images

Each scan is a NIfTI image of 256 x 256 x 20 voxels (in-plane, in-plane, slices); resize other images to this
size first. The 1H and 129Xe images of a participant must correspond. Intensities are rescaled to [0, 1] by the
code.

## Predict VDP with the supplied weights

```bash
python predict.py --h1 path/to/proton.nii.gz --vent path/to/xenon.nii.gz
```

This prints the prediction and a Monte Carlo dropout estimate of its uncertainty.

## Train a new model

```
HP_gas_vent_lung/dataset/
    training/
        image/          h1paired*.nii.gz     (1H MRI)
        image-vent/     image*.nii.gz        (129Xe MRI)
        labels/         training_labels.csv  (columns: ID,VDP)
    validation/         same layout
    testing/            same layout
```

Images and label rows are paired **by order**: list the rows of each CSV in the same order as the alphabetically
sorted file names. The CSV files supplied here are empty templates.

```bash
bash VDP-prediction-bash.sh                    # paper settings: 500 epochs
bash VDP-prediction-bash.sh --num_workers 0    # on macOS or Windows
```

New weights are saved to `outputs/`; the supplied weights are not overwritten. Defaults for the number of epochs
(500), validation interval (10), smooth L1 beta (0.7) and Monte Carlo passes (20) follow the paper and can be
changed on the command line.

## Intended use

Research use only. Not a medical device and not for clinical decision-making.

## Paper

Astley JR, Marshall H, Smith LJ, Biancardi AM, Brook M, Collier GJ, Hughes PJC, Saunders LC, Wild JM, Tahir BA. **Uncertainty-Aware, End-to-End Deep Learning for Functional Lung MRI Quantification Using &lt;sup&gt;129&lt;/sup&gt;Xe and &lt;sup&gt;1&lt;/sup&gt;H MRI**. *Radiology. Cardiothoracic imaging*, 2026. https://doi.org/10.1148/ryct.250371
