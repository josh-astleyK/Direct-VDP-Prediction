# Direct VDP Prediction

Trained deep learning model that predicts the ventilation defect percentage (VDP) directly from paired 129Xe MRI
and proton (1H) MRI, without segmentation, and estimates how uncertain the prediction is.

## Paper

If you use this model, please cite:

Astley JR, Marshall H, Smith LJ, Biancardi AM, Brook M, Collier GJ, Hughes PJC, Saunders LC, Wild JM, Tahir BA. **Uncertainty-Aware, End-to-End Deep Learning for Functional Lung MRI Quantification Using 129Xe and 1H MRI**. *Radiology: Cardiothoracic Imaging*, 2026. [https://doi.org/10.1148/ryct.250371](https://doi.org/10.1148/ryct.250371)

## 1. Install

You need [conda](https://docs.conda.io) and [Git LFS](https://git-lfs.com) (the trained model is stored with Git LFS).

```bash
git lfs install
git clone https://github.com/josh-astleyK/Direct-VDP-Prediction.git
cd Direct-VDP-Prediction
conda env create -f environment.yml
conda activate direct-vdp
```

## 2. Prepare your images

For each participant you need a proton scan and the corresponding 129Xe scan:

- 3D NIfTI files (`.nii` or `.nii.gz`), with the **slice direction as the third axis**
- Images that are not 256 x 256 x 20 voxels (in-plane, in-plane, slices) are resized automatically with trilinear
  interpolation
- Intensities are rescaled automatically

To process several participants, put the proton scans in one folder and the 129Xe scans in another, giving the two
scans of a participant **the same file name**:

```
my_scans/
    proton/   subject01.nii.gz   subject02.nii.gz
    xenon/    subject01.nii.gz   subject02.nii.gz
```

## 3. Run inference

From the repository folder, for one participant:

```bash
python predict.py --h1 path/to/proton.nii.gz --vent path/to/xenon.nii.gz
```

or for a folder of participants:

```bash
python predict.py --h1 my_scans/proton --vent my_scans/xenon
```

The trained model is loaded automatically. Results are printed and saved to `vdp_predictions.csv` (change the name
with `--output`):

| Column | Meaning |
|---|---|
| `vdp` | The predicted VDP (%) |
| `mc_median` | Median of 20 predictions made with Monte Carlo dropout |
| `mc_sd` | Standard deviation of those predictions; larger means less certain |
| `mc_lower_95`, `mc_upper_95` | Range containing the central 95% of those predictions |

Use `--passes` to change the number of Monte Carlo passes. A GPU is used if one is available.

The training script, `VDP-prediction.py`, is included for reference.

## Testing

Installation and inference were tested on Linux and macOS (CPU) using synthetic images.

## Intended use

Research use only. This is not a medical device and must not be used for clinical decision-making.
