"""Predict the ventilation defect percentage (VDP) for one pair of scans with the supplied weights.

Preprocessing matches the validation and test transforms in VDP-prediction.py.
"""
import argparse

import numpy as np
import torch
from monai.networks.nets import Regressor
from monai.transforms import Compose, EnsureChannelFirstd, EnsureTyped, LoadImaged, Rotate90d, ScaleIntensityd

SHAPE = (256, 256, 20)
WEIGHTS = "HP_gas_vent_lung/dataset/testing/best_metric_model.pth"


def build_model():
    return Regressor(in_shape=(2, *SHAPE), out_shape=1, channels=(16, 32, 64, 128), strides=(2, 2, 2, 2),
                     kernel_size=3, num_res_units=3, act="prelu", norm="INSTANCE", dropout=0.15, bias=True)


def load_pair(h1_path, vent_path):
    keys = ["image", "image-vent"]
    transforms = Compose([
        LoadImaged(keys=keys),
        EnsureChannelFirstd(keys=keys, channel_dim=-1),
        Rotate90d(keys=keys, k=-1),
        ScaleIntensityd(keys=keys, channel_wise=True),
        EnsureTyped(keys=keys),
    ])
    data = transforms({"image": h1_path, "image-vent": vent_path})
    for key, path in zip(keys, (h1_path, vent_path)):
        shape = tuple(data[key].shape)          # (slices, height, width)
        if shape != (SHAPE[2], SHAPE[0], SHAPE[1]):
            raise SystemExit(f"{path}: expected a {SHAPE[0]}x{SHAPE[1]}x{SHAPE[2]} image; resize it first.")
    x = torch.stack([data["image"], data["image-vent"]]).as_tensor()     # (2, slices, H, W)
    return x.unsqueeze(0).permute(0, 1, 3, 4, 2)                         # (1, 2, H, W, slices)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--h1", required=True, help="1H MRI (.nii or .nii.gz)")
    parser.add_argument("--vent", required=True, help="129Xe ventilation MRI (.nii or .nii.gz)")
    parser.add_argument("--weights", default=WEIGHTS)
    parser.add_argument("--passes", type=int, default=20, help="Monte Carlo dropout passes (default: 20)")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model()
    model.load_state_dict(torch.load(args.weights, map_location="cpu"))
    model.to(device).eval()
    x = load_pair(args.h1, args.vent).to(device)

    with torch.no_grad():
        deterministic = model(x).item()
        for module in model.modules():                    # switch dropout back on for Monte Carlo sampling
            if module.__class__.__name__.startswith("Dropout"):
                module.train()
        samples = np.array([model(x).item() for _ in range(args.passes)])

    print(f"VDP without dropout:         {deterministic:.2f}")
    print(f"VDP, MC dropout median:      {np.median(samples):.2f}  (n={args.passes})")
    print(f"MC dropout standard dev.:    {samples.std():.2f}")
    print(f"MC dropout 95% interval:     {np.percentile(samples, 2.5):.2f} to {np.percentile(samples, 97.5):.2f}")


if __name__ == "__main__":
    main()
