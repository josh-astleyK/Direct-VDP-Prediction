"""Predict the ventilation defect percentage (VDP) from paired 1H and 129Xe MRI with the trained model.

One pair:     python predict.py --h1 proton.nii.gz --vent xenon.nii.gz
Many pairs:   python predict.py --h1 proton_folder/ --vent xenon_folder/     (matching file names)

Images that are not 256 x 256 x 20 are resized automatically. The rest of the preprocessing matches the
validation and test transforms in VDP-prediction.py.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from monai.networks.nets import Regressor
from monai.transforms import Compose, EnsureChannelFirstd, EnsureTyped, LoadImaged, Rotate90d, ScaleIntensityd

SHAPE = (256, 256, 20)      # in-plane, in-plane, slices
WEIGHTS = Path(__file__).resolve().parent / "HP_gas_vent_lung/dataset/testing/best_metric_model.pth"
KEYS = ["image", "image-vent"]


def build_model():
    return Regressor(in_shape=(2, *SHAPE), out_shape=1, channels=(16, 32, 64, 128), strides=(2, 2, 2, 2),
                     kernel_size=3, num_res_units=3, act="prelu", norm="INSTANCE", dropout=0.15, bias=True)


def resize(volume, path):
    """Return the volume at SHAPE, using trilinear interpolation if its size differs."""
    while volume.ndim > 3 and volume.shape[-1] == 1:
        volume = volume[..., 0]
    if volume.ndim != 3:
        raise ValueError(f"{path}: expected a 3D image, got shape {tuple(volume.shape)}")
    if tuple(volume.shape) == SHAPE:
        return volume
    print(f"  resizing {path.name} from {' x '.join(map(str, volume.shape))} to {' x '.join(map(str, SHAPE))}")
    tensor = torch.as_tensor(np.asarray(volume), dtype=torch.float32)[None, None]
    return torch.nn.functional.interpolate(tensor, size=SHAPE, mode="trilinear", align_corners=False)[0, 0]


def load_pair(h1_path, vent_path):
    data = LoadImaged(keys=KEYS)({"image": str(h1_path), "image-vent": str(vent_path)})
    for key, path in zip(KEYS, (h1_path, vent_path)):
        data[key] = resize(data[key], path)
    transforms = Compose([
        EnsureChannelFirstd(keys=KEYS, channel_dim=-1),
        Rotate90d(keys=KEYS, k=-1),
        ScaleIntensityd(keys=KEYS, channel_wise=True),
        EnsureTyped(keys=KEYS, track_meta=False),
    ])
    data = transforms(data)
    x = torch.stack([torch.as_tensor(data[key]) for key in KEYS])       # (2, slices, H, W)
    return x.unsqueeze(0).permute(0, 1, 3, 4, 2).float()                # (1, 2, H, W, slices)


def find_pairs(h1, vent):
    if h1.is_file() and vent.is_file():
        return [(h1.name, h1, vent)]
    if not (h1.is_dir() and vent.is_dir()):
        raise SystemExit("--h1 and --vent must both be files, or both be folders.")
    list_images = lambda folder: {p.name: p for p in sorted(folder.iterdir())
                                  if p.name.endswith((".nii", ".nii.gz")) and not p.name.startswith(".")}
    a, b = list_images(h1), list_images(vent)
    unmatched = sorted(set(a) ^ set(b))
    if unmatched:
        raise SystemExit("Each scan needs a file with the same name in both folders. Unmatched: " + ", ".join(unmatched))
    if not a:
        raise SystemExit("No .nii or .nii.gz files found.")
    return [(name, a[name], b[name]) for name in a]


def predict(model, x, passes, seed):
    torch.manual_seed(seed)                       # the result for a pair does not depend on the other pairs
    model.eval()
    with torch.no_grad():
        deterministic = model(x).item()
        for module in model.modules():            # switch dropout back on for Monte Carlo sampling
            if module.__class__.__name__.startswith("Dropout"):
                module.train()
        samples = np.array([model(x).item() for _ in range(passes)])
    return {"vdp": deterministic, "mc_median": float(np.median(samples)), "mc_sd": float(samples.std()),
            "mc_lower_95": float(np.percentile(samples, 2.5)), "mc_upper_95": float(np.percentile(samples, 97.5))}


def main():
    parser = argparse.ArgumentParser(description="Predict VDP from paired 1H and 129Xe MRI.")
    parser.add_argument("--h1", required=True, type=Path, help="1H MRI file, or a folder of files")
    parser.add_argument("--vent", required=True, type=Path, help="129Xe MRI file, or a folder of files")
    parser.add_argument("--output", default="vdp_predictions.csv", type=Path, help="results spreadsheet")
    parser.add_argument("--weights", default=WEIGHTS, type=Path)
    parser.add_argument("--passes", type=int, default=20, help="Monte Carlo dropout passes (default: 20)")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    if args.passes < 1:
        parser.error("--passes must be at least 1")

    pairs = find_pairs(args.h1, args.vent)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model()
    model.load_state_dict(torch.load(args.weights, map_location="cpu"))
    model.to(device)

    rows, failed = [], []
    for number, (name, h1_path, vent_path) in enumerate(pairs, 1):
        print(f"[{number}/{len(pairs)}] {name}")
        try:
            result = predict(model, load_pair(h1_path, vent_path).to(device), args.passes, args.seed)
        except Exception as error:               # report a bad file and carry on with the rest
            print(f"  FAILED: {error}")
            failed.append(name)
            continue
        print(f"  VDP {result['vdp']:.2f}% | MC median {result['mc_median']:.2f}% | SD {result['mc_sd']:.2f} | "
              f"95% interval {result['mc_lower_95']:.2f} to {result['mc_upper_95']:.2f}")
        rows.append({"file": name, **{key: round(value, 4) for key, value in result.items()}})

    if rows:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved {len(rows)} result(s) to {args.output}")
    if failed:
        raise SystemExit(f"{len(failed)} pair(s) failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
