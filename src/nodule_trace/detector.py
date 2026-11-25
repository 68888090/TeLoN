"""Invoke the Dataset007 detector in its pinned nnU-Net environment."""
import argparse
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--device", required=True)
    p.add_argument("--early", type=Path, required=True)
    p.add_argument("--late", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    predictor = nnUNetPredictor(
        tile_step_size=.5, use_gaussian=True, use_mirroring=False,
        perform_everything_on_device=False, device=torch.device(args.device), allow_tqdm=False,
    )
    predictor.initialize_from_trained_model_folder(
        str(args.model_dir), use_folds=(0,), checkpoint_name="checkpoint_final.pth",
    )
    for role in ("early", "late"):
        ct = sitk.ReadImage(str(getattr(args, role)))
        arr = sitk.GetArrayFromImage(ct).astype(np.float32)
        labels = predictor.predict_single_npy_array(
            arr[None], {"spacing": tuple(reversed(ct.GetSpacing()))},
            save_or_return_probabilities=False,
        )
        np.save(args.output / f"{role}.npy", labels, allow_pickle=False)


if __name__ == "__main__":
    main()
