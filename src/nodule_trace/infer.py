"""Find condition-matching nodule trajectories in two aligned CT volumes."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import SimpleITK as sitk
import torch
from tokenizers import Tokenizer

from .geometry import (
    CONDITION_THRESHOLDS, FAMILIES, PAIR_THRESHOLD, components, crop_candidate,
    merge_masks, select_pair,
)
from .model import tree_map
from .weights import CHECKSUMS, build_model, checked, encode_text


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--early", type=Path, required=True)
    p.add_argument("--late", type=Path, required=True)
    p.add_argument("--aligned", action="store_true", required=True,
                   help="Confirm that both CTs are from the same patient, in date order and in a shared physical frame.")
    p.add_argument("--query", required=True)
    p.add_argument("--family", choices=FAMILIES, required=True)
    p.add_argument("--pair-radius-mm", type=int, choices=(15, 30), default=30)
    p.add_argument("--nnunet-model", type=Path, required=True)
    p.add_argument("--nnunet-python", type=Path, required=True)
    p.add_argument("--image-parent", type=Path, required=True)
    p.add_argument("--warm-start", type=Path, required=True)
    p.add_argument("--be7", type=Path, required=True)
    p.add_argument("--bert", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--output", type=Path, required=True, help="A new output directory.")
    return p


def read_ct(path):
    if not str(path).lower().endswith((".nii", ".nii.gz")):
        raise ValueError("The input must be a NIfTI file")
    image = sitk.ReadImage(str(path))
    if image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError("Expected a single-channel 3D CT")
    if not np.isfinite(sitk.GetArrayViewFromImage(image)).all():
        raise ValueError("CT contains nonfinite intensities")
    return image


def amp(device):
    return torch.cuda.amp.autocast() if device.type == "cuda" else nullcontext()


@torch.inference_mode()
def readout(model, ct, scans, ids, family, radius, device):
    endpoints = {role: components(scans[role], ct[role]) for role in ("early", "late")}
    edges = [
        (i, j, a, b, float(np.linalg.norm(np.subtract(a, b))))
        for i, a in endpoints["early"] for j, b in endpoints["late"]
        if np.linalg.norm(np.subtract(a, b)) <= radius
    ]
    predictions = []
    images = {"early": {}, "late": {}}
    cache = {"early": {}, "late": {}}
    used = {"early": {edge[0] for edge in edges}, "late": {edge[1] for edge in edges}}
    for role in ("early", "late"):
        prior = sitk.GetImageFromArray((scans[role] == 2).astype(np.uint8))
        prior.CopyInformation(ct[role])
        usable = [(label, center) for label, center in endpoints[role] if label in used[role]]
        for offset in range(0, len(usable), 2):
            batch = usable[offset:offset + 2]
            crops = [crop_candidate(ct[role], prior, center) for _, center in batch]
            with amp(device):
                encoded = model.endpoint(torch.from_numpy(np.stack([x for x, _ in crops])).to(device), return_mask=True)
            masks = encoded.pop("mask").cpu().numpy()
            for slot, (label, _) in enumerate(batch):
                geo = crops[slot][1]
                mask = sitk.GetImageFromArray(masks[slot, 0].astype(np.uint8))
                mask.CopyInformation(geo)
                images[role][label] = mask
                cache[role][label] = tree_map(encoded, lambda value: value[slot:slot + 1].cpu())

    chosen = {"early": set(), "late": set()}
    for i, j, a, b, dist in edges:
        e1 = tree_map(cache["early"][i], lambda value: value.to(device))
        e2 = tree_map(cache["late"][j], lambda value: value.to(device))
        with amp(device):
            obs = model.observations(e1, e2)
            obs["early_current"] = e1["current"]
            result = model.query(obs, ids, ids.ne(0), deterministic=True, all_depths=False)[-1]
        pair = float(obs["pair_logit"].float().sigmoid().item())
        cond = float(result["conditional_probability"].item())
        if not np.isfinite((pair, cond)).all():
            raise RuntimeError("Nonfinite model score")
        selected = select_pair(pair, cond, family)
        if selected:
            chosen["early"].add(i)
            chosen["late"].add(j)
        predictions.append(dict(
            early_component=i, late_component=j, early_lps_mm=list(a), late_lps_mm=list(b),
            distance_mm=dist, pair_score=pair, condition_score=cond, selected=selected,
        ))
    predictions.sort(key=lambda row: (-row["condition_score"], row["early_component"], row["late_component"]))
    masks = {role: merge_masks(ct[role], [images[role][j] for j in sorted(chosen[role])])
             for role in ("early", "late")}
    return predictions, masks


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if args.output.exists():
        p.error("--output must be a new path")
    if args.early.resolve() == args.late.resolve():
        p.error("Specify distinct early and late scans")
    torch.set_num_threads(4)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    tokenizer = Tokenizer.from_file(str(checked(args.bert / "tokenizer.json", "tokenizer")))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    query_ids = torch.tensor([encode_text(tokenizer, args.query)], device=device)
    ct = {role: read_ct(getattr(args, role)) for role in ("early", "late")}
    for asset, relpath in (
        ("detector", "fold_0/checkpoint_final.pth"),
        ("detector_plans", "plans.json"),
        ("detector_dataset", "dataset.json"),
    ):
        checked(args.nnunet_model / relpath, asset)
    for asset, path in (("image_parent", args.image_parent), ("warm_start", args.warm_start), ("be7", args.be7)):
        checked(path, asset)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent, prefix=".nodule-trace-") as scratch:
        workspace = Path(scratch)
        subprocess.run([
            str(args.nnunet_python.resolve()), str(Path(__file__).with_name("detector.py")),
            "--early", str(args.early.resolve()), "--late", str(args.late.resolve()),
            "--model-dir", str(args.nnunet_model.resolve()), "--device", args.device,
            "--output", str(workspace),
        ], check=True)
        scans = {role: np.load(workspace / f"{role}.npy", allow_pickle=False) for role in ct}
        model = build_model(args.image_parent, args.warm_start, args.bert, device, args.be7).eval()
        predictions, masks = readout(model, ct, scans, query_ids, args.family, args.pair_radius_mm, device)
        stage = workspace / "results"
        stage.mkdir()
        for role, mask in masks.items():
            sitk.WriteImage(mask, str(stage / f"{role}_selected.nii.gz"))
        result = dict(
            model="B/E7", model_sha256=CHECKSUMS["be7"], query=args.query, family=args.family,
            coordinate_system="LPS mm", pair_radius_mm=args.pair_radius_mm,
            pair_threshold=PAIR_THRESHOLD, condition_threshold=CONDITION_THRESHOLDS[args.family],
            candidates=predictions, selected_pairs=sum(item["selected"] for item in predictions),
        )
        (stage / "predictions.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        stage.rename(args.output)


if __name__ == "__main__":
    main()
