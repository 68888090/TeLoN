"""Train the B/E7 wording-consistency stage on a prepared TRAIN/DEV dataset."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch.utils.data import DataLoader

from ._selection import eligible, evaluate
from .data import Catalog, PairedWindows, move
from .weights import CHECKSUMS, build_model, delta_keys, load_delta, sha256

PROTOCOL = {
    "optimizer": {"bert_LR": 3e-6, "other_LR": 1e-5, "weight_decay": .01, "warmup_updates": 100},
    "selection": {"guardrails": {
        "canonical_core_macro_AUC_drop": .01,
        "individual_S_GS_AUC_drop": .015,
        "original_primary_macro_AUC_drop": .015,
        "reference_null_BAcc_drop": .03,
    }},
    "min_delta": .0001,
    "seed": 20261106,
}


def save_atomic(path, value):
    temp = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix=".checkpoint-", delete=False) as stream:
            temp = Path(stream.name)
            torch.save(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state() if torch.cuda.is_available() else None)


def restore_training(path, model, optimizer, scaler, identity):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck["identity"] != identity:
        raise ValueError("Checkpoint belongs to a different dataset, code version or training schedule")
    load_delta(model, ck["delta"])
    optimizer.load_state_dict(ck["optimizer"])
    scaler.load_state_dict(ck["scaler"])
    rng = ck["rng"]
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    if rng["cuda"] is not None:
        torch.cuda.set_rng_state(rng["cuda"])
    return ck


def image_digest(model):
    digest = hashlib.sha256()
    for name, value in model.image.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def delta(model):
    state = model.state_dict()
    return {key: state[key].detach().cpu().clone() for key in sorted(delta_keys(model))}


def build_optimizer(model):
    cfg = PROTOCOL["optimizer"]
    groups = []
    for name, lr in (("bert", cfg["bert_LR"]), ("other", cfg["other_LR"])):
        params = [p for k, p in model.named_parameters()
                  if p.requires_grad and k.startswith("bert.") == (name == "bert")]
        groups.append(dict(params=params, lr=lr, base_lr=lr, name=name))
    return torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"])


def update_window(model, optimizer, scaler, batch, epoch, index, epochs, windows, updates):
    optimizer.zero_grad(set_to_none=True)
    model.optimizer_step = updates
    progress = ((epoch - 1) * windows + index) / (epochs * windows)
    multiplier = min(1., (updates + 1) / PROTOCOL["optimizer"]["warmup_updates"])
    multiplier *= .1 + .9 * (1 + math.cos(math.pi * progress)) / 2
    for group in optimizer.param_groups:
        group["lr"] = group["base_lr"] * multiplier
    with torch.cuda.amp.autocast():
        loss, parts = model(batch)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    active = [p for p in model.parameters() if p.requires_grad and p.grad is not None]
    norm = torch.nn.utils.clip_grad_norm_(active, 5.)
    finite = bool(torch.isfinite(loss) & torch.isfinite(norm))
    if finite:
        scaler.step(optimizer)
        scaler.update()
    else:
        scaler.update(max(1., scaler.get_scale() / 2))
    values = dict(total=float(loss.detach()), **{name: float(value.detach()) for name, value in parts.items()})
    return finite, values


def fingerprint(catalog, args):
    data_files = [catalog.root / "wording_bank.json", *sorted((catalog.root / "labels").glob("*.json*"))]
    package_files = sorted(Path(__file__).parent.glob("*.py"))
    return dict(
        protocol=PROTOCOL, epochs=args.epochs, windows=args.windows_per_epoch,
        files={str(p.relative_to(catalog.root)): sha256(p) for p in data_files},
        crop_signatures={p: list(s) for p, s in catalog.signatures.items()},
        code={p.name: sha256(p) for p in package_files},
        image_parent=CHECKSUMS["image_parent"], warm_start=CHECKSUMS["warm_start"],
    )


def sync_best(directory, epoch):
    source = directory / f"best_epoch_{epoch:03d}.pth"
    latest = directory / "best.pth"
    if latest.exists() and latest.samefile(source):
        return
    with NamedTemporaryFile(dir=directory, prefix=".best-", delete=False) as stream:
        temp = Path(stream.name)
    temp.unlink()
    try:
        os.link(source, temp)
        temp.replace(latest)
    finally:
        temp.unlink(missing_ok=True)


def run(args, directory):
    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError("The reference AMP training recipe requires CUDA")
    torch.set_num_threads(4)
    torch.cuda.set_device(device)
    torch.manual_seed(PROTOCOL["seed"])
    random.seed(PROTOCOL["seed"])
    np.random.seed(PROTOCOL["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False

    catalog = Catalog(args.data)
    identity = fingerprint(catalog, args)
    model = build_model(args.image_parent, args.warm_start, args.bert, device)
    frozen = image_digest(model)
    optimizer = build_optimizer(model)
    scaler = torch.cuda.amp.GradScaler(init_scale=128.)
    latest = directory / "latest.pth"
    if args.resume:
        checkpoint = restore_training(latest, model, optimizer, scaler, identity)
        baseline = checkpoint["baseline"]
        history = checkpoint["history"]
        start = checkpoint["epoch"] + 1
        updates = checkpoint["updates"]
        best_epoch = checkpoint["best_epoch"]
        best_score = checkpoint["best_score"]
        sync_best(directory, best_epoch)
        del checkpoint
    else:
        baseline = evaluate(model, catalog, device, 0)
        history = []
        start, updates, best_epoch = 1, 0, 0
        best_score = baseline["selection_score"]
        save_atomic(directory / "best_epoch_000.pth", dict(epoch=0, delta=delta(model)))
        save_atomic(latest, dict(epoch=0, updates=0, best_epoch=0, best_score=best_score,
                                 baseline=baseline, history=[], identity=identity, delta=delta(model),
                                 optimizer=optimizer.state_dict(), scaler=scaler.state_dict(), rng=rng_state()))
        sync_best(directory, 0)
    for epoch in range(start, args.epochs + 1):
        model.train()
        windows = PairedWindows(catalog, epoch, args.windows_per_epoch)
        loader = DataLoader(windows, batch_size=None, num_workers=args.workers,
                            pin_memory=True, generator=torch.Generator().manual_seed(PROTOCOL["seed"] + epoch))
        failures = consecutive = 0
        losses = []
        for index, batch in enumerate(loader):
            finite, values = update_window(model, optimizer, scaler, move(batch, device), epoch, index,
                                            args.epochs, args.windows_per_epoch, updates)
            if finite:
                updates += 1
                consecutive = 0
                losses.append(values)
            else:
                consecutive += 1
                failures += 1
                if consecutive >= 10:
                    raise RuntimeError("Ten consecutive nonfinite training windows")
        if not losses:
            raise RuntimeError("Epoch completed with no successful optimizer updates")
        if image_digest(model) != frozen:
            raise RuntimeError("Frozen image parameters changed")
        metrics = evaluate(model, catalog, device, epoch)
        ok, guards = eligible(metrics, baseline, PROTOCOL)
        current = delta(model)
        if ok and metrics["selection_score"] > best_score + PROTOCOL["min_delta"]:
            best_epoch, best_score = epoch, metrics["selection_score"]
            save_atomic(directory / f"best_epoch_{epoch:03d}.pth", dict(epoch=epoch, delta=current))
        row = dict(epoch=epoch, updates=updates, amp_skips=failures, best_epoch=best_epoch,
                   loss={key: float(np.mean([v[key] for v in losses])) for key in losses[0]},
                   eligible=ok, failed_guardrails=guards, dev=metrics)
        history.append(row)
        save_atomic(latest, dict(epoch=epoch, updates=updates, best_epoch=best_epoch, best_score=best_score,
                                 baseline=baseline, history=history, identity=identity, delta=current,
                                 optimizer=optimizer.state_dict(), scaler=scaler.state_dict(), rng=rng_state()))
        sync_best(directory, best_epoch)
        print(json.dumps(row, allow_nan=False), flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("data", "image-parent", "warm-start", "bert", "output"):
        p.add_argument("--" + flag, required=True, type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--windows-per-epoch", type=int, default=640)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args(argv)
    if min(args.epochs, args.windows_per_epoch) < 1 or args.workers < 0:
        p.error("Epochs and windows must be positive and workers must be nonnegative")
    directory = args.output.resolve()
    directory.mkdir(parents=True, exist_ok=args.resume)
    with (directory / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args, directory)


if __name__ == "__main__":
    main()
