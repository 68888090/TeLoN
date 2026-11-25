"""Assemble the reference checkpoints with explicit, checked asset paths."""
import hashlib
from pathlib import Path


CHECKSUMS = {
    "image_parent": "f665206572df2b7a52725abc15a737ed283330fd2a89be7e20d558d3e2df9db1",
    "warm_start": "d0d81c16099b11a8725130254b6ee0e6e11696f74827bdd5d392c797fc2f174b",
    "be7": "47709434aec9f4a0810f811a0db48d496624f21670e05b3a08de19c5cac7b8ee",
    "bert_config": "88af762cfb15fa9ce183c84dcbfdc9d635196ba635dfe81f265fdd21d67f4c4c",
    "tokenizer": "55c5edcfb8936895e019b2d8f97dcb547734f25b29f95009155f4c8c15649aae",
    "detector": "d4e337c42acbb3301297a29cc296f1deb271f7199de1bf9b6c5bb8bccbff02c4",
    "detector_plans": "be0a3cd0c07213bb03239d5c179e7050a1a58356f4423eecf78973a8a698df88",
    "detector_dataset": "bd4e0ac045e3ac48951d888aa2523de0f5328d56d16f06db6c382293a8f918f6",
}
BERT_REVISION = "8f23c25b06e129b6c986331a13d8d025a92cf0ea"


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def checked(path, asset):
    path = Path(path).expanduser().resolve(strict=True)
    if not path.is_file() or sha256(path) != CHECKSUMS[asset]:
        raise ValueError(f"{asset} does not match the reference asset SHA-256")
    return path


def delta_keys(model):
    return {
        name for name in model.state_dict()
        if not name.startswith(("image.", "bert."))
        or (name.startswith("bert.encoder.layer.") and int(name.split(".")[3]) >= 8)
    }


def load_delta(model, delta):
    expected = delta_keys(model)
    if delta.keys() != expected:
        raise ValueError(f"Invalid delta: missing={sorted(expected - delta.keys())}, extra={sorted(delta.keys() - expected)}")
    model.load_state_dict(delta, strict=False)


def build_model(image_parent, warm_start, bert_directory, device, be7=None):
    import types
    import torch
    from torch import nn
    from transformers import BertConfig

    from .image import ImageBranch
    from .model import TraceModel, coupled_head

    parent = checked(image_parent, "image_parent")
    warm = checked(warm_start, "warm_start")
    config = BertConfig.from_json_file(str(checked(Path(bert_directory) / "config.json", "bert_config")))
    base = torch.load(parent, map_location="cpu", weights_only=False)["state_dict"]
    model = TraceModel(ImageBranch(base["image.mass_distribution.bins"]), config)
    starting_delta = torch.load(warm, map_location="cpu", weights_only=False)["delta"]
    if (base.keys() | starting_delta.keys()) != model.state_dict().keys():
        current = model.state_dict().keys()
        raise ValueError(f"Parent topology mismatch: missing={sorted(current - (base.keys() | starting_delta.keys()))}, extra={sorted((base.keys() | starting_delta.keys()) - current)}")
    model.load_state_dict(base, strict=False)
    del base
    load_delta(model, starting_delta)
    del starting_delta
    # Preserve the 96-position warm start and the reference 96→256 expansion.
    old = model.recovery.position.weight.detach()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(20261106)
        position = nn.Embedding(256, 128)
        nn.init.normal_(position.weight, std=.02)
    with torch.no_grad():
        position.weight[:len(old)].copy_(old)
    model.recovery.position = position
    model.recovery.max_length = 256
    model.state_head.forward = types.MethodType(coupled_head, model.state_head)
    model.consistency_weight = .1
    model.optimizer_step = 0
    if be7 is not None:
        load_delta(model, torch.load(checked(be7, "be7"), map_location="cpu", weights_only=False)["delta"])
    return model.to(device)


def encode_text(tokenizer, text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Query text is empty")
    content = tokenizer.encode(text, add_special_tokens=False).ids
    ids = [101, *content, 102]
    if len(ids) > 256:
        raise ValueError("Queries may contain at most 256 tokens including special tokens")
    return ids
