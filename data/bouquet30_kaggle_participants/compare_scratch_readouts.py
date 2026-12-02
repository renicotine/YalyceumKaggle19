"""Compare classifier readouts using features learned by a scratch-only ResNet-50."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from resnet50_scratch import (
    Flowers, build_model, data_fingerprint, prepare_image, read_csv, score, source_weights, write_csv,
)


def normalize(matrix):
    return matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-8)


@torch.inference_mode()
def encode(encoder, classifier, folder, rows, size, batch, device):
    loader = DataLoader(Flowers(folder, rows, size), batch_size=batch, shuffle=False)
    stages = {key: [] for key in ("layer2", "layer3", "layer4")}
    gem = {key: [] for key in ("layer3", "layer4")}
    logits = []

    def collect(name):
        def hook(_module, _inputs, output):
            if name in ("layer2", "layer3"):
                stages[name].append(output.mean(dim=(2, 3)).cpu().numpy())
            if name in gem:
                gem[name].append(output.pow(3).mean(dim=(2, 3)).pow(1 / 3).cpu().numpy())
        return hook

    hooks = [getattr(encoder, stage).register_forward_hook(collect(stage))
             for stage in ("layer2", "layer3", "layer4")]
    try:
        for pixels, _ in loader:
            representation = encoder(prepare_image(pixels, device, torch.channels_last))
            stages["layer4"].append(representation.cpu().numpy())
            logits.append(classifier(representation).cpu().numpy())
    finally:
        for hook in hooks:
            hook.remove()
    pooled = {key: normalize(np.concatenate(value)) for key, value in stages.items()}
    multiscale = normalize(np.concatenate(
        (0.35 * pooled["layer2"], 0.60 * pooled["layer3"], pooled["layer4"]), axis=1
    ))
    gem_multiscale = normalize(np.concatenate(
        (0.35 * pooled["layer2"], 0.60 * normalize(np.concatenate(gem["layer3"])),
         normalize(np.concatenate(gem["layer4"]))), axis=1
    ))
    return {"ridge": pooled["layer4"], "ridge_multiscale": multiscale,
            "ridge_gem": gem_multiscale}, np.concatenate(logits)


def fit_ridge(x, targets, row_weights, counts, balance=0.5):
    weights = (row_weights / counts[targets] ** balance).astype(np.float32)
    weights = weights / weights.mean()
    center = np.average(x, axis=0, weights=weights)
    desired = np.eye(len(counts), dtype=np.float32)[targets]
    prior = np.average(desired, axis=0, weights=weights)
    scale = np.sqrt(weights[:, None])
    design = (x - center) * scale
    response = (desired - prior) * scale
    if len(design) < design.shape[1]:
        system = design @ design.T
        system[np.diag_indices_from(system)] += 0.5
        coefficients = design.T @ np.linalg.solve(system, response)
    else:
        system = design.T @ design
        system[np.diag_indices_from(system)] += 0.5
        coefficients = np.linalg.solve(system, design.T @ response)
    return center, prior, coefficients


def variants(features, logits, counts, heads, sampling_power):
    yield "as_trained", logits.argmax(axis=1)
    if sampling_power < 1:
        imbalance = (1 - sampling_power) * np.log(counts)
        for strength in (0.25, 0.5, 1.0):
            yield f"logit_adjusted_{strength}", (logits - strength * imbalance).argmax(axis=1)
    for name, (center, prior, coefficients) in heads.items():
        feature_name = name.removesuffix("_balanced")
        linear = ((features[feature_name] - center) @ coefficients + prior) / (prior ** 0.3)
        yield name, linear.argmax(axis=1)


def predict_test(args, model, classifier, config, epoch, device, batch, counts,
                 heads, selected, sampling_power, checkpoint_sha, readout_path):
    test = read_csv(args.data / "test.csv")
    template = read_csv(args.data / "sample_submission.csv")
    features, logits = encode(model, classifier, args.data / "test", test, config["size"], batch, device)
    result = dict(variants(features, logits, counts, heads, sampling_power))[selected]
    predictions = {row["Id"]: label for row, label in zip(test, result)}
    assert predictions.keys() == {row["Id"] for row in template}
    submission = args.out / "submission.csv"
    write_csv(submission, ("Id", "Target"), ((row["Id"], predictions[row["Id"]]) for row in template))
    (args.out / "submission_provenance.json").write_text(json.dumps({
        "checkpoint_sha256": checkpoint_sha, "checkpoint_epoch": epoch,
        "fingerprint": config["fingerprint"], "readout": selected,
        "readout_sha256": data_fingerprint(readout_path),
        "submission_sha256": data_fingerprint(submission),
    }, indent=2) + "\n", encoding="utf-8")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("--validation-data", type=Path)
    cli.add_argument("--checkpoint", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--threads", type=int, default=8)
    cli.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    cli.add_argument("--write-submission", action="store_true")
    cli.add_argument("--apply-readout", type=Path, help="load an exported readout and create a submission")
    args = cli.parse_args()
    if args.apply_readout is None and args.validation_data is None:
        cli.error("--validation-data is required for the readout comparison")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    config = checkpoint["config"]
    if config["weights"] is not None:
        raise ValueError("Expected a scratch-trained checkpoint")
    with args.checkpoint.open("rb") as checkpoint_file:
        checkpoint_sha = hashlib.file_digest(checkpoint_file, "sha256").hexdigest()
    size, fold, batch = config["size"], config["fold"], config["batch_size"] * 2
    model = build_model(len(read_csv(args.data / "classes.csv")), device, torch.channels_last)
    model.load_state_dict(checkpoint["model"])
    classifier, model.fc = model.fc, nn.Identity()
    model.eval()
    if args.apply_readout:
        with np.load(args.apply_readout, allow_pickle=False) as options:
            if str(options["checkpoint_sha256"]) != checkpoint_sha:
                raise ValueError("The readout was fitted with a different checkpoint")
            selected = str(options["selected"])
            heads = {}
            if selected.startswith("ridge"):
                heads[selected] = tuple(options[key] for key in ("center", "prior", "coefficients"))
            predict_test(args, model, classifier, config, checkpoint["epoch"], device, batch,
                         options["counts"], heads, selected, float(options["sampling_power"]),
                         checkpoint_sha, args.apply_readout)
        return

    if config["fingerprint"] != data_fingerprint(args.data / "train.csv", args.validation_data / "train.csv"):
        raise ValueError("Checkpoint and readout use different training or validation snapshots")
    valid = [r for r in read_csv(args.validation_data / "train.csv") if int(r["fold"]) == fold]
    valid_ids = {r["Id"] for r in valid}
    fit = [r for r in read_csv(args.data / "train.csv") if int(r["fold"]) != fold and r["Id"] not in valid_ids]
    train_targets = np.asarray([int(r["Target"]) for r in fit])
    val_targets = np.asarray([int(r["Target"]) for r in valid])
    train_features, _ = encode(model, classifier, args.data / "train", fit, size, batch, device)
    validation_features, validation_logits = encode(
        model, classifier, args.validation_data / "train", valid, size, batch, device
    )
    attributes_path = args.data / "train_attributes.csv"
    if "auxiliary_fingerprint" in config and config["auxiliary_fingerprint"] != data_fingerprint(attributes_path):
        raise ValueError("Checkpoint and readout use different training attributes")
    row_weights = source_weights(fit, attributes_path, config.get("auxiliary_weight", 1))
    counts = np.bincount(train_targets, weights=row_weights)
    heads = {
        name if power == 0.5 else name + "_balanced":
            fit_ridge(features, train_targets, row_weights, counts, power)
        for name, features in train_features.items()
        for power in (0.5, 1.0)
    }
    sampling_power = config.get("sampling_power", 0.5)
    candidates = dict(variants(validation_features, validation_logits, counts, heads, sampling_power))
    results = {name: score(val_targets, guess) for name, guess in candidates.items()}
    selected = max(results, key=lambda name: results[name]["balanced_accuracy"])
    report = {"epoch": checkpoint["epoch"], "fit_images": len(fit), "fold": fold, "selected": selected,
              "validation": results}
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    selected_weights = {}
    if selected in heads:
        center, prior, coefficients = heads[selected]
        selected_weights = {"center": center, "prior": prior, "coefficients": coefficients}
    readout_path = args.out / "readout.npz"
    np.savez_compressed(readout_path, **selected_weights, counts=counts,
                        selected=selected, sampling_power=sampling_power, checkpoint_sha256=checkpoint_sha)
    print(json.dumps(report), flush=True)
    write_csv(
        args.out / "validation_predictions.csv", ("Id", "Target", "Prediction"),
        ((row["Id"], truth, guess) for row, truth, guess in zip(valid, val_targets, candidates[selected])),
    )
    if args.write_submission:
        predict_test(args, model, classifier, config, checkpoint["epoch"], device, batch,
                     counts, heads, selected, sampling_power, checkpoint_sha, readout_path)


if __name__ == "__main__":
    main()
