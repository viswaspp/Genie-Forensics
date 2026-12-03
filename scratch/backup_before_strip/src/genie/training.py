import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score, average_precision_score
from .common import seed, digest, write_json
from .data import manifest, MediaDataset
from .model import Detector, load_model


def validate_config(config):
    for key in ("size", "max_video_frames", "max_audio_seconds", "sample_rate", "batch_size", "epochs"):
        if not isinstance(config[key], int) or config[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if not 32 <= config["size"] <= 512:
        raise ValueError("size must be between 32 and 512")
    if config["max_video_frames"] > 32 or config["max_audio_seconds"] > 60:
        raise ValueError("Research media limits exceeded")
    if not 8000 <= config["sample_rate"] <= 48000:
        raise ValueError("Unsupported target sample rate")
    if not 0 < config["threshold"] < 1 or not 0 < config["learning_rate"] <= 1:
        raise ValueError("Invalid threshold or learning rate")
    if not config["dataset_version"] or "replace-with" in config["dataset_version"]:
        raise ValueError("Set an actual dataset_version in config")


def metrics(labels, scores, threshold):
    if not labels:
        raise ValueError("No evaluation samples")
    predicted = np.asarray(scores) >= threshold
    p, r, f, _ = precision_recall_fscore_support(labels, predicted, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(labels, predicted, labels=[0, 1]).ravel()
    both = len(set(labels)) == 2
    return {"n": len(labels), "accuracy": float(accuracy_score(labels, predicted)),
            "precision": float(p), "recall": float(r), "f1": float(f),
            "roc_auc": float(roc_auc_score(labels, scores)) if both else None,
            "average_precision": float(average_precision_score(labels, scores)) if both else None,
            "false_positive_rate": float(fp / (fp + tn)) if fp + tn else None,
            "false_negative_rate": float(fn / (fn + tp)) if fn + tp else None,
            "tn_fp_fn_tp": [int(v) for v in (tn, fp, fn, tp)], "threshold": threshold}


def predict_units(model, units, device):
    # Sequential microbatches bound GPU memory independently of media duration.
    outputs = [model(unit[None].to(device)) for unit in units]
    logit = torch.cat([out["logit"] for out in outputs]).mean()
    family = torch.cat([out["family"] for out in outputs]).mean(0) if outputs[0]["family"] is not None else None
    return logit, family


def evaluate_rows(model, rows, config, families, device):
    labels, scores, per_kind = [], [], {}
    family_correct, family_total = 0, 0
    dataset = MediaDataset(rows, config, families)
    model.eval()
    with torch.inference_mode():
        for index, row in enumerate(rows):
            units, label, family = dataset[index]
            logit, attribution = predict_units(model, units, device)
            score = float(torch.sigmoid(logit).cpu())
            labels.append(label)
            scores.append(score)
            entry = per_kind.setdefault(row["modality"], ([], []))
            entry[0].append(label)
            entry[1].append(score)
            if family >= 0 and attribution is not None:
                family_total += 1
                family_correct += int(int(attribution.argmax()) == family)
    return {"overall": metrics(labels, scores, config["threshold"]),
            "per_modality": {kind: metrics(y, s, config["threshold"]) for kind, (y, s) in per_kind.items()},
            "known_family_accuracy_on_stego": family_correct / family_total if family_total else None,
            "known_family_samples": family_total}


def train(manifest_path, config_path, output, device="cpu"):
    config = json.loads(Path(config_path).read_text())
    validate_config(config)
    seed(config["seed"])
    rows = manifest(manifest_path)
    splits = {name: [row for row in rows if row["split"] == name] for name in ("train", "val")}
    for name, part in splits.items():
        if {row["label"] for row in part} != {0, 1}:
            raise ValueError(f"{name} needs both classes")
        for kind in {row["modality"] for row in part}:
            if {row["label"] for row in part if row["modality"] == kind} != {0, 1}:
                raise ValueError(f"{name}/{kind} needs both classes to avoid modality shortcuts")
    supported = sorted({row["modality"] for row in splits["train"]})
    if set(supported) != {row["modality"] for row in splits["val"]}:
        raise ValueError("Training/validation modality sets must match")
    families = sorted({row["family"] for row in splits["train"] if row["label"]})
    model = Detector(config["branch"], families).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    dataset = MediaDataset(splits["train"], config, families)
    batches = DataLoader(dataset, batch_size=None, sampler=torch.utils.data.RandomSampler(dataset))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    best = -1.0
    for epoch in range(config["epochs"]):
        model.train()
        total = 0.0
        optimizer.zero_grad(set_to_none=True)
        for index, (units, label, family) in enumerate(batches):
            # Use one randomly selected unit for bounded training memory.
            # Valid only when clip labels apply to sampled units; see README.
            unit = units[torch.randint(len(units), (1,)).item()][None].to(device)
            result = model(unit)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(result["logit"], torch.tensor([float(label)], device=device))
            if int(family) >= 0:
                loss = loss + 0.2 * torch.nn.functional.cross_entropy(result["family"], torch.tensor([int(family)], device=device))
            total += float(loss.detach())
            group_start = (index // config["batch_size"]) * config["batch_size"]
            group_size = min(config["batch_size"], len(dataset) - group_start)
            (loss / group_size).backward()
            if (index + 1) % config["batch_size"] == 0 or index + 1 == len(dataset):
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        evaluation = evaluate_rows(model, splits["val"], config, families, device)
        entry = {"epoch": epoch + 1, "loss": total / len(dataset), "validation": evaluation}
        with (output / "history.jsonl").open("a") as stream:
            stream.write(json.dumps(entry) + "\n")
        print(json.dumps(entry))
        if evaluation["overall"]["roc_auc"] > best:
            best = evaluation["overall"]["roc_auc"]
            torch.save({"format": "genie-v2", "weights": model.state_dict(), "config": config,
                        "families": families, "supported_modalities": supported,
                        "dataset_manifest_sha256": digest(manifest_path), "epoch": epoch + 1,
                        "torch_version": str(torch.__version__)}, output / "best.pt")
    write_json(output / "checkpoint.json", {"sha256": digest(output / "best.pt")})


def evaluate(manifest_path, checkpoint, split, device="cpu"):
    model, state = load_model(checkpoint, device)
    rows = [row for row in manifest(manifest_path) if row["split"] == split]
    if any(row["modality"] not in state["supported_modalities"] for row in rows):
        raise ValueError("Evaluation contains an untrained modality")
    return evaluate_rows(model, rows, state["config"], state["families"], device)
