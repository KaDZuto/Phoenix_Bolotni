#!/usr/bin/env python3
"""Small, test-split-safe pilot: frozen pretrained image backbone on log-Mel."""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

# Direct execution sets sys.path[0] to scripts/, so add the repository root for
# shared modules such as audio_utils.py.
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audio_utils import TARGET_LEN, TARGET_SR, audio_to_logmel, crop_or_pad, resample_if_needed


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", default="dataset_pilot")
    p.add_argument("--out-dir", default="model_output_pilot")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-per-class", type=int, default=500)
    p.add_argument(
        "--allow-unreviewed-pilot",
        action="store_true",
        help="Allow unreviewed sidecars for a technical smoke test only; test metrics are not research-valid.",
    )
    p.add_argument(
        "--allow-small-split",
        action="store_true",
        help="Allow fewer than 3 independent source IDs per class in any split; technical smoke test only.",
    )
    p.add_argument("--confidence-threshold", type=float, default=0.60,
                    help="Pilot abstention threshold; report coverage and selective accuracy at this fixed value.")
    task = p.add_mutually_exclusive_group()
    task.add_argument(
        "--binary-bird",
        action="store_true",
        help="Merge all species folders into 'bird' vs _noise.",
    )
    task.add_argument(
        "--target-class",
        help="Train target species vs no-target (all other species folders plus _noise).",
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    if not 0.0 <= args.confidence_threshold <= 1.0:
        p.error("--confidence-threshold must be between 0 and 1")
    return args


class AudioDataset(Dataset):
    def __init__(self, records, training=False):
        self.records = records
        self.training = training

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        rec = self.records[index]
        wave, sr = sf.read(rec["path"], always_2d=True, dtype="float32")
        wave = wave.mean(axis=1)
        wave = resample_if_needed(wave, sr, TARGET_SR)
        wave = crop_or_pad(wave, TARGET_LEN, train=self.training)
        feat = audio_to_logmel(wave, TARGET_SR)
        feat = F.interpolate(feat.unsqueeze(0), size=(224, 224), mode="bilinear", align_corners=False).squeeze(0)
        mean = torch.tensor((0.485, 0.456, 0.406), dtype=feat.dtype).view(3, 1, 1)
        std = torch.tensor((0.229, 0.224, 0.225), dtype=feat.dtype).view(3, 1, 1)
        feat = (feat - mean) / std
        if self.training and random.random() < 0.5:
            feat = feat + torch.randn_like(feat) * random.uniform(0.005, 0.03)
        return feat, rec["label"]


def make_records(data_dir: Path, max_per_class: int, binary_bird: bool = False, target_class: str | None = None):
    folders = sorted(p.name for p in data_dir.iterdir() if p.is_dir())
    if "_noise" not in folders or len(folders) < 2:
        raise ValueError("Pilot needs at least one bird class and a _noise folder.")
    records = []
    if binary_bird:
        class_sources = {"_noise": ["_noise"], "bird": [name for name in folders if name != "_noise"]}
    elif target_class:
        if target_class == "_noise":
            raise ValueError("--target-class must name a species folder, not _noise.")
        other_folders = [name for name in folders if name != target_class]
        class_sources = {"_noise": other_folders, target_class: [target_class]}
    else:
        class_sources = {name: [name] for name in folders}
    classes = sorted(class_sources)
    if target_class and binary_bird:
        raise ValueError("Choose either --binary-bird or --target-class, not both.")
    if target_class and target_class not in folders:
        raise ValueError(f"Target class {target_class!r} was not found in {data_dir}.")
    for label, cls in enumerate(classes):
        class_paths = []
        for source_folder in class_sources[cls]:
            class_paths.extend(
                p for p in (data_dir / source_folder).rglob("*")
                if p.suffix.lower() in {".wav", ".ogg", ".oga", ".flac", ".mp3"}
            )
        paths = sorted(set(class_paths))
        for path in paths:
            # Prefer source IDs from sidecars; fall back to XC id embedded in name
            # so separately encoded mirrors of one recording cannot leak.
            sidecar = path.with_suffix(path.suffix + ".json")
            metadata = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.exists() else {}
            xc_id = re.search(r"XC\s*0*(\d+)", path.name, re.IGNORECASE)
            group = metadata.get("recording_id") or (f"XC{xc_id.group(1)}" if xc_id else None)
            if not group:
                raise ValueError(
                    f"Missing recording_id in sidecar for {path}; refusing to treat a filename as an independent source."
                )
            source_license = metadata.get("original_clip_license") or metadata.get("license", "")
            records.append({
                "path": str(path), "label": label, "class_name": cls, "recording_id": group,
                "source_location": metadata.get("description", "") if cls not in {"_noise", target_class} else metadata.get("location", ""),
                "source_license": source_license,
                "source_dataset": metadata.get("source_dataset", ""),
                "source_reviewed": metadata.get("reviewed") is True,
            })
        if max_per_class:
            class_records = [r for r in records if r["class_name"] == cls]
            keep = {r["path"] for r in class_records[:max_per_class]}
            records = [r for r in records if r["class_name"] != cls or r["path"] in keep]
    if not records:
        raise ValueError(f"No supported audio files in {data_dir}")
    # A source recording must never carry conflicting binary labels. When a target
    # species is evaluated, discard same-recording negatives rather than leaking
    # an alternate crop/encoding into the opposite class.
    group_labels = {}
    for record in records:
        group_labels.setdefault(record["recording_id"], set()).add(record["class_name"])
    conflicts = {group for group, labels in group_labels.items() if len(labels) > 1}
    if conflicts:
        records = [record for record in records if record["recording_id"] not in conflicts]
    if not records:
        raise ValueError("No records remain after excluding source IDs with conflicting labels.")
    return classes, records


def validate_review_status(records, allow_unreviewed=False):
    unreviewed = []
    for record in records:
        sidecar = Path(record["path"] + ".json")
        if not sidecar.exists():
            unreviewed.append(record["path"])
            continue
        metadata = json.loads(sidecar.read_text(encoding="utf-8"))
        if not metadata.get("recording_id"):
            raise ValueError(f"Missing recording_id in sidecar for {record['path']}.")
        if not (metadata.get("original_clip_license") or metadata.get("license")):
            raise ValueError(f"Missing source license metadata for {record['path']}.")
        if metadata.get("source_dataset") == "ESC-50" and not metadata.get("original_clip_license"):
            raise ValueError(f"ESC-50 clip lacks individual source license: {record['path']}.")
        if metadata.get("reviewed") is not True:
            unreviewed.append(record["path"])
    if unreviewed and not allow_unreviewed:
        raise ValueError(
            f"{len(unreviewed)} audio files lack reviewed=true in sidecars. "
            "Manually verify every recording, or use --allow-unreviewed-pilot for a non-research smoke test only."
        )
    return unreviewed


def grouped_split(records, seed, allow_small=False):
    # Stratification by groups is unavailable in core sklearn for arbitrary groups.
    # Split each class by recording, then validate no global group collision.
    splits = {"train": [], "val": [], "test": []}
    group_classes = {}
    for r in records:
        previous = group_classes.setdefault(r["recording_id"], r["class_name"])
        if previous != r["class_name"]:
            raise ValueError(f"Recording {r['recording_id']} is assigned to multiple classes: {previous}, {r['class_name']}")
    rng = random.Random(seed)
    for cls in sorted({r["class_name"] for r in records}):
        cls_records = [r for r in records if r["class_name"] == cls]
        groups = sorted({r["recording_id"] for r in cls_records})
        rng.shuffle(groups)
        if len(groups) < 3 and not allow_small:
            raise ValueError(f"Class {cls} has only {len(groups)} independent source(s); need at least 3 for train/val/test.")
        if len(groups) < 3:
            # Preserve train/val/test visibility for a diagnostic run only; the
            # resulting partitions cannot support a generalization claim.
            train = set(groups[:1])
            val = set(groups[1:2])
            test = set(groups[2:3])
            for split, ids in (("train", train), ("val", val), ("test", test)):
                splits[split].extend(r for r in cls_records if r["recording_id"] in ids)
            continue
        n_test = max(1, round(len(groups) * .15))
        n_val = max(1, round(len(groups) * .15))
        while n_test + n_val >= len(groups):
            if n_test >= n_val and n_test > 1: n_test -= 1
            elif n_val > 1: n_val -= 1
            else: break
        test = set(groups[:n_test]); val = set(groups[n_test:n_test+n_val]); train = set(groups[n_test+n_val:])
        for split, ids in (("train", train), ("val", val), ("test", test)):
            splits[split].extend(r for r in cls_records if r["recording_id"] in ids)
    group_sets = [{r["recording_id"] for r in splits[s]} for s in ("train", "val", "test")]
    if any(group_sets[i] & group_sets[j] for i in range(3) for j in range(i+1, 3)):
        raise RuntimeError("recording_id leakage between splits")
    return splits


def thin_split_classes(split_group_counts):
    """Classes with fewer than three independent sources in a split cannot support a claim."""
    return [
        {"split": split, "class": cls, "source_count": count}
        for split, counts in split_group_counts.items()
        for cls, count in counts.items()
        if count < 3
    ]


def select_binary_threshold(probabilities, labels, positive_label):
    """Choose a decision threshold by validation macro-F1 only."""
    ordered = sorted({float(p) for p in probabilities})
    candidates = {0.0, 1.0, max(ordered) + 1e-7 if ordered else 1.0}
    candidates.update((left + right) / 2 for left, right in zip(ordered, ordered[1:]))
    candidates = sorted(candidates)
    best = (-1.0, 0.5)
    for threshold in candidates:
        predictions = [positive_label if p >= threshold else 1 - positive_label for p in probabilities]
        score = f1_score(labels, predictions, average="macro", labels=[0, 1], zero_division=0)
        if score > best[0] or (score == best[0] and threshold > best[1]):
            best = (score, threshold)
    return best[1], best[0]


def main():
    args = parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    data_dir, out_dir = Path(args.data_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    classes, records = make_records(
        data_dir, args.max_per_class, binary_bird=args.binary_bird, target_class=args.target_class
    )
    unreviewed = validate_review_status(records, allow_unreviewed=args.allow_unreviewed_pilot)
    binary_task = args.binary_bird or bool(args.target_class)
    splits = grouped_split(records, args.seed, allow_small=args.allow_small_split)
    source_groups = {split: sorted({r["recording_id"] for r in rows}) for split, rows in splits.items()}
    split_group_counts = {
        split: {
            cls: len({r["recording_id"] for r in rows if r["class_name"] == cls})
            for cls in classes
        }
        for split, rows in splits.items()
    }
    thin_splits = thin_split_classes(split_group_counts)
    for split, rows in splits.items():
        (out_dir / f"{split}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in rows), encoding="utf-8")
    (out_dir / "classes.json").write_text(json.dumps(classes, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Device:", args.device, "Classes:", classes)
    print("Counts:", {k: len(v) for k,v in splits.items()})

    train_dl = DataLoader(AudioDataset(splits["train"], training=True), batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=args.device == "cuda")
    val_dl = DataLoader(AudioDataset(splits["val"]), batch_size=args.batch_size, num_workers=2, pin_memory=args.device == "cuda")
    test_dl = DataLoader(AudioDataset(splits["test"]), batch_size=args.batch_size, num_workers=2, pin_memory=args.device == "cuda")

    weights = EfficientNet_B0_Weights.DEFAULT
    model = efficientnet_b0(weights=weights)
    for param in model.parameters(): param.requires_grad = False
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, len(classes))
    model = model.to(args.device)
    optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=args.lr, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    best_f1 = -1.0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train(); model.features.eval(); losses=[]
        for x,y in train_dl:
            x=x.to(args.device, non_blocking=True); y=y.to(args.device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss=loss_fn(model(x),y); loss.backward(); optimizer.step(); losses.append(loss.item())
        model.eval(); preds=[]; truth=[]; bird_probabilities=[]
        with torch.no_grad():
            for x,y in val_dl:
                logits=model(x.to(args.device))
                probabilities=torch.softmax(logits,dim=1)
                preds.extend(probabilities.argmax(1).cpu().tolist())
                truth.extend(y.tolist())
                if binary_task:
                    positive_class = "bird" if args.binary_bird else args.target_class
                    bird_probabilities.extend(probabilities[:, classes.index(positive_class)].cpu().tolist())
        if binary_task:
            positive_class = "bird" if args.binary_bird else args.target_class
            bird_label=classes.index(positive_class)
            val_threshold,val_f1=select_binary_threshold(bird_probabilities,truth,bird_label)
            val_predictions=[bird_label if p >= val_threshold else 1-bird_label for p in bird_probabilities]
        else:
            val_threshold=None
            val_f1=f1_score(truth,preds,average="macro",labels=list(range(len(classes))),zero_division=0)
            val_predictions=preds
        history.append({"epoch":epoch,"train_loss":float(np.mean(losses)),"val_macro_f1":float(val_f1),"val_bird_threshold":val_threshold})
        print(f"Epoch {epoch}/{args.epochs}: loss={np.mean(losses):.4f} val_macro_f1={val_f1:.4f}")
        if val_f1 > best_f1:
            best_f1=val_f1
            torch.save({"model":model.state_dict(),"classes":classes,"pilot":True,"bird_threshold":val_threshold},out_dir/"best.pth")

    checkpoint=torch.load(out_dir/"best.pth",map_location=args.device,weights_only=False)
    model.load_state_dict(checkpoint["model"]); model.eval()
    test_pred=[]; test_true=[]; test_confidence=[]; test_bird_probabilities=[]
    test_paths=[]; test_source_ids=[]
    test_records = splits["test"]
    with torch.no_grad():
        for batch_index, (x,y) in enumerate(test_dl):
            logits=model(x.to(args.device))
            probabilities=torch.softmax(logits,dim=1)
            confidence,prediction=probabilities.max(dim=1)
            test_pred.extend(prediction.cpu().tolist())
            test_confidence.extend(confidence.cpu().tolist())
            if binary_task:
                positive_class = "bird" if args.binary_bird else args.target_class
                test_bird_probabilities.extend(probabilities[:, classes.index(positive_class)].cpu().tolist())
            test_true.extend(y.tolist())
            batch_records = test_records[batch_index * len(y):(batch_index + 1) * len(y)]
            test_paths.extend(record["path"] for record in batch_records)
            test_source_ids.extend(record["recording_id"] for record in batch_records)
    if binary_task:
        positive_class = "bird" if args.binary_bird else args.target_class
        bird_label=classes.index(positive_class)
        bird_threshold=float(checkpoint.get("bird_threshold",0.5))
        test_pred=[bird_label if p >= bird_threshold else 1-bird_label for p in test_bird_probabilities]
    test_f1=f1_score(test_true,test_pred,average="macro",labels=list(range(len(classes))),zero_division=0)
    report=classification_report(test_true,test_pred,labels=list(range(len(classes))),target_names=classes,output_dict=True,zero_division=0)
    (out_dir/"classification_report_test.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    np.savetxt(out_dir/"confusion_matrix_test.csv",confusion_matrix(test_true,test_pred,labels=list(range(len(classes)))),fmt="%d",delimiter=",")
    accepted=[i for i,score in enumerate(test_confidence) if score >= args.confidence_threshold]
    accepted_set=set(accepted)
    with (out_dir/"test_predictions.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f)
        w.writerow(["path","recording_id","true_class","predicted_class","confidence","accepted"])
        for index, (path,source,true_label,prediction,confidence) in enumerate(zip(
            test_paths,test_source_ids,test_true,test_pred,test_confidence
        )):
            w.writerow([
                path,source,classes[true_label],classes[prediction],f"{confidence:.6f}",
                int(index in accepted_set),
            ])
    accepted_true=[test_true[i] for i in accepted]
    accepted_pred=[test_pred[i] for i in accepted]
    if accepted:
        accepted_report=classification_report(
            accepted_true,accepted_pred,labels=list(range(len(classes))),
            target_names=classes,output_dict=True,zero_division=0,
        )
        np.savetxt(
            out_dir/"confusion_matrix_test_accepted.csv",
            confusion_matrix(accepted_true,accepted_pred,labels=list(range(len(classes)))),
            fmt="%d",delimiter=",",
        )
    else:
        accepted_report={"note":"No test sample reached the fixed confidence threshold."}
    (out_dir/"classification_report_test_accepted.json").write_text(
        json.dumps(accepted_report,ensure_ascii=False,indent=2),encoding="utf-8"
    )
    selective={
        "threshold":args.confidence_threshold,
        "threshold_kind":"max_softmax_confidence_for_abstention",
        "decision_threshold":float(checkpoint.get("bird_threshold")) if binary_task else None,
        "accepted_count":len(accepted),
        "abstained_count":len(test_true)-len(accepted),
        "total_count":len(test_true),
        "coverage":len(accepted)/len(test_true) if test_true else 0.0,
        "accuracy_on_accepted":sum(test_pred[i] == test_true[i] for i in accepted)/len(accepted) if accepted else None,
        "note":"Threshold fixed before test; small pilot estimates are descriptive only.",
    }
    (out_dir/"selective_test_metrics.json").write_text(json.dumps(selective,ensure_ascii=False,indent=2),encoding="utf-8")

    groups = defaultdict(lambda: {"true": [], "accepted_prediction": []})
    for index, source in enumerate(test_source_ids):
        groups[source]["true"].append(test_true[index])
        if index in accepted_set:
            groups[source]["accepted_prediction"].append(test_pred[index])
    group_rows=[]
    for source, values in sorted(groups.items()):
        true_label=Counter(values["true"]).most_common(1)[0][0]
        if values["accepted_prediction"]:
            prediction=Counter(values["accepted_prediction"]).most_common(1)[0][0]
        else:
            prediction=None
        group_rows.append({
            "recording_id":source,
            "true_class":classes[true_label],
            "predicted_class":classes[prediction] if prediction is not None else None,
            "window_count":len(values["true"]),
            "accepted_window_count":len(values["accepted_prediction"]),
        })
    with (out_dir/"test_predictions_by_source.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(group_rows[0]) if group_rows else [
            "recording_id","true_class","predicted_class","window_count","accepted_window_count"
        ])
        w.writeheader(); w.writerows(group_rows)
    answered=[row for row in group_rows if row["predicted_class"] is not None]
    if answered:
        group_true=[classes.index(row["true_class"]) for row in answered]
        group_pred=[classes.index(row["predicted_class"]) for row in answered]
        group_metrics={
            "source_count":len(group_rows),
            "answered_source_count":len(answered),
            "abstained_source_count":len(group_rows)-len(answered),
            "source_coverage":len(answered)/len(group_rows),
            "accuracy_on_answered_sources":sum(t == p for t,p in zip(group_true,group_pred))/len(answered),
            "macro_f1_on_answered_sources":float(f1_score(
                group_true,group_pred,average="macro",labels=list(range(len(classes))),zero_division=0
            )),
            "note":"Group prediction is majority vote of accepted windows; small sample, descriptive only.",
        }
    else:
        group_metrics={"source_count":len(group_rows),"answered_source_count":0,"note":"No source reached the fixed confidence threshold."}
    (out_dir/"group_test_metrics.json").write_text(json.dumps(group_metrics,ensure_ascii=False,indent=2),encoding="utf-8")

    with (out_dir/"training_history.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=["epoch","train_loss","val_macro_f1","val_bird_threshold"]);w.writeheader();w.writerows(history)
    task_name = "binary_bird_vs_no_target_bird" if args.binary_bird else (
        f"{args.target_class}_vs_other_sounds" if args.target_class else "multiclass_species_plus_noise"
    )
    run={"pilot":True,"task":task_name,"seed":args.seed,"classes":classes,"counts":{k:len(v) for k,v in splits.items()},"source_group_counts":{k:len(v) for k,v in source_groups.items()},"source_groups":source_groups,"source_group_counts_by_class":split_group_counts,"unreviewed_file_count":len(unreviewed),"research_valid":not bool(unreviewed) and not args.allow_small_split and not thin_splits,"thin_split_classes":thin_splits,"small_split_override":args.allow_small_split,"diagnostic_only":bool(unreviewed) or args.allow_small_split or bool(thin_splits),"best_val_macro_f1":best_f1,"test_macro_f1":test_f1,"group_test_macro_f1":group_metrics.get("macro_f1_on_answered_sources"),"validation_selected_bird_threshold":checkpoint.get("bird_threshold"),"device":args.device,"torch":torch.__version__}
    (out_dir/"run_config.json").write_text(json.dumps(run,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"PILOT ONLY — test_macro_f1={test_f1:.4f}; see {out_dir}")


if __name__ == "__main__":
    main()
