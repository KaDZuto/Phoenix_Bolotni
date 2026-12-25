import json

import numpy as np
import pytest
import soundfile as sf

from scripts.train_pilot import grouped_split, make_records, select_binary_threshold, thin_split_classes, validate_review_status


def write_clip(path, recording_id, *, license="CC BY 4.0", reviewed=True, source_dataset="", original_license=""):
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.zeros(16000, dtype=np.float32), 16000)
    sidecar = path.with_suffix(path.suffix + ".json")
    sidecar.write_text(json.dumps({
        "recording_id": recording_id,
        "license": license,
        "original_clip_license": original_license,
        "source_dataset": source_dataset,
        "reviewed": reviewed,
    }), encoding="utf-8")
    return path


def test_grouped_split_keeps_recording_ids_disjoint():
    records = []
    for cls in ("_noise", "ardea_cinerea"):
        for index in range(5):
            records.append({"recording_id": f"{cls}_{index}", "class_name": cls, "path": f"{cls}_{index}.wav", "label": 0})
    splits = grouped_split(records, seed=7)
    groups = [{r["recording_id"] for r in splits[split]} for split in ("train", "val", "test")]
    assert all(groups[i].isdisjoint(groups[j]) for i in range(3) for j in range(i + 1, 3))
    assert all(splits[split] for split in ("train", "val", "test"))


def test_grouped_split_rejects_too_few_sources():
    records = [
        {"recording_id": "noise_1", "class_name": "_noise", "path": "noise_1.wav", "label": 0},
        {"recording_id": "noise_2", "class_name": "_noise", "path": "noise_2.wav", "label": 0},
        {"recording_id": "bird_1", "class_name": "bird", "path": "bird_1.wav", "label": 1},
    ]
    with pytest.raises(ValueError, match="independent source"):
        grouped_split(records, seed=1)


def test_make_records_requires_source_id(tmp_path):
    noise = tmp_path / "_noise"
    bird = tmp_path / "ardea_cinerea"
    write_clip(noise / "a.wav", "noise_1")
    write_clip(bird / "b.wav", "bird_1")
    sidecar = (bird / "b.wav.json")
    metadata = json.loads(sidecar.read_text(encoding="utf-8"))
    metadata.pop("recording_id")
    sidecar.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="recording_id"):
        make_records(tmp_path, 500, target_class="ardea_cinerea")


def test_validate_review_status_checks_esc50_individual_license(tmp_path):
    path = write_clip(
        tmp_path / "_noise" / "esc50_1.wav", "freesound_1",
        license="CC BY-NC 3.0", source_dataset="ESC-50",
    )
    record = {"path": str(path)}
    with pytest.raises(ValueError, match="individual source license"):
        validate_review_status([record])


def test_validate_review_status_blocks_unreviewed_without_override(tmp_path):
    path = write_clip(tmp_path / "_noise" / "a.wav", "noise_1", reviewed=False)
    with pytest.raises(ValueError, match="reviewed=true"):
        validate_review_status([{"path": str(path)}])


def test_thin_split_classes_flags_single_target_source_in_test():
    counts = {
        "train": {"_noise": 30, "ardea_cinerea": 6},
        "val": {"_noise": 8, "ardea_cinerea": 1},
        "test": {"_noise": 8, "ardea_cinerea": 1},
    }
    assert thin_split_classes(counts) == [
        {"split": "val", "class": "ardea_cinerea", "source_count": 1},
        {"split": "test", "class": "ardea_cinerea", "source_count": 1},
    ]


def test_select_binary_threshold_is_selected_on_validation_only():
    probabilities = [0.1, 0.2, 0.8, 0.9]
    labels = [0, 0, 1, 1]
    threshold, score = select_binary_threshold(probabilities, labels, positive_label=1)
    assert 0.2 < threshold <= 0.8
    assert score == pytest.approx(1.0)
