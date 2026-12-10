"""Compare vowel representations with classification, RSA, and controlled feature ABX."""

import hashlib
import html
from itertools import combinations
import json
import os
from pathlib import Path
import random
import re
import tempfile
import warnings

import numpy as np
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs
from plotly.subplots import make_subplots
from scipy.spatial.distance import cdist, pdist
from scipy.stats import rankdata
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import DataLoader, Subset

import hyper_params as hp
from language_registry import languages


SCHEMA = "vowel_classification_v4_timeline"
ACOUSTIC_STEPS = 21
REPRESENTATIONS = {
    "encoder_l1_forward": "Encoder layer 1 · forward",
    "encoder_l1_backward": "Encoder layer 1 · backward",
    "encoder_l2_forward": "Encoder layer 2 · forward",
    "encoder_l2_backward": "Encoder layer 2 · backward",
    "decoder_context": "Decoder attention context",
    "decoder_l1": "Decoder LSTM layer 1",
    "synthesizer_input": "Synthesizer context / upsampled representation",
    "synthesizer_l1": "Synthesizer LSTM layer 1",
    "synthesizer_l2": "Synthesizer LSTM layer 2",
}
TARGET_FEATURES = ("V1_backness", "V1_height", "V2_backness", "V2_height")
CLASSIFICATION_TASKS = {
    f"{source}_to_{target}_{feature}": f"{source} representation → underlying {target} {feature}"
    for source in ("V1", "V2") for target in ("V1", "V2") for feature in ("backness", "height")
}
CONDITION_COLORS = {"harmony": "#D53E4F", "disharmony": "#3288BD"}
STAGES = {"initial": "Before training", "final": "Final model"}


RSA_VERSION = "token_rsa_category_display_v1"
RSA_REFERENCES = {
    "V1_backness": "V1 backness", "V1_height": "V1 height", "V1_acoustic": "V1 input acoustics",
    "V2_backness": "V2 backness", "V2_height": "V2 height", "V2_acoustic": "V2 input acoustics",
}


ABX_VERSION = "controlled_feature_abx_v1"
ABX_DIRECTIONS = {"V1_to_V1": "Within V1", "V2_to_V2": "Within V2", "V1_to_V2": "V1 → V2", "V2_to_V1": "V2 → V1"}


def _classification_split(recorder, indices):
    words = [recorder.dataset.annotations.iloc[index].ur_string for index in indices]
    unique_words = sorted(set(words))
    features = {}
    for word in unique_words:
        vowels = [char for char in word if char in recorder.language.vowel]
        if len(vowels) == 2:
            features[word] = [
                recorder.language.vowel[vowel][feature]
                for vowel in vowels for feature in (0, 1)
            ]
    eligible_words = [word for word in unique_words if word in features]
    labels = {}
    targets = np.full((len(words), 4), -1, dtype=int)
    for task_index, task in enumerate(TARGET_FEATURES):
        classes = sorted({features[word][task_index] for word in eligible_words})
        labels[task] = classes
        lookup = {label: i for i, label in enumerate(classes)}
        for i, word in enumerate(words):
            if word in features:
                targets[i, task_index] = lookup[features[word][task_index]]
    word_folds = {}
    strategy = "Unavailable: fewer than five eligible underlying word types"
    if len(eligible_words) >= 5:
        strata = ["|".join(features[word]) for word in eligible_words]
        _, counts = np.unique(strata, return_counts=True)
        if counts.min() >= 5:
            splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=hp.base_seed)
            strategy = "Five folds stratified by the four underlying vowel features"
        else:
            splitter = KFold(n_splits=5, shuffle=True, random_state=hp.base_seed)
            strategy = "Five shuffled word folds; joint feature strata too small for stratification"
        for fold, (_, test) in enumerate(splitter.split(eligible_words, strata)):
            for index in test:
                word_folds[eligible_words[index]] = fold
    folds = np.array([word_folds.get(word, -1) for word in words], dtype=int)
    manifest = {
        "seed": hp.base_seed, "fold_count": 5, "strategy": strategy,
        "classes": labels,
        "words": [{"ur": word, "fold": word_folds.get(word, -1), "features": features.get(word)} for word in unique_words],
    }
    manifest["split_id"] = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[:20]
    return targets, folds, manifest


def _probe(values, targets, folds, seed):
    valid = np.isfinite(values).all(axis=1) & (folds >= 0) & (targets >= 0).all(axis=1)
    predictions = np.full(targets.shape, -1, dtype=int)
    folds_used = np.zeros(4, dtype=int)
    for fold in range(5):
        train = valid & (folds != fold)
        test = valid & (folds == fold)
        if not train.any() or not test.any():
            continue
        scaler = StandardScaler()
        train_values = scaler.fit_transform(values[train])
        test_values = scaler.transform(values[test])
        for task_index in range(4):
            if len(np.unique(targets[train, task_index])) != 2:
                continue
            classifier = LogisticRegression(C=1.0, class_weight="balanced", solver="liblinear",
                                            max_iter=1000, random_state=seed)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                classifier.fit(train_values, targets[train, task_index])
            if any(issubclass(item.category, ConvergenceWarning) for item in caught):
                continue
            predictions[test, task_index] = classifier.predict(test_values)
            folds_used[task_index] += 1
    results = {}
    for task_index, task in enumerate(TARGET_FEATURES):
        evaluated = valid & (predictions[:, task_index] >= 0)
        labels = targets[evaluated, task_index]
        score = None
        if valid.any() and evaluated.sum() == valid.sum() and len(np.unique(labels)) == 2:
            score = float(balanced_accuracy_score(labels, predictions[evaluated, task_index]))
        results[task] = {"score": score, "available": int(valid.sum()), "evaluated": int(evaluated.sum()),
                         "folds_used": int(folds_used[task_index]),
                         "class_counts": [int((labels == value).sum()) for value in (0, 1)]}
    return results


def _classify_vowels(vectors, rows, targets, folds, seed):
    results = {}
    for name, values in vectors.items():
        results[name] = {}
        for source in ("V1", "V2"):
            selected = np.array([i for i, row in enumerate(rows) if row["position"] == source], dtype=int)
            word_indices = np.array([rows[i]["test_index"] for i in selected], dtype=int)
            scores = _probe(values[selected], targets[word_indices], folds[word_indices], seed)
            for target, stats in scores.items():
                results[name][f"{source}_to_{target}"] = stats
    return results


def _classify_timelines(vectors, words, targets, folds, seed):
    results = {}
    for structure in sorted({word["structure"] for word in words}):
        selected = np.array([i for i, word in enumerate(words) if word["structure"] == structure], dtype=int)
        results[structure] = {}
        for name, values in vectors.items():
            decoder = name.startswith("decoder")
            steps = len(structure) if decoder else ACOUSTIC_STEPS
            scores = [_probe(values[selected, step], targets[selected], folds[selected], seed) for step in range(steps)]
            results[structure][name] = {
                "timesteps": list(range(1, steps + 1)) if decoder else np.linspace(0, 100, steps).tolist(),
                "tasks": {task: [score[task] for score in scores] for task in TARGET_FEATURES},
            }
    return results


def _normalize_sequence(sequence):
    if len(sequence) == 0 or not np.isfinite(sequence).all():
        raise ValueError("Empty or non-finite acoustic timeline")
    source = np.linspace(0, 1, len(sequence))
    destination = np.linspace(0, 1, ACOUSTIC_STEPS)
    return np.column_stack([np.interp(destination, source, sequence[:, dimension])
                            for dimension in range(sequence.shape[1])]).astype(np.float32)


def _row_indices(subset, dataset):
    indices = np.arange(len(subset))
    while isinstance(subset, Subset):
        indices = np.asarray(subset.indices)[indices]
        subset = subset.dataset
    if subset is not dataset:
        raise ValueError("The evaluation loader must reference the recorder's dataset")
    return indices.tolist()


def _reference_intervals(recorder, row, side, cache):
    word = row[f"{side}_string"]
    ref = row[f"{side}_var"]
    path = Path(hp.audio_root) / (recorder.lang_name + "_segmented") / (ref + ".TextGrid")
    if path not in cache:
        cache[path] = recorder.read_vowel_intervals(str(path))
    intervals = cache[path]
    if len(intervals) != 2:
        raise ValueError(f"Expected two vowel intervals in {path}")
    if recorder.validate_vowel_label([item[2] for item in intervals], word) != [
        char for char in word if char in recorder.language.vowel
    ]:
        raise ValueError(f"Vowel labels do not match {word} in {path}")
    return intervals


def _pool_interval(sequence, interval, acoustic_mask):
    start, end, _ = interval
    if not (np.isfinite(start) and np.isfinite(end) and 0 <= start < end):
        raise ValueError(f"Invalid vowel interval: {interval}")
    left = int(round(start * hp.sample_rate / hp.hop_length))
    right = int(round(end * hp.sample_rate / hp.hop_length))
    right = max(left + 1, right)
    if left >= len(sequence) or right > len(sequence):
        raise ValueError(f"Vowel interval exceeds the acoustic window: {interval}")
    selected = acoustic_mask[left:right]
    if not selected.any():
        raise ValueError(f"Vowel interval contains no non-padding frames: {interval}")
    return sequence[left:right][selected].mean(dim=0).numpy()


def _input_manifest(recorder, indices):
    counts, manifest = {}, []
    for test_index, index in enumerate(indices):
        row = recorder.dataset.annotations.iloc[index]
        identity = json.dumps([str(row.ur_var), str(row.ur_string)], ensure_ascii=False)
        occurrence = counts.get(identity, 0)
        counts[identity] = occurrence + 1
        manifest.append({"key": identity + f"#{occurrence}", "test_index": test_index,
                         "dataset_index": index, "ur": str(row.ur_string), "source": str(row.ur_var),
                         "structure": "".join("V" if char in recorder.language.vowel else "C" for char in row.ur_string)})
    return manifest


def _setting(info):
    return info["language"], info["property"], info["direction"]


def _check_inputs(left, right):
    if sorted(item["key"] for item in left["inputs"]) != sorted(item["key"] for item in right["inputs"]):
        raise ValueError(f"Input test stimuli do not match for {_setting(left)}, run {left['run']}: "
                         f"{left['architecture']} / {left['condition']} versus {right['architecture']} / {right['condition']}")
    if left["split"]["split_id"] != right["split"]["split_id"]:
        raise ValueError(f"Classifier word folds do not match for {_setting(left)}, run {left['run']}")


def _first_encoder_layer(rnn):
    parameter = rnn.weight_ih_l0
    devices = [parameter.device.index] if parameter.is_cuda else []
    with torch.random.fork_rng(devices=devices):
        layer = torch.nn.LSTM(rnn.input_size, rnn.hidden_size, num_layers=1,
                              bias=rnn.bias, batch_first=rnn.batch_first,
                              bidirectional=True, proj_size=rnn.proj_size).to(parameter)
    layer.load_state_dict({name: value for name, value in rnn.state_dict().items() if "_l0" in name})
    return layer.requires_grad_(False).eval()


def _capture_hooks(model, captures):
    encoder = model.encoder.rnn
    if encoder.num_layers != 2 or not encoder.bidirectional or model.decoder.rnn.num_layers != 1 or model.synthesizer.rnn.num_layers != 2:
        raise ValueError("This analysis requires a two-layer bidirectional encoder, one-layer decoder, and two-layer synthesizer")
    first_layer = _first_encoder_layer(encoder)

    def store(name, value):
        captures[name].append(value.detach().cpu().clone())

    def encoder_hook(module, args, output):
        first_output = first_layer(args[0])[0]
        for layer, value in ((1, first_output), (2, output[0])):
            forward, backward = value.split(encoder.hidden_size, dim=2)
            store(f"encoder_l{layer}_forward", forward.transpose(0, 1))
            store(f"encoder_l{layer}_backward", backward.transpose(0, 1))

    def decoder_hook(module, args, output):
        store("decoder_l1", output[1][0][0].unsqueeze(1))

    def synthesizer_hook(module, args, output):
        for layer in range(2):
            store(f"synthesizer_l{layer + 1}", output[1][0][layer].unsqueeze(1))

    def context_hook(module, args, output):
        store("decoder_context", output[0].transpose(0, 1))

    def conditioning_hook(module, args, output):
        value = output[0] if hasattr(model, "gaussian_upsample") else output[0].transpose(0, 1)
        store("synthesizer_input", value)

    attention = model.attention if hasattr(model, "gaussian_upsample") else model.single_attention
    conditioning = model.gaussian_upsample if hasattr(model, "gaussian_upsample") else model.multi_attention
    return [encoder.register_forward_hook(encoder_hook), model.decoder.rnn.register_forward_hook(decoder_hook),
            model.synthesizer.rnn.register_forward_hook(synthesizer_hook), attention.register_forward_hook(context_hook),
            conditioning.register_forward_hook(conditioning_hook)]


def _extract_stage(model, recorder, loader, indices, inputs, intervals):
    captures = {name: [] for name in REPRESENTATIONS}
    vectors = {name: [] for name in (*REPRESENTATIONS, "raw_input")}
    rows, skipped, dimensions, timelines = [], {}, {}, {}
    text_steps = max(len(recorder.dataset.annotations.iloc[index].sr_string) for index in indices)
    handles = _capture_hooks(model, captures)
    offset = 0
    try:
        with torch.no_grad():
            for batch, count in loader:
                for values in captures.values():
                    values.clear()
                model(batch, 0.0, 0.0)
                sequences = {name: torch.cat(values, dim=1) for name, values in captures.items()}
                dimensions.update({name: value.shape[-1] for name, value in sequences.items()})
                if not timelines:
                    timelines = {name: np.full((len(indices), text_steps if name.startswith("decoder") else ACOUSTIC_STEPS, value.shape[-1]),
                                               np.nan, dtype=np.float32) for name, value in sequences.items()}
                    timelines["raw_input"] = np.full((len(indices), ACOUSTIC_STEPS, recorder.dataset.n_mels), np.nan, dtype=np.float32)
                source_mask = batch[1].detach().cpu().ne(-100).any(dim=2).squeeze(1)
                target_mask = batch[3].detach().cpu().ne(-100).any(dim=2).squeeze(1)
                for item in range(count):
                    test_index = offset + item
                    row_index = indices[test_index]
                    row = recorder.dataset.annotations.iloc[row_index]
                    key = inputs[test_index]["key"]
                    try:
                        underlying = [char for char in row.ur_string if char in recorder.language.vowel]
                        positions = [i for i, char in enumerate(row.sr_string) if char in recorder.language.vowel]
                        if len(underlying) != 2 or len(positions) != 2:
                            raise ValueError("This analysis requires two vowels per word")
                        source_intervals = _reference_intervals(recorder, row, "ur", intervals)
                        target_intervals = _reference_intervals(recorder, row, "sr", intervals)
                        target_structure = "".join("V" if char in recorder.language.vowel else "C" for char in row.sr_string)
                        if target_structure != inputs[test_index]["structure"]:
                            raise ValueError("Source/target word structures differ")
                        trajectory = {}
                        for name, sequence in sequences.items():
                            if name.startswith("decoder"):
                                trajectory[name] = sequence[item, :len(row.sr_string)].numpy()
                                if len(trajectory[name]) != len(row.sr_string) or not np.isfinite(trajectory[name]).all():
                                    raise ValueError("Invalid decoder timeline")
                            else:
                                mask = source_mask[item] if name.startswith("encoder") else target_mask[item]
                                trajectory[name] = _normalize_sequence(sequence[item][mask].numpy())
                        trajectory["raw_input"] = _normalize_sequence(
                            batch[1][item, 0].detach().cpu().transpose(0, 1)[source_mask[item]].numpy())
                        pooled = []
                        for vowel_index, position in enumerate(positions):
                            values = {}
                            for name, sequence in sequences.items():
                                if name.startswith("decoder"):
                                    if position >= sequence.shape[1]:
                                        raise ValueError("Reference vowel position exceeds decoder sequence")
                                    values[name] = sequence[item, position].numpy()
                                else:
                                    source = name.startswith("encoder")
                                    interval = source_intervals[vowel_index] if source else target_intervals[vowel_index]
                                    mask = source_mask[item] if source else target_mask[item]
                                    values[name] = _pool_interval(sequence[item], interval, mask)
                            values["raw_input"] = _pool_interval(batch[1][item, 0].detach().cpu().transpose(0, 1),
                                                                source_intervals[vowel_index], source_mask[item])
                            if not all(np.isfinite(value).all() for value in values.values()):
                                raise ValueError("Non-finite vowel vector")
                            pooled.append(values)
                    except (OSError, ValueError, RuntimeError) as error:
                        skipped[key] = {"key": key, "dataset_index": row_index, "ur": str(row.ur_string), "reason": str(error)}
                        continue
                    for name, value in trajectory.items():
                        timelines[name][test_index, :len(value)] = value
                    for vowel_index, values in enumerate(pooled):
                        rows.append({"key": key, "test_index": test_index, "dataset_index": row_index,
                                     "ur": str(row.ur_string), "sr": str(row.sr_string), "position": f"V{vowel_index + 1}",
                                     "target_position": positions[vowel_index], "vowel": underlying[vowel_index]})
                        for name, value in values.items():
                            vectors[name].append(value)
                offset += count
    finally:
        for handle in handles:
            handle.remove()
    dimensions["raw_input"] = recorder.dataset.n_mels
    arrays = {name: np.stack(values).astype(np.float32) if values else np.empty((0, dimensions[name]), dtype=np.float32)
              for name, values in vectors.items()}
    return arrays, rows, skipped, timelines


def _save_archive(path, info, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        np.savez_compressed(temporary_path, metadata=np.array(json.dumps(info, ensure_ascii=False)), **arrays)
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def evaluate_representations(model, recorder, dataloader, model_file, report_file) -> None:
    """Extract initial and final vowel vectors and update the shared classification report."""
    model_file = Path(model_file).resolve()
    match = re.search(r"_epoch(-?\d+)_seq2seq\.pth$", model_file.name)
    if match is None:
        raise ValueError(f"Cannot parse model file epoch: {model_file}")
    initial_file = model_file.with_name(model_file.name[:match.start()] + "_epoch-1_seq2seq.pth")
    for path in (model_file, initial_file):
        if not path.is_file():
            raise FileNotFoundError(path)
    if int(match.group(1)) < 0:
        raise ValueError("The supplied final model must have a trained epoch")
    indices = _row_indices(dataloader.dataset, recorder.dataset)
    if not indices:
        raise ValueError("No test stimuli to analyze")
    inputs = _input_manifest(recorder, indices)
    targets, folds, split = _classification_split(recorder, indices)
    info = {
        "schema": SCHEMA, "architecture": "t2" if hasattr(model, "gaussian_upsample") else "t1",
        "trial": recorder.trial_num, "language": recorder.lang_name, "property": recorder.property,
        "direction": recorder.directionality, "condition": recorder.condition, "run": recorder.run_num,
        "epoch": int(match.group(1)), "seed": hp.base_seed, "inputs": inputs, "split": split,
        "vowel_features": {vowel: list(features) for vowel, features in recorder.language.vowel.items()},
        "model_files": {"final": str(model_file), "initial": str(initial_file)},
        "model_file_hashes": {"final": hashlib.sha256(model_file.read_bytes()).hexdigest(),
                              "initial": hashlib.sha256(initial_file.read_bytes()).hexdigest()},
        "teacher_forcing": {"text": 0.0, "audio": 0.0}, "test_items": len(indices),
    }
    report_file = Path(report_file).resolve()
    archive_dir = report_file.parent / (report_file.stem + "_vowels_data")
    for path in sorted(archive_dir.glob("*.npz")):
        with np.load(path, allow_pickle=False) as saved:
            other = json.loads(str(saved["metadata"].item()))
        if other.get("schema") != SCHEMA:
            continue
        if _setting(info) == _setting(other) and info["run"] == other["run"]:
            _check_inputs(info, other)
    batch_size = hp.batch_size
    base_collate = recorder.dataset._get_collate_fn()

    def collate(batch):
        count = len(batch)
        return base_collate(batch + [batch[-1]] * (batch_size - count)), count

    loader = DataLoader(dataloader.dataset, batch_size=batch_size, shuffle=False, drop_last=False,
                        collate_fn=collate, generator=torch.Generator().manual_seed(hp.base_seed))
    previous_weights = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    previous_mode = model.training
    random_state = random.getstate()
    stages, stage_rows, skipped, intervals, timelines = {}, {}, {}, {}, {}
    try:
        model.eval()
        for stage, path in (("final", model_file), ("initial", initial_file)):
            print(f"Interpretability {stage}: extracting {len(indices)} test stimuli", flush=True)
            model.load_state_dict(torch.load(path, map_location=next(model.parameters()).device, weights_only=True))
            stages[stage], stage_rows[stage], excluded, timelines[stage] = _extract_stage(model, recorder, loader, indices, inputs, intervals)
            for key, item in excluded.items():
                skipped.setdefault(key, dict(item, stages=[]))["stages"].append(stage)
    finally:
        model.load_state_dict(previous_weights)
        model.train(previous_mode)
        random.setstate(random_state)
    common = {row["key"] for row in stage_rows["initial"]} & {row["key"] for row in stage_rows["final"]}
    arrays = {"targets": targets, "folds": folds}
    for stage in ("final", "initial"):
        selected = [i for i, row in enumerate(stage_rows[stage]) if row["key"] in common]
        rows = [stage_rows[stage][i] for i in selected]
        if stage == "final":
            info["rows"] = rows
            arrays["raw_input"] = stages[stage]["raw_input"][selected]
            arrays["raw_timeline"] = timelines[stage]["raw_input"]
        elif rows != info["rows"]:
            raise ValueError("Initial/final vowel ordering differs")
        for name in REPRESENTATIONS:
            arrays[f"{stage}__{name}"] = stages[stage][name][selected]
            arrays[f"{stage}__timeline__{name}"] = timelines[stage][name]
    info["skipped"] = list(skipped.values())
    info["timeline_points"] = ACOUSTIC_STEPS
    identity = {key: info[key] for key in ("architecture", "trial", "language", "property", "direction", "condition", "run")}
    archive = archive_dir / (hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20] + ".npz")
    _save_archive(archive, info, arrays)
    write_report(archive_dir, report_file)
    print(f"Interpretability: initial/final models, {len(common)}/{len(indices)} words before shared exclusions; {report_file}")


def _cached_scores(path, signature, compute):
    if path.is_file():
        saved = json.loads(path.read_text())
        if saved["signature"] == signature:
            return saved["scores"]
    scores = compute()
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", suffix=".json", delete=False) as temporary:
        temporary_path = Path(temporary.name)
        json.dump({"signature": signature, "scores": scores}, temporary, allow_nan=False)
    try:
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return scores


def _prepare_scores(groups, archive_dir):
    buckets = {}
    for group in groups:
        info = group["info"]
        buckets.setdefault((*_setting(info), info["run"]), []).append(group)
    raw_runs = []
    for key, matched in buckets.items():
        reference = matched[0]
        for group in matched[1:]:
            _check_inputs(reference["info"], group["info"])
        common = set.intersection(*({row["key"] for row in group["info"]["rows"]} for group in matched))
        for group in matched:
            info = group["info"]
            selected = sorted((i for i, row in enumerate(info["rows"]) if row["key"] in common),
                              key=lambda i: (info["rows"][i]["key"], info["rows"][i]["position"]))
            rows = [info["rows"][i] for i in selected]
            group["selected"] = selected
            group["matched_words"] = len(common)
            group["excluded_keys"] = sorted({item["key"] for item in info["inputs"]} - common)
            signature = hashlib.sha256(json.dumps([SCHEMA, group["hash"], sorted(common)]).encode()).hexdigest()

            word_indices = np.array(sorted((item["test_index"] for item in info["inputs"] if item["key"] in common),
                                           key=lambda i: info["inputs"][i]["key"]), dtype=int)
            words = [info["inputs"][i] for i in word_indices]
            group["word_indices"] = word_indices

            def compute(group=group, selected=selected, rows=rows, word_indices=word_indices, words=words):
                print(f"Classifying {group['info']['architecture']} / {group['info']['condition']} / run {group['info']['run']}", flush=True)
                vowel_scores, timeline_scores = {}, {}
                for stage in STAGES:
                    vowel_scores[stage] = _classify_vowels(
                        {name: group["arrays"][f"{stage}__{name}"][selected] for name in REPRESENTATIONS},
                        rows, group["arrays"]["targets"], group["arrays"]["folds"], group["info"]["seed"],
                    )
                    timeline_scores[stage] = _classify_timelines(
                        {name: group["arrays"][f"{stage}__timeline__{name}"][word_indices] for name in REPRESENTATIONS},
                        words, group["arrays"]["targets"][word_indices], group["arrays"]["folds"][word_indices], group["info"]["seed"],
                    )
                return {"vowels": vowel_scores, "timeline": timeline_scores}

            scores = _cached_scores(group["path"].with_suffix(".scores.json"), signature, compute)
            group["scores"] = scores["vowels"]
            group["timeline_scores"] = scores["timeline"]
        selected = reference["selected"]
        raw = reference["arrays"]["raw_input"][selected]
        for group in matched[1:]:
            other = group["arrays"]["raw_input"][group["selected"]]
            if raw.shape != other.shape or not np.allclose(raw, other, rtol=1e-5, atol=1e-5):
                raise ValueError(f"Raw input vowel spectra do not match for setting/run {key}")
        word_indices = reference["word_indices"]
        raw_timeline = reference["arrays"]["raw_timeline"][word_indices]
        for group in matched[1:]:
            other = group["arrays"]["raw_timeline"][group["word_indices"]]
            if raw_timeline.shape != other.shape or not np.allclose(raw_timeline, other, rtol=1e-5, atol=1e-5):
                raise ValueError(f"Raw input timelines do not match for setting/run {key}")
        identity = hashlib.sha256(json.dumps(key).encode()).hexdigest()[:20]
        signature = hashlib.sha256(json.dumps([SCHEMA, reference["hash"], sorted(common)]).encode()).hexdigest()

        def compute_raw():
            return {
                "vowels": _classify_vowels(
                    {"raw_input": raw}, [reference["info"]["rows"][i] for i in selected],
                    reference["arrays"]["targets"], reference["arrays"]["folds"], reference["info"]["seed"],
                )["raw_input"],
                "timeline": _classify_timelines(
                    {"raw_input": raw_timeline}, [reference["info"]["inputs"][i] for i in word_indices],
                    reference["arrays"]["targets"][word_indices], reference["arrays"]["folds"][word_indices], reference["info"]["seed"],
                ),
            }

        raw_scores = _cached_scores(Path(archive_dir) / (identity + ".raw_scores.json"), signature, compute_raw)
        raw_runs.append({"setting": key[:3], "run": key[3], "scores": raw_scores["vowels"],
                         "timeline_scores": raw_scores["timeline"], "matched_words": len(common)})
    return raw_runs


def _aggregate(items):
    valid = [(label, score) for label, score in items if score is not None]
    values = [score for _, score in valid]
    return {
        "mean": float(np.mean(values)) if values else None,
        "sd": float(np.std(values, ddof=1)) if len(values) > 1 else None,
        "runs": len(values), "total": len(items),
        "details": "; ".join(f"{label}: {score:.3f}" for label, score in valid),
    }


def _bar(stats, label, color, legend=False, opacity=1.0):
    return go.Bar(
        x=[label], y=[stats["mean"]], name=label, legendgroup=label, showlegend=legend,
        marker=dict(color=color, opacity=opacity), error_y=dict(type="data", array=[stats["sd"]], visible=True),
        text=[f"{stats['mean']:.3f}" if stats["mean"] is not None else ""], textposition="outside",
        customdata=[[stats["runs"], stats["total"], html.escape(stats["details"])]],
        hovertemplate="%{x}<br>Mean balanced accuracy: %{y:.3f}<br>Scored runs: %{customdata[0]} / %{customdata[1]}<br>%{customdata[2]}<extra></extra>",
    )


def _setting_plots(groups, raw_runs, prefix):
    columns = [("t1", "initial"), ("t1", "final"), ("t2", "initial"), ("t2", "final")]
    present = {group["info"]["condition"] for group in groups}
    conditions = [condition for condition in CONDITION_COLORS if condition in present]
    plots = []
    for task, title in CLASSIFICATION_TASKS.items():
        opacity = 0.55 if task.endswith("height") else 1.0
        specs = [[{}, {}, {}, {}, {}] for _ in range(9)]
        figure = make_subplots(
            rows=9, cols=5, specs=specs, vertical_spacing=0.035, horizontal_spacing=0.035,
            column_titles=["Raw acoustic input"] + [f"{architecture.upper()} · {STAGES[stage]}" for architecture, stage in columns],
            row_titles=list(REPRESENTATIONS.values()),
        )
        for annotation in figure.layout.annotations:
            if annotation.text in REPRESENTATIONS.values():
                annotation.update(textangle=0, xanchor="left", font=dict(size=10))
        raw_stats = _aggregate([(f"run {item['run']}", item["scores"][task]["score"]) for item in raw_runs])
        for row, name in enumerate(REPRESENTATIONS, 1):
            figure.add_trace(_bar(raw_stats, "Shared input", "#707b88", opacity=opacity), row=row, col=1)
            for column, (architecture, stage) in enumerate(columns, 2):
                for condition in conditions:
                    matching = [group for group in groups if group["info"]["architecture"] == architecture
                                and group["info"]["condition"] == condition]
                    stats = _aggregate([(f"{group['info']['trial']} / run {group['info']['run']}",
                                         group["scores"][stage][name][task]["score"]) for group in matching])
                    figure.add_trace(_bar(stats, condition, CONDITION_COLORS[condition], row == 1 and column == 2, opacity=opacity),
                                     row=row, col=column)
                figure.update_xaxes(categoryorder="array", categoryarray=conditions, tickfont=dict(size=9), row=row, col=column)
        figure.update_yaxes(range=[0, 1.12], tickvals=[0, .5, 1])
        figure.update_yaxes(title_text="Balanced accuracy", row=1, col=1)
        figure.update_layout(title=dict(text=title, x=.5, xanchor="center", y=.985, yanchor="top"),
                             height=2350, barmode="group", template="plotly_white",
                             margin=dict(t=200, b=70, l=70, r=235),
                             legend=dict(orientation="h", x=.5, xanchor="center", y=1.035, yanchor="bottom"))
        plots.append(figure.to_html(full_html=False, include_plotlyjs=False, div_id=prefix + task,
                                    config={"responsive": True, "displaylogo": False}))
    return "".join(f"<section>{plot}</section>" for plot in plots)


def _rgba(color, alpha):
    return f"rgba({int(color[1:3], 16)},{int(color[3:5], 16)},{int(color[5:7], 16)},{alpha})"


def _curve_traces(items, task, x, label, color, dash, legend):
    stats = [_aggregate([(run, panel["tasks"][task][step]["score"] if panel else None)
                         for run, panel in items]) for step in range(len(x))]
    means = [item["mean"] for item in stats]
    lower = [item["mean"] - item["sd"] if item["sd"] is not None else None for item in stats]
    upper = [item["mean"] + item["sd"] if item["sd"] is not None else None for item in stats]
    opacity = .55 if task.endswith("height") else 1.0
    common = dict(x=x, legendgroup=label, showlegend=False, mode="lines", connectgaps=False)
    return [
        go.Scatter(**common, y=lower, line=dict(width=0), hoverinfo="skip"),
        go.Scatter(**common, y=upper, line=dict(width=0), fill="tonexty",
                   fillcolor=_rgba(color, .12 * opacity), hoverinfo="skip"),
        go.Scatter(x=x, y=means, mode="lines", name=label, legendgroup=label, showlegend=legend,
                   line=dict(color=_rgba(color, opacity), dash=dash, width=2), connectgaps=False,
                   customdata=[[item["runs"], item["total"], item["sd"], html.escape(item["details"]),
                                "; ".join(f"{run}: {panel['tasks'][task][step]['evaluated']}/{panel['tasks'][task][step]['available']} words"
                                          for run, panel in items if panel)] for step, item in enumerate(stats)],
                   hovertemplate=("Position: %{x}<br>Mean balanced accuracy: %{y:.3f}<br>SD: %{customdata[2]}"
                                  "<br>Scored runs: %{customdata[0]} / %{customdata[1]}<br>%{customdata[3]}"
                                  "<br>%{customdata[4]}<extra>%{fullData.name}</extra>")),
    ]


def _timeline_plots(groups, raw_runs, prefix):
    columns = [("t1", "initial"), ("t1", "final"), ("t2", "initial"), ("t2", "final")]
    present = {word["structure"] for group in groups for word in group["info"]["inputs"]}
    structures = [structure for structure in ("VCV", "VCVC", "CVCV") if structure in present]
    structures += sorted(present - set(structures))
    conditions = [condition for condition in CONDITION_COLORS if any(group["info"]["condition"] == condition for group in groups)]
    plots = []
    acoustic_x = np.linspace(0, 100, ACOUSTIC_STEPS).tolist()
    for structure in structures:
        for feature in ("backness", "height"):
            figure = make_subplots(
                rows=9, cols=5, vertical_spacing=.035, horizontal_spacing=.035,
                column_titles=["Raw acoustic input"] + [f"{architecture.upper()} · {STAGES[stage]}" for architecture, stage in columns],
                row_titles=list(REPRESENTATIONS.values()),
            )
            for annotation in figure.layout.annotations:
                if annotation.text in REPRESENTATIONS.values():
                    annotation.update(textangle=0, xanchor="left", font=dict(size=10))
            for row, name in enumerate(REPRESENTATIONS, 1):
                for vowel, dash in (("V1", "solid"), ("V2", "dash")):
                    task = f"{vowel}_{feature}"
                    items = [(f"run {item['run']}", item["timeline_scores"].get(structure, {}).get("raw_input")) for item in raw_runs]
                    for trace in _curve_traces(items, task, acoustic_x, f"Shared input · {vowel}", "#707b88", dash, row == 1):
                        figure.add_trace(trace, row=row, col=1)
                for column, (architecture, stage) in enumerate(columns, 2):
                    decoder = name.startswith("decoder")
                    x = list(range(1, len(structure) + 1)) if decoder else acoustic_x
                    for condition in conditions:
                        matched = [group for group in groups if group["info"]["architecture"] == architecture
                                   and group["info"]["condition"] == condition]
                        items = [(f"{group['info']['trial']} / run {group['info']['run']}",
                                  group["timeline_scores"][stage].get(structure, {}).get(name)) for group in matched]
                        for vowel, dash in (("V1", "solid"), ("V2", "dash")):
                            for trace in _curve_traces(items, f"{vowel}_{feature}", x, f"{condition} · {vowel}",
                                                       CONDITION_COLORS[condition], dash, row == 1 and column == 2):
                                figure.add_trace(trace, row=row, col=column)
                    figure.update_xaxes(title_text="Target phoneme position" if decoder else "Word progress (%)",
                                        tickvals=x if decoder else [0, 50, 100], title_font=dict(size=9),
                                        tickfont=dict(size=8), row=row, col=column)
                figure.update_xaxes(title_text="Input word progress (%)", tickvals=[0, 50, 100],
                                    title_font=dict(size=9), tickfont=dict(size=8), row=row, col=1)
                figure.update_yaxes(title_text="Balanced accuracy", title_font=dict(size=9), row=row, col=1)
            figure.update_yaxes(range=[0, 1.12], tickvals=[0, .5, 1])
            figure.update_layout(title=dict(text=f"{structure} · underlying vowel {feature} across the word",
                                            x=.5, xanchor="center", y=.985, yanchor="top"),
                                 height=2350, template="plotly_white", margin=dict(t=200, b=80, l=70, r=235),
                                 legend=dict(orientation="h", x=.5, xanchor="center", y=1.035, yanchor="bottom"))
            plots.append(figure.to_html(full_html=False, include_plotlyjs=False,
                                        div_id=f"{prefix}{structure}-{feature}", config={"responsive": True, "displaylogo": False}))
    return "".join(f"<section>{plot}</section>" for plot in plots)


def _rank_distances(values, metric="euclidean"):
    ranks = rankdata(pdist(values, metric=metric))
    if len(ranks):
        ranks -= ranks.mean()
    return ranks, float(np.linalg.norm(ranks))


def _rsa_correlation(left, right, count):
    rho = None
    if count >= 3 and left[1] > 0 and right[1] > 0:
        rho = float(np.clip(np.dot(left[0], right[0]) / (left[1] * right[1]), -1, 1))
    return {"rho": rho, "stimuli": count, "pairs": count * (count - 1) // 2}


def _rsa_labels(group, rows, feature):
    result = []
    for row in rows:
        task = f"{row['position']}_{feature}"
        column = TARGET_FEATURES.index(task)
        encoded = int(group["arrays"]["targets"][row["test_index"], column])
        result.append(group["info"]["split"]["classes"][task][encoded])
    return result


def _category_distances(values, rows, labels, category_levels=None):
    definitions = {}
    for feature in ("backness", "height"):
        preferred = ("front", "back") if feature == "backness" else ("high", "mid", "low")
        available = category_levels[feature] if category_levels is not None else set(labels[feature])
        levels = sorted(available, key=lambda level: (preferred.index(level) if level in preferred else len(preferred), level))
        categories = [f"{position} · {level}" for position in ("V1", "V2") for level in levels]
        codes = np.array([categories.index(f"{row['position']} · {level}") for row, level in zip(rows, labels[feature])], dtype=int)
        definitions[feature] = {"labels": categories, "codes": codes,
                                "sums": np.zeros((len(categories), len(categories))),
                                "counts": np.zeros((len(categories), len(categories)), dtype=np.int64)}
    for start in range(0, len(values), 256):
        stop = min(start + 256, len(values))
        distances = cdist(values[start:stop], values)
        valid = np.ones(distances.shape, dtype=bool)
        valid[np.arange(stop - start), np.arange(start, stop)] = False
        for item in definitions.values():
            size = len(item["labels"])
            pairs = item["codes"][start:stop, None] * size + item["codes"][None, :]
            item["sums"] += np.bincount(pairs[valid], weights=distances[valid], minlength=size * size).reshape(size, size)
            item["counts"] += np.bincount(pairs[valid], minlength=size * size).reshape(size, size)
    result = {}
    for feature, item in definitions.items():
        means = np.divide(item["sums"], item["counts"], out=np.full_like(item["sums"], np.nan), where=item["counts"] > 0)
        counts = item["counts"].copy()
        diagonal = np.diag_indices_from(counts)
        counts[diagonal] //= 2
        result[feature] = {"labels": item["labels"], "means": [[float(value) if np.isfinite(value) else None for value in row] for row in means],
                           "pairs": counts.tolist()}
    return result


def _rsa_group(group):
    rows = [group["info"]["rows"][i] for i in group["selected"]]
    labels = {feature: _rsa_labels(group, rows, feature) for feature in ("backness", "height")}
    raw = group["arrays"]["raw_input"][group["selected"]]
    levels = {feature: set(group["info"]["split"]["classes"][f"V1_{feature}"])
                        | set(group["info"]["split"]["classes"][f"V2_{feature}"]) for feature in ("backness", "height")}
    references, identities = {}, {}
    for position in ("V1", "V2"):
        selected = np.array([i for i, row in enumerate(rows) if row["position"] == position], dtype=int)
        references[position] = {"indices": selected, "acoustic": _rank_distances(raw[selected])}
        for feature in ("backness", "height"):
            values = np.array([labels[feature][i] for i in selected])
            _, codes = np.unique(values, return_inverse=True)
            references[position][feature] = _rank_distances(codes[:, None], "hamming")
        identities[position] = {}
        for vowel in sorted({rows[i]["vowel"] for i in selected}):
            subset = np.array([i for i in selected if rows[i]["vowel"] == vowel], dtype=int)
            identities[position][vowel] = {"indices": subset, "acoustic": _rank_distances(raw[subset])}
    result = {}
    for stage in STAGES:
        result[stage] = {"categories": {}, "references": {}, "within": {}}
        for name in ("raw_input", *REPRESENTATIONS):
            values = raw if name == "raw_input" else group["arrays"][f"{stage}__{name}"][group["selected"]]
            result[stage]["categories"][name] = _category_distances(values, rows, labels, levels)
            scores, within = {}, {}
            for position, reference in references.items():
                rank = _rank_distances(values[reference["indices"]])
                for feature in ("backness", "height", "acoustic"):
                    scores[f"{position}_{feature}"] = _rsa_correlation(rank, reference[feature], len(reference["indices"]))
                within[position] = {vowel: _rsa_correlation(_rank_distances(values[item["indices"]]), item["acoustic"], len(item["indices"]))
                                    for vowel, item in identities[position].items()}
            result[stage]["references"][name] = scores
            result[stage]["within"][name] = within
    return result


def _rsa_cross_pair(left, right):
    _check_inputs(left["info"], right["info"])
    left_rows = [left["info"]["rows"][i] for i in left["selected"]]
    right_rows = [right["info"]["rows"][i] for i in right["selected"]]
    if [(row["key"], row["position"]) for row in left_rows] != [(row["key"], row["position"]) for row in right_rows]:
        raise ValueError("Cross-model RSA requires identically ordered included vowel tokens")
    result = {}
    for stage in STAGES:
        result[stage] = {}
        for name in REPRESENTATIONS:
            left_values = left["arrays"][f"{stage}__{name}"][left["selected"]]
            right_values = right["arrays"][f"{stage}__{name}"][right["selected"]]
            result[stage][name] = {}
            for position in ("V1", "V2"):
                selected = np.array([i for i, row in enumerate(left_rows) if row["position"] == position], dtype=int)
                result[stage][name][position] = _rsa_correlation(_rank_distances(left_values[selected]),
                                                                _rank_distances(right_values[selected]), len(selected))
    return result


def _prepare_rsa(groups, archive_dir):
    for group in groups:
        common = [(group["info"]["rows"][i]["key"], group["info"]["rows"][i]["position"]) for i in group["selected"]]
        signature = hashlib.sha256(json.dumps([RSA_VERSION, group["hash"], common]).encode()).hexdigest()
        def compute(group=group):
            print(f"RSA {group['info']['architecture']} / {group['info']['condition']} / run {group['info']['run']}", flush=True)
            return _rsa_group(group)
        group["rsa"] = _cached_scores(group["path"].with_suffix(".rsa.json"), signature, compute)
    pairs = []
    for left in groups:
        if left["info"]["architecture"] != "t1":
            continue
        for right in groups:
            if right["info"]["architecture"] != "t2" or _setting(left["info"]) != _setting(right["info"]):
                continue
            if any(left["info"][key] != right["info"][key] for key in ("condition", "run")):
                continue
            common = [(left["info"]["rows"][i]["key"], left["info"]["rows"][i]["position"]) for i in left["selected"]]
            signature = hashlib.sha256(json.dumps([RSA_VERSION, left["hash"], right["hash"], common]).encode()).hexdigest()
            identity = hashlib.sha256((left["path"].stem + right["path"].stem).encode()).hexdigest()[:20]
            scores = _cached_scores(Path(archive_dir) / (identity + ".cross_rsa.json"), signature, lambda: _rsa_cross_pair(left, right))
            pairs.append({"setting": _setting(left["info"]), "condition": left["info"]["condition"], "run": left["info"]["run"],
                          "label": f"{left['info']['trial']} ↔ {right['info']['trial']} / run {left['info']['run']}", "scores": scores})
    return pairs


def _rsa_average(items):
    stats = _aggregate([(label, item["rho"]) for label, item in items])
    return stats["mean"], [stats["runs"], stats["total"], stats["sd"],
                           "; ".join(f"{label}: {item['stimuli']} tokens, {item['pairs']} pairs" for label, item in items)]


def _rsa_heatmap(figure, means, hover, x, y, row=1, column=1):
    figure.add_trace(go.Heatmap(z=means, x=x, y=y, coloraxis="coloraxis", customdata=hover, hoverongaps=False,
                               hovertemplate=("%{y}<br>%{x}<br>Mean rho: %{z:.3f}<br>Estimable runs: %{customdata[0]} / %{customdata[1]}"
                                              "<br>SD: %{customdata[2]}<br>%{customdata[3]}<extra></extra>")), row=row, col=column)
    figure.update_yaxes(autorange="reversed", tickfont=dict(size=10), row=row, col=column)
    figure.update_xaxes(tickangle=-35, tickfont=dict(size=10), row=row, col=column)


def _rsa_figure_html(figure, title, div_id, height):
    figure.update_layout(title=dict(text=title, x=.5, xanchor="center", y=.985, yanchor="top"), height=height,
                         margin=dict(t=130, b=150, l=260, r=110), template="plotly_white",
                         coloraxis=dict(cmin=-1, cmax=1, colorscale="RdBu", reversescale=True, colorbar=dict(title="Spearman rho")))
    return figure.to_html(full_html=False, include_plotlyjs=False, div_id=div_id, config={"responsive": True, "displaylogo": False})


def _rsa_summary_plots(groups, pairs, prefix):
    columns = [("t1", "initial"), ("t1", "final"), ("t2", "initial"), ("t2", "final")]
    names = {"raw_input": "Raw input", **REPRESENTATIONS}
    plots = []
    for condition in CONDITION_COLORS:
        selected = [group for group in groups if group["info"]["condition"] == condition]
        if not selected:
            continue
        titles = [f"{architecture.upper()} · {STAGES[stage]}" for architecture, stage in columns]
        figure = make_subplots(rows=2, cols=2, subplot_titles=titles, horizontal_spacing=.28, vertical_spacing=.28)
        for panel, (architecture, stage) in enumerate(columns):
            matched = [group for group in selected if group["info"]["architecture"] == architecture]
            means, hover = [], []
            for name in names:
                cells = [_rsa_average([(f"{group['info']['trial']} / run {group['info']['run']}", group["rsa"][stage]["references"][name][reference])
                                        for group in matched]) for reference in RSA_REFERENCES]
                means.append([item[0] for item in cells]); hover.append([item[1] for item in cells])
            _rsa_heatmap(figure, means, hover, list(RSA_REFERENCES.values()), list(names.values()), panel // 2 + 1, panel % 2 + 1)
        plots.append(_rsa_figure_html(figure, f"{condition}: token-level neural-to-reference RSA", prefix + condition + "-reference", 1300))
        figure = make_subplots(rows=1, cols=1)
        matched = [pair for pair in pairs if pair["condition"] == condition]
        comparisons = [(position, stage) for position in ("V1", "V2") for stage in STAGES]
        means, hover = [], []
        for name in REPRESENTATIONS:
            cells = [_rsa_average([(pair["label"], pair["scores"][stage][name][position]) for pair in matched]) for position, stage in comparisons]
            means.append([item[0] for item in cells]); hover.append([item[1] for item in cells])
        _rsa_heatmap(figure, means, hover, [f"{position} · {STAGES[stage]}" for position, stage in comparisons], list(REPRESENTATIONS.values()))
        plots.append(_rsa_figure_html(figure, f"{condition}: corresponding T1–T2 token RDMs", prefix + condition + "-cross", 720))
        for position in ("V1", "V2"):
            vowels = sorted({vowel for group in selected for vowel in group["rsa"]["final"]["within"]["raw_input"][position]})
            figure = make_subplots(rows=2, cols=2, subplot_titles=titles, horizontal_spacing=.28, vertical_spacing=.25)
            for panel, (architecture, stage) in enumerate(columns):
                matched = [group for group in selected if group["info"]["architecture"] == architecture]
                means, hover = [], []
                for name in names:
                    cells = [_rsa_average([(f"{group['info']['trial']} / run {group['info']['run']}",
                                            group["rsa"][stage]["within"][name][position].get(vowel, {"rho": None, "stimuli": 0, "pairs": 0}))
                                           for group in matched]) for vowel in vowels]
                    means.append([item[0] for item in cells]); hover.append([item[1] for item in cells])
                _rsa_heatmap(figure, means, hover, [f"/{vowel}/" for vowel in vowels], list(names.values()), panel // 2 + 1, panel % 2 + 1)
            plots.append(_rsa_figure_html(figure, f"{condition} · {position}: acoustic RSA within underlying vowel identity",
                                          prefix + condition + position + "-within", 1250))
    return "".join(f"<section>{plot}</section>" for plot in plots)


def _rsa_section(groups, pairs, prefix):
    names = {"raw_input": "Raw acoustic input", **REPRESENTATIONS}
    display = [{"label": f"{group['info']['architecture'].upper()} · {group['info']['trial']} · {group['info']['condition']} · run {group['info']['run']}",
                "tokens": len(group["selected"]), "stages": {stage: group["rsa"][stage]["categories"] for stage in STAGES}}
               for group in groups]
    payload = json.dumps(display, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    viewer = r'''<h2>Category-averaged token distances</h2>
<p>Select a model/run and stage. Each representation has a backness and height matrix, grouped by vowel position × feature value.
Cells average individual token-pair Euclidean distances. Diagonal cells compare different tokens within the same category; self-pairs are excluded.
Hover over a cell for its distance and distinct-pair count. Each representation has its own distance scale, shared by its two feature displays;
raw distances should not be compared directly across representations with different dimensions/scales.</p>
<label>Model / trial / condition / run <select id="rdm-group"></select></label>
<label>Stage <select id="rdm-stage"><option value="initial">Before training</option><option value="final">Final model</option></select></label>
<p id="rdm-count"></p><div id="rdm-cards" class="rsa-cards"></div>
<script>(()=>{
 const groups=__DATA__,names=__NAMES__;
 const byId=id=>document.getElementById(id);
 groups.forEach((group,index)=>{const option=document.createElement('option');option.value=index;option.textContent=group.label;byId('rdm-group').append(option)});
 function abbreviated(label){return label.replace(' · ','').replace('front','F').replace('back','B').replace('high','H').replace('mid','M').replace('low','L')}
 function render(){
  const group=groups[Number(byId('rdm-group').value)],stage=byId('rdm-stage').value,root=byId('rdm-cards');
  root.replaceChildren();
  byId('rdm-count').textContent=`${group.tokens} included vowel tokens (${group.tokens/2} words); F front, B back, H high, M mid, L low.`;
  Object.entries(names).forEach(([name,title])=>{
   const data=group.stages[stage][name],section=document.createElement('section');section.className='rsa-card'+(name==='raw_input'?' rsa-raw':'');
   const heading=document.createElement('h3');heading.textContent=title;section.append(heading);
   const values=Object.values(data).flatMap(item=>item.means.flat()).filter(value=>value!==null);
   const maximum=values.length?Math.max(...values):0;
   const pair=document.createElement('div');pair.className='rsa-matrices';
   for(const feature of ['backness','height']){
    const item=data[feature],block=document.createElement('div'),caption=document.createElement('div');caption.textContent=feature==='backness'?'Backness':'Height';block.append(caption);
    const table=document.createElement('table');table.className='rsa-category';table.setAttribute('aria-label',title+' '+feature+' category-averaged distances');
    const header=document.createElement('tr');header.append(document.createElement('th'));
    for(const label of item.labels){const cell=document.createElement('th');cell.textContent=abbreviated(label);cell.title=label;header.append(cell)}table.append(header);
    item.labels.forEach((label,row)=>{
     const line=document.createElement('tr'),header=document.createElement('th');header.textContent=abbreviated(label);header.title=label;line.append(header);
     item.labels.forEach((other,column)=>{
      const cell=document.createElement('td'),value=item.means[row][column],count=item.pairs[row][column];
      const text=`${label} versus ${other}: ${value===null?'not estimable':value.toPrecision(5)}; ${count} distinct token pairs`;
      cell.title=text;cell.setAttribute('aria-label',text);
      if(value===null){cell.textContent='—';cell.style.backgroundColor='#eee'}
      else cell.style.backgroundColor=`rgba(50,136,189,${.08+.85*(maximum?value/maximum:0)})`;
      line.append(cell);
     });table.append(line);
    });block.append(table);pair.append(block);
   }
   section.append(pair);const scale=document.createElement('div');scale.className='rsa-scale';scale.textContent=`Distance scale: 0–${maximum.toPrecision(4)}`;section.append(scale);root.append(section);
  });
 }
 ['rdm-group','rdm-stage'].forEach(id=>byId(id).addEventListener('change',render));render();
})();</script>'''
    for name in ("rdm-group", "rdm-stage", "rdm-count", "rdm-cards"):
        viewer = viewer.replace(name, prefix + name)
    viewer = viewer.replace("__DATA__", payload).replace("__NAMES__", json.dumps(names))
    intro = '''<h2>Token-level representational similarity</h2>
<p>No classifier is fitted for RSA. Token-level Euclidean RDMs are compared with Spearman correlation over their upper triangles.
Four feature references encode underlying V1/V2 backness/height (same = 0, different = 1); two acoustic references use source-vowel mean dB mel spectra.
All eligible word structures are pooled. V1 neural distances are compared only with V1 references, and likewise for V2.
Initial and final models remain separate. Correlations are calculated within each run and condition, then averaged arithmetically across runs.
Heatmap hover text reports estimable runs, sample SD, token counts, and pair counts. Constant RDMs and fewer than three tokens are not estimable.</p>
<p>Cross-model heatmaps compare only corresponding T1/T2 representations, initial↔initial and final↔final, separately for V1/V2.
Pairs match language, property, direction, condition, and run number, with identical source stimuli and common exclusions.
If multiple trials share a run number, all matching T1/T2 trial pairs are shown in the average; absent partners give blank cells.</p>
<p>Within-vowel acoustic RSA uses individual underlying identities such as /i/ or /u/, separately for V1/V2.
It correlates neural and acoustic differences among tokens of that same vowel, rather than between vowel identities.
Each vowel identity is displayed separately. Correspondence may reflect context or other shared acoustic variation; it does not establish causal use.
Pairwise distances are dependent, and no pairwise significance tests are reported. The raw-input acoustic reference correlates with itself at 1 when nonconstant.</p>'''
    plots = _rsa_summary_plots(groups, pairs, prefix)
    return intro + viewer + '<h2>Neural-to-reference, cross-model, and within-vowel RSA</h2>' + plots


def _abx_tokens(group):
    rows = [group["info"]["rows"][i] for i in group["selected"]]
    inventory = group["info"].get("vowel_features")
    if inventory is None:
        language = group["info"]["language"]
        if language not in languages:
            raise ValueError(f"ABX needs a stored vowel inventory or a registered language: {language}")
        inventory = languages[language].vowel
    labels = {feature: np.array(_rsa_labels(group, rows, feature)) for feature in ("backness", "height")}
    words = [row["ur"] for row in rows]
    phones = [row["vowel"] for row in rows]
    missing = set(phones) - set(inventory)
    if missing:
        raise ValueError(f"ABX cannot determine tenseness for vowels: {sorted(missing)}")
    _, word_codes = np.unique(words, return_inverse=True)
    _, phone_codes = np.unique(phones, return_inverse=True)
    return {**labels, "tense": np.array([inventory[vowel][2] for vowel in phones]),
            "structure": np.array([group["info"]["inputs"][row["test_index"]]["structure"] for row in rows]),
            "position": np.array([row["position"] for row in rows]), "words": word_codes, "phones": phone_codes,
            "inventory": inventory}


def _abx_plan(tokens, source, target, feature, variant):
    other = "height" if feature == "backness" else "backness"
    reference = np.flatnonzero(tokens["position"] == source)
    test = np.flatnonzero(tokens["position"] == target)
    controls = sorted({(tokens["structure"][i], tokens["tense"][i], tokens[other][i]) for i in reference})
    categories = sorted(set(tokens[feature].tolist()))
    groups = []
    for structure, tense, reference_other in controls:
        reference_mask = ((tokens["position"] == source) & (tokens["structure"] == structure)
                          & (tokens["tense"] == tense) & (tokens[other] == reference_other))
        test_mask = (tokens["position"] == target) & (tokens["structure"] == structure) & (tokens["tense"] == tense)
        for test_other in sorted(set(tokens[other][test_mask].tolist())):
            if (variant == "same") != (test_other == reference_other):
                continue
            for first, second in combinations(categories, 2):
                directions = []
                for positive, negative in ((first, second), (second, first)):
                    directions.append({
                        "category": positive,
                        "a": np.flatnonzero(reference_mask & (tokens[feature] == positive)),
                        "b": np.flatnonzero(reference_mask & (tokens[feature] == negative)),
                        "x": np.flatnonzero(test_mask & (tokens[other] == test_other) & (tokens[feature] == positive)),
                    })
                groups.append({"structure": str(structure), "tense": str(tense), "other_feature": other,
                               "reference_other": str(reference_other), "test_other": str(test_other),
                               "categories": [str(first), str(second)], "directions": directions})
    return {"reference": reference, "test": test, "groups": groups, "variant": variant}


def _abx_direction(distances, direction, plan, tokens, reference_lookup, test_lookup):
    total, correct = 0, 0.0
    used, anchors = set(), set()
    for x in direction["x"]:
        a = direction["a"][tokens["words"][direction["a"]] != tokens["words"][x]]
        b = direction["b"][tokens["words"][direction["b"]] != tokens["words"][x]]
        same_phone = tokens["phones"][a] == tokens["phones"][x]
        a = a[same_phone if plan["variant"] == "same" else ~same_phone]
        if not len(a) or not len(b):
            continue
        column = distances[:, test_lookup[x]]
        a_distances = column[reference_lookup[a]]
        b_distances = np.sort(column[reference_lookup[b]])
        left = np.searchsorted(b_distances, a_distances, side="left")
        right = np.searchsorted(b_distances, a_distances, side="right")
        correct += float(np.sum(len(b) - right + .5 * (right - left)))
        total += len(a) * len(b)
        used.update(a.tolist()); used.update(b.tolist()); used.add(int(x)); anchors.add(int(x))
    return {"category": str(direction["category"]), "score": correct / total if total else None,
            "triplets": total, "anchors": len(anchors), "tokens": len(used)}, used, anchors


def _abx_stat(distances, plan, tokens):
    reference_lookup = np.full(len(tokens["words"]), -1, dtype=int)
    test_lookup = np.full(len(tokens["words"]), -1, dtype=int)
    reference_lookup[plan["reference"]] = np.arange(len(plan["reference"]))
    test_lookup[plan["test"]] = np.arange(len(plan["test"]))
    groups, eligible, used, anchors, total = [], [], set(), set(), 0
    for group in plan["groups"]:
        directions = [_abx_direction(distances, direction, plan, tokens, reference_lookup, test_lookup)
                      for direction in group["directions"]]
        valid = all(item[0]["score"] is not None for item in directions)
        score = float(np.mean([item[0]["score"] for item in directions])) if valid else None
        groups.append({key: value for key, value in group.items() if key != "directions"}
                      | {"score": score, "directions": [item[0] for item in directions]})
        if valid:
            eligible.append(score)
            for stats, tokens_used, x_used in directions:
                total += stats["triplets"]; used.update(tokens_used); anchors.update(x_used)
    return {"score": float(np.mean(eligible)) if eligible else None, "groups": len(eligible),
            "candidate_groups": len(groups), "triplets": total, "tokens": len(used), "anchors": len(anchors),
            "control_groups": groups}


def _abx_values(values, tokens):
    scores = {}
    for direction in ABX_DIRECTIONS:
        source, _, target = direction.split("_")
        reference = np.flatnonzero(tokens["position"] == source)
        test = np.flatnonzero(tokens["position"] == target)
        distances = cdist(values[reference], values[test])
        for feature in ("backness", "height"):
            for variant in ("same", "different"):
                plan = _abx_plan(tokens, source, target, feature, variant)
                scores[f"{direction}_{feature}_{variant}"] = _abx_stat(distances, plan, tokens)
    return scores


def _prepare_abx(groups, raw_runs, archive_dir):
    buckets = {}
    for group in groups:
        tokens = _abx_tokens(group)
        group["abx_tokens"] = tokens
        rows = [(group["info"]["rows"][i]["key"], group["info"]["rows"][i]["position"]) for i in group["selected"]]
        signature = hashlib.sha256(json.dumps([ABX_VERSION, group["hash"], rows, tokens["inventory"]], sort_keys=True).encode()).hexdigest()
        def compute(group=group, tokens=tokens):
            print(f"ABX {group['info']['architecture']} / {group['info']['condition']} / run {group['info']['run']}", flush=True)
            return {stage: {name: _abx_values(group["arrays"][f"{stage}__{name}"][group["selected"]], tokens)
                            for name in REPRESENTATIONS} for stage in STAGES}
        group["abx_scores"] = _cached_scores(group["path"].with_suffix(".abx.json"), signature, compute)
        buckets.setdefault((*_setting(group["info"]), group["info"]["run"]), []).append(group)
    for raw in raw_runs:
        key = (*raw["setting"], raw["run"])
        matched = buckets[key]
        reference = matched[0]
        tokens = reference["abx_tokens"]
        for group in matched[1:]:
            for field in ("backness", "height", "tense", "structure", "position", "words", "phones"):
                if not np.array_equal(tokens[field], group["abx_tokens"][field]):
                    raise ValueError(f"ABX controls differ across matched model/condition runs: {key}")
        signature = hashlib.sha256(json.dumps([ABX_VERSION, reference["hash"], reference["selected"], tokens["inventory"]], sort_keys=True).encode()).hexdigest()
        identity = hashlib.sha256(json.dumps(key).encode()).hexdigest()[:20]
        raw["abx_scores"] = _cached_scores(Path(archive_dir) / (identity + ".raw_abx.json"), signature,
                                           lambda: _abx_values(reference["arrays"]["raw_input"][reference["selected"]], tokens))


def _abx_aggregate(items):
    stats = _aggregate([(label, item["score"]) for label, item in items])
    stats["details"] = "; ".join(f"{label}: {item['groups']}/{item['candidate_groups']} groups; "
                                 f"{item['triplets']} triplets; {item['tokens']} tokens; {item['anchors']} X tokens"
                                 for label, item in items)
    return stats


def _abx_figures(groups, raw_runs, feature, variant, prefix):
    columns = [("t1", "initial"), ("t1", "final"), ("t2", "initial"), ("t2", "final")]
    conditions = [condition for condition in CONDITION_COLORS if any(group["info"]["condition"] == condition for group in groups)]
    plots = []
    opacity = .55 if feature == "height" else 1.0
    for direction, label in ABX_DIRECTIONS.items():
        task = f"{direction}_{feature}_{variant}"
        figure = make_subplots(rows=9, cols=5, vertical_spacing=.035, horizontal_spacing=.035,
                               column_titles=["Raw acoustic input"] + [f"{architecture.upper()} · {STAGES[stage]}" for architecture, stage in columns],
                               row_titles=list(REPRESENTATIONS.values()))
        for annotation in figure.layout.annotations:
            if annotation.text in REPRESENTATIONS.values():
                annotation.update(textangle=0, xanchor="left", font=dict(size=10))
        raw_stats = _abx_aggregate([(f"run {item['run']}", item["abx_scores"][task]) for item in raw_runs])
        for row, name in enumerate(REPRESENTATIONS, 1):
            trace = _bar(raw_stats, "Shared input", "#707b88", opacity=opacity)
            trace.hovertemplate = trace.hovertemplate.replace("balanced accuracy", "ABX accuracy")
            figure.add_trace(trace, row=row, col=1)
            figure.update_yaxes(title_text="ABX accuracy", title_font=dict(size=9), row=row, col=1)
            for column, (architecture, stage) in enumerate(columns, 2):
                for condition in conditions:
                    matched = [group for group in groups if group["info"]["architecture"] == architecture
                               and group["info"]["condition"] == condition]
                    stats = _abx_aggregate([(f"{group['info']['trial']} / run {group['info']['run']}", group["abx_scores"][stage][name][task])
                                             for group in matched])
                    trace = _bar(stats, condition, CONDITION_COLORS[condition], row == 1 and column == 2, opacity)
                    trace.hovertemplate = trace.hovertemplate.replace("balanced accuracy", "ABX accuracy")
                    figure.add_trace(trace, row=row, col=column)
                figure.update_xaxes(categoryorder="array", categoryarray=conditions, tickfont=dict(size=9), row=row, col=column)
        figure.update_yaxes(range=[0, 1.12], tickvals=[0, .5, 1])
        figure.update_layout(title=dict(text=f"{label} · {feature} · {variant}-phoneme A/X", x=.5, xanchor="center", y=.985, yanchor="top"),
                             height=2350, barmode="group", template="plotly_white", margin=dict(t=200, b=70, l=70, r=235),
                             legend=dict(orientation="h", x=.5, xanchor="center", y=1.035, yanchor="bottom"))
        plots.append(figure.to_html(full_html=False, include_plotlyjs=False, div_id=f"{prefix}{task}",
                                    config={"responsive": True, "displaylogo": False}))
    coverage = []
    for item in raw_runs:
        for direction, label in ABX_DIRECTIONS.items():
            stats = item["abx_scores"][f"{direction}_{feature}_{variant}"]
            coverage.append(f"Run {item['run']} · {label}: {stats['groups']}/{stats['candidate_groups']} eligible control groups; "
                            f"{stats['triplets']} scored triplets, {stats['tokens']} tokens, {stats['anchors']} X tokens")
            for group in stats["control_groups"]:
                details = ", ".join(f"X {part['category']}: {part['triplets']} triplets" for part in group["directions"])
                coverage.append(f"  {group['structure']} / {group['tense']} / A-B {group['other_feature']}={group['reference_other']} / "
                                f"X {group['other_feature']}={group['test_other']}: "
                                f"{'eligible' if group['score'] is not None else 'unavailable: missing a category direction'}; {details}")
    return "".join(f"<section>{plot}</section>" for plot in plots) + '<details><summary>Triplet eligibility and exclusions</summary><pre>' + html.escape("\n".join(coverage) or "No eligible runs") + '</pre></details>'


def _abx_section(groups, raw_runs, prefix):
    sets = []
    for feature in ("backness", "height"):
        for variant in ("same", "different"):
            plots = _abx_figures(groups, raw_runs, feature, variant, prefix)
            hidden = "" if feature == "backness" and variant == "same" else " hidden"
            sets.append(f'<div data-abx-feature="{feature}" data-abx-variant="{variant}"{hidden}>{plots}</div>')
    template = r'''<h2>Controlled feature ABX</h2>
<p>A and B are reference-position tokens; X is a test-position token. A/X share the tested underlying feature; B differs.
All three tokens have matching VCV/VCVC/CVCV structure and tenseness, and come from three different underlying word types.
A/B also match on the non-tested feature. Same-phoneme trials require A/X identity equality.
Different-phoneme trials require different A/X identities: X differs in height for a backness task, or backness for a height task.
Consonants and the other vowel in the word may vary.</p>
<p>No model or classifier is fitted. All eligible ordered triplets are scored with Euclidean distance: 1 if d(A,X)&lt;d(B,X), 0 if greater, and 0.5 for exact ties.
Within each control group, triplets are averaged separately for the two feature-category directions, then those directions are weighted equally.
Both directions must be available. Eligible control groups are averaged equally, followed by mean ±1 sample SD across runs.
Missing groups are reported and excluded, not assigned zero. Controls and common stimulus exclusions are identical across representations/stages.
Eligibility counts are shared across matching conditions/models; the raw-input baseline is counted once per matched run.</p>
<div id="abx-root">
<label>Feature <select id="abx-feature"><option value="backness">Backness</option><option value="height">Height</option></select></label>
<label>A/X phoneme relation <select id="abx-variant"><option value="same">Same phoneme</option><option value="different">Different phonemes</option></select></label>
__SETS__</div>
<script>(()=>{
 const root=document.getElementById('abx-root'),feature=document.getElementById('abx-feature'),variant=document.getElementById('abx-variant');
 function render(){root.querySelectorAll('[data-abx-feature]').forEach(panel=>{
  panel.hidden=panel.dataset.abxFeature!==feature.value||panel.dataset.abxVariant!==variant.value;
 });window.dispatchEvent(new Event('resize'))}
 feature.addEventListener('change',render);variant.addEventListener('change',render);
})();</script>'''
    for name in ("abx-root", "abx-feature", "abx-variant"):
        template = template.replace(f'"{name}"', f'"{prefix}{name}"').replace(f"'{name}'", f"'{prefix}{name}'")
    return template.replace("__SETS__", "".join(sets))


def write_report(archive_dir, report_file):
    """Build setting-separated classification, RSA, and ABX plots."""
    groups = []
    for path in sorted(Path(archive_dir).glob("*.npz")):
        with np.load(path, allow_pickle=False) as saved:
            info = json.loads(str(saved["metadata"].item()))
            if info.get("schema") != SCHEMA:
                continue
            arrays = {name: saved[name].copy() for name in saved.files if name != "metadata"}
        groups.append({"info": info, "arrays": arrays, "path": path, "hash": hashlib.sha256(path.read_bytes()).hexdigest()})
    raw_runs = _prepare_scores(groups, archive_dir)
    rsa_pairs = _prepare_rsa(groups, archive_dir)
    _prepare_abx(groups, raw_runs, archive_dir)
    settings = sorted({_setting(group["info"]) for group in groups})
    options, sections = [], []
    for index, setting in enumerate(settings):
        language, property_name, direction = setting
        label = f"{language} · property: {property_name or 'none'} · {direction}"
        options.append(f'<option value="setting-{index}">{html.escape(label)}</option>')
        selected = [group for group in groups if _setting(group["info"]) == setting]
        raw = [item for item in raw_runs if item["setting"] == setting]
        plots = _setting_plots(selected, raw, f"setting-{index}-vowel-")
        timelines = _timeline_plots(selected, raw, f"setting-{index}-timeline-")
        pairs = [pair for pair in rsa_pairs if pair["setting"] == setting]
        rsa = _rsa_section(selected, pairs, f"setting-{index}-rsa-")
        abx = _abx_section(selected, raw, f"setting-{index}-abx-")
        rows, excluded = [], []
        for group in selected:
            info = group["info"]
            values = [info[key] for key in ("architecture", "trial", "condition", "run", "epoch")]
            values += [info["test_items"], group["matched_words"], len(group["excluded_keys"]), info["split"]["split_id"]]
            rows.append("<tr>" + "".join(f"<td>{html.escape(str(value))}</td>" for value in values) + "</tr>")
            for item in info["skipped"]:
                excluded.append(f"{info['architecture']} / {info['trial']} / {info['condition']} / run {info['run']}: "
                                f"item {item['dataset_index']} {item['ur']} — {item['reason']} ({', '.join(item['stages'])})")
            own = {item["key"] for item in info["skipped"]}
            for key in group["excluded_keys"]:
                if key not in own:
                    excluded.append(f"{info['architecture']} / {info['trial']} / {info['condition']} / run {info['run']}: "
                                    f"{key} — excluded from a matching model/condition/stage")
        table = """<h2>Included runs</h2><div class="table"><table><thead><tr>
<th>Model</th><th>Trial</th><th>Condition</th><th>Run</th><th>Final epoch</th><th>Test words</th>
<th>Common included words</th><th>Excluded words</th><th>Classifier split ID</th></tr></thead><tbody>""" + "".join(rows) + "</tbody></table></div>"
        sections.append(f'<article id="setting-{index}"{ " hidden" if index else ""}>'
                        f'<div data-analysis="vowels">{plots}</div>'
                        f'<div data-analysis="timeline" hidden>{timelines}</div>'
                        f'<div data-analysis="rsa" hidden>{rsa}</div>'
                        f'<div data-analysis="abx" hidden>{abx}</div>{table}'
                        '<details><summary>Excluded words</summary><pre>'
                        + html.escape("\n".join(excluded) or "None") + "</pre></details></article>")
    document = '''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Vowel classification and representational similarity</title>
<style>body{font:15px system-ui;margin:28px;color:#202630;background:#f7f8fa}section{background:white;margin:24px 0}
p{max-width:1100px;line-height:1.6}table{border-collapse:collapse}td,th{padding:8px;border:1px solid #ccd2da;text-align:left}
pre{white-space:pre-wrap}.table{overflow-x:auto}
.rsa-cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(290px,1fr));gap:20px;margin:20px 0}
.rsa-card{margin:0;padding:10px}.rsa-card h3{font-size:14px;margin:0 0 10px}.rsa-raw{grid-column:1/-1}
.rsa-matrices{display:grid;grid-template-columns:1fr 1fr;gap:12px}.rsa-raw .rsa-matrices{max-width:440px}
table.rsa-category{width:100%;table-layout:fixed;margin-top:6px}table.rsa-category th,table.rsa-category td{border:0;padding:2px;text-align:center;font-size:10px;height:20px}
.rsa-scale{font-size:11px;margin-top:6px}.rsa-category{border-collapse:separate;border-spacing:2px}
@media(max-width:400px){.rsa-cards{grid-template-columns:minmax(0,1fr)}}[hidden]{display:none!important}select{padding:6px}</style>
<h1>Vowel representations: raw input, before training, and final models</h1>
<label>Analysis setting <select id="analysis-setting">__OPTIONS__</select></label>
<label>Analysis <select id="analysis-type"><option value="vowels">Vowel-interval analysis</option>
<option value="timeline">Word-timeline analysis</option><option value="rsa">Representational similarity</option><option value="abx">Controlled feature ABX</option></select></label>
<p>Eight figures use V1 or V2 vowel vectors to predict underlying V1 or V2 backness and height.
Same-vowel tasks measure segmental information; cross-vowel tasks measure contextual information accessible to the classifier. Each figure repeats the raw-input baseline on all
nine representation rows, followed by T1 before training, T1 final, T2 before training, and T2 final.
The raw-input baseline is computed once per matched run and shared across architectures and conditions.
Model panels have separate condition bars. Bars show mean balanced accuracy across runs, with ±1 sample SD when at least two scores are available.
Harmony is red and appears on the left; disharmony is blue and appears on the right. Height plots use 55% opacity; backness plots use full opacity.
Unavailable scores have no bar; hover for contributing run scores and counts.</p>
<p>Each run/condition/stage/representation/task has its own five-fold word-type cross-validation. A word receives one held-out prediction;
balanced accuracy is calculated from all held-out predictions, rather than averaging fold scores or classifier weights.
Repeated underlying words share a fold. Standardization is fitted only on each training fold. The classifier is L2 logistic regression
(C=1, balanced class weights). Identical word folds are used for raw, initial, and final comparisons.</p>
<p>Both saved models (epoch −1 and the requested final epoch) run without text or audio teacher forcing.
Encoder forward/backward hidden outputs are separated at both layers; decoder and synthesizer vectors are hidden outputs, not cell states.
Raw dB mel spectra and encoder vectors use source TextGrid vowel intervals; synthesizer vectors use target intervals.
For vowel-interval analysis, acoustic-timeline vectors are averaged over reference vowel intervals after excluding padding. Decoder vectors use the reference target vowel positions for each word's structure.
Reference intervals/positions are used even in untrained models, whose activity need not align to the expected vowels.</p>
<p>Inputs and word folds must match across corresponding conditions/models within each language/property/direction/run.
Words with segmentation errors or invalid vectors are excluded from all matching comparisons. If a matching run is added later,
common exclusions and affected scores are recomputed. Only the selected setting is averaged. Different runs may contain different sampled test words.</p>
<p>Word-timeline analysis fits separate classifiers at each timestep, separately within each word structure.
Each structure has a backness figure and a height figure. Acoustic sequences exclude padding, then each vector dimension is linearly
interpolated to 21 positions covering 0–100% of the recording. Source acoustic rows use input timing; synthesis rows use target timing.
Normalized positions do not guarantee phoneme boundaries align across words. Decoder rows retain reference phoneme positions, excluding SOS/EOS/PAD.
Four model curves show V1/V2 targets × harmony/disharmony, with solid V1 and dashed V2 lines. The raw input has two shared gray V1/V2 curves.
Shading shows ±1 sample SD across runs where at least two scores are available. The same word-fold assignments are restricted to each structure;
folds are not mixed across model stages or representations. Blank points indicate insufficient samples, classes, or valid fits.</p>
<script>__PLOTLY__</script>__SECTIONS__
<script>function selectAnalysis(){
 const setting=document.getElementById('analysis-setting').value,type=document.getElementById('analysis-type').value;
 document.querySelectorAll('article[id^="setting-"]').forEach(section=>{section.hidden=section.id!==setting});
 document.querySelectorAll('[data-analysis]').forEach(section=>{section.hidden=section.dataset.analysis!==type});
 window.dispatchEvent(new Event('resize'));
}
['analysis-setting','analysis-type'].forEach(id=>document.getElementById(id).addEventListener('change',selectAnalysis));
</script></html>'''
    if not groups:
        sections.append("<p>No results for this analysis version. Run interpretability with both final and epoch −1 model files available.</p>")
    document = document.replace("__OPTIONS__", "".join(options)).replace("__PLOTLY__", get_plotlyjs()).replace("__SECTIONS__", "".join(sections))
    Path(report_file).parent.mkdir(parents=True, exist_ok=True)
    Path(report_file).write_text(document, encoding="utf-8")


def rebuild_report(report_file=None):
    """Rebuild plots from cached initial/final vectors and classification scores."""
    report_file = Path(hp.interpretability_report if report_file is None else report_file).resolve()
    write_report(report_file.parent / (report_file.stem + "_vowels_data"), report_file)
    return str(report_file)
