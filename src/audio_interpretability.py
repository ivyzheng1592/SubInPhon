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
STAGES = {"initial": "Before training", "final": "After training"}


RSA_VERSION = "token_rsa_output_cross_v2"
RSA_REFERENCES = {
    "V1_backness": "V1 backness", "V1_height": "V1 height",
    "V2_backness": "V2 backness", "V2_height": "V2 height",
    "V1_acoustic": "V1 input acoustics", "V1_output": "V1 generated output acoustics",
    "V2_acoustic": "V2 input acoustics", "V2_output": "V2 generated output acoustics",
}
RDM_COLORSCALE = [[0, "#f7f7f7"], [.5, "#f4a582"], [1, "#67001f"]]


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
    vectors = {name: [] for name in (*REPRESENTATIONS, "raw_input", "generated_output")}
    rows, skipped, dimensions, timelines = [], {}, {}, {}
    text_steps = max(len(recorder.dataset.annotations.iloc[index].sr_string) for index in indices)
    handles = _capture_hooks(model, captures)
    offset = 0
    try:
        with torch.no_grad():
            for batch, count in loader:
                for values in captures.values():
                    values.clear()
                predictions = model(batch, 0.0, 0.0)
                generated = predictions[2].detach().cpu()[:, 0].transpose(1, 2)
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
                            values["generated_output"] = _pool_interval(generated[item], target_intervals[vowel_index], target_mask[item])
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
    dimensions["generated_output"] = recorder.dataset.n_mels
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
    """Extract initial/final neural and generated-acoustic vectors and update the report."""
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
        "generated_acoustics": "postnet output averaged over reference target vowel intervals",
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
        arrays[f"{stage}__generated_output"] = stages[stage]["generated_output"][selected]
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


def _stage_tabs(contents, prefix):
    buttons = ''.join(f'<button type="button" role="tab" aria-selected="{str(stage == "initial").lower()}" aria-controls="{prefix}{stage}" data-stage="{stage}">{label}</button>'
                      for stage, label in STAGES.items())
    panels = ''.join(f'<div role="tabpanel" id="{prefix}{stage}" data-stage-panel="{stage}"{ " hidden" if stage != "initial" else ""}>{contents[stage]}</div>' for stage in STAGES)
    return (f'<div id="{prefix}tabs" class="stage-tabs"><div role="tablist" aria-label="Training stage">{buttons}</div>{panels}</div>'
            + '<script>(()=>{const root=document.getElementById(' + json.dumps(prefix + 'tabs') + """);
root.querySelectorAll('[data-stage]').forEach(button=>button.addEventListener('click',()=>{
 root.querySelectorAll('[data-stage]').forEach(tab=>tab.setAttribute('aria-selected',String(tab===button)));
 root.querySelectorAll('[data-stage-panel]').forEach(panel=>{panel.hidden=panel.dataset.stagePanel!==button.dataset.stage});
 window.dispatchEvent(new Event('resize'));
}));})();</script>""")


def _plot_html(figure, title, div_id, height=670, left=65, right=40):
    figure.update_layout(title=dict(text=title, x=.5, xanchor="center", y=.985, yanchor="top"),
                         height=height, template="plotly_white", margin=dict(t=145, b=150, l=left, r=right),
                         legend=dict(orientation="h", x=.5, xanchor="center", y=1 + 55 / (height - 295), yanchor="bottom"))
    return '<section>' + figure.to_html(full_html=False, include_plotlyjs=False, div_id=div_id,
                                       config={"responsive": True, "displaylogo": False}) + '</section>'


def _representation_trace(stats, label, color, dash, legend, metric):
    return go.Scatter(x=list(REPRESENTATIONS.values()), y=[item['mean'] for item in stats],
                      mode="lines+markers", name=label, legendgroup=label, showlegend=legend,
                      line=dict(color=color, dash=dash), connectgaps=False,
                      error_y=dict(type="data", array=[item['sd'] for item in stats], visible=True),
                      customdata=[[item['runs'], item['total'], html.escape(item['details'])] for item in stats],
                      hovertemplate=("%{x}<br>Mean " + metric + ": %{y:.3f}<br>Scored runs: %{customdata[0]} / %{customdata[1]}"
                                     "<br>%{customdata[2]}<extra>%{fullData.name}</extra>"))


def _representation_figure(groups, raw_runs, stage, tasks, title, div_id, abx=False):
    figure = make_subplots(rows=1, cols=2, subplot_titles=["Backness", "Height"], horizontal_spacing=.1)
    metric = "ABX accuracy" if abx else "balanced accuracy"
    for column, task in enumerate(tasks, 1):
        raw_items = [(f"run {item['run']}", item['abx_scores'][task] if abx else item['scores'][task]) for item in raw_runs]
        raw = _abx_aggregate(raw_items) if abx else _aggregate([(label, item['score']) for label, item in raw_items])
        figure.add_trace(_representation_trace([raw] * len(REPRESENTATIONS), 'Raw acoustic input', '#707b88', 'dot', column == 1, metric), row=1, col=column)
        for architecture, dash in (("t1", "solid"), ("t2", "dash")):
            for condition, color in CONDITION_COLORS.items():
                matched = [group for group in groups if group['info']['architecture'] == architecture and group['info']['condition'] == condition]
                if not matched:
                    continue
                stats = []
                for name in REPRESENTATIONS:
                    items = [(f"{group['info']['trial']} / run {group['info']['run']}",
                              group['abx_scores' if abx else 'scores'][stage][name][task]) for group in matched]
                    stats.append(_abx_aggregate(items) if abx else _aggregate([(label, item['score']) for label, item in items]))
                figure.add_trace(_representation_trace(stats, f"{condition} · {architecture.upper()}", color, dash, column == 1, metric), row=1, col=column)
    figure.update_yaxes(range=[0, 1.05], title_text=metric.capitalize())
    figure.update_xaxes(tickangle=-45, tickfont=dict(size=10), categoryorder="array", categoryarray=list(REPRESENTATIONS.values()))
    return _plot_html(figure, title, div_id)


def _setting_plots(groups, raw_runs, prefix):
    plots = []
    for source in ('V1', 'V2'):
        for target in ('V1', 'V2'):
            contents = {stage: _representation_figure(
                groups, raw_runs, stage, [f"{source}_to_{target}_{feature}" for feature in ('backness', 'height')],
                f"{source} vowel interval → underlying {target} · {STAGES[stage]}", f"{prefix}{stage}-{source}-{target}") for stage in STAGES}
            plots.append(_stage_tabs(contents, f'{prefix}{source}-{target}-'))
    return ''.join(plots)


def _rgba(color, alpha):
    return f"rgba({int(color[1:3], 16)},{int(color[3:5], 16)},{int(color[5:7], 16)},{alpha})"


def _curve_traces(items, task, x, label, color, dash, legend):
    stats = [_aggregate([(run, panel["tasks"][task][step]["score"] if panel else None)
                         for run, panel in items]) for step in range(len(x))]
    means = [item["mean"] for item in stats]
    lower = [item["mean"] - item["sd"] if item["sd"] is not None else None for item in stats]
    upper = [item["mean"] + item["sd"] if item["sd"] is not None else None for item in stats]
    common = dict(x=x, legendgroup=label, showlegend=False, mode="lines", connectgaps=False)
    return [
        go.Scatter(**common, y=lower, line=dict(width=0), hoverinfo="skip"),
        go.Scatter(**common, y=upper, line=dict(width=0), fill="tonexty",
                   fillcolor=_rgba(color, .12), hoverinfo="skip"),
        go.Scatter(x=x, y=means, mode="lines", name=label, legendgroup=label, showlegend=legend,
                   line=dict(color=color, dash=dash, width=2), connectgaps=False,
                   customdata=[[item["runs"], item["total"], item["sd"], html.escape(item["details"]),
                                "; ".join(f"{run}: {panel['tasks'][task][step]['evaluated']}/{panel['tasks'][task][step]['available']} words"
                                          for run, panel in items if panel)] for step, item in enumerate(stats)],
                   hovertemplate=("Position: %{x}<br>Mean balanced accuracy: %{y:.3f}<br>SD: %{customdata[2]}"
                                  "<br>Scored runs: %{customdata[0]} / %{customdata[1]}<br>%{customdata[3]}"
                                  "<br>%{customdata[4]}<extra>%{fullData.name}</extra>")),
    ]


def _timeline_plots(groups, raw_runs, prefix):
    present = {word['structure'] for group in groups for word in group['info']['inputs']}
    structures = [structure for structure in ('VCV', 'VCVC', 'CVCV') if structure in present]
    structures += sorted(present - set(structures))
    plots = []
    for structure in structures:
        contents = {}
        for stage in STAGES:
            figure = make_subplots(rows=9, cols=6, vertical_spacing=.035, horizontal_spacing=.04,
                                   column_titles=[f"{feature} · {name}" for feature in ('Backness', 'Height') for name in ('Raw input', 'V1', 'V2')],
                                   row_titles=list(REPRESENTATIONS.values()))
            for annotation in figure.layout.annotations:
                if annotation.text in REPRESENTATIONS.values():
                    annotation.update(textangle=0, x=-.02, xanchor='right', font=dict(size=10))
            for row, name in enumerate(REPRESENTATIONS, 1):
                for feature_index, feature in enumerate(('backness', 'height')):
                    base = feature_index * 3
                    items = [(f"run {item['run']}", item['timeline_scores'].get(structure, {}).get('raw_input')) for item in raw_runs]
                    for vowel, dash in (('V1', 'solid'), ('V2', 'dash')):
                        for trace in _curve_traces(items, f"{vowel}_{feature}", np.linspace(0, 100, ACOUSTIC_STEPS).tolist(),
                                                   f"Raw input · {vowel}", '#707b88', dash, row == 1 and feature_index == 0):
                            figure.add_trace(trace, row=row, col=base + 1)
                    x = (100 * (np.arange(len(structure)) + .5) / len(structure)).tolist() if name.startswith('decoder') else np.linspace(0, 100, ACOUSTIC_STEPS).tolist()
                    for column, vowel in ((base + 2, 'V1'), (base + 3, 'V2')):
                        for architecture, dash in (('t1', 'solid'), ('t2', 'dash')):
                            for condition, color in CONDITION_COLORS.items():
                                matched = [group for group in groups if group['info']['architecture'] == architecture and group['info']['condition'] == condition]
                                if not matched:
                                    continue
                                items = [(f"{group['info']['trial']} / run {group['info']['run']}", group['timeline_scores'][stage].get(structure, {}).get(name)) for group in matched]
                                for trace in _curve_traces(items, f"{vowel}_{feature}", x, f"{condition} · {architecture.upper()}", color, dash, row == 1 and column == 2):
                                    figure.add_trace(trace, row=row, col=column)
            boundaries = np.linspace(0, 100, len(structure) + 1).tolist()
            figure.update_xaxes(range=[0, 100], tickvals=boundaries, ticktext=[f'{value:.0f}' for value in boundaries],
                                showgrid=True, gridcolor='#d0d0d0', gridwidth=1, tickfont=dict(size=8),
                                title_text='Word progress (%)', title_font=dict(size=9))
            figure.update_yaxes(range=[0, 1.05], tickvals=[0, .5, 1], tickfont=dict(size=8))
            for row in range(1, 10):
                figure.update_yaxes(title_text='Balanced accuracy', title_font=dict(size=9), row=row, col=1)
            contents[stage] = _plot_html(figure, f"{structure} · word-timeline logistic regression · {STAGES[stage]}", f'{prefix}{stage}-{structure}', 2350, left=220)
        plots.append(_stage_tabs(contents, f'{prefix}{structure}-'))
    return ''.join(plots)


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


def _category_distances(values, rows, labels, category_levels=None, metric="euclidean"):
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
        distances = cdist(values[start:stop], values, metric=metric)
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


def _rsa_values(group, stage, name):
    key = 'raw_input' if name == 'raw_input' else f'{stage}__{name}'
    return group['arrays'][key][group['selected']]


def _aligned_positions(rows, first, second):
    left = {row['key']: i for i, row in enumerate(rows) if row['position'] == first}
    right = {row['key']: i for i, row in enumerate(rows) if row['position'] == second}
    keys = sorted(left.keys() & right.keys())
    return np.array([left[key] for key in keys], dtype=int), np.array([right[key] for key in keys], dtype=int)


def _rsa_group(group, metric="euclidean"):
    rows = [group['info']['rows'][i] for i in group['selected']]
    labels = {feature: _rsa_labels(group, rows, feature) for feature in ('backness', 'height')}
    raw = _rsa_values(group, 'final', 'raw_input')
    levels = {feature: set(group['info']['split']['classes'][f'V1_{feature}']) | set(group['info']['split']['classes'][f'V2_{feature}']) for feature in labels}
    positions = {position: _aligned_positions(rows, position, position)[0] for position in ('V1','V2')}
    feature_codes = {feature: np.unique(values, return_inverse=True)[1] for feature, values in labels.items()}
    result = {}
    for stage in STAGES:
        output = _rsa_values(group, stage, 'generated_output')
        result[stage] = {'categories': {}, 'references': {}, 'within': {}, 'neural': {}}
        references = {}
        for source in positions:
            for target in positions:
                left, right = _aligned_positions(rows, source, target)
                references[(source, target)] = (left, {
                    'backness': _rank_distances(feature_codes['backness'][right,None], 'hamming'),
                    'height': _rank_distances(feature_codes['height'][right,None], 'hamming'),
                    'acoustic': _rank_distances(raw[right], metric),
                    'output': _rank_distances(output[right], metric),
                })
        neural_ranks = {position: {} for position in positions}
        for name in ('raw_input', 'generated_output', *REPRESENTATIONS):
            values = _rsa_values(group, stage, name)
            result[stage]['categories'][name] = _category_distances(values, rows, labels, levels, metric)
            scores, within = {}, {}
            for position, indices in positions.items():
                rank = _rank_distances(values[indices], metric)
                if name in REPRESENTATIONS:
                    neural_ranks[position][name] = rank
                for target in positions:
                    aligned, targets = references[(position,target)]
                    neural = rank if np.array_equal(aligned,indices) else _rank_distances(values[aligned],metric)
                    for feature, reference in targets.items():
                        scores[f'{position}_to_{target}_{feature}'] = _rsa_correlation(neural,reference,len(aligned))
                if name != 'generated_output':
                    within[position] = {}
                    for vowel in sorted({rows[i]['vowel'] for i in indices}):
                        subset = np.array([i for i in indices if rows[i]['vowel']==vowel],dtype=int)
                        within[position][vowel] = _rsa_correlation(_rank_distances(values[subset],metric),_rank_distances(raw[subset],metric),len(subset))
            result[stage]['references'][name] = scores
            if name != 'generated_output':
                result[stage]['within'][name] = within
        for position, ranks in neural_ranks.items():
            result[stage]['neural'][position] = {first: {second: _rsa_correlation(ranks[first],ranks[second],len(positions[position])) for second in REPRESENTATIONS} for first in REPRESENTATIONS}
    return result


def _rsa_cross_pair(left, right, metric="euclidean"):
    _check_inputs(left['info'],right['info'])
    rows = [left['info']['rows'][i] for i in left['selected']]
    other = [right['info']['rows'][i] for i in right['selected']]
    if [(r['key'],r['position']) for r in rows] != [(r['key'],r['position']) for r in other]:
        raise ValueError('Cross-model RSA requires identically ordered included vowel tokens')
    result = {}
    for stage in STAGES:
        result[stage] = {}
        for position in ('V1','V2'):
            indices = np.array([i for i,row in enumerate(rows) if row['position']==position],dtype=int)
            ranks = [{name: _rank_distances(_rsa_values(group,stage,name)[indices],metric) for name in REPRESENTATIONS} for group in (left,right)]
            result[stage][position] = {first: {second: _rsa_correlation(ranks[0][first],ranks[1][second],len(indices)) for second in REPRESENTATIONS} for first in REPRESENTATIONS}
    return result


def _generated_within_scores(group, metric):
    rows = [group['info']['rows'][i] for i in group['selected']]
    raw = _rsa_values(group, 'final', 'raw_input')
    subsets = {position: {vowel: np.array([i for i,row in enumerate(rows) if row['position']==position and row['vowel']==vowel],dtype=int)
               for vowel in sorted({row['vowel'] for row in rows if row['position']==position})} for position in ('V1','V2')}
    references = {position: {vowel: _rank_distances(raw[indices],metric) for vowel,indices in vowels.items()} for position,vowels in subsets.items()}
    return {stage: {position: {vowel: _rsa_correlation(
        _rank_distances(_rsa_values(group,stage,'generated_output')[indices],metric),references[position][vowel],len(indices))
        for vowel,indices in vowels.items()} for position,vowels in subsets.items()} for stage in STAGES}


def _prepare_rsa(groups, archive_dir, metric="euclidean"):
    version = RSA_VERSION if metric == "euclidean" else RSA_VERSION + "_cosine_v1"
    suffix = "" if metric == "euclidean" else ".cosine"
    for group in groups:
        common = [(group["info"]["rows"][i]["key"], group["info"]["rows"][i]["position"]) for i in group["selected"]]
        signature = hashlib.sha256(json.dumps([version, group["hash"], common]).encode()).hexdigest()
        def compute(group=group):
            print(f"RSA {metric} {group['info']['architecture']} / {group['info']['condition']} / run {group['info']['run']}", flush=True)
            return _rsa_group(group, metric)
        group["rsa"] = _cached_scores(group["path"].with_suffix(suffix + ".rsa.json"), signature, compute)
        within_signature = hashlib.sha256(json.dumps(['generated_within_v1', metric, group['hash'], common]).encode()).hexdigest()
        generated_within = _cached_scores(group['path'].with_suffix(suffix + '.within_output.json'), within_signature,
                                         lambda: _generated_within_scores(group,metric))
        for stage in STAGES:
            group['rsa'][stage]['within']['generated_output'] = generated_within[stage]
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
            signature = hashlib.sha256(json.dumps([version, left["hash"], right["hash"], common]).encode()).hexdigest()
            identity = hashlib.sha256((left["path"].stem + right["path"].stem).encode()).hexdigest()[:20]
            scores = _cached_scores(Path(archive_dir) / (identity + suffix + ".cross_rsa.json"), signature, lambda: _rsa_cross_pair(left, right, metric))
            pairs.append({"setting": _setting(left["info"]), "condition": left["info"]["condition"], "run": left["info"]["run"],
                          "label": f"{left['info']['trial']} ↔ {right['info']['trial']} / run {left['info']['run']}", "scores": scores})
    return pairs


def _cosine_groups(groups):
    copies, buckets = [], {}
    for group in groups:
        copy = dict(group)
        copy['selected'] = list(group['selected'])
        zero = set()
        for name in ('raw_input', *[f'{stage}__{name}' for stage in STAGES for name in (*REPRESENTATIONS, 'generated_output')]):
            values = group['arrays'][name][group['selected']]
            for index in np.flatnonzero(~np.any(values != 0, axis=1)):
                row = group['info']['rows'][group['selected'][index]]
                zero.add((row['key'], row['position']))
        copy['cosine_exclusions'] = {'direct': len(zero)}
        buckets.setdefault((*_setting(group['info']), group['info']['run']), []).append((copy, zero))
        copies.append(copy)
    for matched in buckets.values():
        excluded = set.union(*(zero for _, zero in matched))
        for copy, _ in matched:
            copy['selected'] = [i for i in copy['selected'] if (copy['info']['rows'][i]['key'], copy['info']['rows'][i]['position']) not in excluded]
            copy['cosine_exclusions']['shared'] = len(excluded)
    return copies


def _rsa_average(items):
    stats = _aggregate([(label, item["rho"]) for label, item in items])
    return stats["mean"], [stats["runs"], stats["total"], stats["sd"],
                           "; ".join(f"{label}: {item['stimuli']} tokens, {item['pairs']} pairs" for label, item in items)]


def _rsa_heatmap(figure, means, hover, x, y, row=1, column=1):
    figure.add_trace(go.Heatmap(z=means, x=x, y=y, coloraxis="coloraxis", customdata=hover, hoverongaps=False, texttemplate="%{z:.2f}", textfont=dict(size=10),
                               hovertemplate=("%{y}<br>%{x}<br>Mean rho: %{z:.3f}<br>Estimable runs: %{customdata[0]} / %{customdata[1]}"
                                              "<br>SD: %{customdata[2]}<br>%{customdata[3]}<extra></extra>")), row=row, col=column)
    figure.update_yaxes(autorange="reversed", tickfont=dict(size=10), row=row, col=column)
    figure.update_xaxes(tickangle=-35, tickfont=dict(size=10), row=row, col=column)


def _rsa_figure_html(figure, title, div_id, height):
    figure.update_layout(title=dict(text=title, x=.5, xanchor="center", y=.985, yanchor="top"), height=height,
                         margin=dict(t=130, b=150, l=260, r=110), template="plotly_white",
                         coloraxis=dict(cmin=-1, cmax=1, colorscale="RdBu", reversescale=True, colorbar=dict(title="Spearman rho")))
    return figure.to_html(full_html=False, include_plotlyjs=False, div_id=div_id, config={"responsive": True, "displaylogo": False})


def _rdm_divisor(group, name):
    total, pairs = 0., 0
    for stage in STAGES:
        item = group['rsa'][stage]['categories'][name]['backness']
        counts = np.triu(np.array(item['pairs'], dtype=np.int64))
        values = np.array(item['means'], dtype=float)
        total += float(np.nansum(values * counts))
        pairs += int(counts.sum())
    return total / pairs if pairs and total > 0 else 1.


def _joint_category_distances(values, codes, categories, metric="euclidean"):
    size = len(categories)
    sums = np.zeros((size, size))
    counts = np.zeros((size, size), dtype=np.int64)
    for start in range(0, len(values), 256):
        stop = min(start + 256, len(values))
        distances = cdist(values[start:stop], values, metric=metric)
        valid = np.ones(distances.shape, dtype=bool)
        valid[np.arange(stop - start), np.arange(start, stop)] = False
        pairs = codes[start:stop, None] * size + codes[None, :]
        sums += np.bincount(pairs[valid], weights=distances[valid], minlength=size * size).reshape(size, size)
        counts += np.bincount(pairs[valid], minlength=size * size).reshape(size, size)
    means = np.divide(sums, counts, out=np.full_like(sums, np.nan), where=counts > 0)
    counts[np.diag_indices_from(counts)] //= 2
    return dict(labels=categories, means=[[float(v) if np.isfinite(v) else None for v in row] for row in means], pairs=counts.tolist())


def _joint_rdms(group, metric="euclidean"):
    rows = [group['info']['rows'][i] for i in group['selected']]
    controls = {}
    for feature in ('backness', 'height'):
        preferred = ('front', 'back') if feature == 'backness' else ('high', 'mid', 'low')
        classes = group['info']['split']['classes']
        levels = sorted(set(classes[f'V1_{feature}']) | set(classes[f'V2_{feature}']),
                        key=lambda level: (preferred.index(level) if level in preferred else len(preferred), level))
        combinations = [(first, second) for first in levels for second in levels]
        categories = [''.join(level[0].upper() for level in pair) for pair in combinations]
        codes = []
        for row in rows:
            pair = tuple(classes[f'{position}_{feature}'][int(group['arrays']['targets'][row['test_index'], TARGET_FEATURES.index(f'{position}_{feature}')])]
                         for position in ('V1', 'V2'))
            codes.append(combinations.index(pair))
        controls[feature] = (np.array(codes, dtype=int), categories)
    result = {}
    for stage in STAGES:
        result[stage] = {}
        for name in ('raw_input', 'generated_output', *REPRESENTATIONS):
            values = _rsa_values(group, stage, name)
            result[stage][name] = {}
            for position in ('V1', 'V2'):
                indices = np.array([i for i, row in enumerate(rows) if row['position'] == position], dtype=int)
                for feature, (codes, categories) in controls.items():
                    result[stage][name][f'{position}_{feature}'] = _joint_category_distances(values[indices], codes[indices], categories, metric)
    return result


def _prepare_joint_rdms(groups, metric="euclidean"):
    version = "joint_output_categories_v2" if metric == "euclidean" else "joint_output_categories_cosine_v2"
    suffix = "" if metric == "euclidean" else ".cosine"
    for group in groups:
        common = [(group['info']['rows'][i]['key'], group['info']['rows'][i]['position']) for i in group['selected']]
        signature = hashlib.sha256(json.dumps([version, group['hash'], common]).encode()).hexdigest()
        group['joint_rdms'] = _cached_scores(group['path'].with_suffix(suffix + '.joint_rdms.json'), signature, lambda: _joint_rdms(group, metric))


def _rdm_average(groups, stage, name, task):
    labels = sorted({label for group in groups for label in group['joint_rdms'][stage][name][task]['labels']},
                    key=lambda label: tuple('FB'.index(char) if char in 'FB' else 'HML'.index(char) for char in label))
    means, hover = [], []
    for first in labels:
        values_row, hover_row = [], []
        for second in labels:
            values, details = [], []
            for group in groups:
                item = group['joint_rdms'][stage][name][task]
                if first not in item['labels'] or second not in item['labels']:
                    continue
                i, j = item['labels'].index(first), item['labels'].index(second)
                value = item['means'][i][j]
                if value is not None:
                    values.append(value / _rdm_divisor(group, name))
                    details.append(f"{group['info']['trial']} / run {group['info']['run']}: {item['pairs'][i][j]} pairs")
            values_row.append(float(np.mean(values)) if values else None)
            hover_row.append([len(values), len(groups), html.escape('; '.join(details))])
        means.append(values_row); hover.append(hover_row)
    return labels, means, hover


def _rdm_raw_groups(groups):
    runs = {}
    for group in groups:
        runs.setdefault(group['info']['run'], group)
    return list(runs.values())


def _rdm_row_scales(groups, feature):
    scales = {}
    for name in ('raw_input', 'generated_output', *REPRESENTATIONS):
        maximum = 0.
        for condition in CONDITION_COLORS:
            selected = [group for group in groups if group['info']['condition']==condition]
            for architecture in ('t1','t2'):
                matched = [group for group in selected if group['info']['architecture']==architecture]
                if name == 'raw_input':
                    matched = _rdm_raw_groups(selected)
                for stage in STAGES:
                    for position in ('V1','V2'):
                        _,means,_ = _rdm_average(matched,stage,name,f'{position}_{feature}')
                        maximum = max([maximum]+[v for row in means for v in row if v is not None])
        scales[name] = maximum or 1.
    return scales


def _rdm_plot(groups, stage, prefix, feature, condition, scales):
    columns = [(architecture,position) for architecture in ('t1','t2') for position in ('V1','V2')]
    labels = ['Input acoustics','V1 feature reference','V2 feature reference','Generated output acoustics']+list(REPRESENTATIONS.values())
    figure = make_subplots(rows=len(labels),cols=4,vertical_spacing=.022,horizontal_spacing=.07,
                           column_titles=[f'{architecture.upper()} · {position}' for architecture,position in columns])
    selected = [group for group in groups if group['info']['condition']==condition]
    for column,(architecture,position) in enumerate(columns,1):
        model_groups = [group for group in selected if group['info']['architecture']==architecture]
        for row,name in [(1,'raw_input'),(4,'generated_output')]+[(i,name) for i,name in enumerate(REPRESENTATIONS,5)]:
            matched = _rdm_raw_groups(selected) if name=='raw_input' else model_groups
            categories,means,hover = _rdm_average(matched,stage,name,f'{position}_{feature}')
            figure.add_trace(go.Heatmap(z=means,x=categories,y=categories,zmin=0,zmax=scales[name],colorscale=RDM_COLORSCALE,
                             showscale=False,texttemplate='%{z:.2f}',textfont=dict(size=10),customdata=hover,hoverongaps=False,
                             hovertemplate='%{y}<br>%{x}<br>Mean normalized distance: %{z:.3f}<br>Runs: %{customdata[0]} / %{customdata[1]}<br>%{customdata[2]}<extra></extra>'),row=row,col=column)
        categories,_,_ = _rdm_average(_rdm_raw_groups(selected),stage,'raw_input',f'{position}_{feature}')
        for row,coordinate in ((2,0),(3,1)):
            values = [[float(first[coordinate]!=second[coordinate]) for second in categories] for first in categories]
            figure.add_trace(go.Heatmap(z=values,x=categories,y=categories,zmin=0,zmax=1,colorscale=RDM_COLORSCALE,showscale=False,
                             texttemplate='%{z:.2f}',textfont=dict(size=10),hoverongaps=False,
                             hovertemplate='%{y}<br>%{x}<br>Binary feature dissimilarity: %{z:.2f}<extra></extra>'),row=row,col=column)
    figure.update_yaxes(autorange='reversed',tickfont=dict(size=10))
    figure.update_xaxes(tickfont=dict(size=10))
    names = {1:'raw_input',4:'generated_output',**{i:name for i,name in enumerate(REPRESENTATIONS,5)}}
    for row,label in enumerate(labels,1):
        maximum = scales[names[row]] if row in names else 1.
        domain = figure.get_subplot(row,1).yaxis.domain
        figure.add_annotation(text=f'{label}<br>Scale 0–{maximum:.2f}',x=-.02,y=sum(domain)/2,xref='paper',yref='paper',
                              showarrow=False,xanchor='right',yanchor='middle',font=dict(size=10))
    return _plot_html(figure,f'{feature.capitalize()} · {condition} · joint-category RDMs · {STAGES[stage]}',
                      f'{prefix}{stage}-{feature}-{condition}-rdms',4300,left=230,right=40)


def _reference_plots(groups,prefix,stage):
    columns = [(architecture,position) for architecture in ('t1','t2') for position in ('V1','V2')]
    labels = [f'{architecture.upper()}<br>{position}' for architecture,position in columns]
    plots = []
    for condition in CONDITION_COLORS:
        figure = make_subplots(rows=4,cols=2,subplot_titles=list(RSA_REFERENCES.values()),horizontal_spacing=.24,vertical_spacing=.12)
        for panel,reference in enumerate(RSA_REFERENCES):
            means,hover = [],[]
            for name in REPRESENTATIONS:
                values = []
                for architecture,position in columns:
                    matched = [g for g in groups if g['info']['architecture']==architecture and g['info']['condition']==condition]
                    values.append(_rsa_average([(f"{g['info']['trial']} / run {g['info']['run']}",g['rsa'][stage]['references'][name][f'{position}_to_{reference}']) for g in matched]))
                means.append([item[0] for item in values]);hover.append([item[1] for item in values])
            _rsa_heatmap(figure,means,hover,labels,list(REPRESENTATIONS.values()),panel//2+1,panel%2+1)
        plots.append('<section>'+_rsa_figure_html(figure,f'Neural-to-reference RSA · {condition} · {STAGES[stage]}',f'{prefix}{stage}-{condition}-reference',2400)+'</section>')
    return plots


def _neural_plot(groups,pairs,prefix,stage):
    rows = [(position,condition) for position in ('V1','V2') for condition in CONDITION_COLORS]
    comparisons = [('t1','t1'),('t2','t2'),('t1','t2')]
    titles = [f'{position} · {condition} · {left.upper()}–{right.upper()}' for position,condition in rows for left,right in comparisons]
    figure = make_subplots(rows=4,cols=3,subplot_titles=titles,horizontal_spacing=.19,vertical_spacing=.17)
    for row,(position,condition) in enumerate(rows,1):
        for column,(left,right) in enumerate(comparisons,1):
            means,hover = [],[]
            for first in REPRESENTATIONS:
                values = []
                for second in REPRESENTATIONS:
                    if left==right:
                        items = [(f"{g['info']['trial']} / run {g['info']['run']}",g['rsa'][stage]['neural'][position][first][second])
                                 for g in groups if g['info']['architecture']==left and g['info']['condition']==condition]
                    else:
                        items = [(pair['label'],pair['scores'][stage][position][first][second]) for pair in pairs if pair['condition']==condition]
                    values.append(_rsa_average(items))
                means.append([item[0] for item in values]);hover.append([item[1] for item in values])
            _rsa_heatmap(figure,means,hover,list(REPRESENTATIONS.values()),list(REPRESENTATIONS.values()),row,column)
            figure.update_xaxes(tickfont=dict(size=8),tickangle=-70,title_text=f'{right.upper()} representation',title_font=dict(size=9),row=row,col=column)
            figure.update_yaxes(tickfont=dict(size=8),title_text=f'{left.upper()} representation',title_font=dict(size=9),row=row,col=column)
    figure.update_traces(textfont=dict(size=8))
    return '<section>'+_rsa_figure_html(figure,f'Neural-to-neural RSA · {STAGES[stage]}',f'{prefix}{stage}-neural',2700)+'</section>'


def _within_acoustic_plot(groups,prefix,stage):
    rows = [(position,condition) for position in ('V1','V2') for condition in CONDITION_COLORS]
    names = {**REPRESENTATIONS,'generated_output':'Generated output acoustics'}
    vowels = sorted({vowel for group in groups for position in ('V1','V2') for vowel in group['rsa'][stage]['within']['raw_input'][position]})
    titles = [f'{position} · {condition} · {architecture.upper()}' for position,condition in rows for architecture in ('t1','t2')]
    figure = make_subplots(rows=4,cols=2,subplot_titles=titles,horizontal_spacing=.25,vertical_spacing=.12)
    for row,(position,condition) in enumerate(rows,1):
        for column,architecture in enumerate(('t1','t2'),1):
            matched = [group for group in groups if group['info']['architecture']==architecture and group['info']['condition']==condition]
            means,hover = [],[]
            for name in names:
                scores = [_rsa_average([(f"{g['info']['trial']} / run {g['info']['run']}",
                          g['rsa'][stage]['within'][name][position].get(vowel,dict(rho=None,stimuli=0,pairs=0))) for g in matched]) for vowel in vowels]
                means.append([item[0] for item in scores]);hover.append([item[1] for item in scores])
            _rsa_heatmap(figure,means,hover,[f'/{vowel}/' for vowel in vowels],list(names.values()),row,column)
    return '<section>'+_rsa_figure_html(figure,f'Within-vowel acoustic RSA · {STAGES[stage]}',f'{prefix}{stage}-within',2400)+'</section>'


def _rsa_section(groups,pairs,prefix,metric="euclidean"):
    scales = {feature:_rdm_row_scales(groups,feature) for feature in ('backness','height')}
    intro = f"""<h2>RSA – {metric.capitalize()}</h2><p>Generated acoustics are the model's postnet output, with teacher forcing off, averaged over reference target vowel intervals.
Initial and final predictions are extracted separately during the same passes as neural vectors. Input acoustics use source intervals and are shared across models; output acoustics are model/condition/stage specific.</p>
<p>RDM figures separate backness/height × harmony/disharmony; columns are T1 V1, T1 V2, T2 V1, T2 V2.
Rows show input acoustics, theoretical V1/V2 feature references, generated output acoustics, then nine neural representations.
Axes group tokens by underlying joint V1–V2 features: FF/FB/BF/BB or HH/HM/MH/MM. Self-pairs are excluded from token-category means.
For each metric, representation and run, distances are divided by one mean token-pair distance pooled across stages and positions, then category matrices are averaged equally across runs.
Each row has one white-to-red scale across all four columns, both stages and conditions (separate scales for backness and height).
Binary feature references are theoretical 0/1 matrices and are not normalized. Normalization affects displays, not RSA correlations.</p>
<p>Neural-to-reference RSA compares both V1 and V2 neural vectors with all eight references, matching source words across positions.
The four feature references use underlying backness/height; acoustic references use input or the same model's generated output.
Neural-to-neural RSA compares all representation pairs within T1, within T2, and between T1 and T2, separately for position and condition.
Calculations use token-level distances and Spearman correlation, calculated within runs and then averaged. Cross-model runs must have matched stimuli/settings/conditions.
Within-model diagonals are 1 when estimable. Constant RDMs and fewer than three tokens are not estimable; hover reports counts and SD.</p>
<p>Within-vowel acoustic RSA compares the nine neural representations and generated output acoustics against input-acoustic distances, separately within each underlying vowel identity.
One figure has V1 harmony, V1 disharmony, V2 harmony and V2 disharmony as rows, with T1 and T2 as columns; vowel identities share each subplot.
Correlations are calculated within each run and averaged; generated-output rows use each model's own predictions for the selected stage.
Constant distances or fewer than three tokens yield blank cells; raw input is the reference and is not included as a representation row.</p>"""
    if metric=='cosine':
        lines = [f"{g['info']['architecture']} / {g['info']['trial']} / {g['info']['condition']} / run {g['info']['run']}: {len(g['selected'])} included tokens; {g['cosine_exclusions']['direct']} direct zero-vector tokens; {g['cosine_exclusions']['shared']} excluded after matching" for g in groups]
        intro += '<p>Cosine excludes any token with a zero input, generated-output or neural vector at either stage from matching comparisons.</p><details><summary>Cosine token exclusions</summary><pre>'+html.escape('\n'.join(lines) or 'None')+'</pre></details>'
    plots = []
    for feature in ('backness','height'):
        for condition in CONDITION_COLORS:
            contents = {stage:_rdm_plot(groups,stage,prefix,feature,condition,scales[feature]) for stage in STAGES}
            plots.append(_stage_tabs(contents,f'{prefix}{feature}-{condition}-rdm-'))
    references = {stage:_reference_plots(groups,prefix,stage) for stage in STAGES}
    for index,condition in enumerate(CONDITION_COLORS):
        plots.append(_stage_tabs({stage:references[stage][index] for stage in STAGES},f'{prefix}{condition}-reference-'))
    plots.append(_stage_tabs({stage:_neural_plot(groups,pairs,prefix,stage) for stage in STAGES},f'{prefix}neural-'))
    plots.append(_stage_tabs({stage:_within_acoustic_plot(groups,prefix,stage) for stage in STAGES},f'{prefix}within-'))
    return intro+''.join(plots)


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


def _abx_section(groups, raw_runs, prefix):
    plots = []
    for variant in ('same', 'different'):
        for direction, label in ABX_DIRECTIONS.items():
            contents = {stage: _representation_figure(groups, raw_runs, stage,
                        [f'{direction}_{feature}_{variant}' for feature in ('backness', 'height')],
                        f'{label} · {variant}-phoneme A/X · {STAGES[stage]}', f'{prefix}{stage}-{direction}-{variant}', abx=True) for stage in STAGES}
            plots.append(_stage_tabs(contents, f'{prefix}{direction}-{variant}-'))
    coverage = []
    for item in raw_runs:
        for task, stats in item['abx_scores'].items():
            coverage.append(f"Run {item['run']} · {task}: {stats['groups']}/{stats['candidate_groups']} eligible groups; {stats['triplets']} triplets; {stats['tokens']} tokens; {stats['anchors']} X tokens")
            for group in stats['control_groups']:
                directions = ', '.join(f"X {part['category']}: {part['triplets']} triplets" for part in group['directions'])
                coverage.append(f"  {group['structure']} / {group['tense']} / A-B {group['other_feature']}={group['reference_other']} / X {group['other_feature']}={group['test_other']}: "
                                f"{'eligible' if group['score'] is not None else 'unavailable'}; {directions}")
    intro = """<h2>ABX</h2><p>A/X share the tested underlying feature; B differs. All three tokens match word structure and tenseness and come from different underlying word types.
A/B match the other feature. Same-phoneme A/X share identity; different-phoneme A/X differ in the other feature. Consonants and the other vowel may vary.
Euclidean comparisons score 1 for d(A,X)&lt;d(B,X), 0 for greater, and 0.5 for ties. No classifier is fitted.
Both feature-category directions must be available and are weighted equally within each control group; eligible groups are averaged equally, then runs are averaged with ±1 sample SD.
Same/different phoneme trials have separate figures. Raw-input baselines are shared across models and conditions.</p>"""
    return intro + ''.join(plots) + '<details><summary>Triplet eligibility and exclusions</summary><pre>' + html.escape('\n'.join(coverage) or 'None') + '</pre></details>'


def _rsa_metric_tabs(euclidean, cosine, prefix):
    return f'''<div id="{prefix}metric-tabs" class="stage-tabs">
<div role="tablist" aria-label="RSA distance"><button type="button" role="tab" data-metric="euclidean" aria-controls="{prefix}metric-euclidean" aria-selected="true">RSA – Euclidean</button>
<button type="button" role="tab" data-metric="cosine" aria-controls="{prefix}metric-cosine" aria-selected="false">RSA – Cosine</button></div>
<div role="tabpanel" id="{prefix}metric-euclidean" data-metric-panel="euclidean">{euclidean}</div><div role="tabpanel" id="{prefix}metric-cosine" data-metric-panel="cosine" hidden>{cosine}</div></div>
<script>(()=>{{const root=document.getElementById('{prefix}metric-tabs');
root.querySelectorAll('[data-metric]').forEach(button=>button.addEventListener('click',()=>{{
 root.querySelectorAll('[data-metric]').forEach(tab=>tab.setAttribute('aria-selected',String(tab===button)));
 root.querySelectorAll('[data-metric-panel]').forEach(panel=>{{panel.hidden=panel.dataset.metricPanel!==button.dataset.metric}});
 window.dispatchEvent(new Event('resize'));
}}));}})();</script>'''


def write_report(archive_dir, report_file):
    """Build setting-separated classification, RSA, and ABX plots."""
    groups, pending = [], []
    for path in sorted(Path(archive_dir).glob("*.npz")):
        with np.load(path, allow_pickle=False) as saved:
            info = json.loads(str(saved["metadata"].item()))
            if info.get("schema") != SCHEMA:
                continue
            if any(f'{stage}__generated_output' not in saved.files for stage in STAGES):
                pending.append(f"{info['architecture']} / {info['trial']} / {info['condition']} / run {info['run']}")
                continue
            arrays = {name: saved[name].copy() for name in saved.files if name != "metadata"}
        groups.append({"info": info, "arrays": arrays, "path": path, "hash": hashlib.sha256(path.read_bytes()).hexdigest()})
    raw_runs = _prepare_scores(groups, archive_dir)
    rsa_pairs = _prepare_rsa(groups, archive_dir)
    _prepare_abx(groups, raw_runs, archive_dir)
    _prepare_joint_rdms(groups)
    cosine_groups = _cosine_groups(groups)
    cosine_pairs = _prepare_rsa(cosine_groups, archive_dir, "cosine")
    _prepare_joint_rdms(cosine_groups, "cosine")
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
        euclidean = _rsa_section(selected, pairs, f"setting-{index}-rsa-euclidean-")
        cosine = _rsa_section([group for group in cosine_groups if _setting(group['info']) == setting],
                              [pair for pair in cosine_pairs if pair['setting'] == setting], f"setting-{index}-rsa-cosine-", 'cosine')
        rsa = _rsa_metric_tabs(euclidean, cosine, f'setting-{index}-rsa-')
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
.stage-tabs [role="tablist"]{display:flex;gap:8px;margin:20px 0}
.stage-tabs button{padding:9px 18px;border:1px solid #aab3bf;border-radius:5px;background:white;cursor:pointer}
.stage-tabs button[aria-selected="true"]{background:#243b53;color:white}
[hidden]{display:none!important}select{padding:6px}</style>
<h1>Vowel representations: raw input, before training, and final models</h1>
<label>Analysis setting <select id="analysis-setting">__OPTIONS__</select></label>
<label>Analysis <select id="analysis-type"><option value="vowels">Vowel-interval logistic regression</option>
<option value="timeline">Word-timeline logistic regression</option><option value="rsa">Representational similarity</option><option value="abx">ABX</option></select></label>
<details open><summary>Analysis notes</summary>
<p>Each figure has its own independent before/after-training tabs. RSA has separate Euclidean and cosine distance tabs. Conditions use harmony #D53E4F and disharmony #3288BD;
T1 uses solid lines and T2 dashed lines. Both backness and height use full opacity. Logistic regression and ABX summarize runs by their arithmetic mean,
with ±1 sample SD when at least two scores are available. Missing scores remain blank. Connecting discrete representations does not imply a continuous trajectory.</p>
<p>RDM presentation: for each distance metric, representation, and run, distances are divided by one mean token-pair distance pooled across both stages and vowel positions.
The same divisor is used before and after training. Category matrices are then averaged equally across runs.
RDMs separate feature × condition, with four model/position columns and one white-to-red scale per row, shared across columns, stages and conditions.
Input and generated-output acoustics have separate rows; generated references are specific to model/condition/stage.
Backness axes encode underlying V1–V2 combinations FF/FB/BF/BB; height axes encode HH/HM/MH/MM. V1 and V2 vectors occupy separate columns.
Normalization changes displayed distances, not RSA correlations. All heatmap cells display two decimal places; unavailable cells are blank.
Raw input is a separate reference row, averaged once per matched run, followed by V1 and V2 binary backness/height feature-reference rows.
Feature-reference matrices are theoretical (same = 0, different = 1), including categories not present in a particular run, and are not normalized.</p>
<p>Vowel-interval logistic regression has four source-vowel → target-vowel figures, each with backness/height panels.
Nine representations lie on the x axis; gray horizontal lines show the corresponding raw-input score, with repeated uncertainty.
Each run/condition/stage/representation/task uses five-fold word-type cross-validation and an L2 logistic regression
(C=1, balanced class weights). Standardization is fitted only on each training fold. Repeated underlying words share folds;
balanced accuracy is calculated from pooled held-out predictions. Same-vowel tasks measure segmental information; cross-vowel tasks measure contextual information accessible to the classifier.</p>
<p>Word-timeline logistic regression fits separate classifiers per timestep and word structure. Each figure has nine representation rows,
with backness [raw input, V1, V2] followed by height [raw input, V1, V2]. Raw panels show gray solid V1 and dashed V2 target curves.
Acoustic sequences exclude padding and are interpolated to 21 positions; decoder outputs retain their phoneme order and are displayed at equal-slot centers.
Gray background grid lines divide progress into one equal region per phoneme. This grid is schematic: no acoustic boundaries or analysis inputs are realigned.
Shading shows ±1 sample SD across runs. Source rows use input timing; synthesis rows use target timing.</p>
<p>Both saved models (epoch −1 and the requested final epoch) run without text/audio teacher forcing.
Encoder outputs separate layers and directions; LSTM vectors are hidden outputs, not cells. Vowel-interval vectors average over reference source intervals for raw input/encoder,
and target intervals for synthesis; decoder vectors use reference target vowel positions. Reference locations need not align to untrained activity.</p>
<p>Language/property/direction settings remain separate. Inputs and classifier folds must match within corresponding runs across models/conditions.
Common exclusions remove segmentation errors or invalid vectors from all matching comparisons. Adding a matching run recomputes affected scores.
Different runs may contain different test words. ABX same/different-phoneme cases appear as separate figures; details and eligibility counts are below that analysis.</p></details>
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
        sections.append("<p>No complete results yet. Rerun interpretability mode to extract generated acoustics from both final and epoch −1 models.</p>")
    if pending:
        notice = '<p>Generated-output acoustics are missing for these cached runs. Rerun interpretability mode with the epoch −1 and final model files to include them. Rebuilding HTML alone cannot extract predictions.</p><pre>' + html.escape('\n'.join(pending)) + '</pre>'
        sections.insert(0, notice)
    document = document.replace("__OPTIONS__", "".join(options)).replace("__PLOTLY__", get_plotlyjs()).replace("__SECTIONS__", "".join(sections))
    Path(report_file).parent.mkdir(parents=True, exist_ok=True)
    Path(report_file).write_text(document, encoding="utf-8")


def rebuild_report(report_file=None):
    """Rebuild the four analyses from cached initial/final vectors and scores."""
    report_file = Path(hp.interpretability_report if report_file is None else report_file).resolve()
    write_report(report_file.parent / (report_file.stem + "_vowels_data"), report_file)
    return str(report_file)
