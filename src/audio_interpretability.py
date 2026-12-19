"""Compare vowel representations with logistic regression and RSA."""

import hashlib
import html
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
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import DataLoader, Subset

import hyper_params as hp


SCHEMA = "vowel_classification_v4_timeline"
ACOUSTIC_STEPS = 21
REPRESENTATIONS = {
    "encoder_l2_forward": "Encoder layer 2 · forward",
    "encoder_l2_backward": "Encoder layer 2 · backward",
    "decoder_context": "Decoder attention context",
    "decoder_l1": "Decoder LSTM layer 1",
    "synthesizer_input": "Synthesizer context / upsampled representation",
    "synthesizer_l2": "Synthesizer LSTM layer 2",
}
REGRESSION_REPRESENTATIONS = {
    "encoder_l2": "Encoder layer 2 · forward + backward",
    "decoder_context": REPRESENTATIONS["decoder_context"],
    "decoder_l1": REPRESENTATIONS["decoder_l1"],
    "synthesizer_input": REPRESENTATIONS["synthesizer_input"],
    "synthesizer_l2": REPRESENTATIONS["synthesizer_l2"],
}
REGRESSION_VERSION = "top_layer_encoder_concat_v1"
RSA_REPRESENTATIONS = {**REGRESSION_REPRESENTATIONS, "generated_output": "Model output acoustics"}
TARGET_FEATURES = ("V1_backness", "V1_height", "V2_backness", "V2_height")
CLASSIFICATION_TASKS = {
    f"{source}_to_{target}_{feature}": f"{source} representation → underlying {target} {feature}"
    for source in ("V1", "V2") for target in ("V1", "V2") for feature in ("backness", "height")
}
CONDITION_COLORS = {"harmony": "#D53E4F", "disharmony": "#3288BD"}
STAGES = {"initial": "Before training", "final": "After training"}


RSA_VERSION = "joint_token_block_rsa_v4"
RSA_REFERENCES = {
    "underlying_backness": "Underlying backness",
    "underlying_height": "Underlying height",
    "surface_backness": "Target surface backness",
    "input_acoustics": "Input acoustics",
    "target_acoustics": "Gold target acoustics",
}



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


def _capture_hooks(model, captures):
    encoder = model.encoder.rnn
    if encoder.num_layers != 2 or not encoder.bidirectional or model.decoder.rnn.num_layers != 1 or model.synthesizer.rnn.num_layers != 2:
        raise ValueError("This analysis requires a two-layer bidirectional encoder, one-layer decoder, and two-layer synthesizer")

    def store(name, value):
        captures[name].append(value.detach().cpu().clone())

    def encoder_hook(module, args, output):
        forward, backward = output[0].split(encoder.hidden_size, dim=2)
        store("encoder_l2_forward", forward.transpose(0, 1))
        store("encoder_l2_backward", backward.transpose(0, 1))

    def decoder_hook(module, args, output):
        store("decoder_l1", output[1][0][0].unsqueeze(1))

    def synthesizer_hook(module, args, output):
        store("synthesizer_l2", output[1][0][-1].unsqueeze(1))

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
    vectors = {name: [] for name in (*REPRESENTATIONS, "raw_input", "generated_output", "target_acoustics")}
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
                            values["target_acoustics"] = _pool_interval(batch[3][item, 0].detach().cpu().transpose(0, 1), target_intervals[vowel_index], target_mask[item])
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
                                     "target_position": positions[vowel_index], "vowel": underlying[vowel_index],
                                     "surface_vowel": row.sr_string[positions[vowel_index]],
                                     "surface_backness": recorder.language.vowel[row.sr_string[positions[vowel_index]]][0]})
                        for name, value in values.items():
                            vectors[name].append(value)
                offset += count
    finally:
        for handle in handles:
            handle.remove()
    dimensions["raw_input"] = recorder.dataset.n_mels
    dimensions["generated_output"] = recorder.dataset.n_mels
    dimensions["target_acoustics"] = recorder.dataset.n_mels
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
        "model_files": {"final": str(model_file), "initial": str(initial_file)},
        "model_file_hashes": {"final": hashlib.sha256(model_file.read_bytes()).hexdigest(),
                              "initial": hashlib.sha256(initial_file.read_bytes()).hexdigest()},
        "teacher_forcing": {"text": 0.0, "audio": 0.0}, "test_items": len(indices),
        "generated_acoustics": "postnet output averaged over reference target vowel intervals",
        "gold_acoustics": "target spectrogram averaged over reference target vowel intervals",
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
            arrays["target_acoustics"] = stages[stage]["target_acoustics"][selected]
            arrays["raw_timeline"] = timelines[stage]["raw_input"]
        elif rows != info["rows"]:
            raise ValueError("Initial/final vowel ordering differs")
        if stage == 'initial' and not np.allclose(arrays['target_acoustics'], stages[stage]['target_acoustics'][selected], rtol=1e-5, atol=1e-5):
            raise ValueError('Initial/final gold target acoustic vectors differ')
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


def _regression_vectors(arrays, stage, indices, timeline=False):
    prefix = f"{stage}__timeline__" if timeline else f"{stage}__"
    return {name: np.concatenate((arrays[prefix+'encoder_l2_forward'][indices], arrays[prefix+'encoder_l2_backward'][indices]),axis=-1)
            if name=='encoder_l2' else arrays[prefix+name][indices] for name in REGRESSION_REPRESENTATIONS}


def _regression_scores(group, selected, rows, word_indices, words, legacy):
    vowel_scores, timeline_scores = {}, {}
    structures = {word['structure'] for word in words}
    for stage in STAGES:
        previous_vowels = legacy.get('vowels',{}).get(stage,{})
        previous_timelines = legacy.get('timeline',{}).get(stage,{})
        reusable = {name for name in REGRESSION_REPRESENTATIONS if name in previous_vowels
                    and all(name in previous_timelines.get(structure,{}) for structure in structures)}
        missing = set(REGRESSION_REPRESENTATIONS)-reusable
        vowel_scores[stage] = {name:previous_vowels[name] for name in REGRESSION_REPRESENTATIONS if name in reusable}
        vowel_scores[stage].update(_classify_vowels(
            {name:values for name,values in _regression_vectors(group['arrays'],stage,selected).items() if name in missing},
            rows,group['arrays']['targets'],group['arrays']['folds'],group['info']['seed']))
        timeline_scores[stage] = {structure:{name:previous_timelines[structure][name] for name in REGRESSION_REPRESENTATIONS if name in reusable} for structure in structures}
        fresh = _classify_timelines(
            {name:values for name,values in _regression_vectors(group['arrays'],stage,word_indices,timeline=True).items() if name in missing},
            words,group['arrays']['targets'][word_indices],group['arrays']['folds'][word_indices],group['info']['seed'])
        for structure, scores in fresh.items():
            timeline_scores[stage][structure].update(scores)
    return {'vowels':vowel_scores,'timeline':timeline_scores}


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

            def compute(group=group, selected=selected, rows=rows, word_indices=word_indices, words=words, signature=signature):
                print(f"Classifying {group['info']['architecture']} / {group['info']['condition']} / run {group['info']['run']}",flush=True)
                legacy = {}
                legacy_path = group['path'].with_suffix('.scores.json')
                if legacy_path.is_file():
                    saved = json.loads(legacy_path.read_text())
                    if saved['signature']==signature:
                        legacy = saved['scores']
                return _regression_scores(group,selected,rows,word_indices,words,legacy)

            regression_signature = hashlib.sha256(json.dumps([REGRESSION_VERSION,signature]).encode()).hexdigest()
            scores = _cached_scores(group['path'].with_suffix('.regression_scores.json'),regression_signature,compute)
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


def _plot_html(figure, title, div_id, height=670, left=65, right=40, top=145, legend_offset=55):
    figure.update_layout(title=dict(text=title, x=.5, xanchor="center", y=.985, yanchor="top"),
                         height=height, template="plotly_white", margin=dict(t=top, b=150, l=left, r=right),
                         legend=dict(orientation="h", x=.5, xanchor="center", y=1 + legend_offset / (height - top - 150), yanchor="bottom"))
    return '<section>' + figure.to_html(full_html=False, include_plotlyjs=False, div_id=div_id,
                                       config={"responsive": True, "displaylogo": False}) + '</section>'


def _representation_trace(stats, label, color, dash, legend, metric):
    return go.Scatter(x=list(REGRESSION_REPRESENTATIONS.values()), y=[item['mean'] for item in stats],
                      mode="lines+markers", name=label, legendgroup=label, showlegend=legend,
                      line=dict(color=color, dash=dash), connectgaps=False,
                      error_y=dict(type="data", array=[item['sd'] for item in stats], visible=True),
                      customdata=[[item['runs'], item['total'], html.escape(item['details'])] for item in stats],
                      hovertemplate=("%{x}<br>Mean " + metric + ": %{y:.3f}<br>Scored runs: %{customdata[0]} / %{customdata[1]}"
                                     "<br>%{customdata[2]}<extra>%{fullData.name}</extra>"))


def _representation_figure(groups, raw_runs, tasks, title, div_id):
    figure = make_subplots(rows=1, cols=2, subplot_titles=["Backness", "Height"], horizontal_spacing=.1)
    metric = "balanced accuracy"
    for column, task in enumerate(tasks, 1):
        raw = _aggregate([(f"run {item['run']}", item['scores'][task]['score']) for item in raw_runs])
        figure.add_trace(_representation_trace([raw] * len(REGRESSION_REPRESENTATIONS), 'Raw acoustic input', '#707b88', 'dot', column == 1, metric), row=1, col=column)
        for stage, opacity in (("initial", .35), ("final", 1.0)):
            for architecture, dash in (("t1", "solid"), ("t2", "dash")):
                for condition, color in CONDITION_COLORS.items():
                    matched = [group for group in groups if group['info']['architecture'] == architecture and group['info']['condition'] == condition]
                    if not matched:
                        continue
                    stats = [_aggregate([(f"{group['info']['trial']} / run {group['info']['run']}",
                              group['scores'][stage][name][task]['score']) for group in matched]) for name in REGRESSION_REPRESENTATIONS]
                    trace = _representation_trace(stats, f"{condition} · {architecture.upper()} · {STAGES[stage]}", color, dash, column == 1, metric)
                    trace.opacity = opacity
                    figure.add_trace(trace, row=1, col=column)
    figure.update_yaxes(range=[0, 1.05], title_text="Balanced accuracy")
    figure.update_xaxes(tickangle=-45, tickfont=dict(size=10), categoryorder="array", categoryarray=list(REGRESSION_REPRESENTATIONS.values()))
    figure.update_layout(legend=dict(font=dict(size=10)))
    return _plot_html(figure, title, div_id, height=730, top=190, legend_offset=40)


def _setting_plots(groups, raw_runs, prefix):
    return ''.join(_representation_figure(
        groups, raw_runs, [f"{source}_to_{target}_{feature}" for feature in ('backness', 'height')],
        f"{source} vowel interval → underlying {target}", f"{prefix}{source}-{target}")
        for source in ('V1', 'V2') for target in ('V1', 'V2'))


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
            figure = make_subplots(rows=len(REGRESSION_REPRESENTATIONS), cols=6, vertical_spacing=.035, horizontal_spacing=.04,
                                   column_titles=[f"{feature} · {name}" for feature in ('Backness', 'Height') for name in ('Raw input', 'V1', 'V2')],
                                   row_titles=list(REGRESSION_REPRESENTATIONS.values()))
            for annotation in figure.layout.annotations:
                if annotation.text in REGRESSION_REPRESENTATIONS.values():
                    annotation.update(textangle=0, x=-.02, xanchor='right', font=dict(size=10))
            for row, name in enumerate(REGRESSION_REPRESENTATIONS, 1):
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
            for row in range(1, len(REGRESSION_REPRESENTATIONS)+1):
                figure.update_yaxes(title_text='Balanced accuracy', title_font=dict(size=9), row=row, col=1)
            contents[stage] = _plot_html(figure, f"{structure} · word-timeline logistic regression · {STAGES[stage]}", f'{prefix}{stage}-{structure}', 1500, left=220)
        plots.append(_stage_tabs(contents, f'{prefix}{structure}-'))
    return ''.join(plots)


def _rsa_labels(group, rows, feature):
    result = []
    for row in rows:
        task = f"{row['position']}_{feature}"
        column = TARGET_FEATURES.index(task)
        encoded = int(group["arrays"]["targets"][row["test_index"], column])
        result.append(group["info"]["split"]["classes"][task][encoded])
    return result


def _rsa_values(group, stage, name):
    if name == 'encoder_l2':
        return np.concatenate((group['arrays'][f'{stage}__encoder_l2_forward'][group['selected']],
                               group['arrays'][f'{stage}__encoder_l2_backward'][group['selected']]),axis=-1)
    key = name if name in ('raw_input','target_acoustics') else f'{stage}__{name}'
    return group['arrays'][key][group['selected']]


def _rsa_groups(groups, metric="euclidean"):
    copies, buckets = [], {}
    for group in groups:
        view = dict(group)
        rows = group['info']['rows']
        by_position = {position:{rows[i]['key']:i for i in group['selected'] if rows[i]['position']==position} for position in ('V1','V2')}
        complete = set(by_position['V1']) & set(by_position['V2'])
        all_keys = {rows[i]['key'] for i in group['selected']}
        invalid = all_keys-complete
        for stage,name in [('final','raw_input'),('final','target_acoustics')]+[(stage,name) for stage in STAGES for name in RSA_REPRESENTATIONS]:
            values = _rsa_values(group,stage,name)
            valid = np.isfinite(values).all(axis=1)
            if metric=='cosine':
                valid &= np.any(values!=0,axis=1)
            invalid.update(rows[group['selected'][i]]['key'] for i in np.flatnonzero(~valid))
        invalid.update(rows[i]['key'] for i in group['selected'] if rows[i].get('surface_backness') is None)
        view['rsa_exclusions'] = {'direct_words':len(invalid),'available_words':len(all_keys)}
        buckets.setdefault((*_setting(group['info']),group['info']['run']),[]).append((view,by_position,complete-invalid))
        copies.append(view)
    for matched in buckets.values():
        common = set.intersection(*(keys for _,_,keys in matched))
        ordered = sorted(common)
        for view,positions,_ in matched:
            view['selected'] = [positions[position][key] for position in ('V1','V2') for key in ordered]
            view['rsa_exclusions'].update(included_words=len(ordered),excluded_words=view['rsa_exclusions']['available_words']-len(ordered))
        for condition in CONDITION_COLORS:
            peers = [view for view,_,_ in matched if view['info']['condition']==condition]
            for peer in peers[1:]:
                first = peers[0]
                left = _rsa_values(first,'final','target_acoustics');right = _rsa_values(peer,'final','target_acoustics')
                if left.shape!=right.shape or not np.allclose(left,right,rtol=1e-5,atol=1e-5):
                    raise ValueError('Gold target acoustics do not match across corresponding model runs')
                if [first['info']['rows'][i]['surface_backness'] for i in first['selected']] != [peer['info']['rows'][i]['surface_backness'] for i in peer['selected']]:
                    raise ValueError('Target surface backness does not match across corresponding model runs')
    return copies


def _joint_rdm(values, metric="euclidean"):
    distances = cdist(values,values,metric=metric)
    np.fill_diagonal(distances,0.)
    return distances


def _rank_values(values):
    ranks = rankdata(values)
    if len(ranks):
        ranks -= ranks.mean()
    return ranks,float(np.linalg.norm(ranks))


def _rsa_correlation(left, right, count, pairs=None, words=None):
    pairs = len(left[0]) if pairs is None else pairs
    rho = None
    if pairs>=3 and left[1]>0 and right[1]>0:
        rho = float(np.clip(np.dot(left[0],right[0])/(left[1]*right[1]),-1,1))
    return {'rho':rho,'stimuli':count,'pairs':pairs,'words':count if words is None else words}


def _joint_layout(group):
    rows = [group['info']['rows'][i] for i in group['selected']]
    n = len(rows)//2
    if len(rows)!=2*n or [r['position'] for r in rows]!=['V1']*n+['V2']*n or [r['key'] for r in rows[:n]]!=[r['key'] for r in rows[n:]]:
        raise ValueError('Joint RSA requires matched V1 then V2 tokens in word order')
    upper = np.triu_indices(n,1)
    positions = {}
    for index,position in enumerate(('V1','V2')):
        phones = np.array([row['vowel'] for row in rows[index*n:(index+1)*n]])
        positions[position] = {
            'slice':slice(index*n,(index+1)*n),
            'different':phones[upper[0]]!=phones[upper[1]],
            'vowels':{vowel:(phones[upper[0]]==vowel)&(phones[upper[1]]==vowel) for vowel in sorted(set(phones.tolist()))},
            'counts':{vowel:int(np.sum(phones==vowel)) for vowel in set(phones.tolist())},
        }
    return rows,n,upper,positions


def _reference_rdms(group, metric):
    rows = [group['info']['rows'][i] for i in group['selected']]
    for name,values in (
        ('underlying_backness',_rsa_labels(group,rows,'backness')),
        ('underlying_height',_rsa_labels(group,rows,'height')),
        ('surface_backness',[row['surface_backness'] for row in rows]),
    ):
        labels = np.array(values)
        yield name,(labels[:,None]!=labels[None,:]).astype(float)
    yield 'input_acoustics',_joint_rdm(_rsa_values(group,'final','raw_input'),metric)
    yield 'target_acoustics',_joint_rdm(_rsa_values(group,'final','target_acoustics'),metric)


def _vowel_average(scores):
    valid = {vowel:score for vowel,score in scores.items() if score['rho'] is not None}
    return {'rho':float(np.mean([score['rho'] for score in valid.values()])) if valid else None,
            'stimuli':sum(score['stimuli'] for score in valid.values()),'words':sum(score['words'] for score in valid.values()),
            'pairs':sum(score['pairs'] for score in valid.values()),'vowels_used':len(valid),'vowels_total':len(scores),'vowels':sorted(valid)}


def _rsa_group(group, metric="euclidean"):
    rows,n,upper,positions = _joint_layout(group)
    references = {'within_position':{p:{} for p in positions},'cross_position':{},'within_category':{p:{} for p in positions},'across_category':{p:{} for p in positions}}
    within_refs = ('underlying_backness','underlying_height','input_acoustics','target_acoustics')
    cross_refs = ('underlying_backness','underlying_height','surface_backness')
    acoustic_refs = ('input_acoustics','target_acoustics')
    feature_refs = ('underlying_backness','underlying_height')
    for name,matrix in _reference_rdms(group,metric):
        if name in cross_refs:
            references['cross_position'][name] = _rank_values(matrix[:n,n:].ravel())
        for position,layout in positions.items():
            values = matrix[layout['slice'],layout['slice']][upper]
            if name in within_refs:references['within_position'][position][name] = _rank_values(values)
            if name in feature_refs:references['across_category'][position][name] = _rank_values(values[layout['different']])
            if name in acoustic_refs:references['within_category'][position][name] = {vowel:_rank_values(values[mask]) for vowel,mask in layout['vowels'].items()}
    result = {}
    for stage in STAGES:
        result[stage] = {'within_position':{p:{} for p in positions},'cross_position':{},'within_category':{p:{} for p in positions},
                         'within_category_average':{p:{} for p in positions},'across_category':{p:{} for p in positions},'neural':{}}
        neural = {p:{} for p in positions}
        for name in RSA_REPRESENTATIONS:
            matrix = _joint_rdm(_rsa_values(group,stage,name),metric)
            cross_rank = _rank_values(matrix[:n,n:].ravel())
            result[stage]['cross_position'][name] = {ref:_rsa_correlation(cross_rank,rank,2*n,words=n) for ref,rank in references['cross_position'].items()}
            for position,layout in positions.items():
                values = matrix[layout['slice'],layout['slice']][upper]
                rank = _rank_values(values)
                neural[position][name] = rank
                result[stage]['within_position'][position][name] = {ref:_rsa_correlation(rank,r,n) for ref,r in references['within_position'][position].items()}
                across = _rank_values(values[layout['different']])
                result[stage]['across_category'][position][name] = {ref:_rsa_correlation(across,r,n) for ref,r in references['across_category'][position].items()}
                within = {vowel:{} for vowel in layout['vowels']}
                for vowel,mask in layout['vowels'].items():
                    vowel_rank = _rank_values(values[mask])
                    for ref,ranks in references['within_category'][position].items():
                        within[vowel][ref] = _rsa_correlation(vowel_rank,ranks[vowel],layout['counts'][vowel])
                result[stage]['within_category'][position][name] = within
                result[stage]['within_category_average'][position][name] = {ref:_vowel_average({vowel:scores[ref] for vowel,scores in within.items()}) for ref in acoustic_refs}
        for position,ranks in neural.items():
            result[stage]['neural'][position] = {first:{second:_rsa_correlation(ranks[first],ranks[second],n) for second in RSA_REPRESENTATIONS} for first in RSA_REPRESENTATIONS}
    return result


def _rsa_cross_pair(left, right, metric="euclidean"):
    _check_inputs(left['info'],right['info'])
    rows,n,upper,positions = _joint_layout(left)
    other,other_n,_,_ = _joint_layout(right)
    if [(r['key'],r['position']) for r in rows]!=[(r['key'],r['position']) for r in other]:
        raise ValueError('Cross-model RSA requires identically ordered joint tokens')
    result = {}
    for stage in STAGES:
        result[stage] = {}
        ranks = {position:[{},{}] for position in positions}
        for index,group in enumerate((left,right)):
            for name in RSA_REPRESENTATIONS:
                matrix = _joint_rdm(_rsa_values(group,stage,name),metric)
                for position,layout in positions.items():
                    ranks[position][index][name] = _rank_values(matrix[layout['slice'],layout['slice']][upper])
        for position,(first_model,second_model) in ranks.items():
            result[stage][position] = {first:{second:_rsa_correlation(first_model[first],second_model[second],n) for second in RSA_REPRESENTATIONS} for first in RSA_REPRESENTATIONS}
    return result



def _prepare_rsa(groups, archive_dir, metric="euclidean"):
    version = RSA_VERSION+'_'+metric
    suffix = '' if metric=='euclidean' else '.cosine'
    for group in groups:
        tokens = [(group['info']['rows'][i]['key'],group['info']['rows'][i]['position']) for i in group['selected']]
        signature = hashlib.sha256(json.dumps([version,group['hash'],tokens]).encode()).hexdigest()
        def compute(group=group):
            print(f"RSA {metric} {group['info']['architecture']} / {group['info']['condition']} / run {group['info']['run']}",flush=True)
            return _rsa_group(group,metric)
        group['rsa'] = _cached_scores(group['path'].with_suffix(suffix+'.rsa.json'),signature,compute)
    pairs = []
    for left in groups:
        if left['info']['architecture']!='t1':continue
        for right in groups:
            if right['info']['architecture']!='t2' or _setting(left['info'])!=_setting(right['info']) or any(left['info'][k]!=right['info'][k] for k in ('condition','run')):continue
            tokens = [(left['info']['rows'][i]['key'],left['info']['rows'][i]['position']) for i in left['selected']]
            signature = hashlib.sha256(json.dumps([version,left['hash'],right['hash'],tokens]).encode()).hexdigest()
            identity = hashlib.sha256((left['path'].stem+right['path'].stem).encode()).hexdigest()[:20]
            scores = _cached_scores(Path(archive_dir)/(identity+suffix+'.cross_rsa.json'),signature,lambda:_rsa_cross_pair(left,right,metric))
            pairs.append({'setting':_setting(left['info']),'condition':left['info']['condition'],'run':left['info']['run'],
                          'label':f"{left['info']['trial']} ↔ {right['info']['trial']} / run {left['info']['run']}",'scores':scores})
    return pairs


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


def _reference_specs():
    within = ('underlying_backness','underlying_height','input_acoustics','target_acoustics')
    acoustic = ('input_acoustics','target_acoustics')
    features = ('underlying_backness','underlying_height')
    return [('within_position',p,f'Within position · {p}',within) for p in ('V1','V2')]+[
        ('cross_position',None,'Across position · V1–V2',('underlying_backness','underlying_height','surface_backness'))]+[
        ('within_category',p,f'Within phoneme category · {p}',acoustic) for p in ('V1','V2')]+[
        ('across_category',p,f'Across phoneme categories · {p}',features) for p in ('V1','V2')]


def _reference_score(group,stage,family,position,name,reference,vowel=None):
    scores = group['rsa'][stage]
    if family=='cross_position':return scores[family][name][reference]
    if family=='within_category':
        if vowel is None:return scores['within_category_average'][position][name][reference]
        return scores[family][position][name].get(vowel,{}).get(reference,{'rho':None,'stimuli':0,'pairs':0,'words':0})
    return scores[family][position][name][reference]


def _reference_stats(groups,stage,family,position,name,reference,vowel=None):
    items = [(f"{g['info']['trial']} / run {g['info']['run']}",_reference_score(g,stage,family,position,name,reference,vowel)) for g in groups]
    stats = _aggregate([(label,item['rho']) for label,item in items])
    details = []
    for label,item in items:
        text = f"{label}: {item['words']} words, {item['stimuli']} tokens, {item['pairs']} pairs"
        if 'vowels_used' in item:text += f", {item['vowels_used']}/{item['vowels_total']} vowels ({', '.join(item['vowels'])})"
        details.append(text)
    stats['details'] += '; '+'; '.join(details)
    return stats


def _reference_plots(groups,prefix,stage):
    plots = []
    for family,position,title,references in _reference_specs():
        rows = (len(references)+1)//2
        specs = [[{},{}] for _ in range(rows)]
        if len(references)%2:specs[-1][-1]=None
        figure = make_subplots(rows=rows,cols=2,specs=specs,subplot_titles=[RSA_REFERENCES[ref] for ref in references],
                               horizontal_spacing=.12,vertical_spacing=.35 if rows>1 else .1)
        for panel,reference in enumerate(references):
            for architecture,dash in (('t1','solid'),('t2','dash')):
                for condition,color in CONDITION_COLORS.items():
                    matched = [g for g in groups if g['info']['architecture']==architecture and g['info']['condition']==condition]
                    if not matched:continue
                    if family=='within_category':
                        vowels = sorted({vowel for g in matched for vowel in g['rsa'][stage][family][position]['encoder_l2']})
                        for vowel in vowels:
                            stats = [_reference_stats(matched,stage,family,position,name,reference,vowel) for name in RSA_REPRESENTATIONS]
                            trace = _rsa_line(stats,f'/{vowel}/ · {condition} · {architecture.upper()}',color,dash,False)
                            trace.opacity=.2
                            trace.legendgroup=f'{condition} · {architecture.upper()}'
                            figure.add_trace(trace,row=panel//2+1,col=panel%2+1)
                    stats = [_reference_stats(matched,stage,family,position,name,reference) for name in RSA_REPRESENTATIONS]
                    label = f'{condition} · {architecture.upper()}'+(' · vowel average' if family=='within_category' else '')
                    trace = _rsa_line(stats,label,color,dash,panel==0)
                    if family=='within_category':trace.line.width=3
                    trace.legendgroup=f'{condition} · {architecture.upper()}'
                    figure.add_trace(trace,row=panel//2+1,col=panel%2+1)
        figure.update_yaxes(range=[-1.05,1.05],title_text='Spearman rho',tickvals=[-1,-.5,0,.5,1])
        figure.update_xaxes(tickangle=-35,tickfont=dict(size=10),categoryorder='array',categoryarray=list(RSA_REPRESENTATIONS.values()))
        suffix = position or 'V1-V2'
        plots.append(_plot_html(figure,f'{title} RSA · {STAGES[stage]}',f'{prefix}{stage}-{family}-{suffix}',height=1250 if rows>1 else 800))
    return plots


def _rsa_line(stats,label,color,dash,legend):
    return go.Scatter(x=list(RSA_REPRESENTATIONS.values()),y=[item['mean'] for item in stats],mode='lines+markers',
                      name=label,legendgroup=label,showlegend=legend,line=dict(color=color,dash=dash),connectgaps=False,
                      error_y=dict(type='data',array=[item['sd'] for item in stats],visible=True),
                      customdata=[[item['runs'],item['total'],html.escape(item['details'])] for item in stats],
                      hovertemplate='%{x}<br>Mean rho: %{y:.3f}<br>Estimable runs: %{customdata[0]} / %{customdata[1]}<br>%{customdata[2]}<extra>%{fullData.name}</extra>')


def _neural_plot(groups,pairs,prefix,stage):
    rows = [(position,condition) for position in ('V1','V2') for condition in CONDITION_COLORS]
    comparisons = [('t1','t1'),('t2','t2'),('t1','t2')]
    titles = [f'{position} · {condition} · {left.upper()}–{right.upper()}' for position,condition in rows for left,right in comparisons]
    figure = make_subplots(rows=4,cols=3,subplot_titles=titles,horizontal_spacing=.19,vertical_spacing=.17)
    for row,(position,condition) in enumerate(rows,1):
        for column,(left,right) in enumerate(comparisons,1):
            means,hover = [],[]
            for first in RSA_REPRESENTATIONS:
                values = []
                for second in RSA_REPRESENTATIONS:
                    if left==right:
                        items = [(f"{g['info']['trial']} / run {g['info']['run']}",g['rsa'][stage]['neural'][position][first][second])
                                 for g in groups if g['info']['architecture']==left and g['info']['condition']==condition]
                    else:
                        items = [(pair['label'],pair['scores'][stage][position][first][second]) for pair in pairs if pair['condition']==condition]
                    values.append(_rsa_average(items))
                means.append([item[0] for item in values]);hover.append([item[1] for item in values])
            _rsa_heatmap(figure,means,hover,list(RSA_REPRESENTATIONS.values()),list(RSA_REPRESENTATIONS.values()),row,column)
            figure.update_xaxes(tickfont=dict(size=8),tickangle=-70,title_text=f'{right.upper()} representation',title_font=dict(size=9),row=row,col=column)
            figure.update_yaxes(tickfont=dict(size=8),title_text=f'{left.upper()} representation',title_font=dict(size=9),row=row,col=column)
    figure.update_traces(textfont=dict(size=8))
    return '<section>'+_rsa_figure_html(figure,f'Neural-to-neural RSA · {STAGES[stage]}',f'{prefix}{stage}-neural',2700)+'</section>'


def _rsa_section(groups,pairs,prefix,metric="euclidean"):
    intro = f"""<h2>RSA – {metric.capitalize()}</h2><p>Each representation and reference uses one joint token RDM: first all V1 tokens, then all V2 tokens in matched word order.
The diagonal blocks contain within-position distances; the off-diagonal blocks contain cross-position distances.
RSA represents five neural components plus model-generated postnet acoustics. References are underlying backness/height, gold target-surface backness, input acoustics and gold target acoustics.
Gold target and generated acoustic vectors use reference target vowel intervals; input vectors use source intervals. Generated outputs use teacher forcing off, separately for each stage.</p>
<p>Within-position RSA uses unique upper-triangle pairs in V1 or V2 and four references: underlying backness/height and input/target acoustics.
Cross-position RSA uses the complete V1–V2 block, including matching-word pairs and both same/different phoneme categories, against underlying backness/height and target-surface backness.
The transposed V2–V1 block gives identical correlations and is not counted twice.</p>
<p>Within-category RSA uses within-position pairs separately for each underlying phoneme identity and compares input/target acoustics.
Faint curves show individual vowel means and SDs across runs; hover identifies the vowel. Full-opacity curves show an equal-weight mean across estimable vowels within each run, followed by mean ±1 sample SD across runs.
Undefined vowel correlations are omitted and contributing counts are reported. Across-category RSA pools all different-phoneme pairs within one position into one correlation against underlying backness/height.</p>
<p>Every point averages correlations across runs separately by model, condition and training stage; conditions are never averaged together.
Correlations use Spearman ranks over the selected distance entries. At least three distance entries and nonconstant distances are required.
All seven reference-comparison figures have independent before/after controls. Neural-to-neural RSA retains only V1/V2 within-position comparisons in 6×6 heatmaps, with the same stage controls.</p>
<p>A word is included only when both vowel tokens and all required references/representations are valid across stages and matched models/conditions.
Cosine additionally excludes zero vectors, checking encoder validity after concatenating directions. No pair is removed because its vowels share a word or phoneme category in cross-position RSA.</p>"""
    lines = [f"{g['info']['architecture']} / {g['info']['trial']} / {g['info']['condition']} / run {g['info']['run']}: {g['rsa_exclusions']['included_words']} included words; {g['rsa_exclusions']['direct_words']} invalid/incomplete words in this run; {g['rsa_exclusions']['excluded_words']} excluded after matching" for g in groups]
    intro += '<details><summary>Joint-token inclusion and exclusions</summary><pre>'+html.escape('\n'.join(lines) or 'None')+'</pre></details>'
    plots = []
    references = {stage:_reference_plots(groups,prefix,stage) for stage in STAGES}
    for index,(family,position,_,_) in enumerate(_reference_specs()):
        plots.append(_stage_tabs({stage:references[stage][index] for stage in STAGES},f'{prefix}{family}-{position or "cross"}-'))
    plots.append(_stage_tabs({stage:_neural_plot(groups,pairs,prefix,stage) for stage in STAGES},f'{prefix}neural-'))
    return intro+''.join(plots)


def write_report(archive_dir, report_file):
    """Build setting-separated logistic regression and RSA plots."""
    groups, pending = [], []
    for path in sorted(Path(archive_dir).glob("*.npz")):
        with np.load(path, allow_pickle=False) as saved:
            info = json.loads(str(saved["metadata"].item()))
            if info.get("schema") != SCHEMA:
                continue
            if any(f'{stage}__generated_output' not in saved.files for stage in STAGES) or 'target_acoustics' not in saved.files or any('surface_backness' not in row for row in info.get('rows',[])):
                pending.append(f"{info['architecture']} / {info['trial']} / {info['condition']} / run {info['run']}")
                continue
            arrays = {name: saved[name].copy() for name in saved.files if name != "metadata"}
        groups.append({"info": info, "arrays": arrays, "path": path, "hash": hashlib.sha256(path.read_bytes()).hexdigest()})
    raw_runs = _prepare_scores(groups, archive_dir)
    euclidean_groups = _rsa_groups(groups,'euclidean')
    rsa_pairs = _prepare_rsa(euclidean_groups,archive_dir)
    cosine_groups = _rsa_groups(groups,'cosine')
    cosine_pairs = _prepare_rsa(cosine_groups,archive_dir,'cosine')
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
        euclidean = _rsa_section([g for g in euclidean_groups if _setting(g['info'])==setting], pairs, f"setting-{index}-rsa-euclidean-")
        cosine = _rsa_section([group for group in cosine_groups if _setting(group['info']) == setting],
                              [pair for pair in cosine_pairs if pair['setting'] == setting], f"setting-{index}-rsa-cosine-", 'cosine')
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
                        f'<div data-analysis="rsa-euclidean" hidden>{euclidean}</div>'
                        f'<div data-analysis="rsa-cosine" hidden>{cosine}</div>'
                        f'{table}'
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
<label>Analysis <select id="analysis-type"><option value="vowels">Vowel-interval regression</option>
<option value="timeline">Word-timeline regression</option>
<option value="rsa-euclidean">RSA – Euclidean</option><option value="rsa-cosine">RSA – Cosine</option></select></label>
<details open><summary>Analysis notes</summary>
<p><strong>Models and representations.</strong> Analyses use test-set stimuli evaluated without text or audio teacher forcing at epoch −1 and the final training epoch.
The five neural representations are encoder layer 2 with forward/backward outputs concatenated, decoder attention context, decoder LSTM hidden output,
synthesizer context/upsampling, and synthesizer LSTM layer 2 hidden output. RSA also includes model-generated postnet acoustics as a sixth representation.
Input and encoder vowel vectors use reference source intervals; synthesizer, generated-acoustic and gold target-acoustic vectors use reference target intervals.
Decoder vowel vectors use reference target phoneme positions. Reference locations need not coincide with the activity of an untrained model.</p>
<p><strong>Vowel-interval regression.</strong> Logistic regression predicts underlying V1/V2 backness and height from V1 or V2 vowel vectors.
Four figures cover V1→V1, V1→V2, V2→V1 and V2→V2, with backness on the left and height on the right.
Same-vowel predictions assess segmental information; cross-vowel predictions assess contextual information accessible to the classifier.
Each task uses five-fold word-type cross-validation, training-fold standardization and L2 logistic regression (C=1, balanced class weights).
Balanced accuracy is calculated from pooled held-out predictions. Initial and final models share each plot at 35% and 100% opacity; the raw-input baseline is gray dotted.</p>
<p><strong>Word-timeline regression.</strong> Separate classifiers predict the same four underlying features at each timestep, separately for each word structure.
Acoustic sequences exclude padding and are interpolated to 21 normalized positions. Decoder sequences use phoneme positions, displayed at equal-slot centers.
Gray grid lines mark schematic phoneme slots rather than measured acoustic boundaries.
Each figure has five representation rows and six columns: backness [raw input, V1, V2], then height [raw input, V1, V2].
Raw-input curves use solid V1 and dashed V2 gray lines. Each figure has its own before/after-training selection; shading shows ±1 sample SD across runs.</p>
<p><strong>RSA measures.</strong> The Euclidean and cosine pages compare token-pair distances using Spearman correlation.
Joint token RDMs order all V1 tokens first and all V2 tokens second, in matched word order.
References encode underlying backness, underlying height, gold target-surface backness, input acoustics and gold target acoustics.
Feature distances are 0 for matching values and 1 for different values. Acoustic references use mean dB mel spectra over the corresponding vowel intervals.</p>
<p><strong>Within-position and across-position RSA.</strong> Within-position comparisons use unique pairs within V1 or V2 against underlying backness/height and input/target acoustics.
Across-position comparisons use every V1–V2 distance, including matching-word pairs and both same/different phoneme categories, against underlying backness/height and target-surface backness.
The transposed V2–V1 block gives the same correlations. These comparisons have two within-position figures and one across-position figure.</p>
<p><strong>Within-category and across-category RSA.</strong> Categories are individual underlying phoneme identities.
Within-category comparisons use same-phoneme pairs within one vowel position against input/target acoustics, with a separate correlation for each phoneme.
Faint curves show each vowel's mean and SD across runs. Full-opacity curves show an unweighted mean of estimable vowel correlations within each run, followed by mean ±1 sample SD across runs.
Undefined vowel correlations are omitted and contributing counts are reported.
Across-category comparisons pool all different-phoneme pairs within one position into one correlation against underlying backness/height.
Both category analyses have separate V1 and V2 figures.</p>
<p><strong>Neural-to-neural RSA.</strong> Heatmaps compare all 6×6 representation pairs within T1, within T2 and between T1/T2, separately for V1/V2 and condition.
Heatmap cells show run-averaged correlations to two decimal places. All RSA figures have independent before/after-training selections.
Line-plot error bars show ±1 sample SD across runs; hover text reports estimates and contributing counts. Constant distances or fewer than three distance entries produce blank scores.</p>
<p><strong>Conditions, averaging and inclusion.</strong> Harmony is red (#D53E4F), disharmony is blue (#3288BD); model curves use solid T1 and dashed T2 lines.
Scores are averaged across runs separately for each model, condition, setting and selected stage; conditions are never averaged together.
Regression error bars show ±1 sample SD when at least two run scores are available. Missing scores are blank.
Language/property/direction settings are separate, and corresponding runs use matched stimuli and classifier folds.
Segmentation errors or invalid vectors exclude affected words from matching comparisons. RSA requires both vowel tokens of a word to be valid across required representations, references and stages;
cosine additionally excludes zero vectors, checking encoder validity after concatenating directions. Inclusion and exclusion counts are reported.</p></details>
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
        sections.append("<p>No complete results yet. Rerun interpretability mode to extract gold target acoustics, surface labels and generated acoustics from both final and epoch −1 models.</p>")
    if pending:
        notice = '<p>Gold target acoustics, target-surface labels or generated acoustics are missing for these cached runs. Rerun interpretability mode with the epoch −1 and final model files to include them. Rebuilding HTML alone cannot extract predictions.</p><pre>' + html.escape('\n'.join(pending)) + '</pre>'
        sections.insert(0, notice)
    document = document.replace("__OPTIONS__", "".join(options)).replace("__PLOTLY__", get_plotlyjs()).replace("__SECTIONS__", "".join(sections))
    Path(report_file).parent.mkdir(parents=True, exist_ok=True)
    Path(report_file).write_text(document, encoding="utf-8")


def rebuild_report(report_file=None):
    """Rebuild the four analysis pages from cached initial/final vectors and scores."""
    report_file = Path(hp.interpretability_report if report_file is None else report_file).resolve()
    write_report(report_file.parent / (report_file.stem + "_vowels_data"), report_file)
    return str(report_file)
