"""Extract vowel representations and calculate logistic regression and RSA."""

import hashlib
import json
import os
import warnings

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import Subset

import hyper_params as hp


SCHEMA = "vowel_classification_v4_timeline"
ACOUS_STEPS = 21
EXTRACTED_REPRS = {
    "encoder_l2_forward": "Encoder layer 2 · forward",
    "encoder_l2_backward": "Encoder layer 2 · backward",
    "decoder_context": "Decoder attention context",
    "decoder_l1": "Decoder LSTM layer 1",
    "synthesizer_input": "Synthesizer context / upsampled representation",
    "synthesizer_l2": "Synthesizer LSTM layer 2",
}
REGRESSION_REPRS = {
    "encoder_l2": "Encoder layer 2 · forward + backward",
    "decoder_context": EXTRACTED_REPRS["decoder_context"],
    "decoder_l1": EXTRACTED_REPRS["decoder_l1"],
    "synthesizer_input": EXTRACTED_REPRS["synthesizer_input"],
    "synthesizer_l2": EXTRACTED_REPRS["synthesizer_l2"],
}
RSA_REPRS = {**REGRESSION_REPRS, "generated_output": "Model output acoustics"}
TARGET_FEATURES = ("V1_backness", "V1_height", "V2_backness", "V2_height")
CLASSIFICATION_TASKS = {
    f"{source}_to_{target}_{feature}": f"{source} representation → underlying {target} {feature}"
    for source in ("V1", "V2") for target in ("V1", "V2") for feature in ("backness", "height")
}
CONDITION_COLORS = {"harmony": "#D53E4F", "disharmony": "#3288BD"}
STAGES = {"initial": "Before training", "final": "After training"}


RSA_REFERENCES = {
    "underlying_backness": "Underlying backness",
    "underlying_height": "Underlying height",
    "input_acoustics": "Input acoustics",
    "target_acoustics": "Gold target acoustics",
}


def _classification_split(recorder, indices):
    words = [recorder.dataset.annotations.iloc[index].ur_string for index in indices]
    unique_words = sorted(set(words))
    features = {}

    for word in unique_words:
        vowels = [char for char in word if char in recorder.language.vowel]
        features[word] = [
            recorder.language.vowel[vowel][feature]
            for vowel in vowels for feature in (0, 1)
        ]

    eligible_words = unique_words
    labels = {}
    targets = np.full((len(words), 4), -1, dtype=int)

    for task_index, task in enumerate(TARGET_FEATURES):
        classes = sorted({features[word][task_index] for word in eligible_words})
        labels[task] = classes
        lookup = {label: i for i, label in enumerate(classes)}
        for i, word in enumerate(words):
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
            steps = len(structure) if decoder else ACOUS_STEPS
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
    destination = np.linspace(0, 1, ACOUS_STEPS)
    return np.column_stack([np.interp(destination, source, sequence[:, dimension])
                            for dimension in range(sequence.shape[1])]).astype(np.float32)


def _pool_interval(sequence, interval, acous_mask):
    start, end, _ = interval
    if not (np.isfinite(start) and np.isfinite(end) and 0 <= start < end):
        raise ValueError(f"Invalid vowel interval: {interval}")

    left = int(round(start * hp.sample_rate / hp.hop_length))
    right = int(round(end * hp.sample_rate / hp.hop_length))
    right = max(left + 1, right)
    if left >= len(sequence) or right > len(sequence):
        raise ValueError(f"Vowel interval exceeds the acoustic window: {interval}")

    selected = acous_mask[left:right]

    return sequence[left:right][selected].mean(dim=0).numpy()


def neural_repr_setting(info):
    return info["language"], info["property"], info["direction"]


def check_neural_repr_inputs(left, right):
    if sorted(item["key"] for item in left["inputs"]) != sorted(item["key"] for item in right["inputs"]):
        raise ValueError(f"Input test stimuli do not match for {neural_repr_setting(left)}, run {left['run']}: "
                         f"{left['architecture']} / {left['condition']} versus {right['architecture']} / {right['condition']}")
    if left["split"]["split_id"] != right["split"]["split_id"]:
        raise ValueError(f"Classifier word folds do not match for {neural_repr_setting(left)}, run {left['run']}")


def _capture_hooks(model, captures):
    encoder = model.encoder.rnn

    def encoder_hook(module, args, output):
        forward, backward = output[0].split(encoder.hidden_size, dim=2)
        captures["encoder_l2_forward"].append(forward.transpose(0, 1).detach().cpu().clone())
        captures["encoder_l2_backward"].append(backward.transpose(0, 1).detach().cpu().clone())

    def decoder_hook(module, args, output):
        captures["decoder_l1"].append(output[1][0][0].unsqueeze(1).detach().cpu().clone())

    def synthesizer_hook(module, args, output):
        captures["synthesizer_l2"].append(output[1][0][-1].unsqueeze(1).detach().cpu().clone())

    def context_hook(module, args, output):
        captures["decoder_context"].append(output[0].transpose(0, 1).detach().cpu().clone())

    def conditioning_hook(module, args, output):
        value = output[0] if hasattr(model, "gaussian_upsample") else output[0].transpose(0, 1)
        captures["synthesizer_input"].append(value.detach().cpu().clone())

    attention = model.attention if hasattr(model, "gaussian_upsample") else model.single_attention
    conditioning = model.gaussian_upsample if hasattr(model, "gaussian_upsample") else model.multi_attention

    return [encoder.register_forward_hook(encoder_hook), model.decoder.rnn.register_forward_hook(decoder_hook),
            model.synthesizer.rnn.register_forward_hook(synthesizer_hook), attention.register_forward_hook(context_hook),
            conditioning.register_forward_hook(conditioning_hook)]


def prepare_neural_repr(recorder, dataset):
    """Build stimulus identities, underlying targets and classification folds."""

    # Resolve test indices in the recorder's dataset.
    indices = np.arange(len(dataset))

    while isinstance(dataset, Subset):
        indices = np.asarray(dataset.indices)[indices]
        dataset = dataset.dataset

    if dataset is not recorder.dataset:
        raise ValueError("The evaluation loader must reference the recorder's dataset")

    indices = indices.tolist()

    # Record the identity and word structure of each test stimulus.
    inputs = []

    for test_index, index in enumerate(indices):
        row = recorder.dataset.annotations.iloc[index]
        identity = json.dumps([str(row.ur_var), str(row.ur_string)], ensure_ascii=False)
        inputs.append({"key": identity + "#0", "test_index": test_index,
                       "dataset_index": index, "ur": str(row.ur_string), "source": str(row.ur_var),
                       "structure": "".join("V" if char in recorder.language.vowel else "C" for char in row.ur_string)})

    targets, folds, split = _classification_split(recorder, indices)

    return dict(indices=indices, inputs=inputs, targets=targets, folds=folds, split=split)


def extract_neural_repr(model, recorder, eval_dataloader, test_info, intervals):
    """Extract vowel vectors and word timelines from the currently loaded model."""
    indices, inputs = test_info['indices'], test_info['inputs']
    captures = {name: [] for name in EXTRACTED_REPRS}
    vectors = {name: [] for name in (*EXTRACTED_REPRS, "raw_input", "generated_output", "target_acoustics")}
    rows, skipped, dimensions, timelines = [], {}, {}, {}
    text_steps = max(len(recorder.dataset.annotations.iloc[index].sr_string) for index in indices)
    handles = _capture_hooks(model, captures)
    offset = 0

    try:
        with torch.no_grad():
            for input, n_items in eval_dataloader:
                for values in captures.values():
                    values.clear()
                predictions = model(input, 0.0, 0.0)
                generated = predictions[2].detach().cpu()[:, 0].transpose(1, 2)
                sequences = {name: torch.cat(values, dim=1) for name, values in captures.items()}
                dimensions.update({name: value.shape[-1] for name, value in sequences.items()})
                if not timelines:
                    timelines = {name: np.full((len(indices), text_steps if name.startswith("decoder") else ACOUS_STEPS, value.shape[-1]),
                                               np.nan, dtype=np.float32) for name, value in sequences.items()}
                    timelines["raw_input"] = np.full((len(indices), ACOUS_STEPS, recorder.dataset.n_mels), np.nan, dtype=np.float32)
                source_mask = input[1].detach().cpu().ne(-100).any(dim=2).squeeze(1)
                target_mask = input[3].detach().cpu().ne(-100).any(dim=2).squeeze(1)
                for item in range(n_items):
                    test_index = offset + item
                    row_index = indices[test_index]
                    row = recorder.dataset.annotations.iloc[row_index]
                    key = inputs[test_index]["key"]
                    try:
                        underlying = [char for char in row.ur_string if char in recorder.language.vowel]
                        positions = [i for i, char in enumerate(row.sr_string) if char in recorder.language.vowel]

                        # Read and validate source and target vowel intervals.
                        references = []
                        for side in ('ur', 'sr'):
                            textgrid_file = os.path.join(hp.audio_root, recorder.lang_name+'_segmented', row[f'{side}_var']+'.TextGrid')
                            if textgrid_file not in intervals:
                                intervals[textgrid_file] = recorder.read_vowel_intervals(textgrid_file)
                            reference = intervals[textgrid_file]
                            expected = [char for char in row[f'{side}_string'] if char in recorder.language.vowel]
                            if len(reference)!=2 or recorder.validate_vowel_label([item[2] for item in reference], row[f'{side}_string'])!=expected:
                                raise ValueError(f"Vowel intervals do not match {row[f'{side}_string']} in {textgrid_file}")
                            references.append(reference)
                        source_intervals, target_intervals = references
                        trajectory = {}
                        for name, sequence in sequences.items():
                            if name.startswith("decoder"):
                                trajectory[name] = sequence[item, :len(row.sr_string)].numpy()
                                if not np.isfinite(trajectory[name]).all():
                                    raise ValueError("Non-finite decoder timeline")
                            else:
                                mask = source_mask[item] if name.startswith("encoder") else target_mask[item]
                                trajectory[name] = _normalize_sequence(sequence[item][mask].numpy())
                        trajectory["raw_input"] = _normalize_sequence(
                            input[1][item, 0].detach().cpu().transpose(0, 1)[source_mask[item]].numpy())
                        pooled = []
                        for vowel_index, position in enumerate(positions):
                            values = {}
                            for name, sequence in sequences.items():
                                if name.startswith("decoder"):
                                    values[name] = sequence[item, position].numpy()
                                else:
                                    source = name.startswith("encoder")
                                    interval = source_intervals[vowel_index] if source else target_intervals[vowel_index]
                                    mask = source_mask[item] if source else target_mask[item]
                                    values[name] = _pool_interval(sequence[item], interval, mask)
                            values["raw_input"] = _pool_interval(input[1][item, 0].detach().cpu().transpose(0, 1),
                                                                source_intervals[vowel_index], source_mask[item])
                            values["generated_output"] = _pool_interval(generated[item], target_intervals[vowel_index], target_mask[item])
                            values["target_acoustics"] = _pool_interval(input[3][item, 0].detach().cpu().transpose(0, 1), target_intervals[vowel_index], target_mask[item])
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
                offset += n_items
    finally:
        for handle in handles:
            handle.remove()

    dimensions["raw_input"] = recorder.dataset.n_mels
    dimensions["generated_output"] = recorder.dataset.n_mels
    dimensions["target_acoustics"] = recorder.dataset.n_mels
    arrays = {name: np.stack(values).astype(np.float32) if values else np.empty((0, dimensions[name]), dtype=np.float32)
              for name, values in vectors.items()}

    return dict(arrays=arrays, rows=rows, skipped=skipped, timelines=timelines)


def _regression_vectors(arrays, stage, indices, timeline=False):
    prefix = f"{stage}__timeline__" if timeline else f"{stage}__"
    return {name: np.concatenate((arrays[prefix+'encoder_l2_forward'][indices], arrays[prefix+'encoder_l2_backward'][indices]), axis=-1)
            if name=='encoder_l2' else arrays[prefix+name][indices] for name in REGRESSION_REPRS}


def _analyze_regression(groups):
    buckets = {}

    for group in groups:
        info = group["info"]
        buckets.setdefault((*neural_repr_setting(info), info["run"]), []).append(group)

    raw_runs = []

    for key, matched in buckets.items():
        reference = matched[0]
        for group in matched[1:]:
            check_neural_repr_inputs(reference["info"], group["info"])
        common = set.intersection(*({row["key"] for row in group["info"]["rows"]} for group in matched))
        for group in matched:
            info = group["info"]
            selected = sorted((i for i, row in enumerate(info["rows"]) if row["key"] in common),
                              key=lambda i: (info["rows"][i]["key"], info["rows"][i]["position"]))
            rows = [info["rows"][i] for i in selected]
            group["selected"] = selected
            group["matched_words"] = len(common)
            group["excluded_keys"] = sorted({item["key"] for item in info["inputs"]} - common)

            word_indices = np.array(sorted((item["test_index"] for item in info["inputs"] if item["key"] in common),
                                           key=lambda i: info["inputs"][i]["key"]), dtype=int)
            words = [info["inputs"][i] for i in word_indices]
            group["word_indices"] = word_indices

            # Fit vowel-interval and timeline classifiers for each model stage.
            group["scores"], group["timeline_scores"] = {}, {}
            for stage in STAGES:
                group["scores"][stage] = _classify_vowels(
                    _regression_vectors(group['arrays'], stage, selected), rows,
                    group['arrays']['targets'], group['arrays']['folds'], info['seed'])
                group["timeline_scores"][stage] = _classify_timelines(
                    _regression_vectors(group['arrays'], stage, word_indices, timeline=True), words,
                    group['arrays']['targets'][word_indices], group['arrays']['folds'][word_indices], info['seed'])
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

        # Fit the shared input-acoustic classifiers.
        raw_scores = {
            "vowels": _classify_vowels(
                {"raw_input": raw}, [reference["info"]["rows"][i] for i in selected],
                reference["arrays"]["targets"], reference["arrays"]["folds"], reference["info"]["seed"],
            )["raw_input"],
            "timeline": _classify_timelines(
                {"raw_input": raw_timeline}, [reference["info"]["inputs"][i] for i in word_indices],
                reference["arrays"]["targets"][word_indices], reference["arrays"]["folds"][word_indices], reference["info"]["seed"],
            ),
        }
        raw_runs.append({"setting": key[:3], "run": key[3], "scores": raw_scores["vowels"],
                         "timeline_scores": raw_scores["timeline"], "matched_words": len(common)})

    return raw_runs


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
                               group['arrays'][f'{stage}__encoder_l2_backward'][group['selected']]), axis=-1)
    key = name if name in ('raw_input', 'target_acoustics') else f'{stage}__{name}'
    return group['arrays'][key][group['selected']]


def _select_rsa_tokens(groups, metric="euclidean"):
    copies, buckets = [], {}

    for group in groups:
        view = dict(group)
        rows = group['info']['rows']
        by_position = {position: {rows[i]['key']: i for i in group['selected'] if rows[i]['position']==position} for position in ('V1', 'V2')}
        complete = set(by_position['V1']) & set(by_position['V2'])
        all_keys = {rows[i]['key'] for i in group['selected']}
        invalid = all_keys-complete
        for stage, name in [('final', 'raw_input'), ('final', 'target_acoustics')]+[(stage, name) for stage in STAGES for name in RSA_REPRS]:
            values = _rsa_values(group, stage, name)
            valid = np.isfinite(values).all(axis=1)
            invalid.update(rows[group['selected'][i]]['key'] for i in np.flatnonzero(~valid))
        invalid.update(rows[i]['key'] for i in group['selected'] if rows[i].get('surface_backness') is None)
        view['rsa_exclusions'] = {'direct_words': len(invalid), 'available_words': len(all_keys)}
        buckets.setdefault((*neural_repr_setting(group['info']), group['info']['run']), []).append((view, by_position, complete-invalid))
        copies.append(view)

    for matched in buckets.values():
        common = set.intersection(*(keys for _, _, keys in matched))
        ordered = sorted(common)
        for view, positions, _ in matched:
            view['selected'] = [positions[position][key] for position in ('V1', 'V2') for key in ordered]
            view['rsa_exclusions'].update(included_words=len(ordered), excluded_words=view['rsa_exclusions']['available_words']-len(ordered))
        for condition in CONDITION_COLORS:
            peers = [view for view, _, _ in matched if view['info']['condition']==condition]
            for peer in peers[1:]:
                first = peers[0]
                left = _rsa_values(first, 'final', 'target_acoustics');right = _rsa_values(peer, 'final', 'target_acoustics')
                if left.shape!=right.shape or not np.allclose(left, right, rtol=1e-5, atol=1e-5):
                    raise ValueError('Gold target acoustics do not match across corresponding model runs')
                if [first['info']['rows'][i]['surface_backness'] for i in first['selected']] != [peer['info']['rows'][i]['surface_backness'] for i in peer['selected']]:
                    raise ValueError('Target surface backness does not match across corresponding model runs')

    return copies


def _rank_values(values):
    ranks = rankdata(values)
    if len(ranks):
        ranks -= ranks.mean()
    return ranks, float(np.linalg.norm(ranks))


def _rsa_correlation(left, right, count, pairs=None, words=None):
    pairs = len(left[0]) if pairs is None else pairs
    rho = None
    if pairs>=3 and left[1]>0 and right[1]>0:
        rho = float(np.clip(np.dot(left[0], right[0])/(left[1]*right[1]), -1, 1))
    return {'rho': rho, 'stimuli': count, 'pairs': pairs, 'words': count if words is None else words}


def _reference_rdms(group, metric):
    rows = [group['info']['rows'][i] for i in group['selected']]

    for name, values in (
        ('underlying_backness', _rsa_labels(group, rows, 'backness')),
        ('underlying_height', _rsa_labels(group, rows, 'height')),
    ):
        labels = np.array(values)
        yield name, (labels[:, None]!=labels[None, :]).astype(float)

    for name, representation in (('input_acoustics', 'raw_input'), ('target_acoustics', 'target_acoustics')):
        values = _rsa_values(group, 'final', representation)
        distances = cdist(values, values, metric=metric)
        np.fill_diagonal(distances, 0.)
        yield name, distances


def _vowel_average(scores):
    valid = {vowel: score for vowel, score in scores.items() if score['rho'] is not None}
    return {'rho': float(np.mean([score['rho'] for score in valid.values()])) if valid else None,
            'stimuli': sum(score['stimuli'] for score in valid.values()), 'words': sum(score['words'] for score in valid.values()),
            'pairs': sum(score['pairs'] for score in valid.values()), 'vowels_used': len(valid), 'vowels_total': len(scores), 'vowels': sorted(valid)}


def _rsa_group(group, metric="euclidean"):
    rows = [group['info']['rows'][i] for i in group['selected']]
    n = len(rows) // 2
    upper = np.triu_indices(n, 1)
    positions = {position: {'slice': slice(index*n, (index+1)*n)}
                 for index, position in enumerate(('V1', 'V2'))}
    feature_refs = ('underlying_backness', 'underlying_height')
    acoustic_refs = ('input_acoustics', 'target_acoustics')
    labels = {feature: np.array(_rsa_labels(group, rows, feature)) for feature in ('backness', 'height')}
    faithful = labels['backness'][n:]==np.array([row['surface_backness'] for row in rows[n:]])
    subsets = {'faithful': np.flatnonzero(faithful), 'alternating': np.flatnonzero(~faithful)}
    category_layouts = {}

    for position, indices in [('V1', np.arange(n))]+[('V2_'+status, n+indices) for status, indices in subsets.items()]:
        phones = np.array([rows[i]['vowel'] for i in indices])
        pairs = np.triu_indices(len(indices), 1)
        category_layouts[position] = {
            'indices': indices, 'pairs': pairs,
            'vowels': {vowel: (phones[pairs[0]]==vowel)&(phones[pairs[1]]==vowel) for vowel in sorted(set(phones.tolist()))},
            'counts': {vowel: int(np.sum(phones==vowel)) for vowel in set(phones.tolist())},
        }

    across_masks = {position: {
        'underlying_backness': labels['height'][layout['slice']][upper[0]]!=labels['height'][layout['slice']][upper[1]],
        'underlying_height': labels['backness'][layout['slice']][upper[0]]!=labels['backness'][layout['slice']][upper[1]],
    } for position, layout in positions.items()}
    references = {'within_position': {p: {} for p in positions}, 'cross_position': {status: {} for status in subsets},
                  'within_category': {p: {} for p in category_layouts}, 'across_category': {p: {} for p in positions}}

    for ref, matrix in _reference_rdms(group, metric):
        for position, layout in positions.items():
            values = matrix[layout['slice'], layout['slice']][upper]
            references['within_position'][position][ref] = _rank_values(values)
            if ref in feature_refs:
                references['across_category'][position][ref] = _rank_values(values[across_masks[position][ref]])
        if ref in feature_refs:
            for status, indices in subsets.items():
                references['cross_position'][status][ref] = _rank_values(matrix[np.ix_(indices, n+indices)].ravel())
        if ref in acoustic_refs:
            for position, layout in category_layouts.items():
                values = matrix[np.ix_(layout['indices'], layout['indices'])][layout['pairs']]
                references['within_category'][position][ref] = {vowel: _rank_values(values[mask]) for vowel, mask in layout['vowels'].items()}

    result = {}
    comparisons = [source+'_to_'+target for source in positions for target in positions]

    for stage in STAGES:
        result[stage] = {'within_position': {key: {} for key in comparisons}, 'cross_position': {status: {} for status in subsets},
                         'within_category': {p: {} for p in category_layouts}, 'within_category_average': {p: {} for p in category_layouts},
                         'across_category': {p: {} for p in positions}, 'neural': {}}
        neural = {p: {} for p in positions}
        for name in RSA_REPRS:
            values = _rsa_values(group, stage, name)
            matrix = cdist(values, values, metric=metric)
            np.fill_diagonal(matrix, 0.)
            for status, indices in subsets.items():
                rank = _rank_values(matrix[np.ix_(indices, n+indices)].ravel())
                result[stage]['cross_position'][status][name] = {ref: _rsa_correlation(rank, r, 2*len(indices), words=len(indices)) for ref, r in references['cross_position'][status].items()}
            for source, layout in positions.items():
                values = matrix[layout['slice'], layout['slice']][upper]
                rank = _rank_values(values)
                neural[source][name] = rank
                for target in positions:
                    result[stage]['within_position'][source+'_to_'+target][name] = {ref: _rsa_correlation(rank, r, n) for ref, r in references['within_position'][target].items()}
                result[stage]['across_category'][source][name] = {ref: _rsa_correlation(_rank_values(values[across_masks[source][ref]]), r, n) for ref, r in references['across_category'][source].items()}
            for position, layout in category_layouts.items():
                values = matrix[np.ix_(layout['indices'], layout['indices'])][layout['pairs']]
                within = {vowel: {} for vowel in layout['vowels']}
                for vowel, mask in layout['vowels'].items():
                    rank = _rank_values(values[mask])
                    for ref, ranks in references['within_category'][position].items():
                        within[vowel][ref] = _rsa_correlation(rank, ranks[vowel], layout['counts'][vowel])
                result[stage]['within_category'][position][name] = within
                result[stage]['within_category_average'][position][name] = {ref: _vowel_average({vowel: scores[ref] for vowel, scores in within.items()}) for ref in acoustic_refs}
        for position, ranks in neural.items():
            result[stage]['neural'][position] = {first: {second: _rsa_correlation(ranks[first], ranks[second], n) for second in RSA_REPRS} for first in RSA_REPRS}

    return result


def _rsa_cross_pair(left, right, metric="euclidean"):
    check_neural_repr_inputs(left['info'], right['info'])
    rows = [left['info']['rows'][i] for i in left['selected']]
    n = len(rows) // 2
    upper = np.triu_indices(n, 1)
    positions = {position: {'slice': slice(index*n, (index+1)*n)}
                 for index, position in enumerate(('V1', 'V2'))}
    result = {}

    for stage in STAGES:
        result[stage] = {}
        ranks = {position: [{}, {}] for position in positions}
        for index, group in enumerate((left, right)):
            for name in RSA_REPRS:
                values = _rsa_values(group, stage, name)
                matrix = cdist(values, values, metric=metric)
                np.fill_diagonal(matrix, 0.)
                for position, layout in positions.items():
                    ranks[position][index][name] = _rank_values(matrix[layout['slice'], layout['slice']][upper])
        for position, (first_model, second_model) in ranks.items():
            result[stage][position] = {first: {second: _rsa_correlation(first_model[first], second_model[second], n) for second in RSA_REPRS} for first in RSA_REPRS}

    return result


def analyze_neural_repr(groups):
    """Calculate regression and RSA scores for the shared archive collection."""
    raw_runs = _analyze_regression(groups)
    rsa_groups, rsa_pairs = {}, {}
    metric = 'euclidean'

    # Select matched vowel tokens and calculate each run's RSA scores.
    matched = _select_rsa_tokens(groups, metric)

    for group in matched:
        group['rsa'] = _rsa_group(group, metric)

    rsa_groups[metric] = matched

    # Compare corresponding T1 and T2 runs.
    pairs = []

    for left in matched:
        if left['info']['architecture'] != 't1':
            continue
        for right in matched:
            if right['info']['architecture'] != 't2':
                continue
            if neural_repr_setting(left['info']) != neural_repr_setting(right['info']):
                continue
            if any(left['info'][key] != right['info'][key] for key in ('condition', 'run')):
                continue
            pairs.append({
                'setting': neural_repr_setting(left['info']), 'condition': left['info']['condition'], 'run': left['info']['run'],
                'label': f"{left['info']['trial']} ↔ {right['info']['trial']} / run {left['info']['run']}",
                'left_info': left['info'], 'right_info': right['info'],
                'scores': _rsa_cross_pair(left, right, metric),
            })

    rsa_pairs[metric] = pairs

    return dict(groups=groups, raw_runs=raw_runs, rsa_groups=rsa_groups, rsa_pairs=rsa_pairs)
