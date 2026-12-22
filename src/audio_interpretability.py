"""Extract vowel representations and calculate linear probing and RSA."""

import json
import os

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import Subset

import hyper_params as hp


# Identify invalid TextGrid labels or interval boundaries.
class _SegmentationError(ValueError):
    pass


def _lp_split(recorder, indices):
    words = [recorder.dataset.annotations.iloc[index].ur_string for index in indices]
    unique_words = sorted(set(words))
    features = {}

    for word in unique_words:
        vowels = [char for char in word if char in recorder.language.vowel]
        features[word] = [
            recorder.language.vowel[vowel][feature]
            for vowel in vowels for feature in (0, 1)
        ]

    labels = {}
    feature_reference = np.full((len(words), 4), -1, dtype=int)

    for task_index, task in enumerate(hp.target_features):
        classes = sorted({features[word][task_index] for word in unique_words})
        labels[task] = classes
        lookup = {label: i for i, label in enumerate(classes)}
        for i, word in enumerate(words):
            feature_reference[i, task_index] = lookup[features[word][task_index]]

    word_folds = {}
    strata = ["|".join(features[word]) for word in unique_words]
    _, counts = np.unique(strata, return_counts=True)
    if counts.min() >= 5:
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=hp.base_seed)
    else:
        splitter = KFold(n_splits=5, shuffle=True, random_state=hp.base_seed)
    for fold, (_, test) in enumerate(splitter.split(unique_words, strata)):
        for index in test:
            word_folds[unique_words[index]] = fold

    classification_fold = np.array([word_folds[word] for word in words], dtype=int)
    return feature_reference, classification_fold, labels


def _probe(values, feature_reference, classification_fold, seed):
    predictions = np.empty(feature_reference.shape, dtype=int)

    for fold in range(5):
        train = classification_fold != fold
        test = classification_fold == fold
        scaler = StandardScaler()
        train_values = scaler.fit_transform(values[train])
        test_values = scaler.transform(values[test])

        for task_index in range(4):
            classifier = LogisticRegression(C=1.0, class_weight="balanced", solver="liblinear",
                                            max_iter=1000, random_state=seed)
            classifier.fit(train_values, feature_reference[train, task_index])
            predictions[test, task_index] = classifier.predict(test_values)

    results = {}
    for task_index, task in enumerate(hp.target_features):
        labels = feature_reference[:, task_index]
        results[task] = {
            "score": float(balanced_accuracy_score(labels, predictions[:, task_index])),
            "available": len(values), "evaluated": len(values),
        }

    return results


def _lp_vowels(vectors, vowel_tokens, feature_reference, classification_fold, seed):
    results = {}

    for model_component, values in vectors.items():
        results[model_component] = {}
        for source in ("V1", "V2"):
            selected = np.array([i for i, row in enumerate(vowel_tokens) if row["position"] == source],
                dtype=int)
            word_indices = np.array([vowel_tokens[i]["test_index"] for i in selected], dtype=int)
            scores = _probe(values[selected], feature_reference[word_indices],
                classification_fold[word_indices], seed)
            for target, stats in scores.items():
                results[model_component][f"{source}_to_{target}"] = stats

    return results


def _lp_timelines(vectors, words, feature_reference, classification_fold, seed):
    results = {}

    for structure in sorted({word["structure"] for word in words}):
        selected = np.array([i for i, word in enumerate(words) if word["structure"] == structure], dtype=int)
        results[structure] = {}
        for model_component, values in vectors.items():
            decoder = model_component.startswith("decoder")
            steps = len(structure) if decoder else hp.acous_steps
            scores = [_probe(values[selected, step], feature_reference[selected],
                classification_fold[selected], seed) for step in range(steps)]
            results[structure][model_component] = {
                "tasks": {task: [score[task] for score in scores] for task in hp.target_features},
            }

    return results


def _normalize_sequence(sequence):
    if len(sequence) == 0 or not np.isfinite(sequence).all():
        raise ValueError("Empty or non-finite acoustic timeline")
    source = np.linspace(0, 1, len(sequence))
    destination = np.linspace(0, 1, hp.acous_steps)
    return np.column_stack([np.interp(destination, source, sequence[:, dimension])
                            for dimension in range(sequence.shape[1])]).astype(np.float32)


def _pool_interval(sequence, interval, acous_mask):
    start, end, _ = interval
    if not (np.isfinite(start) and np.isfinite(end) and 0 <= start < end):
        raise _SegmentationError(f"Invalid vowel interval: {interval}")

    left = int(round(start * hp.sample_rate / hp.hop_length))
    right = int(round(end * hp.sample_rate / hp.hop_length))
    right = max(left + 1, right)
    if left >= len(sequence) or right > len(sequence):
        raise _SegmentationError(f"Vowel interval exceeds the acoustic window: {interval}")

    selected = acous_mask[left:right]

    return sequence[left:right][selected].mean(dim=0).numpy()


def neural_repr_setting(metadata):
    return metadata["language"], metadata["property"], metadata['directionality']


def check_neural_repr_inputs(left, right):
    left_metadata, right_metadata = left['metadata'], right['metadata']
    left_words, right_words = left_metadata['input_words'], right_metadata['input_words']

    if sorted(word['key'] for word in left_words) != sorted(word['key'] for word in right_words):
        raise ValueError(f"Input test stimuli do not match for {neural_repr_setting(left_metadata)}, run {left_metadata['run_num']}")

    left_folds = {word['key']: left['model_repr']['classification_fold'][word['test_index']]
        for word in left_words}
    right_folds = {word['key']: right['model_repr']['classification_fold'][word['test_index']]
        for word in right_words}
    if left_folds != right_folds:
        raise ValueError(f"Classifier word folds do not match for {neural_repr_setting(left_metadata)}, run {left_metadata['run_num']}")
    if left_metadata['classes'] != right_metadata['classes']:
        raise ValueError("Feature label encodings do not match across corresponding runs")


def _capture_hooks(model, captures):
    encoder = model.encoder.rnn

    def encoder_hook(module, args, output):
        forward, backward = output[0].split(encoder.hidden_size, dim=2)
        captures['encoder_f'].append(forward.transpose(0, 1).detach().cpu().clone())
        captures['encoder_b'].append(backward.transpose(0, 1).detach().cpu().clone())

    def decoder_hook(module, args, output):
        captures['decoder'].append(output[1][0][0].unsqueeze(1).detach().cpu().clone())

    def synthesizer_hook(module, args, output):
        captures['synthesizer'].append(output[1][0][-1].unsqueeze(1).detach().cpu().clone())

    def context_hook(module, args, output):
        captures["decoder_context"].append(output[0].transpose(0, 1).detach().cpu().clone())

    def conditioning_hook(module, args, output):
        value = output[0] if hasattr(model, "gaussian_upsample") else output[0].transpose(0, 1)
        captures['synthesizer_context'].append(value.detach().cpu().clone())

    attention = model.attention if hasattr(model, "gaussian_upsample") else model.single_attention
    conditioning = model.gaussian_upsample if hasattr(model, "gaussian_upsample") else model.multi_attention

    return [encoder.register_forward_hook(encoder_hook),
        model.decoder.rnn.register_forward_hook(decoder_hook),
            model.synthesizer.rnn.register_forward_hook(synthesizer_hook),
                attention.register_forward_hook(context_hook),
            conditioning.register_forward_hook(conditioning_hook)]


# Prepare evaluation word records, feature labels and LP folds.
def prepare_eval_data(recorder, dataset):

    # Resolve test indices in the recorder's dataset.
    indices = np.arange(len(dataset))

    while isinstance(dataset, Subset):
        indices = np.asarray(dataset.indices)[indices]
        dataset = dataset.dataset

    indices = indices.tolist()

    # Record the identity and word structure of each test stimulus.
    input_words = []

    for test_index, index in enumerate(indices):
        row = recorder.dataset.annotations.iloc[index]
        identity = json.dumps([str(row.ur_var), str(row.ur_string)], ensure_ascii=False)
        input_words.append({"key": identity + "#0", "test_index": test_index,
                       "structure": "".join("V" if char in recorder.language.vowel else "C"
                           for char in row.ur_string)})

    feature_reference, classification_fold, classes = _lp_split(recorder, indices)

    return dict(indices=indices, input_words=input_words, feature_reference=feature_reference,
        classification_fold=classification_fold, classes=classes)


# Extract vowel vectors and word timelines from the currently loaded model.
def extract_neural_repr(model, recorder, eval_dataloader, eval_data, intervals):
    indices, input_words = eval_data['indices'], eval_data['input_words']
    extracted_components = tuple(
        part
        for component in hp.lp_reprs
        for part in (
            ('encoder_f', 'encoder_b') if component == 'encoder' else (component,)
        )
    )
    captures = {name: [] for name in extracted_components}
    vectors = {
        name: []
        for name in (
            *extracted_components,
            'input_acoustics_vowel',
            'output_acoustics',
            'target_acoustics_vowel',
        )
    }
    vowel_tokens, skipped_words, dimensions, timelines = [], {}, {}, {}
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
                    timelines = {
                        name: np.full(
                            (
                                len(indices),
                                text_steps if name.startswith("decoder") else hp.acous_steps,
                                value.shape[-1],
                            ),
                            np.nan,
                            dtype=np.float32,
                        )
                        for name, value in sequences.items()
                    }
                    timelines['input_acoustics'] = np.full(
                        (len(indices), hp.acous_steps, recorder.dataset.n_mels),
                        np.nan,
                        dtype=np.float32,
                    )
                source_mask = input[1].detach().cpu().ne(-100).any(dim=2).squeeze(1)
                target_mask = input[3].detach().cpu().ne(-100).any(dim=2).squeeze(1)
                for item in range(n_items):
                    test_index = offset + item
                    row_index = indices[test_index]
                    row = recorder.dataset.annotations.iloc[row_index]
                    key = input_words[test_index]["key"]
                    try:
                        underlying = [char for char in row.ur_string if char in recorder.language.vowel]
                        positions = [i for i, char in enumerate(row.sr_string)
                            if char in recorder.language.vowel]

                        # Read and validate source and target vowel intervals.
                        references = []
                        for side in ('ur', 'sr'):
                            textgrid_file = os.path.join(hp.audio_root, recorder.lang_name+'_segmented',
                                row[f'{side}_var']+'.TextGrid')
                            if textgrid_file not in intervals:
                                try:
                                    intervals[textgrid_file] = recorder.read_vowel_intervals(textgrid_file)
                                except (OSError, ValueError, RuntimeError) as error:
                                    raise _SegmentationError(str(error)) from error
                            reference = intervals[textgrid_file]
                            expected = [char for char in row[f'{side}_string']
                                if char in recorder.language.vowel]
                            if len(reference)!=2 or recorder.validate_vowel_label([item[2]
                                for item in reference], row[f'{side}_string'])!=expected:
                                raise _SegmentationError(f"Vowel intervals do not match {row[f'{side}_string']} in {textgrid_file}")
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
                        trajectory['input_acoustics'] = _normalize_sequence(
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
                            values['input_acoustics_vowel'] = _pool_interval(input[1][item,
                                0].detach().cpu().transpose(0, 1),
                                                                source_intervals[vowel_index],
                                                                    source_mask[item])
                            values['output_acoustics'] = _pool_interval(generated[item],
                                target_intervals[vowel_index], target_mask[item])
                            values["target_acoustics_vowel"] = _pool_interval(input[3][item,
                                0].detach().cpu().transpose(0, 1), target_intervals[vowel_index],
                                target_mask[item])
                            if not all(np.isfinite(value).all() for value in values.values()):
                                raise ValueError("Non-finite vowel vector")
                            pooled.append(values)
                    except _SegmentationError as error:
                        skipped_words[key] = {"key": key, "dataset_index": row_index,
                            "ur": str(row.ur_string), "reason": str(error)}
                        continue
                    for name, value in trajectory.items():
                        timelines[name][test_index, :len(value)] = value
                    for vowel_index, values in enumerate(pooled):
                        vowel_tokens.append({"key": key, "test_index": test_index,
                            "position": f"V{vowel_index + 1}",
                                     "vowel": underlying[vowel_index],
                                     "surface_backness": recorder.language.vowel[row.sr_string[positions[vowel_index]]][0]})
                        for name, value in values.items():
                            vectors[name].append(value)
                offset += n_items
    finally:
        for handle in handles:
            handle.remove()

    dimensions['input_acoustics_vowel'] = recorder.dataset.n_mels
    dimensions['output_acoustics'] = recorder.dataset.n_mels
    dimensions["target_acoustics_vowel"] = recorder.dataset.n_mels
    model_repr = {name: np.stack(values).astype(np.float32) if values else np.empty((0, dimensions[name]),
        dtype=np.float32)
              for name, values in vectors.items()}

    return dict(model_repr=model_repr, vowel_tokens=vowel_tokens, skipped_words=skipped_words,
        timelines=timelines)


def _lp_vectors(model_repr, model_stage, indices, timeline=False):
    suffix = "timeline" if timeline else "vowel"
    return {model_component: np.concatenate((model_repr[f'{model_stage}_encoder_f_{suffix}'][indices],
                                             model_repr[f'{model_stage}_encoder_b_{suffix}'][indices]),
                                                 axis=-1)
            if model_component == 'encoder'
                else model_repr[f'{model_stage}_{model_component}_{suffix}'][indices]
            for model_component in hp.lp_reprs}



def _analyze_lp(run_data):
    buckets = {}

    for run_record in run_data:
        metadata = run_record['metadata']
        buckets.setdefault((*neural_repr_setting(metadata), metadata['run_num']), []).append(run_record)

    raw_runs = []

    for key, matched in buckets.items():
        reference = matched[0]
        for run_record in matched[1:]:
            check_neural_repr_inputs(reference, run_record)
        common = set.intersection(*({row["key"] for row in run_record['metadata']['vowel_tokens']}
            for run_record in matched))
        for run_record in matched:
            metadata = run_record['metadata']
            selected = sorted((i for i, row in enumerate(metadata['vowel_tokens']) if row["key"] in common),
                              key=lambda i: (metadata['vowel_tokens'][i]["key"],
                                  metadata['vowel_tokens'][i]["position"]))
            vowel_tokens = [metadata['vowel_tokens'][i] for i in selected]
            run_record["selected"] = selected
            run_record["matched_words"] = len(common)
            run_record["excluded_keys"] = sorted({item["key"] for item in metadata['input_words']} - common)

            word_indices = np.array(sorted((item["test_index"] for item in metadata['input_words']
                if item["key"] in common),
                                           key=lambda i: metadata['input_words'][i]["key"]), dtype=int)
            words = [metadata['input_words'][i] for i in word_indices]
            run_record["word_indices"] = word_indices

            # Fit vowel-interval and timeline classifiers for each model stage.
            run_record["scores"], run_record["timeline_scores"] = {}, {}
            for model_stage in hp.model_stages:
                run_record["scores"][model_stage] = _lp_vowels(
                    _lp_vectors(run_record['model_repr'], model_stage, selected), vowel_tokens,
                    run_record['model_repr']['feature_reference'],
                        run_record['model_repr']['classification_fold'], metadata['seed'])
                run_record["timeline_scores"][model_stage] = _lp_timelines(
                    _lp_vectors(run_record['model_repr'], model_stage, word_indices, timeline=True), words,
                    run_record['model_repr']['feature_reference'][word_indices],
                        run_record['model_repr']['classification_fold'][word_indices], metadata['seed'])
        selected = reference["selected"]
        raw = reference['model_repr']['input_acoustics_vowel'][selected]
        for run_record in matched[1:]:
            other = run_record['model_repr']['input_acoustics_vowel'][run_record["selected"]]
            if raw.shape != other.shape or not np.allclose(raw, other, rtol=1e-5, atol=1e-5):
                raise ValueError(f"Raw input vowel spectra do not match for setting/run {key}")
        word_indices = reference["word_indices"]
        input_acoustics_timeline = reference['model_repr']['input_acoustics_timeline'][word_indices]
        for run_record in matched[1:]:
            other = run_record['model_repr']['input_acoustics_timeline'][run_record["word_indices"]]
            if input_acoustics_timeline.shape != other.shape or not np.allclose(input_acoustics_timeline,
                other, rtol=1e-5, atol=1e-5):
                raise ValueError(f"Raw input timelines do not match for setting/run {key}")

        # Fit the shared input-acoustic classifiers.
        raw_scores = {
            "vowels": _lp_vowels(
                {'input_acoustics': raw}, [reference['metadata']['vowel_tokens'][i] for i in selected],
                reference['model_repr']['feature_reference'],
                    reference['model_repr']['classification_fold'], reference['metadata']["seed"],
            )['input_acoustics'],
            "timeline": _lp_timelines(
                {'input_acoustics': input_acoustics_timeline}, [reference['metadata']['input_words'][i]
                    for i in word_indices],
                reference['model_repr']['feature_reference'][word_indices],
                    reference['model_repr']['classification_fold'][word_indices],
                    reference['metadata']["seed"],
            ),
        }
        raw_runs.append({"setting": key[:3], 'run_num': key[3], "scores": raw_scores["vowels"],
                         "timeline_scores": raw_scores["timeline"], "matched_words": len(common)})

    return raw_runs


def _rsa_labels(run_record, vowel_tokens, feature):
    result = []
    for row in vowel_tokens:
        task = f"{row['position']}_{feature}"
        column = hp.target_features.index(task)
        encoded = int(run_record['model_repr']['feature_reference'][row["test_index"], column])
        result.append(run_record['metadata']["classes"][task][encoded])
    return result


def _rsa_values(run_record, model_stage, model_component):
    if model_component == 'encoder':
        return np.concatenate((run_record['model_repr'][f'{model_stage}_encoder_f_vowel'][run_record['selected']],
                               run_record['model_repr'][f'{model_stage}_encoder_b_vowel'][run_record['selected']]), axis=-1)
    key = model_component + '_vowel' if model_component in ('input_acoustics',
        'target_acoustics') else f'{model_stage}_{model_component}_vowel'
    return run_record['model_repr'][key][run_record['selected']]


def _select_rsa_tokens(run_data):
    copies, buckets = [], {}

    for run_record in run_data:
        view = dict(run_record)
        vowel_tokens = run_record['metadata']['vowel_tokens']
        by_position = {position: {vowel_tokens[i]['key']: i for i in run_record['selected']
            if vowel_tokens[i]['position']==position} for position in ('V1', 'V2')}
        all_keys = set(by_position['V1'])
        view['rsa_exclusions'] = {'available_words': len(all_keys)}
        buckets.setdefault((*neural_repr_setting(run_record['metadata']),
            run_record['metadata']['run_num']), []).append((view, by_position, all_keys))
        copies.append(view)

    for matched in buckets.values():
        common = set.intersection(*(keys for _, _, keys in matched))
        ordered = sorted(common)
        for view, positions, _ in matched:
            view['selected'] = [positions[position][key] for position in ('V1', 'V2') for key in ordered]
            view['rsa_exclusions'].update(included_words=len(ordered),
                excluded_words=view['rsa_exclusions']['available_words']-len(ordered))
        for condition in hp.conditions:
            peers = [view for view, _, _ in matched if view['metadata']['condition']==condition]
            for peer in peers[1:]:
                first = peers[0]
                left = _rsa_values(first, 'final', 'target_acoustics');right = _rsa_values(peer, 'final',
                    'target_acoustics')
                if left.shape!=right.shape or not np.allclose(left, right, rtol=1e-5, atol=1e-5):
                    raise ValueError('Gold target acoustics do not match across corresponding model runs')
                if [first['metadata']['vowel_tokens'][i]['surface_backness']
                    for i in first['selected']] != [peer['metadata']['vowel_tokens'][i]['surface_backness'] for i in peer['selected']]:
                    raise ValueError('Target surface backness does not match across corresponding model runs')

    return copies


def _rank_values(values):
    ranks = rankdata(values)
    if len(ranks):
        ranks -= ranks.mean()
    return ranks, float(np.linalg.norm(ranks))


def _rsa_correlation(left, right, count, words=None):
    pairs = len(left[0])
    rho = None
    if pairs>=3 and left[1]>0 and right[1]>0:
        rho = float(np.clip(np.dot(left[0], right[0])/(left[1]*right[1]), -1, 1))
    return {'rho': rho, 'stimuli': count, 'pairs': pairs, 'words': count if words is None else words}


def _reference_rdms(run_record, metric):
    vowel_tokens = [run_record['metadata']['vowel_tokens'][i] for i in run_record['selected']]

    for name, values in (
        ('underlying_backness', _rsa_labels(run_record, vowel_tokens, 'backness')),
        ('underlying_height', _rsa_labels(run_record, vowel_tokens, 'height')),
    ):
        labels = np.array(values)
        yield name, (labels[:, None]!=labels[None, :]).astype(float)

    for name, model_component in (('input_acoustics', 'input_acoustics'), ('target_acoustics',
        'target_acoustics')):
        values = _rsa_values(run_record, 'final', model_component)
        distances = cdist(values, values, metric=metric)
        np.fill_diagonal(distances, 0.)
        yield name, distances


def _vowel_average(scores):
    valid = {vowel: score for vowel, score in scores.items() if score['rho'] is not None}
    return {'rho': float(np.mean([score['rho'] for score in valid.values()])) if valid else None,
            'stimuli': sum(score['stimuli'] for score in valid.values()), 'words': sum(score['words']
                for score in valid.values()),
            'pairs': sum(score['pairs'] for score in valid.values()), 'vowels_used': len(valid),
                'vowels_total': len(scores), 'vowels': sorted(valid)}


def _rsa_group(run_record, metric="euclidean"):
    vowel_tokens = [run_record['metadata']['vowel_tokens'][i] for i in run_record['selected']]
    n = len(vowel_tokens) // 2
    upper = np.triu_indices(n, 1)
    positions = {position: {'slice': slice(index*n, (index+1)*n)}
                 for index, position in enumerate(('V1', 'V2'))}
    feature_refs = ('underlying_backness', 'underlying_height')
    acoustic_refs = ('input_acoustics', 'target_acoustics')
    labels = {feature: np.array(_rsa_labels(run_record, vowel_tokens, feature))
        for feature in ('backness', 'height')}
    faithful = labels['backness'][n:]==np.array([row['surface_backness'] for row in vowel_tokens[n:]])
    subsets = {'faithful': np.flatnonzero(faithful), 'alternating': np.flatnonzero(~faithful)}
    category_layouts = {}

    for position, indices in [('V1', np.arange(n))]+[('V2_'+status, n+indices) for status,
        indices in subsets.items()]:
        phones = np.array([vowel_tokens[i]['vowel'] for i in indices])
        pairs = np.triu_indices(len(indices), 1)
        category_layouts[position] = {
            'indices': indices, 'pairs': pairs,
            'vowels': {vowel: (phones[pairs[0]]==vowel)&(phones[pairs[1]]==vowel)
                for vowel in sorted(set(phones.tolist()))},
            'counts': {vowel: int(np.sum(phones==vowel)) for vowel in set(phones.tolist())},
        }

    across_masks = {position: {
        'underlying_backness': labels['height'][layout['slice']][upper[0]]!=labels['height'][layout['slice']][upper[1]],
        'underlying_height': labels['backness'][layout['slice']][upper[0]]!=labels['backness'][layout['slice']][upper[1]],
    } for position, layout in positions.items()}
    references = {'within_position': {p: {} for p in positions}, 'cross_position': {status: {}
        for status in subsets},
                  'within_category': {p: {} for p in category_layouts}, 'across_category': {p: {}
                      for p in positions}}

    for ref, matrix in _reference_rdms(run_record, metric):
        for position, layout in positions.items():
            values = matrix[layout['slice'], layout['slice']][upper]
            references['within_position'][position][ref] = _rank_values(values)
            if ref in feature_refs:
                references['across_category'][position][ref] = _rank_values(values[across_masks[position][ref]])
        if ref in feature_refs:
            for status, indices in subsets.items():
                references['cross_position'][status][ref] = _rank_values(matrix[np.ix_(indices,
                    n+indices)].ravel())
        if ref in acoustic_refs:
            for position, layout in category_layouts.items():
                values = matrix[np.ix_(layout['indices'], layout['indices'])][layout['pairs']]
                references['within_category'][position][ref] = {vowel: _rank_values(values[mask])
                    for vowel, mask in layout['vowels'].items()}

    result = {}
    comparisons = [source+'_to_'+target for source in positions for target in positions]

    for model_stage in hp.model_stages:
        result[model_stage] = {'within_position': {key: {} for key in comparisons},
            'cross_position': {status: {} for status in subsets},
                         'within_category': {p: {} for p in category_layouts},
                             'within_category_average': {p: {} for p in category_layouts},
                         'across_category': {p: {} for p in positions}, 'neural': {}}
        neural = {p: {} for p in positions}
        for model_component in hp.rsa_reprs:
            values = _rsa_values(run_record, model_stage, model_component)
            matrix = cdist(values, values, metric=metric)
            np.fill_diagonal(matrix, 0.)
            for status, indices in subsets.items():
                rank = _rank_values(matrix[np.ix_(indices, n+indices)].ravel())
                result[model_stage]['cross_position'][status][model_component] = {ref: _rsa_correlation(rank, r, 2*len(indices), words=len(indices)) for ref, r in references['cross_position'][status].items()}
            for source, layout in positions.items():
                values = matrix[layout['slice'], layout['slice']][upper]
                rank = _rank_values(values)
                neural[source][model_component] = rank
                for target in positions:
                    result[model_stage]['within_position'][source+'_to_'+target][model_component] = {ref: _rsa_correlation(rank, r, n) for ref, r in references['within_position'][target].items()}
                result[model_stage]['across_category'][source][model_component] = {ref: _rsa_correlation(_rank_values(values[across_masks[source][ref]]), r, n) for ref, r in references['across_category'][source].items()}
            for position, layout in category_layouts.items():
                values = matrix[np.ix_(layout['indices'], layout['indices'])][layout['pairs']]
                within = {vowel: {} for vowel in layout['vowels']}
                for vowel, mask in layout['vowels'].items():
                    rank = _rank_values(values[mask])
                    for ref, ranks in references['within_category'][position].items():
                        within[vowel][ref] = _rsa_correlation(rank, ranks[vowel], layout['counts'][vowel])
                result[model_stage]['within_category'][position][model_component] = within
                result[model_stage]['within_category_average'][position][model_component] = {ref: _vowel_average({vowel: scores[ref] for vowel, scores in within.items()}) for ref in acoustic_refs}
        for position, ranks in neural.items():
            result[model_stage]['neural'][position] = {first: {second: _rsa_correlation(ranks[first],
                ranks[second], n) for second in hp.rsa_reprs} for first in hp.rsa_reprs}

    return result


def _rsa_cross_pair(left, right, metric="euclidean"):
    vowel_tokens = [left['metadata']['vowel_tokens'][i] for i in left['selected']]
    n = len(vowel_tokens) // 2
    upper = np.triu_indices(n, 1)
    positions = {position: {'slice': slice(index*n, (index+1)*n)}
                 for index, position in enumerate(('V1', 'V2'))}
    result = {}

    for model_stage in hp.model_stages:
        result[model_stage] = {}
        ranks = {position: [{}, {}] for position in positions}
        for index, run_record in enumerate((left, right)):
            for model_component in hp.rsa_reprs:
                values = _rsa_values(run_record, model_stage, model_component)
                matrix = cdist(values, values, metric=metric)
                np.fill_diagonal(matrix, 0.)
                for position, layout in positions.items():
                    ranks[position][index][model_component] = _rank_values(matrix[layout['slice'],
                        layout['slice']][upper])
        for position, (first_model, second_model) in ranks.items():
            result[model_stage][position] = {first: {second: _rsa_correlation(first_model[first],
                second_model[second], n) for second in hp.rsa_reprs} for first in hp.rsa_reprs}

    return result


# Calculate linear probing and RSA scores for the shared archive collection.
def analyze_neural_repr(run_data):
    raw_runs = _analyze_lp(run_data)
    rsa_run_data, rsa_pairs = {}, {}
    metric = 'euclidean'

    # Select matched vowel tokens and calculate each run's RSA scores.
    matched = _select_rsa_tokens(run_data)

    for run_record in matched:
        run_record['rsa'] = _rsa_group(run_record, metric)

    rsa_run_data[metric] = matched

    # Compare corresponding T1 and T2 runs.
    pairs = []

    for left in matched:
        if left['metadata']['modality'].removeprefix('aud_') != 't1':
            continue
        for right in matched:
            if right['metadata']['modality'].removeprefix('aud_') != 't2':
                continue
            if neural_repr_setting(left['metadata']) != neural_repr_setting(right['metadata']):
                continue
            if any(left['metadata'][key] != right['metadata'][key] for key in ('condition', 'run_num')):
                continue
            pairs.append({
                'setting': neural_repr_setting(left['metadata']),
                    'condition': left['metadata']['condition'], 'run_num': left['metadata']['run_num'],
                'label': f"{left['metadata']['trial_num']} ↔ {right['metadata']['trial_num']} / run {left['metadata']['run_num']}",
                'left_metadata': left['metadata'], 'right_metadata': right['metadata'],
                'scores': _rsa_cross_pair(left, right, metric),
            })

    rsa_pairs[metric] = pairs

    return dict(run_data=run_data, raw_runs=raw_runs, rsa_run_data=rsa_run_data, rsa_pairs=rsa_pairs)
