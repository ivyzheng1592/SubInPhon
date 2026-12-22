# created 2025/11/10
# A class that handles data recording of multiple runs in dictionaries
# Dictionary data are saved to file using utils in AudioTrainer

import hashlib
import json
import os
from glob import glob
from pathlib import Path
import tempfile
import re
from typing import Any, List, Tuple
import numpy as np
import pandas as pd
import torch
import hyper_params as hp
from ipa_transformation import txt_ipa_to_arpabet
from text_recorder import TextRecorder


class AudioRecorder(TextRecorder):
    def __init__(
        self,
        dataset: Any,
        trial_num: str,
        language: Any,
        modality: str,
        directionality: str,
        condition: str,
        run_num: int,
    ) -> None:
        super().__init__(dataset, trial_num, language, modality, directionality, condition, run_num)

        # Create the audio accuracy store.
        self.acc_store = {
            'trial_num': [], 'language': [], 'modality': [],
            'directionality': [], 'property': [], 'condition': [],
            'run_num': [], 'epoch': [], 'record_type': [],
            'rec_loss': [], 'pred_loss': [], 'duration_loss': [],
            'pred_acc': []
        }

        # Create the acoustic representation store.
        self.acous_repr_store = {
            "spectrogram_type": [],
            "item_index": [],
            "word_ref": [],
            "vowel_index": [],
            "vowel_label": [],
        }
        for mel_idx in range(dataset.n_mels):
            self.acous_repr_store[f"mel_{mel_idx}"] = []
        self.acous_vowel_distance_store = {
            "spectrogram_type": [],
            "item_index": [],
            "word_ref": [],
            "first_vowel": [],
            "second_vowel": [],
            "vowel_pair": [],
            "euclidean_distance": [],
            "cosine_similarity": [],
        }

        # Create the linear probing result store.
        self.neural_lp_store = {
            'trial_num': [], 'language': [], 'modality': [],
            'directionality': [], 'property': [], 'condition': [],
            'run_num': [], 'epoch': [], 'analysis': [],
            'model_stage': [], 'model_component': [],
            'source_position': [], 'target_position': [],
            'word_structure': [], 'timestep': [], 'feature': [], 'score': [],
        }

        # Create the RSA result store.
        self.neural_rsa_store = {
            'trial_num': [], 'language': [], 'modality': [],
            'directionality': [], 'property': [], 'condition': [],
            'run_num': [], 'epoch': [], 'analysis': [], 'distance': [],
            'model_stage': [], 'model_component': [],
            'comparison_trial_num': [], 'comparison_modality': [],
            'comparison_model_component': [], 'reference_rdm': [],
            'source_position': [], 'target_position': [],
            'v2_status': [], 'phoneme': [], 'score': [],
        }

        # Build the acoustic representation result directory.
        self.acous_repr_dir = os.path.join(
            "output",
            "_".join(part for part in [trial_num, self.lang_name, self.property, modality] if part),
            self.result_root + "_acous_repr_plots",
        )
        os.makedirs(self.acous_repr_dir, exist_ok=True)

        # Build the acoustic representation files and plots.
        self.acous_repr_file = os.path.join(
            self.acous_repr_dir,
            self.run_root + "_acous_repr.csv"
        )
        self.acous_vowel_distance_file = os.path.join(
            self.acous_repr_dir,
            self.run_root + "_acous_vowel_distance.csv"
        )
        self.predicted_acous_repr_plot = os.path.join(
            self.acous_repr_dir,
            self.run_root + "_pred_acous_repr.png"
        )
        self.predicted_acous_repr_pc2_plot = os.path.join(
            self.acous_repr_dir,
            self.run_root + "_pred_acous_repr_pc2_horizontal.png",
        )
        self.acous_repr_plot = os.path.join(
            self.acous_repr_dir,
            self.run_root + "_acous_repr.html"
        )
        self.acous_vowel_distance_plot = os.path.join(
            self.acous_repr_dir,
            self.run_root + "_acous_vowel_distance.html",
        )

        # Build the shared neural representation output directory.
        self.neural_repr_dir = os.path.join("output", "neural_repr_data")
        os.makedirs(self.neural_repr_dir, exist_ok=True)

        # Set the shared report and score file paths.
        self.neural_repr_report = os.path.join("output", "neural_repr.html")
        self.neural_lp_file = os.path.join("output", "neural_repr_lp.csv")
        self.neural_rsa_file = os.path.join("output", "neural_repr_rsa.csv")

        # Set the archive paths for the run's T1 and T2 identities.
        self.neural_repr_files = {}
        for architecture in ('t1', 't2'):
            identity = dict(trial=self.trial_num, language=self.lang_name, architecture=architecture,
                            direction=self.directionality, property=self.property, condition=self.condition, run=self.run_num)
            archive_name = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20] + ".npz"
            self.neural_repr_files[architecture] = os.path.join(self.neural_repr_dir, archive_name)

    # a function that records accuracy rates into a dictionary
    # the function is called at each training/evaluation epoch
    def record_acc(
        self,
        epoch: int,
        record_type: str,
        rec_loss: float,
        pred_loss: float,
        duration_loss: float,
        pred_acc: float,
    ) -> None:
        # add current accuracy data to the accuracy data storage
        self._append_base_fields(self.acc_store, epoch, record_type)
        self.acc_store['rec_loss'].append(rec_loss)
        self.acc_store['pred_loss'].append(pred_loss)
        self.acc_store['pred_acc'].append(pred_acc)
        self.acc_store["duration_loss"].append(duration_loss)

    # Read the two vowel intervals from the TextGrid phones tier.
    def read_vowel_intervals(
        self,
        textgrid_file: str,
    ) -> List[Tuple[float, float, str]]:
        vowel_labels = list(self.language.focus.keys())
        # TextGrid phone labels are ARPABET and may carry stress digits, while
        # the language inventory is IPA. Build a stressless ARPABET -> IPA map
        # for matching intervals, but keep IPA as the stored vowel label.
        vowel_label_by_arpabet = {
            re.sub(r"\d", "", txt_ipa_to_arpabet(vowel_label)): vowel_label
            for vowel_label in vowel_labels
        }
        current_tier = None
        phones_tier = None
        current_interval = {}
        in_interval = False

        # Read the TextGrid file line by line and scan through its interval tiers until the phones tier is found.
        # Each elif handles a different kind of TextGrid line on the next loop iteration.
        with open(textgrid_file, "r", encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.strip()

                if line.startswith("class = ") and '"IntervalTier"' in line:
                    if current_tier is not None and current_tier["name"] == "phones":
                        phones_tier = current_tier
                    current_tier = {"name": "", "intervals": []}
                    current_interval = {}
                    in_interval = False

                # Store the name of the tier currently being scanned.
                elif current_tier is not None and line.startswith("name = "):
                    current_tier["name"] = line.split("=", 1)[1].strip().strip('"')

                # Start collecting one interval inside the current tier block.
                elif current_tier is not None and line.startswith("intervals ["):
                    current_interval = {}
                    in_interval = True

                elif current_tier is not None and in_interval and line.startswith("xmin = "):
                    value = float(line.split("=", 1)[1].strip())
                    if "xmin" not in current_interval:
                        current_interval["xmin"] = value

                elif current_tier is not None and in_interval and line.startswith("xmax = "):
                    value = float(line.split("=", 1)[1].strip())
                    if "xmin" in current_interval and "xmax" not in current_interval:
                        current_interval["xmax"] = value

                elif current_tier is not None and in_interval and line.startswith("text = "):
                    current_interval["text"] = line.split("=", 1)[1].strip().strip('"')
                    if {"xmin", "xmax", "text"} <= current_interval.keys():
                        current_tier["intervals"].append(
                            (current_interval["xmin"], current_interval["xmax"], current_interval["text"])
                        )
                        current_interval = {}
                        in_interval = False

        # Find the interval tier named "phones".
        if current_tier is not None and current_tier["name"] == "phones":
            phones_tier = current_tier
        if phones_tier is None:
            raise RuntimeError(f"Could not find phones tier in {textgrid_file}")

        # Keep intervals whose ARPABET label matches a focus vowel, ignoring stress numbers.
        # Store the corresponding IPA label so downstream CSVs and plots remain linguistically readable.
        vowel_intervals = []
        for start_time, end_time, textgrid_label in phones_tier["intervals"]:
            arpabet_label = re.sub(r"\d", "", textgrid_label)
            if arpabet_label in vowel_label_by_arpabet:
                vowel_intervals.append(
                    (start_time, end_time, vowel_label_by_arpabet[arpabet_label])
                )

        return vowel_intervals

    # Convert one time interval into mel-frame boundaries.
    def time_to_mel_frame(
        self,
        start_time: float,
        end_time: float,
        max_frames: int,
    ) -> Tuple[int, int]:
        start_frame = int(round(start_time * hp.sample_rate / hp.hop_length))
        end_frame = int(round(end_time * hp.sample_rate / hp.hop_length))
        start_frame = max(0, min(start_frame, max_frames - 1))
        end_frame = max(start_frame + 1, min(end_frame, max_frames))
        return start_frame, end_frame

    # Validate that the vowel labels read from the TextGrid match the vowel sequence in the word string.
    def validate_vowel_label(
        self,
        vowel_labels: List[str],
        word_string: str,
    ) -> Any:
        expected_vowel_labels = [char for char in word_string if char in self.language.focus.keys()]
        if vowel_labels != expected_vowel_labels:
            return [False, False]
        return vowel_labels

    # Read TextGrid vowel intervals and add one row per vowel token to the acoustic representation store.
    def record_acous_repr(
        self,
        spectrogram_type: str,
        spectrogram: torch.Tensor,
        textgrid_file: str,
        word_string: str,
        item_index: int,
    ) -> None:
        # Read the vowel intervals from the TextGrid file.
        intervals = self.read_vowel_intervals(textgrid_file)

        # Use placeholder rows when the TextGrid does not provide exactly two vowels.
        if len(intervals) != 2:
            for vowel_index in range(2):
                self.acous_repr_store["spectrogram_type"].append(spectrogram_type)
                self.acous_repr_store["item_index"].append(item_index)
                self.acous_repr_store["word_ref"].append(word_string)
                self.acous_repr_store["vowel_index"].append(vowel_index)
                self.acous_repr_store["vowel_label"].append(None)
                for mel_idx in range(self.dataset.n_mels):
                    self.acous_repr_store[f"mel_{mel_idx}"].append(None)
            return

        # Check that the two vowel labels from the TextGrid match the intended vowel sequence in the word.
        validated_vowel_labels = self.validate_vowel_label(
            [vowel_label for _, _, vowel_label in intervals],
            word_string,
        )

        max_frames = spectrogram.shape[1]
        # Convert each vowel interval into mel-frame boundaries and average over that span.
        for vowel_index, (start_time, end_time, _) in enumerate(intervals):
            start_frame, end_frame = self.time_to_mel_frame(start_time, end_time, max_frames)
            vowel_slice = spectrogram[:, start_frame:end_frame]
            # This collapses the vowel's time frames into one fixed-length mel vector.
            vowel_repr = vowel_slice.mean(dim=1).cpu().tolist()

            # Append the vowel metadata and mean mel values to the acoustic representation store.
            self.acous_repr_store["spectrogram_type"].append(spectrogram_type)
            self.acous_repr_store["item_index"].append(item_index)
            self.acous_repr_store["word_ref"].append(word_string)
            self.acous_repr_store["vowel_index"].append(vowel_index)
            self.acous_repr_store["vowel_label"].append(validated_vowel_labels[vowel_index])
            for mel_idx, value in enumerate(vowel_repr):
                self.acous_repr_store[f"mel_{mel_idx}"].append(value)

    # Calculate within-word vowel distances from the recorded acoustic representation store.
    def record_acous_vowel_distance(self) -> None:
        acous_repr_df = pd.DataFrame(self.acous_repr_store)

        # Remove any item that has a placeholder or mismatched vowel row so only complete source/target/pred triplets remain.
        invalid_item_indices = acous_repr_df.loc[acous_repr_df["vowel_label"].isin([None, False]), "item_index"].unique()
        acous_repr_df = acous_repr_df[~acous_repr_df["item_index"].isin(invalid_item_indices)].copy()
        spectrogram_types = ["source", "target", "pred"]
        feature_cols = [col for col in acous_repr_df.columns if col.startswith("mel_")]

        # Go through all retained word items and record one distance row per spectrogram type.
        for item_index in sorted(acous_repr_df["item_index"].unique()):
            for spectrogram_type in spectrogram_types:
                word_df = acous_repr_df[
                    (acous_repr_df["item_index"] == item_index)
                    & (acous_repr_df["spectrogram_type"] == spectrogram_type)
                ].sort_values("vowel_index")

                # Pull out the first and second vowel representations for this word-level pair.
                first_vowel = word_df.iloc[0]
                second_vowel = word_df.iloc[1]
                first_repr = first_vowel[feature_cols].astype(float).to_numpy()
                second_repr = second_vowel[feature_cols].astype(float).to_numpy()

                # Measure how similar the two vowels are in the mel-embedding space.
                euclidean = np.linalg.norm(first_repr - second_repr)
                cosine = np.dot(first_repr, second_repr) / (
                    np.linalg.norm(first_repr) * np.linalg.norm(second_repr)
                )

                # Append the metadata and distance measures for this pair to the distance store.
                self.acous_vowel_distance_store["spectrogram_type"].append(spectrogram_type)
                self.acous_vowel_distance_store["item_index"].append(item_index)
                self.acous_vowel_distance_store["word_ref"].append(first_vowel["word_ref"])
                self.acous_vowel_distance_store["first_vowel"].append(first_vowel["vowel_label"])
                self.acous_vowel_distance_store["second_vowel"].append(second_vowel["vowel_label"])
                self.acous_vowel_distance_store["vowel_pair"].append(
                    f"{first_vowel['vowel_label']}_{second_vowel['vowel_label']}"
                )
                self.acous_vowel_distance_store["euclidean_distance"].append(euclidean)
                self.acous_vowel_distance_store["cosine_similarity"].append(cosine)

    # Load saved representations and run information.
    def load_neural_repr(self):
        run_data = []

        for path in sorted(glob(os.path.join(self.neural_repr_dir, "*.npz"))):
            with np.load(path, allow_pickle=False) as saved:
                metadata = json.loads(str(saved["metadata"].item()))
                model_repr = {name: saved[name] for name in saved.files if name != "metadata"}
            run_data.append({'metadata': metadata, 'model_repr': model_repr})

        return run_data

    # Save matched initial/final representations and run metadata.
    def record_neural_repr(self, architecture, eval_epoch, eval_data, repr_data):
        input_words = eval_data['input_words']
        feature_reference, classification_fold, classes = eval_data['feature_reference'], eval_data['classification_fold'], eval_data['classes']

        # Combine initial and final extraction exclusions.
        skipped_words = {}

        for model_stage in hp.model_stages:
            for key, item in repr_data[model_stage]['skipped_words'].items():
                skipped_words.setdefault(key, dict(item, stages=[]))['stages'].append(model_stage)

        # Record the run identifiers and feature labels.
        metadata = {
            "trial_num": self.trial_num, "language": self.lang_name, "modality": "aud_" + architecture,
            "directionality": self.directionality, "property": self.property, "condition": self.condition,
            "run_num": self.run_num, "epoch": eval_epoch,
            "seed": hp.base_seed, "input_words": input_words, "classes": classes,
        }

        # Select words extracted at both training stages.
        common = {row["key"] for row in repr_data["initial"]['vowel_tokens']} & {row["key"]
            for row in repr_data["final"]['vowel_tokens']}

        # Store shared references and stage-specific representations.
        model_repr = {'feature_reference': feature_reference, 'classification_fold': classification_fold}

        for model_stage in hp.model_stages:
            selected = [i for i, row in enumerate(repr_data[model_stage]['vowel_tokens'])
                if row["key"] in common]
            vowel_tokens = [repr_data[model_stage]['vowel_tokens'][i] for i in selected]
            if model_stage == "final":
                metadata['vowel_tokens'] = vowel_tokens
                model_repr['input_acoustics_vowel'] = repr_data[model_stage]['model_repr']['input_acoustics_vowel'][selected]
                model_repr["target_acoustics_vowel"] = repr_data[model_stage]['model_repr']["target_acoustics_vowel"][selected]
                model_repr['input_acoustics_timeline'] = repr_data[model_stage]["timelines"]['input_acoustics']
            model_repr[f"{model_stage}_output_acoustics_vowel"] = repr_data[model_stage]['model_repr']['output_acoustics'][selected]
            extracted_components = [name for name in repr_data[model_stage]['model_repr']
                                    if name not in ('input_acoustics_vowel', 'output_acoustics',
                                        'target_acoustics_vowel')]
            for name in extracted_components:
                model_repr[f"{model_stage}_{name}_vowel"] = repr_data[model_stage]['model_repr'][name][selected]
                model_repr[f"{model_stage}_{name}_timeline"] = repr_data[model_stage]["timelines"][name]

        metadata['skipped_words'] = list(skipped_words.values())

        # Write the compressed arrays and metadata to the run archive.
        archive = self.neural_repr_files[architecture]

        with tempfile.NamedTemporaryFile(dir=self.neural_repr_dir, suffix='.npz', delete=False) as temporary:
            temporary_path = Path(temporary.name)

        try:
            np.savez_compressed(temporary_path, metadata=np.array(json.dumps(metadata,
                ensure_ascii=False)), **model_repr)
            os.replace(temporary_path, archive)
        finally:
            temporary_path.unlink(missing_ok=True)

        self.neural_repr_metadata = metadata
        self.neural_repr_file = archive

    # Record individual-run vowel-interval and word-timeline scores.
    def record_neural_lp(self, analysis_results) -> None:

        neural_lp_store = self.neural_lp_store

        # Collect the model stages and shared acoustic baselines.
        runs = []

        for run_record in analysis_results['run_data']:
            for model_stage in hp.model_stages:
                runs.append((run_record['metadata'], model_stage, run_record['scores'][model_stage],
                    run_record['timeline_scores'][model_stage]))

        for raw in analysis_results['raw_runs']:
            language, property_name, direction = raw['setting']
            metadata = dict(language=language, property=property_name, directionality=direction,
                run_num=raw['run_num'], modality='shared_input', condition='shared_input')
            runs.append((metadata, 'shared', {'input_acoustics': raw['scores']}, raw['timeline_scores']))

        for metadata, model_stage, vowels, timelines in runs:
            run_metadata = dict(
                trial_num=metadata.get('trial_num', ''), language=metadata['language'],
                modality='shared_input' if model_stage == 'shared' else metadata['modality'],
                directionality=metadata['directionality'], property=metadata['property'],
                    condition=metadata['condition'],
                run_num=metadata['run_num'], epoch=-1 if model_stage == 'initial'
                    else metadata.get('epoch', '') if model_stage == 'final' else '',
            )

            # Record one row per vowel-interval linear probing task.
            for model_component, tasks in vowels.items():
                for task, stats in tasks.items():
                    source, target_feature = task.split('_to_')
                    target, feature = target_feature.split('_', 1)
                    row = dict(run_metadata, analysis='vowel_interval_lp', model_stage=model_stage,
                        model_component=model_component,
                             source_position=source, target_position=target, feature=feature,
                                 score=stats['score'])
                    for column in neural_lp_store:
                        neural_lp_store[column].append(row.get(column, ''))

            # Record one row per timeline position and linear probing task.
            for structure, vectors in timelines.items():
                for model_component, panel in vectors.items():
                    for task, sequence in panel['tasks'].items():
                        target, feature = task.split('_', 1)
                        steps = (100*(np.arange(len(sequence))+.5)/len(sequence)).tolist() if model_component.startswith('decoder') else np.linspace(0, 100, len(sequence)).tolist()
                        for timestep, stats in zip(steps, sequence):
                            row = dict(run_metadata, analysis='word_timeline_lp',
                                model_stage=model_stage, model_component=model_component,
                                     target_position=target, word_structure=structure,
                                         timestep=float(timestep), feature=feature, score=stats['score'])
                            for column in neural_lp_store:
                                neural_lp_store[column].append(row.get(column, ''))

    # Record individual-run neural-to-reference and neural-to-neural scores.
    def record_neural_rsa(self, analysis_results) -> None:

        neural_rsa_store = self.neural_rsa_store

        for metric, run_data in analysis_results['rsa_run_data'].items():
            runs = [(run_record['metadata'], run_record['rsa'], None) for run_record in run_data]
            runs.extend((pair['left_metadata'], pair['scores'], pair['right_metadata'])
                for pair in analysis_results['rsa_pairs'][metric])
            for metadata, scores, peer in runs:
                run_metadata = dict(
                    trial_num=metadata['trial_num'], language=metadata['language'],
                    modality=metadata['modality'],
                    directionality=metadata['directionality'], property=metadata['property'],
                        condition=metadata['condition'],
                    run_num=metadata['run_num'],
                )
                for model_stage, model_stage_scores in scores.items():
                    # Collect the reference comparisons and representation pairs.
                    entries = []
                    if peer is not None:
                        for position, firsts in model_stage_scores.items():
                            for first, seconds in firsts.items():
                                for second, stats in seconds.items():
                                    entries.append(('neural_to_neural', position, first, second, '', '',
                                        stats))
                    else:
                        for family in ('within_position', 'cross_position', 'within_category',
                            'within_category_average', 'across_category', 'neural'):
                            for position, model_components in model_stage_scores[family].items():
                                for model_component, values in model_components.items():
                                    if family=='neural':
                                        for other, stats in values.items():
                                            entries.append(('neural_to_neural', position,
                                                model_component, other, '', '', stats))
                                    elif family=='within_category':
                                        for vowel, references in values.items():
                                            for reference_rdm, stats in references.items():
                                                entries.append((family, position, model_component, '',
                                                    reference_rdm, vowel, stats))
                                    else:
                                        for reference_rdm, stats in values.items():
                                            entries.append((family, position, model_component, '',
                                                reference_rdm, '', stats))

                    # Record the vowel positions, V2 status and individual-run score.
                    for family, position, model_component, other, reference_rdm, vowel, stats in entries:
                        status = ''
                        if family=='within_position':source, target = position.split('_to_')
                        elif family=='cross_position':source, target, status = 'V1', 'V2', position
                        else:
                            source = target = position.split('_')[0]
                            if position.startswith('V2_'):status = position.split('_', 1)[1]
                        row = dict(run_metadata, epoch=-1 if model_stage == 'initial'
                            else metadata['epoch'], analysis=family, distance=metric,
                                 model_stage=model_stage, model_component=model_component,
                                     comparison_model_component=other, reference_rdm=reference_rdm,
                                 source_position=source, target_position=target, v2_status=status,
                                     phoneme=vowel, score=stats['rho'])
                        if other:
                            right = peer if peer is not None else metadata
                            row.update(comparison_trial_num=right['trial_num'],
                                comparison_modality=right['modality'])
                        for column in neural_rsa_store:
                            neural_rsa_store[column].append(row.get(column, ''))
