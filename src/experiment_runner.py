import os
import random
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import random_split

from language_registry import languages
from audio_dataset import AudioDataset
from audio_network_t1 import AudioSeq2Seq as AudioSeq2SeqT1
from audio_network_t2 import AudioSeq2Seq as AudioSeq2SeqT2
from audio_recorder import AudioRecorder
from audio_trainer import AudioTrainer
from feature_dataset import FeatureDataset
from feature_network import FeatureSeq2Seq
import hyper_params as hp
from text_dataset import TextDataset
from text_network import TextSeq2Seq
from text_recorder import TextRecorder
from text_trainer import TextTrainer


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prepare_annotations_file(
    language,
    trial_num: str,
    run_num: int,
    directionality: str,
    condition: str,
) -> str:
    output_dir = os.path.join(
        "dataset",
        "_".join(part for part in [trial_num, hp.lang_name, hp.property, "generated_data"] if part),
    )
    os.makedirs(output_dir, exist_ok=True)
    variant = "aud_vowel" if "aud_vowel" in language.variants else None
    annotations_file = language.generate_stimuli(
        seed=hp.base_seed + run_num,
        sample_proportion=hp.data_proportion,
        property=hp.property,
        directionality=directionality,
        variant=variant,
        output_dir=output_dir,
        run_num=run_num,
    )[condition]
    return annotations_file


def text(trial_num: str, runs: range, resume_model_file: Optional[str] = None) -> None:
    os.makedirs(os.path.join(
        "output",
        "_".join(part for part in [trial_num, hp.lang_name, hp.property, "txt"] if part),
    ),
                exist_ok=True)

    for directionality in hp.directionality:
        for condition in hp.conditions:
            print(" - Instantiating language pattern:")
            language = languages[hp.lang_name]

            for run_num in runs:
                set_seed(hp.base_seed + run_num)
                print(" - Loading dataset:")
                annotations_file = prepare_annotations_file(
                    language,
                    trial_num,
                    run_num,
                    directionality,
                    condition,
                )
                dataset = TextDataset(
                    annotations_file,
                    hp.special_tokens,
                    device=hp.device,
                )
                
                print(" - Splitting dataset:")
                train_data, valid_data, test_data = random_split(dataset, hp.text_data_split_ratio)

                print(" - Creating dataloader:")
                train_dataloader = dataset.get_dataloader(train_data, hp.batch_size)
                valid_dataloader = dataset.get_dataloader(valid_data, hp.batch_size)
                test_dataloader = dataset.get_dataloader(test_data, hp.batch_size)

                print(" - Initializing model:")
                encoder_input_dim = len(dataset.ur_alphabet)
                decoder_input_dim = len(dataset.sr_alphabet)
                output_dim = len(dataset.sr_alphabet)
                seq2seq = TextSeq2Seq(
                    encoder_input_dim,
                    decoder_input_dim,
                    output_dim,
                    device=hp.device,
                )

                for name, param in seq2seq.named_parameters():
                    if "embedding.weight" in name:
                        nn.init.uniform_(param.data, a=hp.embedding_init_low, b=hp.embedding_init_high)

                print(" - Preparing data recorder:")
                recorder = TextRecorder(
                    dataset,
                    trial_num,
                    language,
                    "txt",
                    directionality,
                    condition,
                    run_num,
                )

                print(" - Training and evaluating model:")
                rep = TextTrainer(seq2seq, recorder, resume_model_file=resume_model_file)
                if hp.run_mode == "train and evaluate":
                    rep.run(
                        train_dataloader,
                        test_dataloader,
                        "test",
                    )
                    rep.evaluate_attention(test_dataloader, eval_epoch=hp.n_epochs - 1)
                    rep.evaluate_embedding()
                elif hp.run_mode == "tuning":
                    rep.run(train_dataloader, valid_dataloader, "valid")
                    rep.evaluate_attention(valid_dataloader, eval_epoch=hp.n_epochs - 1)
                    rep.evaluate_embedding()
                else:
                    rep.evaluate_attention(test_dataloader, eval_epoch=hp.n_epochs - 1)
                    rep.evaluate_embedding()


def feature(trial_num: str, runs: range, resume_model_file: Optional[str] = None) -> None:
    os.makedirs(os.path.join(
        "output",
        "_".join(part for part in [trial_num, hp.lang_name, hp.property, "fea"] if part),
    ),
                exist_ok=True)

    for directionality in hp.directionality:
        for condition in hp.conditions:
            print(" - Instantiating language pattern:")
            language = languages[hp.lang_name]
            feature_file = os.path.join("dataset", f"{language.lang_name}_features.xlsx")

            for run_num in runs:
                set_seed(hp.base_seed + run_num)
                print(" - Loading dataset:")
                annotations_file = prepare_annotations_file(
                    language,
                    trial_num,
                    run_num,
                    directionality,
                    condition,
                )
                dataset = FeatureDataset(
                    annotations_file,
                    feature_file,
                    hp.special_tokens,
                    device=hp.device,
                )
                
                print(" - Splitting dataset:")
                train_data, valid_data, test_data = random_split(dataset, hp.text_data_split_ratio)

                print(" - Creating dataloader:")
                train_dataloader = dataset.get_dataloader(train_data, hp.batch_size)
                valid_dataloader = dataset.get_dataloader(valid_data, hp.batch_size)
                test_dataloader = dataset.get_dataloader(test_data, hp.batch_size)

                print(" - Initializing model:")
                encoder_input_dim = len(dataset.ur_alphabet)
                decoder_input_dim = len(dataset.sr_alphabet)
                output_dim = len(dataset.sr_alphabet)
                encoder_embedding_weight = dataset.ur_embedding
                decoder_embedding_weight = dataset.sr_embedding

                seq2seq = FeatureSeq2Seq(
                    encoder_input_dim,
                    decoder_input_dim,
                    output_dim,
                    encoder_embedding_weight,
                    decoder_embedding_weight,
                    freeze=hp.freeze,
                    device=hp.device,
                )

                print(" - Preparing data recorder:")
                recorder = TextRecorder(
                    dataset,
                    trial_num,
                    language,
                    "fea",
                    directionality,
                    condition,
                    run_num,
                )

                print(" - Training and evaluating model:")
                rep = TextTrainer(seq2seq, recorder, resume_model_file=resume_model_file)
                if hp.run_mode == "train and evaluate":
                    rep.run(
                        train_dataloader,
                        test_dataloader,
                        "test",
                    )
                    rep.evaluate_attention(test_dataloader, eval_epoch=hp.n_epochs - 1)
                    rep.evaluate_embedding()
                elif hp.run_mode == "tuning":
                    rep.run(train_dataloader, valid_dataloader, "valid")
                    rep.evaluate_attention(valid_dataloader, eval_epoch=hp.n_epochs - 1)
                    rep.evaluate_embedding()
                else:
                    rep.evaluate_attention(test_dataloader, eval_epoch=hp.n_epochs - 1)
                    rep.evaluate_embedding()


def audio(audio_model: str, trial_num: str, runs: range, resume_model_file: Optional[str] = None) -> None:
    os.makedirs(os.path.join(
        "output",
        "_".join(part for part in [
            trial_num, hp.lang_name, hp.property, f"aud_{audio_model}",
        ] if part),
    ),
                exist_ok=True)

    for directionality in hp.directionality:
        for condition in hp.conditions:
            print(" - Instantiating language pattern:")
            language = languages[hp.lang_name]
            audio_dir = os.path.join(hp.audio_root, hp.lang_name)

            for run_num in runs:
                set_seed(hp.base_seed + run_num)
                print(" - Loading dataset:")
                annotations_file = prepare_annotations_file(
                    language,
                    trial_num,
                    run_num,
                    directionality,
                    condition,
                )
                dataset = AudioDataset(
                    annotations_file,
                    audio_dir,
                    hp.special_tokens,
                    wav2mel=True,
                    power2db=True,
                    device=hp.device,
                )
                
                print(" - Splitting dataset:")
                train_data, valid_data, test_data = random_split(dataset, hp.audio_data_split_ratio)

                print(" - Creating dataloader:")
                train_dataloader = dataset.get_dataloader(train_data, hp.batch_size)
                valid_dataloader = dataset.get_dataloader(valid_data, hp.batch_size)
                test_dataloader = dataset.get_dataloader(test_data, hp.batch_size)

                print(" - Initializing model:")
                encoder_input_dim = hp.n_mels
                decoder_input_dim = len(dataset.sr_alphabet)
                synthsizer_input_dim = hp.n_mels
                text_output_dim = len(dataset.sr_alphabet)
                audio_output_dim = hp.n_mels

                if audio_model == "t1":
                    seq2seq = AudioSeq2SeqT1(
                        encoder_input_dim,
                        decoder_input_dim,
                        synthsizer_input_dim,
                        text_output_dim,
                        audio_output_dim,
                        device=hp.device,
                    )
                else:
                    seq2seq = AudioSeq2SeqT2(
                        encoder_input_dim,
                        decoder_input_dim,
                        synthsizer_input_dim,
                        text_output_dim,
                        audio_output_dim,
                        device=hp.device,
                    )

                print(" - Preparing data recorder:")
                modality_suffix = f"aud_{audio_model}"
                if hp.run_mode == "interpretability":
                    # Check before the recorder creates the model directory.
                    result_root = "_".join(part for part in [hp.lang_name, hp.property, modality_suffix] if part)
                    run_tail = f"{directionality}_{condition}_run{run_num}_model_files"
                    model_dir = os.path.join(
                        "output", f"{trial_num}_{result_root}", f"{result_root}_model_files",
                        f"{result_root}_{run_tail}",
                    )
                    if not os.path.exists(model_dir):
                        legacy_root = "_".join(part for part in [hp.lang_name, hp.property, "aud"] if part)
                        legacy_dir = os.path.join(
                            "output", f"{trial_num}_{legacy_root}", f"{legacy_root}_model_files",
                            f"{legacy_root}_{run_tail}",
                        )
                        if not os.path.isdir(legacy_dir):
                            raise FileNotFoundError(
                                f"No interpretability checkpoint directory at {model_dir} or {legacy_dir}"
                            )
                        modality_suffix = "aud"
                        print(f"Interpretability: using legacy checkpoint directory {legacy_dir}")
                recorder = AudioRecorder(
                    dataset,
                    trial_num,
                    language,
                    modality_suffix,
                    directionality,
                    condition,
                    run_num,
                )

                print(" - Training and evaluating model:")
                rep = AudioTrainer(seq2seq, recorder, resume_model_file=resume_model_file)
                if hp.run_mode == "train and evaluate":
                    rep.run(
                        train_dataloader,
                        test_dataloader,
                        "test",
                    )
                    rep.evaluate_attention(test_dataloader, eval_epoch=hp.n_epochs - 1)
                    rep.evaluate_embedding()
                    rep.evaluate_audio_embedding(test_dataloader, eval_epoch=hp.n_epochs - 1)
                elif hp.run_mode == "tuning":
                    rep.run(train_dataloader, valid_dataloader, "valid")
                    rep.evaluate_attention(valid_dataloader, eval_epoch=hp.n_epochs - 1)
                    rep.evaluate_embedding()
                    rep.evaluate_audio_embedding(valid_dataloader, eval_epoch=hp.n_epochs - 1)
                elif hp.run_mode == "inspection":
                    rep.evaluate_attention(test_dataloader, eval_epoch=hp.n_epochs - 1)
                    rep.evaluate_embedding()
                    rep.evaluate_audio_embedding(test_dataloader, eval_epoch=hp.n_epochs - 1)
                else:
                    rep.evaluate_representations(test_dataloader, eval_epoch=hp.n_epochs - 1)


def run_experiment(
    modality: str,
    trial_num: str,
    runs: range,
    resume_model_file: Optional[str] = None,
) -> None:
    if modality == "text":
        text(trial_num, runs, resume_model_file=resume_model_file)
    elif modality == "feature":
        feature(trial_num, runs, resume_model_file=resume_model_file)
    else:
        audio_model = modality.removeprefix("audio_")
        audio(audio_model, trial_num, runs, resume_model_file=resume_model_file)
