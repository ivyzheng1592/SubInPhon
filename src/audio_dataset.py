# created 2025/01/08
# updated 2025/03/31 incorporating source and target labels
# A script to load custom dataset with self-defined class inherited from torch Dataset

import os
from typing import Any, List, Tuple
import numpy as np
import pandas as pd
from scipy.io import wavfile
import torch
import torchaudio.transforms as T
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split, default_collate
from text_dataset import Alphabet
import hyper_params as hp


class AudioDataset(Dataset):
    def __init__(
        self,
        annotations_file: str,
        audio_dir: str,
        special_tokens: List[str],
        wav2mel: bool = True,
        power2db: bool = True,
        device: str = 'cuda',
    ) -> None:
        # get the list of ur and sr words
        # note that word text are separate from word reference for audio extraction
        self.device = device
        self.audio_dir = audio_dir
        self.annotations = pd.read_csv(annotations_file)
        self.ur_words = self.annotations["ur_string"]
        self.sr_words = self.annotations["sr_string"]
        self.ur_refs = self.annotations["ur_var"]
        self.sr_refs = self.annotations["sr_var"]

        # define special characters
        self.specials = special_tokens
        self.pad_idx = self.specials.index("<PAD>")

        # build ur alphabet
        self.ur_alphabet = Alphabet(self.specials)
        self.ur_alphabet.build_alphabet(self.ur_words)

        # build sr alphabet
        self.sr_alphabet = Alphabet(self.specials)
        self.sr_alphabet.build_alphabet(self.sr_words)

        # audio attributes
        self.sample_rate = hp.sample_rate
        self.n_samples = hp.n_samples
        self.n_mels = hp.n_mels
        self.hop_length = hp.hop_length

        # audio transformation
        self.wav2mel = wav2mel
        self.power2db = power2db
        self.mel_spectrogram = T.MelSpectrogram(
            sample_rate=self.sample_rate,
            n_fft=1024,
            hop_length=self.hop_length,
            n_mels=self.n_mels,
        ).to(self.device)
        self.db_spectrogram = T.AmplitudeToDB(stype="power").to(self.device)

    def __len__(self) -> int:
        return len(self.annotations)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # audio: [n_channels, n_samples]
        # retrieve source audio
        src_ref = self.ur_refs[index]
        src_path = os.path.join(self.audio_dir, src_ref + ".wav")
        # src_audio, src_sr = torchaudio.load_with_torchcodec(src_path)
        src_audio, src_sr = self._load_wav(src_path)
        src_audio = src_audio.to(self.device)

        # retrieve target audio
        trg_ref = self.sr_refs[index]
        trg_path = os.path.join(self.audio_dir, trg_ref + ".wav")
        # trg_audio, trg_sr = torchaudio.load_with_torchcodec(trg_path)
        trg_audio, trg_sr = self._load_wav(trg_path)
        trg_audio = trg_audio.to(self.device)

        # resample source and target audio
        src_audio = self._resampling(src_audio, src_sr)
        trg_audio = self._resampling(trg_audio, trg_sr)

        # pad waveforms to the same length
        src_audio, trg_audio = self._padding(src_audio, trg_audio)

        # transform source and target audio
        if self.wav2mel:  # [n_channels, n_freq, dur]
            src_audio = self._wav_to_mel(src_audio)
            trg_audio = self._wav_to_mel(trg_audio)
        if self.power2db:
            src_audio = self._power_to_db(src_audio)
            trg_audio = self._power_to_db(trg_audio)

        # get source text
        src = self.ur_words[index]
        src_vector = self.ur_alphabet.word2vec(src)
        src_tensor = torch.tensor(src_vector).to(self.device)

        # get target text
        trg = self.sr_words[index]
        trg_vector = self.sr_alphabet.word2vec(trg)
        trg_tensor = torch.tensor(trg_vector).to(self.device)

        return src_tensor, src_audio, trg_tensor, trg_audio

    def _load_wav(self, wav_path: str) -> Tuple[torch.Tensor, int]:
        sr, signal = wavfile.read(wav_path)
        assert np.issubdtype(signal.dtype, np.int16), (
            f"Expected signed 16-bit PCM samples in {wav_path}, got {signal.dtype}"
        )
        # Match TorchCodec's signed PCM16 scaling, where the minimum maps to -1.
        pcm_scale = -float(np.iinfo(np.int16).min)
        signal = signal.astype(np.float32) / pcm_scale
        signal = signal[np.newaxis, :]

        return torch.from_numpy(signal), sr

    def _resampling(self, signal: torch.Tensor, sr: int) -> torch.Tensor:
        # Normalize any mismatched source sample rate to the project rate.
        if sr != self.sample_rate:
            resampler = T.Resample(orig_freq=sr, new_freq=self.sample_rate).to(self.device)
            signal = resampler(signal)
        return signal

    def _padding(self, signal1: torch.Tensor, signal2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        length_signal1 = signal1.shape[-1]
        length_signal2 = signal2.shape[-1]
        assert (
            length_signal1 <= self.n_samples and length_signal2 <= self.n_samples
        ), f"Audio must have at most {self.n_samples} samples before padding!"

        signal1 = torch.nn.functional.pad(signal1, (0, self.n_samples - length_signal1))
        signal2 = torch.nn.functional.pad(signal2, (0, self.n_samples - length_signal2))
        return signal1, signal2

    def remove_padding(self, mel: torch.Tensor) -> torch.Tensor:
        # mel = [n_fre, dur]
        
        # keep frames containing at least one bin unequal to -100
        non_padding = mel.ne(-100).any(dim=0)
        return non_padding

    # converting waveform to mel spectrogram
    def _wav_to_mel(self, signal: torch.Tensor) -> torch.Tensor:
        signal = self.mel_spectrogram(signal)
        # [n_channels, n_mels, n_samples//hop_length+1]
        return signal

    # converting power scale to decibel scale in spectrogram
    # for readability of the spectrogram figure
    def _power_to_db(self, signal: torch.Tensor) -> torch.Tensor:
        signal = self.db_spectrogram(signal)
        return signal

    # Return the source audio reference for one UR string.
    def word_to_ur_ref(self, ur_word: str) -> str:
        match = self.ur_refs[self.ur_words == ur_word]
        if len(match) == 0:
            raise KeyError(f"No UR reference found for {ur_word}")
        return match.iloc[0]

    # Return the target audio reference for one SR string.
    def word_to_sr_ref(self, sr_word: str) -> str:
        match = self.sr_refs[self.sr_words == sr_word]
        if len(match) == 0:
            raise KeyError(f"No SR reference found for {sr_word}")
        return match.iloc[0]

    def split_dataset(self, data_split_ratio: List[float]) -> Any:
        return random_split(self, data_split_ratio)

    # Build the tensor assembly function for training or evaluation.
    def _get_collate_fn(self, batch_size: int, eval_mode: bool = False):
        def base_collate(
            batch: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            src_labels = [src_txt for src_txt, _, _, _ in batch]
            src_labels = nn.utils.rnn.pad_sequence(src_labels, batch_first=False, padding_value=self.pad_idx)
            src_audios = [src_aud for _, src_aud, _, _ in batch]
            src_audios = default_collate(src_audios)

            trg_labels = [trg_txt for _, _, trg_txt, _ in batch]
            trg_labels = nn.utils.rnn.pad_sequence(trg_labels, batch_first=False, padding_value=self.pad_idx)
            trg_audios = [trg_aud for _, _, _, trg_aud in batch]
            trg_audios = default_collate(trg_audios)
            return src_labels, src_audios, trg_labels, trg_audios

        def eval_collate(batch):
            # Fill the batch and retain the number of original items.
            n_items = len(batch)
            batch = batch + [batch[-1]] * (batch_size - n_items)
            return base_collate(batch), n_items

        return eval_collate if eval_mode else base_collate


    def get_dataloader(self, dataset: Dataset, batch_size: int, shuffle: bool = True) -> DataLoader:
        data_loader = DataLoader(
            dataset=dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=self._get_collate_fn(batch_size),
            drop_last=True,
        )
        return data_loader


    def get_eval_dataloader(self, dataset: Dataset, batch_size: int) -> DataLoader:
        # Include all evaluation items in dataset order.
        data_loader = DataLoader(
            dataset=dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=self._get_collate_fn(batch_size, eval_mode=True),
            drop_last=False,
            generator=torch.Generator().manual_seed(hp.base_seed),
        )
        return data_loader


if __name__ == "__main__":
    import utils
    from language_registry import languages

    print(" - Loading dataset:")
    language = languages[hp.lang_name]
    audio_dir = os.path.join(hp.audio_root, hp.lang_name)
    variant = "aud_vowel" if "aud_vowel" in language.variants else None
    annotations_file = language.generate_stimuli(
        seed=hp.base_seed,
        sample_proportion=hp.data_proportion,
        property=hp.property,
        directionality=hp.directionality[0],
        variant=variant,
        output_dir="dataset",
    )[hp.conditions[0]]
    annotations = pd.read_csv(annotations_file)
    print(f"Dataset size: {len(annotations)}")
    print(f"Sample data token: {annotations.iloc[0]}")

    print(" - Audio preprocessing:")
    audio_dataset = AudioDataset(annotations_file, audio_dir, hp.special_tokens,
                                 wav2mel=True, power2db=True, device='cpu')
    src_txt, src_aud, trg_txt, trg_aud = audio_dataset[0]
    print(f"Sample source text: {src_txt.shape}")
    print(f"Sample target text: {trg_txt.shape}")
    print(f"Sample source audio: {src_aud.shape}")
    print(f"Sample target audio: {trg_aud.shape}")

    utils.plot_spectrogram(src_aud, trg_aud, "src", "trg")

    print(" - Creating dataloader:")
    audio_dataloader = audio_dataset.get_dataloader(audio_dataset, hp.batch_size)
    dataiter = iter(audio_dataloader)
    source_text, source_audio, target_text, target_audio = next(dataiter)
    print(f"Sample source text: {source_text.shape}")
    print(f"Sample target text: {target_text.shape}")
    print(f"Sample source audio: {source_audio.shape}")
    print(f"Sample target audio: {target_audio.shape}")
