import csv
import html
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Sequence

from matplotlib import font_manager

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d import proj3d
import numpy as np
from adjustText import adjust_text
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from plotly.offline import get_plotlyjs
from sklearn.decomposition import PCA
import torch


from audio_interpretability import analyze_neural_repr, neural_repr_setting
import hyper_params as hp

ACOUS_STEPS = hp.acous_steps
_COMPONENT_LABELS = {
    "encoder_f": "Encoder layer 2 · forward",
    "encoder_b": "Encoder layer 2 · backward",
    "decoder_context": "Decoder attention context",
    "decoder": "Decoder LSTM layer 1",
    "synthesizer_context": "Synthesizer context / upsampled representation",
    "synthesizer": "Synthesizer LSTM layer 2",
}
_COMPONENT_LABELS["encoder"] = "Encoder layer 2 · forward + backward"
_COMPONENT_LABELS["output_acoustics"] = "Model output acoustics"
LP_REPRS = {name: _COMPONENT_LABELS[name] for name in hp.lp_reprs}
RSA_REPRS = {name: _COMPONENT_LABELS[name] for name in hp.rsa_reprs}

CONDITION_COLORS = {"harmony": "#D53E4F", "disharmony": "#3288BD"}
MODEL_STAGES = {"initial": "Before training", "final": "After training"}


RSA_REFERENCES = {
    "underlying_backness": "Underlying backness",
    "underlying_height": "Underlying height",
    "input_acoustics": "Input acoustics",
    "target_acoustics": "Gold target acoustics",
}





font_manager.fontManager.addfont("/usr/share/fonts/truetype/doulos/DoulosSIL-Regular.ttf")


EMBED_NEW_IDX = [
    "m", "n", "ŋ", "p", "t", "k", "b", "d", "g", "f", "s", "θ", "ʃ", "v", "z", "ð", "ʒ", "h",
    "i", "e", "u", "o", "ɪ", "ɛ", "ʊ", "ɔ",
]
FOCUS_EMBED_NEW_IDX = ["i", "e", "u", "o", "ɪ", "ɛ", "ʊ", "ɔ"]

# Hand-picked embedding palette assembled from Plotly built-in continuous scales.
# The first 9 colors come from `px.colors.sequential.matter`, the next 9 from
# `px.colors.diverging.delta`, and the final 8 from a reordered subset of
# `px.colors.diverging.Spectral` (the ColorBrewer Spectral palette).
COLOR_PALETTE = [
    "rgb(138, 29, 99)", "rgb(107, 24, 93)", "rgb(76, 21, 80)",
    "rgb(250, 205, 145)", "rgb(246, 173, 119)", "rgb(240, 142, 98)",
    "rgb(216, 80, 83)", "rgb(195, 56, 90)", "rgb(168, 40, 96)",
    "rgb(18, 78, 43)", "rgb(34, 120, 36)", "rgb(115, 152, 5)", "rgb(195, 182, 59)",
    "rgb(140, 193, 186)", "rgb(60, 154, 171)", "rgb(30, 110, 161)", "rgb(38, 62, 144)",
    "rgb(239, 226, 156)",
    "rgb(158,1,66)", "rgb(213,62,79)", "rgb(94,79,162)", "rgb(50,136,189)",
    "rgb(244,109,67)", "rgb(253,174,97)", "rgb(102,194,165)", "rgb(171,221,164)",
]

# Focused vowel palette taken from a reordered 8-color subset of Plotly's
# `px.colors.diverging.Spectral`, which is based on the ColorBrewer Spectral palette.
FOCUS_COLOR_PALETTE = [
    "rgb(158,1,66)", "rgb(213,62,79)", "rgb(94,79,162)", "rgb(50,136,189)",
    "rgb(244,109,67)", "rgb(253,174,97)", "rgb(102,194,165)", "rgb(171,221,164)",
]


def _rgb_to_hex(color: str) -> str:
    channels = color.removeprefix("rgb(").removesuffix(")").split(",")
    return "#{:02x}{:02x}{:02x}".format(*(int(channel.strip()) for channel in channels))


def _build_color_map(labels: Sequence[Any], palette: Sequence[str]) -> Dict[Any, str]:
    return {label: palette[i % len(palette)] for i, label in enumerate(labels)}


def _build_legend_handles(labels: Sequence[str], colors: Mapping[str, str], marker_size: float) -> List[Line2D]:
    return [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            markerfacecolor=colors[label],
            markeredgecolor=colors[label],
            markersize=marker_size,
            alpha=1.0,
            label=label,
        )
        for label in labels
    ]


# File I/O

# Save one recorder or embedding store to CSV.
def save_to_file(data_store: Mapping[str, Any], save_file: str) -> None:
    data_df = pd.DataFrame(data_store)

    # Append rows to an existing CSV or create a new CSV with headers.
    if os.path.exists(save_file):
        data_df.to_csv(save_file, header=False, index=False, mode="a")
    else:
        data_df.to_csv(save_file, header=True, index=False, mode="w")


# Basic signal plots

# Plot one waveform for quick inspection.
def plot_waveform(waveform: torch.Tensor, sample_rate: int, title: str = "Waveform") -> None:
    waveform = waveform.cpu().numpy()
    time_axis = torch.arange(0, waveform.shape[1]) / sample_rate

    fig, axs = plt.subplots()
    axs.set_xlabel("time")
    axs.set_ylabel("amplitude")
    axs.plot(time_axis, waveform[0], linewidth=1)
    axs.grid(visible=True)
    fig.suptitle(title)
    plt.close()


# Plot two spectrograms side by side.
def plot_spectrogram(
    spectrogram1: torch.Tensor,
    spectrogram2: torch.Tensor,
    spectrogram1_name: str,
    spectrogram2_name: str,
    title: str = "Spectrogram",
) -> None:
    spectrogram1 = spectrogram1[0]
    spectrogram2 = spectrogram2[0]

    fig, (axs1, axs2) = plt.subplots(1, 2, sharey="all")
    axs1.set_xlabel("frame")
    axs2.set_xlabel("frame")
    axs1.set_ylabel("mel freq")
    axs1.set_title(spectrogram1_name)
    axs2.set_title(spectrogram2_name)
    axs1.imshow(spectrogram1, origin="lower", aspect="auto")
    axs2.imshow(spectrogram2, origin="lower", aspect="auto")
    fig.suptitle(title)
    plt.close()


# Accuracy plots

# Plot text training loss and accuracy.
def plot_txt_acc(acc_store: Mapping[str, Any], acc_plot: str) -> None:
    acc_data = pd.DataFrame(acc_store)

    train_data = acc_data[acc_data["record_type"] == "train"]
    valid_data = acc_data[acc_data["record_type"] == "valid"]
    test_data = acc_data[acc_data["record_type"] == "test"]

    # Plot train, valid, and test curves.
    fig, (ax1, ax2) = plt.subplots(2, 1, sharex="all", figsize=(6, 6))
    ax1.plot(train_data["epoch"], train_data["loss"], label="train")
    ax1.plot(valid_data["epoch"], valid_data["loss"], label="valid")
    ax1.plot(test_data["epoch"], test_data["loss"], label="test")
    ax1.legend()
    ax1.set_title("Loss")
    ax1.set_ylim(-0.1, 3.1)

    ax2.plot(train_data["epoch"], train_data["acc"], label="train")
    ax2.plot(valid_data["epoch"], valid_data["acc"], label="valid")
    ax2.plot(test_data["epoch"], test_data["acc"], label="test")
    ax2.legend()
    ax2.set_title("Acc")
    ax2.set_ylim(-0.05, 1.05)

    plt.savefig(acc_plot)
    plt.close()


# Plot audio training losses and prediction accuracy.
def plot_aud_acc(acc_store: Mapping[str, Any], acc_plot: str) -> None:
    acc_data = pd.DataFrame(acc_store)

    train_data = acc_data[acc_data["record_type"] == "train"]
    valid_data = acc_data[acc_data["record_type"] == "valid"]
    test_data = acc_data[acc_data["record_type"] == "test"]

    # Plot reconstruction loss, prediction loss, and prediction accuracy.
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, sharex="all", figsize=(6, 8))
    ax1.plot(train_data["epoch"], train_data["rec_loss"], label="train")
    ax1.plot(valid_data["epoch"], valid_data["rec_loss"], label="valid")
    ax1.plot(test_data["epoch"], test_data["rec_loss"], label="test")
    ax1.legend()
    ax1.set_title("Reconstruction Loss")
    ax1.set_ylim(-0.5, 20.5)

    ax2.plot(train_data["epoch"], train_data["pred_loss"], label="train")
    ax2.plot(valid_data["epoch"], valid_data["pred_loss"], label="valid")
    ax2.plot(test_data["epoch"], test_data["pred_loss"], label="test")
    ax2.legend()
    ax2.set_title("Prediction Loss")
    ax2.set_ylim(-0.1, 3.1)

    ax3.plot(train_data["epoch"], train_data["pred_acc"], label="train")
    ax3.plot(valid_data["epoch"], valid_data["pred_acc"], label="valid")
    ax3.plot(test_data["epoch"], test_data["pred_acc"], label="test")
    ax3.legend()
    ax3.set_title("Prediction Acc")
    ax3.set_ylim(-0.05, 1.05)

    plt.savefig(acc_plot)
    plt.close()


# Attention plots

# Plot text attention weights.
def plot_txt_att(ur: Sequence[str], sr: Sequence[str], attention: torch.Tensor, att_plot: str) -> None:
    attention = attention.cpu().numpy()

    with plt.rc_context({"font.family": "Doulos SIL", "font.size": 10}):
        fig, ax = plt.subplots(1, 1, figsize=(3.5, 3.25), layout="constrained")
        im = ax.matshow(attention, cmap="bone")
        ax.set_xticks(ticks=np.arange(len(ur)), labels=ur)
        for label in ax.get_xticklabels():
            if label.get_text() in ("<SOS>", "<EOS>"):
                label.set_rotation(90)
        ax.set_yticks(ticks=np.arange(len(sr)), labels=sr)
        ax.tick_params(axis="both", labelsize=10)
        colorbar = fig.colorbar(im)
        colorbar.ax.tick_params(labelsize=10)
        plt.savefig(att_plot, dpi=300)
        plt.close()


# Plot audio/text attention for one example.
def plot_aud_att(
    ur_aud: torch.Tensor,
    sr_txt: Sequence[str],
    sr_aud: torch.Tensor,
    txt_attention: torch.Tensor,
    aud_attention: torch.Tensor,
    txt_att_plot: str,
    aud_att_plot: str,
) -> None:
    ur_aud = ur_aud.cpu().numpy()
    sr_aud = sr_aud.cpu().numpy()
    txt_attention = txt_attention.cpu().numpy()
    aud_attention = aud_attention.cpu().numpy()

    # Plot source spectrogram and text-decoder attention.
    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(6, 6), gridspec_kw={"height_ratios": [1, 1]})
    ax1.imshow(ur_aud, origin="lower", aspect="auto")
    ax2.imshow(txt_attention, origin="lower", aspect="auto", cmap="bone")
    ax2.set_yticks(ticks=np.arange(len(sr_txt)), labels=sr_txt)
    plt.tight_layout()
    plt.savefig(txt_att_plot, dpi=300)
    plt.close()

    # Plot source spectrogram, target spectrogram, and audio attention.
    fig, axs = plt.subplots(2, 2, figsize=(12, 6))
    axs[0, 0].axis("off")
    axs[0, 1].imshow(ur_aud, origin="lower", aspect="auto")
    axs[1, 0].imshow(sr_aud, origin="lower", aspect="auto")
    axs[1, 1].imshow(aud_attention, origin="lower", aspect="auto", cmap="bone")
    plt.tight_layout()
    plt.savefig(aud_att_plot, dpi=300)
    plt.close()


# Embedding plots

# Place labels in the fixed camera's projected view without moving the 3D points.
def _place_projected_labels(fig, ax) -> None:
    fig.canvas.draw()
    labels = list(ax.texts)
    projected = np.array([proj3d.proj_transform(*text.get_position_3d(), ax.get_proj())[:2]
                          for text in labels])
    texts = []
    for text, (x, y) in zip(labels, projected):
        texts.append(ax.text2D(x, y, text.get_text(), ha="center", va="center"))
        text.remove()
    adjust_text(texts, x=projected[:, 0], y=projected[:, 1], ax=ax, iter_lim=200)
    for text, xy in zip(texts, projected):
        offset = ax.transData.transform(text.get_position()) - ax.transData.transform(xy)
        if np.linalg.norm(offset) > 8 * fig.dpi / 72:
            ax.annotate("", xy, xytext=text.get_position(),
                        arrowprops={"arrowstyle": "-", "color": "0.5", "lw": 0.4})


# Plot one static 3D embedding snapshot.
def plot_embed(
    embed_store: Mapping[str, Any],
    focus_list: Sequence[str],
    embed_plot: str,
    plot_option: str = "focus",
) -> None:
    embed_df = pd.DataFrame.from_dict(embed_store, orient="index")
    focus_embed_df = embed_df[embed_df.index.isin(focus_list)].reindex(FOCUS_EMBED_NEW_IDX).dropna(how="all")
    all_embed_df = embed_df.reindex(EMBED_NEW_IDX).dropna(how="all")

    focus_pca = PCA(n_components=3)
    focus_reduced_data = focus_pca.fit_transform(focus_embed_df)
    focus_reduced_df = pd.DataFrame(data=focus_reduced_data, columns=["pc1", "pc2", "pc3"])
    focus_reduced_df["phoneme"] = focus_embed_df.index
    focus_embed_colors = {
        phoneme: _rgb_to_hex(color)
        for phoneme, color in _build_color_map(FOCUS_EMBED_NEW_IDX, FOCUS_COLOR_PALETTE).items()
    }

    plt.rcParams.update({"font.size": 5})

    if plot_option == "all":
        all_pca = PCA(n_components=3)
        all_reduced_data = all_pca.fit_transform(all_embed_df)
        all_reduced_df = pd.DataFrame(data=all_reduced_data, columns=["pc1", "pc2", "pc3"])
        all_reduced_df["phoneme"] = all_embed_df.index
        all_embed_colors = {
            phoneme: _rgb_to_hex(color)
            for phoneme, color in _build_color_map(EMBED_NEW_IDX, COLOR_PALETTE).items()
        }

        with plt.rc_context({"font.family": "Doulos SIL", "font.size": 10}):
            fig = plt.figure(figsize=(4, 5.5))
            all_ax = fig.add_subplot(211, projection="3d")
            focus_ax = fig.add_subplot(212, projection="3d")
            all_ax.set_position([0.00, 0.60, 0.70, 0.40])
            focus_ax.set_position([0.00, 0.10, 0.70, 0.40])
            fig.text(0.35, 0.53, "(a) Phoneme embedding", ha="center")
            fig.text(0.35, 0.03, "(b) Vowel embedding", ha="center")

            for i in focus_reduced_df.index:
                focus_ax.scatter(
                    xs=focus_reduced_df.loc[i, "pc1"],
                    ys=focus_reduced_df.loc[i, "pc2"],
                    zs=focus_reduced_df.loc[i, "pc3"],
                    s=20.25,
                    linewidths=0,
                    color=focus_embed_colors[focus_reduced_df.loc[i, "phoneme"]],
                    label=focus_reduced_df.loc[i, "phoneme"],
                )
                focus_ax.text(
                    x=focus_reduced_df.loc[i, "pc1"],
                    y=focus_reduced_df.loc[i, "pc2"],
                    z=focus_reduced_df.loc[i, "pc3"],
                    s=focus_reduced_df.loc[i, "phoneme"],
                    ha="left",
                    va="bottom",
                )
            focus_ax.set_xlabel("pc1")
            focus_ax.set_ylabel("pc2")
            focus_ax.set_zlabel("pc3")

            for i in all_reduced_df.index:
                all_ax.scatter(
                    xs=all_reduced_df.loc[i, "pc1"],
                    ys=all_reduced_df.loc[i, "pc2"],
                    zs=all_reduced_df.loc[i, "pc3"],
                    s=20.25,
                    linewidths=0,
                    color=all_embed_colors[all_reduced_df.loc[i, "phoneme"]],
                    label=all_reduced_df.loc[i, "phoneme"],
                )
                all_ax.text(
                    x=all_reduced_df.loc[i, "pc1"],
                    y=all_reduced_df.loc[i, "pc2"],
                    z=all_reduced_df.loc[i, "pc3"],
                    s=all_reduced_df.loc[i, "phoneme"],
                    ha="left",
                    va="bottom",
                )
            all_ax.set_xlabel("pc1")
            all_ax.set_ylabel("pc2")
            all_ax.set_zlabel("pc3")

            legend_handles = _build_legend_handles(EMBED_NEW_IDX, all_embed_colors, marker_size=4)
            fig.legend(
                handles=legend_handles,
                loc="center right",
                bbox_to_anchor=(0.95, 0.5),
                ncol=1,
                frameon=False,
                fontsize=10,
                handletextpad=0.2,
                columnspacing=0.5,
            )
            for ax in (all_ax, focus_ax):
                ax.tick_params(axis="both", which="major", pad=0)
                for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
                    axis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
                _place_projected_labels(fig, ax)
    else:
        fig = plt.figure(figsize=(3, 2.5))
        ax = fig.add_subplot(111, projection="3d")
        ax.set_position([0.0, 0.25, 0.7, 0.7])
        for i in focus_reduced_df.index:
            ax.scatter(
                xs=focus_reduced_df.loc[i, "pc1"],
                ys=focus_reduced_df.loc[i, "pc2"],
                zs=focus_reduced_df.loc[i, "pc3"],
                s=5,
                color=focus_embed_colors[focus_reduced_df.loc[i, "phoneme"]],
                label=focus_reduced_df.loc[i, "phoneme"],
            )
            ax.text(
                x=focus_reduced_df.loc[i, "pc1"],
                y=focus_reduced_df.loc[i, "pc2"],
                z=focus_reduced_df.loc[i, "pc3"],
                s=focus_reduced_df.loc[i, "phoneme"],
                ha="left",
                va="bottom",
            )
        ax.set_xlabel("pc1")
        ax.set_ylabel("pc2")
        ax.set_zlabel("pc3")
        legend_handles = _build_legend_handles(FOCUS_EMBED_NEW_IDX, focus_embed_colors, marker_size=3)
        fig.legend(
            handles=legend_handles,
            loc="center left",
            bbox_to_anchor=(0.85, 0.6),
            ncol=1,
            frameon=False,
            fontsize=5,
            handletextpad=0.2,
            columnspacing=0.5,
        )

    plt.savefig(embed_plot, dpi=300)
    plt.close()


# Plot animated 3D embedding trajectories across epochs.
def plot_embed_updated(
    embed_store: Mapping[str, Mapping[str, Any]],
    focus_list: Sequence[str],
    embed_plot: str,
) -> None:
    dfs = []
    for key, value in embed_store.items():
        df = pd.DataFrame.from_dict(value, orient="index")
        df["phoneme"] = df.index
        df["file_name"] = key
        dfs.append(df)
    combined_df = pd.concat(dfs, ignore_index=True)

    # Extract run metadata from embedding file names.
    metadata = combined_df["file_name"].str.extract(
        r"^(?P<language>.+?)"
        r"(?:_(?P<property>[^_]+))?_(?P<modality>txt|fea|aud_t[12])_(?P<directionality>[^_]+)"
        r"_(?P<condition>[^_]+)_run(?P<run_num>\d+)"
        r"_epoch(?P<epoch>-?\d+)_(?P<suffix>.+)$"
    )
    metadata["property"] = metadata["property"].fillna("")
    required_columns = ["language", "modality", "directionality", "condition", "run_num", "epoch", "suffix"]
    if metadata[required_columns].isnull().any().any():
        bad_files = combined_df.loc[metadata[required_columns].isnull().any(axis=1), "file_name"].tolist()
        raise RuntimeError(f"Could not parse embedding metadata from file names: {bad_files}")
    metadata["run_num"] = metadata["run_num"].astype(int)
    metadata["epoch"] = metadata["epoch"].astype(int)
    combined_df = pd.concat([combined_df, metadata], axis=1)

    # Create a vowel-only dataframe for the focused trajectory plot.
    focus_combined_df = combined_df[combined_df["phoneme"].isin(focus_list)].reset_index()

    pca = PCA(n_components=3)
    reduced_data = pca.fit_transform(combined_df.loc[:, 0:10])
    reduced_df = pd.DataFrame(data=reduced_data, columns=["pc1", "pc2", "pc3"])

    focus_pca = PCA(n_components=3)
    focus_reduced_data = focus_pca.fit_transform(focus_combined_df.loc[:, 0:10])
    focus_reduced_df = pd.DataFrame(data=focus_reduced_data, columns=["pc1", "pc2", "pc3"])

    combined_df = pd.concat([combined_df, reduced_df], axis=1)
    focus_combined_df = pd.concat([focus_combined_df, focus_reduced_df], axis=1)

    phoneme = pd.CategoricalDtype(categories=EMBED_NEW_IDX, ordered=True)
    vowel = pd.CategoricalDtype(categories=FOCUS_EMBED_NEW_IDX, ordered=True)
    combined_df["phoneme"] = combined_df["phoneme"].astype(phoneme)
    focus_combined_df["phoneme"] = focus_combined_df["phoneme"].astype(vowel)

    # Sort by phoneme and epoch before building animation frames.
    combined_df = combined_df.sort_values(by=["phoneme", "epoch"], ascending=[True, True])
    focus_combined_df = focus_combined_df.sort_values(by=["phoneme", "epoch"], ascending=[True, True])

    phoneme_labels = EMBED_NEW_IDX
    vowel_labels = FOCUS_EMBED_NEW_IDX
    phoneme_colors = _build_color_map(phoneme_labels, COLOR_PALETTE)
    vowel_colors = _build_color_map(vowel_labels, FOCUS_COLOR_PALETTE)
    epochs = sorted(combined_df["epoch"].unique())

    # Build one 3D scatter trace from the selected dataframe rows.
    def build_trace(
        plot_df: pd.DataFrame,
        label: str,
        color: str,
        visible: Optional[bool] = None,
        showlegend: Optional[bool] = None,
    ) -> go.Scatter3d:
        trace_kwargs = {
            "x": plot_df["pc1"],
            "y": plot_df["pc2"],
            "z": plot_df["pc3"],
            "mode": "markers",
            "name": label,
            "legendgroup": label,
            "marker": {"size": 4, "color": color},
            "text": plot_df["phoneme"].astype(str),
            "hovertemplate": (
                "phoneme=%{text}<br>"
                "pc1=%{x}<br>pc2=%{y}<br>pc3=%{z}<extra></extra>"
            ),
        }
        if visible is not None:
            trace_kwargs["visible"] = visible
        if showlegend is not None:
            trace_kwargs["showlegend"] = showlegend

        return go.Scatter3d(
            **trace_kwargs,
        )

    initial_epoch = epochs[0]
    initial_phoneme_df = combined_df[combined_df["epoch"] == initial_epoch]
    initial_vowel_df = focus_combined_df[focus_combined_df["epoch"] == initial_epoch]

    traces = []
    for phoneme_label in phoneme_labels:
        plot_df = initial_phoneme_df[initial_phoneme_df["phoneme"] == phoneme_label]
        traces.append(
            build_trace(
                plot_df,
                phoneme_label,
                phoneme_colors[phoneme_label],
                visible=True,
                showlegend=True,
            )
        )
    for vowel_label in vowel_labels:
        plot_df = initial_vowel_df[initial_vowel_df["phoneme"] == vowel_label]
        traces.append(
            build_trace(
                plot_df,
                vowel_label,
                vowel_colors[vowel_label],
                visible=False,
                showlegend=False,
            )
        )

    phoneme_trace_count = len(phoneme_labels)
    vowel_trace_count = len(vowel_labels)

    # Build one animation frame per epoch with phoneme traces followed by vowel traces.
    frames = []
    for epoch in epochs:
        epoch_phoneme_df = combined_df[combined_df["epoch"] == epoch]
        epoch_vowel_df = focus_combined_df[focus_combined_df["epoch"] == epoch]
        frame_traces = []
        for phoneme_label in phoneme_labels:
            plot_df = epoch_phoneme_df[epoch_phoneme_df["phoneme"] == phoneme_label]
            frame_traces.append(build_trace(plot_df, phoneme_label, phoneme_colors[phoneme_label]))
        for vowel_label in vowel_labels:
            plot_df = epoch_vowel_df[epoch_vowel_df["phoneme"] == vowel_label]
            frame_traces.append(build_trace(plot_df, vowel_label, vowel_colors[vowel_label]))
        frames.append(
            go.Frame(
                name=str(epoch),
                data=frame_traces,
                traces=list(range(phoneme_trace_count + vowel_trace_count)),
            )
        )

    visibility_phoneme = [True] * phoneme_trace_count + [False] * vowel_trace_count
    visibility_vowel = [False] * phoneme_trace_count + [True] * vowel_trace_count

    slider_steps = [
        {
            "label": str(epoch),
            "method": "animate",
            "args": [
                [str(epoch)],
                {
                    "mode": "immediate",
                    "frame": {"duration": 0, "redraw": True},
                    "transition": {"duration": 0},
                },
            ],
        }
        for epoch in epochs
    ]

    fig = go.Figure(data=traces, frames=frames)
    fig.update_layout(
        title="Phoneme embedding",
        scene={
            "xaxis_title": "pc1",
            "yaxis_title": "pc2",
            "zaxis_title": "pc3",
        },
        legend={"itemsizing": "constant"},
        updatemenus=[
            {
                "type": "buttons",
                "direction": "right",
                "buttons": [
                    {
                        "label": "phoneme",
                        "method": "update",
                        "args": [
                            {"visible": visibility_phoneme, "showlegend": visibility_phoneme},
                            {"title": "Phoneme embedding"},
                        ],
                    },
                    {
                        "label": "vowel",
                        "method": "update",
                        "args": [
                            {"visible": visibility_vowel, "showlegend": visibility_vowel},
                            {"title": "Vowel embedding"},
                        ],
                    },
                    {
                        "label": "play",
                        "method": "animate",
                        "args": [
                            None,
                            {
                                "fromcurrent": True,
                                "frame": {"duration": 500, "redraw": True},
                                "transition": {"duration": 0},
                            },
                        ],
                    },
                    {
                        "label": "pause",
                        "method": "animate",
                        "args": [
                            [None],
                            {
                                "mode": "immediate",
                                "frame": {"duration": 0, "redraw": False},
                                "transition": {"duration": 0},
                            },
                        ],
                    },
                ],
                "x": 0,
                "y": 1.15,
            },
        ],
        sliders=[
            {
                "active": 0,
                "currentvalue": {"prefix": "epoch="},
                "pad": {"t": 40},
                "steps": slider_steps,
            },
        ],
    )
    fig.write_html(embed_plot)


# Plot one static 3D audio vowel embedding snapshot for predicted spectrograms.
def plot_acous_repr(
    acous_repr_store: Mapping[str, Sequence[Any]],
    acous_repr_plot: str,
    acous_repr_pc2_plot: Optional[str] = None,
) -> int:
    combined_df = pd.DataFrame(acous_repr_store)

    # Remove any item that has a placeholder or mismatched vowel row so only complete source/target/pred triplets remain.
    invalid_item_indices = combined_df.loc[combined_df["vowel_label"].isin([None, False]), "item_index"].unique()
    combined_df = combined_df[~combined_df["item_index"].isin(invalid_item_indices)].copy()
    if len(combined_df) == 0:
        return 0

    # Keep only predicted spectrogram embeddings for the static plot.
    pred_df = combined_df[combined_df["spectrogram_type"] == "pred"].copy()
    if len(pred_df) == 0:
        return 0

    # Assign IPA vowel order for plotting and labeling.
    vowel_dtype = pd.CategoricalDtype(categories=FOCUS_EMBED_NEW_IDX, ordered=True)
    pred_df["vowel_label"] = pred_df["vowel_label"].astype(vowel_dtype)
    pred_df = pred_df.sort_values(["vowel_label", "word_ref", "vowel_index"])

    # Reduce predicted spectrogram embeddings in one shared PCA space.
    feature_cols = [col for col in combined_df.columns if col.startswith("mel_")]
    pca = PCA(n_components=3)
    reduced_data = pca.fit_transform(pred_df[feature_cols])
    reduced_df = pd.DataFrame(data=reduced_data, columns=["pc1", "pc2", "pc3"])
    reduced_df["word_ref"] = pred_df["word_ref"].to_numpy()
    reduced_df["vowel_index"] = pred_df["vowel_index"].to_numpy()
    reduced_df["vowel_label"] = pred_df["vowel_label"].to_numpy()

    colors = {
        vowel_label: _rgb_to_hex(color)
        for vowel_label, color in _build_color_map(FOCUS_EMBED_NEW_IDX, FOCUS_COLOR_PALETTE).items()
    }

    plt.rcParams.update({"font.size": 5})
    fig = plt.figure(figsize=(3, 2.5))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_position([0.0, 0.25, 0.7, 0.7])
    for vowel_label in FOCUS_EMBED_NEW_IDX:
        plot_df = reduced_df[reduced_df["vowel_label"] == vowel_label]
        if len(plot_df) == 0:
            continue
        ax.scatter(
            xs=plot_df["pc1"],
            ys=plot_df["pc2"],
            zs=plot_df["pc3"],
            s=0.1,
            color=colors[vowel_label],
            alpha=0.5,
            label=vowel_label,
        )
    ax.set_xlabel("pc1")
    ax.set_ylabel("pc2")
    ax.set_zlabel("pc3")
    legend_handles = _build_legend_handles(FOCUS_EMBED_NEW_IDX, colors, marker_size=3)
    fig.legend(
        handles=legend_handles,
        loc="center left",
        bbox_to_anchor=(0.85, 0.6),
        ncol=1,
        frameon=False,
        fontsize=5,
        handletextpad=0.2,
        columnspacing=0.5,
    )

    plt.savefig(acous_repr_plot, dpi=300)
    if acous_repr_pc2_plot is not None:
        # View from the pc1 side so pc2 reads horizontally in the second static plot.
        ax.view_init(elev=30, azim=0)
        plt.savefig(acous_repr_pc2_plot, dpi=300)
    plt.close()
    return int(pred_df["item_index"].nunique())


# Plot interactive acoustic vowel representations for source, target and predicted spectrograms.
def plot_acous_repr_updated(
    acous_repr_store: Mapping[str, Sequence[Any]],
    acous_repr_plot: str,
) -> int:
    combined_df = pd.DataFrame(acous_repr_store)
    spectrogram_types = ["source", "target", "pred"]

    # Remove any item that has a placeholder or mismatched vowel row so only complete source/target/pred triplets remain.
    invalid_item_indices = combined_df.loc[combined_df["vowel_label"].isin([None, False]), "item_index"].unique()
    combined_df = combined_df[~combined_df["item_index"].isin(invalid_item_indices)].copy()
    if len(combined_df) == 0:
        return 0

    # Assign IPA vowel order for sorting.
    vowel_dtype = pd.CategoricalDtype(categories=FOCUS_EMBED_NEW_IDX, ordered=True)
    spectrogram_dtype = pd.CategoricalDtype(categories=spectrogram_types, ordered=True)
    combined_df["vowel_label"] = combined_df["vowel_label"].astype(vowel_dtype)
    combined_df["spectrogram_type"] = combined_df["spectrogram_type"].astype(spectrogram_dtype)
    combined_df = combined_df.sort_values(["spectrogram_type", "vowel_label", "word_ref", "vowel_index"])

    # Reduce all spectrogram types in one shared PCA space.
    feature_cols = [col for col in combined_df.columns if col.startswith("mel_")]
    pca = PCA(n_components=3)
    reduced_data = pca.fit_transform(combined_df[feature_cols])
    reduced_df = pd.DataFrame(data=reduced_data, columns=["pc1", "pc2", "pc3"])
    reduced_df["word_ref"] = combined_df["word_ref"].to_numpy()
    reduced_df["vowel_index"] = combined_df["vowel_index"].to_numpy()
    reduced_df["vowel_label"] = combined_df["vowel_label"].to_numpy()
    reduced_df["spectrogram_type"] = combined_df["spectrogram_type"].to_numpy()

    plotted_vowels = [
        vowel_label
        for vowel_label in FOCUS_EMBED_NEW_IDX
        if vowel_label in set(reduced_df["vowel_label"])
    ]
    colors = {
        vowel_label: _rgb_to_hex(color)
        for vowel_label, color in _build_color_map(FOCUS_EMBED_NEW_IDX, FOCUS_COLOR_PALETTE).items()
    }
    fig = go.Figure()
    for spectrogram_type in spectrogram_types:
        spectrogram_df = reduced_df[reduced_df["spectrogram_type"] == spectrogram_type]
        for vowel_label in plotted_vowels:
            plot_df = spectrogram_df[spectrogram_df["vowel_label"] == vowel_label]
            if len(plot_df) == 0:
                continue
            fig.add_trace(
                go.Scatter3d(
                    x=plot_df["pc1"],
                    y=plot_df["pc2"],
                    z=plot_df["pc3"],
                    mode="markers",
                    name=vowel_label,
                    legendgroup=vowel_label,
                    marker={"size": 3, "color": colors[vowel_label]},
                    customdata=plot_df[["word_ref", "vowel_index", "vowel_label", "spectrogram_type"]],
                    hovertemplate=(
                        "word_ref=%{customdata[0]}<br>"
                        "vowel_index=%{customdata[1]}<br>"
                        "vowel_label=%{customdata[2]}<br>"
                        "spectrogram_type=%{customdata[3]}<br>"
                        "pc1=%{x}<br>pc2=%{y}<br>pc3=%{z}<extra></extra>"
                    ),
                    visible=spectrogram_type == "source",
                    showlegend=spectrogram_type == "source",
                )
            )

    buttons = []
    for spectrogram_type in spectrogram_types:
        visible = [
            trace.customdata[0][3] == spectrogram_type
            for trace in fig.data
        ]
        showlegend = visible.copy()
        buttons.append(
            {
                "label": spectrogram_type,
                "method": "update",
                "args": [
                    {"visible": visible, "showlegend": showlegend},
                    {
                        "title": f"Spectrogram vowel embedding: {spectrogram_type}",
                        "showlegend": True,
                    },
                ],
            }
        )

    fig.update_layout(
        title="Spectrogram vowel embedding: source",
        scene={
            "xaxis_title": "pc1",
            "yaxis_title": "pc2",
            "zaxis_title": "pc3",
        },
        updatemenus=[
            {
                "type": "buttons",
                "direction": "right",
                "buttons": buttons,
                "x": 0,
                "y": 1.12,
            },
        ],
    )
    fig.write_html(acous_repr_plot)
    return int(combined_df["item_index"].nunique())


# Plot within-word distance and similarity between first and second vowel embeddings.
def plot_acous_vowel_distance(
    acous_vowel_distance_store: Mapping[str, Sequence[Any]],
    acous_repr_plot: str,
) -> int:
    spectrogram_types = ["source", "target", "pred"]
    spectrogram_dtype = pd.CategoricalDtype(categories=spectrogram_types, ordered=True)

    # Convert the recorded vowel-distance store into a dataframe for plotting.
    pair_df = pd.DataFrame(acous_vowel_distance_store)
    if len(pair_df) == 0:
        return 0

    # Keep source, target, and predicted rows in a fixed display order.
    pair_df["spectrogram_type"] = pair_df["spectrogram_type"].astype(spectrogram_dtype)
    pair_df = pair_df.sort_values(["item_index", "spectrogram_type"])

    # Build one combined source/target/pred vowel-pair label per item so the three rows share a color group.
    combined_vowel_pair_by_item = {}
    for item_index in sorted(pair_df["item_index"].unique()):
        item_df = pair_df[pair_df["item_index"] == item_index].sort_values("spectrogram_type")
        combined_vowel_pair_by_item[item_index] = ", ".join(item_df["vowel_pair"].tolist())
    pair_df["combined_vowel_pair"] = pair_df["item_index"].map(combined_vowel_pair_by_item)

    # Use the combined source/target/pred vowel-pair label as the plot color and legend group.
    plotted_combined_vowel_pairs = sorted(pair_df["combined_vowel_pair"].unique())
    colors = {
        combined_vowel_pair: _rgb_to_hex(color)
        for combined_vowel_pair, color in _build_color_map(plotted_combined_vowel_pairs, COLOR_PALETTE).items()
    }

    fig = make_subplots(
        rows=1,
        cols=2,
        specs=[[{"type": "xy"}, {"type": "xy"}]],
        subplot_titles=[
            "Euclidean distance",
            "Cosine similarity",
        ],
    )

    # Add the overall relation across all words for each spectrogram type.
    mean_pair_df = pair_df.groupby("spectrogram_type", observed=True)[["euclidean_distance", "cosine_similarity"]].mean()
    mean_pair_df = mean_pair_df.reindex(spectrogram_types).reset_index()
    fig.add_trace(
        go.Scatter(
            x=mean_pair_df["spectrogram_type"],
            y=mean_pair_df["euclidean_distance"],
            mode="lines+markers",
            name="overall mean",
            legendgroup="overall mean",
            line={"color": "black", "width": 5},
            marker={"size": 8, "color": "black"},
            hovertemplate="spectrogram_type=%{x}<br>mean euclidean=%{y}<extra></extra>",
            showlegend=True,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=mean_pair_df["spectrogram_type"],
            y=mean_pair_df["cosine_similarity"],
            mode="lines+markers",
            name="overall mean",
            legendgroup="overall mean",
            line={"color": "black", "width": 5},
            marker={"size": 8, "color": "black"},
            hovertemplate="spectrogram_type=%{x}<br>mean cosine=%{y}<extra></extra>",
            showlegend=False,
        ),
        row=1,
        col=2,
    )

    # Plot individual words as points grouped by the combined item-level vowel-pair label.
    for combined_vowel_pair in plotted_combined_vowel_pairs:
        plot_df = pair_df[pair_df["combined_vowel_pair"] == combined_vowel_pair].sort_values(
            ["spectrogram_type", "word_ref"]
        )
        combined_vowel_pair_mean_df = plot_df.groupby("spectrogram_type", observed=True)[["euclidean_distance", "cosine_similarity"]].mean()
        combined_vowel_pair_mean_df = combined_vowel_pair_mean_df.reindex(spectrogram_types).reset_index()

        fig.add_trace(
            go.Scatter(
                x=plot_df["spectrogram_type"],
                y=plot_df["euclidean_distance"],
                mode="markers",
                name=combined_vowel_pair,
                legendgroup=combined_vowel_pair,
                marker={"size": 5, "color": colors[combined_vowel_pair], "opacity": 0.65},
                customdata=plot_df[["word_ref", "combined_vowel_pair", "vowel_pair", "first_vowel", "second_vowel"]],
                hovertemplate=(
                    "word_ref=%{customdata[0]}<br>"
                    "combined_vowel_pair=%{customdata[1]}<br>"
                    "vowel_pair=%{customdata[2]}<br>"
                    "first_vowel=%{customdata[3]}<br>"
                    "second_vowel=%{customdata[4]}<br>"
                    "spectrogram_type=%{x}<br>"
                    "euclidean=%{y}<extra></extra>"
                ),
                showlegend=True,
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=plot_df["spectrogram_type"],
                y=plot_df["cosine_similarity"],
                mode="markers",
                name=combined_vowel_pair,
                legendgroup=combined_vowel_pair,
                marker={"size": 5, "color": colors[combined_vowel_pair], "opacity": 0.65},
                customdata=plot_df[["word_ref", "combined_vowel_pair", "vowel_pair", "first_vowel", "second_vowel"]],
                hovertemplate=(
                    "word_ref=%{customdata[0]}<br>"
                    "combined_vowel_pair=%{customdata[1]}<br>"
                    "vowel_pair=%{customdata[2]}<br>"
                    "first_vowel=%{customdata[3]}<br>"
                    "second_vowel=%{customdata[4]}<br>"
                    "spectrogram_type=%{x}<br>"
                    "cosine=%{y}<extra></extra>"
                ),
                showlegend=False,
            ),
            row=1,
            col=2,
        )
        fig.add_trace(
            go.Scatter(
                x=combined_vowel_pair_mean_df["spectrogram_type"],
                y=combined_vowel_pair_mean_df["euclidean_distance"],
                mode="lines+markers",
                name=f"{combined_vowel_pair} mean",
                legendgroup=combined_vowel_pair,
                line={"color": colors[combined_vowel_pair], "width": 3},
                marker={"size": 7, "color": colors[combined_vowel_pair]},
                hovertemplate=(
                    f"combined_vowel_pair={combined_vowel_pair}<br>"
                    "spectrogram_type=%{x}<br>"
                    "mean euclidean=%{y}<extra></extra>"
                ),
                showlegend=False,
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=combined_vowel_pair_mean_df["spectrogram_type"],
                y=combined_vowel_pair_mean_df["cosine_similarity"],
                mode="lines+markers",
                name=f"{combined_vowel_pair} mean",
                legendgroup=combined_vowel_pair,
                line={"color": colors[combined_vowel_pair], "width": 3},
                marker={"size": 7, "color": colors[combined_vowel_pair]},
                hovertemplate=(
                    f"combined_vowel_pair={combined_vowel_pair}<br>"
                    "spectrogram_type=%{x}<br>"
                    "mean cosine=%{y}<extra></extra>"
                ),
                showlegend=False,
            ),
            row=1,
            col=2,
        )

    fig.update_layout(
        title="Within-word spectrogram vowel relation",
        legend={"groupclick": "togglegroup"},
    )
    fig.update_xaxes(
        title_text="spectrogram type",
        categoryorder="array",
        categoryarray=spectrogram_types,
        row=1,
        col=1,
    )
    fig.update_yaxes(title_text="distance", row=1, col=1)
    fig.update_xaxes(
        title_text="spectrogram type",
        categoryorder="array",
        categoryarray=spectrogram_types,
        row=1,
        col=2,
    )
    fig.update_yaxes(title_text="similarity", row=1, col=2)
    fig.write_html(acous_repr_plot)
    return int(pair_df["item_index"].nunique())


# Neural representation tables and plots

def save_neural_repr_scores(data_store, save_file):
    path = Path(save_file)
    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, mode='w', newline='', encoding='utf-8',
            suffix='.csv', delete=False) as temporary:
            temporary_path = Path(temporary.name)
            writer = csv.writer(temporary)
            writer.writerow(data_store.keys())
            writer.writerows(zip(*data_store.values()))
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:temporary_path.unlink(missing_ok=True)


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
    buttons = ''.join(f'<button type="button" role="tab" aria-selected="{str(model_stage == "initial").lower()}" aria-controls="{prefix}{model_stage}" data-stage="{model_stage}">{label}</button>'
                      for model_stage, label in MODEL_STAGES.items())
    panels = ''.join(f'<div role="tabpanel" id="{prefix}{model_stage}" data-stage-panel="{model_stage}"{ " hidden" if model_stage != "initial" else ""}>{contents[model_stage]}</div>' for model_stage in MODEL_STAGES)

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
                         legend=dict(orientation="h", x=.5, xanchor="center",
                             y=1 + legend_offset / (height - top - 150), yanchor="bottom"))
    return '<section>' + figure.to_html(full_html=False, include_plotlyjs=False, div_id=div_id,
                                       config={"responsive": True, "displaylogo": False}) + '</section>'


def _model_component_trace(stats, label, color, dash, legend, metric):
    return go.Scatter(x=list(LP_REPRS.values()), y=[item['mean'] for item in stats],
                      mode="lines+markers", name=label, legendgroup=label, showlegend=legend,
                      line=dict(color=color, dash=dash), connectgaps=False,
                      error_y=dict(type="data", array=[item['sd'] for item in stats], visible=True),
                      customdata=[[item['runs'], item['total'], html.escape(item['details'])]
                          for item in stats],
                      hovertemplate=("%{x}<br>Mean " + metric + ": %{y:.3f}<br>Scored runs: %{customdata[0]} / %{customdata[1]}"
                                     "<br>%{customdata[2]}<extra>%{fullData.name}</extra>"))


def _model_component_figure(run_data, raw_runs, tasks, title, div_id):
    figure = make_subplots(rows=1, cols=2, subplot_titles=["Backness", "Height"], horizontal_spacing=.1)
    metric = "balanced accuracy"

    for column, task in enumerate(tasks, 1):
        raw = _aggregate([(f"run {item['run_num']}", item['scores'][task]['score']) for item in raw_runs])
        figure.add_trace(_model_component_trace([raw] * len(LP_REPRS), 'Raw acoustic input', '#707b88',
            'dot', column == 1, metric), row=1, col=column)
        for model_stage, opacity in (("initial", .35), ("final", 1.0)):
            for architecture, dash in (("t1", "solid"), ("t2", "dash")):
                for condition, color in CONDITION_COLORS.items():
                    matched = [run_record for run_record in run_data
                        if run_record['metadata']['modality'].removeprefix('aud_') == architecture
                        and run_record['metadata']['condition'] == condition]
                    if not matched:
                        continue
                    stats = [_aggregate([(f"{run_record['metadata']['trial_num']} / run {run_record['metadata']['run_num']}",
                              run_record['scores'][model_stage][name][task]['score'])
                                  for run_record in matched]) for name in LP_REPRS]
                    trace = _model_component_trace(stats,
                        f"{condition} · {architecture.upper()} · {MODEL_STAGES[model_stage]}", color,
                        dash, column == 1, metric)
                    trace.opacity = opacity
                    figure.add_trace(trace, row=1, col=column)

    figure.update_yaxes(range=[0, 1.05], title_text="Balanced accuracy")
    figure.update_xaxes(tickangle=-45, tickfont=dict(size=10), categoryorder="array",
        categoryarray=list(LP_REPRS.values()))
    figure.update_layout(legend=dict(font=dict(size=10)))

    return _plot_html(figure, title, div_id, height=730, top=190, legend_offset=40)


def _setting_plots(run_data, raw_runs, prefix):
    return ''.join(_model_component_figure(
        run_data, raw_runs, [f"{source}_to_{target}_{feature}" for feature in ('backness', 'height')],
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
                                          for run, panel in items if panel)] for step,
                                              item in enumerate(stats)],
                   hovertemplate=("Position: %{x}<br>Mean balanced accuracy: %{y:.3f}<br>SD: %{customdata[2]}"
                                  "<br>Scored runs: %{customdata[0]} / %{customdata[1]}<br>%{customdata[3]}"
                                  "<br>%{customdata[4]}<extra>%{fullData.name}</extra>")),
    ]


def _timeline_plots(run_data, raw_runs, prefix):
    present = {word['structure'] for run_record in run_data for word in run_record['metadata']['input_words']}
    structures = [structure for structure in ('VCV', 'VCVC', 'CVCV') if structure in present]
    structures += sorted(present - set(structures))
    plots = []

    for structure in structures:
        contents = {}
        for model_stage in MODEL_STAGES:
            figure = make_subplots(rows=len(LP_REPRS), cols=6, vertical_spacing=.035, horizontal_spacing=.04,
                                   column_titles=[f"{feature} · {name}" for feature in ('Backness',
                                       'Height') for name in ('Raw input', 'V1', 'V2')],
                                   row_titles=list(LP_REPRS.values()))
            for annotation in figure.layout.annotations:
                if annotation.text in LP_REPRS.values():
                    annotation.update(textangle=0, x=-.02, xanchor='right', font=dict(size=10))
            for row, name in enumerate(LP_REPRS, 1):
                for feature_index, feature in enumerate(('backness', 'height')):
                    base = feature_index * 3
                    items = [(f"run {item['run_num']}", item['timeline_scores'].get(structure,
                        {}).get('input_acoustics')) for item in raw_runs]
                    for vowel, dash in (('V1', 'solid'), ('V2', 'dash')):
                        for trace in _curve_traces(items, f"{vowel}_{feature}", np.linspace(0, 100,
                            ACOUS_STEPS).tolist(),
                                                   f"Raw input · {vowel}", '#707b88', dash, row == 1
                                                       and feature_index == 0):
                            figure.add_trace(trace, row=row, col=base + 1)
                    x = (100 * (np.arange(len(structure)) + .5) / len(structure)).tolist() if name.startswith('decoder') else np.linspace(0, 100, ACOUS_STEPS).tolist()
                    for column, vowel in ((base + 2, 'V1'), (base + 3, 'V2')):
                        for architecture, dash in (('t1', 'solid'), ('t2', 'dash')):
                            for condition, color in CONDITION_COLORS.items():
                                matched = [run_record for run_record in run_data
                                    if run_record['metadata']['modality'].removeprefix('aud_') == architecture and run_record['metadata']['condition'] == condition]
                                if not matched:
                                    continue
                                items = [(f"{run_record['metadata']['trial_num']} / run {run_record['metadata']['run_num']}", run_record['timeline_scores'][model_stage].get(structure, {}).get(name)) for run_record in matched]
                                for trace in _curve_traces(items, f"{vowel}_{feature}", x,
                                    f"{condition} · {architecture.upper()}", color, dash, row == 1
                                    and column == 2):
                                    figure.add_trace(trace, row=row, col=column)
            boundaries = np.linspace(0, 100, len(structure) + 1).tolist()
            figure.update_xaxes(range=[0, 100], tickvals=boundaries, ticktext=[f'{value:.0f}'
                for value in boundaries],
                                showgrid=True, gridcolor='#d0d0d0', gridwidth=1, tickfont=dict(size=8),
                                title_text='Word progress (%)', title_font=dict(size=9))
            figure.update_yaxes(range=[0, 1.05], tickvals=[0, .5, 1], tickfont=dict(size=8))
            for row in range(1, len(LP_REPRS)+1):
                figure.update_yaxes(title_text='Balanced accuracy', title_font=dict(size=9), row=row, col=1)
            contents[model_stage] = _plot_html(figure,
                f"{structure} · word-timeline linear probing · {MODEL_STAGES[model_stage]}",
                f'{prefix}{model_stage}-{structure}', 1500, left=220)
        plots.append(_stage_tabs(contents, f'{prefix}{structure}-'))

    return ''.join(plots)


def _rsa_average(items):
    stats = _aggregate([(label, item["rho"]) for label, item in items])
    return stats["mean"], [stats["runs"], stats["total"], stats["sd"],
                           "; ".join(f"{label}: {item['stimuli']} tokens, {item['pairs']} pairs"
                               for label, item in items)]


def _rsa_heatmap(figure, means, hover, x, y, row=1, column=1):
    figure.add_trace(go.Heatmap(z=means, x=x, y=y, coloraxis="coloraxis", customdata=hover,
        hoverongaps=False, texttemplate="%{z:.2f}", textfont=dict(size=10),
                               hovertemplate=("%{y}<br>%{x}<br>Mean rho: %{z:.3f}<br>Estimable runs: %{customdata[0]} / %{customdata[1]}"
                                              "<br>SD: %{customdata[2]}<br>%{customdata[3]}<extra></extra>")), row=row, col=column)
    figure.update_yaxes(autorange="reversed", tickfont=dict(size=10), row=row, col=column)
    figure.update_xaxes(tickangle=-35, tickfont=dict(size=10), row=row, col=column)


def _rsa_figure_html(figure, title, div_id, height):
    figure.update_layout(title=dict(text=title, x=.5, xanchor="center", y=.985, yanchor="top"), height=height,
                         margin=dict(t=130, b=150, l=260, r=110), template="plotly_white",
                         coloraxis=dict(cmin=-1, cmax=1, colorscale="RdBu", reversescale=True,
                             colorbar=dict(title="Spearman rho")))
    return figure.to_html(full_html=False, include_plotlyjs=False, div_id=div_id,
        config={"responsive": True, "displaylogo": False})


def _reference_specs():
    within = ('underlying_backness', 'underlying_height', 'input_acoustics', 'target_acoustics')
    acoustic = ('input_acoustics', 'target_acoustics')
    features = ('underlying_backness', 'underlying_height')
    return [('within_position', source+'_to_'+target, f'{source} vowel interval → {target} reference',
        within) for source in ('V1', 'V2') for target in ('V1', 'V2')]+[
        ('cross_position', status, f'Across position · V1–{status} V2', features)
            for status in ('faithful', 'alternating')]+[
        ('within_category', None, 'Within phoneme category', acoustic)]+[
        ('across_category', p, f'Across phoneme categories · {p}', features) for p in ('V1', 'V2')]


def _reference_score(run_record, model_stage, family, position, model_component, reference):
    scores = run_record['rsa'][model_stage]
    if family=='within_category':
        return scores['within_category_average'][position][model_component][reference]
    return scores[family][position][model_component][reference]


def _reference_stats(run_data, model_stage, family, position, model_component, reference):
    items = [(f"{g['metadata']['trial_num']} / run {g['metadata']['run_num']}", _reference_score(g,
        model_stage, family, position, model_component, reference)) for g in run_data]
    stats = _aggregate([(label, item['rho']) for label, item in items])
    details = []
    for label, item in items:
        text = f"{label}: {item['words']} words, {item['stimuli']} tokens, {item['pairs']} pairs"
        if 'vowels_used' in item:text += f", {item['vowels_used']}/{item['vowels_total']} vowels ({', '.join(item['vowels'])})"
        details.append(text)
    stats['details'] += '; '+'; '.join(details)
    return stats


def _reference_plots(run_data, prefix):
    plots = []

    for family, position, title, references in _reference_specs():
        panels = [(p, ref) for p in ('V1', 'V2_faithful', 'V2_alternating')
            for ref in references] if family=='within_category' else [(position, ref) for ref in references]
        rows = (len(panels)+1)//2
        titles = [(p.replace('_', ' ')+' · ' if family=='within_category' else '')+RSA_REFERENCES[ref]
            for p, ref in panels]
        figure = make_subplots(rows=rows, cols=2, subplot_titles=titles, horizontal_spacing=.12,
            vertical_spacing=.2 if rows>1 else .1)
        for panel, (p, reference) in enumerate(panels):
            for model_stage, opacity in (('initial', .35), ('final', 1.0)):
                for architecture, dash in (('t1', 'solid'), ('t2', 'dash')):
                    for condition, color in CONDITION_COLORS.items():
                        matched = [g for g in run_data
                            if g['metadata']['modality'].removeprefix('aud_')==architecture
                            and g['metadata']['condition']==condition]
                        if not matched:continue
                        label = f'{condition} · {architecture.upper()} · {MODEL_STAGES[model_stage]}'
                        stats = [_reference_stats(matched, model_stage, family, p, name, reference)
                            for name in RSA_REPRS]
                        trace = _rsa_line(stats, label+(' · vowel average' if family=='within_category'
                            else ''), color, dash, panel==0)
                        trace.opacity = opacity
                        if family=='within_category':trace.line.width = 3
                        trace.legendgroup = label
                        figure.add_trace(trace, row=panel//2+1, col=panel%2+1)
        figure.update_yaxes(range=[-1.05, 1.05], title_text='Spearman rho', tickvals=[-1, -.5, 0, .5, 1])
        figure.update_xaxes(tickangle=-35, tickfont=dict(size=10), categoryorder='array',
            categoryarray=list(RSA_REPRS.values()))
        figure.update_layout(legend=dict(font=dict(size=10)))
        plots.append(_plot_html(figure, f'{title} RSA', f'{prefix}{family}-{position or "all"}',
            height=1800 if rows==3 else 1250 if rows==2 else 850, top=190, legend_offset=40))

    return plots


def _rsa_line(stats, label, color, dash, legend):
    return go.Scatter(x=list(RSA_REPRS.values()), y=[item['mean'] for item in stats], mode='lines+markers',
                      name=label, legendgroup=label, showlegend=legend, line=dict(color=color,
                          dash=dash), connectgaps=False,
                      error_y=dict(type='data', array=[item['sd'] for item in stats], visible=True),
                      customdata=[[item['runs'], item['total'], html.escape(item['details'])]
                          for item in stats],
                      hovertemplate='%{x}<br>Mean rho: %{y:.3f}<br>Estimable runs: %{customdata[0]} / %{customdata[1]}<br>%{customdata[2]}<extra>%{fullData.name}</extra>')


def _neural_plot(run_data, pairs, prefix, model_stage):
    rows = [(position, condition) for position in ('V1', 'V2') for condition in CONDITION_COLORS]
    comparisons = [('t1', 't1'), ('t2', 't2'), ('t1', 't2')]
    titles = [f'{position} · {condition} · {left.upper()}–{right.upper()}' for position,
        condition in rows for left, right in comparisons]
    figure = make_subplots(rows=4, cols=3, subplot_titles=titles, horizontal_spacing=.19,
        vertical_spacing=.17)

    for row, (position, condition) in enumerate(rows, 1):
        for column, (left, right) in enumerate(comparisons, 1):
            means, hover = [], []
            for first in RSA_REPRS:
                values = []
                for second in RSA_REPRS:
                    if left==right:
                        items = [(f"{g['metadata']['trial_num']} / run {g['metadata']['run_num']}",
                            g['rsa'][model_stage]['neural'][position][first][second])
                                 for g in run_data
                                     if g['metadata']['modality'].removeprefix('aud_')==left
                                     and g['metadata']['condition']==condition]
                    else:
                        items = [(pair['label'], pair['scores'][model_stage][position][first][second])
                            for pair in pairs if pair['condition']==condition]
                    values.append(_rsa_average(items))
                means.append([item[0] for item in values]);hover.append([item[1] for item in values])
            _rsa_heatmap(figure, means, hover, list(RSA_REPRS.values()), list(RSA_REPRS.values()), row,
                column)
            figure.update_xaxes(tickfont=dict(size=8), tickangle=-70,
                title_text=f'{right.upper()} representation', title_font=dict(size=9), row=row, col=column)
            figure.update_yaxes(tickfont=dict(size=8), title_text=f'{left.upper()} representation',
                title_font=dict(size=9), row=row, col=column)

    figure.update_traces(textfont=dict(size=8))

    return '<section>'+_rsa_figure_html(figure, f'Neural-to-neural RSA · {MODEL_STAGES[model_stage]}',
        f'{prefix}{model_stage}-neural', 2700)+'</section>'


def _rsa_section(run_data, pairs, prefix, metric="euclidean"):
    intro = f"""<h2>RSA – {metric.capitalize()}</h2><p>Each representation and reference uses one joint token RDM: first all V1 tokens, then all V2 tokens in matched word order.
The diagonal blocks contain within-position distances; the off-diagonal blocks contain cross-position distances.
RSA represents five neural components plus model-generated postnet acoustics. References are underlying backness/height, input acoustics and gold target acoustics.
Gold target and generated acoustic vectors use reference target vowel intervals; input vectors use source intervals. Generated outputs use teacher forcing off, separately for each stage.</p>
<p>Within-position RSA compares upper-triangle neural distances from V1 or V2 with reference distances from V1 or V2, producing all four source–reference combinations.
Each combination uses underlying backness/height and input/target acoustic references in the reference vowel position.</p>
<p>V2 is faithful when its gold target-surface backness matches its underlying backness and alternating when it differs.
Cross-position RSA compares V1 with V2 separately in these two word subsets, using the same subset on both sides against underlying backness/height.
Each subset includes its full cross-position block, including matching-word pairs and same/different phoneme categories. The transposed V2–V1 block gives identical correlations and is not counted twice.</p>
<p>Within-category RSA compares input/target acoustics separately for each underlying phoneme identity in V1, faithful V2 and alternating V2.
Vowel-average curves show means and ±1 sample SD across runs; estimable vowel correlations are first averaged equally within each run.
Undefined correlations are omitted. Across-category RSA uses only different-height pairs for underlying-backness comparison and only different-backness pairs for underlying-height comparison, separately within V1/V2.
The feature being compared may match or differ; all selected pairs are pooled into one correlation per run.</p>
<p>All RSA line plots overlay before training at 35% opacity and after training at full opacity.
Condition colors and T1 solid/T2 dashed styles are shared with linear probing. Every point averages correlations across runs separately by model, condition and training stage; conditions are never averaged together.
Correlations use Spearman ranks over selected distance entries. At least three distance entries and nonconstant distances are required.
Neural-to-neural RSA retains V1/V2 within-position comparisons in 6×6 heatmaps with before/after selectors.</p>
<p>A word is included only when both vowel tokens and all required references/representations are valid across stages and matched models/conditions.
No pair is removed because its vowels share a word or phoneme category in cross-position RSA.</p>"""
    lines = [f"{g['metadata']['modality'].removeprefix('aud_')} / {g['metadata']['trial_num']} / {g['metadata']['condition']} / run {g['metadata']['run_num']}: {g['rsa_exclusions']['included_words']} included words; {g['rsa_exclusions']['excluded_words']} excluded after matching" for g in run_data]
    intro += '<details><summary>Joint-token inclusion and exclusions</summary><pre>'+html.escape('\n'.join(lines) or 'None')+'</pre></details>'
    plots = _reference_plots(run_data, prefix)
    plots.append(_stage_tabs({model_stage: _neural_plot(run_data, pairs, prefix, model_stage)
        for model_stage in MODEL_STAGES}, f'{prefix}neural-'))

    return intro+''.join(plots)


# Write the shared linear probing and RSA HTML report.
def plot_neural_repr(analysis_results, report_file):
    report_file = Path(report_file)
    run_data = analysis_results['run_data']
    raw_runs = analysis_results['raw_runs']
    euclidean_groups = analysis_results['rsa_run_data']['euclidean']
    rsa_pairs = analysis_results['rsa_pairs']['euclidean']
    settings = sorted({neural_repr_setting(run_record['metadata']) for run_record in run_data})
    options, sections = [], []

    for index, setting in enumerate(settings):
        language, property_name, direction = setting
        label = f"{language} · property: {property_name or 'none'} · {direction}"
        options.append(f'<option value="setting-{index}">{html.escape(label)}</option>')
        selected = [run_record for run_record in run_data
            if neural_repr_setting(run_record['metadata']) == setting]
        raw = [item for item in raw_runs if item["setting"] == setting]
        plots = _setting_plots(selected, raw, f"setting-{index}-vowel-")
        timelines = _timeline_plots(selected, raw, f"setting-{index}-timeline-")
        pairs = [pair for pair in rsa_pairs if pair["setting"] == setting]
        euclidean = _rsa_section([g for g in euclidean_groups
            if neural_repr_setting(g['metadata'])==setting], pairs, f"setting-{index}-rsa-euclidean-")
        rows, excluded = [], []
        for run_record in selected:
            metadata = run_record['metadata']
            values = [metadata[key] for key in ("modality", 'trial_num', "condition", 'run_num', "epoch")]
            values += [len(metadata['input_words']), run_record["matched_words"],
                len(run_record["excluded_keys"])]
            rows.append("<tr>" + "".join(f"<td>{html.escape(str(value))}</td>" for value in values) + "</tr>")
            for item in metadata['skipped_words']:
                excluded.append(f"{metadata['modality'].removeprefix('aud_')} / {metadata['trial_num']} / {metadata['condition']} / run {metadata['run_num']}: "
                                f"item {item['dataset_index']} {item['ur']} — {item['reason']} ({', '.join(item['stages'])})")
            own = {item["key"] for item in metadata['skipped_words']}
            for key in run_record["excluded_keys"]:
                if key not in own:
                    excluded.append(f"{metadata['modality'].removeprefix('aud_')} / {metadata['trial_num']} / {metadata['condition']} / run {metadata['run_num']}: "
                                    f"{key} — excluded from a matching model/condition/stage")
        table = """<h2>Included runs</h2><div class="table"><table><thead><tr>
<th>Model</th><th>Trial</th><th>Condition</th><th>Run</th><th>Final epoch</th><th>Test words</th>
<th>Common included words</th><th>Excluded words</th></tr></thead><tbody>""" + "".join(rows) + "</tbody></table></div>"
        sections.append(f'<article id="setting-{index}"{ " hidden" if index else ""}>'
                        f'<div data-analysis="vowels">{plots}</div>'
                        f'<div data-analysis="timeline" hidden>{timelines}</div>'
                        f'<div data-analysis="rsa-euclidean" hidden>{euclidean}</div>'
                        f'{table}'
                        '<details><summary>Excluded words</summary><pre>'
                        + html.escape("\n".join(excluded) or "None") + "</pre></details></article>")

    document = '''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Vowel linear probing and representational similarity</title>
<style>body{font:15px system-ui;margin:28px;color:#202630;background:#f7f8fa}section{background:white;margin:24px 0}
p{max-width:1100px;line-height:1.6}table{border-collapse:collapse}td,th{padding:8px;border:1px solid #ccd2da;text-align:left}
pre{white-space:pre-wrap}.table{overflow-x:auto}
.stage-tabs [role="tablist"]{display:flex;gap:8px;margin:20px 0}
.stage-tabs button{padding:9px 18px;border:1px solid #aab3bf;border-radius:5px;background:white;cursor:pointer}
.stage-tabs button[aria-selected="true"]{background:#243b53;color:white}
[hidden]{display:none!important}select{padding:6px}</style>
<h1>Vowel representations: raw input, before training, and final models</h1>
<label>Analysis setting <select id="analysis-setting">__OPTIONS__</select></label>
<label>Analysis <select id="analysis-type"><option value="vowels">Vowel-interval linear probing</option>
<option value="timeline">Word-timeline linear probing</option>
<option value="rsa-euclidean">RSA – Euclidean</option></select></label>
<details open><summary>Analysis notes</summary>
<p><strong>Models and representations.</strong> Analyses use test-set stimuli evaluated without text or audio teacher forcing at epoch −1 and the final training epoch.
The five neural representations are encoder layer 2 with forward/backward outputs concatenated, decoder attention context, decoder LSTM hidden output,
synthesizer context/upsampling, and synthesizer LSTM layer 2 hidden output. RSA also includes model-generated postnet acoustics as a sixth representation.
Input and encoder vowel vectors use reference source intervals; synthesizer, generated-acoustic and gold target-acoustic vectors use reference target intervals.
Decoder vowel vectors use reference target phoneme positions. Reference locations need not coincide with the activity of an untrained model.</p>
<p><strong>Vowel-interval linear probing.</strong> A logistic regression classifier predicts underlying V1/V2 backness and height from V1 or V2 vowel vectors.
Four figures cover V1→V1, V1→V2, V2→V1 and V2→V2, with backness on the left and height on the right.
Same-vowel predictions assess segmental information; cross-vowel predictions assess contextual information accessible to the classifier.
Each task uses five-fold word-type cross-validation, training-fold standardization and L2 logistic regression (C=1, balanced class weights).
Balanced accuracy is calculated from pooled held-out predictions. Initial and final models share each plot at 35% and 100% opacity; the raw-input baseline is gray dotted.</p>
<p><strong>Word-timeline linear probing.</strong> Separate classifiers predict the same four underlying features at each timestep, separately for each word structure.
Acoustic sequences exclude padding and are interpolated to 21 normalized positions. Decoder sequences use phoneme positions, displayed at equal-slot centers.
Gray grid lines mark schematic phoneme slots rather than measured acoustic boundaries.
Each figure has five representation rows and six columns: backness [raw input, V1, V2], then height [raw input, V1, V2].
Raw-input curves use solid V1 and dashed V2 gray lines. Each figure has its own before/after-training selection; shading shows ±1 sample SD across runs.</p>
<p><strong>RSA measures.</strong> The RSA page compares Euclidean token-pair distances using Spearman correlation.
Joint token RDMs order all V1 tokens first and all V2 tokens second, in matched word order.
References encode underlying backness, underlying height, input acoustics and gold target acoustics.
Feature distances are 0 for matching values and 1 for different values. Acoustic references use mean dB mel spectra over the corresponding vowel intervals.</p>
<p><strong>Within-position and across-position RSA.</strong> Neural distances within V1 or V2 are compared with reference distances within V1 or V2 in matched word order.
Four figures show V1→V1, V1→V2, V2→V1 and V2→V2, each against underlying backness/height and input/target acoustics at the reference position.
V2 is faithful when its target-surface backness matches its underlying backness and alternating otherwise.
Two across-position figures use faithful and alternating V2 word subsets, with matching words on both the V1 and V2 sides, against underlying backness/height.
Every distance within each subset's V1–V2 block is included, including matching-word and same/different-phoneme pairs. The transposed V2–V1 block gives the same correlations.</p>
<p><strong>Within-category and across-category RSA.</strong> Categories are individual underlying phoneme identities.
Within-category comparisons use same-phoneme pairs against input/target acoustics, with six panels covering V1, faithful V2 and alternating V2 × the two acoustic references.
Each curve averages estimable vowel correlations equally within each run, followed by mean ±1 sample SD across runs.
Undefined vowel correlations are omitted and contributing counts are reported.
Across-category comparisons have separate V1 and V2 figures. Backness comparisons retain only different-height pairs; height comparisons retain only different-backness pairs.
The feature being compared can match or differ, and each comparison pools the selected pairs into one correlation per run.</p>
<p><strong>RSA plotting.</strong> All RSA line figures overlay before training at 35% opacity and after training at full opacity.
Line-plot error bars show ±1 sample SD across runs; hover text reports estimates and contributing counts. Constant distances or fewer than three distance entries produce blank scores.</p>
<p><strong>Neural-to-neural RSA.</strong> Heatmaps compare all 6×6 representation pairs within T1, within T2 and between T1/T2, separately for V1/V2 and condition.
Heatmap cells show run-averaged correlations to two decimal places and retain independent before/after-training selections.</p>
<p><strong>Conditions, averaging and inclusion.</strong> Harmony is red (#D53E4F), disharmony is blue (#3288BD); model curves use solid T1 and dashed T2 lines.
Scores are averaged across runs separately for each model, condition, setting and selected stage; conditions are never averaged together.
Linear probing error bars show ±1 sample SD when at least two run scores are available. Missing scores are blank.
Language/property/direction settings are separate, and corresponding runs use matched stimuli and classifier folds.
Segmentation errors exclude affected words from matching comparisons. Nonfinite extracted vectors stop the analysis with an error. RSA requires both vowel tokens of a word to be valid across required representations, references and stages.
Zero vectors are included. Inclusion and exclusion counts are reported.</p></details>
<script>__PLOTLY__</script>__SECTIONS__
<script>function selectAnalysis(){
 const setting=document.getElementById('analysis-setting').value,type=document.getElementById('analysis-type').value;
 document.querySelectorAll('article[id^="setting-"]').forEach(section=>{section.hidden=section.id!==setting});
 document.querySelectorAll('[data-analysis]').forEach(section=>{section.hidden=section.dataset.analysis!==type});
 window.dispatchEvent(new Event('resize'));
}
['analysis-setting','analysis-type'].forEach(id=>document.getElementById(id).addEventListener('change',selectAnalysis));
</script></html>'''
    if not run_data:
        sections.append("<p>No complete results yet. Rerun interpretability mode to extract gold target acoustics, surface labels and generated acoustics from both epoch −1 and final models.</p>")

    # Insert the selector options, Plotly library and analysis sections.
    document = document.replace("__OPTIONS__", "".join(options)).replace("__PLOTLY__",
        get_plotlyjs()).replace("__SECTIONS__", "".join(sections))
    Path(report_file).write_text(document, encoding="utf-8")


# Recalculate saved-vector analyses and write the shared CSVs and HTML.
def rebuild_neural_repr_report(recorder) -> None:
    # Load archived vectors and calculate linear probing and RSA scores.
    run_data = recorder.load_neural_repr()
    analysis_results = analyze_neural_repr(run_data)

    # Record separate column stores for linear probing and RSA.
    recorder.record_neural_lp(analysis_results)
    recorder.record_neural_rsa(analysis_results)

    # Replace the score tables and shared HTML report.
    save_neural_repr_scores(recorder.neural_lp_store, recorder.neural_lp_file)
    save_neural_repr_scores(recorder.neural_rsa_store, recorder.neural_rsa_file)
    plot_neural_repr(analysis_results, recorder.neural_repr_report)
