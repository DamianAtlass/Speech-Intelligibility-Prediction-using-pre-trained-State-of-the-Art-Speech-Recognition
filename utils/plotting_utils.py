from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
import torch
from matplotlib import pyplot as plt
from matplotlib.lines import lineStyles
from scipy import stats as stats
from tqdm import tqdm
from typing import Literal, cast
from collections import Counter
import matplotlib
from scipy import stats

from utils.variables import *
from utils.wer_needleman_wunsch import wer_needleman_wunsch
from utils.correlation_metrics import corr_or_mut
from utils.utils import wer_per_kw, wer_per_kw_mean
from scipy.stats import spearmanr



kw_colors = ["green", "blue", "red"]
kw_colors_short = ["g", "b", "r"]

sorting_reverse = {
    "wer_machine": True,
    "avg_logprob": False,
    "wer_machine_kw": True,
}


labels_dict_long = {
    "macroscopic_entropy": "macroscopic entropy",
    "wer_machine": "WER machine",
    "wer_machine_kw": "WER machine (keywords only)",
    "avg_logprob": "Logprob (per sequence)",
    "machine_transcripts_len": "length of transcripts",
    "empty transcripts": "Amount of empty transcrips in %",
    "mtd": "mean temporal distance",
    "laptev": "average Laptev-Ginsburg-Confidence",
    "spearman_correlation": "Spearman Correlation Coefficient",
    "mutual_information": "Mutual Informaiton",
    "tad_kw": "TAD",
    "entropy_kw_est": "entropy",
    "entropy_kw_from_time_align": "entropy",
    "laptev_kw_est": "Laptev Ginsburg Confidence",
    "laptev_kw_from_time_align": "Laptev Ginsburg Confidence (per keyword)",
    "laptev_alpha": "Laptev Ginsburg Confidence",
    "dispersion_kw": "Dispersion",
    "dispersion_kw_n_is_2": "Dispersion (N = 2)",
    "dispersion_kw_n_is_3": "Dispersion (N = 3)",
    "dispersion_kw_n_is_4": "Dispersion (N = 4)",
    "dispersion_kw_n_is_5": "Dispersion (N = 5)",
    "dispersion_kw_n_is_6": "Dispersion (N = 6)",
    "dispersion_kw_n_is_7": "Dispersion (N = 7)",
    "dispersion_kw_n_is_8": "Dispersion (N = 8)",
    "tad_kw_var": "variance of the TAD",
    "tad_kw_fixed_var": "variance of the TAD",
    "entropy_kw_from_time_align_var": "variance of the entropy",
    "entropy_kw_est_var": "variance of the entropy",
    "entropy_kw_fixed_var": "variance of the entropy",
    "mtd_var": "variance of the MTD",
    "wer_human_kw": "WER of human results",
    "mtd_different_delta_t": "MTD with different delta_t",
    "entropy_kw_fixed": "entropy",
    "laptev_kw_fixed": "Laptev-Ginsburg-Confidence",
    "tad_kw_fixed": "TAD",
    "target": "TODO",
    "target_kw": "TODO_kw",
}

labels_dict_short = {
    "macroscopic_entropy": "macroscopic entropy",
    "wer_machine": "WER machine",
    "wer_machine_kw": "WER machine (kw only)",
    "avg_logprob": "Logprob",
    "machine_transcripts_len": "len(transcripts)",
    "empty transcripts": "# of empty transcrips in %",
    "mtd": "MTD",
    "laptev": "Lapt.-Gins.-Confidence",
    "spearman_correlation": "Correlation",
    "mutual_information": "Mutual Informaiton",
    "tad_kw": "TAD",
    "entropy_kw_est": "entropy",
    "entropy_kw_from_time_align": "entropy",
    "laptev_kw_est": "Lapt.-Gins.-Confidence",
    "laptev_kw_from_time_align": "Lapt.-Gins.-Confidence",
    "laptev_alpha": "Laptev-Ginsburg-Confidence",
    "tad_kw_var": "var. of TAD",
    "tad_kw_fixed_var": "var. of TAD",
    "entropy_kw_from_time_align_var": "var. of entropy",
    "entropy_kw_est_var": "var. of entropy",
    "entropy_kw_fixed_var": "var. of entropy",
    "dispersion_kw": "Dispersion",
    "wer_human_kw": "WER of human results",
    "mtd_var": "var. of the MTD",
    "mtd_different_delta_t": "MTD",
    "entropy_kw_fixed": "entropy",
    "laptev_kw_fixed": "Laptev-Ginsburg-Confidence",
    "tad_kw_fixed": "TAD",
    "target": "TODO",
    "target_kw": "TODO_kw",
    "dispersion_kw_n_is_2": "Dispersion (N = 2)",
    "dispersion_kw_n_is_3": "Dispersion (N = 3)",
    "dispersion_kw_n_is_4": "Dispersion (N = 4)",
    "dispersion_kw_n_is_5": "Dispersion (N = 5)",
    "dispersion_kw_n_is_6": "Dispersion (N = 6)",
    "dispersion_kw_n_is_7": "Dispersion (N = 7)",
    "dispersion_kw_n_is_8": "Dispersion (N = 8)",

}
def get_label(s: str, l: Literal["long", "short"] = "long") -> str:
    return labels_dict_long[s] if l=="long" else labels_dict_short[s]

y_axis_labels_dict = {
    "tad_kw": "TAD in seconds",
    "laptev_kw_est": "Laptev-Ginsburg-Confidence",
}
def get_y_axis_label(s: str) -> str:
    try:
        return y_axis_labels_dict[s]
    except KeyError:
        return labels_dict_long[s]

plt.rcParams.update({
    "font.size": 14,
    "axes.titlesize": 16,
    "axes.labelsize": 16,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 14,
})

def wrap_text(text: str, max_chars: int = 75) -> str:
    """Insert line breaks so each line is at most max_chars characters."""
    words = text.split()
    lines = []
    current = ""

    for word in words:
        # Would adding this word exceed the limit?
        if current and len(current) + 1 + len(word) > max_chars:
            lines.append(current)
            current = word
        else:
            current = word if not current else f"{current} {word}"

    if current:
        lines.append(current)

    return "\n".join(lines)

def join_kw_list(transcript_kw_or_similar: list[list[str]]) -> list[str]:
    """
    Args:
        transcript_kw_or_similar: list of keywords that should be joined to a list of string for calculation of the WER for example.
        Considers None values.

    Returns:
        list of joined strings
    """
    if isinstance(transcript_kw_or_similar[0], str):
        raise RuntimeError("Should not be a string!")
    return [" ".join(w for w in t if w is not None) for t in transcript_kw_or_similar]

def get_x_labels(x_labels: np.ndarray) -> list:
    x_labels: list = sorted([o.item() for o in x_labels])
    if 40 in x_labels:  # if grid_bc
        x_labels = [int(o) for o in x_labels]
        x_labels[x_labels.index(40)] = "clean"
    return x_labels


def plot_regr_line_for_pearson_corr(df: pd.DataFrame,
                                    name: str,
                                    xlabel: str,
                                    ylabel: str,
                                    output_path: Path | None = None,
                                    ) -> tuple:
    df = df.dropna()
    x = df.iloc[:, 0]
    y = df.iloc[:, 1]
    # test for normality:
    normality_x = stats.normaltest(x)
    normality_y = stats.normaltest(y)

    regr = stats.linregress(x, y)

    plt.figure(figsize=(10, 5))
    plt.plot(x, y, "o", label="original data")
    plt.plot(x,
             regr.intercept + regr.slope * x,
             "r",
             label=f"Regression line: y={regr.intercept:.2f}+{regr.slope:.2f}x")

    if ("WER" in xlabel) and ("WER" in ylabel):
        plt.ylim(0)
        plt.ylim(0)
    title = wrap_text(f"Regression line and Pearson correlation coefficient of {name}", 75)
    plt.suptitle(title)

    plt.title(f"Pearson's r: {regr.rvalue:.2f}, n ={len(x)}, p-value: {regr.pvalue}, Normality p-values: {normality_x.pvalue:.2f}, {normality_y.pvalue:.2f}, stderr: {regr.stderr:.2f}")
    plt.ylabel(ylabel)
    plt.xlabel(xlabel)
    plt.grid(True)
    plt.legend()
    if output_path:
        plt.savefig(output_path/f'{title.replace("\n", "")}.png', bbox_inches="tight")
    plt.close()

    return regr.rvalue, regr.pvalue, normality_x.pvalue, normality_y.pvalue


def plot_regr_line_for_spearman_corr(df: pd.DataFrame,
                                     name: str,
                                     xlabel: str,
                                     ylabel: str,
                                     output_path: Path | None = None) -> tuple:
    df = df.dropna()
    x = df.iloc[:, 0]
    y = df.iloc[:, 1]

    x_ranked = stats.rankdata(x)
    y_ranked = stats.rankdata(y)
    del y,x
    # spearman corr == pearson corr of ranks
    regr = stats.linregress(x_ranked, y_ranked)

    plt.figure(figsize=(10, 7))
    plt.plot(x_ranked, y_ranked, "o", label="ranked data")
    plt.grid(True)
    title = f"Regression line and Spearman correlation coefficient of {name}"
    plt.suptitle(wrap_text(title))
    plt.title(f"Spearman's rho: {regr.rvalue:.2f}, n ={len(x_ranked)}, p-value: {regr.pvalue}, stderr: {regr.stderr:.2f}")
    plt.xlabel("ranked " + xlabel)
    plt.ylabel("ranked " + ylabel)
    if ("WER" in xlabel) and ("WER" in ylabel):
        plt.ylim(0)
        plt.ylim(0)
    plt.plot(x_ranked,
             regr.intercept + regr.slope * x_ranked,
             "r",
             label=f"Regression line: y={regr.intercept:.2f}+{regr.slope:.2f}x")
    plt.legend()

    if output_path:
        plt.savefig(output_path/f'{title.replace("\n", "")}.png', bbox_inches="tight")

    plt.close()
    return regr.rvalue, regr.pvalue


def plot_metrics(data: list[pd.Series],
                 x_label: list[str],
                 output_path: Path | None
                 ) -> None:
    column_name: str = data[0].name
    figure_title = f"Average {get_label(column_name)}"
    plot_title = figure_title
    data = [a.dropna() for a in data]

    if len(data)>1:
        # sort
        order = torch.tensor([a.mean() for a in data])
        order = torch.argsort(order, descending=sorting_reverse[column_name])
        data = [data[i] for i in order]
        x_label = [x_label[i] for i in order]

    x_label = [x +f"\n mean = {a.mean():.2f}\nmedian = {a.median():.2f}\nn = {len(a)}" for (x,a) in zip(x_label, data)]

    fig, ax = plt.subplots(figsize=(6 + len(data) * 0.7, 7))

    positions = range(1, len(x_label)+1)

    tmp = ax.boxplot(data,
                     #notch=False,
                     positions=positions,
                     #meanline=True,
                     showmeans=True,
                     )
    if "wer" in column_name:
        max_y = None
        figure_title += f", y-axis-limit={max_y}"
        plt.ylim(0, max_y)

    if len(data) > 1:
        figure_title += ", sorted by means"
    plt.title(wrap_text(figure_title))
    plt.ylabel(get_label(column_name))
    ax.grid()
    plt.xticks(positions, x_label)
    plt.tight_layout()
    ax.legend([tmp["means"][0], tmp["medians"][0]], ["Means", "Medians"], loc="upper right")

    if output_path:
        plt.savefig(output_path/f'{plot_title.replace("\n", "")}.png', bbox_inches="tight")
    plt.close()

def plot_wer_to_snr(
        df: pd.DataFrame,
        ref_col: Literal["reference", "reference_kw"],
        trans_col: Literal["machine_transcript", "machine_transcript_kw", "machine_transcript_kw_from_time_align"],
        shifting_attribute: str = "model_type",
        shifting_attribute_label = None,
        output_path: Path = None,
        save_at: Path = None,
        avsec_col: bool|None=None,
        plot_machine_transcript = False,):
    """
    Plot the WER for each SNR and add the human WER values for comparison.
    """

    if ("kw" in ref_col) != ("kw" in trans_col):
        raise RuntimeError("Sure those are the correct columns?")

    list_shifting_attribute: list = list(df[shifting_attribute].unique())
    one_run_attribute: str = list_shifting_attribute[0]

    #plot human values
    df_human_data = df[df[shifting_attribute]==one_run_attribute]

    human_values = []
    for snr in np.sort(df_human_data["snr"].unique()):
        df_snr = df_human_data[df_human_data["snr"]==snr]
        if not avsec_col:
            wer_snr = wer_needleman_wunsch(references=join_kw_list(df_snr["reference_kw"].values),
                                           transcripts=join_kw_list(df_snr["human_transcript_kw"].values))
        else:
            wer_snr = df_snr["wer_human_kw"].mean()
        human_values.append(wer_snr)
    human_values = torch.Tensor(human_values) * 100
    del df_human_data

    wer_machine_extra = []
    if plot_machine_transcript:
        assert "machine_transcript" in df.columns
        tmp = df[df[shifting_attribute] == one_run_attribute]

        for snr in np.sort(tmp["snr"].unique()):
            df_snr = tmp[tmp["snr"] == snr]
            if not avsec_col:
                wer_snr = wer_needleman_wunsch(references=df_snr["reference"].values,
                                               transcripts=df_snr["machine_transcript"].values)
            else:
                wer_snr = df_snr["wer_human_kw"].mean()
            wer_machine_extra.append(wer_snr)
        wer_machine_extra = torch.Tensor(wer_machine_extra) * 100
        del tmp


    x_labels = get_x_labels(df["snr"].unique())
    #plot machine values
    machine_values: list = []
    for attr in tqdm(list_shifting_attribute, smoothing=0):
        df_attr = df[df[shifting_attribute] == attr]
        mv_temp = []
        for snr in np.sort(df_attr["snr"].unique()):
            df_snr = df_attr[df_attr["snr"] == snr]

            def get_values(col) -> list[str]:
                values = df_snr[col].values
                return join_kw_list(values) if "kw" in col else values

            if not avsec_col:
                references = df_snr[ref_col].values
                transcripts = df_snr[trans_col].values
                if isinstance(references[0], str):
                    wer_snr = wer_needleman_wunsch(references=references,
                                                   transcripts=transcripts)
                else:
                    wer_snr: float = cast(float, wer_per_kw_mean(references, transcripts, avr_over_all_kw=True))
            else:
                wer_snr = df_snr[avsec_col].mean()
            mv_temp.append(wer_snr)
        machine_values.append(torch.tensor(mv_temp) * 100)


    positions = range(len(x_labels))
    plt.figure(figsize=[12, 6])
    plt.tight_layout()
    line_styles = ["--", ":", "-.", "-"]
    plt.plot(positions, human_values, marker="o", label="human", linestyle="-")

    if plot_machine_transcript:
        plt.plot(positions, wer_machine_extra, marker="o", label="transcript | full sequence", linestyle="-")

    for i, (mv,l) in enumerate(zip(machine_values, list_shifting_attribute)):
        plt.plot(positions, mv, marker="x", label=l, linestyle=line_styles[i])

    align_info_str = ", derived from time alignments" if "align" in trans_col else ""
    if trans_col=="machine_transcript_kw_est":
        align_info_str = ", derived from search"
    kw_info_str = f" (keywords only{align_info_str})" if "kw" in ref_col else ""
    figure_title = f"WER of humans vs WER of machine transcripts{kw_info_str}{f"by {shifting_attribute_label}" if shifting_attribute_label else ""}"
    if not save_at and not output_path:
        plt.suptitle(wrap_text(figure_title))
    plt.xticks(positions, x_labels)
    plt.xlabel("SNR")
    plt.ylabel("Average WER in %")
    plt.ylim(0, max([101, max([max(l) for l in machine_values])]))
    plt.grid(alpha=0.3)
    plt.legend()

    if output_path:
        plt.savefig(output_path/f'{figure_title.replace("\n", "")}.png', bbox_inches="tight")
    elif save_at:
        plt.savefig(save_at, bbox_inches="tight")
    else:
        plt.show()

    plt.close()

def plot_x_to_snr(df: pd.DataFrame,
                    plotting_attribute: str,
                    shifting_attribute: str = "model_type",
                    shifting_attribute_label: str = None,
                    output_path: Path|None = None,
                    save_at: Path | None = None,
                  ):

    """
    Plot a specific column to all SNRs, without human WER data for comparison.
    """
    list_shifting_attribute: list = list(df[shifting_attribute].unique())
    x_labels = get_x_labels(df["snr"].unique())

    values: list = []
    for attr in tqdm(list_shifting_attribute, smoothing=0):
        df_attr = df[df[shifting_attribute] == attr]
        values_per_df = []
        for snr in np.sort(df_attr["snr"].unique()):
            df_snr = df_attr[df_attr["snr"] == snr]
            if plotting_attribute == "empty transcripts":
                value = sum(df_snr["machine_transcript"] == "") / len(df_snr)
            else:
                v = torch.tensor(df_snr[plotting_attribute].values)
                value = torch.mean(v[~v.isnan()])
            values_per_df.append(value)
        values.append(torch.tensor(values_per_df))


    positions = range(len(x_labels))
    plt.figure(figsize=[8, 4])

    for mv,l in zip(values, list_shifting_attribute):
        plt.plot(positions, mv, marker="x", label=l)

    figure_title = f"{get_label(plotting_attribute)} for {shifting_attribute_label or shifting_attribute}"
    if not save_at and not output_path:
        plt.suptitle(figure_title)
    plt.xticks(positions, x_labels)
    plt.xlabel("SNR")
    plt.ylabel(get_label(plotting_attribute))
    plt.grid()
    plt.ylim(0)
    plt.legend()

    if output_path:
        plt.savefig(output_path/f'{figure_title.replace("\n", "")}.png', bbox_inches="tight")
    elif save_at:
        plt.savefig(save_at, bbox_inches="tight")
    else:
        plt.show()
    plt.close()


def plot_microscopic_x_to_snr(df: pd.DataFrame,
                              col_name:str,
                              col_label: str = None,
                              y_axis_label: str = None,
                              shifting_attribute: str = "model_type",
                              shifting_attribute_label = None,
                              output_path: Path = None,
                              save_at = None,
                              s = 5,
                              legend_text_size=None,
                              ylim=None,
                              remove_outliers: bool = False,
                              outlier_z_threshold: float = 3,
                              ): # scale figure size
    """
    Regular plot for unspecific columns to (line)plot for each SNR.

    outlier_z_threshold: values whose z-score (computed per shifting attribute, SNR and keyword)
                         exceeds this threshold in absolute value are removed before averaging.
                         Set to None to disable outlier removal.
    """
    if "kw" not in col_name:
        raise ValueError("This plot is for microscopic plotting (per kw)!")

    list_shifting_attribute: list = list(df[shifting_attribute].unique())

    x_labels = get_x_labels(df["snr"].unique())

    values_means: list = []
    for attr in tqdm(list_shifting_attribute, smoothing=0):
        df_attr = df[df[shifting_attribute] == attr]
        values_per_snr = []
        for snr in np.sort(df_attr["snr"].unique()):

            df_snr = df_attr[df_attr["snr"] == snr]
            values_current_snr = []
            for kw in range(3):

                values_for_this_kw = df_snr[col_name].apply(lambda x: x[kw])
                values_for_this_kw = values_for_this_kw[values_for_this_kw.notnull()].astype(float)

                # z-test based outlier removal
                if remove_outliers and len(values_for_this_kw) > 1:
                    std = values_for_this_kw.std(ddof=0)
                    if std > 0:
                        z_scores = (values_for_this_kw - values_for_this_kw.mean()) / std
                        values_for_this_kw = values_for_this_kw[z_scores.abs() <= outlier_z_threshold]

                tmp2 = np.mean(values_for_this_kw)
                assert tmp2 != np.nan
                values_current_snr.append(tmp2)
            values_per_snr.append(values_current_snr)
        values_means.append(values_per_snr)

    positions = range(len(x_labels))
    plt.figure(figsize=[2*s, s])

    line_type = ['-', '--', ':', '-.']
    for v,l,lt in zip(values_means, list_shifting_attribute, line_type):
        for kw, c in zip(range(3), kw_colors_short):
            plt.plot(positions, [o[kw] for o in v], marker="x", color=c, ls=lt, label=f"{l} | {grid_kw_labels[kw]}")


    figure_title = f"Average {y_axis_label or col_label or get_label(col_name)} of keywords {"(derived from time alignments)" if "from_time_align" in col_name else ""}"

    print("not save_at and not output_path", not save_at and not output_path)
    if not save_at and not output_path:
        plt.suptitle(wrap_text(figure_title))
    plt.xticks(positions, x_labels)
    plt.xlabel("SNR")
    plt.ylabel(f"microscopic {y_axis_label or col_label or get_label(col_name)}")
    plt.ylim(0, ylim)
    plt.grid()
    plt.legend(fontsize=legend_text_size)

    if output_path:
        plt.savefig(output_path/f'{figure_title}.png', bbox_inches="tight")
    elif save_at:
        plt.savefig(save_at, bbox_inches="tight")
    else:
        plt.show()
    plt.close()

from pylab import plot, show, savefig, xlim, figure, ylim, legend, boxplot, setp, axes

def plot_corr_per_snr(df: pd.DataFrame,
                    col_name: str,
                    shifting_attribute: str = "model_type",
                    shifting_attribute_label: str = None,
                    output_path: Path|None = None,
                    save_at: Path | None = None,
                    legend_pos = None,
                  ):
    list_shifting_attribute: list = list(df[shifting_attribute].unique())
    x_labels = get_x_labels(df["snr"].unique())

    values: list = []
    for attr in tqdm(list_shifting_attribute, smoothing=0):
        df_attr = df[df[shifting_attribute] == attr]
        values_per_df = []
        for snr in np.sort(df_attr["snr"].unique()):
            df_snr = df_attr[df_attr["snr"] == snr]
            values_per_df.append(corr_or_mut(
                df=df_snr,
                col_name=col_name,
                kw_idx=None,
                wer_col_or_kw_col="wer_human_kw",
                special_metric="spearman_correlation",
            )["value"])
        values.append(torch.tensor(values_per_df))

    positions = range(len(x_labels))
    plt.figure(figsize=[12, 6])

    for v, l in zip(values, list_shifting_attribute):
        plt.plot(positions, v, marker="x", label=l)

    figure_title = f"Correlation of {get_label(col_name)} for {shifting_attribute_label or shifting_attribute}"
    if not save_at and not output_path:
        plt.suptitle(figure_title)
    plt.xticks(positions, x_labels)
    plt.xlabel("SNR")
    plt.ylabel(f"Spearman correlation for {get_label(col_name, l="short")}")
    plt.grid()
    #plt.ylim(0)
    plt.legend(loc="upper right" if legend_pos is None else legend_pos)

    if output_path:
        plt.savefig(output_path / f'{figure_title.replace("\n", "")}.png', bbox_inches="tight")
    elif save_at:
        plt.savefig(save_at, bbox_inches="tight")
    else:
        plt.show()
    plt.close()


def _mask_outliers(mat: np.ndarray, z: float) -> np.ndarray:
    """Set values with |z-score| > z to NaN, column-wise (per keyword). NaNs are ignored."""
    mat = mat.copy()
    mu = np.nanmean(mat, axis=0)
    sd = np.nanstd(mat, axis=0)
    sd = np.where(sd > 0, sd, np.nan)          # constant column -> nothing is an outlier
    with np.errstate(invalid="ignore"):
        zscores = np.abs((mat - mu) / sd)
    mat[zscores > z] = np.nan
    return mat

def box_or_barplot_microscopic_x_to_snr(
        df: pd.DataFrame,
        col_name: Literal["entropy_kw_est", "entropy_kw_from_time_align", "tad_kw"],
        col_label: str|None = None,
        special_metric: Literal["correlation"]|None = None,
        y_axis_label: str = None,
        output_path: Path = None,
        box_or_bar: Literal["box", "bar"] = "bar",
        y_lim=None,
        save_at = None,
        remove_outliers: bool = False,
        z_thresh: float = 3.0,
        hide_outliers= False,
):
    """
    Create 3 boxplots per SNR and group values by the keyword.
    CAN be used to plot correlation to human_transcripts_kw per keyword and SNR, but doesn't have to.
    """
    y_axis_label = get_y_axis_label(col_name) if y_axis_label is None else y_axis_label

    import warnings
    from matplotlib.patches import Patch

    col_label = col_label or col_name          # avoids "Average None ..." in the title
    n_kw = len(grid_kw_labels)

    snrs = sorted(df["snr"].dropna().unique())
    x_labels = get_x_labels(snrs)

    # --- list-of-3 (float | None) column -> (n_rows, 3) float matrix with NaN ---
    def _to_matrix(series: pd.Series) -> np.ndarray:
        rows = []
        for v in series:
            if v is None or (np.isscalar(v) and pd.isna(v)):
                rows.append([np.nan] * n_kw)
            else:
                rows.append([np.nan if (x is None or pd.isna(x)) else float(x) for x in v])
        return np.asarray(rows, dtype=float).reshape(-1, n_kw)

    means = np.full((len(snrs), n_kw), np.nan)
    stds = np.full((len(snrs), n_kw), np.nan)
    raw = [[None] * n_kw for _ in snrs]

    n_removed = 0
    for i, snr in enumerate(snrs):
        sub = df[df["snr"] == snr]
        mat = _to_matrix(sub[col_name])

        if remove_outliers:
            before = np.isfinite(mat).sum()
            mat = _mask_outliers(mat, z_thresh)
            n_removed += before - np.isfinite(mat).sum()

        means[i] = np.nanmean(mat, axis=0)
        stds[i] = np.nanstd(mat, axis=0)
        for k in range(n_kw):
            col = mat[:, k]
            raw[i][k] = col[np.isfinite(col)]

    if remove_outliers:
        print(f"Removed {n_removed} outliers (|z| > {z_thresh}) from {col_name}")

    plt.figure(figsize=(12, 6))
    ax = plt.gca()
    ax.set_axisbelow(True)
    plt.grid(axis="y")

    positions = np.arange(len(snrs))
    group_width = 0.8
    width = group_width / n_kw

    for k, (kw, color) in enumerate(zip(grid_kw_labels, kw_colors)):
        offsets = positions + (k - (n_kw - 1) / 2) * width

        if box_or_bar == "bar":
            plt.bar(
                offsets, means[:, k], width=width * 0.9,
                yerr=None if special_metric == "correlation" else stds[:, k],
                capsize=4, color=color, label=kw, ecolor="black",
            )
        else:  # box
            data = [d if len(d) else np.array([np.nan]) for d in (raw[i][k] for i in range(len(snrs)))]
            plt.boxplot(
                data, positions=offsets, widths=width * 0.9, patch_artist=True,
                boxprops=dict(facecolor=color, alpha=0.7),
                medianprops=dict(color="black"),
                manage_ticks=False,
                showfliers=not hide_outliers
            )

    if box_or_bar == "bar":
        plt.legend()
    else:
        plt.legend(handles=[Patch(facecolor=c, alpha=0.7, label=kw) for kw, c in zip(grid_kw_labels, kw_colors)])

    figure_title = f"Average {col_label} of keywords {"(derived from time alignments) " if "from_time_align" in col_name else ""}grouped by reference keywords"
    if not save_at and not output_path:
        plt.suptitle(wrap_text(figure_title))
    plt.xticks(positions, x_labels)
    plt.xlabel("SNR")
    plt.ylabel(f"microscopic {y_axis_label or col_label}")
    plt.ylim(0,y_lim)

    if output_path:
        plt.savefig(output_path/f'{figure_title}.png', bbox_inches="tight")
    elif save_at:
        plt.savefig(save_at, bbox_inches="tight")
    else:
        plt.show()
    plt.close()

def barplot_x_to_snr(
        df: pd.DataFrame,
        col_name: str,
        col_label: str | None = None,
        shifting_attribute: str = "model_type",
        shifting_attribute_label = None,
        y_axis_label: str = None,
        output_path: Path = None,
        save_at: Path = None,
        in_percent=False,

):
    """
    Create 3 boxplots per SNR and group values by the keyword.
    CAN be used to plot correlation to human_transcripts_kw per keyword and SNR, but doesn't have to.
    """

    x_labels = get_x_labels(df["snr"].unique())
    list_shifting_attribute: list = list(df[shifting_attribute].unique())

    values = {
        "mean": [],
        "std": [],
    }
    for attr in tqdm(list_shifting_attribute, smoothing=0):
        df_attr = df[df[shifting_attribute] == attr]
        mean_values_per_df = []
        std_values_per_df = []
        for snr in np.sort(df_attr["snr"].unique()):
            df_snr = df_attr[df_attr["snr"] == snr]

            v = torch.tensor(df_snr[col_name].values)
            mean_value = torch.mean(v[~v.isnan()]).item()
            std_value = torch.std(v[~v.isnan()]).item()
            mean_values_per_df.append(mean_value)
            std_values_per_df.append(std_value)

        values["mean"].append(torch.tensor(mean_values_per_df))
        values["std"].append(torch.tensor(std_values_per_df))

    scale = 100 if in_percent else 1
    values["mean"] = [m * scale for m in values["mean"]]
    values["std"] = [s * scale for s in values["std"]]

    positions = np.arange(len(x_labels))
    n_groups = len(list_shifting_attribute)
    width = 0.8 / n_groups

    plt.figure(figsize=[12, 6])

    for i, (means, stds, label) in enumerate(zip(values["mean"], values["std"], list_shifting_attribute)):
        offset = (i - (n_groups - 1) / 2) * width

        plt.bar(
            positions + offset,
            means,
            width=width,
            yerr=stds,
            capsize=4,
            label=label
        )
    plt.grid(alpha=0.3)

    plt.legend()
    figure_title = f"Average {col_label if col_label else get_label(col_name)}"
    if not save_at and not output_path:
        plt.suptitle(wrap_text(figure_title))
    plt.xticks(positions, x_labels)
    plt.xlabel("SNR")
    plt.ylabel(f"{y_axis_label or col_label or get_label(col_name)}{" (%)" if in_percent else ""}")
    plt.ylim(0)


    if output_path:
        plt.savefig(output_path/f'{figure_title}.png', bbox_inches="tight")
    elif save_at:
        plt.savefig(save_at, bbox_inches="tight")
    else:
        plt.show()
    plt.close()

def boxplot_corr_per_listener(df: pd.DataFrame,
                              col_name: str,
                              model: str,
                              model_type: str | list[str],
                              xlabel: str = None,
                              special_metric: Literal["spearman_correlation", "mutual_information"] = "spearman_correlation",
                              output_path: Path = None,
                              shifting_attribute = "model_type"):

    list_shifting_attribute: list = list(df[shifting_attribute].unique())
    values = []
    values_per_listener = []
    for attr in list_shifting_attribute:
        df_model_type = df[df[shifting_attribute]==attr]
        df_model_type = df_model_type.dropna()

        values.append(corr_or_mut(
            df=df_model_type,
            col_name=col_name,
            kw_idx=None,
            special_metric=special_metric,
            wer_col_or_kw_col="wer_human_kw"
        ))

        value_arr_tmp = []

        listeners = df_model_type["listener"].unique()
        for l in listeners:
            df_listener = df_model_type[df_model_type["listener"]==l]
            value_arr_tmp.append(corr_or_mut(
            df=df_listener,
            col_name=col_name,
            kw_idx=None,
            special_metric=special_metric,
            wer_col_or_kw_col="wer_human_kw"
        ))

        values_per_listener.append(value_arr_tmp)

    fig, ax = plt.subplots(figsize=(7, 7))

    positions = range(1, len(list_shifting_attribute) + 1)

    corr_arr = [[o["value"] for o in v] for v in values_per_listener]
    tmp = ax.boxplot(corr_arr,
                     # notch=False,
                     positions=positions,
                     # meanline=True,
                     showmeans=True,
                     )

    title = f"{get_label(special_metric)} of human WER and {model}'s {get_label(col_name)} for each listener"
    plt.title(wrap_text(title, 55))

    plt.ylabel(get_label(special_metric))
    if xlabel:
        plt.xlabel(xlabel)
    ax.grid(alpha=0.3)
    if special_metric == "spearman_correlation":
        x_label = [f"{l}\ntotal corr. coef.: {v["value"]:.2f}\np-value: {v["p-value"]:.3f}" for l, v in
                   zip(list_shifting_attribute, values)]
    else:
        x_label = [f"{l}\ntotal mut. info.: {v["value"]:.2f}" for l, v in zip(list_shifting_attribute, values)]

    plt.xticks(positions, x_label)
    ax.legend([tmp["means"][0], tmp["medians"][0]], ["Means", "Medians"], loc="upper right")

    y_lim_top = 1
    y_lim_button = -1
    if all([all([k>0 for k in o]) for o in corr_arr]):
        y_lim_button = 0
    elif all([all([k<0 for k in o]) for o in corr_arr]):
        y_lim_top = 0
    plt.ylim(y_lim_button, y_lim_top)

    if output_path:
        plt.savefig(output_path/f'{title.replace("\n", "")}.png', bbox_inches="tight")
    plt.close()

def plot_corr_for_laptev_alphas(df: pd.DataFrame,
                                col_name: str,
                                model: str,
                                model_type: str | list[str],
                                xlabel: str = None,
                                special_metric: Literal["spearman_correlation", "mutual_information"] = "spearman_correlation",
                                output_path: Path = None,
                                shifting_attribute = "model_type"):

    list_shifting_attribute: list = list(df[shifting_attribute].unique())
    values = []
    for attr in list_shifting_attribute:
        min_and_mean = []
        for m in ["min", "mean"]:
            df_cp = df.copy()
            df_cp[col_name] = df_cp[col_name].apply(lambda x: x[m])
            df_attr = df_cp[df_cp[shifting_attribute]==attr]
            df_attr = df_attr.dropna()
            corr_coef = corr_or_mut(
                df=df_attr,
                col_name=col_name,
                kw_idx=None,
                special_metric=special_metric,
                wer_col_or_kw_col="wer_human_kw"
            )
            min_and_mean.append(corr_coef)
        values.append(min_and_mean)

    fig, ax = plt.subplots(figsize=(12, 7))

    corr_min = [v[0]["value"] for v in values]
    corr_mean = [v[1]["value"] for v in values]
    tmp = ax.plot(
        list_shifting_attribute, corr_min, "ro",
        list_shifting_attribute, corr_mean, "bo"
    )

    ax.legend(["Minimum", "Mean"], title="aggregation function")
    plt.xlabel("alpha")


    title = f"{get_label(special_metric)} of human WER and {model}'s {get_label(col_name)} with different alpha values"
    plt.title(wrap_text(title, 55))

    plt.ylabel(get_label(special_metric))
    ax.grid()

    if output_path:
        plt.savefig(output_path/f'{title.replace("\n", "")}.png', bbox_inches="tight")
    plt.close()

def boxplot_microscopic_special_metric_per_keyword(
        df: pd.DataFrame,
        col_name: Literal["entropy_kw_est", "entropy_kw_from_time_align", "tad_kw"],
        col_compare_against_ref_kw: Literal["machine_transcript_kw_est", "machine_transcript_kw_from_time_align", "human_transcript_kw"],  #kw column, estimated_transcript_kw for calibration
        special_metric: Literal["spearman_correlation", "mutual_information"] = "spearman_correlation",
        multiple_runs: bool = False,
        output_path: Path|None = None):
    """
    3 boxplots for either spearman correlation or mutual information
    """

    tmp_labels_dict = {
        "human_transcript_kw": "listener's",
        "machine_transcript_kw_est": " machine's", # specifically for calibration
        "machine_transcript_kw_from_time_align": "time-alignment-derived machine's, ",  # specifically for calibration
    }
    cali = " (calibration)" if "machine_trans_kw" in col_compare_against_ref_kw else ""

    # the speech intelligibility is basically the wer between human transcripts and reference.
    # we want to measure a correlation between that, and the entropies. no need for  machine_trans_kw(_from_time_align) here!

    values_per_group_array = []

    values_per_kw_label = []

    for kw_idx in tqdm(range(3), smoothing=0):
        value_array_per_kw = []

        #values_per_kw_label.append(corr_or_mut(special_metric, df, kw_idx))
        values_per_kw_label.append(corr_or_mut(
            df=df,
            col_name=col_name,
            kw_idx=kw_idx,
            wer_col_or_kw_col=col_compare_against_ref_kw,
            special_metric="spearman_correlation",
        ))

        for kw in grid_kw_vocab[grid_kw_labels[kw_idx]]:
            df_keyword = df[df["reference_kw"].str[kw_idx].eq(kw)]
            value_array_per_kw.append(corr_or_mut(
            df=df_keyword,
            col_name=col_name,
            kw_idx=kw_idx,
            wer_col_or_kw_col=col_compare_against_ref_kw,
            special_metric="spearman_correlation",
        ))

        values_per_group_array.append(value_array_per_kw)

    all_above_zero = all([all(map(lambda x: x["value"]>=0, v)) for v in values_per_group_array])

    fig, ax = plt.subplots(figsize=(9, 7))

    positions = range(1, 3 + 1)


    tmp = ax.boxplot([[o["value"] for o in v] for v in values_per_group_array],
                     # notch=False,
                     positions=positions,
                     # meanline=True,
                     showmeans=True,
                     )
    runs = " over multiple runs" if multiple_runs else ""
    title = f"{get_label(special_metric)} between the {tmp_labels_dict[col_compare_against_ref_kw]} word-level WER and whisper's token-level {get_label(col_name)} (total and for each keyword{cali}){runs}"
    plt.title(wrap_text(title, 65))

    plt.ylabel("Spearman Correlation Coefficient" if special_metric == "spearman_correlation" else "Mutual Information")
    ax.grid()
    if special_metric == "spearman_correlation":
        x_label = [f"{l}\ntotal corr. coef.: {v["value"]:.2f}\np-value: {v["p-value"]:.3f}" for l, v in zip(grid_kw_labels, values_per_kw_label)]
    else:
        x_label = [f"{l}\ntotal mut. info.: {v["value"]:.2f}" for l, v in zip(grid_kw_labels, values_per_kw_label)]

    plt.xticks(positions, x_label)
    ax.legend([tmp["means"][0], tmp["medians"][0]], ["Means", "Medians"], loc="upper right")
    plt.ylim(0 if all_above_zero else -1, 1)

    if output_path:
        plt.savefig(output_path/f'{title.replace("\n", "")}.png', bbox_inches="tight")
    plt.close()

def barplot_finetuning_progress(
        df: pd.DataFrame,
        y_axis_label: str = None,
        col_label: str | None = None,
        shifting_attribute: str = "model_type",
        shifting_attribute_label = None,
        save_at: Path = None,
        output_path: Path = None,
        in_percent=False,
):
    """
    Regular plot for unspecific columns to (line)plot for each SNR.
    """

    list_shifting_attribute: list = list(df[shifting_attribute].unique())
    df_human_data = df[df[shifting_attribute] == list_shifting_attribute[0]][["reference_kw", "human_transcript_kw", "snr"]]

    human_wers = []
    for snr in np.sort(df_human_data["snr"].unique()):
        tmp=[]
        for i in range(3):
            t = df_human_data[df_human_data["snr"] == snr]["human_transcript_kw"].apply(lambda x: x[i])
            r = df_human_data[df_human_data["snr"] == snr]["reference_kw"].apply(lambda x: x[i])
            tmp.append(sum(t!=r)/len(r))
        human_wers.append(tmp)


    x_labels = get_x_labels(df["snr"].unique())

    values_means: list = []
    for attr in tqdm(list_shifting_attribute, smoothing=0):
        df_attr = df[df[shifting_attribute] == attr]
        values_per_snr = []
        for snr in np.sort(df_attr["snr"].unique()):

            df_snr = df_attr[df_attr["snr"] == snr]
            values_current_snr = []
            for kw in range(3):

                refs = df_snr["reference_kw"].apply(lambda x: x[kw])
                trans = df_snr["machine_transcript_kw_est"].apply(lambda x: x[kw])
                values_for_this_kw = (refs != trans).mean()
                assert values_for_this_kw != np.nan
                values_current_snr.append(values_for_this_kw.item())

            values_per_snr.append(values_current_snr)
        values_means.append(values_per_snr)

    data = np.array(values_means)  # shape (2, 12, 3)

    scale = 100 if in_percent else 1
    data = data * scale
    human_wers = [[v * scale for v in row] for row in human_wers]

    n0, n1, n2 = data.shape
    from matplotlib.colors import to_rgb

    x = np.arange(n1)  # 12 groups along the x axis
    width = 0.8 / n2  # 3 bars share each group's width
    base_colors = kw_colors_short

    def lighten(color, amount=0.55):
        """Blend a color toward white."""
        return tuple(c + amount * (1 - c) for c in to_rgb(color))

    fig, ax = plt.subplots(figsize=(10, 5))

    for k in range(n2):
        offset = (k - (n2 - 1) / 2) * width
        # first element of dim 0: lighter shade, drawn behind, no legend entry
        ax.bar(x + offset, data[0, :, k], width,
               color=lighten(base_colors[k]), zorder=2)
        # second element of dim 0: full color, drawn in front, shown in legend
        ax.bar(x + offset, data[1, :, k], width,
               color=base_colors[k], zorder=3,
               label=grid_kw_labels[k] if n2==3 else "target wort")

        human_x = [o+ 0.25 * (k-1) for o in range(len(x_labels))]
        ax.scatter(human_x, [o[k] for o in human_wers], color="black", marker="x", s=30, zorder=5, label="Human score" if k==0 else None)

    ax.set_xticks(x)
    ax.set_xticklabels(x_labels)
    ax.set_ylabel("WER (%)")
    ax.set_xlabel("SNR")
    ax.legend()
    ax.grid(axis="y", alpha=0.3, zorder=0)
    #plt.tight_layout()
    if save_at:
        plt.savefig(save_at, bbox_inches="tight")
    else:
        plt.show()
    plt.close()

def heatmap(
        df: pd.DataFrame,
        y_axis_label: str = None,
        col_label: str | None = None,
        remove_outliers: list[bool] = None,
        save_as: Path|None = None,
        y_lim_top=None,
        vmax=None|list,
        y_bins = None,
        ):
    remove_outliers = remove_outliers if isinstance(remove_outliers, list) else [False, False]
    y_lim_top = y_lim_top if isinstance(y_lim_top, list) else [None, None]
    vmax = vmax if isinstance(vmax, list) else [None, None]
    df = df[~df[col_label].isna()]
    y_bins = [(o if o is not None else 60) for o in y_bins] if isinstance(y_bins, list) else [60, 60]

    # Create evenly spaced x-axis positions
    x_labels = get_x_labels(df["snr"].unique())
    positions = range(0, len(x_labels))

    snr_positions = {snr: pos for pos, snr in enumerate(sorted(df["snr"].unique()))}

    df["snr_pos"] = df["snr"].map(snr_positions)

    fig, axs = plt.subplots(
        2, 3,
        figsize=(20, 10),
        layout="constrained"
    )
    def make_subplot(
            ax: matplotlib.axes._axes.Axes,
            df: pd.DataFrame,
            y_label: str,
            correct: bool,
            y_bins,
            vmax=None,
            remove_outliers: bool = False,
            y_lim_top: bool|None = False,
            ):
        from matplotlib.colors import LogNorm
        if remove_outliers:
            selector = np.abs(stats.zscore(df[col_label])) < 3
            df = df[selector]

        # Incorrectly recognized
        df = df[~df[col_label].isna()]
        in_correct = df[df["correctly_recognized"] == correct]
        ax.set_xticks(positions)

        x_bins = [
            np.arange(-0.5, len(x_labels) + 0.5, 1),
            y_bins
        ]

        hist = ax.hist2d(
            x=in_correct["snr_pos"],
            y=in_correct[col_label],
            bins=x_bins,
            cmap="Greens" if correct else "Reds",
            alpha=1,
            vmax=vmax,
        )
        ax.set_ylim(top=y_lim_top)

        plt.colorbar(hist[3], ax=ax, label="Number of observations")

        ax.set_xticklabels(x_labels)

        ax.set_xlabel(y_axis_label)
        ax.set_ylabel(col_label)
        ax.set_title(f"{"Correctly" if correct else "Incorrectly"} recognized word ({y_label})")

        ax.grid(axis="x", alpha=0.3)


    for i in range(3):
        df_copy = df.copy()
        df_copy[col_label] = df_copy[col_label].apply(lambda x: x[i])

        df_copy["correctly_recognized"] = df_copy["correctly_recognized"].apply(lambda x: x[i])


        selector = np.abs(stats.zscore(df_copy[col_label])) < 3
        df_copy = df_copy[selector]
        for n, c in zip(range(2), [False, True]):

            make_subplot(axs[n, i],
                         df_copy.copy(),
                         correct=c,
                         y_label=grid_kw_labels[i],
                         vmax=vmax[n],
                         remove_outliers=remove_outliers[n],
                         y_lim_top=y_lim_top[n],
                         y_bins=y_bins[n] if isinstance(y_bins[n], int) else y_bins[n][i],
                         )


    if save_as:
        plt.savefig(save_as, bbox_inches="tight")
    else:
        plt.show()
    plt.close()

def violin_plot_macro(df: pd.DataFrame, metric_column: str, save_as: str, ylim=None):
    ylim = [None, None] if ylim is None else ylim
    c = Counter(df["wer_human_kw"])
    x_labels = [f"{round(o.item(), 2)}\n({c[o]})" for o in np.sort(df["wer_human_kw"].unique())]

    plt.figure(figsize=(7,5))
    sns.violinplot(
        x=df["wer_human_kw"],
        y=df[metric_column],
        color="lightgreen",
        cut=0,
    )

    regr = stats.linregress(df["wer_human_kw"], df[metric_column])

    x = np.arange(len(x_labels))
    y = regr.intercept + regr.slope * np.sort(df["wer_human_kw"].unique())

    # Draw regression line

    # plt.plot(
    #     x,
    #     y,
    #     color="red",
    #     linestyle="--",
    #     marker="o",
    #     label="Regression line",
    # )

    plt.xlabel("Human WER and number of observations")
    plt.ylabel(get_label(metric_column, l="short"))
    if not save_as:
        plt.title(f"{get_label(metric_column)} per WER of human listeners")
    plt.xticks(labels=x_labels, ticks=range(len(x_labels)))
    plt.tight_layout()
    plt.ylim(ylim[0], ylim[1])


    plt.grid(axis="x", alpha=0.3)

    if save_as:
        plt.savefig(save_as, bbox_inches="tight")
    else:
        plt.show()

    plt.close()

class PredictorPlots:
    labels = {
        "LogisticRegression":{
            "ylabel": "Adjusted score",
            "title": "Average accuracy of logistic regression with 5-fold cross-validation between different metrics with the human WER (keywords only)",
        },
        "LinearRegression": {
            "ylabel":"absolute mean error",
            "title": "Average error of linear regression with 5-fold cross-validation between different metrics with the human WER (keywords only)"
        },
    }
    @classmethod
    def plot_macroscopoic(self,
            results: list,
            output_path: Path|None = None):
        scores = []
        labels = []
        if len(results)==0:
            return
        rt = {o["regression_type"] for o in results}
        assert len(set(rt))==1
        rt = tuple(rt)[0]

        for i, item in enumerate(results):
            result = item["results"][0]
            score = result.get("mean score of valid rows")
            score = abs(score)
            scores.append(score)
            labels.append("\n".join(get_label(o, "short") for o in item.get("used metrics")))

        plt.figure(figsize=(10, 7))
        labels = [f"{s:.2f}\n{l}" for l,s in zip(labels, scores)]
        plt.bar(labels, scores, width=0.8)
        plt.grid()

        plt.ylabel(self.labels[rt]["ylabel"])
        title = "Macroscopic metrics - " + self.labels[rt]["title"]
        plt.title(wrap_text(title, 65))

        if output_path:
            plt.savefig(output_path / f'{title.replace("\n", "")}.png', bbox_inches="tight")
        else:
            plt.show()
        plt.close()

    @classmethod
    def plot_microscopic(self,
        results: list,
        output_path: Path|None = None):

        metrics = [o["used metrics"] for o in results]
        metrics = ["\n".join(get_label(v, "short") + ("*" if "est" in v else "**") for v in o) for o in metrics]
        metrics = ["\n"+m for m in metrics]

        x_ticks = np.arange(len(metrics))
        width = 0.6 / max(len(grid_kw_labels), 1)
        bar_spacing = 0.03

        fig, ax = plt.subplots(figsize=(max([len(metrics)*2 + 2, 6]), 7))
        for i, (keyword, color) in enumerate(zip(grid_kw_labels, kw_colors_short)):
            keyword_scores = []

            for r in results:
                score = [o["adjusted score"] for o in r["results"] if o["keyword type"]==keyword][0]
                keyword_scores.append(score)

            offset = (i - (len(grid_kw_labels) - 1) / 2) * (width + bar_spacing)
            ax.bar(
                x=x_ticks + offset,
                height=keyword_scores,
                width=width,
                label=keyword,
                color = color,
            )
            for x, score in zip(x_ticks + offset, keyword_scores):
                ax.text(x, -0.03, s=f"{score:.2f}", ha="center", va="top", fontsize=8, rotation=0, clip_on=False)

        ax.set_ylabel("Adjusted score")
        title = f"Microscopic metrics - Average accuracy of logistic regression with 5-fold cross-validation between different metrics with the human WER (keywords only)"
        plt.title(wrap_text(title, 45 + 5*len(metrics)))
        plt.grid()

        ax.set_yticks(torch.linspace(0, 1, steps=11))
        ax.set_xticks(x_ticks)
        ax.set_xticklabels(metrics)
        ax.legend(title="Keyword")
        ax.legend(loc="lower right")

        ax.legend(loc="lower right", title="Keyword")

        fig.text(
            0.02, 0.02,
            "* keyword positions based on estimation \n** keyword position based on timestamps",
            ha="left",
            fontsize=9
        )

        if output_path:
            plt.savefig(output_path / f'{title.replace("\n", "")}.png', bbox_inches="tight")
        else:
            plt.show()

        plt.close(fig)

class AvsecPlotter:

    @classmethod
    def plot_macroscopoic(self,
                          snr,
                          mean,
                          std,
                          metric_name,
                          output_dir: Path) -> None:

        x = np.arange(len(snr))

        plt.figure(figsize=(12, 6))

        plt.errorbar(
            x,
            mean,
            yerr=std,
            fmt='o',
            capsize=5,
            markersize=6
        )

        plt.xticks(x, snr)
        plt.xlabel("SNR")
        plt.ylabel(get_label(metric_name, l="short"))
        plt.title(f"{get_label(metric_name)} per SNR (mean±std)")
        plt.grid(axis="y", alpha=0.3)

        plt.tight_layout()
        if output_dir:
            plt.savefig(output_dir / f'{metric_name}.png', bbox_inches="tight")
        else:
            plt.show()
        pass


def plot_human_data_micro(
        df: pd.DataFrame,
        trans_col: list[str] = None,
        trans_col_names: list[str] = None,
        #shifting_attribute: str = "model_type",
        output_path: Path = None,
        save_at: Path = None,
        avsec_col: bool|None=None,
        s=6,
        legend_text_size=None,
):
    # plot human values

    x_labels = get_x_labels(df["snr"].unique())

    positions = range(len(x_labels))
    plt.figure(figsize=[2*s, s])

    # plot human values

    human_values = []
    for snr in np.sort(df["snr"].unique()):
        df_snr = df[df["snr"] == snr]
        if not avsec_col:
            wer_snr = wer_per_kw_mean(df_snr["reference_kw"].values, df_snr["human_transcript_kw"].values, avr_over_all_kw=False)

        else:
            wer_snr = df_snr["wer_human_kw"].mean()
        human_values.append(wer_snr)
    human_values = torch.Tensor(human_values) * 100


    for i in range(3):
        plt.plot(
            positions,
            human_values[:, i].numpy(),
            color=kw_colors[i],
            label=f"Human | {grid_kw_labels[i]}",
            linewidth=2,
            marker="o",
            linestyle = "-",
        )

    trans_col = [] if trans_col is None else trans_col
    trans_col_names = [] if trans_col_names is None else trans_col_names

    line_styles = ["--", ":", "-."]
    for col_idx, col in enumerate(trans_col):
        values = []
        for snr in np.sort(df["snr"].unique()):
            df_snr = df[df["snr"] == snr]
            if not avsec_col:
                wer_snr = wer_per_kw_mean(df_snr["reference_kw"].values, df_snr[col].values,
                                          avr_over_all_kw=False)

            else:
                wer_snr = df_snr["wer_human_kw"].mean()
            values.append(wer_snr)
        values = torch.Tensor(values) * 100

        for i in range(3):
            plt.plot(
                positions,
                values[:, i].numpy(),
                color=kw_colors[i],
                label=f"Machine | {grid_kw_labels[i]} | {trans_col_names[col_idx]}",
                linewidth=2,
                marker="x",
                linestyle=line_styles[col_idx],
            )
    plt.xlabel("SNR")
    plt.ylabel("WER in %")
    if not save_at:
        plt.title(f"Microscopic WER")
    plt.xticks(labels=x_labels, ticks=range(len(x_labels)))

    plt.xlabel("SNR")
    plt.ylabel("Average WER in %")
    plt.ylim(0, 101)
    plt.grid(alpha=0.3)
    plt.legend(fontsize=legend_text_size)

    if save_at:
        plt.savefig(save_at, bbox_inches="tight")
    else:
        plt.show()


def plot_corr_over_snr(df, col_name, shifting_attibute="name",
                       min_n=10, return_df=False, save_at=None):
    LINESTYLES = ["-", "--", ":", "-."]

    human_error = wer_per_kw(df["reference_kw"], df["human_transcript_kw"]).T
    err = np.array([list(e) for e in human_error], dtype=float)    # (N, 3)
    vals = np.array([list(v) for v in df[col_name]], dtype=float)  # (N, 3)
    snr = df["snr"].to_numpy()
    names = df[shifting_attibute].to_numpy()

    snr_levels = np.sort(pd.unique(snr))          # shared across all names
    name_levels = list(pd.unique(names))

    # corr[name][snr_idx, kw_idx]
    corr = {n: np.full((len(snr_levels), 3), np.nan) for n in name_levels}

    for n in name_levels:
        for i, s in enumerate(snr_levels):
            m = (snr == s) & (names == n)
            for k in range(3):
                x, y = vals[m, k], err[m, k]
                ok = ~(np.isnan(x) | np.isnan(y))
                x, y = x[ok], y[ok]
                if len(x) < min_n or np.std(x) == 0 or np.std(y) == 0:
                    continue
                corr[n][i, k] = spearmanr(x, y)[0]
                print(spearmanr(x, y)[1])

    _, ax = plt.subplots(figsize=(9, 5))

    xpos = np.arange(len(snr_levels))  # equally spaced positions
    for j, n in enumerate(name_levels):
        for k, kw in enumerate(grid_kw_labels):
            ax.plot(xpos, corr[n][:, k],
                    color=kw_colors[k],
                    linestyle=LINESTYLES[j % len(LINESTYLES)],
                    marker="x",
                    label=f"{n} | {kw}")

    ax.axhline(0, color="black", lw=1, ls="-")
    ax.set_xlabel("SNR", fontsize=12)
    ax.set_ylabel(f"Spearman correlation", fontsize=12)
    if not save_at:
        ax.set_title(f"Correlation of '{col_name}' with human keyword error vs. SNR")
    ax.set_xticks(xpos)
    ax.set_xticklabels(get_x_labels(snr_levels))
    ax.tick_params(axis="both", labelsize=14)
    ax.legend(fontsize=10, framealpha=1)
    ax.grid(alpha=0.3)
    plt.tight_layout()

    if save_at:
        plt.savefig(save_at, bbox_inches="tight")
    else:
        plt.show()
    plt.close()

    cols = pd.MultiIndex.from_product([name_levels, grid_kw_labels],
                                      names=[shifting_attibute, "keyword"])
    if return_df:
        return pd.DataFrame(np.hstack([corr[n] for n in name_levels]),
                        index=snr_levels, columns=cols)