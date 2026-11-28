import json
import shutil
from abc import abstractmethod
from typing import Tuple, List, Literal, cast, Callable
import pandas as pd
import torch
from torch.distributions import Categorical
from pathlib import Path
import logging
import numpy as np
from tqdm import tqdm
import os
import math
import xlsxwriter

from logistic_regression import build_predictors
from utils.logging_utils import catch_time
from utils.plotting_utils import plot_regr_line_for_spearman_corr, plot_metrics, \
    plot_wer_to_snr, boxplot_corr_per_listener, plot_microscopic_x_to_snr, plot_x_to_snr, \
    boxplot_microscopic_special_metric_per_keyword, join_kw_list, box_or_barplot_microscopic_x_to_snr, barplot_x_to_snr, plot_corr_for_laptev_alphas,\
    get_label, AvsecPlotter
from utils.werpy_utils import normalize
from utils.wer_needleman_wunsch import wer_needleman_wunsch, wer_needleman_wunsch_per_sample, _needlemann_wunsch
from utils.dataset_utils import get_dataset
from utils.variables import *
from utils.correlation_metrics import corr_or_mut

logger = logging.getLogger(__name__)
from utils.new_config_dataclass import InferenceConfig

from panphon.distance import Distance
dist = Distance()

from phonemizer.backend import EspeakBackend
backend = EspeakBackend("en-us")
phonemize = backend.phonemize

def ds_organizer(
        dataset_type: Literal["sentence", "grid_bc", "libri", "avsec2_enhanced"],
        var: Literal["reference_field"],
        ):
    return woo[var][dataset_type]

woo = {
    "reference_field": {
                    "grid":             "sentence",
                   "grid_bc":           "sentence",
                   "libri":             "text",
                   "avsec2_enhanced":   "reference"}
}

laptev_alpha_value: float = 0.6
alpha_values = [0.3, 0.4, 0.5, 0.6, 0.7, .8, .9, .95, .99]
mtd_delta_t_list = [1, 2, 3, 4, 5]
def remove_nan(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    is_nan = torch.isnan(x) | torch.isnan(y)
    return x[~is_nan], y[~is_nan]

def find_ordered_indices(transcript: list, keywords_to_find: list) -> list[int]:
    indices = []
    j = 0  # pointer for keywords

    assert [transcript.index(s) for s in keywords_to_find if s is not None] or True # no exception being thrown is assert enough

    for i, val in enumerate(transcript):
        if j < len(keywords_to_find):
            if keywords_to_find[j] is None:
                indices.append(None)
                j+=1
                continue

            if val == keywords_to_find[j]:
                indices.append(i)
                j += 1
                if j == len(keywords_to_find):
                    break
    rest = len(keywords_to_find) - len(indices)
    indices.extend([None for _ in range(rest)])
    assert len(indices) == len(keywords_to_find)
    return indices

def ref_alignments_to_seconds_and_rm_non_words(ref_alignments: list[dict]) -> list[dict]:
    for r in ref_alignments:
        r["start"] = int(r["start"])/16000
        r["end"] = int(r["end"])/16000

    return [a for a in ref_alignments if a["word"] not in ["sil", "sp"]]


def plot_regr_lines(df: pd.DataFrame, config: InferenceConfig):
    summary = []
    #wers_human_kw, wers_machine_kw, avg_logprobs
    # calc person correlation

    # name = f"WER of human result and {config.model.name}({config.model.model_type})"
    # r_val, p_val, x_normality_p, y_normality_p = calc_pearson_corr(df[["wer_human_kw", "wer_machine_kw"]],
    #                                                                   output_path=config.output_path,
    #                                                                   name=name,
    #                                                                   xlabel=f"WER of human results (only keywords)",
    #                                                                   ylabel=f"WER ({config.model.name}, only keywords)")
    # summary.append({
    #     "metric": "person correlation",
    #     "of": name,
    #     "correlation_coefficient": f"{r_val:.10f}",
    #     "p_value": f"{p_val:.10f}",
    #     "x_normality_p_value": f"{x_normality_p:.10f}",
    #     "y_normality_p_value": f"{y_normality_p:.10f}",
    # })

    # name = f"the WER of human results and average log probability score of {config.model.name}({config.model.model_type})"
    # r_val, p_val, x_normality_p, y_normality_p = calc_pearson_corr(df[["wer_human_kw", "avg_logprob"]],
    #                                                                   output_path=config.output_path,
    #                                                                   name=name,
    #                                                                   xlabel=f"WER of human results (only keywords)",
    #                                                                   ylabel=f"average logprob ({config.model.name})")
    # summary.append({
    #     "metric": "person correlation",
    #     "of": name,
    #     "correlation_coefficient": f"{r_val:.10f}",
    #     "p_value": f"{p_val:.10f}",
    #     "x_normality_p_value": f"{x_normality_p:.10f}",
    #     "y_normality_p_value": f"{y_normality_p:.10f}",
    # })

    # calc spearman correlation
    name = f"the WER of human transcripts and {config.model.name}({config.model.model_type}) whisper transcripts (kw only)"
    r_val, p_val = plot_regr_line_for_spearman_corr(df[["wer_human_kw", "wer_machine_kw"]],
                                                    output_path=config.output_path,
                                                    name=name,
                                                    xlabel=f"WER of human results (only keywords)",
                                                    ylabel=f"WER ({config.model.name}, only keywords)")

    summary.append({
        "metric": "spearman correlation",
        "of": name,
        "correlation_coefficient": f"{r_val:.10f}",
        "p_value": f"{p_val:.10f}",
    })

    name = f"the WER of human results and average log probability score of {config.model.name}({config.model.model_type})"
    r_val, p_val = plot_regr_line_for_spearman_corr(df[["wer_human_kw", "avg_logprob"]],
                                                    output_path=config.output_path,
                                                    name=name,
                                                    xlabel=f"WER of human results (only keywords)",
                                                    ylabel="average log probability score")
    summary.append({
        "metric": "spearman correlation",
        "of": name,
        "correlation_coefficient": f"{r_val:.10f}",
        "p_value": f"{p_val:.10f}",
    })

    return summary


def evaluate_individual_run(config: InferenceConfig,
                            df_single_run: pd.DataFrame,
                            restrict_vocab: bool) -> None:
    results_dir = get_results_dir(config.output_path) / ("results_restrict_vocab" if restrict_vocab else "results_full_vocab")
    if config.data.test_split.dataset_type == ["grid_bc"]:
        assert has_even_snrs(df_single_run)
    file_name_df_creation_summary = results_dir / "df_creation_summary.json"

    if file_name_df_creation_summary.exists():
        with open(file_name_df_creation_summary, "r", encoding="utf-8") as file:
             tmp = json.load(file)
    else:
        tmp = {}

    if results_dir.exists():
        shutil.rmtree(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    if tmp:
        with open(file_name_df_creation_summary, "w", encoding="utf-8") as file:
             json.dump(tmp, file, indent=4)

    summary = get_summary(df=df_single_run, dataset_type=config.data.test_split.dataset_type)

    metrics = ["avg_logprob", "wer_machine", "wer_machine_kw", "machine_transcripts_len"]

    CorrelationManager.calculate_and_save_correlations(
        df=df_single_run,
        metrics = ["macroscopic_entropy", "mtd", "laptev", "entropy_kw_est", "entropy_kw_fixed",
                   "wer_machine", "entropy_kw_from_time_align", "tad_kw", "tad_kw_fixed", "laptev_kw_est", "laptev_kw_fixed","laptev_kw_from_time_align"],
        save_dir=results_dir)

    dir_plots = results_dir / "plots"
    if dir_plots.exists():
        shutil.rmtree(dir_plots)
    dir_plots.mkdir(parents=False, exist_ok=False)

    for m in tqdm(metrics, smoothing=0):
        plot_metrics(data=[df_single_run[m]],
                     x_label=[config.model.model_type],
                     output_path=dir_plots)

    if config.data.test_split.dataset_type != "grid":
        plot_x_to_snr(df=df_single_run[["machine_transcript", "snr", "model_type"]],
                      plotting_attribute="empty transcripts",
                      shifting_attribute_label="whisper",
                      shifting_attribute="model_type",
                      output_path=dir_plots)

        plot_wer_to_snr(df=df_single_run[["human_transcript_kw", "machine_transcript", "snr", "reference_kw", "reference", "model_type"]],
                        ref_col="reference",
                        trans_col="machine_transcript",
                        shifting_attribute="model_type",
                        output_path=dir_plots)

        plot_wer_to_snr(df=df_single_run[["human_transcript_kw", "machine_transcript_kw", "snr", "reference_kw", "model_type"]],
                        ref_col="reference_kw",
                        trans_col="machine_transcript_kw",
                        shifting_attribute="model_type",
                        output_path=dir_plots)

                            #########################
                            #  macroscopic metrics  #
                            #########################
        if config.extract_logprobs:
            if config.data.test_split.dataset_type == "grid_bc":
                metrics = ["macroscopic_entropy", "mtd", "laptev"]
                dirs = ["entropy_(macro)", "mtd_(macro)", "laptev_(macro)"]
                for metric, d in zip(metrics, dirs):

                    curr_dir = dir_plots / d
                    curr_dir.mkdir(exist_ok=False)

                    barplot_x_to_snr(df=df_single_run[[metric, "snr", "model_type"]],
                                     col_name=metric,
                                     shifting_attribute_label="whisper",
                                     shifting_attribute="model_type",
                                     output_path=curr_dir)

                    boxplot_corr_per_listener(
                        df_single_run[[metric, "wer_human_kw", "model_type", "listener"]],
                        col_name=metric,
                        special_metric="spearman_correlation",
                        model=config.model.name,
                        model_type=config.model.model_type,
                        output_path=curr_dir)

                    boxplot_corr_per_listener(
                        df_single_run[[metric, "wer_human_kw", "model_type", "listener"]],
                        col_name=metric,
                        special_metric="mutual_information",
                        model=config.model.name,
                        model_type=config.model.model_type,
                        output_path=curr_dir)

                            #########################
                            #  microscopic metrics  #
                            #########################

    keyword_columns = ["machine_transcript_kw_est", "machine_transcript_kw_from_time_align"]
    output_dirs = [dir_plots/"est_kw", dir_plots/"kw_from_time_align"]

    for kw_col, out_dir in zip(keyword_columns, output_dirs):
        if kw_col == "machine_transcript_kw_from_time_align" and not config.word_timestamps:
            continue

        out_dir.mkdir(parents=False, exist_ok=False)
        kw_col: Literal["machine_transcript_kw_est", "machine_transcript_kw_from_time_align"]

        entropies_kw_col = "entropy_kw_est" if kw_col == "machine_transcript_kw_est" else "entropy_kw_from_time_align"
        laptev_kw_col = "laptev_kw_est" if kw_col == "machine_transcript_kw_est" else "laptev_kw_from_time_align"

        plot_wer_to_snr(
            df=df_single_run[["human_transcript_kw", kw_col, "snr", "reference_kw", "model_type"]],
            ref_col="reference_kw",
            trans_col=kw_col,
            shifting_attribute="model_type",
            output_path=out_dir)

        def generate_plots_for_microscopic_metric(kw_col, metric_col, curr_dir):

            box_or_barplot_microscopic_x_to_snr(
                df_single_run[["reference_kw", "model_type", "snr", metric_col]],
                col_name=metric_col,
                col_label="entropy",
                output_path=curr_dir,
                box_or_bar="bar")

            boxplot_microscopic_special_metric_per_keyword(
                df_single_run[["reference_kw", "listener", "model_type", metric_col,
                               "human_transcript_kw"]],
                special_metric="spearman_correlation",
                col_name=metric_col,
                col_compare_against_ref_kw="human_transcript_kw",
                output_path=curr_dir)

            boxplot_microscopic_special_metric_per_keyword(
                df_single_run[["reference_kw", "listener", "model_type", metric_col,
                               "human_transcript_kw"]],
                special_metric="mutual_information",
                col_name=metric_col,
                col_compare_against_ref_kw="human_transcript_kw",
                output_path=curr_dir)

            boxplot_microscopic_special_metric_per_keyword(
                df_single_run[["reference_kw", "listener", "model_type", metric_col, kw_col]],
                special_metric="spearman_correlation",
                col_name=metric_col,
                col_compare_against_ref_kw=kw_col,
                output_path=curr_dir)

        if config.extract_logprobs:
            if config.data.test_split.dataset_type == "grid_bc":

                if config.extract_logprobs:
                    #entropy
                    curr_dir = out_dir / "entropy"
                    curr_dir.mkdir(exist_ok=False)

                    generate_plots_for_microscopic_metric(kw_col=kw_col, metric_col=entropies_kw_col, curr_dir=curr_dir)

                    # laptev_kw
                    curr_dir = out_dir / "laptev_kw"
                    curr_dir.mkdir(exist_ok=False)

                    generate_plots_for_microscopic_metric(kw_col=kw_col, metric_col=laptev_kw_col, curr_dir=curr_dir)



        # time alignments stuff
        if config.word_timestamps and config.data.test_split.dataset_type == "grid_bc":

            time_align_tad_folder = out_dir / "TAD"
            time_align_tad_folder.mkdir(exist_ok=False)

            # plot_microscopic_x_to_snr(
            #     df_single_run[["listener", "model_type", "snr", "tad_kw"]],
            #     col_name="tad_kw",
            #     col_label="time alignment difference (TAD)",
            #     y_axis_label="TAD in seconds",
            #     shifting_attribute="model_type",
            #     output_path=time_align_tad_folder)

            generate_plots_for_microscopic_metric(kw_col=kw_col, metric_col="tad_kw", curr_dir=time_align_tad_folder)

                # boxplot_microscopic_x_to_snr(
                #     df_single_run[["reference_kw", "listener", "model_type", "snr", "tad_kw", "machine_transcript_kw_from_time_align", "human_transcript_kw"]],
                #     col_name="machine_transcript_kw_from_time_align",
                #     value_label="TODO",
                #     y_axis_label="something with correlation i guess",
                #     special_metric="correlation",
                #     output_path=None)

        # average detected kw position
        idx_list = [[], [], []]
        for _, row in tqdm(df_single_run.iterrows(), total=len(df_single_run), smoothing=0):
            indexes = row["machine_transcript_kw_from_time_align_idx"]
            for i, kw_idx in enumerate([1,3,4]):
                if indexes[i] is not None:
                    idx_list[i].append(indexes[i])

        idx_list = [np.array(a) for a in idx_list]
        summary.append({f"kw at index {i}": {"mean idx of word": arr.mean(), "std": arr.std()} for i, arr in zip( [1,3,4], idx_list)})

    # explore alphas
    df = df_single_run[["laptev_alpha", "wer_human_kw", "model_type", "listener"]].copy()
    alpha_keys = df["laptev_alpha"].iloc[0].keys()

    list_df = []
    for a in alpha_keys:
        df_cp = df.copy()
        df_cp["laptev_alpha"] = df_cp["laptev_alpha"].apply(lambda x: x[a])
        df_cp["alpha"] = a
        list_df.append(df_cp)

    df_alpha_concat = pd.concat(list_df, axis=0)

    latev_alpha_dir = dir_plots / "diff_laptev_alpha"
    latev_alpha_dir.mkdir(parents=False)

    plot_corr_for_laptev_alphas(
        df_alpha_concat[["laptev_alpha", "wer_human_kw", "model_type", "listener", "alpha"]],
        col_name="laptev_alpha",
        special_metric="spearman_correlation",
        xlabel="alpha",
        model=config.model.name,
        model_type=config.model.model_type,
        shifting_attribute="alpha",
        output_path=latev_alpha_dir)

    # GROUPED
    ## create grouped df
    def wrapper(func: Callable) -> Callable:
        def inner(x) -> torch.Tensor|float:
            x = torch.Tensor(x.tolist())
            if len(x.shape) !=2:
                #macroscopic
                x = x[:, None]
            assert len(x.shape) ==2
            result: torch.Tensor = torch.stack([
                func(col[~torch.isnan(col)])
                for col in x.T
            ])
            assert result.shape == (3,) or result.shape == (1,)
            if result.shape == (1,):
                return result.item()
            return result
        return inner

    if config.runs_per_sample > 1:
        if not config.extract_logprobs and config.word_timestamps: raise ValueError("Not supported.")
        grouped_df = df_single_run.groupby("audio_path")

        def compute_stats(group: pd.DataFrame):
            return pd.Series({
                "snr": group["snr"].iloc[0],
                "reference_kw": group["reference_kw"].iloc[0],
                "human_transcript_kw": group["human_transcript_kw"].iloc[0],
                "wer_human_kw": group["wer_human_kw"].iloc[0],
                "tad_kw_var": wrapper(torch.var)(group["tad_kw"]),
                "entropy_kw_from_time_align_var": wrapper(torch.var)(group["entropy_kw_from_time_align"]),
                "mtd_var": wrapper(torch.var)(group["mtd"]),
            })

        print("Creating the grouped dataframe...", end="")
        with catch_time() as t:
            grouped_df: pd.DataFrame = grouped_df.apply(compute_stats).reset_index()

        print(f"took: {t():.2f} s.")

        ## plot stuff

        dir_runs = dir_plots / "multiple_runs"
        dir_runs.mkdir(parents=False)

        metrics = ["tad_kw_var", "entropy_kw_from_time_align_var", "mtd_var"]
        CorrelationManager.calculate_and_save_correlations(
            df=grouped_df,
            metrics=metrics,
            save_dir=dir_runs)

        for m in metrics:
            out = dir_runs / m
            out.mkdir(exist_ok=True, parents=True)
            col_label = get_label(m)

            if "kw" in m:
                box_or_barplot_microscopic_x_to_snr(
                    grouped_df,
                    col_name=m,
                    col_label=col_label,
                    output_path=out)

                boxplot_microscopic_special_metric_per_keyword(
                    grouped_df[["reference_kw", m, "human_transcript_kw"]],
                    col_name=m,
                    special_metric="spearman_correlation",
                    col_compare_against_ref_kw="human_transcript_kw",
                    multiple_runs=True,
                    output_path=out)

                boxplot_microscopic_special_metric_per_keyword(
                    grouped_df[["reference_kw", m, "human_transcript_kw"]],
                    col_name=m,
                    special_metric="mutual_information",
                    col_compare_against_ref_kw="human_transcript_kw",
                    multiple_runs=True,
                    output_path=out)
            else:
                grouped_df["model_type"] = config.model.model_type
                barplot_x_to_snr(df=grouped_df[[m, "snr", "model_type"]],
                                 col_name=m,
                                 shifting_attribute_label="whisper",
                                 shifting_attribute="model_type",
                                 output_path=out)

                # boxplot_corr_per_listener(
                #     grouped_df[[m, "wer_human_kw", "model_type", "listener"]],
                #     col_name=m,
                #     special_metric="spearman_correlation",
                #     model=config.model.name,
                #     model_type=config.model.model_type,
                #     output_path=out)
                #
                # boxplot_corr_per_listener(
                #     grouped_df[[m, "wer_human_kw", "model_type", "listener"]],
                #     col_name=m,
                #     special_metric="mutual_information",
                #     model=config.model.name,
                #     model_type=config.model.model_type,
                #     output_path=out)

        build_predictors(
            df=grouped_df,
            metrics_list=[[k] for k in metrics],
            output_path=dir_runs)

        with open(file_name_df_creation_summary, "w", encoding="utf-8") as file:
            json.dump(tmp, file, indent=4)

def evaluate_individual_avsec_run(config: InferenceConfig,
                            df_single_run: pd.DataFrame,
                            restrict_vocab: bool) -> None:
    results_dir = get_results_dir(config.output_path) / (
        "results_restrict_vocab" if restrict_vocab else "results_full_vocab")

    file_name_summary = results_dir / "summary.json"
    file_name_df_creation_summary = results_dir / "df_creation_summary.json"

    if file_name_df_creation_summary.exists():
        with open(file_name_df_creation_summary, "r", encoding="utf-8") as file:
            tmp = json.load(file)
    else:
        tmp = {}

    if results_dir.exists():
        shutil.rmtree(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    if tmp:
        with open(file_name_df_creation_summary, "w", encoding="utf-8") as file:
            json.dump(tmp, file, indent=4)

    # check for missing rows
    d = get_dataset(config.data.test_split)

    expected_df_len = len(d) * config.runs_per_sample
    if expected_df_len != len(df_single_run):
        print(f"Dataframe is missing rows! Expected {expected_df_len}, got {len(df_single_run)}.")
    del d
    dataset_type = config.data.test_split.dataset_type
    if dataset_type != avesc2_enhanced:
        summary = get_summary(df=df_single_run, dataset_type=config.data.test_split.dataset_type)

    metrics = ["avg_logprob", "wer_machine", "wer_machine_kw", "machine_transcripts_len"]

    corr_summary = None
    corr_metrics_columns = ["wer_machine", "macroscopic_entropy", "mtd", "laptev"]

    CorrelationManager.calculate_and_save_correlations(
        df=df_single_run,
        metrics=corr_metrics_columns,
        save_dir=results_dir)

    dir_plots = results_dir / "plots"
    if dir_plots.exists():
        shutil.rmtree(dir_plots)
    dir_plots.mkdir(parents=False, exist_ok=False)


    plot_x_to_snr(df=df_single_run[["machine_transcript", "snr", "model_type"]],
                  plotting_attribute="empty transcripts",
                  shifting_attribute_label="whisper",
                  shifting_attribute="model_type",
                  output_path=dir_plots)

    plot_wer_to_snr(df=df_single_run[
        ["snr", "reference", "model_type", "wer_machine", "wer_human_kw"]],
                    ref_col="reference_kw",
                    trans_col="machine_transcript_kw",
                    shifting_attribute="model_type",
                    output_path=dir_plots,
                    avsec_col="wer_machine")

    plot_wer_to_snr(
        df=df_single_run[["snr", "model_type", "wer_machine_kw", "wer_human_kw"]],
        ref_col="reference_kw",
        trans_col="machine_transcript_kw",
        shifting_attribute="model_type",
        output_path=dir_plots,
        avsec_col="wer_machine_kw")

    #########################
    #  macroscopic metrics  #
    #########################

    #here calc macro

    df_groupy_by_snr = df_single_run.groupby("snr")
    # ["macroscopic_entropy", "mtd", "laptev"]
    def compute_stats(group: pd.DataFrame):
        return pd.Series({
            m: {"mean": group[m].mean(), "std": group[m].std()} for m in corr_metrics_columns
        })

    # calculate macroscopic metrics by grouping
    with catch_time() as t:
        df_groupy_by_snr: pd.DataFrame = df_groupy_by_snr.apply(compute_stats).reset_index()

    snr = df_groupy_by_snr["snr"]
    for m in corr_metrics_columns:
        mean = df_groupy_by_snr[m].apply(lambda x: x["mean"])
        std = df_groupy_by_snr[m].apply(lambda x: x["std"])

        AvsecPlotter.plot_macroscopoic(
            snr=snr,
            mean=mean,
            std=std,
            metric_name=m,
        output_dir=dir_plots)

                #########################
                #  microscopic metrics  #
                #########################

    # keyword_columns = ["machine_transcript_kw_est", "machine_transcript_kw_from_time_align"]
    # output_dirs = [dir_plots / "est_kw", dir_plots / "kw_from_time_align"]
    #
    # for kw_col, out_dir in zip(keyword_columns, output_dirs):
    #     if kw_col == "machine_transcript_kw_from_time_align" and not config.word_timestamps:
    #         continue
    #
    #     out_dir.mkdir(parents=False, exist_ok=False)
    #     kw_col: Literal["machine_transcript_kw_est", "machine_transcript_kw_from_time_align"]
    #
    #     entropies_kw_col = "entropy_kw_est" if kw_col == "machine_transcript_kw_est" else "entropy_kw_from_time_align"
    #
    #     plot_wer_to_snr(
    #         df=df_single_run[["human_transcript_kw", kw_col, "snr", "reference_kw", "model_type"]],
    #         ref_col="reference_kw",
    #         trans_col=kw_col,
    #         shifting_attribute="model_type",
    #         output_path=out_dir)
    #
    #     def generate_plots_for_microscopic_metric(kw_col, metric_col, curr_dir):
    #
    #         box_or_barplot_microscopic_x_to_snr(
    #             df_single_run[["reference_kw", "model_type", "snr", metric_col]],
    #             col_name=metric_col,
    #             col_label="entropy",
    #             output_path=curr_dir,
    #             box_or_bar="bar")
    #
    #         boxplot_microscopic_special_metric_per_keyword(
    #             df_single_run[["reference_kw", "listener", "model_type", metric_col,
    #                            "human_transcript_kw"]],
    #             special_metric="spearman_correlation",
    #             col_name=metric_col,
    #             col_compare_against_ref_kw="human_transcript_kw",
    #             output_path=curr_dir)
    #
    #         boxplot_microscopic_special_metric_per_keyword(
    #             df_single_run[["reference_kw", "listener", "model_type", metric_col,
    #                            "human_transcript_kw"]],
    #             special_metric="mutual_information",
    #             col_name=metric_col,
    #             col_compare_against_ref_kw="human_transcript_kw",
    #             output_path=curr_dir)
    #
    #         boxplot_microscopic_special_metric_per_keyword(
    #             df_single_run[["reference_kw", "listener", "model_type", metric_col, kw_col]],
    #             special_metric="spearman_correlation",
    #             col_name=metric_col,
    #             col_compare_against_ref_kw=kw_col,
    #             output_path=curr_dir)
    #
    #     if config.extract_logprobs:
    #         if config.data.test_split.dataset_type == "grid_bc":
    #
    #             if config.extract_logprobs:
    #                 # entropy
    #                 curr_dir = out_dir / "entropy"
    #                 curr_dir.mkdir(exist_ok=False)
    #
    #                 generate_plots_for_microscopic_metric(kw_col=kw_col, metric_col=entropies_kw_col,
    #                                                       curr_dir=curr_dir)
    #
    #     # time alignments stuff
    #     if config.word_timestamps and config.data.test_split.dataset_type == "grid_bc":
    #         time_align_tad_folder = out_dir / "TAD"
    #         time_align_tad_folder.mkdir(exist_ok=False)
    #
    #         # plot_microscopic_x_to_snr(
    #         #     df_single_run[["listener", "model_type", "snr", "tad_kw"]],
    #         #     col_name="tad_kw",
    #         #     col_label="time alignment difference (TAD)",
    #         #     y_axis_label="TAD in seconds",
    #         #     shifting_attribute="model_type",
    #         #     output_path=time_align_tad_folder)
    #
    #         generate_plots_for_microscopic_metric(kw_col=kw_col, metric_col="tad_kw",
    #                                               curr_dir=time_align_tad_folder)
    #
    #         # boxplot_microscopic_x_to_snr(
    #         #     df_single_run[["reference_kw", "listener", "model_type", "snr", "tad_kw", "machine_transcript_kw_from_time_align", "human_transcript_kw"]],
    #         #     col_name="machine_transcript_kw_from_time_align",
    #         #     value_label="TODO",
    #         #     y_axis_label="something with correlation i guess",
    #         #     special_metric="correlation",
    #         #     output_path=None)
    #
    #     # average detected kw position
    #     idx_list = [[], [], []]
    #     for _, row in tqdm(df_single_run.iterrows(), total=len(df_single_run), smoothing=0):
    #         indexes = row["machine_transcript_kw_from_time_align_idx"]
    #         for i, kw_idx in enumerate([1, 3, 4]):
    #             if indexes[i] is not None:
    #                 idx_list[i].append(indexes[i])
    #
    #     idx_list = [np.array(a) for a in idx_list]
    #     summary.append({f"kw at index {i}": {"mean idx of word": arr.mean(), "std": arr.std()} for i, arr in
    #                     zip([1, 3, 4], idx_list)})
    #
    # # explore alphas
    # df = df_single_run[["laptev_alpha", "wer_human_kw", "model_type", "listener"]].copy()
    # alpha_keys = df["laptev_alpha"].iloc[0].keys()
    #
    # list_df = []
    # for a in alpha_keys:
    #     df_cp = df.copy()
    #     df_cp["laptev_alpha"] = df_cp["laptev_alpha"].apply(lambda x: x[a])
    #     df_cp["alpha"] = a
    #     list_df.append(df_cp)
    #
    # df_alpha_concat = pd.concat(list_df, axis=0)
    #
    # latev_alpha_dir = dir_plots / "diff_laptev_alpha"
    # latev_alpha_dir.mkdir(parents=False)
    #
    # plot_corr_for_laptev_alphas(
    #     df_alpha_concat[["laptev_alpha", "wer_human_kw", "model_type", "listener", "alpha"]],
    #     col_name="laptev_alpha",
    #     special_metric="spearman_correlation",
    #     xlabel="alpha",
    #     model=config.model.name,
    #     model_type=config.model.model_type,
    #     shifting_attribute="alpha",
    #     output_path=latev_alpha_dir)
    #
    # GROUPED
    ## create grouped df
    def wrapper(func: Callable) -> Callable:
        def inner(x) -> torch.Tensor | float:
            x = torch.Tensor(x.tolist())
            if len(x.shape) != 2:
                # macroscopic
                x = x[:, None]
            assert len(x.shape) == 2
            result: torch.Tensor = torch.stack([
                func(col[~torch.isnan(col)])
                for col in x.T
            ])
            assert result.shape == (3,) or result.shape == (1,)
            if result.shape == (1,):
                return result.item()
            return result

        return inner

    if config.runs_per_sample > 1:
        if not config.extract_logprobs and config.word_timestamps: raise ValueError("Not supported.")
        grouped_df = df_single_run.groupby("internal_sample_id")

        def compute_stats(group: pd.DataFrame):

            return pd.Series({
                "snr": group["snr"].iloc[0],
                "target_word": group["target_word"].iloc[0],
                "human_transcript_kw": group["human_transcript_kw"].iloc[0],
                "wer_human_kw": group["wer_human_kw"].iloc[0],
                "entropy_kw_est_var": wrapper(torch.var)(group["entropy_kw_est"]),
                "mtd_var": wrapper(torch.var)(group["mtd"]),
            })

        print("Creating the grouped dataframe...", end="")
        with catch_time() as t:
            grouped_df: pd.DataFrame = grouped_df.apply(compute_stats).reset_index()

        print(f"took: {t():.2f} s.")

        ## plot stuff

        dir_runs = dir_plots / "multiple_runs"
        dir_runs.mkdir(parents=False)

        metrics = ["entropy_kw_est_var", "mtd_var"]
        CorrelationManager.calculate_and_save_correlations(
            df=grouped_df,
            metrics=metrics,
            save_dir=dir_runs)

        # for m in metrics:
        #     out = dir_runs / m
        #     out.mkdir(exist_ok=True, parents=True)
        #     col_label = get_label(m)
        #
        #     if "kw" in m:
        #         box_or_barplot_microscopic_x_to_snr(
        #             grouped_df,
        #             col_name=m,
        #             col_label=col_label,
        #             output_path=out)
        #
        #         boxplot_microscopic_special_metric_per_keyword(
        #             grouped_df[["reference_kw", m, "human_transcript_kw"]],
        #             col_name=m,
        #             special_metric="spearman_correlation",
        #             col_compare_against_ref_kw="human_transcript_kw",
        #             multiple_runs=True,
        #             output_path=out)
        #
        #         boxplot_microscopic_special_metric_per_keyword(
        #             grouped_df[["reference_kw", m, "human_transcript_kw"]],
        #             col_name=m,
        #             special_metric="mutual_information",
        #             col_compare_against_ref_kw="human_transcript_kw",
        #             multiple_runs=True,
        #             output_path=out)
        #     else:
        #         grouped_df["model_type"] = config.model.model_type
        #         barplot_x_to_snr(df=grouped_df[[m, "snr", "model_type"]],
        #                          col_name=m,
        #                          shifting_attribute_label="whisper",
        #                          shifting_attribute="model_type",
        #                          output_path=out)

                # boxplot_corr_per_listener(
                #     grouped_df[[m, "wer_human_kw", "model_type", "listener"]],
                #     col_name=m,
                #     special_metric="spearman_correlation",
                #     model=config.model.name,
                #     model_type=config.model.model_type,
                #     output_path=out)
                #
                # boxplot_corr_per_listener(
                #     grouped_df[[m, "wer_human_kw", "model_type", "listener"]],
                #     col_name=m,
                #     special_metric="mutual_information",
                #     model=config.model.name,
                #     model_type=config.model.model_type,
                #     output_path=out)

        build_predictors(
            df=grouped_df,
            metrics_list=[[k] for k in metrics],
            output_path=dir_runs,
            is_avsec=True)

    # # dumping of summary should be the last action to symbolize that all went well on a short look
    # with open(file_name_summary, 'w') as f:
    #     json.dump({"summary:": summary, "correlation:": corr_summary if corr_summary else None}, f, indent=4)


def evaluate_forced_alignment_run(
        config: InferenceConfig,
        df_forced_alignment_run: pd.DataFrame,
        restrict_vocab: bool,
        output_path: Path,) -> None:
    vocab_dir = "results_restrict_vocab" if restrict_vocab else "results_full_vocab"
    df_dir = output_path / vocab_dir
    df_dir.mkdir(parents=True, exist_ok=True)
    is_avsec = config.data.test_split.dataset_type == avesc2_enhanced
    print("Getting the grouped dataframe...", end="")
    with catch_time() as t:
        grouped_df: pd.DataFrame = get_grouped_forced_align_df(df_forced_alignment_run, df_dir, is_avsec)

    print(f"took: {t():.2f} s.")

    if not is_avsec:
        num_change_words = sum(grouped_df["changes_in_words"]) / len(df_forced_alignment_run)
        print(f"{num_change_words = }")

    dir_disp_plots = get_results_dir(output_path) / vocab_dir / "plots" / "dispersion"
    dir_disp_plots.mkdir(exist_ok=True, parents=True)

    CorrelationManager.calculate_and_save_correlations(df=grouped_df,metrics=["dispersion_kw"], save_dir=dir_disp_plots)

    if not is_avsec:
        box_or_barplot_microscopic_x_to_snr(
            df=grouped_df,
            col_name="dispersion_kw",
            col_label="dispersion",
            box_or_bar="bar",
            output_path=dir_disp_plots)

        boxplot_microscopic_special_metric_per_keyword(
            df=grouped_df,
            col_name="dispersion_kw",
            col_compare_against_ref_kw="human_transcript_kw",
            special_metric="spearman_correlation",
            output_path=dir_disp_plots)

        build_predictors(df=grouped_df, metrics_list=[["dispersion_kw"]], output_path=dir_disp_plots)

    else:
        plot_x_to_snr(
            df=grouped_df,
            plotting_attribute="dispersion_kw",
            # col_label="dispersion",
            # box_or_bar="bar",
            output_path=dir_disp_plots)

        build_predictors(df=grouped_df, metrics_list=[["dispersion_kw"]], output_path=dir_disp_plots,
                         is_avsec=config.data.test_split.dataset_type == avesc2_enhanced)

def calculate_changing_words(group: pd.DataFrame) -> int:
    keyword_idx = set(group["forced_alignment_options"].apply(lambda x: consider_old_value(x)["focus"]["position"] if x is not None else False))
    keyword_idx.remove(False)

    original_transcript: str = group[group["forced_alignment_options"].apply(lambda x: x is None)]["machine_transcript"].iloc[0]
    original_transcript: list[str] = original_transcript.split()
    group = group[group["forced_alignment_options"].apply(lambda x: x is not None)]

    differences = 0

    for i in keyword_idx:
        or_trans = original_transcript.copy()
        or_trans.pop(i)
        df_kw = group[group["forced_alignment_options"].apply(lambda x: consider_old_value(x)["focus"]["position"]==i)]
        transcripts = df_kw["machine_transcript"]
        for t in transcripts:
            t: list[str] = t.split()

            if len(original_transcript)!=len(t):
                differences += 1
                continue
            t.pop(i)

            if or_trans!=t:
                differences +=1
    return differences

def get_summary(df: pd.DataFrame,
                dataset_type: str) -> list[dict]:
    """
    Args:
        df: pd.DataFrame
        dataset_type: str

    Returns:
        summary: list[dict], a summary of some df columns
    """

    summary = []
    df["machine_transcripts_len"] = df["machine_transcript"].map(lambda x: len(x.split()))
    metric_names = ["Logprob (per sequence)", "WER (machine)", "WER (machine, kw only)", "transcript length"]
    metrics_col = ["avg_logprob", "wer_machine", "wer_machine_kw", "machine_transcripts_len"]

    for n, m in zip(metric_names, metrics_col):
        values = df[m]
        summary.append({
            "metric_name": n,
            "mean": np.mean(values),
            "median": np.median(values),
            "std": np.std(values),
            "n": len(values)
        })
    return summary


class KeywordGetter:

    @staticmethod
    def get_kw_by_index(
            reference: list[str],
            words: list[str],
            return_idx=False) -> list[str|None]|list[int|None]:
        assert isinstance(reference, list)
        assert isinstance(words, list)
        assert len(reference) == 6

        keywords_index = [1, 3, 4]

        indexes: list[int|None] = []
        for i in keywords_index:
            if reference[i] in words: #check if correct word is on wrong position
                indexes.append(words.index(reference[i]))
            else:
                if len(words)-1>= i:
                    indexes.append(i)
                else:
                    indexes.append(None)

        if return_idx:
            return indexes
        else:
            return [None if i is None else words[i] for i in indexes]

    @staticmethod
    def get_kw_using_needle_man_wunsch_alignments(
            reference: list[str],
            transcript: list[str],
            return_idx=False) -> list[str] | list[int]:
        """
        Use alignment to return only the words at the keywords of string at the keyword indices. Input should be normalized and already split.
        """
        ref_keywords_index = [1, 3, 4]
        assert isinstance(reference, list), "reference must be a list!"
        assert isinstance(transcript, list), "string must be a list!"

        assert len(reference) == 6 # grid samples are 6-words-long
        ref_align, trans_align = _needlemann_wunsch(reference=reference, transcript=transcript)
        ref_aligned_indices = [ref_align.index(reference[i]) for i in ref_keywords_index]

        trans_keywords = [trans_align[i] for i in ref_aligned_indices]
        assert len(trans_keywords) <= 3
        if return_idx:
            trans_keywords_indices = find_ordered_indices(transcript, trans_keywords)
            if l:=trans_keywords_indices[len(trans_keywords_indices)-1]:
                assert l < len(transcript)# last index cannot be greater than length of original string
            return trans_keywords_indices

        return trans_keywords

    @staticmethod
    def get_kw_by_identity(
            reference_kw: list[str],
            transcript: list[str],
            return_idx=False) -> list[str|None]|list[int|None]:
        """
        Only return idx of correct keywords.
        """
        r = []
        for kw in reference_kw:
            if kw in transcript:
                r.append(transcript.index(kw) if return_idx else kw)
            else:
                r.append(None)

        rest = len(reference_kw) - len(r)
        r.extend([None for _ in range(rest)])
        return r

    @staticmethod
    def get_kw_using_mixed_approaches(
        reference_kw: list[str],
        transcript: list[str],
        return_idx=False) -> list[str]|list[int|None]:

        re = lambda x: transcript.index(x) if return_idx else x

        keywords_or_indices = []
        for kw, expected_kw_position, other_options in zip(reference_kw, [1,3,4], grid_kw_vocab.values()):
            if kw in transcript:
                keywords_or_indices.append(re(kw))
            else:
                added = False
                #check if kw_varient at expected position
                if len(transcript)>=expected_kw_position+1 and (word:=transcript[expected_kw_position]) in other_options:
                    keywords_or_indices.append(re(word))
                    continue

                # search kw option in whole transcript
                for word in transcript:
                    if word in other_options:
                        keywords_or_indices.append(re(word))
                        added = True
                        break
                if added:
                    continue
                else:
                    kw_phonemized = phonemize([kw])[0]
                    phonetic_transcript = phonemize(transcript)
                    distance = [dist.feature_edit_distance(source=kw_phonemized, target=o) for o in phonetic_transcript]

                    idx = distance.index(min(distance))
                    keywords_or_indices.append(idx if return_idx else transcript[idx])

        if return_idx:
            rest = len(reference_kw) - len(keywords_or_indices)
            keywords_or_indices.extend([None for _ in range(rest)])
        return keywords_or_indices

    @staticmethod
    def get_kw_using_phonetic_similarity(
        reference_kw: list[str],
        transcript: list[str],
        return_idx=False) -> list[str]|list[int|None]:
        error_threshold = float("inf")

        r = []
        for kw in reference_kw:
            if kw in transcript:
                r.append(transcript.index(kw) if return_idx else kw)
            else:
                kw_phonemized = phonemize([kw])[0]
                phonetic_transcript = phonemize(transcript)
                distance = [dist.feature_edit_distance(source=kw_phonemized, target=o) for o in phonetic_transcript]

                if min(distance) <= error_threshold:
                    idx = distance.index(min(distance))
                    r.append(idx if return_idx else transcript[idx])
                else:
                    raise RuntimeError("Should never reach here if error_threshold == inf")
                    r.append(None)

        if return_idx:
            rest = len(reference_kw) - len(r)
            r.extend([None for _ in range(rest)])
        return r

    @staticmethod
    def get_kw_by_accepting_other_options_from_vocab(
            reference_kw: list[str],
            transcript: list[str],
            return_idx=False) -> list[str] | list[int | None]:
        r = []
        for kw, other_options in zip(reference_kw, grid_kw_vocab.values()):
            if kw in transcript:
                r.append(transcript.index(kw) if return_idx else kw)
            else:
                added = False
                for o in other_options:
                    if o in transcript:
                        r.append(transcript.index(o) if return_idx else o)
                        added = True
                        break
                if added:
                    continue
                else:
                    r.append(None)

        if return_idx:
            rest = len(reference_kw) - len(r)
            r.extend([None for _ in range(rest)])
        return r

    @staticmethod
    def get_kw_idx_through_time_alignments(reference_alignments: list[dict],
                                           transcript_alignments: list[dict],
                                           apply_offset: bool,
                                           ) -> list[int|None]:

        offset = reference_alignments[0]["start"] if apply_offset else 0
        assert len(reference_alignments) == 6

        kw_word_idx_list: list[int|None] = []
        for i in grid_kw_indexes:
            window_start = reference_alignments[i]["start"]
            window_end = reference_alignments[i]["end"]

            durations = []

            for word in transcript_alignments:
                s, e = float(word["start"])+offset, float(word["end"])+offset
                duration_in_window = max(0, min(window_end, e) - max(window_start, s))
                durations.append(duration_in_window)

            longest_word_in_window_idx = durations.index(max(durations)) if len(durations) > 0 else None
            kw_word_idx_list.append(longest_word_in_window_idx)
        assert len(kw_word_idx_list) == 3

        return kw_word_idx_list


class DataGetter:
    needs_timestamp_offset: bool

    @abstractmethod
    def avr_logprob(self) -> float:
        pass
    @abstractmethod
    def token_sequence(self) -> list[str]:
        pass

    @abstractmethod
    def word_timestamps(self) -> list:
        pass

    @abstractmethod
    def get_idx_of_regular_tokens(self, tokens: list[str]) -> list[bool]:
        pass

    @abstractmethod
    def get_words(self, tokens, transcript_alignments: list[dict]) -> list[str]:
        pass

    @abstractmethod
    def get_word_token_idx(self, tokens: list[str], transcript_alignments: list[dict]) -> list[list[int]]:
        pass

class DataGetterWhisper(DataGetter):
    needs_timestamp_offset = True

    def avr_logprob(self, json_file: dict):
        return np.mean([float(segment["avg_logprob"]) for segment in json_file["prediction_result"]["segments"]])

    def token_sequence(self, json_file: dict) -> list[str]:
        return json_file["prediction_result"]["decoded_tokens_with_timestamps"]

    def word_timestamps(self, json_file: dict) -> list:
        words = []
        for s in json_file["prediction_result"]["segments"]:
            words.extend(s["words"])
        for w in words:
            w.pop("probability")  # dont need that currently
        #words[0]: {'word': ' Set', 'start': 0.0, 'end': 0.26, 'tokens': [8928]}
        return words

    def get_idx_of_regular_tokens(self, tokens: list[str]) -> list[bool]:
        return ["<|" not in t and "|>" not in t for t in tokens]

    def get_words(self, tokens, transcript_alignments: list[dict]) -> list[str]:
        return tokens

    def get_word_token_idx(self, tokens: list[str], transcript_alignments: list[dict]) -> list[list[int]]:
        return [[i] for i in range(len(tokens))]

class DataGetterParakeet(DataGetter):
    needs_timestamp_offset = False

    def avr_logprob(self, json_file: dict):
        return json_file["prediction_result"]["score"]

    def token_sequence(self, json_file: dict) -> list[str]:
        return json_file["prediction_result"]["y_sequence_text"]

    def word_timestamps(self, json_file: dict) -> list:
        words = json_file["prediction_result"]["timestamp"]["word"]
        return words

    def get_idx_of_regular_tokens(self, tokens: list[str]) -> list[bool]:
        return [t!="BLANK" for t in tokens]

    def get_words(self, tokens, transcript_alignments: list[dict]) -> list[str]:
        return [o["word"] for o in transcript_alignments]

    def get_word_token_idx(self, tokens: list[str], transcript_alignments: list[dict]) -> list[list[int]]:
        tokens_list: list[list[int]] = []
        i = 0
        for word in transcript_alignments:

            tokens = len(word["tokens"])
            tokens_list.append(list(range(0+i,tokens+i)))
            i+=tokens

        return tokens_list

avesc2_enhanced = "avsec2_enhanced"

class MetricWrapper:
    @classmethod
    def calculate_dispersion_grid(cls, rows_single_audio: pd.DataFrame):
        rows_single_audio["avg_logprob"] = np.exp(rows_single_audio["avg_logprob"])
        dispersion_values: list[float] = []

        for kw_label in grid_kw_labels:
            possible_keywords: list[str] = grid_kw_vocab[kw_label]

            # take the original transcription without alignment and all other of the keyword position
            rows_single_keyword_position = rows_single_audio[
                rows_single_audio["forced_alignment_options"].apply(
                    lambda x: consider_old_value(x)["focus"]["token_or_id"].strip() in possible_keywords if isinstance(x, dict) else True
                )]

            if len(rows_single_keyword_position) == 1:
                #if only the original transcript can be found for this keyword, because there wasnt a keyword found during forced alignment
                dispersion_values.append(torch.nan)
                continue

            assert len(rows_single_keyword_position) == len(possible_keywords) or len(
                rows_single_keyword_position) == len(possible_keywords) + 1

            # filter out original transcript
            if len(rows_single_keyword_position) == len(possible_keywords) + 1:
                rows_single_keyword_position = rows_single_keyword_position[
                rows_single_keyword_position["forced_alignment_options"].apply(
                    lambda x: True if isinstance(x, dict) else False
                )]

            assert len(rows_single_keyword_position) == len(possible_keywords)

            probs: list[float] = sorted(rows_single_keyword_position["avg_logprob"],
                                        reverse=True)  # exp applied earlier

            dispersion_values.append(cls.dispersion(probs))

        return dispersion_values

    @classmethod
    def calculate_dispersion_avsec(cls, rows_single_audio: pd.DataFrame):
        if len(rows_single_audio) == 1:
            # empty transcript
            return torch.nan

        rows_single_audio["avg_logprob"] = np.exp(rows_single_audio["avg_logprob"])
        dispersion_value: float

        possible_keywords: set[str] = set([rows_single_audio.iloc[0]["target_word"], *(rows_single_audio.iloc[0]["alternatives"][:-1])])

        assert len(rows_single_audio) == len(possible_keywords) or len(rows_single_audio) == (len(possible_keywords) + 1)


        # filter out transcript not fitting into the forced alignment scheme
        if len(rows_single_audio) == len(possible_keywords) + 1:
            rows_single_audio = rows_single_audio[
                rows_single_audio["forced_alignment_options"].apply(
                    lambda x: True if isinstance(x, dict) else False
                )]

        assert len(rows_single_audio) == len(possible_keywords)

        probs: list[float] = sorted(rows_single_audio["avg_logprob"],
                                    reverse=True)  # exp applied earlier

        dispersion_value: float = cls.dispersion(probs)

        return dispersion_value

    @staticmethod
    def dispersion(probs: list[float]) -> float:
        """
        Args:
            probs: list[float], descendingly ordered list of probabilities for a specific keyword position

        Returns:
            the dispersion for that keyword position


        from:
        Karbasi M, Zeiler S, Kolossa D. Microscopic and Blind Prediction of Speech Intelligibility: Theory and Practice.
        IEEE/ACM Trans Audio Speech Lang Process. 2022;30:2141-2155.
        doi: 10.1109/taslp.2022.3184888. Epub 2022 Jun 30. PMID: 37007458; PMCID: PMC10065470.
        """
        # probs = probs[:4]
        for i in range(len(probs)):
            if probs[i] == 0:
                probs[i] = 0.0000000000000000001
        N = 4
        sums = 0
        for k in range(N):
            for l in range(k + 1, N):
                if probs[k] == 0 or probs[l] == 0:
                    pass
                sums += np.log(probs[k] / probs[l])
        return (2 / (N * (N - 1))) * sums

    @staticmethod
    def calculate_mtd(t: torch.Tensor):
        # assumes t has its features in the horizontal
        # assumes delte_t = 1
        assert t.shape[0] < 1000
        return torch.linalg.vector_norm(t[:-1] - t[1:], dim=-1).mean().item()

    @classmethod
    def calculate_mtd_with_stride(cls, decoded_tokens_with_blanks, posteriors, delta_t=1, skip_blanks = True):
        assert len(decoded_tokens_with_blanks) == posteriors.shape[0]
        c = delta_t
        indexes = []
        for i, t in enumerate(decoded_tokens_with_blanks):
            if c >= delta_t and (t != "BLANK" if skip_blanks else True):
                c = 1
                indexes.append(i)
            else:
                c += 1
        posteriors_with_stride = posteriors[torch.tensor(indexes)]

        return cls.calculate_mtd(posteriors_with_stride)



    @staticmethod
    def calculate_tad(reference_alignments: list[dict],
                      transcript_alignments: list[dict],
                      machine_transcript_kw_idx: list[int | None],
                      add_offset: bool,) -> list[float]:
        """
        Calculate the TAD (time alignment difference as in: Karbasi, Mahdie; Kolossa, Dorothea (2017): ASR-based
        Measures for Microscopic Speech Intelligibility Prediction).
        Note 2) the formula of TAD contains a divisor, the "word length in frames". It is not absolutely clear from the paper,
        if it's referring to the reference or the transcript.
        Returns:
            list[float|np.nan]: TAD per keyword
        """
        assert len(reference_alignments) == 6

        offset = reference_alignments[0]["start"] if add_offset else 0

        tad_per_kw: list[float | np.nan] = []

        for ref_kw_idx, trans_idx in zip(grid_kw_indexes, machine_transcript_kw_idx):
            if trans_idx is None:
                tad_per_kw.append(np.nan)
                continue
            ref_start = reference_alignments[ref_kw_idx]["start"]  # all in s
            ref_end = reference_alignments[ref_kw_idx]["end"]
            trans_start = (transcript_alignments[trans_idx]["start"] + offset)
            trans_end = (transcript_alignments[trans_idx]["end"] + offset)

            length_of_transcript_in_tokens = len(transcript_alignments[trans_idx]["tokens"])
            # original formula states frame length, but that's an DNN/HMM based model. Should mostly be 1 with grid/bc

            tad = (abs(trans_start - ref_start) + abs(trans_end - ref_end))/length_of_transcript_in_tokens
            tad_per_kw.append(tad)

        return tad_per_kw

    @staticmethod
    def laptev_ginsbrug_confidence(posteriors: torch.Tensor, alpha: float):
        result = [LaptevGinsburgConfidence.exponentially_normalized_entropy_based_confidence(p, alpha=alpha) for p in posteriors]
        result = torch.hstack(result)
        return result

class LaptevGinsburgConfidence:

    @classmethod
    def exponentially_normalized_entropy_based_confidence(cls, p: torch.Tensor, alpha: float) -> torch.Tensor:
        l = len(p)
        tmp = torch.full((l,), 1 / l)
        max_possible_value = cls.tsallis_entropy(tmp, alpha)

        entropy = cls.tsallis_entropy(p, alpha=alpha)

        dividend = torch.exp(-entropy) - torch.exp(-max_possible_value)
        divisor = 1 - torch.exp(-max_possible_value)
        result = dividend / divisor
        try:
            assert result>=0
        except AssertionError:
            assert torch.allclose(torch.Tensor([torch.exp(-entropy)]), torch.tensor([torch.exp(-max_possible_value)]))
        return result


    @staticmethod
    def tsallis_entropy(p: torch.Tensor, alpha: float) -> torch.Tensor:
        assert len(p.shape) == 1
        k = 1 #scale parameter
        result = (k/(alpha-1)) * (1 - p.pow(alpha).sum())
        try:
            assert result >= 0
        except AssertionError:
            assert torch.isclose((1 - p.pow(alpha).sum()).long(), torch.tensor([0]).long().to(p.device))
        return result


def get_data(
    model_name: str,
    output_path: Path,
    dataset_type: str,
    extract_logprobs: bool,
    word_timestamps: bool,
    restrict_vocab: bool,
    device: torch.device) -> pd.DataFrame:
    df_dir = output_path / ("results_restrict_vocab" if restrict_vocab else "results_full_vocab")
    df_dir.mkdir(parents=False, exist_ok=True)

    results_dir = get_results_dir(output_path) / ("results_restrict_vocab" if restrict_vocab else "results_full_vocab")
    results_dir.mkdir(parents=True, exist_ok=True)

    file_name_df = df_dir / "df.pkl"
    file_name_df_grouped = df_dir / "df_grouped.pkl"
    file_name_summary = results_dir / "summary.json"
    file_name_df_creation_summary = results_dir / "df_creation_summary.json"

    if file_name_df.exists():
        print("Load df from disk...")
        df: pd.DataFrame = pd.read_pickle(file_name_df)
        if dataset_type == "grid_bc":
            df = even_out_snrs(df)
        return df
    else:
        if file_name_summary.exists():
            os.remove(file_name_summary)
        if file_name_df_grouped.exists():
            os.remove(file_name_df_grouped)

    dg = DataGetterWhisper() if model_name == "whisper" else DataGetterParakeet()


    def read_data() -> pd.DataFrame:

        logger.info("Read files...")
        data_path = output_path / "data"

        avg_logprobs = []
        references = []
        machine_transcripts = []
        decoded_tokens_with_timestamps = []
        human_transcripts_kw = []
        snr = []
        listener = []
        audio_paths = []
        logprobs_paths = []
        json_path = []
        references_alignments = []
        transcript_alignments = []
        forced_alignment_options = []

        temperature = []
        alternatives = []
        target_word = []
        internal_sample_id = []

        # read files
        for counter, file in enumerate(tqdm(data_path.iterdir(), total=len(list(data_path.iterdir())), smoothing=0)):
            if counter == 500:
                pass

            with open(file) as f:
                json_file: dict = json.load(f)

                json_path.append(str(file.relative_to(Path.cwd())))

                if json_file["prediction_result"]["text"] == "" : #nothing recognized!
                    avg_logprobs.append(torch.nan)
                    machine_transcripts.append("")
                    if extract_logprobs:
                        decoded_tokens_with_timestamps.append([])
                    if word_timestamps:
                        transcript_alignments.append([])
                else:
                    avg_logprobs.append(dg.avr_logprob(json_file))

                    machine_transcripts.append(json_file["prediction_result"]["text"])
                    if extract_logprobs:
                        decoded_tokens_with_timestamps.append(dg.token_sequence(json_file))
                    if word_timestamps:
                        transcript_alignments.append(dg.word_timestamps(json_file))

                references.append(json_file[ds_organizer(dataset_type, "reference_field")])

                if dataset_type in ["grid", "grid_bc"]:
                    references_alignments.append([{"start": a[0], "end": a[1], "word": a[2]} for a in json_file["alignment"]])

                if dataset_type in ["grid", "grid_bc", avesc2_enhanced]: audio_paths.append(json_file["audio_path"])

                if dataset_type in ["grid_bc", avesc2_enhanced]:
                    snr.append(float(json_file["snr_db"]))

                if dataset_type == avesc2_enhanced:
                    alternatives.append(normalize(json_file["alt"]))
                    target_word.append(json_file["target_word"])
                    human_transcripts_kw.append(json_file["response"])
                    internal_sample_id.append(json_file["internal_sample_id"])

                if dataset_type == "grid_bc":
                    human_transcripts_kw.append(json_file["human_recognized_words"])
                    listener.append(json_file["listener"])


                if extract_logprobs:
                    logprobs_paths.append(json_file["prediction_result"]["logprobs_path"])
                if "varrying_transcription_options" in json_file:
                    varrying_opt = json_file["varrying_transcription_options"]
                    if "temperature" in varrying_opt:
                        temperature.append(varrying_opt["temperature"])
                    if "forced_alignment_options" in varrying_opt:
                        forced_alignment_options.append(varrying_opt["forced_alignment_options"])

        if dataset_type == "libri":
            wer = wer_needleman_wunsch(normalize(references), normalize(machine_transcripts))
            print(f"librispeech wer: {round(wer*100, 2)}%", )
            print("Exit program...")
            exit()

        #post-processing
        if dataset_type in ["grid", "grid_bc"]:
            references_kw: list[list[str]] = [
                [o.split()[i] for i in grid_kw_indexes] for o in references
            ]
        machine_transcripts: list[str] = normalize(machine_transcripts)

        if dataset_type == avesc2_enhanced:
            references = normalize(references)
            target_word = normalize(target_word)
            references_kw: list[list[str]] = [o.index(t) for o, t in zip(references, target_word)]

        human_transcripts_kw: list[str] = normalize(human_transcripts_kw)

        if dataset_type in ["grid", "grid_bc"]:
            human_transcripts_kw: list[list[str]] = [o.split() for o in human_transcripts_kw]
            machine_transcripts_kw: list[list[str]] = cast(
                list[list[str]],
                [KeywordGetter.get_kw_by_identity(
                    reference_kw=r,
                    transcript=t.split())
                    for r, t in zip(references_kw, machine_transcripts)]
            )
            wers_machine_kw: list[float] = wer_needleman_wunsch_per_sample(references=join_kw_list(references_kw), transcripts=join_kw_list(machine_transcripts_kw))

        wers_machine: list[float] = wer_needleman_wunsch_per_sample(references=references, transcripts=machine_transcripts)

        if dataset_type==avesc2_enhanced:
            wers_human_kw = [avsec_wers_human_kw(tw, tr, a) for tw, tr, a in zip(target_word, human_transcripts_kw, alternatives)]
            wers_machine_kw: list[int] = [ int(not t in m) for t, m in zip(target_word, machine_transcripts)]


        if dataset_type == "grid_bc":
            wers_human_kw = wer_needleman_wunsch_per_sample(references=join_kw_list(references_kw), transcripts=join_kw_list(human_transcripts_kw))

        data = {
            "avg_logprob": avg_logprobs,
            "reference": references,
            "wer_machine": wers_machine,
            "machine_transcript": machine_transcripts,
            "audio_path": audio_paths,
            "json_path": json_path
        }

        if dataset_type in ["grid", "grid_bc"]:
            data.update({
            "reference_kw": references_kw,
            "wer_machine_kw": wers_machine_kw,
            "machine_transcript_kw": machine_transcripts_kw,
            "reference_alignments": references_alignments,
                })

        if dataset_type == avesc2_enhanced:
            data.update({
                    "alternatives": alternatives,
                    "target_word": target_word,
                    "wer_human_kw": wers_human_kw,
                    "wer_machine_kw": wers_machine_kw,
                    "human_transcript_kw": human_transcripts_kw,
                    "snr": snr,
                    "internal_sample_id": internal_sample_id,
                })

        if dataset_type == "grid_bc":
            data.update({
            "wer_human_kw": wers_human_kw,
            "human_transcript_kw": human_transcripts_kw,
            "listener": listener,
            "snr": snr,
            })

        if extract_logprobs:
            data.update({
                "decoded_tokens_with_timestamps": decoded_tokens_with_timestamps,
                "logprobs_path": logprobs_paths,
            })
        if word_timestamps:
            data.update({
                "transcript_alignments": transcript_alignments
            })
        if len(temperature)>0:
            data.update({"temperature": temperature})
        if len(forced_alignment_options)>0:
            data.update({"forced_alignment_options": forced_alignment_options})

        df = pd.DataFrame(data)
        if dataset_type == "grid_bc":
            df = even_out_snrs(df)
        return df

    df = read_data()

    def pick_correct_token_values(
            value_per_token: torch.Tensor,
            kw_indexes: list[int | None],
            aggr: Literal["mean", "min"],
            words_to_token_idx: list[list[int]]
    ) -> list:
        result_array: list[float] = []

        idx_list_or_none: list[None | list[int]] = [(None if i is None else words_to_token_idx[i]) for i in kw_indexes]
        for i in idx_list_or_none:
            if i is None:
                result_array.append(torch.nan)
            else:
                if aggr == "mean":
                    result_array.append(float(value_per_token[i].mean().item()))
                elif aggr == "min":
                    result_array.append(float(value_per_token[i].min().item()))
                else:
                    raise ValueError(f"Unknown aggregation {aggr}")
        return result_array

    def eval_df():

        # for logprobs
        macroscopic_entropy = []
        machine_transcript_kw_est_idx: list[list[int|None]] = []
        machine_transcript_kw_est: list[list[str|None]] = []
        normalized_decoded_tokens_without_timestamps_list: list[list[str|None]] = []
        mean_temporal_distance = []
        mtd_different_delta_t: list[dict|None] = []
        #for time_alignments
        machine_transcript_kw_from_time_align: list[list[str|None]] = []
        machine_transcript_kw_from_time_align_idx: list[list[int|None]] = []
        machine_transcript_kw_fixed: list[list[str|None]] = []
        machine_transcript_kw_fixed_idx: list[list[int | None]] = []
        entropy_kw_from_time_align: list[list[float|torch.nan]] = []
        entropy_kw_est: list[list[float|torch.nan]] = []
        entropy_kw_fixed: list[list[float|torch.nan]] = []
        #for tad
        time_alignment_difference: list[list[float|torch.nan]] = []
        time_alignment_difference_fixed: list[list[float|torch.nan]] = []
        # for Laptev / Ginsburg confidence
        laptev: list = []
        laptev_alpha: list[dict] = []
        laptev_kw_est: list = []
        laptev_kw_from_time_align: list = []
        laptev_kw_fixed: list = []

        no_transcript_counter = 0

        nan_posterior_counter = 0
        nan_kw_posterior_counter_est = 0
        nan_kw_posterior_counter_from_time_align = 0
        nan_kw_posterior_counter_fixed = 0


        for index, row in tqdm(df.iterrows(), total=len(df), smoothing=0):

            transcript_exists = row["machine_transcript"] != ""
            if not transcript_exists:
                no_transcript_counter += 1
                macroscopic_entropy.append(torch.nan)
                machine_transcript_kw_est_idx.append([None, None, None])
                machine_transcript_kw_est.append([None, None, None])
                entropy_kw_est.append([torch.nan, torch.nan, torch.nan])
                normalized_decoded_tokens_without_timestamps_list.append([None, None, None])
                mean_temporal_distance.append(torch.nan)
                mtd_different_delta_t.append(None)
                laptev.append(torch.nan)
                laptev_kw_est.append([None, None, None])
                laptev_kw_from_time_align.append([None, None, None])

                machine_transcript_kw_fixed.append([None, None, None])
                machine_transcript_kw_fixed_idx.append([None, None, None])

                entropy_kw_fixed.append([torch.nan, torch.nan, torch.nan])

                laptev_kw_fixed.append([torch.nan, torch.nan, torch.nan])

                laptev_alpha.append({k: {"min": torch.nan, "mean": torch.nan} for k in alpha_values})

                if word_timestamps:
                    machine_transcript_kw_from_time_align.append([None, None, None])
                    machine_transcript_kw_from_time_align_idx.append([None, None, None])
                    time_alignment_difference.append([torch.nan, torch.nan, torch.nan])

                if word_timestamps and extract_logprobs:
                    entropy_kw_from_time_align.append([torch.nan, torch.nan, torch.nan])
                continue

            if extract_logprobs:
                decoded_tokens_with_timestamps = row["decoded_tokens_with_timestamps"]
                no_timestamp_idx = dg.get_idx_of_regular_tokens(decoded_tokens_with_timestamps)

                logprob_path = Path.cwd() / "inferences" / output_path / "logprobs" / Path(
                    row["logprobs_path"]).name
                logprob_tensor = torch.load(logprob_path)
                logprobs_with_timestamps_or_blanks = logprob_tensor.clone().detach()

                ## rm timestamp tokens or BLANK tokens
                logprob_tensor = logprob_tensor[no_timestamp_idx]
                decoded_tokens_without_timestamp_tokens = [t for t, b in zip(decoded_tokens_with_timestamps, no_timestamp_idx) if b]

                posteriors = logprob_tensor.exp()
                del logprob_tensor

                nan_mask = posteriors.isnan().any(dim=1)
                if restrict_vocab:
                    posteriors = posteriors[:, grid_vocab_whisper_tokens].to(device)
                    #posteriors[-2] = torch.full(size=(len(grid_vocab_whisper_tokens),), fill_value=torch.nan) # for testing
                    nan_mask = posteriors.isnan().any(dim=1)

                    posteriors[~nan_mask] /= posteriors[~nan_mask].sum(dim=-1, keepdim=True) # <- properly scaled posteriors, nan (rightfully) not considered in sum
                    nan_mask = nan_mask + posteriors.isnan().any(dim=1)

                    nan_posterior_counter += nan_mask.sum().item()


                posteriors_no_nan = posteriors[~nan_mask].to(device)

                num_tokens = len(decoded_tokens_without_timestamp_tokens)
                assert posteriors.shape[0] == num_tokens
                assert torch.round(posteriors_no_nan.sum(), decimals=2).item() == len(posteriors_no_nan), torch.round(posteriors_no_nan.sum(), decimals=2).item() == len(posteriors_no_nan)
                #calculate mean temporal distance
                mean_temporal_distance.append(MetricWrapper.calculate_mtd(posteriors_no_nan))

                # calculate mtd with different
                tmp_mtd_with_delta_t = {
                    i: MetricWrapper.calculate_mtd_with_stride(
                        decoded_tokens_with_blanks=decoded_tokens_with_timestamps,
                        posteriors=logprobs_with_timestamps_or_blanks.exp(),
                        delta_t=i,
                        skip_blanks=True,
                    ) for i in mtd_delta_t_list
                }
                mtd_different_delta_t.append(tmp_mtd_with_delta_t)

                # calculate microscopic and macroscopic entropy
                entropies_per_token = torch.full(size=(len(posteriors),), fill_value=torch.nan).to(device)
                entropies_per_token[~nan_mask] = Categorical(probs=posteriors_no_nan).entropy().to(device)
                assert len(entropies_per_token) == num_tokens
                macroscopic_entropy.append(float(Categorical(probs=posteriors_no_nan).entropy().to(device).mean()))

                #laptev
                laptev_per_token = torch.full(size=(len(posteriors),), fill_value=torch.nan).to(device)
                laptev_per_token[~nan_mask] = MetricWrapper.laptev_ginsbrug_confidence(posteriors_no_nan, alpha=laptev_alpha_value)
                assert len(laptev_per_token) == num_tokens
                laptev.append(float(laptev_per_token.min()))

                laptev_per_token_alpha: dict = {a:MetricWrapper.laptev_ginsbrug_confidence(posteriors_no_nan, alpha=a) for a in
                                          alpha_values}
                laptev_alpha.append({k: {"min": v.min(), "mean": v.mean()} for k,v in laptev_per_token_alpha.items()})

                del posteriors, posteriors_no_nan

                words: list[str] = dg.get_words(decoded_tokens_without_timestamp_tokens, row["transcript_alignments"])
                words_to_token_idx: list[list[int]] = dg.get_word_token_idx(decoded_tokens_without_timestamp_tokens, row["transcript_alignments"])
                assert len(words) == len(words_to_token_idx)
                assert len(decoded_tokens_without_timestamp_tokens) == sum([len(o) for o in words_to_token_idx])

                ### find "correct" kw positions
                words: list[str] = [o.lower().strip() for o in words]
                words = normalize(
                    strings=words,
                    apply_separate_numbers_from_letter=False,
                    apply_numbers_to_words=True,
                    apply_werpy_normalize=False)
                normalized_decoded_tokens_without_timestamps_list.append(words)

                ####fixed kw idx
                fixed_transcript_kw_idx: list[int|None] = KeywordGetter.get_kw_by_index(row["reference"].split(),words, return_idx=True)
                fixed_transcript_kw: list[str|None] = KeywordGetter.get_kw_by_index(row["reference"].split(), words, return_idx=False)
                machine_transcript_kw_fixed_idx.append(fixed_transcript_kw_idx)
                machine_transcript_kw_fixed.append(fixed_transcript_kw)

                tmp_kw_entropy: list[float | np.nan] = pick_correct_token_values(
                    value_per_token=entropies_per_token,
                    kw_indexes=fixed_transcript_kw_idx,
                    aggr="mean",
                    words_to_token_idx=words_to_token_idx)

                nan_kw_posterior_counter_fixed += torch.Tensor(tmp_kw_entropy).isnan().sum().item()  # collect nan posteriors due to false timestamps
                entropy_kw_fixed.append(tmp_kw_entropy)

                tmp_kw_laptev: list[float | np.nan] = pick_correct_token_values(
                    value_per_token=laptev_per_token,
                    kw_indexes=fixed_transcript_kw_idx,
                    aggr="min",
                    words_to_token_idx=words_to_token_idx)
                laptev_kw_fixed.append(tmp_kw_laptev)

                del tmp_kw_entropy, tmp_kw_laptev


                ### phoneticall estimated kw idx
                estimated_transcript_kw_idx_per_word = cast(list[int | None], KeywordGetter.get_kw_using_mixed_approaches(
                     reference_kw=row["reference_kw"],
                     transcript=words,
                     return_idx=True))
                assert len(estimated_transcript_kw_idx_per_word) == 3

                estimated_transcript_kw: list[str|None] = [None if idx is None else words[idx] for idx in estimated_transcript_kw_idx_per_word]

                machine_transcript_kw_est_idx.append(estimated_transcript_kw_idx_per_word)
                machine_transcript_kw_est.append(estimated_transcript_kw)


                tmp_kw_entropy: list[float|np.nan] = pick_correct_token_values(
                    value_per_token=entropies_per_token,
                    kw_indexes=estimated_transcript_kw_idx_per_word,
                    aggr="mean",
                    words_to_token_idx=words_to_token_idx)

                nan_kw_posterior_counter_est += torch.Tensor(tmp_kw_entropy).isnan().sum().item() #collect nan posteriors due to false timestamps
                entropy_kw_est.append(tmp_kw_entropy)

                tmp_kw_laptev: list[float | np.nan] = pick_correct_token_values(
                    value_per_token=laptev_per_token,
                    kw_indexes=estimated_transcript_kw_idx_per_word,
                    aggr="min",
                    words_to_token_idx=words_to_token_idx)
                laptev_kw_est.append(tmp_kw_laptev)

                del tmp_kw_entropy, tmp_kw_laptev

            ## 2) get kw idx by using the time-alignments
            if word_timestamps:
                if model_name=="whisper" and extract_logprobs:
                    assert sum([len(a["tokens"]) for a in row["transcript_alignments"]]) == len(
                        decoded_tokens_without_timestamp_tokens)

                ref_alignments: list[dict] = ref_alignments_to_seconds_and_rm_non_words(row["reference_alignments"])
                trans_alignment = row["transcript_alignments"]
                for o in trans_alignment:
                    o["word"] = normalize([o["word"]], apply_separate_numbers_from_letter=False, apply_werpy_normalize=False,)[0]

                kw_idx_from_time_align: list[int | None]
                kw_idx_from_time_align = KeywordGetter.get_kw_idx_through_time_alignments(
                    reference_alignments=ref_alignments,
                    transcript_alignments=row["transcript_alignments"],
                    apply_offset=True)




                machine_transcript_kw_from_time_align_idx.append(kw_idx_from_time_align)
                kw_from_time_align: list[str|None] = [(words[idx] if idx is not None else None) for idx in kw_idx_from_time_align]
                kw_from_time_align: list[str|None] = [(o.lower().strip() if o is not None else None) for o in kw_from_time_align]
                machine_transcript_kw_from_time_align.append(kw_from_time_align)

            if word_timestamps and extract_logprobs:
                # assume word_timestamps and extract_logprobs are True

                tmp_kw_entropy: list[float | np.nan] = pick_correct_token_values(
                    value_per_token=entropies_per_token,
                    kw_indexes=kw_idx_from_time_align,
                    aggr="mean",
                    words_to_token_idx=words_to_token_idx)
                nan_kw_posterior_counter_from_time_align += torch.Tensor(tmp_kw_entropy).isnan().sum().item() #collect nan posteriors due to false timestamps
                entropy_kw_from_time_align.append(tmp_kw_entropy)

                tmp_kw_laptev: list[float | np.nan] = pick_correct_token_values(
                    value_per_token=laptev_per_token,
                    kw_indexes=kw_idx_from_time_align,
                    aggr="min",
                    words_to_token_idx=words_to_token_idx)
                laptev_kw_from_time_align.append(tmp_kw_laptev)

                del tmp_kw_entropy, tmp_kw_laptev

                #tad
                time_alignment_difference.append(MetricWrapper.calculate_tad(
                    reference_alignments=ref_alignments,
                    transcript_alignments=row["transcript_alignments"],
                    machine_transcript_kw_idx=kw_idx_from_time_align,
                    add_offset=model_name=="whisper",)
                )

                time_alignment_difference_fixed.append(MetricWrapper.calculate_tad(
                    reference_alignments=ref_alignments,
                    transcript_alignments=row["transcript_alignments"],
                    machine_transcript_kw_idx=fixed_transcript_kw_idx,
                    add_offset=model_name == "whisper", )
                )

        df["macroscopic_entropy"] = macroscopic_entropy
        df["laptev"] = laptev
        df["laptev_alpha"] = laptev_alpha
        df["laptev_kw_est"] = laptev_kw_est
        df["laptev_kw_fixed"] = laptev_kw_fixed
        df["machine_transcript_kw_est_idx"] = machine_transcript_kw_est_idx
        df["machine_transcript_kw_est"] = machine_transcript_kw_est
        df["machine_transcript_kw_fixed_idx"] = machine_transcript_kw_fixed_idx
        df["machine_transcript_kw_fixed"] = machine_transcript_kw_fixed
        df["entropy_kw_est"] = entropy_kw_est
        df["entropy_kw_fixed"] = entropy_kw_fixed
        df["mtd"] = mean_temporal_distance
        df["normalized_decoded_tokens_without_timestamps"] = normalized_decoded_tokens_without_timestamps_list
        df["mtd_different_delta_t"] = mtd_different_delta_t
        del (macroscopic_entropy, machine_transcript_kw_est_idx, machine_transcript_kw_est, entropy_kw_est)

        if word_timestamps:
            df["machine_transcript_kw_from_time_align"] = machine_transcript_kw_from_time_align
            df["entropy_kw_from_time_align"] = entropy_kw_from_time_align
            df["machine_transcript_kw_from_time_align_idx"] = machine_transcript_kw_from_time_align_idx
            df["laptev_kw_from_time_align"] = laptev_kw_from_time_align
            df["tad_kw"] = time_alignment_difference
            df["tad_kw_fixed"] = time_alignment_difference_fixed


        data = {
            "nan_posterior_counter": nan_posterior_counter,
            "nan_kw_posterior_counter_est": nan_kw_posterior_counter_est,
            "nan_kw_posterior_counter_from_time_align": nan_kw_posterior_counter_from_time_align,

        }

        with open(file_name_df_creation_summary, "w", encoding="utf-8") as file:
            json.dump(data, file, indent=4)
        return df

    def eval_df_avsec():

        # for logprobs
        entropy_kw_est: list[list[float | torch.nan]] = []
        macroscopic_entropy = []
        machine_transcript_kw_est_idx: list[list[int | None]] = []
        machine_transcript_kw_est: list[list[str | None]] = []
        normalized_decoded_tokens_without_timestamps_list: list[list[str | None]] = []
        mean_temporal_distance = []
        # for time_alignments
        # for tad
        # for Laptev / Ginsburg confidence
        laptev: list = []
        laptev_kw_est: list = []
        laptev_alpha: list[dict] = []

        no_transcript_counter = 0

        nan_posterior_counter = 0
        nan_kw_posterior_counter_est = 0

        for index, row in tqdm(df.iterrows(), total=len(df), smoothing=0):

            transcript_exists = row["machine_transcript"] != ""
            if not transcript_exists:
                no_transcript_counter += 1
                macroscopic_entropy.append(torch.nan)
                machine_transcript_kw_est_idx.append([None])
                machine_transcript_kw_est.append([None])
                entropy_kw_est.append([torch.nan])
                normalized_decoded_tokens_without_timestamps_list.append([None])
                mean_temporal_distance.append(torch.nan)
                laptev.append(torch.nan)
                laptev_kw_est.append([torch.nan])

                laptev_alpha.append({k: {"min": torch.nan, "mean": torch.nan} for k in alpha_values})

                continue

            if extract_logprobs:
                decoded_tokens_with_timestamps = row["decoded_tokens_with_timestamps"]
                no_timestamp_idx = dg.get_idx_of_regular_tokens(decoded_tokens_with_timestamps)

                logprob_path = Path.cwd() / "inferences" / output_path / "logprobs" / Path(
                    row["logprobs_path"]).name
                logprob_tensor = torch.load(logprob_path)

                ## rm timestamp tokens or BLANK tokens
                logprob_tensor = logprob_tensor[no_timestamp_idx]
                decoded_tokens_without_timestamp_tokens = [t for t, b in
                                                           zip(decoded_tokens_with_timestamps, no_timestamp_idx) if
                                                           b]
                del decoded_tokens_with_timestamps

                posteriors = logprob_tensor.exp()
                del logprob_tensor

                nan_mask = posteriors.isnan().any(dim=1)
                if restrict_vocab:
                    posteriors = posteriors[:, grid_vocab_whisper_tokens].to(device)
                    # posteriors[-2] = torch.full(size=(len(grid_vocab_whisper_tokens),), fill_value=torch.nan) # for testing
                    nan_mask = posteriors.isnan().any(dim=1)

                    posteriors[~nan_mask] /= posteriors[~nan_mask].sum(dim=-1,
                                                                       keepdim=True)  # <- properly scaled posteriors, nan (rightfully) not considered in sum
                    nan_mask = nan_mask + posteriors.isnan().any(dim=1)

                    nan_posterior_counter += nan_mask.sum().item()

                posteriors_no_nan = posteriors[~nan_mask].to(device)

                num_tokens = len(decoded_tokens_without_timestamp_tokens)
                assert posteriors.shape[0] == num_tokens
                assert torch.round(posteriors_no_nan.sum(), decimals=2).item() == len(
                    posteriors_no_nan), torch.round(posteriors_no_nan.sum(), decimals=2).item() == len(
                    posteriors_no_nan)
                # calculate mean temporal distance
                mean_temporal_distance.append(MetricWrapper.calculate_mtd(posteriors_no_nan))

                # calculate microscopic and macroscopic entropy
                entropies_per_token = torch.full(size=(len(posteriors),), fill_value=torch.nan).to(device)
                entropies_per_token[~nan_mask] = Categorical(probs=posteriors_no_nan).entropy().to(device)
                assert len(entropies_per_token) == num_tokens
                macroscopic_entropy.append(float(Categorical(probs=posteriors_no_nan).entropy().to(device).mean()))

                # laptev
                laptev_per_token = torch.full(size=(len(posteriors),), fill_value=torch.nan).to(device)
                laptev_per_token[~nan_mask] = MetricWrapper.laptev_ginsbrug_confidence(posteriors_no_nan, alpha=laptev_alpha_value)
                assert len(laptev_per_token) == num_tokens
                laptev.append(float(laptev_per_token.min()))

                laptev_per_token_alpha: dict = {
                    a: MetricWrapper.laptev_ginsbrug_confidence(posteriors_no_nan, alpha=a) for a in
                    alpha_values}
                laptev_alpha.append(
                    {k: {"min": v.min(), "mean": v.mean()} for k, v in laptev_per_token_alpha.items()})

                del posteriors, posteriors_no_nan

                ## 1) get kw idx by: get_only_keywords_with_different_approaches
                words: list[str] = []
                tokens_per_word = []
                words_to_token_idx: list[list[int]] = []

                i=0
                for word in row["transcript_alignments"]:
                    words.append(word["word"])
                    tokens_per_word.append(word["tokens"])

                    tokens = len(word["tokens"])
                    words_to_token_idx.append(list(range(0 + i, tokens + i)))
                    i += tokens

                assert len(words) == len(words_to_token_idx)
                assert len(decoded_tokens_without_timestamp_tokens) == sum([len(o) for o in words_to_token_idx])

                ### find "correct" kw position
                words: list[str] = [o.lower().strip() for o in words]
                words = normalize(
                    strings=words,
                    apply_separate_numbers_from_letter=False,
                    apply_numbers_to_words=True,
                    apply_werpy_normalize=True)
                normalized_decoded_tokens_without_timestamps_list.append(words)

                estimated_transcript_kw_idx_per_word = cast(list[int | None],
                                                            KeywordGetter.get_kw_using_phonetic_similarity(
                                                                reference_kw=[row["target_word"]],
                                                                transcript=words,
                                                                return_idx=True))
                assert len(estimated_transcript_kw_idx_per_word) == 1

                estimated_transcript_kw: list[str | None] = [None if idx is None else words[idx] for idx in
                                                             estimated_transcript_kw_idx_per_word]

                machine_transcript_kw_est_idx.append(estimated_transcript_kw_idx_per_word)
                machine_transcript_kw_est.append(estimated_transcript_kw)

                tmp_kw_entropy: list[float | np.nan] = pick_correct_token_values(
                    value_per_token=entropies_per_token,
                    kw_indexes=estimated_transcript_kw_idx_per_word,
                    aggr="mean",
                    words_to_token_idx=words_to_token_idx)

                nan_kw_posterior_counter_est += torch.Tensor(tmp_kw_entropy).isnan().sum().item()  # collect nan posteriors due to false timestamps
                entropy_kw_est.append(tmp_kw_entropy)

                tmp_kw_laptev: list[float | np.nan] = pick_correct_token_values(
                    value_per_token=laptev_per_token,
                    kw_indexes=estimated_transcript_kw_idx_per_word,
                    aggr="min",
                    words_to_token_idx=words_to_token_idx)
                laptev_kw_est.append(tmp_kw_laptev)

                del tmp_kw_entropy, tmp_kw_laptev

        df["macroscopic_entropy"] = macroscopic_entropy
        df["laptev"] = laptev
        df["laptev_alpha"] = laptev_alpha
        df["laptev_kw_est"] = laptev_kw_est
        #df["machine_transcript_kw_est_idx"] = machine_transcript_kw_est_idx
        df["machine_transcript_kw_est"] = machine_transcript_kw_est
        df["entropy_kw_est"] = entropy_kw_est
        df["mtd"] = mean_temporal_distance
        df["normalized_decoded_tokens_without_timestamps"] = normalized_decoded_tokens_without_timestamps_list
        del (macroscopic_entropy, machine_transcript_kw_est_idx, machine_transcript_kw_est, entropy_kw_est)


        data = {
            "nan_posterior_counter": nan_posterior_counter,
            "nan_kw_posterior_counter_est": nan_kw_posterior_counter_est,

        }

        with open(file_name_df_creation_summary, "w", encoding="utf-8") as file:
            json.dump(data, file, indent=4)
        return df

    if dataset_type in ["grid", "grid_bc"]:
        df = eval_df()
    else:
        df = eval_df_avsec()
    df.to_pickle(file_name_df)

    return df

def get_grouped_forced_align_df(df_forced_alignment_run: pd.DataFrame, output_path: Path, is_avsec: bool,):
    output_path.mkdir(parents=True, exist_ok=True)
    file_name_grouped_df = output_path/"df_grouped.pkl"
    if file_name_grouped_df.exists():
        print("Load df from disk...")
        grouped_df: pd.DataFrame = pd.read_pickle(file_name_grouped_df)
        return grouped_df

    grouped_df = df_forced_alignment_run.groupby("internal_sample_id" if is_avsec else "audio_path")
    counter = 0

    def compute_stats_grid(group: pd.DataFrame):
        nonlocal counter
        counter += 1
        return pd.Series({
            "snr": group["snr"].iloc[0],
            "reference_kw": group["reference_kw"].iloc[0],
            "human_transcript_kw": group["human_transcript_kw"].iloc[0],
            "dispersion_kw": MetricWrapper.calculate_dispersion_grid(group),
            "model_type": group["model_type"].iloc[0],
            "changes_in_words": calculate_changing_words(group)
        })

    def compute_stats_avsec(group: pd.DataFrame):
        nonlocal counter
        counter += 1
        return pd.Series({
            "snr": group["snr"].iloc[0],
            "target_word": group["target_word"].iloc[0],
            "wer_human_kw": group["wer_human_kw"].iloc[0],
            "dispersion_kw": MetricWrapper.calculate_dispersion_avsec(group),
            "model_type": group["model_type"].iloc[0],
        })

    compute_stats_func = compute_stats_avsec if is_avsec else compute_stats_grid

    grouped_df = grouped_df.apply(compute_stats_func).reset_index()

    grouped_df.to_pickle(output_path/file_name_grouped_df)
    return grouped_df

def consider_old_value(forced_alignment_options: dict) -> dict:
    # todo rather read the original data accordingly

    # old format:
    # forced_alignment_options = {'position': 1, 'token_id_or_word': ' green'}

    # new format:
    # focus = {"position": kw_pos, "token_or_id": kw_token}
    # forced_alignment_options = {
    #     "stop_after_alignment": True,
    #     "focus": focus,
    #     "alignments": default_alignment.copy(),
    # }
    if forced_alignment_options is None:
        return forced_alignment_options
    if "position" in forced_alignment_options.keys():
        # old to new (only for keyword_only)
        forced_alignment_options = {
            "stop_after_alignment": False,
            "focus": {'position': forced_alignment_options["position"],
                      'token_or_id': forced_alignment_options["token_id_or_word"]},
            "alignments": {forced_alignment_options["position"]: forced_alignment_options["token_id_or_word"]}
        }
    return forced_alignment_options

def get_results_dir(output_path: Path) -> Path:
    path_list = list(output_path.parts)
    idx = path_list.index("inferences")
    path_list[idx] = "results"
    return Path("/".join(path_list))

def get_inference_type(config: InferenceConfig) -> Literal["forced_alignment", "multiple_runs", "normal"]:
    if config.forced_alignment:
        return "forced_alignment"
    if config.runs_per_sample !=1:
        return "multiple_runs"
    else:
        return "normal"

class ResultManager:

    @staticmethod
    def save_results(
            results: list[list[dict]],
            inference_types: list[Literal["forced_alignment",
            "multiple_runs", "normal"]], name: list[str],
            obj_class: object
    ):
        is_corr = issubclass(obj_class, CorrelationManager)
        workbook = xlsxwriter.Workbook('correlation_results.xlsx' if is_corr else "prediction_results.xlsx")
        worksheet = workbook.add_worksheet()
        worksheet.set_column(0, 12, 20)
        voc = ["full vocab", "restricted vocab"]

        row_global = 0

        for res, t, n in zip(results, inference_types, name):
            start = row_global
            worksheet.write(start, 1, f"{n} ({t})")
            first_iter = True
            for i, r in enumerate(res):
                row = start
                row += 2
                offset = i * 4
                worksheet.write(row, 2 + offset, voc[i])
                row += 1
                micro = [(k, v) for k, v in r.items() if "kw" in k]
                macro = [(k, v) for k, v in r.items() if "kw" not in k]

                def tmp(o:dict)->str:
                    return f"{round(o["value"], 2)}|{round(o["p-value"], 2)}|{round(o["n"]*100,1)}%"
                if is_corr:
                    macro = [(o,tmp(v)) for o,v in macro]
                    micro = [(o, [tmp(t) for t in v]) for o,v in micro]


                if first_iter: worksheet.write(row, 0, "metric")
                row += 1

                worksheet.write(row, 2 + offset,"Spearman Correlation Coefficient" if is_corr else "error (macroscopic)")
                row += 1

                for k, v in macro:
                    if first_iter:
                        worksheet.write(row, 0, str(k))
                    worksheet.write(row, 2 + offset, str(v))
                    row += 1

                row += 2
                if first_iter: worksheet.write(row, 0, "metric")
                worksheet.write(row, 2 + offset,
                                "Spearman Correlation Coefficient" if is_corr else "accuracy (microscopic)")
                row += 1
                worksheet.write(row, 1 + offset, "color")
                worksheet.write(row, 2 + offset, "letter")
                worksheet.write(row, 3 + offset, "digit")
                row += 1

                for k, v in micro:
                    if first_iter: worksheet.write(row, 0, str(k))
                    worksheet.write(row, 1 + offset, str(v[0]))
                    worksheet.write(row, 2 + offset, str(v[1]))
                    worksheet.write(row, 3 + offset, str(v[2]))
                    row += 1

                first_iter = False
            row += 3
            row_global = row
        workbook.close()

class PredictionManager(ResultManager):

    @staticmethod
    def get_prediction_results(result_dir: Path, inference_type: Literal["forced_alignment", "multiple_runs", "normal"]):
        prediction_results = []
        for restrict_vocab in [False, True]:
            vocab_dir = "results_restrict_vocab" if restrict_vocab else "results_full_vocab"
            p = result_dir / vocab_dir

            match inference_type:
                case "forced_alignment":
                    p = p /"plots/dispersion/predictors/cross_validation.json"
                case "multiple_runs":
                    p = p / "plots/multiple_runs/predictors/cross_validation.json"
                case "normal":
                    p = p / "plots/predictors/cross_validation.json"
            if not p.exists():
                continue

            with open(p, "r", encoding="utf-8") as file:
                data = json.load(file)
            foo = {}
            for metric in data:
                is_micro = metric["micro/macro"] == "microscopic"
                score = "adjusted score" if is_micro else "mean score of valid rows"
                foo[tuple(metric["used metrics"])] = [round(m[score], 2) for m in metric["results"]]
            prediction_results.append(foo)

        return prediction_results


    @classmethod
    def compare_predictors(cls, configs: list[InferenceConfig]):
        result_dirs = [c.output_path for c in configs]
        inference_types: list[Literal["forced_alignment", "multiple_runs", "normal"]] = [get_inference_type(c) for c
                                                                                         in configs]
        a = []

        for p, t in zip(result_dirs, inference_types):
            a.append(cls.get_prediction_results(get_results_dir(p), t))
        cls.save_results(a, inference_types, [p.parts[-1] for p in result_dirs], cls)

class CorrelationManager(ResultManager):

    @staticmethod
    def get_correlation_results(result_dir: Path, inference_type: Literal["forced_alignment", "multiple_runs", "normal"]):
        correlation = []
        for restrict_vocab in [False, True]:
            vocab_dir = "results_restrict_vocab" if restrict_vocab else "results_full_vocab"
            p = result_dir / vocab_dir

            match inference_type:
                case "forced_alignment":
                    p = p /"plots/dispersion/correlation_summary.json"
                case "multiple_runs":
                    p = p / "plots/multiple_runs/correlation_summary.json"
                case "normal":
                    p = p / "correlation_summary.json"
            if not p.exists():
                continue

            with open(p, "r", encoding="utf-8") as file:
                data = json.load(file)
            correlation.append(data)

        return correlation

    @classmethod
    def compare_correlations(cls, configs: list[InferenceConfig]):
        result_dirs = [c.output_path for c in configs]
        inference_types: list[Literal["forced_alignment", "multiple_runs", "normal"]] = [get_inference_type(c) for c in
                                                                                         configs]
        a = []

        for p, t in zip(result_dirs, inference_types):
            a.append(cls.get_correlation_results(get_results_dir(p), t))
        cls.save_results(a, inference_types, [p.parts[-1] for p in result_dirs], cls)

    @classmethod
    def calculate_and_save_correlations(cls, df: pd.DataFrame, metrics: list[str], save_dir: Path):
        correlations = {}
        for m in metrics:
            if isinstance(df[m].iloc[0], list) or isinstance(df[m].iloc[0], torch.Tensor):
                a = []
                for kw_idx in [0, 1, 2]:
                    a.append(corr_or_mut(df=df, col_name=m, kw_idx=kw_idx, wer_col_or_kw_col='human_transcript_kw',
                                         special_metric="spearman_correlation"))
                correlations.update({m: a})
            elif isinstance(df[m].iloc[0], float):
                correlations.update({m: corr_or_mut(df=df, col_name=m, kw_idx=None, wer_col_or_kw_col='wer_human_kw',
                                                    special_metric="spearman_correlation")})
            else:
                raise ValueError(type(df[m].iloc[0]))

        with open(save_dir / "correlation_summary.json", 'w') as f:
            json.dump(correlations, f, indent=4)

def avsec_wers_human_kw(target_word: str, human_transcript: str, alternatives: list[str]):
    if human_transcript not in alternatives:
        raise ValueError("The response should be in the list of alternatives!")
    if target_word in alternatives:
        return int(target_word!=human_transcript)
    else:
        return int(human_transcript!="none")

from scipy.stats import pearsonr
def evaluate_transcripts(df):
    results = []

    for i, keyword in enumerate(grid_kw_labels):
        human_wer = []
        machine_wer = []

        reference = df["reference_kw"].apply(lambda x: x[i])
        human = df["human_transcript_kw"].apply(lambda x: x[i])
        machine = df["machine_transcript_kw"].apply(lambda x: x[i])

        human_wer = human != reference
        machine_wer = machine != reference

        # Pearson correlation between human and machine WER
        if len(human_wer) >= 2:
            correlation, p_value = pearsonr(human_wer, machine_wer)
        else:
            correlation, p_value = np.nan, np.nan

        results.append({
            "keyword": keyword,
            "human_wer_mean": np.mean(human_wer),
            "machine_wer_mean": np.mean(machine_wer),
            "pearson_r": correlation,
            "p_value": p_value
        })

    return pd.DataFrame(results)[["human_wer_mean", "machine_wer_mean", "pearson_r"]].mean()


def even_out_snrs(df: pd.DataFrame) -> pd.DataFrame:
    print("Check if df has even SNR distribution...")
    if has_even_snrs(df):
        print("...even SNR distribution")
        return df
    print("...UNEVEN SNR distribution")

    by_snr = {
        snr: [audio_path_group for _, audio_path_group in snr_group.groupby("audio_path")]
        for snr, snr_group in df.groupby("snr")
    }

    # 3: n = fewest audio_path groups in any snr group
    n = min(len(audio_path_groups) for audio_path_groups in by_snr.values())

    # 4: sample n audio_path groups per snr group, keeping all their rows
    rng = np.random.default_rng(0)
    balanced: pd.DataFrame = pd.concat(
        [groups[i]
         for groups in by_snr.values()
         for i in rng.choice(len(groups), size=n, replace=False)]
    )
    assert has_even_snrs(balanced)
    return balanced

def has_even_snrs(df: pd.DataFrame) -> bool:
    s = set(df.groupby("snr")["audio_path"].nunique())
    return len(s) == 1