import json
from pathlib import Path

import pandas as pd
import torch

from utils.correlation_metrics import corr_or_mut
from utils.evaluate_utils import get_data
from utils.logging_utils import catch_time
from utils.new_config_dataclass import load_config
from utils.paths import PROJECT_ROOT
from utils.plotting_utils import plot_wer_to_snr, boxplot_corr_per_listener, barplot_finetuning_progress, heatmap, \
    violin_plot_macro, plot_corr_per_snr, barplot_x_to_snr, plot_microscopic_x_to_snr


class Evaluator:

    def __init__(self, dataframes: list[pd.DataFrame], save_dir: str):
        self.df = self.merge_dataset_from_multiple_runs(dataframes)
        self.save_dir = indi_eval_folder / save_dir

        if not self.save_dir.exists():
            self.save_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def load_df(cls, run: dict):
        device = torch.device('cpu')
        get_grouped = run.get("grouped", False)

        config = load_config((PROJECT_ROOT / run["path"]) / "config.yaml")
        with catch_time() as t:
            print(f"get dataset at {run["path"]}")
            if not get_grouped:
                df = get_data(
                    config.model.name,
                    config.output_path,
                    config.data.test_split.dataset_type,
                    config.extract_logprobs,
                    config.word_timestamps,
                    run["restricted_vocab"],
                    device)
            else:
                results_dir = config.output_path / (
                    "results_restrict_vocab" if run["restricted_vocab"] else "results_full_vocab")

                df: pd.DataFrame = pd.read_pickle(results_dir/"df_grouped.pkl")

        print(f"Reading the generated files took: {t():.1f} s")
        df["name"] = run["name"]
        return df

    @staticmethod
    def merge_dataset_from_multiple_runs(dataframes: list[pd.DataFrame]) -> pd.DataFrame:
        # step 1: collect data
        df: pd.DataFrame = None
        for df_run in dataframes:
            # df_run["model_type"] = config.model.model_type
            if df is None:
                df = df_run
            else:
                df = pd.concat([df, df_run], ignore_index=True)
        return df

    def plot_wer(self,
                 kw_col="machine_transcript_kw",
                 save_at=None,
                 shifting_attribute="name",
                 ref_col="reference_kw",
                 plot_machine_transcript=False):
        plot_wer_to_snr(
            self.df[["human_transcript_kw", kw_col, "snr", "reference", "reference_kw", "machine_transcript", "wer_machine", shifting_attribute]],
            trans_col=kw_col,
            ref_col=ref_col,
            shifting_attribute=shifting_attribute,
            save_at=self.save_dir/save_at if save_at else None,
            plot_machine_transcript=plot_machine_transcript,
        )

    def plot_corr(self):
        boxplot_corr_per_listener(
            df=self.df[["wer_human_kw", "wer_machine_kw", "name", "listener"]],
            col_name="wer_machine_kw",
            model="whisper",
            model_type="",
            shifting_attribute="name",
            output_path=self.save_dir)

    def plot_training_progress(self, save_at=None, in_percent=True):
        barplot_finetuning_progress(
            df=self.df[["reference_kw", "machine_transcript_kw_est", "name", "snr", "human_transcript_kw"]],
            col_label="foo",
            shifting_attribute="name",
            save_at=self.save_dir/save_at if save_at else None,
            in_percent=in_percent,
        )

    def calculate_stoi_corr(self):
        with open("stoi_data/grid_bc_stoi.json") as f:
            stoi_data: dict = json.load(f)

        clean_grid_audios = [stoi_data[path] for path in self.df["audio_path"]]

        self.df["stoi_score"] = clean_grid_audios

        c = corr_or_mut(df=self.df, wer_col_or_kw_col="wer_human_kw", col_name="stoi_score",
                    special_metric="spearman_correlation", kw_idx=None)

        return c

    def plot_metric_heatmap_micro(self,
                                  metric_column: str,
                                  remove_outliers: list[bool] = False,
                                  y_bins=None,
                                  save_as=None,
                                  y_lim_top=None,
                                  max_value_in_bin: None | list = None,
                                  ):
        def kw_recognized(x):
            return [(h==r)==(m==r) for m,h,r in zip(x["kw_tmp"], x["human_transcript_kw"], x["reference_kw"])]
        kw_column = "machine_transcript_kw_est" if "kw_est" in metric_column else "machine_transcript_kw_from_time_align"

        self.df["kw_tmp"] = self.df[kw_column]
        self.df["correctly_recognized"] = self.df[["kw_tmp", "human_transcript_kw", "reference_kw"]].apply(kw_recognized, axis=1)
        self.df.drop(("kw_tmp"), axis=1)

        heatmap(self.df,
                col_label=metric_column,
                remove_outliers=remove_outliers,
                save_as=self.save_dir/save_as if save_as else None,
                y_lim_top=y_lim_top,
                vmax=max_value_in_bin,
                y_bins=y_bins
                )

    def plot_metric_macro_violin_by_human_wer(self, metric_column: str, save_as = None, ylim=None):
        violin_plot_macro(self.df, metric_column, save_as=self.save_dir/save_as if save_as else None, ylim=ylim)

    def plot_corr_per_snr(self, col_name, save_at=None, legend_pos=None):
        plot_corr_per_snr(self.df, col_name=col_name,
                          shifting_attribute="name",
                          save_at=self.save_dir/save_at if save_at else None,
                          legend_pos=legend_pos)

    def barplot_x_to_snr(self, col_name: str, save_at=None, plot_human_wer=False, shifting_attribute="name", in_percent=False):
        df = self.df[[col_name, "snr", shifting_attribute, "wer_human_kw"] if plot_human_wer else [col_name, "snr", shifting_attribute]]
        if plot_human_wer:
            assert col_name == "wer_machine"

            df_wer = self.df.copy()
            df_wer = df_wer[df_wer["name"] == df_wer["name"].unique()[0]]
            df_wer = df_wer[["wer_human_kw", "snr", "name"]]
            df_wer["name"] = "Human WER"
            df_wer.rename(columns={"wer_human_kw": col_name}, inplace=True)
            df = pd.concat([df, df_wer], ignore_index=True)


        barplot_x_to_snr(
            df=df,
            col_name=col_name,
            shifting_attribute=shifting_attribute,
            save_at=self.save_dir/save_at if save_at else None,
            y_axis_label= "WER" if plot_human_wer else None,
            in_percent=in_percent,
        )

    def plot_microscopic_x_to_snr(self,
                                  col_name,
                                  save_at=None,
                                  s=5,
                                  shifting_attribute="name",
                                  y_label=None,
                                  legend_text_size=None,
                                  ylim=None,
                                  remove_outliers=False,
                                  ):
        plot_microscopic_x_to_snr(
            self.df,
            col_name=col_name,
            shifting_attribute=shifting_attribute,
            save_at=self.save_dir/save_at if save_at else None,
            s=s,
            y_axis_label=y_label,
            legend_text_size=legend_text_size,
            ylim=ylim,
            remove_outliers=remove_outliers,
        )

indi_eval_folder = Path.cwd() / "individual_evaluations"
