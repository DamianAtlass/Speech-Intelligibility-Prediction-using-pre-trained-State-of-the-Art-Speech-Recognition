from pathlib import Path

from utils.Evaluator import Evaluator
from utils.new_config_dataclass import load_config
from utils.evaluate_utils import PredictionManager, CorrelationManager
from utils.plotting_utils import plot_x_to_snr


def plot_graphs():
    #delete until here
    # default vs fine-tuned
    runs = [
        {"name": "Whisper turbo (default)",
         "path": "inferences/grid_bc_turbo_default",
         "restricted_vocab": False, },
        {"name": "Whisper turbo (fine-tuned)",
         "path": "inferences/grid_bc_turbo_v4",
         "restricted_vocab": False, },
    ]
    e_whisper_default_and_finetuned = Evaluator(runs, save_at="whisper_default_and_finetuned")

    e_whisper_default_and_finetuned.plot_training_progress(save_at="whisper_training_progress.png")


    runs = [
        {"name": "Parakeet ctc-1.1b (default)",
         "path": "inferences/delete_me_parakeet",
         "restricted_vocab": False, },
        {"name": "Parakeet ctc-1.1b (fine-tuned)",
         "path": "inferences/grid_bc_parakeet_v4",
         "restricted_vocab": False, },
    ]
    e_para_default_and_finetuned = Evaluator(runs, save_at="para_default_and_finetuned")
    e_para_default_and_finetuned.plot_training_progress(save_at="para_training_progress.png")

    runs = [
        {"name": "Whisper turbo (fine-tuned)",
         "path": "inferences/grid_bc_turbo_v4",
         "restricted_vocab": False, },
    ]
    e_turbo = Evaluator(runs, save_at="singular_turbo")
    e_turbo.calculate_stoi_corr()

    runs = [
        {"name": "Parakeet ctc-1.1b (fine-tuned)",
         "path": "inferences/grid_bc_parakeet_v4",
         "restricted_vocab": False, },
    ]
    e_para = Evaluator(runs, save_at="singular_para")



    runs = [
        {"name": "Whisper turbo (fine-tuned)",
         "path": "inferences/grid_bc_turbo_v4",
         "restricted_vocab": False, },
        {"name": "Parakeet ctc-1.1b (fine-tuned)",
         "path": "inferences/grid_bc_parakeet_v4",
         "restricted_vocab": False, },
    ]
    e_turbo_and_parakeet = Evaluator(runs, save_at="singular_turbo_and_parakeet")

    e_turbo_and_parakeet.barplot_x_to_snr(col_name="wer_machine", plot_human_wer=True, save_at="wer_machine_and_humans.png")

    #entropy
    e_turbo_and_parakeet.barplot_x_to_snr(col_name="macroscopic_entropy", save_at="macroscopic_entropy_barplot_per_snr.png")
    e_turbo_and_parakeet.plot_corr_per_snr(col_name="macroscopic_entropy", save_at="macroscopic_entropy_corr_per_snr.png")

    e_para.plot_metric_macro_violin_by_human_wer(
        "macroscopic_entropy",
        save_as="macro_entr_violin_plot",
        ylim=[0, 4],
    )

    e_turbo.plot_metric_macro_violin_by_human_wer(
        metric_column="macroscopic_entropy",
        save_as="macro_entr_violin_plot",
        ylim=[0, 4],
    )

    #mtd


    e_turbo_and_parakeet.plot_corr_per_snr(col_name="mtd",save_at="mtd_corr_per_snr.png", )
    e_turbo_and_parakeet.barplot_x_to_snr(col_name="mtd",save_at="mtd_barplot_per_snr.png",)

    e_para.plot_metric_macro_violin_by_human_wer(
        "mtd",
        save_as="macro_entr_violin_plot",
        ylim = [0.5, 1.5],
    )

    e_turbo.plot_metric_macro_violin_by_human_wer(
        metric_column="mtd",
        save_as="macro_entr_violin_plot",
        ylim = [0.5, 1.5],
    )
    e_turbo_and_parakeet.plot_corr_per_snr(col_name="mtd",save_at="mtd_corr_per_snr.png",)

    #tad

    e_para_default_and_finetuned.plot_microscopic_x_to_snr(
        col_name="tad_kw",
        s=7,
        save_at="tad_para_finetuned_and_default.png"
    )

    # e_turbo_and_parakeet.plot_metric_heatmap_micro(metric_column="tad_kw",
    #                                                remove_outliers=[False, False],
    #                                                max_value_in_bin=[70, 500],
    #                                                y_bins=[60, [60, 60, 150]],
    #                                                y_lim_top=[0.5, 0.5],
    #                                                save_as="macro_TAD_2dhist.png",
    #                                                )

    e_turbo.plot_metric_heatmap_micro(metric_column="entropy_kw_est",
                                      remove_outliers=[False, False],
                                      max_value_in_bin=[40, 1750],
                                      y_lim_top=[4, 2],
                                      y_bins=[[40, 80, 40], 100],
                                      save_as="macro_entropy_2dhist.png",
                                      )

    e_turbo.plot_metric_macro_violin_by_human_wer(
        metric_column="macroscopic_entropy",
        save_as="macro_entr_violin_plot",
        ylim=[None, 4],
    )


def generate_predictor_summary():
    paths = [
        "inferences/delete_me_parakeet/",
    ]
    configs = [load_config(Path(p)/"config.yaml") for p in paths]
    PredictionManager.compare_predictors(configs)

def generate_correlation_summary():
    paths = [
        #grid
        "inferences/grid_bc_turbo_v4",
        "inferences/grid_bc_temp0.25_turbo_v4",
        #avsec
        "inferences/avsec_parakeet_defaut",
        #"inferences/avsec_turbo_default",
    ]
    configs = [load_config(Path(p) / "config.yaml") for p in paths]
    CorrelationManager.compare_correlations(configs)

def plots_wip():
    runs = [
        {"name": "Whisper turbo (fine-tuned)",
         "path": "inferences/grid_bc_turbo_v4",
         "restricted_vocab": False, },
        {"name": "Parakeet ctc-1.1b (fine-tuned)",
         "path": "inferences/grid_bc_parakeet_v4",
         "restricted_vocab": False, },
    ]
    e_turbo_and_parakeet = Evaluator(runs, save_at="singular_turbo_and_parakeet")

    e_turbo_and_parakeet.barplot_x_to_snr(col_name="wer_machine", plot_human_wer=True, save_at="wer_machine_and_humans.png")

if __name__ == '__main__':
    plot_graphs()