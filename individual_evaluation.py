from pathlib import Path

from utils.Evaluator import Evaluator
from utils.new_config_dataclass import load_config
from utils.evaluate_utils import PredictionManager, CorrelationManager
from utils.plotting_utils import plot_x_to_snr


def compare_graphs():
    if False:
        runs = [
            {"name": "parakeet default",
             "path": "inferences/delete_me_parakeet",
             "restricted_vocab": False,},
            {"name": "parakeet fine-tuned",
             "path": "inferences/grid_bc_ctc-1.1b_v4",
             "restricted_vocab": False, },
        ]
        e = Evaluator(runs, save_at="wip")
        e.plot_wer()

        e.plot_training_progress()

        runs = [
            {"name": "whisper default",
             "path": "inferences/dummy_bc_base_default",
             "restricted_vocab": False, },
            {"name": "whisper fine-tuned",
             "path": "inferences/grid_bc_turbo_v4",
             "restricted_vocab": False, },
        ]
        e = Evaluator(runs, save_at="wip")
        e.plot_wer()

        e.plot_training_progress()

    runs = [
        {"name": "parakeet default",
         "path": "inferences/delete_me_parakeet",
         "restricted_vocab": False, },
        {"name": "parakeet fine-tuned",
         "path": "inferences/grid_bc_parakeet_v4",
         "restricted_vocab": False, },
    ]
    e = Evaluator(runs, save_at="wip")

    e.plot_training_progress(save_at="para_training_progress")
    exit()

    runs = [
        {"name": "whisper fine-tuned bc",
         "path": "inferences/grid_bc_turbo_v4",
         "restricted_vocab": False,},
    ]
    e = Evaluator(runs, save_at="wip")
    e.calculate_stoi_corr()

    runs = [
        {"name": "whisper fine-tuned bc",
         "path": "inferences/grid_bc_turbo_v4",
         "restricted_vocab": False, },
    ]
    e = Evaluator(runs, save_at="wip")
    e.plot_metric_distribution(metric_column="entropy_kw_est",
                               remove_outliers=[False, False],
                               max_value_in_bin=[40, 1750],
                               y_lim_top=[4, 2],
                               y_bins=[[40, 80 ,40], 100]
                               #save_as="entropy_distribution.png",
                               )

    e.plot_metric_distribution(metric_column="tad_kw",
                               remove_outliers=[False, False],
                               max_value_in_bin=[70, 500],
                               y_bins=[60, [60, 60, 150]],
                               y_lim_top=[0.5, 0.5],
                               # save_as="TAD_distribution.png",
                               )




    e.plot_metric_distribution_macro_to_human_wer("mtd")



    if False:
        plot_x_to_snr(df=df,
                      plotting_attribute="macroscopic_entropy",
                      shifting_attribute_label="model",
                      shifting_attribute="name",
                      output_path=subfolder_name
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

if __name__ == '__main__':
    compare_graphs()
    #generate_correlation_summary()