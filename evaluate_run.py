from utils.config_dataclasses import old_get_config, old_unfold_config, Old_InferenceConfig
from utils.new_config_dataclass import InferenceConfig, load_config, convert_old_config_into_new, save_config
from pathlib import Path
from utils.logging_utils import catch_time

from dotenv import load_dotenv
load_dotenv() # needs to be before 'import torch' to control what gpu to use (since some libs chose automatically)!
import torch
import logging
logger = logging.getLogger(__name__)
from utils.evaluate_utils import (get_data, evaluate_individual_run_grid, evaluate_forced_alignment_run,
                                  evaluate_individual_avsec_run, has_even_snrs)
from utils.ResultManager import get_results_dir
from logistic_regression import build_predictors
from utils.cuda_utils import select_device
import shutil

rows_prediction_normal = [
    ["macroscopic_entropy"],
    ["mtd"],
    ["laptev"],
    ["wer_machine"],
    ["macroscopic_entropy", "mtd", "laptev"],

    ["entropy_kw_fixed"],
    ["entropy_kw_est"],
    ["entropy_kw_from_time_align"],
    ["tad_kw"],
    ["tad_kw_fixed"],
    ["laptev_kw_fixed"],
    ["laptev_kw_est"],
    ["laptev_kw_from_time_align"],
    ["entropy_kw_from_time_align", "tad_kw"],
]

avsec_metric_list = [
    ["entropy_kw_est"],
    #["laptev_kw_est"],

    ["wer_machine"],
    ["macroscopic_entropy"],
    ["mtd"],
    ["laptev"],
    ["macroscopic_entropy", "mtd", "laptev"],
]

def evaluate_run(path: Path, device: torch.device | None = None):
    if not device:
        device = torch.device("cpu")

    config: InferenceConfig = load_config(path/"config.yaml")
    get_results_dir(path).mkdir(exist_ok=True, parents=True)
    shutil.copyfile(path/"config.yaml", get_results_dir(path)/"config.yaml")

    for restrict_vocab in [False, True]:
        vocab_dir = "results_restrict_vocab" if restrict_vocab else "results_full_vocab"
        if restrict_vocab:
            continue
        if restrict_vocab and (config.model.name == "parakeet" or config.data.test_split.dataset_type == "avsec2_enhanced"):
            continue
        if restrict_vocab and config.forced_alignment:
            continue
        logger.info(f"{restrict_vocab = }")
        with catch_time() as t:
            print(f"Get data...")
            df = get_data(
                model_name=config.model.name,
                output_path=config.output_path,
                dataset_type=config.data.test_split.dataset_type,
                extract_logprobs=config.extract_logprobs,
                word_timestamps=config.word_timestamps,
                restrict_vocab=restrict_vocab,
                device=device)
        logger.info(f"Reading the generated files took: {t()/60:.2f} m")
        if config.data.test_split.dataset_type == ["grid_bc"]:
            assert has_even_snrs(df)
        df["model_type"] = config.model.model_type
        # df_copy = df[df["snr"]<-2]
        # selected_paths = df["audio_path"].unique()[:5000]
        # df_copy = df_copy[df_copy["audio_path"].isin(selected_paths)]
        # df_copy.to_pickle(config.output_path / vocab_dir / "df_cut.pkl")
        # exit()

        if config.forced_alignment:
            print("Evaluate forced alignment...")
            evaluate_forced_alignment_run(config=config, df_forced_alignment_run=df, restrict_vocab=restrict_vocab, output_path=config.output_path)
        else:
            if config.data.test_split.dataset_type in ["grid", "grid_bc"]:
                evaluate_individual_run_grid(config=config, df_single_run=df, restrict_vocab=restrict_vocab)
                build_predictors(df=df, metrics_list=rows_prediction_normal, output_path=get_results_dir(config.output_path) / vocab_dir / "plots")
            else:
                evaluate_individual_avsec_run(config=config, df_single_run=df, restrict_vocab=restrict_vocab)
                build_predictors(df=df, metrics_list=avsec_metric_list, output_path=get_results_dir(config.output_path) / vocab_dir / "plots", is_avsec=True)




if __name__ == '__main__':
    paths = [
        "inferences/grid_bc_temp0.5_turbo_v4",
        "inferences/grid_bc_temp0.25_turbo_v4",
        "inferences/grid_bc_temp0.75_turbo_v4",
        "inferences/grid_bc_temp1.0_turbo_v4",
        #"inferences/grid_bc_parakeet_v4"
    ]
    for p in paths:
        evaluate_run(Path(p), select_device())