from tqdm import tqdm

from utils.Evaluator import Evaluator
from utils.new_config_dataclass import InferenceConfig
from pathlib import Path
import shutil

from dotenv import load_dotenv
from utils.variables import grid_kw_vocab
from utils.wer_needleman_wunsch import wer_needleman_wunsch

load_dotenv() # needs to be before 'import torch' to control what gpu to use (since some libs choose automatically)!
import torch

from utils.evaluate_utils import get_data
from utils.dataset_utils import get_dataset, remove_bc_samples_from_grid_dataset, override_noised_dataset_as_files, calculate_and_save_stoi_for_bc
from utils.logging_utils import catch_time
from utils.new_config_dataclass import load_config, DataSplitConfig
from utils.logging_utils import catch_time
from utils.dataset_utils import grid_bc_save_dataset_with_unique_audio_samples

from utils.cpc_utils import parse_and_save_cpc, get_cpc
from collections import Counter
from utils.models_utils import load_model
import sip_whisper
from utils.paths import PROJECT_ROOT
from logistic_regression import build_predictors
import numpy as np

def inspect_df(path: Path, device: torch.device | None = None):
    if not device:
        device = torch.device("cpu")


    config: InferenceConfig = load_config(path/"config.yaml")

    with catch_time() as t:
        df = get_data(
            config.model.name,
            config.output_path,
            config.data.test_split.dataset_type,
            config.extract_logprobs,
            config.word_timestamps,
            device)
    print(f"Reading the generated files took: {t():.4f} s")

    print()

    group = df.groupby("listener")
    for g in group:
        print(f"listener: {g[0]}")

        print("samples: ", len(g[1]))

def nemo_sandbox():
    import nemo
    from nemo.collections.asr.models.ctc_bpe_models import EncDecCTCModelBPE

    split_config = DataSplitConfig(dataset_type='grid', path=None, start=0, end=1, noise=False, scaling=1.0)
    dataset = get_dataset(split_config)

    model: EncDecCTCModelBPE = nemo.collections.asr.models.EncDecCTCModelBPE.restore_from(restore_path="nemo_experiments/Speech_To_Text_Finetuning/savefile.nemo")
    audio = dataset[0]["audio"]["array"]
    result = model.transcribe(audio=audio, timestamps=True)

    print(result[0].text)

def construct_datasets():
    # get BC with unique audio files
    grid_bc_save_dataset_with_unique_audio_samples()

    # get grid with noise added to audio files (and not via transformation)
    grid_with_noise = "datasets/grid_with_noise"
    shutil.copytree(src="datasets/grid", dst=grid_with_noise)
    shutil.rmtree(Path(grid_with_noise)/"saved_dataset")

    override_noised_dataset_as_files(target_folder=grid_with_noise)
    remove_bc_samples_from_grid_dataset(source=grid_with_noise, dest="datasets/grid_with_noise_without_bc_sentences")

    #calculate_and_save_stoi_for_bc()


def print_snr_count():

    print("datasets/grid_bc_unique_audios:")
    dataset = get_dataset(DataSplitConfig(dataset_type='grid_bc', path=Path("datasets/grid_bc_unique_audios"), start=0, end=1.,noise=False, scaling=1.0))
    print(len(dataset))
    print(Counter(dataset["snr_db"]))

    print("avsec2_enhanced:")
    dataset = get_dataset(DataSplitConfig(dataset_type='avsec2_enhanced', path=None,start=0, end=1., noise=False, scaling=1.0))
    print(len(dataset))

    sentence_len = []
    for o in tqdm(dataset["audio"]):
        sentence_len.append(len(o["array"])/16_000)
    print("average_len:", np.mean(sentence_len))

    print("default grid:")
    dataset = get_dataset(DataSplitConfig(dataset_type='grid', path=None, start=0, end=1., noise=False, scaling=1.0))
    print(len(dataset))


import nemo
from nemo.collections.asr.models.ctc_bpe_models import EncDecCTCModelBPE
from utils.ResultManager import get_results_dir


if __name__ == '__main__':
    # import pandas as pd
    # path = PROJECT_ROOT/"inferences/grid_bc_temp0.25_turbo_v4/"
    # config: InferenceConfig = load_config(path/"config.yaml")
    #
    # grouped_df = pd.read_pickle(path/"results_full_vocab"/"df_grouped.pkl")
    # build_predictors(df=grouped_df, metrics_list=[["mtd_var"]],
    #                  output_path=get_results_dir(config.output_path) / "results_full_vocab" / "plots")



    # dataset = get_dataset(DataSplitConfig(dataset_type='avsec2_enhanced', path=None,start=0, end=1., noise=False, scaling=1.0))
    # arr = []
    # for sample in tqdm(dataset):
    #     audio = sample["audio"]["array"]
    #
    #     len_in_seconds = len(audio)/16_000
    #     arr.append(len_in_seconds)
    #
    # print(f"{np.mean(arr) = }")
    print_snr_count()


