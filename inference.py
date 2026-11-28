from tqdm import tqdm
import torch
import sip_whisper
from datasets import Dataset, DatasetDict

from utils.evaluate_utils import ref_alignments_to_seconds_and_rm_non_words
from utils.KeywordGetter import KeywordGetter
from utils.new_config_dataclass import InferenceConfig
from utils.dataset_utils import has_even_snrs, even_out_snrs
from utils.whisper_tokenizer import text_to_token

from typing import Any, cast
import json
from pathlib import Path
import logging
from utils.models_utils import load_model
from torch.utils.data import DataLoader
from math import ceil
from dataclasses import asdict
import numpy as np

from utils.variables import *
from utils.werpy_utils import normalize

from utils.parakeet_utils import get_collate_fn
from nemo.collections.asr.models.ctc_bpe_models import EncDecCTCModelBPE
logger = logging.getLogger(__name__)

def create_filename(
        dataset_type: str, sample: dict,
        run: int|None,
        forced_alignment: bool,
        forced_alignment_options: dict | None,
        fa_avsec_id: str = None) -> str:
    audio_path = Path(sample["audio_path"]) if "audio_path" in sample.keys() else None
    l = []

    if forced_alignment:
        if forced_alignment_options is None:
            l.append("forced_alignment-None")
        else:
            if dataset_type=="grid_bc":
                word: str = forced_alignment_options["focus"]["token_or_id"].strip()
                for idx, values in zip([1,3,4], grid_kw_vocab.values()):
                    if word not in values:
                        continue
                    kw_idx = idx
                    word_idx = values.index(word)

                assert isinstance(kw_idx, int)
                assert isinstance(word_idx, int)
                l.append(f"forced_alignment-{kw_idx}-{word_idx}")
            else:
                l.append(f"forced_alignment-{fa_avsec_id}")

    match dataset_type:
        case "grid_bc":
            snr_str = f"{"m" if int(sample["snr_db"]) < 0 else ""}{abs(int(sample["snr_db"]))}"
            l.append(f"SNR{snr_str}")
            l.append(f"l{sample["listener"]}")
            l.append(f"s{sample["speaker"]}")
            tail = f"{audio_path.stem.split("_")[1]}"
        case "grid":
            l.append(f"s{sample["speaker"]}")
            tail = audio_path.stem
        case "libri":
            tail = sample["id"]
        case "avsec2_enhanced":
            snr_str = f"{"m" if float(sample["snr_db"]) < 0 else ""}{abs(float(sample["snr_db"]))}"
            l.append(f"SNR{snr_str}")
            tail = sample["sample_ID"]
        case _:
            raise RuntimeError("Unknown dataset type")
    if run is not None:
        l.append(f"run{run}")

    l.append(tail)
    filename = "_".join(l)
    return filename

class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, torch.Tensor):
            return obj.item()
        return super(NpEncoder, self).default(obj)

def save_result(sample_dict: dict,
                result: dict,
                result_data_file_path: Path,
                counter: int,
                seperator: bool = True
                ) -> dict:
    """
    Args:
        sample_dict: dict of the sample (i.e. item of a dataset (or subset))
        result: Resulting dict of the transcription. Might need to be transformed before.
        result_data_file_path:
        counter:
        seperator: print/log a separating line

    Returns:
    """
    if result_data_file_path.exists(): raise FileExistsError
    sample_dict.pop("audio")
    sample_dict["prediction_result"] = result

    logger.info(f"Save result data for sample [{counter}] to {result_data_file_path.relative_to(Path.cwd())}")

    with open(result_data_file_path, 'w') as f:
        json.dump(sample_dict, f, indent=4, cls=NpEncoder)

    if seperator: logger.info("--------------------")
    return sample_dict

def inference_loop_whisper(config: InferenceConfig, model: Any, dataset: Dataset, device: torch.device) -> None:
    """
    Perform inference on a batch of data to collect the results and certain internal values. Saves it locally file by file.
    config: InferenceConfig
    model: something like torch.nn.Module
    dataset: Dataset
    device: torch.device

    Returns: None
    """

    #dataset  = dataset.filter(lambda x: int(x["snr_db"]) in [-4,0,6])
    #dataset  = dataset.filter(lambda x: int(x["listener"]) <=5)

    if config.forced_alignment and not config.word_timestamps:
        raise RuntimeError("Need timestamps for forced alignment!")
    if config.temperature!=0 and config.beam_size!=1:
        raise ValueError("Beamsize would be overridden for temperature !=1!")

    exception_log: list[int] = []
    with torch.inference_mode():
        num_total_transciptions = len(dataset) * config.runs_per_sample
        with tqdm(total=num_total_transciptions, smoothing=0) as pbar:
            counter = 0
            for idx_sample, sample in enumerate(dataset):
                for run in range(config.runs_per_sample):
                    logger.info(f"Transcribe {sample["audio_path"] if "audio_path" in sample.keys() else sample["id"]} (#{idx_sample}) "
                                f"{f"(run: {run})" if config.runs_per_sample > 1 else ""} ...")
                    if config.forced_alignment:
                        if config.data.test_split.dataset_type in ["grid_bc", "grid"]:
                            inference_whisper_with_forced_alignment_grid(model, config, sample, device, run, counter)
                        else:
                            inference_whisper_with_forced_alignment_avsec(model, config, sample, device, run, counter)

                    else:
                        inference_whisper(model, config, sample, device, run, counter)

                    pbar.update(1)
                    counter+=1

    if len(exception_log) == 0:
        logger.info("No exceptions occured.")
    else:
        logger.critical(f"{len(exception_log)} exceptions occured! ({round(len(exception_log)/num_total_transciptions, 3)*100}%)")
        logger.critical(f"Bad transcriptions at counter= {exception_log}")

def inference_whisper(model,
                      config: InferenceConfig,
                      sample: dict,
                      device: torch.device,
                      run: int,
                      counter: int,
                      forced_alignment_options: dict|None = None,
                      fa_avsec_id: str = None,
                      ) -> dict:

    audio_array = torch.tensor(sample["audio"]["array"]).to(device)
    audio_array = sip_whisper.pad_or_trim(audio_array)

    options = {
        "model": model,
        "audio": audio_array,
        "fp16": False,
        "beam_size": config.beam_size,
        "temperature": config.temperature,
        "extract_logprobs": config.extract_logprobs,
        "word_timestamps": config.word_timestamps,
        "condition_on_previous_text": False,
        "language": "en",
        "break_after_first_segment": False if config.model.path is None else True,  # only with trained models
        "subword_timestamps": config.subword_timestamps,
        "merge_punctuations": config.merge_punctuations,
        "forced_alignment_options": None if forced_alignment_options is None else forced_alignment_options.copy()
    }

    # results will not be equal (therefore not deterministic) if temperature=!0.0, bc of stochastic sampling
    #  https://github.com/openai/whisper/discussions/81

    file_name = create_filename(
        dataset_type=config.data.test_split.dataset_type,
        sample=sample,
        run=run if config.runs_per_sample > 1 else None,
        forced_alignment=config.forced_alignment,
        forced_alignment_options=forced_alignment_options,
        fa_avsec_id=fa_avsec_id)

    logprob_file_path = config.output_path / "logprobs" / f"{file_name}.pt"
    result_data_file_path = config.output_path / "data" / f"{file_name}.json"

    # some avsec samples are already transcribed, bc they appear multiple times in the dataset
    if not logprob_file_path.exists():
        result: dict = sip_whisper.transcribe(**options)
    else:
        with open(result_data_file_path) as f:
            result = json.load(f)
            result = result["prediction_result"]


    if config.extract_logprobs and not logprob_file_path.exists():
        extracted_logprobs = result.pop("extracted_logprobs")
        tokens = [x for s in result["segments"] for x in s["tokens"]]
        assert len(tokens) == (
            0 if extracted_logprobs is None else extracted_logprobs.shape[0]), "Missmatch of logprob and token length"

        if extracted_logprobs is not None:
            if logprob_file_path.exists(): raise FileExistsError
            logger.info(f"Save logprobs to {logprob_file_path}")
            torch.save(extracted_logprobs, logprob_file_path)
            result["logprobs_path"] = str(logprob_file_path.relative_to(Path.cwd()))

        else:
            result["logprobs_path"] = ""
            logger.info("No logprobs to save.")

    if config.forced_alignment:
        sample.update({"varrying_transcription_options": {"forced_alignment_options": forced_alignment_options}})

    if config.runs_per_sample > 1:
        sample.update({"varrying_transcription_options": {"run": run}})

    result_data = save_result(sample.copy(), result, get_non_existent_path(result_data_file_path), counter, True)

    return result_data

def inference_whisper_with_forced_alignment_grid(
        model,
        config: InferenceConfig,
        sample: dict,
        device: torch.device,
        run: int,
        counter: int,):

    # regular run:
    regular_run_data = inference_whisper(model, config, sample, device, run, counter)
    #############################################
    #############################################
    keywords, kw_token_idx = get_kw_dirty(
        regular_run_data,
        apply_offset=config.model.name=="whisper",
        get_kw_from_fixed_index=config.forced_alignment_get_kw_from_fixed_index
    )

    keywords_norm = [None if k is None else normalize([k])[0] for k in keywords]
    keywords_in_regular_transcript = 0

    keywords_in_regular_transcript = sum(1 for i, v in enumerate(list(grid_kw_vocab.values())) if keywords_norm[i] in v)
    expected_length = len(grid_all_keywords) - keywords_in_regular_transcript
    counter_fa = 0
    tokens = regular_run_data["prediction_result"]["tokens_with_timestamps"][1:]
    default_alignment = {i:t for i,t in enumerate(tokens)}

    for i, kw_label in enumerate(grid_kw_labels):
        kw_pos: int = kw_token_idx[i]
        if kw_pos is None:
            logger.info("Keyword position is None")
            continue
        kw_for_forced_alignment = grid_kw_vocab[kw_label].copy()
        if keywords_norm[i] in kw_for_forced_alignment:
            kw_for_forced_alignment.remove(keywords_norm[i])

        for kw in kw_for_forced_alignment:
            kw_token = " " + kw
            focus = {"position": kw_pos, "token_or_id": kw_token}

            if config.forced_alignment == "other_tokens_loose":
                forced_alignment_options = {
                    "stop_after_alignment": False,
                    "focus": focus,
                    "alignments": {kw_pos: kw_token},
                 }
            elif config.forced_alignment == "other_tokens_fixed":
                forced_alignment_options = {
                    "stop_after_alignment": True,
                    "focus": focus,
                    "alignments": default_alignment.copy(),
                }
                forced_alignment_options["alignments"][kw_pos] = kw_token
            else:
                raise ValueError
            counter_fa+=1
            logger.info(f"{forced_alignment_options = } ({counter_fa}/{expected_length})")
            inference_whisper(model, config, sample, device, run, counter, forced_alignment_options)
    if not config.forced_alignment_get_kw_from_fixed_index:
        assert expected_length == counter_fa


def inference_whisper_with_forced_alignment_avsec(
        model,
        config: InferenceConfig,
        sample: dict,
        device: torch.device,
        run: int,
        counter: int,):


    regular_run_data = inference_whisper(model, config, sample, device, run, counter)
    if regular_run_data["prediction_result"]["text"] == "":
        return

    words_in_transcript: list[str] = []
    for segment in regular_run_data["prediction_result"]["segments"]:
            for w in segment["words"]:
                words_in_transcript.append(normalize([w["word"]], apply_numbers_to_words=False, apply_separate_numbers_from_letter=False)[0])

    target_word: str = regular_run_data["target_word"]
    alternatives: list[str] = regular_run_data["alt"][:-1]

    #############################################
    #############################################
    keyword: str
    keyword_idx: int
    keyword, keyword_idx = get_target_word_avsec_dirty(regular_run_data) # is stripped
    keyword = normalize([keyword], apply_numbers_to_words=False, apply_separate_numbers_from_letter=False)[0]

    keywords_in_regular_transcript: int = 1 if target_word in words_in_transcript else 0
    expected_length: int = len(set([target_word, *alternatives])) - keywords_in_regular_transcript
    assert 3 <= expected_length <= 5

    tokens_per_word: list[list[int]] = []
    for segment in regular_run_data["prediction_result"]["segments"]:
        tokens_per_word.extend([o["tokens"] for o in segment["words"]])

    start: int = sum([len(o) for o in tokens_per_word[:keyword_idx]])

    forced_alignment_list: list[dict] = [{
        "id": "t",
        "tokens": text_to_token(s=f" {target_word}"),
        "word": f" {target_word}",
        "skip": target_word == keyword,
    }]

    for i in range(len(alternatives)):
        forced_alignment_list.append({
            "id": f"alt_{i+1}",
            "tokens": text_to_token(s=f" {alternatives[i]}"),
            "word": f" {alternatives[i]}",
            "skip": alternatives[i] == target_word
        })

    counter_fa=0

    for d in forced_alignment_list:
        if d["skip"]:
            continue #skip target word if in the alternatives

        focus = {"position": keyword_idx, "token_or_id": d["word"]} # position as WORD
        forced_tokens: list = d["tokens"]

        if config.forced_alignment == "other_tokens_loose":
            forced_alignment_options = {
                "stop_after_alignment": False,
                "focus": focus,
                "alignments": {start+i: token for i, token in enumerate(forced_tokens)},
             }
        elif config.forced_alignment == "other_tokens_fixed":
            forced_alignment_options = {
                "stop_after_alignment": True,
                "focus": focus,
            }
            alignments = tokens_per_word.copy()
            alignments[keyword_idx] = forced_tokens
            forced_alignment_options["alignments"] = double_list_to_dict(alignments)
        else:
            raise ValueError(f"{config.forced_alignment} is not a valid dispersion flavor!")

        counter_fa+=1
        logger.info(f"{forced_alignment_options = } ({counter_fa}/{expected_length})")
        inference_whisper(model, config, sample, device, run, counter, forced_alignment_options, fa_avsec_id=d["id"])

    assert expected_length == counter_fa


def get_kw_dirty(
        data: dict,
        apply_offset: bool,
        get_kw_from_fixed_index: bool = False
) -> tuple[list[str|None], list[list[int] | None]]:
    """
    Uses the same workflow as in evaluate_utils.py to get the right kw positions / tokens.
    """
    decoded_tokens_with_timestamps = data["prediction_result"]["decoded_tokens_with_timestamps"]
    no_timestamp_idx = ["<|" not in t and "|>" not in t for t in decoded_tokens_with_timestamps]
    decoded_tokens_without_timestamp_tokens = [t for t, b in zip(decoded_tokens_with_timestamps, no_timestamp_idx) if b]
    del decoded_tokens_with_timestamps, no_timestamp_idx

    ref_alignments = [{"start": a[0], "end": a[1], "word": a[2]} for a in data["alignment"]]
    ref_alignments: list[dict] = ref_alignments_to_seconds_and_rm_non_words(ref_alignments)

    transcript_alignment = []
    for s in data["prediction_result"]["segments"]:
        transcript_alignment.extend(s["words"])
    for o in transcript_alignment:
        o["word"] = normalize([o["word"]], apply_separate_numbers_from_letter=False, apply_werpy_normalize=False, )[0]


    if get_kw_from_fixed_index:
        kw_word_idx_list:list[int|None] = KeywordGetter.get_kw_by_index(
            reference=data["sentence"].split(),
            words=[w["word"] for w in transcript_alignment],
            return_idx=True)
    else:
        kw_word_idx_list = KeywordGetter.get_kw_idx_through_time_alignments(
            reference_alignments=ref_alignments,
            transcript_alignments=transcript_alignment,
            apply_offset=apply_offset)

    # assume this all works with a finetuned model and dont care about exceptions with default models
    keywords = [(None if o is None else decoded_tokens_without_timestamp_tokens[o]) for o in kw_word_idx_list]
    return keywords, kw_word_idx_list

def get_target_word_avsec_dirty(data: dict) -> tuple[str, int]:
    """
    results are both of len 1
    Args:
        data:

    Returns:

    """
    transcript_alignment = []
    for s in data["prediction_result"]["segments"]:
        transcript_alignment.extend(s["words"])
    for o in transcript_alignment:
        o["word"] = normalize([o["word"]], apply_separate_numbers_from_letter=False, apply_werpy_normalize=False)[0]

    target_word = data["target_word"]

    target_kw_idx: int = KeywordGetter.get_kw_using_phonetic_similarity(
        reference_kw=[target_word],
        transcript=[o["word"] for o in transcript_alignment],
        return_idx=True,
    )[0]

    # assume this all works with a finetuned model and dont care about exceptions with default models
    detected_target_word = transcript_alignment[target_kw_idx]["word"].strip()
    return detected_target_word, target_kw_idx

def inference_parekeet(config: InferenceConfig, model: EncDecCTCModelBPE, dataset: Dataset, device: torch.device) -> None:
    with torch.inference_mode():
        batch_size = 20
        counter = 0

        print("enter parakeet inference")
        with tqdm(total=len(dataset), smoothing=0) as pbar:
            prev = 0
            for i in range(ceil(len(dataset) / batch_size)):
                start_idx = i * batch_size
                end_idx = min((i + 1) * batch_size, len(dataset))
                subset = dataset.select(range(start_idx, end_idx))

                dataloader = DataLoader(subset, batch_size=batch_size, collate_fn=get_collate_fn(device))
                print("batch inference...")
                transcriptions = model.transcribe(
                    audio=dataloader,
                    timestamps=config.word_timestamps,
                    verbose=False,
                    return_hypotheses=True
                )
                for sample, result in zip(subset, transcriptions):
                    result = asdict(result)

                    # T O D O needs for loop for runs
                    result_file_name = create_filename(config.data.test_split.dataset_type, sample, None, False, None)

                    result_data_file_path = config.output_path / "data" / f"{result_file_name}.json"

                    logprobs_file_path = config.output_path / "logprobs" / f"{result_file_name}.pt"

                    if config.data.test_split.dataset_type == "avsec2_enhanced":
                        result_data_file_path = get_non_existent_path(result_data_file_path)
                        logprobs_file_path = get_non_existent_path(logprobs_file_path)

                    if logprobs_file_path.exists():
                        raise FileExistsError
                    torch.save(result.pop("y_sequence"), logprobs_file_path)
                    result.pop("alignments") # same as y_sequence for ctc-0.6b

                    result["logprobs_path"] = str(logprobs_file_path.relative_to(Path.cwd()))

                    result["score"] = result["score"].item()

                    save_result(sample_dict=dict(sample),
                                result=result,
                                result_data_file_path=result_data_file_path,
                                counter=counter,
                                seperator=False)
                    counter+=1

                pbar.update(end_idx - prev)
                prev = end_idx

def inference(config: InferenceConfig, dataset: DatasetDict, device: torch.device) -> None:
    if config.extract_logprobs:
        (config.output_path/"logprobs").mkdir(exist_ok=config.debug)
    (config.output_path / "data").mkdir(exist_ok=config.debug)

    model = load_model(config, device)
    test_set: Dataset = dataset["test"]
    if config.data.test_split.dataset_type == "grid_bc":
        if not has_even_snrs(test_set):
            test_set = even_out_snrs(test_set)

    test_set = test_set.add_column("internal_sample_id", list(range(len(test_set))))

    #test_set = test_set.filter(lambda sample: sample["snr_db"]=="-14")
    if config.model.name =="whisper":
        inference_loop_whisper(config, model, test_set, device)
    elif config.model.name =="parakeet":
        inference_parekeet(config, model, test_set, device)
    else:
        raise NotImplementedError
    print()

def get_non_existent_path(path: Path) -> Path:
    n = 1
    tmp = path
    while tmp.exists():
        tmp = path.parent / f"{path.stem}_{n}{path.suffix}"
        n+=1
    return tmp

def double_list_to_dict(lists) -> dict:
    return {
        i: value
        for i, value in enumerate(
            element for sublist in lists for element in sublist
        )
}
if __name__ == '__main__':
    pass