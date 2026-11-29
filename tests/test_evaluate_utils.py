from utils.evaluate_utils import (remove_nan, avsec_wers_human_kw, even_out_snrs, has_even_snrs)
from utils.ResultManager import get_results_dir
from utils.MetricWrapper import MetricWrapper, LaptevGinsburgConfidence
from utils.KeywordGetter import KeywordGetter, find_ordered_indices
from dotenv import load_dotenv
load_dotenv() # needs to be before 'import torch' to control what gpu to use (since some libs chose automatically)!
import torch
import pytest
from pathlib import Path
import pandas as pd

@pytest.mark.parametrize(("transcript", "keywords_to_find", "outcome"), [
    ("a b c d", "b c", [1,2]),
    ("a b c d", "a b c d", [0, 1, 2, 3]),
    ("a b c d", "", []),
    ("a b b b c", "b b", [1,2]),
    ("b b b b", "b b b", [0, 1, 2]),
    ("b b b b", ["b", None, "b"], [0, None, 2]),
    ("b b b b", [None, "b", "b"], [None, 1, 2]),
    ("b b b b", ["b", "b", None], [0, 1, None]),
    ("b b b b", [None, "b", None], [None, 1, None]),
    ("b b b b", [None, None, None], [None, None, None]),
    ("b b b b", [None, None, None], [None, None, None]),
])
def test_find_ordered_indices(transcript, keywords_to_find, outcome):
    keywords_to_find = keywords_to_find.split() if isinstance(keywords_to_find, str) else keywords_to_find

    r = find_ordered_indices(transcript=transcript.split(), keywords_to_find=keywords_to_find)
    assert r == outcome

@pytest.mark.parametrize(("transcript", "keywords_to_find"), [
    ("a b c d", "a b c d E")
])
def test_find_ordered_indices_throw_exception(transcript, keywords_to_find):
    keywords_to_find = keywords_to_find.split() if isinstance(keywords_to_find, str) else keywords_to_find
    try:
        r = find_ordered_indices(transcript=transcript.split(), keywords_to_find=keywords_to_find)
        assert False
    except ValueError:
        assert True



@pytest.mark.parametrize(("ref", "string", "output"), [
    ("one two three four five six", "one two three four five six", ["two", "four", "five"]),
    ("one two three four five six", "one two three four", ["two", "four", None]),
    ("place red with j three again", "place red with j three again", ["red", "j", "three"]),
    ("one two three four five six", "two one three four six five", ["two", "four", "five"]),

])
def test_get_kw_by_index(ref, string, output):

    r = KeywordGetter.get_kw_by_index(ref.split(), string.split(), return_idx=False)
    assert r == output


@pytest.mark.parametrize(("transcript", "reference_kw", "result"), [
    ("one two three four five six", "two four five", ["two", "four", "five"]),
    ("one two three four five six", "A B C", [None, None, None]),
    ("one two three four", "two X four", ["two", None, "four"]),
])
def test_get_kw_by_identity(transcript, reference_kw, result: str):
     r = KeywordGetter.get_kw_by_identity(reference_kw=reference_kw.split(), transcript=transcript.split())
     assert result == r


@pytest.mark.parametrize(("transcript", "reference_kw", "result"), [
    ("one two three four five six", "two four five", [1,3,4]),
    ("one two three four five six", "A B C", [None, None, None]),
    ("one two three four", "two X four", [1, None, 3]),
    ("place red with j three again", "red j three", [1,3,4]),
    ("place red with j four again", "red j three", [1, 3, None]),
])
def test_get_kw_by_identity_with_return_idx(transcript, reference_kw, result: str):
    r = KeywordGetter.get_kw_by_identity(reference_kw=reference_kw.split(), transcript=transcript.split(), return_idx=True)
    assert result == r


@pytest.mark.parametrize(("reference", "string", "output"), [
    ("1 2 3 4 5 6", "2 4 5", ["2", "4", "5"]),
    ("1 2 3 4 5 6", "", [None, None, None]),
    ("11 22 33 44 55 66", "22 44 55", ["22", "44", "55"]),
    ("this is not a cool riddle", "is not a cool riddle", ["is", "a", "cool"]),
    ("so mean of you to just", "so mean of", ["mean", None, None]),
    ("so mean of you to just", "so mean of you", ["mean", "you", None]),
    ("1 2 3 4 5 6", "2 X 5", ["2", "X", "5"]),
    ('bin blue at r seven again', "its been blue its r seven again", ["blue", "r", "seven"]),
])
def test_get_kw_using_needle_man_wunsch_alignments(reference: str, string: str, output: str):
    keywords = KeywordGetter.get_kw_using_needle_man_wunsch_alignments(reference.split(), string.split())
    assert keywords == output

@pytest.mark.parametrize(("reference", "transcript", "output"), [
    ("1 2 3 4 5 6", "a a a a a a 1 2 3 4 5 6", [7, 9, 10]),
    ("1 2 3 4 5 6", "2 4 5", [0, 1, 2]),
    ("1 2 3 4 5 6", [], [None, None, None]),
    ("A C A B B B", "C A B B B", [0, 2, 3]),
    ("A B C D E F", "A B", [1, None, None]),
    ("A B C D E F", "B B", [0, None, None]),
    ("B B C D E F", "B B D E", [0, 2, 3]),
    ("1 2 3 4 5 6", "7 8 9 10 11 12", [1, 3, 4]),
])
def test_get_kw_using_needle_man_wunsch_alignments_with_return_idx(reference: str, transcript: str, output: str):
    transcript: list = transcript.split() if isinstance(transcript, str) else transcript

    keywords = KeywordGetter.get_kw_using_needle_man_wunsch_alignments(reference=reference.split(), transcript=transcript, return_idx=True)
    assert keywords == output

@pytest.mark.parametrize(("transcript", "reference_kw", "expected_output"), [
    ("one two three four five six", "two four five", ["two", "four", "five"]),
    ("one to three for five six", "two four five", ["to", "for", "five"]),
    ("one transformers three for five six", "two four five", ["three", "for", "five"]),
])
def test_get_kw_using_phonetic_similarity(transcript, reference_kw, expected_output):
    r = KeywordGetter.get_kw_using_phonetic_similarity(reference_kw=reference_kw.split(), transcript=transcript.split())
    assert expected_output == r

@pytest.mark.parametrize(("transcript", "reference_kw", "expected_output"), [
    ("one transformers three for five six", "two four five", [2, 3, 4]),
])
def test_get_kw_using_phonetic_similarity_with_return_idx(transcript, reference_kw, expected_output):
    r = KeywordGetter.get_kw_using_phonetic_similarity(reference_kw=reference_kw.split(), transcript=transcript.split(), return_idx=True)
    assert expected_output == r

@pytest.mark.parametrize(("transcript", "reference_kw", "expected_output"), [
    ("bin green at x eight now", "green x eight", ["green", "x", "eight"]),
    ("bin green at c eight now", "green x eight", ["green", "c", "eight"]),
    ("bin white at BOX BOX now", "green x eight", ["white", None, None]),
])
def test_get_wk_by_accepting_other_options_from_vocab(transcript, reference_kw, expected_output):
    r = KeywordGetter.get_kw_by_accepting_other_options_from_vocab(reference_kw=reference_kw.split(), transcript=transcript.split())
    assert expected_output == r

@pytest.mark.parametrize(("transcript", "reference_kw", "expected_output"), [
    ("bin green at c BOX now", "green x eight", [1, 3, None]),
])
def test_get_wk_by_accepting_other_options_from_vocab_with_return_index(transcript, reference_kw, expected_output):
    r = KeywordGetter.get_kw_by_accepting_other_options_from_vocab(reference_kw=reference_kw.split(), transcript=transcript.split(), return_idx=True)
    assert expected_output == r

@pytest.mark.parametrize(("x", "y", "x_exp", "y_exp"), [
    (torch.tensor([1, 2, 3, torch.nan]), torch.tensor([torch.nan, 2, 3, 4]), torch.tensor([2, 3]), torch.tensor([2, 3])),
        (torch.tensor([1, torch.nan]), torch.tensor([torch.nan, 2]), torch.tensor([]), torch.tensor([])),
    (torch.tensor([torch.nan, 2, 3, 4, 5]), torch.tensor([1, 9, 9, 9, 9]), torch.tensor([2, 3, 4, 5]), torch.tensor([9, 9, 9, 9])),
])
def test_remove_nan(x, y, x_exp, y_exp):
    x_out ,y_out = remove_nan(x,y)
    torch.equal(x_out, x_exp)
    assert torch.equal(y_out, y_exp)

def test_calculate_mtd():
    t = torch.range(0,14, 1)
    t = t.view(3, 5).T
    mtd = MetricWrapper.calculate_mtd(t)
    assert round(mtd, 5) == round(3**0.5, 5)

def test_new_entropy():
   t = torch.Tensor([0.1, 0.2, 0.1, 0.3, 0.1, 0.2])
   a = LaptevGinsburgConfidence.tsallis_entropy(t, 0.8)

   assert round(a.item(), 5) ==  2.04519

def test_exponentially_normalized_entropy_based_confidence():
    tmp = torch.full((51,), 1 / 51)
    assert 0 == LaptevGinsburgConfidence.exponentially_normalized_entropy_based_confidence(tmp, 0.3)

@pytest.mark.parametrize(("path", "expected_result", "expect_exception"), [
    ("inferences/delete_me", "results/delete_me", False),
    ("foo/delete_me", "NOTHING", True),
])
def test_get_results_dir(path:str, expected_result: str, expect_exception: bool):
    try:
        r = get_results_dir(Path(path))
        assert r == Path(expected_result)
    except ValueError:
        assert expect_exception, "Exception not expected"

@pytest.mark.parametrize(("target_word", "human_transcript", "alternatives", "result"), [
    ("hello", "hello", ["hello", "goodbye", "buona sera", "none"], 0),
    ("hello", "goodbye", ["hello", "goodbye", "buona sera", "none"], 1),
    ("baum", "none", ["hello", "goodbye", "buona sera", "none"], 0),
    ("baum", "buona sera", ["hello", "goodbye", "buona sera", "none"], 1),
])
#target_word: str, human_transcript: str, alternatives
def test_avsec_wers_human_kw(target_word: str, human_transcript: str, alternatives: list[str], result: int):
    r = avsec_wers_human_kw(target_word, human_transcript, alternatives)
    assert r == result


#target_word: str, human_transcript: str, alternatives
def test_avsec_wers_human_kw_exception():
    target_word = "hello"
    human_transcript = "XXXX"
    alternatives = ["hello", "goodbye", "buona sera", "none"]
    try:
        r = avsec_wers_human_kw(target_word, human_transcript, alternatives)
        assert False
    except ValueError:
        assert True


@pytest.mark.parametrize(("dictionary"), [
    {"snr": [1, 2, 3, 1, 2, 3],
     "audio_path": ["a", "b", "c", "d", "e", "f"]},
    {"snr": [1],
     "audio_path": ["a"]},
    {"snr": [1, 1, 2, 2, 3, 3, 3, 3],
         "audio_path": ["a", "b", "c", "d", "e", "f", "g", "h"]},
    {"snr": [1, 1, 1, 1, 1, 1, 1, 2],
         "audio_path": ["a", "b", "c", "d", "e", "f", "g", "h"]},
    {"snr": [1, 1, 1, 1, 1],
         "audio_path": ["a", "b", "c", "d", "e"]},
])
def test_even_out_snrs(dictionary: dict):
    df = pd.DataFrame(
        dictionary
    )

    n: int = df["snr"].value_counts().min()
    df = even_out_snrs(df)
    assert len(df) == len(df["snr"].unique()) * n


@pytest.mark.parametrize(("dictionary", "expected_snrs", "l"), [
    ({
        "snr": [1, 1, 2, 2, 1, 1],
        "audio_path": ["a", "a", "b", "b", "c", "c"],
        "value": [1, 2, 3, 4, 5, 6],
    }, [1,1], 4),
    ({
        "snr": [1, 1, 2, 2, 2,],
        "audio_path": ["a", "a", "b", "b", "b"],
        "value": [1, 2, 3, 4, 5],
    }, [1,1], 5),
])
def test_even_out_snrs_complex(dictionary: dict, expected_snrs: list, l: int):
    df = pd.DataFrame(
        dictionary
    )
    df = even_out_snrs(df)
    assert list(df.groupby("snr")["audio_path"].nunique()) == expected_snrs
    assert len(df) == l


@pytest.mark.parametrize(("dictionary", "expected_result"), [
    ({"snr": [1],
     "audio_path": ["a"]}, True),
    ({"snr": [1, 1],
     "audio_path": ["a", "b"]}, True),
    ({"snr": [1, 1, 2],
     "audio_path": ["a", "b", "c"]}, False),

    ({"snr": [1, 1, 2, 3],
      "audio_path": ["a", "a", "c", "d"]}, True),
    ({"snr": [1, 1, 2, 3, 3],
      "audio_path": ["a", "a", "c", "d", "e"]}, False),
])
def test_has_even_snrs(dictionary: dict, expected_result: bool):
    df = pd.DataFrame(dictionary)
    assert has_even_snrs(df) == expected_result


from utils.utils import wer_per_kw_mean

@pytest.mark.parametrize(("references_kw", "transcript_kw", "result"), [
    ([["one", "two", "three"]], [["one", "two", "three"]], [0,0,0]),
    ([["one", "two", "three"]], [["one", "two", "XXX"]], [0, 0, 1]),
    ([["one", "two", "three"]], [["XXX", "XXX", "XXX"]], [1, 1, 1]),

    ([["one", "two", "three"],
      ["one", "two", "three"]],
     [["one", "two", "three"],
      ["one", "two", "six"]], [0, 0, .5]),
])
def test_wer_per_kw_mean(references_kw, transcript_kw, result):
    r: list[float] = wer_per_kw_mean(references_kw, transcript_kw, avr_over_all_kw=False)

    assert r == result

def test_wer_per_kw_average_over_keywords_mean():
    r:float = wer_per_kw_mean([["one", "two", "three"]], [["one", "two", "XXX"]], avr_over_all_kw=True)
    assert round(r,2) == 0.33


from utils.utils import wer_per_kw
import numpy as np
@pytest.mark.parametrize(("references_kw", "transcript_kw", "result"), [
    ([["one", "two", "three"],
      ["one", "two", "three"]],
     [["one", "two", "three"],
      ["one", "two", "six"]], [[0,0], [0,0], [0,1]]),
])
def test_wer_per_kw(references_kw, transcript_kw, result):
    r: np.ndarray = wer_per_kw(references_kw, transcript_kw)

    assert np.all(r == np.array(result))