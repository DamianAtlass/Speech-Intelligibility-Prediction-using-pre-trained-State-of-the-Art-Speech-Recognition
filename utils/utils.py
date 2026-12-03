import whisper
import sip_whisper
import pandas as pd
import numpy as np

def download_models():
    for t in whisper.available_models():
        whisper.load_model(t)
        sip_whisper.load_model(t)

def wer_per_kw(references_kw, transcripts_kw) -> np.ndarray:
    assert isinstance(references_kw, list) or isinstance(references_kw, pd.Series) or isinstance(references_kw,np.ndarray)
    assert isinstance(references_kw, list) or isinstance(references_kw, pd.Series) or isinstance(references_kw,np.ndarray)
    assert len(list(references_kw)[0]) == len(list(transcripts_kw)[0])


    assert True if list(transcripts_kw)[0][0] is None else isinstance(list(transcripts_kw)[0][0], str), "This is not a keyword column!"
    num_keywords = len(list(references_kw)[0])
    results = []

    for i in range(num_keywords):
        ref_kw = [o[i] for o in references_kw]
        trans_kw = [o[i] for o in transcripts_kw]

        tmp = np.array([int(r != t) for r, t in zip(ref_kw, trans_kw)])  # != -> WER of a single word: equal results in 0)

        results.append(tmp)
    return np.array(results)
def wer_per_kw_mean(references_kw, transcripts_kw, avr_over_all_kw=True) -> list[float] | float:
    assert isinstance(references_kw, list) or isinstance(references_kw, pd.Series) or isinstance(references_kw, np.ndarray)
    assert isinstance(references_kw, list) or isinstance(references_kw, pd.Series) or isinstance(references_kw, np.ndarray)
    assert len(list(references_kw)[0]) == len(list(transcripts_kw)[0]), "sdsdf"

    num_keywords = len(list(references_kw)[0])
    results = wer_per_kw(references_kw, transcripts_kw)
    results = results.mean(axis=1)
    assert len(results) == num_keywords
    return np.mean(results).item() if avr_over_all_kw else list(results)

if __name__ == '__main__':
    pass