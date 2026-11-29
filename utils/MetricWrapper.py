import numpy as np
import pandas as pd
import torch

from utils.variables import grid_kw_labels, grid_kw_vocab, grid_kw_indexes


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

        offset = reference_alignments[0]["start"]# if add_offset else 0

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
