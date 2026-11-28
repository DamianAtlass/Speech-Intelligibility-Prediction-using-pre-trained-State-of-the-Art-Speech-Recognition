from abc import abstractmethod

import numpy as np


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
