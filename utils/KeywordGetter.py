from utils.variables import grid_kw_vocab, grid_kw_indexes
from utils.wer_needleman_wunsch import _needlemann_wunsch

from panphon.distance import Distance
dist = Distance()

from phonemizer.backend import EspeakBackend
backend = EspeakBackend("en-us")
phonemize = backend.phonemize

class KeywordGetter:

    @staticmethod
    def get_kw_by_index(
            reference: list[str],
            words: list[str],
            return_idx=False) -> list[str|None]|list[int|None]:
        assert isinstance(reference, list)
        assert isinstance(words, list)
        assert len(reference) == 6

        keywords_index = [1, 3, 4]

        indexes: list[int|None] = []
        for i in keywords_index:
            if reference[i] in words: #check if correct word is on wrong position
                indexes.append(words.index(reference[i]))
            else:
                if len(words)-1>= i:
                    indexes.append(i)
                else:
                    indexes.append(None)

        if return_idx:
            return indexes
        else:
            return [None if i is None else words[i] for i in indexes]

    @staticmethod
    def get_kw_using_needle_man_wunsch_alignments(
            reference: list[str],
            transcript: list[str],
            return_idx=False) -> list[str] | list[int]:
        """
        Use alignment to return only the words at the keywords of string at the keyword indices. Input should be normalized and already split.
        """
        ref_keywords_index = [1, 3, 4]
        assert isinstance(reference, list), "reference must be a list!"
        assert isinstance(transcript, list), "string must be a list!"

        assert len(reference) == 6 # grid samples are 6-words-long
        ref_align, trans_align = _needlemann_wunsch(reference=reference, transcript=transcript)
        ref_aligned_indices = [ref_align.index(reference[i]) for i in ref_keywords_index]

        trans_keywords = [trans_align[i] for i in ref_aligned_indices]
        assert len(trans_keywords) <= 3
        if return_idx:
            trans_keywords_indices = find_ordered_indices(transcript, trans_keywords)
            if l:=trans_keywords_indices[len(trans_keywords_indices)-1]:
                assert l < len(transcript)# last index cannot be greater than length of original string
            return trans_keywords_indices

        return trans_keywords

    @staticmethod
    def get_kw_by_identity(
            reference_kw: list[str],
            transcript: list[str],
            return_idx=False) -> list[str|None]|list[int|None]:
        """
        Only return idx of correct keywords.
        """
        r = []
        for kw in reference_kw:
            if kw in transcript:
                r.append(transcript.index(kw) if return_idx else kw)
            else:
                r.append(None)

        rest = len(reference_kw) - len(r)
        r.extend([None for _ in range(rest)])
        return r

    @staticmethod
    def get_kw_using_mixed_approaches(
        reference_kw: list[str],
        transcript: list[str],
        return_idx=False) -> list[str]|list[int|None]:

        re = lambda x: transcript.index(x) if return_idx else x

        keywords_or_indices = []
        for kw, expected_kw_position, other_options in zip(reference_kw, [1,3,4], grid_kw_vocab.values()):
            if kw in transcript:
                keywords_or_indices.append(re(kw))
            else:
                added = False
                #check if kw_varient at expected position
                if len(transcript)>=expected_kw_position+1 and (word:=transcript[expected_kw_position]) in other_options:
                    keywords_or_indices.append(re(word))
                    continue

                # search kw option in whole transcript
                for word in transcript:
                    if word in other_options:
                        keywords_or_indices.append(re(word))
                        added = True
                        break
                if added:
                    continue
                else:
                    kw_phonemized = phonemize([kw])[0]
                    phonetic_transcript = phonemize(transcript)
                    distance = [dist.feature_edit_distance(source=kw_phonemized, target=o) for o in phonetic_transcript]

                    idx = distance.index(min(distance))
                    keywords_or_indices.append(idx if return_idx else transcript[idx])

        if return_idx:
            rest = len(reference_kw) - len(keywords_or_indices)
            keywords_or_indices.extend([None for _ in range(rest)])
        return keywords_or_indices

    @staticmethod
    def get_kw_using_phonetic_similarity(
        reference_kw: list[str],
        transcript: list[str],
        return_idx=False) -> list[str]|list[int|None]:
        error_threshold = float("inf")

        r = []
        for kw in reference_kw:
            if kw in transcript:
                r.append(transcript.index(kw) if return_idx else kw)
            else:
                kw_phonemized = phonemize([kw])[0]
                phonetic_transcript = phonemize(transcript)
                distance = [dist.feature_edit_distance(source=kw_phonemized, target=o) for o in phonetic_transcript]

                if min(distance) <= error_threshold:
                    idx = distance.index(min(distance))
                    r.append(idx if return_idx else transcript[idx])
                else:
                    raise RuntimeError("Should never reach here if error_threshold == inf")
                    r.append(None)

        if return_idx:
            rest = len(reference_kw) - len(r)
            r.extend([None for _ in range(rest)])
        return r

    @staticmethod
    def get_kw_by_accepting_other_options_from_vocab(
            reference_kw: list[str],
            transcript: list[str],
            return_idx=False) -> list[str] | list[int | None]:
        r = []
        for kw, other_options in zip(reference_kw, grid_kw_vocab.values()):
            if kw in transcript:
                r.append(transcript.index(kw) if return_idx else kw)
            else:
                added = False
                for o in other_options:
                    if o in transcript:
                        r.append(transcript.index(o) if return_idx else o)
                        added = True
                        break
                if added:
                    continue
                else:
                    r.append(None)

        if return_idx:
            rest = len(reference_kw) - len(r)
            r.extend([None for _ in range(rest)])
        return r

    @staticmethod
    def get_kw_idx_through_time_alignments(reference_alignments: list[dict],
                                           transcript_alignments: list[dict],
                                           apply_offset: bool,
                                           ) -> list[int|None]:

        offset = reference_alignments[0]["start"]# if apply_offset else 0
        assert len(reference_alignments) == 6

        kw_word_idx_list: list[int|None] = []
        for i in grid_kw_indexes:
            window_start = reference_alignments[i]["start"]
            window_end = reference_alignments[i]["end"]

            durations = []

            for word in transcript_alignments:
                s, e = float(word["start"])+offset, float(word["end"])+offset
                duration_in_window = max(0, min(window_end, e) - max(window_start, s))
                durations.append(duration_in_window)

            max_dur = max(durations, default=0)
            longest_word_in_window_idx = durations.index(max_dur) if len(durations) > 0 else None
            kw_word_idx_list.append(longest_word_in_window_idx if max_dur > 0 else None)
        assert len(kw_word_idx_list) == 3

        return kw_word_idx_list


def find_ordered_indices(transcript: list, keywords_to_find: list) -> list[int]:
    indices = []
    j = 0  # pointer for keywords

    assert [transcript.index(s) for s in keywords_to_find if s is not None] or True # no exception being thrown is assert enough

    for i, val in enumerate(transcript):
        if j < len(keywords_to_find):
            if keywords_to_find[j] is None:
                indices.append(None)
                j+=1
                continue

            if val == keywords_to_find[j]:
                indices.append(i)
                j += 1
                if j == len(keywords_to_find):
                    break
    rest = len(keywords_to_find) - len(indices)
    indices.extend([None for _ in range(rest)])
    assert len(indices) == len(keywords_to_find)
    return indices
