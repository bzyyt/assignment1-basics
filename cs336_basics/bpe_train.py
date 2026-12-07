import os
from collections import defaultdict

import regex


def train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    **kwargs,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    # 256个ascii字符
    vocab = {i: bytes([i]) for i in range(256)}
    # 特殊字符
    num_vocab: int = 256
    for j in special_tokens:
        vocab.update({num_vocab: bytes(j, encoding="utf-8")})
        num_vocab = num_vocab + 1
    # 文件内容
    with open(input_path, mode="r", encoding="utf-8") as f:
        if special_tokens:
            sorted_special_tokens = sorted(special_tokens, key=len, reverse=True)
            special_tokens_regex = "|".join(map(regex.escape, sorted_special_tokens))
            special_tokens_regex_compiled = regex.compile(special_tokens_regex)
            parts = special_tokens_regex_compiled.split(f.read())
        else:
            parts = [f.read()]
    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    PAT_compiled = regex.compile(PAT)

    vocab_temp: dict[bytes, int] = defaultdict(int)
    for part in parts:
        for match in PAT_compiled.finditer(part):
            vocab_temp[bytes(match.group(0), encoding="utf-8")] += 1
    word_counts = {tuple(bytes([x]) for x in k): v for k, v in vocab_temp.items()}
    # BPE合并
    merge: list[tuple[bytes, bytes]] = []
    while num_vocab < vocab_size:
        pair_num: dict[tuple[bytes, bytes], int] = defaultdict(int)
        for word, nums in word_counts.items():
            if len(word) > 1:
                for i in range(len(word) - 1):
                    pair_num[(word[i], word[i + 1])] += nums
        if not pair_num:
            break
        max_pair = max(pair_num, key=lambda k: (pair_num[k], k))
        merge.append(max_pair)
        max_token = max_pair[0] + max_pair[1]
        vocab.update({num_vocab: max_token})
        num_vocab += 1
        new_word_counts: dict[tuple[bytes, ...], int] = {}
        for word, nums in word_counts.items():
            if len(word) > 1:
                temp_word: list[bytes] = []
                i = 0
                while i < len(word) - 1:
                    if (word[i], word[i + 1]) == max_pair:
                        temp_word.append(max_token)
                        i += 1
                    else:
                        temp_word.append(word[i])
                    i += 1
                if i < len(word):
                    temp_word.append(word[i])
                new_word_counts.update({tuple(temp_word): nums})
            else:
                new_word_counts.update({word: nums})
        word_counts = new_word_counts
    return (vocab, merge)
