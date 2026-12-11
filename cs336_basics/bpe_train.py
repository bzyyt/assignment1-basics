import heapq
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import BinaryIO

import regex

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
PAT_compiled = regex.compile(PAT)


def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))


def work(filepath, boundaries, long, special_tokens):
    with open(filepath, mode="rb") as f:
        f.seek(boundaries)
        if special_tokens:
            sorted_special_tokens = sorted(special_tokens, key=len, reverse=True)
            special_tokens_regex = "|".join(map(regex.escape, sorted_special_tokens))
            special_tokens_regex_compiled = regex.compile(special_tokens_regex)
            parts = special_tokens_regex_compiled.split(f.read(long).decode("utf-8"))
        else:
            parts = [f.read(long).decode("utf-8")]

    vocab_temp: dict[bytes, int] = defaultdict(int)  # 每个词的出现次数
    for part in parts:
        for match in PAT_compiled.finditer(part):
            vocab_temp[bytes(match.group(0), encoding="utf-8")] += 1
    return vocab_temp


class Pair:
    def __init__(self, pair_bytes: tuple[bytes, bytes], count: int):
        self.pair_bytes = pair_bytes
        self.count = count

    def __lt__(self, other):
        if self.count == other.count:
            return self.pair_bytes > other.pair_bytes
        return self.count > other.count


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

    # 多线程
    with open(input_path, mode="rb") as f:
        num_processes = 128
        boundaries = find_chunk_boundaries(f, num_processes, b"<|endoftext|>")
        longs = [b - a for a, b in zip(boundaries, boundaries[1:])]
        # The following is a serial implementation, but you can parallelize this
        # by sending each start/end pair to a set of processes.

    with ProcessPoolExecutor() as executor:
        futures = [executor.submit(work, input_path, u, v, special_tokens) for u, v in zip(boundaries, longs)]
        vocab_temp: Counter[bytes] = Counter()
        for future in as_completed(futures):
            temp = future.result()
            vocab_temp.update(temp)

    # # 单线程
    # # 文件内容
    # with open(input_path, mode="r", encoding="utf-8") as f:
    #     if special_tokens:
    #         sorted_special_tokens = sorted(special_tokens, key=len, reverse=True)
    #         special_tokens_regex = "|".join(map(regex.escape, sorted_special_tokens))
    #         special_tokens_regex_compiled = regex.compile(special_tokens_regex)
    #         parts = special_tokens_regex_compiled.split(f.read())
    #     else:
    #         parts = [f.read()]

    # vocab_temp: dict[bytes, int] = defaultdict(int)  # 每个词的出现次数
    # for part in parts:
    #     for match in PAT_compiled.finditer(part):
    #         vocab_temp[bytes(match.group(0), encoding="utf-8")] += 1

    num_counts = list(vocab_temp.values())
    word_counts = [[bytes([b]) for b in word] for word in vocab_temp]
    # 索引每个pair出现在哪些词里面
    pair_index: dict[tuple[bytes, bytes], set[int]] = defaultdict(set)
    pair_num: dict[tuple[bytes, bytes], int] = defaultdict(int)
    pair_num_heap: list[Pair] = []
    for i, word in enumerate(word_counts):
        if len(word) > 1:
            for j in range(len(word) - 1):
                pair_index[(word[j], word[j + 1])].add(i)
                pair_num[(word[j], word[j + 1])] += num_counts[i]
    for pair_word, num in pair_num.items():
        pair_num_heap.append(Pair(pair_word, num))
    heapq.heapify(pair_num_heap)
    # BPE合并
    merge: list[tuple[bytes, bytes]] = []
    while num_vocab < vocab_size:
        if not pair_num:
            break
        while pair_num_heap[0].count != pair_num.get(pair_num_heap[0].pair_bytes, None):
            heapq.heappop(pair_num_heap)
            if not pair_num_heap:
                break
        if not pair_num_heap:
            break
        key = pair_num_heap[0].pair_bytes
        heapq.heappop(pair_num_heap)
        # key = max(pair_num, key=lambda k: (pair_num[k], k))
        merge.append(key)
        vocab.update({num_vocab: key[0] + key[1]})
        num_vocab += 1
        change_pair: set[tuple[bytes, bytes]] = set()
        for word_index in pair_index[key]:
            word = word_counts[word_index]
            value = num_counts[word_index]
            new_word: list[bytes] = []
            i = 0
            while i < len(word) - 1:
                if (word[i], word[i + 1]) == key:
                    bytes_key = key[0] + key[1]
                    if i > 0:
                        pair_num[(new_word[-1], word[i])] -= value
                        change_pair.add((new_word[-1], word[i]))
                        if pair_num[(new_word[-1], word[i])] == 0:
                            pair_num.pop((new_word[-1], word[i]))
                            pair_index.pop((new_word[-1], word[i]), None)
                        pair_num[(new_word[-1], bytes_key)] += value
                        change_pair.add((new_word[-1], bytes_key))
                    if i < len(word) - 2:
                        pair_num[(word[i + 1], word[i + 2])] -= value
                        change_pair.add((word[i + 1], word[i + 2]))
                        if pair_num[(word[i + 1], word[i + 2])] == 0:
                            pair_num.pop((word[i + 1], word[i + 2]))
                            pair_index.pop((word[i + 1], word[i + 2]), None)
                        pair_num[(bytes_key, word[i + 2])] += value
                        change_pair.add((bytes_key, word[i + 2]))
                    new_word.append(bytes_key)
                    i += 1
                else:
                    new_word.append(word[i])
                i += 1
            if i < len(word):
                new_word.append(word[i])
            if len(new_word) > 0:
                for j in range(len(new_word) - 1):
                    pair_index[(new_word[j], new_word[j + 1])].add(word_index)
            word_counts[word_index] = new_word
        pair_num.pop(key)
        pair_index.pop(key, None)
        for i in change_pair:
            if pair_num.get(i, None):
                heapq.heappush(pair_num_heap, Pair(i, pair_num[i]))
    return (vocab, merge)
