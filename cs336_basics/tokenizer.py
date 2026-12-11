import json
from collections.abc import Iterable, Iterator

import regex


class Tokenizer:
    PAT = regex.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")

    vocab: dict[int, bytes]
    merges: list[tuple[bytes, bytes]]
    revocab: dict[bytes, int]
    remerges: dict[tuple[bytes, bytes], int]
    special_tokens: list[str] | None = None
    set_special_tokens: set[str]
    special_tokens_regex_compiled: regex.Pattern[str] | None

    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            # If this integer isn't in our list of visually-representable
            # charcters, then map it to the next nice character (offset by 256)
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    characters = [chr(n) for n in cs]
    decode_dict = dict(zip(characters, bs))
    encode_dict = dict(zip(bs, characters))

    def __init__(
        self, vocab: dict[int, bytes], merges: list[tuple[bytes, bytes]], special_tokens: list[str] | None = None
    ):
        self.vocab = vocab.copy()
        self.merges = merges
        self.revocab = {k: v for v, k in vocab.items()}
        self.remerges = {item: index for index, item in enumerate(merges)}
        self.special_tokens = special_tokens
        self.set_special_tokens = set(special_tokens or [])
        if special_tokens:
            for word in special_tokens:
                bytes_word = bytes(word, encoding="utf-8")
                if bytes_word not in self.revocab:
                    index = len(self.revocab)
                    self.revocab[bytes_word] = index
                    self.vocab[index] = bytes_word
            sorted_special_tokens = sorted(special_tokens, key=len, reverse=True)
            special_tokens_regex = "(" + "|".join(map(regex.escape, sorted_special_tokens)) + ")"
            self.special_tokens_regex_compiled = regex.compile(special_tokens_regex)
        else:
            self.special_tokens_regex_compiled = None

    @classmethod
    def from_files(cls, vocab_filepath, merges_filepath, special_tokens=None):
        def str_to_bytes(str: str) -> bytes:
            return bytes([Tokenizer.decode_dict[v] for v in str])

        with open(vocab_filepath, mode="r", encoding="utf-8") as f:
            data: dict[str, int] = json.load(f)
            vocab = {v: str_to_bytes(k) for k, v in data.items()}
        with open(merges_filepath, mode="r", encoding="utf-8") as f:
            merges: list[tuple[bytes, bytes]] = []
            for line in f:
                cleaned_line = line.rstrip()
                if cleaned_line and len(cleaned_line.split(" ")) == 2:
                    merges.append(tuple(map(str_to_bytes, cleaned_line.split(" "))))
        return cls(vocab, merges, special_tokens)

    def save_files(self, vocab_filepath, merges_filepath):
        def bytes_to_str(by: bytes):
            return "".join([Tokenizer.encode_dict[v] for v in by])

        with open(vocab_filepath, "w", encoding="utf-8") as f:
            data = {bytes_to_str(v): k for k, v in self.vocab.items()}
            json.dump(data, f, ensure_ascii=False, indent=2)
        with open(merges_filepath, "w", encoding="utf-8") as f:
            data = [bytes_to_str(v[0]) + " " + bytes_to_str(v[1]) for v in self.merges]
            f.write("\n".join(data))

    def encode(self, text: str) -> list[int]:
        words_lists: list[str]
        if self.special_tokens_regex_compiled is not None:
            words_lists = self.special_tokens_regex_compiled.split(text)
        else:
            words_lists = [text]
        index_lists: list[int] = []
        for words in words_lists:
            if words:
                if words in self.set_special_tokens:
                    index_lists.append(self.revocab[bytes(words, encoding="utf-8")])
                else:
                    for m in self.PAT.finditer(words):
                        index_lists.extend(self._bpe_merge(m.group(0)))
        return index_lists

    def _bpe_merge(self, pre_word: str) -> list[int]:
        bytes_word = [bytes([v]) for v in bytes(pre_word, encoding="utf-8")]
        while len(bytes_word) > 1:
            min_num = len(self.remerges) + 1
            for i in range(len(bytes_word) - 1):
                pair_bytes = (bytes_word[i], bytes_word[i + 1])
                if pair_bytes in self.remerges:
                    min_num = min(min_num, self.remerges[pair_bytes])
            if min_num == len(self.remerges) + 1:
                break
            min_pair = self.merges[min_num]
            min_bytes = min_pair[0] + min_pair[1]
            temp_word: list[bytes] = []
            i = 0
            while i < len(bytes_word) - 1:
                if (bytes_word[i], bytes_word[i + 1]) == min_pair:
                    temp_word.append(min_bytes)
                    i += 1
                else:
                    temp_word.append(bytes_word[i])
                i += 1
            if i < len(bytes_word):
                temp_word.append(bytes_word[i])
            bytes_word = temp_word
        return [self.revocab[index] for index in bytes_word]

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for str in iterable:
            yield from self.encode(str)

    def decode(self, ids: list[int]) -> str:
        words = b"".join(self.vocab[i] for i in ids)
        return words.decode(encoding="utf-8", errors="replace")
