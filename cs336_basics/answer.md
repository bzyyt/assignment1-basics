# Assignment 1

## Problem (unicode1): Understanding Unicode (1 point)

### (a) What Unicode character does chr(0) return

返回一个空格

### (b) How does this character’s string representation (__repr__()) differ from its printed representation?

(b) 该字符的字符串表示形式（__repr__()）与其打印表示形式有何不同？

字符串表现形式是'\x00'

### (c) What happens when this character occurs in text? It may be helpful to play around with the following in your Python interpreter and see if it matches your expectations

(c) 当此字符出现在文本中时会发生什么？在 Python 解释器中尝试以下操作可能会有所帮助，看看它是否符合您的预期：

在文本中产生一个空格

## Problem (unicode2): Unicode Encodings (3 points)

### (a) What are some reasons to prefer training our tokenizer on UTF-8 encoded bytes, rather than UTF-16 or UTF-32? It may be helpful to compare the output of these encodings for various input strings

(a) 与 UTF-16 或 UTF-32 相比，有哪些理由更倾向于在 UTF-8 编码的字节上训练我们的分词器？比较这些编码对各种输入字符串的输出可能有所帮助。

utf-8输出的字节序列相较于utf-16与utf-32较短并且与ASCII兼容，utf-16与utf-32会输出大量的0x00字节，过于稀疏。

### (b) Consider the following (incorrect) function, which is intended to decode a UTF-8 byte string into a Unicode string. Why is this function incorrect? Provide an example of an input byte string that yields incorrect results

```python
def decode_utf8_bytes_to_str_wrong(bytestring:bytes): 
    return "".join([bytes([b]).decode("utf-8") for b in bytestring])
decode_utf8_bytes_to_str_wrong("hello".encode("utf-8")) 
```

```txt
'hello'
```

(b) 考虑以下（不正确的）函数，它旨在将 UTF-8 字节字符串解码为 Unicode 字符串。为什么这个函数不正确？提供一个产生错误结果的输入字节字符串示例。

这个函数对每一个单独的字节进行解码，而utf-8是边长编码，这样会导致非ASCII字符被错误解码

```txt
 decode_utf8_bytes_to_str_wrong("你好".encode("utf-8"))
Traceback (most recent call last):
  File "<stdin>", line 1, in <module>
  File "<stdin>", line 2, in decode_utf8_bytes_to_str_wrong
  File "<stdin>", line 2, in <listcomp>
UnicodeDecodeError: 'utf-8' codec can't decode byte 0xe4 in position 0: unexpected end of data
```

