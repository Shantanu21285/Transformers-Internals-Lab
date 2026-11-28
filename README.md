# Transformer Internals Lab

## Week 1: Byte Pair Encoding (BPE) Tokenizer

A pure Python implementation of a Byte-Level Byte Pair Encoding (BPE) tokenizer from first principles, built without any external tokenizer libraries (such as `tiktoken` or Hugging Face `tokenizers`).

---

### Table of Contents
- [Background & Motivation](#background--motivation)
- [How It Works](#how-it-works)
- [Project Structure](#project-structure)
- [Features](#features)
- [Usage](#usage)
  - [Basic Mode](#basic-mode)
  - [Verbose Mode](#verbose-mode)
  - [Direct Text Input](#direct-text-input)
- [Training & Compression Stats](#training--compression-stats)

---

### Background & Motivation

Neural networks cannot natively read text—they operate purely on numbers and vectors. Traditional tokenization suffered from major drawbacks:
- **Word-level tokenization:** Out-of-vocabulary (OOV) errors on new words, slang, or typos; huge vocabulary size.
- **Character-level tokenization:** Extremely long sequences, leading to prohibitive attention computation costs ($O(N^2)$).

**Byte-Level BPE** solves both:
1. It begins with raw **UTF-8 bytes** (values `0` to `255`). Because any Unicode character, emoji, or language can be represented as bytes, there are **never any unknown (`<UNK>`) tokens**.
2. It iteratively merges the most frequently occurring adjacent byte pairs into new token IDs (`256`, `257`, ...), dynamically building up subwords and common words while keeping sequences compact.

---

### How It Works

1. **Pair Counting (`get_stats`)**: Scans the sequence of token IDs and counts the frequency of all adjacent pairs `(ids[i], ids[i+1])`.
2. **Merging (`merge`)**: Replaces occurrences of the most frequent pair with a newly assigned token ID.
3. **Training Loop (`train`)**: Repeats the count $\rightarrow$ find max $\rightarrow$ merge cycle for `NUM_MERGES` iterations.
4. **Encoding (`encode`)**: Converts new text to UTF-8 bytes and greedily applies the learned merge rules in training order.
5. **Decoding (`decode`)**: Reconstructs the raw byte stream from token IDs and decodes back to UTF-8 text.

---

### Project Structure

```
.
├── bpe.py          # Core BPE implementation (training, inference, caching, CLI)
├── corpus.txt      # Sample training corpus
├── bpe_model.pkl   # Serialized trained model (merges, vocab, corpus hash)
└── README.md       # Project documentation
```

---

### Features

- **Pure Python**: Zero external dependencies; uses only Python standard libraries (`os`, `pickle`, `hashlib`, `argparse`).
- **Smart Model Caching**: Saves trained parameters to `bpe_model.pkl`. On subsequent runs, it checks the SHA-256 hash of `corpus.txt`. If the corpus has not changed, it loads the cached model instantly. If the corpus has been modified, it automatically retrains.
- **CLI Options**:
  - Clean, minimal output by default.
  - `-v` / `--verbose` mode for detailed merge progression and compression analytics.
  - `-t` / `--text` flag to supply input text directly from the command line.

---

### Usage

#### Basic Mode (Interactive)
```bash
python3 bpe.py
```
**Example output:**
```text
TOKENIZER BPE Initializing...
Loaded trained model from bpe_model.pkl.

Please Enter your Input Text (press Enter for default):
> Transformers tokenize bytes into subwords.

RECEIVED Input Text: Transformers tokenize bytes into subwords.
TOKENIZER BPE Tokenizing...
Tokenized Output: [84, 114, 97, 110, 115, 102, 268, 109, 101, 114, 257, 274, 105, 122, 256, 98, 121, 266, 257, 259, 263, 32, 115, 117, 98, 119, 268, 100, 115, 46]
Decoded Output  : Transformers tokenize bytes into subwords.
```

#### Verbose Mode
Inspect each merge step, compression ratio, and verification check:
```bash
python3 bpe.py --verbose
```

#### Direct Text Input
```bash
python3 bpe.py --text "Deep learning models process tokens."
```

---

### Training & Compression Stats

On the provided `corpus.txt` (1,525 raw bytes), 20 BPE merges produce:

| Metric | Value |
| :--- | :--- |
| **Initial Byte Count** | 1,525 bytes |
| **Final Token Count** | 1,148 tokens |
| **Compression Ratio** | **1.33X** |
| **Target Vocabulary Size** | 276 tokens (256 bytes + 20 merges) |

**Sample Compounding Merges Observed:**
- `(105, 110) -> 259` (`'i'` + `'n'` $\rightarrow$ `'in'`)
- `(259, 103) -> 262` (`'in'` + `'g'` $\rightarrow$ `'ing'`)
- `(263, 271) -> 274` (`'to'` + `'ken'` $\rightarrow$ `'token'`)
