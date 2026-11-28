import os
import pickle
import hashlib
import argparse

# ==============================================================================
# Hyperparameters & Background
# ==============================================================================
# VOCAB_SIZE = 256 (base UTF-8 bytes) + NUM_MERGES.
# Trade-off:
#   - More merges = shorter token sequences, faster Transformer attention, but
#     larger embedding matrix and risk of undertrained rare tokens.
#   - Fewer merges = smaller vocabulary, but longer sequences (more compute).
# For our small corpus, 20 merges demonstrates the core pattern compression.
NUM_MERGES = 20
VOCAB_SIZE = 256 + NUM_MERGES
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_FILE = os.path.join(SCRIPT_DIR, "bpe_model.pkl")
CORPUS_FILE = os.path.join(SCRIPT_DIR, "corpus.txt")


# ==============================================================================
# Utilities & Caching
# ==============================================================================

def get_file_hash(filepath):
    """Computes SHA-256 hash of a file to detect any modifications."""
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        hasher.update(f.read())
    return hasher.hexdigest()


# ==============================================================================
# Training Phase
# ==============================================================================

def get_stats(ids):
    """
    Counts the frequency of every consecutive pair of token IDs.
    Returns: dict mapping (id1, id2) -> count
    """
    pair_stats = {}
    for i in range(len(ids) - 1):
        pair = (ids[i], ids[i + 1])
        pair_stats[pair] = pair_stats.get(pair, 0) + 1
    return pair_stats


def merge(ids, pair, new_id):
    """
    Replaces all occurrences of `pair` in `ids` with `new_id`.
    Note: We replace the pair with a newly minted ID (256, 257, ...),
    NOT by adding the integers together.
    """
    new_ids = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
            new_ids.append(new_id)
            i += 2
        else:
            new_ids.append(ids[i])
            i += 1
    return new_ids


def train(corpus_path=CORPUS_FILE, num_merges=NUM_MERGES, verbose=False):
    """
    Trains BPE on corpus text:
    Repeatedly finds the most frequent pair, merges it into a new token ID,
    records the merge rules, and calculates the compression ratio.
    """
    with open(corpus_path, "r", encoding="utf-8") as f:
        corpus = f.read()

    ids = list(corpus.encode("utf-8"))
    original_byte_count = len(ids)
    merges = {}

    if verbose:
        print(f"\n[Training] Starting BPE training with {original_byte_count} raw bytes...")
        print(f"[Training] Goal: {num_merges} merges -> Target vocab size: {256 + num_merges}\n")

    for i in range(num_merges):
        pair_stats = get_stats(ids)
        if not pair_stats:
            break

        best_pair = max(pair_stats, key=pair_stats.get)
        count = pair_stats[best_pair]

        if count < 2:
            if verbose:
                print(f"[Training] Stopped early at merge {i + 1}: no repeating pairs left.")
            break

        new_id = 256 + i
        ids = merge(ids, best_pair, new_id)
        merges[best_pair] = new_id

        if verbose:
            print(f"  Merge {i + 1:2d}/{num_merges}: {best_pair} -> {new_id} ({count} occurrences)")

    final_token_count = len(ids)
    compression_ratio = original_byte_count / final_token_count

    if verbose:
        print(f"\n[Training Complete]")
        print(f"  Original byte count : {original_byte_count}")
        print(f"  Final token count   : {final_token_count}")
        print(f"  Compression ratio   : {compression_ratio:.2f}X\n")

    return merges


# ==============================================================================
# Model Persistence (Load / Save)
# ==============================================================================

def load_or_train(corpus_path=CORPUS_FILE, model_path=MODEL_FILE, verbose=False):
    """
    Loads pre-trained tokenizer if available and corpus hasn't changed.
    Otherwise, trains from scratch and saves the model.
    """
    corpus_hash = get_file_hash(corpus_path)

    # Check if a saved model exists and is still valid
    if os.path.exists(model_path):
        try:
            with open(model_path, "rb") as f:
                checkpoint = pickle.load(f)

            if checkpoint.get("corpus_hash") == corpus_hash and checkpoint.get("num_merges") == NUM_MERGES:
                if verbose:
                    print(f"Loaded cached model from '{model_path}' (corpus hash matched).")
                else:
                    print(f"Loaded trained model from {model_path}.")
                return checkpoint["merges"], checkpoint["vocab"]
            else:
                if verbose:
                    print("Corpus modified or settings changed. Retraining model...")
        except Exception as e:
            if verbose:
                print(f"Cache read error ({e}). Retraining model...")

    # Otherwise, train and save
    print("Training BPE Model...")
    merges = train(corpus_path=corpus_path, num_merges=NUM_MERGES, verbose=verbose)
    vocab = build_vocab(merges)

    # Save checkpoint
    checkpoint = {
        "merges": merges,
        "vocab": vocab,
        "num_merges": NUM_MERGES,
        "corpus_hash": corpus_hash,
    }
    with open(model_path, "wb") as f:
        pickle.dump(checkpoint, f)

    if verbose:
        print(f"Saved trained model to '{model_path}'.")

    return merges, vocab


# ==============================================================================
# Inference Phase (Encode & Decode)
# ==============================================================================

def build_vocab(merges):
    """
    Builds the complete token ID -> bytes mapping.
    Starts with 0..255 mapping to raw bytes, then builds merged tokens.
    """
    vocab = {idx: bytes([idx]) for idx in range(256)}
    for (p0, p1), new_id in merges.items():
        vocab[new_id] = vocab[p0] + vocab[p1]
    return vocab


def decode(ids, vocab):
    """Converts a list of token IDs back into a UTF-8 string."""
    tokens_bytes = b"".join(vocab[idx] for idx in ids)
    return tokens_bytes.decode("utf-8", errors="replace")


def encode(text, merges):
    """
    Tokenizes a new string of text using the learned merge rules.
    Greedily applies merges in the order they were learned during training.
    """
    ids = list(text.encode("utf-8"))

    while len(ids) >= 2:
        pair_stats = get_stats(ids)

        # Pick the pair present in `merges` that was created earliest in training
        candidate_pair = min(
            pair_stats.keys(),
            key=lambda p: merges.get(p, float("inf"))
        )

        if candidate_pair not in merges:
            break

        new_id = merges[candidate_pair]
        ids = merge(ids, candidate_pair, new_id)

    return ids


# ==============================================================================
# Main Interface
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(description="Byte Pair Encoding (BPE) Tokenizer")
    parser.add_argument("-v", "--verbose", action="store_true", help="Print detailed training and merge statistics")
    parser.add_argument("-t", "--text", type=str, default=None, help="Input text to tokenize (skips interactive prompt)")
    args = parser.parse_args()

    print("TOKENIZER BPE Initializing...")

    # Load cached model or train if corpus changed
    merges, vocab = load_or_train(CORPUS_FILE, MODEL_FILE, verbose=args.verbose)

    # Get input text
    if args.text is not None:
        input_text = args.text
    else:
        print("\nPlease Enter your Input Text (press Enter for default):")
        user_input = input()
        input_text = user_input.strip() if user_input.strip() else "Transformers tokenize bytes into subwords."

    print(f"\nRECEIVED Input Text: {input_text}")
    print("TOKENIZER BPE Tokenizing...")

    # Encode & Decode
    encoded_ids = encode(input_text, merges)
    decoded_text = decode(encoded_ids, vocab)

    # Basic Output
    print(f"Tokenized Output: {encoded_ids}")
    print(f"Decoded Output  : {decoded_text}")

    # Verbose Output details
    if args.verbose:
        raw_bytes = list(input_text.encode("utf-8"))
        print("\n--- Verbose Details ---")
        print(f"Original Byte Count : {len(raw_bytes)}")
        print(f"Token Count         : {len(encoded_ids)}")
        ratio = len(raw_bytes) / len(encoded_ids) if len(encoded_ids) > 0 else 1.0
        print(f"Compression Ratio   : {ratio:.2f}X")
        assert input_text == decoded_text, "Decoded text does not match input!"
        print("✓ Roundtrip verification passed: decode(encode(text)) == text")


if __name__ == "__main__":
    main()
