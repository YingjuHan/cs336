import time
import os

from bpe import train_bpe_tokenizer, save_tokenizer, load_tokenizer

def train_bpe_tokentizer_via_dataset(input_path: str):
    print("=" * 80)
    print("BPE TOKENIZER TRAINING ON TINYSTORIES DATASET")
    print("=" * 80)

    # Configuration
    vocab_size = 10000
    special_tokens = ["<|endoftext|>"]

    # Check if input file exists
    if not os.path.exists(input_path):
        print(f"Error: Input file '{input_path}' not found!")
        print("Please ensure the TinyStories dataset is in the data/ directory.")
        return

    # Display configuration
    file_size = os.path.getsize(input_path)
    print(f"Configuration:")
    print(f"  Input file: {input_path}")
    print(f"  File size: {file_size:,} bytes ({file_size / 1024 / 1024:.1f} MB)")
    print(f"  Target vocabulary size: {vocab_size:,}")
    print(f"  Special tokens: {special_tokens}")
    print(f"  Verbose logging: Enabled")
    print()

    # Train the tokenizer with verbose output
    overall_start_time = time.time()
    vocab, merges = train_bpe_tokenizer(
        input_path=input_path,
        vocab_size=vocab_size,
        special_tokens=special_tokens,
        verbose=True  # Enable detailed logging
    )
    overall_end_time = time.time()

    print("\n" + "=" * 80)
    print("TRAINING SUMMARY")
    print("=" * 80)
    print(f"Total training time: {overall_end_time - overall_start_time:.2f} seconds")
    print(f"Final vocabulary size: {len(vocab):,}")
    print(f"Number of merges performed: {len(merges):,}")
    print(f"Actual vocab size vs target: {len(vocab)} / {vocab_size}")

    # Save the tokenizer
    vocab_path = "tinystories_vocab.pkl"
    merges_path = "tinystories_merges.pkl"

    print(f"\nSaving tokenizer to disk...")
    save_tokenizer(vocab, merges, vocab_path, merges_path)
    print(f"  ✓ Vocabulary saved to: {vocab_path}")
    print(f"  ✓ Merges saved to: {merges_path}")

    # Detailed vocabulary analysis
    print("\n" + "=" * 80)
    print("VOCABULARY ANALYSIS")
    print("=" * 80)

    # Count different types of tokens
    byte_tokens = sum(1 for token_id in vocab.keys() if token_id < 256)
    special_token_count = len(special_tokens)
    merged_tokens = len(vocab) - byte_tokens - special_token_count

    print(f"Token type breakdown:")
    print(f"  Byte tokens (0-255): {byte_tokens}")
    print(f"  Special tokens: {special_token_count}")
    print(f"  Merged tokens: {merged_tokens}")
    print(f"  Total: {len(vocab)}")

    # Show some vocabulary examples
    print(f"\nByte tokens (first 10):")
    for i in range(10):
        if i in vocab:
            char = vocab[i].decode('utf-8', errors='replace')
            if char.isprintable() and char != ' ':
                print(f"  Token {i:3d}: {vocab[i]} -> '{char}'")
            else:
                print(f"  Token {i:3d}: {vocab[i]} -> {repr(char)}")

    print(f"\nSpecial tokens:")
    for token_str in special_tokens:
        token_bytes = token_str.encode('utf-8')
        for token_id, vocab_bytes in vocab.items():
            if vocab_bytes == token_bytes:
                print(f"  Token {token_id:3d}: {vocab_bytes} -> '{token_str}'")
                break

    print(f"\nMost recently merged tokens (last 10):")
    merged_token_ids = [tid for tid in sorted(vocab.keys()) if tid >= 256 + len(special_tokens)]
    for token_id in merged_token_ids[-10:]:
        try:
            decoded = vocab[token_id].decode('utf-8', errors='replace')
            print(f"  Token {token_id:4d}: {vocab[token_id]} -> '{decoded}'")
        except:
            print(f"  Token {token_id:4d}: {vocab[token_id]} -> (non-UTF8)")

    print(f"\nFirst 10 merge operations:")
    for i, (left, right) in enumerate(merges[:10]):
        try:
            left_str = left.decode('utf-8', errors='replace')
            right_str = right.decode('utf-8', errors='replace')
            merged_str = (left + right).decode('utf-8', errors='replace')
            print(f"  Merge {i+1:2d}: '{left_str}' + '{right_str}' -> '{merged_str}'")
        except:
            print(f"  Merge {i+1:2d}: {left} + {right} -> (binary)")

    print(f"\nLast 10 merge operations:")
    for i, (left, right) in enumerate(merges[-10:], len(merges) - 9):
        try:
            left_str = left.decode('utf-8', errors='replace')
            right_str = right.decode('utf-8', errors='replace')
            merged_str = (left + right).decode('utf-8', errors='replace')
            print(f"  Merge {i:2d}: '{left_str}' + '{right_str}' -> '{merged_str}'")
        except:
            print(f"  Merge {i:2d}: {left} + {right} -> (binary)")

    # Show file sizes
    vocab_size_bytes = os.path.getsize(vocab_path)
    merges_size_bytes = os.path.getsize(merges_path)
    print(f"\nOutput file sizes:")
    print(f"  Vocabulary file: {vocab_size_bytes:,} bytes ({vocab_size_bytes / 1024:.1f} KB)")
    print(f"  Merges file: {merges_size_bytes:,} bytes ({merges_size_bytes / 1024:.1f} KB)")
    print(f"  Total: {vocab_size_bytes + merges_size_bytes:,} bytes ({(vocab_size_bytes + merges_size_bytes) / 1024:.1f} KB)")

    print("\n" + "=" * 80)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("=" * 80)
    print("You can now use the trained tokenizer for encoding/decoding text.")
    print(f"Load with: vocab, merges = load_tokenizer('{vocab_path}', '{merges_path}')")

if __name__ == '__main__':
    train_bpe_tokentizer_via_dataset(input_path="/Users/hyj/codespace/cs336/dataset/data_test/TinyStoriesV2-GPT4-train-test.txt")