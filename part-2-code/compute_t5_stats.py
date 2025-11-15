import os
import argparse
from typing import List, Dict, Tuple

from transformers import T5TokenizerFast


DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')


def read_lines(path: str) -> List[str]:
    with open(path, 'r') as f:
        return [ln.strip() for ln in f.readlines()]


def tokenize_list(tokenizer: T5TokenizerFast, texts: List[str], add_special_tokens: bool = False,
                  max_length: int = None) -> List[List[int]]:
    ids = []
    for t in texts:
        enc = tokenizer.encode(t, add_special_tokens=add_special_tokens)
        if max_length is not None:
            enc = enc[:max_length]
        ids.append(enc)
    return ids


def seq_stats(token_ids: List[List[int]]) -> Tuple[float, int]:
    lengths = [len(x) for x in token_ids]
    mean_len = sum(lengths) / max(1, len(lengths))
    vocab = set()
    for x in token_ids:
        vocab.update(x)
    return mean_len, len(vocab)


def compute_before(tokenizer: T5TokenizerFast, split: str) -> Dict[str, float]:
    nl_path = os.path.join(DATA_DIR, f"{split}.nl")
    sql_path = os.path.join(DATA_DIR, f"{split}.sql")
    nl = read_lines(nl_path)
    sql = read_lines(sql_path)

    nl_tok = tokenize_list(tokenizer, nl, add_special_tokens=False)
    sql_tok = tokenize_list(tokenizer, sql, add_special_tokens=False)

    nl_mean, nl_vocab = seq_stats(nl_tok)
    sql_mean, sql_vocab = seq_stats(sql_tok)

    return {
        'num_examples': len(nl),
        'mean_sentence_len': nl_mean,
        'mean_sql_len': sql_mean,
        'vocab_nl': nl_vocab,
        'vocab_sql': sql_vocab,
    }


def compute_after(tokenizer: T5TokenizerFast, split: str, max_src: int, max_tgt: int) -> Dict[str, float]:
    nl_path = os.path.join(DATA_DIR, f"{split}.nl")
    sql_path = os.path.join(DATA_DIR, f"{split}.sql")
    nl = read_lines(nl_path)
    sql = read_lines(sql_path)

    # Mirror the actual preprocessing in part-2-code/load_data.py
    # - Lowercase and collapse whitespace
    # - Prefix encoder text with 'translate question to SQL: '
    # - Encoder ids: truncate to max_src
    # - Decoder targets: SQL tokens + EOS, truncate to max_tgt (decoder inputs would be [pad] + SQL)

    def normalize_text(s: str) -> str:
        return ' '.join(s.split()).lower()

    prefix = 'translate question to SQL: '

    # Encoder after-preprocessing tokens
    nl_tok = []
    for t in nl:
        enc_txt = prefix + normalize_text(t)
        ids = tokenizer.encode(enc_txt, add_special_tokens=False)
        if max_src is not None:
            ids = ids[:max_src]
        nl_tok.append(ids)

    # Decoder target tokens after preprocessing (targets = sql + eos)
    sql_tok = []
    for t in sql:
        sql_txt = normalize_text(t)
        ids = tokenizer.encode(sql_txt, add_special_tokens=False)
        ids = ids + [tokenizer.eos_token_id]
        if max_tgt is not None:
            ids = ids[:max_tgt]
        sql_tok.append(ids)

    nl_mean, nl_vocab = seq_stats(nl_tok)
    sql_mean, sql_vocab = seq_stats(sql_tok)

    return {
        'mean_sentence_len': nl_mean,
        'mean_sql_len': sql_mean,
        'vocab_nl': nl_vocab,
        'vocab_sql': sql_vocab,
    }


def main():
    parser = argparse.ArgumentParser(description='Compute T5 data statistics before and after preprocessing')
    parser.add_argument('--tokenizer', type=str, default='google-t5/t5-small')
    parser.add_argument('--max_source_length', type=int, default=512)
    parser.add_argument('--max_target_length', type=int, default=512)
    args = parser.parse_args()

    tok = T5TokenizerFast.from_pretrained(args.tokenizer)

    splits = ['train', 'dev']
    before_map = {}
    after_map = {}
    for split in splits:
        before_map[split] = compute_before(tok, split)
        after_map[split] = compute_after(tok, split, args.max_source_length, args.max_target_length)

    # Print "before" blocks per split (optional, keep for reference)
    for split in splits:
        before = before_map[split]
        print(f"=== Statistics for {split} (before preprocessing) ===")
        print(f"Number of examples: {before['num_examples']}")
        print(f"Mean sentence length: {before['mean_sentence_len']:.2f}")
        print(f"Mean SQL query length: {before['mean_sql_len']:.2f}")
        print(f"Vocabulary size (natural language): {before['vocab_nl']}")
        print(f"Vocabulary size (SQL): {before['vocab_sql']}")
        print()

    # Consolidated After-Processing table matching your desired layout
    def fmt(v):
        return f"{v:.2f}" if isinstance(v, float) else str(v)

    print("=== Preprocessed Data Statistics (After Processing) ===")
    header_left = "Statistics Name"
    col_train = "Train"
    col_dev = "Dev"
    print(f"\n{header_left:<34} {col_train:<10} {col_dev:<10}")
    print("_" * 60)

    # Rows
    row_names = [
        "Number of examples",
        "Mean sentence length (NL)",
        "Mean SQL query length",
        "Vocabulary size (natural language)",
        "Vocabulary size (SQL)",
    ]

    # Build values from maps
    values = {
        "Number of examples": (before_map['train']['num_examples'], before_map['dev']['num_examples']),
        "Mean sentence length (NL)": (after_map['train']['mean_sentence_len'], after_map['dev']['mean_sentence_len']),
        "Mean SQL query length": (after_map['train']['mean_sql_len'], after_map['dev']['mean_sql_len']),
        "Vocabulary size (natural language)": (after_map['train']['vocab_nl'], after_map['dev']['vocab_nl']),
        "Vocabulary size (SQL)": (after_map['train']['vocab_sql'], after_map['dev']['vocab_sql']),
    }

    for name in row_names:
        t, d = values[name]
        # ensure nice numeric formatting
        t_fmt = f"{t:.2f}" if isinstance(t, float) else str(t)
        d_fmt = f"{d:.2f}" if isinstance(d, float) else str(d)
        print(f"{name:<34} {t_fmt:<10} {d_fmt:<10}")
    print()


if __name__ == '__main__':
    main()
