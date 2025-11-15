
import os
import random
import re
import string
from collections import Counter
from tqdm import tqdm
import pickle

from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

import nltk
nltk.download('punkt')
from transformers import T5TokenizerFast
import torch
try:
    import sqlparse
except Exception:
    sqlparse = None

PAD_IDX = 0


def _clean_sql(sql_raw: str) -> str:
    """Lightweight SQL normalization with conservative safeguards.

    Procedure (no semantic rewrites, best‑effort cleanup only):
    1) If available, run sqlparse to standardize keyword case and strip comments.
    2) Drop obvious tautologies (e.g., 1 = 1) in common positions.
    3) Patch dangling conjunctions (e.g., "WHERE AND ...", "AND )").
    4) Normalize whitespace and comma spacing; append a trailing semicolon if missing.
    5) Sanity checks: attempt to parse; if parsing fails or simple heuristics flag
       suspicious patterns, fall back to the original SQL string.
    """
    import re
    sql = sql_raw
    # 1) Lightweight formatting (keeps identifiers intact)
    if sqlparse is not None:
        try:
            sql = sqlparse.format(sql, keyword_case='upper', strip_comments=True)
        except Exception:
            sql = sql_raw

    # 2) Remove familiar tautologies like (1 = 1) or AND 1 = 1
    # First: parenthesized 1=1
    sql = re.sub(r"\(\s*1\s*=\s*1\s*\)", " ", sql, flags=re.IGNORECASE)
    # Then: patterns like 'AND 1 = 1' or 'OR 1 = 1'
    sql = re.sub(r"\s+(AND|OR)\s+1\s*=\s*1\b", " ", sql, flags=re.IGNORECASE)
    # bare 1=1
    sql = re.sub(r"\b1\s*=\s*1\b", " ", sql, flags=re.IGNORECASE)

    # 3) Patch dangling conjunctions
    sql = re.sub(r"\bWHERE\s+(AND|OR)\b", "WHERE ", sql, flags=re.IGNORECASE)
    sql = re.sub(r"\s+(AND|OR)\s*\)", " )", sql, flags=re.IGNORECASE)

    # 4) Normalize whitespace and comma spacing; ensure closing semicolon
    sql = re.sub(r"\s+", " ", sql).strip()
    sql = re.sub(r"\s*,\s*", ", ", sql)
    if not sql.endswith(";"):
        sql = sql + ";"

    # 5) Sanity/robustness checks: parse and basic operator sanity
    try:
        parsed = None
        if sqlparse is not None:
            parsed = sqlparse.parse(sql)
        if not parsed:
            # parse failed or empty
            return sql_raw
    except Exception:
        return sql_raw

    # Heuristic: if a time/date field is followed by a bare number (no operator), flag as suspect
    suspect = re.search(r"\b(arrival_time|departure_time|day_number|month_number|year)\s+\d", sql, re.IGNORECASE)
    if suspect and not re.search(r"\b(arrival_time|departure_time|day_number|month_number|year)\s*(=|<|>|<=|>=|<>|BETWEEN)\b", sql, re.IGNORECASE):
        return sql_raw

    return sql


class T5Dataset(Dataset):

    def __init__(self, data_folder, split):
                    '''
                    Minimal dataset wrapper used by the T5 training/inference code.

                    Notes:
                        * Uses the 't5-small' tokenizer for both encoder/decoder.
                        * The decoder starts with an extra_id token (acts like BOS).
                        * Test split omits decoder targets/inputs (generation only).
                    '''
                    assert split in {"train", "dev", "test"}
                    self.data_folder = data_folder
                    self.split = split

                    # tokenizer for both encoder and decoder
                    self.tokenizer = T5TokenizerFast.from_pretrained('google-t5/t5-small')

                    # use an extra_id as the initial decoder token (T5 has <extra_id_0>...)
                    self.init_token = '<extra_id_0>'
                    # ensure tokenizer knows about the token (it exists in T5 vocab)
                    self.init_token_id = self.tokenizer.convert_tokens_to_ids(self.init_token)

                    # store processed entries
                    self.examples = self.process_data(data_folder, split, self.tokenizer)

    def process_data(self, data_folder, split, tokenizer):
        nl_path = os.path.join(data_folder, f"{split}.nl")
        sql_path = os.path.join(data_folder, f"{split}.sql")

        nl_lines = load_lines(nl_path) if os.path.exists(nl_path) else []
        sql_lines = load_lines(sql_path) if os.path.exists(sql_path) else []

        examples = []
        for i, nl in enumerate(nl_lines):
            # --- NL preprocessing ---
            nl_norm = re.sub(r"\s+", " ", nl.strip()).lower()
            # Match the assignment's preprocessing recipe
            prompt = f"translate question to SQL: {nl_norm}"

            enc_tok = tokenizer(prompt, add_special_tokens=True, truncation=True, max_length=512)
            enc_ids = torch.LongTensor(enc_tok['input_ids'])
            enc_mask = torch.LongTensor(enc_tok.get('attention_mask', [1] * len(enc_ids)))

            if split == 'test' or i >= len(sql_lines):
                dec_inputs = None
                dec_targets = None
                raw_sql = None
            else:
                raw_sql = sql_lines[i].strip()
                sql_clean = _clean_sql(raw_sql)

                # Tokenize the (lightly) cleaned SQL
                sql_tok = tokenizer(sql_clean, add_special_tokens=True, truncation=True, max_length=512)
                sql_ids = sql_tok['input_ids']

                # --- Decoder right‑shift for teacher forcing ---
                pad_id = tokenizer.pad_token_id
                dec_targets = torch.LongTensor(sql_ids)
                # shift right: prepend pad token, remove last element
                dec_inputs = torch.LongTensor([pad_id] + sql_ids[:-1])

            examples.append({
                'encoder_ids': enc_ids,
                'encoder_mask': enc_mask,
                'decoder_inputs': dec_inputs,
                'decoder_targets': dec_targets,
                'init_decoder_input': tokenizer.pad_token_id,
                'raw_nl': nl,
                'raw_sql': raw_sql,
            })
        return examples

    
    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]

def normal_collate_fn(batch):
    '''
    Collate a batch for training/validation with dynamic padding.

    Inputs:
        * batch (List[Any]): a list where each element is the dict returned by the dataset.

    Returns (kept for compatibility with the training loop):
        * encoder_ids: B x T input ids for the T5 encoder
        * encoder_mask: B x T padding mask for the encoder
        * decoder_inputs: B x T' decoder inputs (teacher forcing)
        * decoder_targets: B x T' decoder targets (next tokens)
        * initial_decoder_inputs: first decoder input token (used during eval)
    '''
    # batch: list of dicts
    enc_ids_list = [item['encoder_ids'] for item in batch]
    enc_masks_list = [item['encoder_mask'] for item in batch]
    dec_inputs_list = [item['decoder_inputs'] for item in batch]
    dec_targets_list = [item['decoder_targets'] for item in batch]
    init_dec_inputs_list = [item['init_decoder_input'] for item in batch]

    # pad encoder ids
    pad_val = PAD_IDX
    enc_padded = pad_sequence(enc_ids_list, batch_first=True, padding_value=pad_val)
    enc_mask_padded = pad_sequence(enc_masks_list, batch_first=True, padding_value=0)

    # decoder padding: some entries (e.g., test) may have None
    if any(x is None for x in dec_inputs_list):
        # create empty tensors
        dec_in_padded = torch.zeros((len(batch), 0), dtype=torch.long)
        dec_tgt_padded = torch.zeros((len(batch), 0), dtype=torch.long)
    else:
        dec_in_padded = pad_sequence(dec_inputs_list, batch_first=True, padding_value=pad_val)
        dec_tgt_padded = pad_sequence(dec_targets_list, batch_first=True, padding_value=pad_val)

    init_decoder_inputs = torch.LongTensor(init_dec_inputs_list)

    return enc_padded, enc_mask_padded, dec_in_padded, dec_tgt_padded, init_decoder_inputs

def test_collate_fn(batch):
    '''
    Collate a batch for generation-only inference (test set).

    Inputs:
        * batch (List[Any]): list of dataset dicts.

    Returns:
        * encoder_ids: B x T encoder inputs
        * encoder_mask: B x T encoder padding mask
        * initial_decoder_inputs: first token to seed the decoder
    '''
    encoder_ids = [item['encoder_ids'] for item in batch]
    encoder_masks = [item['encoder_mask'] for item in batch]
    init_decoder_inputs = [item['init_decoder_input'] for item in batch]

    enc_padded = pad_sequence(encoder_ids, batch_first=True, padding_value=PAD_IDX)
    enc_mask_padded = pad_sequence(encoder_masks, batch_first=True, padding_value=0)
    init_decoder_inputs = torch.LongTensor(init_decoder_inputs)

    return enc_padded, enc_mask_padded, init_decoder_inputs

def get_dataloader(batch_size, split):
    """Create a DataLoader for the given split using the appropriate collate_fn."""
    data_folder = 'data'
    dataset_obj = T5Dataset(data_folder, split)
    shuffle = split == "train"
    collate_fn = normal_collate_fn if split != "test" else test_collate_fn

    dataloader = DataLoader(dataset_obj, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn)
    return dataloader

def load_t5_data(batch_size, test_batch_size):
    """Convenience wrapper returning (train, dev, test) DataLoaders."""
    train_loader = get_dataloader(batch_size, "train")
    dev_loader = get_dataloader(test_batch_size, "dev")
    test_loader = get_dataloader(test_batch_size, "test")
    
    return train_loader, dev_loader, test_loader


def load_lines(path):
    """Read a text file into a list of stripped lines."""
    with open(path, 'r') as f:
        rows = f.readlines()
        rows = [line.strip() for line in rows]
    return rows

def load_prompting_data(data_folder):
    """Utility for prompting experiments: load train/dev/test NL/SQL files."""
    train_x = load_lines(os.path.join(data_folder, 'train.nl'))
    train_y = load_lines(os.path.join(data_folder, 'train.sql'))

    dev_x = load_lines(os.path.join(data_folder, 'dev.nl'))
    dev_y = load_lines(os.path.join(data_folder, 'dev.sql'))

    test_x = load_lines(os.path.join(data_folder, 'test.nl'))

    return train_x, train_y, dev_x, dev_y, test_x
