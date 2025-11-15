import datasets
from datasets import load_dataset
from transformers import AutoTokenizer
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification
from torch.optim import AdamW
from transformers import get_scheduler
import torch
from tqdm.auto import tqdm
import evaluate
import random
import argparse
from nltk.corpus import wordnet
from nltk import word_tokenize
from nltk.tokenize.treebank import TreebankWordDetokenizer
import re

random.seed(0)


def example_transform(example):
    example["text"] = example["text"].lower()
    return example


### Rough guidelines --- typos
# For typos, you can try to simulate nearest keys on the QWERTY keyboard for some of the letter (e.g. vowels)
# You can randomly select each word with some fixed probability, and replace random letters in that word with one of the
# nearest keys on the keyboard. You can vary the random probablity or which letters to use to achieve the desired accuracy.


### Rough guidelines --- synonym replacement
# For synonyms, use can rely on wordnet (already imported here). Wordnet (https://www.nltk.org/howto/wordnet.html) includes
# something called synsets (which stands for synonymous words) and for each of them, lemmas() should give you a possible synonym word.
# You can randomly select each word with some fixed probability to replace by a synonym.


def custom_transform(example):
    ################################
    ##### YOUR CODE BEGINGS HERE ###

    # Design and implement the transformation as mentioned in pdf
    # You are free to implement any transformation but the comments at the top roughly describe
    # how you could implement two of them --- synonym replacement and typos.

    # You should update example["text"] using your transformation

    # We implement a hybrid transformation that randomly applies:
    # - synonym replacement for selected words using a small built-in mapping (no external downloads)
    # - realistic typos via character swap/delete/duplicate
    # The transformation aims to keep semantics while introducing OOD noise a user might produce.

    text = example.get("text", "")
    if not text:
        return example

    # Built-in synonym map for common words in reviews (lowercase keys)
    synonym_map = {
        "movie": ["film", "picture"],
        "film": ["movie", "picture"],
        "actor": ["performer"],
        "actors": ["performers"],
        "actress": ["performer"],
        "story": ["plot"],
        "stories": ["plots"],
        "good": ["great", "nice", "decent"],
        "great": ["excellent", "fantastic"],
        "excellent": ["outstanding", "superb"],
        "bad": ["awful", "poor", "terrible"],
        "awful": ["terrible", "dreadful"],
        "terrible": ["awful", "atrocious"],
        "boring": ["dull", "tedious"],
        "funny": ["humorous", "hilarious"],
        "scary": ["frightening", "spooky"],
        "amazing": ["incredible", "fantastic"],
        "awful": ["terrible", "horrible"],
        "love": ["adore"],
        "hate": ["detest"],
        "best": ["greatest"],
        "worst": ["poorest"],
        "music": ["score", "soundtrack"],
        "director": ["filmmaker"],
        "actors": ["cast"],
        "acting": ["performance"],
        "performances": ["acting"],
    }

    # Probabilities for applying transformations (make OOD shift stronger but still reasonable)
    p_transform = 0.35  # per-token chance to transform (was 0.15)
    p_synonym = 0.4     # when transforming, chance to choose synonym over typo (increase typos)
    p_drop_stop = 0.12  # chance to drop a stopword
    p_lower_all = 0.3   # chance to lowercase the entire sentence
    p_drop_punct = 0.25 # chance to drop following punctuation like commas/periods
    p_split_space = 0.12 # chance to split a longer word with an extra space
    p_drop_apostrophe = 0.35 # chance to drop apostrophes in a word (dont, isnt)
    p_merge_space = 0.12 # chance to remove a whitespace between tokens
    p_british = 0.2     # chance to apply British/American spelling variant
    p_vowel_drop = 0.12 # chance to drop a vowel from a longer word
    p_drop_ing_g = 0.2  # chance to drop final 'g' of words ending with 'ing'

    def preserve_casing(src: str, repl: str) -> str:
        if not src:
            return repl
        if src.isupper():
            return repl.upper()
        if src[0].isupper():
            return repl.capitalize()
        return repl

    # Keyboard adjacency for more realistic substitutions
    qwerty_neighbors = {
        'a': 'qwsz', 'b': 'vghn', 'c': 'xdfv', 'd': 'ersfcx', 'e': 'wsdr', 'f': 'rtgdcv', 'g': 'tyfhv',
        'h': 'yugjbn', 'i': 'ujko', 'j': 'uikhnm', 'k': 'ijolm', 'l': 'kop', 'm': 'njk', 'n': 'bhjm',
        'o': 'iklp', 'p': 'ol', 'q': 'wa', 'r': 'tfde', 's': 'awedxz', 't': 'ygfr', 'u': 'yhji',
        'v': 'cfgb', 'w': 'qase', 'x': 'zsdc', 'y': 'tugh', 'z': 'asx'
    }

    def replace_with_neighbor(ch: str) -> str:
        base = ch.lower()
        if base in qwerty_neighbors and qwerty_neighbors[base]:
            repl = random.choice(qwerty_neighbors[base])
            return repl.upper() if ch.isupper() else repl
        return ch

    def make_typo(word: str) -> str:
        # Apply one or two realistic typos: neighbor substitution, swap, delete, duplicate
        if len(word) < 2:
            return word
        # Work on letters only
        letters = list(word)
        if not any(ch.isalpha() for ch in letters):
            return word

        def apply_one(letters_list):
            # Prefer neighbor substitution
            if random.random() < 0.7:
                i = random.randrange(len(letters_list))
                letters_list[i] = replace_with_neighbor(letters_list[i])
                return letters_list
            op = random.choice(["swap", "delete", "dup"])
            if op == "swap" and len(letters_list) >= 3:
                i = random.randint(0, len(letters_list) - 2)
                letters_list[i], letters_list[i + 1] = letters_list[i + 1], letters_list[i]
            elif op == "delete":
                i = random.randint(0, len(letters_list) - 1)
                del letters_list[i]
            else:  # duplicate
                i = random.randint(0, len(letters_list) - 1)
                letters_list.insert(i, letters_list[i])
            return letters_list

        letters = apply_one(letters)
        # With 50% chance, apply a second minor typo
        if random.random() < 0.5 and len(letters) >= 2:
            letters = apply_one(letters)
        return "".join(letters)

    # British/American spelling variants
    brit_map = {
        'color': 'colour', 'favorite': 'favourite', 'theater': 'theatre', 'center': 'centre',
        'organize': 'organise', 'realize': 'realise', 'analyze': 'analyse', 'apologize': 'apologise',
        'humor': 'humour', 'honor': 'honour', 'neighbor': 'neighbour', 'gray': 'grey',
        'catalog': 'catalogue', 'program': 'programme', 'traveler': 'traveller', 'canceled': 'cancelled'
    }

    def british_variant(token: str) -> str:
        key = token.lower()
        if key in brit_map:
            repl = brit_map[key]
            return preserve_casing(token, repl)
        return token

    def drop_one_vowel(token: str) -> str:
        vowels = 'aeiouAEIOU'
        idxs = [i for i, ch in enumerate(token) if ch in vowels]
        if not idxs:
            return token
        i = random.choice(idxs)
        return token[:i] + token[i+1:]

    # Optional sentence-level casing drift
    if random.random() < p_lower_all:
        text = text.lower()

    # Split into tokens preserving whitespace so we can reconstruct text
    parts = re.split(r"(\s+)", text)
    stopwords = {"the","a","an","and","or","but","of","to","in","on","for","with","at","by","from","it","is","was","are","were","this","that"}
    out_parts = []
    for part in parts:
        if re.fullmatch(r"\s+", part) or part == "":
            # Optionally remove the whitespace to join words (simulating casual typing)
            if re.fullmatch(r"\s+", part) and random.random() < p_merge_space:
                continue
            out_parts.append(part)
            continue

        # Separate leading/trailing punctuation from word core
        m = re.match(r"^(\W*)([A-Za-z']+)(\W*)$", part)
        if not m:
            out_parts.append(part)
            continue
        pre, core, post = m.groups()

        token = core
        # Optional stopword dropout to disrupt phrasing while preserving semantics
        if token.lower() in stopwords and random.random() < p_drop_stop:
            # Drop the token (keep surrounding punctuation)
            out_parts.append(pre + post)
            continue
        if random.random() < p_transform:
            # Try synonym first with probability p_synonym
            applied = False
            if random.random() < p_synonym:
                key = token.lower()
                if key in synonym_map and synonym_map[key]:
                    repl = random.choice(synonym_map[key])
                    token = preserve_casing(token, repl)
                    applied = True
            if not applied:
                token = make_typo(token)

        # British/American spelling variants
        if random.random() < p_british:
            token = british_variant(token)

        # Drop apostrophes (common casual writing) e.g., don't -> dont
        if "'" in token and random.random() < p_drop_apostrophe:
            token = token.replace("'", "")

        # Optionally split a longer token with an interior space to break subwords
        if len(token) >= 6 and random.random() < p_split_space:
            cut = random.randint(2, len(token) - 2)
            token = token[:cut] + " " + token[cut:]

        # Drop a random vowel in longer words
        if len(token) >= 6 and random.random() < p_vowel_drop:
            token = drop_one_vowel(token)

        # Drop final 'g' in common -ing words (amazing -> amazin)
        if len(token) > 4 and token.lower().endswith('ing') and random.random() < p_drop_ing_g:
            token = token[:-1]

        # Optionally drop simple trailing punctuation
        if post and re.fullmatch(r"[,.!?;:]+", post) and random.random() < p_drop_punct:
            post = ""

        out_parts.append(pre + token + post)

    example["text"] = "".join(out_parts)

    ##### YOUR CODE ENDS HERE ######

    return example
