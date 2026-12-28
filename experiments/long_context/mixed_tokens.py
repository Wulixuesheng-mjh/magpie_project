"""Shared input preparation for distillation and System One replay."""

def head_tail(ids, limit):
    if len(ids) <= limit:
        return ids
    if limit < 4:
        raise ValueError("Token limit must include both special tokens")
    budget = limit - 2
    head = budget * 3 // 5
    tail = budget - head
    return [ids[0], *ids[1:1+head], *ids[-1-tail:]]


def encode(tokenizer, texts):
    return tokenizer(texts, add_special_tokens=True, truncation=False, verbose=False)["input_ids"]
