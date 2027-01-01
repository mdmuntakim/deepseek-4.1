"""Lightweight streaming/synthetic reasoning, math, Python & chat dataset pipeline."""
from __future__ import annotations

import random
from typing import List, Tuple

import torch

from tokenizer import ByteTokenizer

STATIC_QA: List[Tuple[str, str]] = [
    ("Who are you?", "I am DeepSeek-4.1 Mini, a compact model with Multi-Head Latent Attention, sparse MoE routing, and an Engram lookup table."),
    ("Explain what Python is.", "Python is a high-level, readable programming language widely used for automation, web apps, data science, and AI."),
    ("Why is the sky blue?", "Sunlight scatters off gas molecules in Earth's atmosphere, and shorter blue wavelengths scatter more strongly than red."),
    ("Fix the grammar: He go to school every day.", "He goes to school every day."),
    ("Fix the grammar: She don't like reading books.", "She doesn't like reading books."),
    ("What is a function in Python?", "A function is a reusable block of code defined with def that accepts inputs and returns a result."),
    ("What is a binary search?", "Binary search repeatedly halves a sorted list to locate a target value in O(log n) time."),
    ("All roses are flowers. Some flowers fade quickly. Do some roses fade quickly?", "No. That does not follow logically because the flowers that fade quickly might not be roses."),
    ("Write a Python function to reverse a string.", "def reverse_str(s):\n    out = ''\n    for ch in s:\n        out = ch + out\n    return out"),
    ("Write a Python function to check if a number is even.", "def is_even(n):\n    return n % 2 == 0"),
    ("Write a Python function to compute factorial.", "def factorial(n):\n    res = 1\n    for i in range(2, n + 1):\n        res *= i\n    return res"),
]


def _make_sample(rng: random.Random) -> str:
    kind = rng.random()
    if kind < 0.35:
        q, a = rng.choice(STATIC_QA)
        return f"User: {q}\nAssistant: {a}"
    if kind < 0.55:
        a = rng.randint(2, 19)
        x = rng.randint(-12, 18)
        b = rng.randint(1, 25)
        c = a * x + b
        return (
            f"User: Solve for x: {a}x + {b} = {c}\n"
            f"Assistant: Subtract {b}: {a}x = {c - b}. Divide by {a}: x = {x}. Answer: x = {x}."
        )
    if kind < 0.72:
        p = rng.choice([10, 20, 25, 50, 75])
        base = rng.randint(1, 20) * 20
        add = rng.randint(1, 40)
        part = (base * p) // 100
        return (
            f"User: What is {p}% of {base}, plus {add}?\n"
            f"Assistant: {p}% of {base} = {part}. Then {part} + {add} = {part + add}. Answer: {part + add}."
        )
    if kind < 0.86:
        speed = rng.choice([40, 50, 60, 70, 80])
        hours = rng.choice([2, 3, 4, 5])
        return (
            f"User: If a train travels {speed} mph for {hours} hours, how far does it travel?\n"
            f"Assistant: Distance = speed * time = {speed} * {hours} = {speed * hours} miles. Answer: {speed * hours} miles."
        )
    a = rng.randint(1, 50)
    b = rng.randint(1, 50)
    return (
        f"User: Compute {a} + {b} and check if the sum is odd or even.\n"
        f"Assistant: {a} + {b} = {a + b}, which is {'even' if (a + b) % 2 == 0 else 'odd'}."
    )


class StreamingQADataset:
    def __init__(self, seq_len: int = 160, seed: int = 42):
        self.seq_len = seq_len
        self.tok = ByteTokenizer()
        self.rng = random.Random(seed)

    def next_batch(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        xs: List[List[int]] = []
        ys: List[List[int]] = []
        for _ in range(batch_size):
            text = _make_sample(self.rng)
            split = text.find("Assistant:")
            prompt_ids = self.tok.encode(text[: split + len("Assistant:")], add_bos=True)
            ans_ids = self.tok.encode(text[split + len("Assistant:") :], add_eos=True)
            full = (prompt_ids + ans_ids)[: self.seq_len]
            labels = ([-100] * len(prompt_ids) + ans_ids)[: self.seq_len]
            pad_n = self.seq_len - len(full)
            if pad_n > 0:
                full = full + [self.tok.pad_id] * pad_n
                labels = labels + [-100] * pad_n
            xs.append(full)
            ys.append(labels)
        return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)
