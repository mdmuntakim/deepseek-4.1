"""Pure-NumPy .tbin v1.1 inference engine & CLI for DeepSeek-V4.1 Mini.

Runs completely without PyTorch — ideal for GitHub Actions verification and lightweight CLI use.
"""
from __future__ import annotations

import argparse
import json
import time
from typing import Dict, List

import numpy as np

from tbin_format import read_tbin
from tokenizer import ByteTokenizer


def rms_norm(x: np.ndarray, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return (x / np.sqrt(ms + eps)) * w


def silu(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -40.0, 40.0)
    return x_clip / (1.0 + np.exp(-x_clip))


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    xm = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(xm)
    return e / np.sum(e, axis=axis, keepdims=True)


def precompute_rope(dim: int, max_seq_len: int, theta: float = 10000.0):
    half = dim // 2
    freqs = 1.0 / (theta ** (np.arange(0, half, dtype=np.float32) * 2.0 / dim))
    pos = np.arange(max_seq_len, dtype=np.float32)
    angles = np.outer(pos, freqs)
    return np.cos(angles), np.sin(angles)


def apply_rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    # x: (H, T, D)
    t = x.shape[1]
    c = cos[:t][None, :, :]
    s = sin[:t][None, :, :]
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out = np.empty_like(x)
    out[..., 0::2] = x1 * c - x2 * s
    out[..., 1::2] = x1 * s + x2 * c
    return out


class TbinDeepSeekRunner:
    def __init__(self, tbin_path: str, verify_crc: bool = True):
        t0 = time.perf_counter()
        self.meta, self.w = read_tbin(tbin_path, verify_crc=verify_crc)
        self.load_ms = (time.perf_counter() - t0) * 1000.0
        self.cfg = self.meta["config"]
        self.tok = ByteTokenizer.from_dict(self.meta.get("tokenizer", {}))
        self.cos, self.sin = precompute_rope(
            self.cfg["qk_rope_dim"],
            self.cfg["max_seq_len"],
            self.cfg.get("rope_theta", 10000.0),
        )

    def _swiglu(self, x: np.ndarray, prefix: str) -> np.ndarray:
        g = x @ self.w[f"{prefix}.w_gate.weight"].T
        u = x @ self.w[f"{prefix}.w_up.weight"].T
        return (silu(g) * u) @ self.w[f"{prefix}.w_down.weight"].T

    def forward(self, ids: List[int]) -> np.ndarray:
        c = self.cfg
        seq = np.asarray(ids[-c["max_seq_len"] :], dtype=np.int64)
        t = len(seq)
        eps = c.get("rms_eps", 1e-6)
        n_heads = c["n_heads"]
        qk_nope = c["qk_nope_dim"]
        qk_rope = c["qk_rope_dim"]
        v_dim = c["v_head_dim"]
        kv_rank = c["kv_lora_rank"]

        # Token embedding + Engram n-gram gated lookup
        h = self.w["tok_emb.weight"][seq]
        prev1 = np.roll(seq, 1)
        prev1[0] = 0
        prev2 = np.roll(seq, 2)
        prev2[:2] = 0
        h_idx = (seq * 1315423911 + prev1 * 2654435761 + prev2 * 40503) % c["engram_buckets"]
        eng = self.w["engram.table.weight"][h_idx] @ self.w["engram.proj.weight"].T
        gate = 1.0 / (1.0 + np.exp(-np.clip(h @ self.w["engram.gate.weight"].T, -40.0, 40.0)))
        h = h + gate * eng

        causal_mask = np.triu(np.full((t, t), -1e9, dtype=np.float32), k=1)

        for i in range(c["n_layers"]):
            p = f"blocks.{i}"
            # MLA Attention
            x = rms_norm(h, self.w[f"{p}.attn_norm.weight"], eps)
            c_q = rms_norm(x @ self.w[f"{p}.attn.w_dq.weight"].T, self.w[f"{p}.attn.q_norm.weight"], eps)
            q = (c_q @ self.w[f"{p}.attn.w_uq.weight"].T).reshape(t, n_heads, qk_nope + qk_rope)
            q_nope = q[:, :, :qk_nope].transpose(1, 0, 2)
            q_rope = apply_rope(q[:, :, qk_nope:].transpose(1, 0, 2), self.cos, self.sin)
            q_all = np.concatenate([q_nope, q_rope], axis=-1)

            kv_raw = x @ self.w[f"{p}.attn.w_dkv.weight"].T
            c_kv = rms_norm(kv_raw[:, :kv_rank], self.w[f"{p}.attn.kv_norm.weight"], eps)
            k_rope_shared = kv_raw[:, kv_rank:][:, None, :]
            k_rope = apply_rope(np.broadcast_to(k_rope_shared, (t, n_heads, qk_rope)).transpose(1, 0, 2), self.cos, self.sin)

            kv_up = (c_kv @ self.w[f"{p}.attn.w_ukv.weight"].T).reshape(t, n_heads, qk_nope + v_dim)
            k_nope = kv_up[:, :, :qk_nope].transpose(1, 0, 2)
            v_all = kv_up[:, :, qk_nope:].transpose(1, 0, 2)
            k_all = np.concatenate([k_nope, k_rope], axis=-1)

            scale = 1.0 / np.sqrt(float(qk_nope + qk_rope))
            scores = np.matmul(q_all, k_all.transpose(0, 2, 1)) * scale + causal_mask[None, :, :]
            attn = softmax(scores, axis=-1)
            ctx = np.matmul(attn, v_all).transpose(1, 0, 2).reshape(t, n_heads * v_dim)
            h = h + ctx @ self.w[f"{p}.attn.w_o.weight"].T

            # Sparse MoE
            x = rms_norm(h, self.w[f"{p}.ffn_norm.weight"], eps)
            moe_out = self._swiglu(x, f"{p}.moe.shared_expert")
            r_logits = x @ self.w[f"{p}.moe.router.weight"].T
            r_probs = softmax(r_logits, axis=-1)
            top_k = c["top_k"]
            topk_idx = np.argpartition(-r_probs, top_k - 1, axis=-1)[:, :top_k]
            topk_w = np.take_along_axis(r_probs, topk_idx, axis=-1)
            topk_w = topk_w / np.clip(np.sum(topk_w, axis=-1, keepdims=True), 1e-9, None)

            for tok_pos in range(t):
                for s in range(top_k):
                    e_id = int(topk_idx[tok_pos, s])
                    moe_out[tok_pos] += topk_w[tok_pos, s] * self._swiglu(x[tok_pos], f"{p}.moe.experts.{e_id}")
            h = h + moe_out

        h = rms_norm(h, self.w["final_norm.weight"], eps)
        return h[-1] @ self.w["tok_emb.weight"].T

    def generate(self, prompt: str, max_tokens: int = 80, temperature: float = 0.7, top_k: int = 40):
        ids = self.tok.encode(prompt, add_bos=True)
        out_ids: List[int] = []
        t0 = time.perf_counter()
        for _ in range(max_tokens):
            logits = self.forward(ids)
            if temperature <= 0.0:
                next_id = int(np.argmax(logits))
            else:
                scaled = logits / max(temperature, 1e-4)
                if 0 < top_k < len(scaled):
                    idx = np.argpartition(-scaled, top_k)[:top_k]
                    probs = softmax(scaled[idx])
                    next_id = int(np.random.choice(idx, p=probs))
                else:
                    probs = softmax(scaled)
                    next_id = int(np.random.choice(len(probs), p=probs))
            if next_id == self.tok.eos_id:
                break
            ids.append(next_id)
            out_ids.append(next_id)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        tok_per_s = (len(out_ids) / (elapsed_ms / 1000.0)) if elapsed_ms > 0 else 0.0
        return self.tok.decode(out_ids), len(out_ids), elapsed_ms, tok_per_s


def main() -> None:
    parser = argparse.ArgumentParser(description="CLI inference runner for deepseek-v4.1.tbin")
    parser.add_argument("--tbin", default="deepseek-v4.1.tbin", help="Path to .tbin file")
    parser.add_argument("--prompt", default="User: Explain what Python is.\nAssistant:", help="Prompt text")
    parser.add_argument("--max-tokens", type=int, default=64, help="Max tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature (0=greedy)")
    parser.add_argument("--top-k", type=int, default=32, help="Top-k sampling")
    parser.add_argument("--verify", action="store_true", help="Print JSON verification summary")
    parser.add_argument("--interactive", action="store_true", help="Launch interactive CLI chat")
    parser.add_argument("--no-crc", action="store_true", help="Skip CRC32C check for faster load")
    args = parser.parse_args()

    runner = TbinDeepSeekRunner(args.tbin, verify_crc=not args.no_crc)
    if args.interactive:
        print(f"Loaded {args.tbin} (step={runner.meta.get('step')}, loss={runner.meta.get('loss'):.4f}) in {runner.load_ms:.1f} ms")
        print("Type 'exit' or Ctrl+C to quit.")
        while True:
            try:
                user_msg = input("\nYou> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nBye!")
                break
            if not user_msg or user_msg.lower() in {"exit", "quit"}:
                break
            reply, n_tok, ms, tps = runner.generate(
                f"User: {user_msg}\nAssistant:",
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
            )
            print(f"DeepSeek-4.1> {reply.strip()}")
            print(f"  [{n_tok} tok in {ms:.1f} ms | {tps:.2f} tok/s]")
        return

    text, n_tok, ms, tps = runner.generate(
        args.prompt,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
    )
    if args.verify:
        print(
            json.dumps(
                {
                    "tbin": args.tbin,
                    "arch": runner.meta.get("arch"),
                    "step": runner.meta.get("step"),
                    "loss": runner.meta.get("loss"),
                    "val_loss": runner.meta.get("val_loss"),
                    "load_ms": round(runner.load_ms, 2),
                    "gen_tokens": n_tok,
                    "elapsed_ms": round(ms, 2),
                    "tok_per_s": round(tps, 2),
                    "prompt": args.prompt,
                    "output": text,
                },
                indent=2,
            )
        )
    else:
        print(text)
        print(f"\n[{n_tok} tok in {ms:.1f} ms | {tps:.2f} tok/s | load {runner.load_ms:.1f} ms]")


if __name__ == "__main__":
    main()
