"""Incremental DeepSeek-V4.1 Mini trainer with 15-minute auto-checkpoints & SIGTERM handoff."""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import signal
import sys
import time
from typing import Optional

import torch

from dataset import StreamingQADataset
from export_tbin import export_checkpoint
from model import DeepSeekV41Config, DeepSeekV41LM

_STOP_REQUESTED = False


def _handle_sigterm(signum, _frame):
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    print(f"\n[signal] Caught signal {signum}; finishing current step, saving checkpoint & exporting .tbin...", flush=True)


def save_checkpoint(
    path: str,
    model: DeepSeekV41LM,
    opt: torch.optim.Optimizer,
    step: int,
    loss: float,
    val_loss: float,
    loop_count: int,
) -> None:
    tmp = path + ".tmp"
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "config": model.cfg.to_dict(),
            "step": step,
            "loss": loss,
            "val_loss": val_loss,
            "loop_count": loop_count,
            "saved_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        },
        tmp,
    )
    os.replace(tmp, path)


def write_status(path: str, payload: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


@torch.no_grad()
def evaluate(model: DeepSeekV41LM, val_ds: StreamingQADataset, batch_size: int, n_batches: int = 4) -> float:
    model.eval()
    total = 0.0
    for _ in range(n_batches):
        x, y = val_ds.next_batch(batch_size)
        _, loss, _ = model(x, y)
        total += float(loss.item())
    model.train()
    return total / n_batches


def main() -> None:
    signal.signal(signal.SIGTERM, _handle_sigterm)
    signal.signal(signal.SIGINT, _handle_sigterm)

    parser = argparse.ArgumentParser(description="Train compact DeepSeek-V4.1 Mini with checkpointing and .tbin export")
    parser.add_argument("--resume", default="", help="Path to checkpoint.pt to resume from")
    parser.add_argument("--ckpt-out", default="checkpoint.pt", help="Output checkpoint path")
    parser.add_argument("--tbin-out", default="deepseek-v4.1.tbin", help="Output .tbin path")
    parser.add_argument("--status-out", default="status.json", help="Status JSON output path")
    parser.add_argument("--loop-count", type=int, default=0, help="Current chained workflow loop counter")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size")
    parser.add_argument("--seq-len", type=int, default=160, help="Sequence length")
    parser.add_argument("--lr", type=float, default=3e-4, help="Peak learning rate")
    parser.add_argument("--max-steps", type=int, default=0, help="0 = run until SIGTERM/time limit")
    parser.add_argument("--save-interval-sec", type=int, default=900, help="Periodic checkpoint interval (default 15m)")
    parser.add_argument("--log-every", type=int, default=20, help="Log interval in steps")
    parser.add_argument("--eval-every", type=int, default=100, help="Eval interval in steps")
    parser.add_argument("--threads", type=int, default=max(1, os.cpu_count() or 2), help="PyTorch CPU threads")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)

    cfg = DeepSeekV41Config(max_seq_len=max(256, args.seq_len))
    start_step = 0
    best_val = float("inf")
    last_loss = 0.0
    ckpt = None

    if args.resume and os.path.exists(args.resume):
        print(f"[resume] Loading {args.resume}...", flush=True)
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        cfg = DeepSeekV41Config.from_dict(ckpt["config"])
        start_step = int(ckpt.get("step", 0))
        best_val = float(ckpt.get("val_loss", float("inf")))
        last_loss = float(ckpt.get("loss", 0.0))

    model = DeepSeekV41LM(cfg)
    if ckpt is not None:
        model.load_state_dict(ckpt["model"])

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05, foreach=True)
    if ckpt is not None and "optimizer" in ckpt:
        try:
            opt.load_state_dict(ckpt["optimizer"])
        except Exception as e:
            print(f"[warn] Could not restore optimizer state: {e}", flush=True)

    train_ds = StreamingQADataset(seq_len=args.seq_len, seed=42 + args.loop_count * 101 + start_step)
    val_ds = StreamingQADataset(seq_len=args.seq_len, seed=99999)

    print(
        json.dumps(
            {
                "event": "train_start",
                "params": model.num_parameters(),
                "start_step": start_step,
                "loop_count": args.loop_count,
                "batch_size": args.batch_size,
                "seq_len": args.seq_len,
                "threads": args.threads,
                "save_interval_sec": args.save_interval_sec,
            }
        ),
        flush=True,
    )

    step = start_step
    t_start = time.time()
    t_last_save = t_start
    total_tokens = 0
    val_loss = best_val if math.isfinite(best_val) else evaluate(model, val_ds, args.batch_size)

    model.train()
    while not _STOP_REQUESTED:
        if args.max_steps > 0 and (step - start_step) >= args.max_steps:
            break

        x, y = train_ds.next_batch(args.batch_size)
        opt.zero_grad(set_to_none=True)
        _, loss, aux = model(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        step += 1
        last_loss = float(loss.item())
        total_tokens += x.numel()

        if step % args.log_every == 0 or step == start_step + 1:
            dt = max(1e-6, time.time() - t_start)
            print(
                f"step={step} loss={last_loss:.4f} aux={float(aux.item()):.4f} "
                f"tok/s={total_tokens / dt:.1f} loop={args.loop_count}",
                flush=True,
            )

        if step % args.eval_every == 0:
            val_loss = evaluate(model, val_ds, args.batch_size)
            if val_loss < best_val:
                best_val = val_loss
            print(f"[eval] step={step} val_loss={val_loss:.4f} best_val={best_val:.4f}", flush=True)

        now = time.time()
        if (now - t_last_save) >= args.save_interval_sec:
            save_checkpoint(args.ckpt_out, model, opt, step, last_loss, val_loss, args.loop_count)
            t_last_save = now
            print(f"[checkpoint] Periodic 15m save at step={step} -> {args.ckpt_out}", flush=True)

    # Final save + .tbin export (always runs cleanly on SIGTERM or max_steps)
    val_loss = evaluate(model, val_ds, args.batch_size, n_batches=2)
    save_checkpoint(args.ckpt_out, model, opt, step, last_loss, val_loss, args.loop_count)
    export_info = export_checkpoint(args.ckpt_out, args.tbin_out, quant="q4_0", verify=True)

    elapsed = max(1e-6, time.time() - t_start)
    status = {
        "step": step,
        "loss": round(last_loss, 4),
        "val_loss": round(val_loss, 4),
        "loop_count": args.loop_count,
        "tokens_this_loop": total_tokens,
        "avg_tok_per_s": round(total_tokens / elapsed, 1),
        "elapsed_s": round(elapsed, 1),
        "tbin_size_mb": export_info["size_mb"],
        "tbin_crc32c": export_info["crc32c"],
        "params": model.num_parameters(),
        "stopped_by_signal": _STOP_REQUESTED,
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    write_status(args.status_out, status)
    print(json.dumps({"event": "train_done", **status}, indent=2), flush=True)
    sys.exit(0)


if __name__ == "__main__":
    main()
