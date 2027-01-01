"""Export a PyTorch DeepSeek-V4.1 checkpoint (.pt) into Q4_0 .tbin v1.1."""
from __future__ import annotations

import argparse
import datetime
import json
import os

import torch

from tbin_format import read_tbin, write_tbin
from tokenizer import ByteTokenizer


def export_checkpoint(ckpt_path: str, out_path: str, quant: str = "q4_0", verify: bool = True) -> dict:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt["model"]
    cfg = ckpt["config"]

    tensors = {}
    for name, tensor in state.items():
        if name == "lm_head.weight":
            continue  # tied to tok_emb.weight
        tensors[name] = tensor.detach().float().cpu().numpy()

    meta = {
        "format": "tbin-v1.1",
        "arch": "deepseek-v4.1-mini",
        "config": cfg,
        "tokenizer": ByteTokenizer().to_dict(),
        "step": int(ckpt.get("step", 0)),
        "loss": float(ckpt.get("loss", 0.0)),
        "val_loss": float(ckpt.get("val_loss", 0.0)),
        "loop_count": int(ckpt.get("loop_count", 0)),
        "exported_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }

    info = write_tbin(out_path, meta, tensors, quant=quant)
    size_mb = os.path.getsize(out_path) / (1024 * 1024)
    info["size_mb"] = round(size_mb, 3)

    if verify:
        loaded_meta, loaded_tensors = read_tbin(out_path, verify_crc=True)
        assert loaded_meta["arch"] == "deepseek-v4.1-mini"
        assert len(loaded_tensors) == len(tensors)
        info["crc_verified"] = True
    else:
        info["crc_verified"] = False

    print(json.dumps(info, indent=2))
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description="Export checkpoint.pt to Q4_0 deepseek-v4.1.tbin")
    parser.add_argument("--ckpt", default="checkpoint.pt", help="Input PyTorch checkpoint")
    parser.add_argument("--out", default="deepseek-v4.1.tbin", help="Output .tbin file path")
    parser.add_argument("--quant", choices=["q4_0", "f32"], default="q4_0", help="Weight quantization")
    parser.add_argument("--no-verify", action="store_true", help="Skip CRC32C round-trip verification")
    args = parser.parse_args()
    export_checkpoint(args.ckpt, args.out, quant=args.quant, verify=not args.no_verify)


if __name__ == "__main__":
    main()
