# deepseek-4.1

Compact, CPU-friendly **DeepSeek-V4.1-inspired** language model built in PyTorch, exported to custom **Q4_0 `.tbin` v1.1** binary format (with CRC32C checksums), runnable via a standalone **pure-NumPy CLI**, and continuously trained in chained **350-minute GitHub Actions loops**.

## Architecture (`model.py`)
- **Multi-Head Latent Attention (MLA):** low-rank Q/KV compression (`kv_lora_rank=64`, `q_lora_rank=64`) with decoupled RoPE (`qk_rope_dim=16`).
- **Sparse Mixture-of-Experts (MoE):** 8 routed SwiGLU experts (top-2 active) + 1 always-active shared expert + load-balancing auxiliary loss.
- **Compact Engram Lookup Table:** O(1) n-gram hash embedding (`4096 × 64`) sigmoid-gated into the residual stream.
- **Tokenizer (`tokenizer.py`):** Self-contained byte-level UTF-8 (`vocab_size=260`), serialized inside `.tbin` metadata.

## Quickstart (CLI Inference — No PyTorch Required)
```bash
pip install numpy
gh release download latest-checkpoint -R mdmuntakim/deepseek-4.1 -p deepseek-v4.1.tbin --clobber
python infer_tbin.py --tbin deepseek-v4.1.tbin --interactive
```

Or run a single prompt / JSON verification check:
```bash
python infer_tbin.py --tbin deepseek-v4.1.tbin --verify --max-tokens 64 --prompt "User: Solve for x: 3x + 5 = 20\nAssistant:"
```

## Chained GitHub Actions Training Loop
Workflow: `.github/workflows/train_and_build_tbin.yml`
1. Downloads `checkpoint.pt` and `deepseek-v4.1.tbin` from the rolling `latest-checkpoint` GitHub Release.
2. Runs `timeout -s SIGTERM 350m python train.py --resume checkpoint.pt ...` with **15-minute periodic checkpoints** and clean `SIGTERM` catch/export.
3. Verifies `deepseek-v4.1.tbin` inference via `infer_tbin.py --verify`.
4. Uploads updated assets back to `latest-checkpoint` (`--clobber`) and commits `status.json`.
5. Automatically triggers the next loop (`loop_count + 1`) using the `PAT_TOKEN` secret.

### Enabling Automatic Chaining (`PAT_TOKEN`)
Default `GITHUB_TOKEN` cannot trigger recursive `workflow_dispatch` runs. To enable continuous 350-minute handoffs:
1. Create a fine-grained or classic GitHub Personal Access Token with **`repo`** and **`workflow`** scopes.
2. Open **Settings → Secrets and variables → Actions → New repository secret**.
3. Name it `PAT_TOKEN`, paste the token, and save.
4. (Fallback) The workflow also includes a `schedule` cron (`50 */5 * * *`).
