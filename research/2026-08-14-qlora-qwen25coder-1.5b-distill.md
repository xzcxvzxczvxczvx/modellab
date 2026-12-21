# QLoRA distill: Qwen2.5-Coder-1.5B student on teacher traces (free Kaggle 16GB)

Date: 2026-08-14 · Specialist: modellab-research
Goal: SFT-distill Qwen2.5-Coder-1.5B toward a bigger teacher on OUR coding domain, fitting a
free Kaggle T4/P100 16GB session. Tie to `eval/bench.py` pass@1 vs size/latency.

## TL;DR
Sequence-level KD (teacher-trace SFT) is the right call here, NOT logit-KD. Kaggle's free 16GB
can't cheaply hold both teacher + student in memory for on-the-fly logits, and Qwen2.5-Coder-1.5B
uses a large 151k vocab so storing top-k logits is heavy. So: generate teacher traces OFFLINE
(cheap API or a rented spot GPU), then QLoRA-SFT the student on them. This is the highest
quality-per-dollar path on a tiny budget.

## Why these choices (grounded)
- **Base/student:** `Qwen2.5-Coder-1.5B` (and `-Instruct`). Strong small coder, Apache-2.0,
  32k context, GQA. Model card + Qwen2.5-Coder tech report (arXiv 2409.12186). Use the
  **base** if you have lots of traces and want full behavioral shaping; use **-Instruct** if you
  want to preserve chat/format ability and have fewer traces. Default: start from `-Instruct`.
- **Method:** Sequence-level KD (Kim & Rush 2016) = train student on teacher-generated outputs.
  For code specifically this beats generic logit-KD on a budget because you avoid teacher
  co-residency and it directly optimizes the on-policy-ish output distribution. If budget later
  allows a GPU that holds both models, add **on-policy distillation** (student samples, teacher
  scores) as a second stage — but that needs teacher logits, i.e. >16GB. Note as unverified-for-us.
- **QLoRA:** Dettmers et al. 2023 (arXiv 2305.14314) — NF4 + double-quant + paged optimizers.
  A 1.5B model in 4-bit is ~1GB weights; adapters + activations + optimizer state fit 16GB easily,
  leaving room for longer sequences / bigger batch than 7B would.

## Teacher trace generation (offline, do this first)
- Teacher options: DeepSeek-V3 / Qwen2.5-Coder-32B-Instruct (open, rent a spot A100/H100 for a
  few hrs) or a frontier API. For a specialized coding set, a strong open 32B is usually enough
  and cheaper than frontier per token.
- Recipe: for each prompt in OUR domain set, sample teacher completions (temp ~0.2–0.7 for some
  diversity; keep temp low for correctness-critical code). Prefer **rejection-sampled** traces:
  run the teacher, execute/unit-test the output, KEEP ONLY passing samples. This "distill from
  verified traces" step is the biggest quality lever — garbage traces cap the student hard.
- Volume target: 20k–60k verified (prompt, completion) pairs to start. Format as chat with the
  Qwen chat template; mask the prompt tokens, train only on completion tokens.

## QLoRA config (Kaggle T4 16GB, TRL SFTTrainer)
```python
# pip: transformers>=4.44 peft>=0.12 trl>=0.9 bitsandbytes>=0.43 accelerate datasets
from transformers import BitsAndBytesConfig
import torch

bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.float16,   # T4 = fp16 (no bf16). P100 also fp16.
)

# LoRA — target ALL linear projections (attn + MLP) for best distill fidelity
peft_config = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
    target_modules=["q_proj","k_proj","v_proj","o_proj",
                    "gate_proj","up_proj","down_proj"],
)

# SFTConfig
max_seq_length      = 2048        # code needs room; 2048 fits T4. Push to 4096 only if OOM-safe.
per_device_bsz      = 2
grad_accum          = 8           # effective batch = 16
learning_rate       = 2e-4        # standard QLoRA LR
lr_scheduler_type   = "cosine"
warmup_ratio        = 0.03
num_train_epochs    = 2-3         # traces are precious; watch eval, stop on plateau
optim               = "paged_adamw_8bit"
gradient_checkpointing = True     # essential to fit 16GB
weight_decay        = 0.0
packing             = True        # pack short samples -> big throughput win
```
Notes:
- **T4 caveat:** no bf16, no flash-attn2 (Ampere+ only). Use fp16 compute + SDPA attention.
  Kaggle also offers P100 (fp16) — similar. If you can get a Kaggle T4 x2 session, use it just
  for faster throughput (DDP), not for a bigger model.
- Prompt-token masking: use TRL's completion-only collator (or DataCollatorForCompletionOnlyLM)
  so loss is on teacher completion only.
- r=16 is the sweet spot; r=8 saves memory if OOM, r=32 only if you have >40k traces.

## Memory budget (rough, 1.5B @ 4-bit, seq 2048, bsz 2, grad-ckpt)
- 4-bit weights ~1.1GB · LoRA+grads ~0.2GB · paged 8-bit optim ~small · activations dominate.
- Expect ~9–13GB peak → comfortable on 16GB. If OOM: drop seq to 1024, bsz to 1, or r to 8.

## Eval loop (fitness = eval/bench.py)
- Hold out ~5–10% of OUR domain prompts (never in train). Report pass@1 at temp 0.
- Baselines to beat: (a) stock Qwen2.5-Coder-1.5B-Instruct, (b) the teacher (ceiling).
- Track: pass@1, tokens/sec, and 4-bit GGUF size for the a local GPU box 4GB deploy target.
- Success = student closes a meaningful fraction of the student→teacher pass@1 gap on OUR domain
  while staying deployable (quantize to GGUF Q4_K_M for llama.cpp on 4GB after training).

## Cost
- Training: FREE on Kaggle (30hr/wk GPU quota). ~1 epoch of 40k×2048-tok traces ≈ a few hours on T4.
- Trace gen: the real cost. Rent 1×A100 spot (~$1–1.5/hr) for teacher inference, or API. Budget
  the biggest spend here, not on training.

## Open/unverified for us
- On-policy distillation (needs teacher logits, >16GB) — deferred, flag if we get bigger infra.
- Whether Instruct vs base gives better final pass@1 on OUR set — run both small ablations.
- Exact trace count where r=32 pays off — measure.
```
Next: confirm teacher choice + domain prompt source, then generate a 5k verified-trace pilot
and run the config above as a smoke test before scaling to 40k.
```
