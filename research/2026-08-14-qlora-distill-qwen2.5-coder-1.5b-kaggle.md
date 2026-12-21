# QLoRA distillation: Qwen2.5-Coder-1.5B on teacher traces (free Kaggle 16GB)

Date: 2026-08-14 · Owner: modellab-research · Status: playbook (unverified until run through `eval/bench.py`)

## TL;DR
Do **teacher-trace SFT (sequence-level KD)**, not logit KD. Logit/top-K KD needs the teacher's
vocab-aligned logits, forward passes over the student's sequences, and a lot of VRAM/IO — impractical
on a free Kaggle T4/P100 16GB. The cheap, high-yield path: sample high-quality completions from a big
teacher on OUR coding prompts, filter by (compiles / tests pass / rubric), and SFT the 1.5B student on
them with QLoRA. This is what actually moves pass@1 on a tiny budget.

Kaggle free GPU = **1× P100 16GB** or **2× T4 15GB each** (30h/week quota). Config below targets a
single 16GB device; T4 note where it differs.

## Base model + why
- Student: `Qwen/Qwen2.5-Coder-1.5B` (base, not -Instruct) — best small coding student, Apache-2.0,
  32k native context, strong FIM. SFT the base on teacher chat-formatted traces so we own the template.
- Teacher: DeepSeek-V3 / Qwen2.5-Coder-32B-Instruct / a frontier API. Only its *text traces* are needed
  (no logits), so any API teacher works. Generate traces offline; store as JSONL.

## Data recipe (the real lever)
1. Prompts = OUR domain coding tasks (the eval's task distribution, held-out split excluded).
2. Sample teacher completions, temp ~0.7, k=4–8 per prompt for diversity.
3. **Reject-sample / filter**: keep only traces that compile + pass unit tests (or rubric-pass for
   non-executable). This "rejection-sampling SFT" is where most of the gain is — unfiltered traces
   plateau fast.
4. Format as chat with Qwen template; mask the prompt, compute loss only on completion tokens.
5. Target 10k–50k filtered examples. Even 5–10k moves the needle for narrow specialization.
6. Dedup near-identical solutions; cap per-prompt to avoid mode collapse.

## QLoRA config (single 16GB GPU)

```python
# bitsandbytes 4-bit NF4 + double quant
from transformers import BitsAndBytesConfig
import torch

bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,   # T4 has no bf16 -> use float16 on T4
)

# LoRA
from peft import LoraConfig
lora = LoraConfig(
    r=16,                    # 16 is the sweet spot for 1.5B; try 32 if VRAM allows
    lora_alpha=32,           # alpha = 2*r
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj","k_proj","v_proj","o_proj",
                    "gate_proj","up_proj","down_proj"],  # attn + MLP = better coding transfer
)
```

```python
# TRL SFTTrainer args
from trl import SFTConfig
cfg = SFTConfig(
    output_dir="out",
    max_seq_length=2048,             # 2048 covers most tasks; 4096 only if you must (halve batch)
    packing=True,                    # pack sequences -> big throughput win
    per_device_train_batch_size=8,   # P100/16GB @2048; use 4 on T4
    gradient_accumulation_steps=4,   # effective batch ~32
    gradient_checkpointing=True,
    learning_rate=2e-4,              # standard QLoRA LR for adapters
    lr_scheduler_type="cosine",
    warmup_ratio=0.03,
    num_train_epochs=2,              # 2–3; watch for overfit on small sets
    bf16=True,                       # fp16=True on T4
    optim="paged_adamw_8bit",        # paged optimizer = OOM safety
    logging_steps=10,
    save_strategy="epoch",
    report_to="none",
)
```

### VRAM math (why it fits)
- 1.5B params @4-bit ≈ 0.9GB weights. Adapters + optimizer state (8-bit paged) small.
- Activations dominate: gradient checkpointing + packing keep a 2048-len batch of 8 under ~12–13GB on
  P100. If OOM: drop batch to 4, seq to 1536, or r to 8. `paged_adamw_8bit` absorbs spikes to host RAM.
- T4 (no bf16): use fp16 compute; slightly slower, same footprint.

### Time / cost
- ~5–10k examples, 2 epochs, packed 2048 ≈ 2–5h on P100 within the free 30h/week. $0.
- Checkpoint to Kaggle output every epoch (sessions die at ~9–12h / on idle). Resume from adapter.

## After training
1. Merge adapter → fp16, or keep adapter separate for A/B.
2. Quantize for the 4GB a local GPU box box: **GGUF Q4_K_M** via llama.cpp (fits 1.5B easily in 4GB, good pass@1
   retention) or AWQ 4-bit for vLLM. Run `eval/bench.py` at each step — adapter-fp16 vs Q4_K_M vs AWQ.
3. Fitness gate: measure pass@1 vs the teacher and vs base Qwen2.5-Coder-1.5B on our held-out split.
   Report size / latency / cost alongside.

## Honest limits / next experiments
- This won't match the 32B teacher generally — the win is OUR narrow domain. Expect to close a large
  fraction of the student→teacher gap on in-domain tasks, near-zero out-of-domain.
- If SFT plateaus: add **on-policy distillation** (sample from student, teacher scores/corrects) or a
  small DPO pass on (teacher-good vs student-bad) pairs — both fit QLoRA on 16GB but need a second data
  round. Log as follow-up.
- Unverified numbers here — none of the pass@1 claims are real until run through `eval/bench.py`.

## Sources to cite (verify)
- QLoRA (Dettmers et al., 2023) — 4-bit NF4 + paged optimizers.
- Qwen2.5-Coder tech report + HF model card (context, FIM, sizes).
- Sequence-level KD (Kim & Rush, 2016); rejection-sampling SFT (Llama-2/3 reports).
- TRL SFTTrainer + PEFT docs; bitsandbytes double-quant.
