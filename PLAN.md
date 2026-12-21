# modellab — a small, near-frontier CODING model on cheap infra

Goal: distill + optimize an open model into a **small, efficient coding model** that punches near the
frontier on OUR coding domain, runnable locally. NOT "clone Claude" (impossible on this budget) —
instead **specialize a small student** so it approaches big-model quality on a narrow, high-value slice.

## The infra reality (what we have)
- **a local GPU box:** GTX 1650 Ti Max-Q, **4GB VRAM**, torch 2.6 + cu124. → tiny-model QLoRA (0.5–1.5B 4-bit),
  small-model inference, eval harness. Cannot train 7B+.
- **laptop / a second box:** no usable training GPU (CPU only). Orchestration, eval, data prep.
- **FREE CLOUD (the real training unlock):** Kaggle (30h/wk, P100 16GB or 2×T4), Colab (T4 16GB).
  16GB → QLoRA a **7B** model for $0. This is where actual distillation runs.
- **Cheap spot** (vast.ai/RunPod ~$0.2–0.4/hr) only when a run genuinely needs >16GB.

## Reference open bases (the "Kimi's-Claude-level" teachers + students)
- **Teacher (for distillation traces):** **Kimi K2** (default) or DeepSeek-V3 — copy its outputs to
  build the SFT dataset. Access via OpenRouter/API.
- **Students (what we actually train):** Qwen2.5-Coder (0.5B/1.5B/7B) — strongest small open coders;
  SmolLM2, DeepSeek-Coder-1.3B as alternates. Start SMALL (1.5B), scale to 7B on free cloud.

## The four tracks
### 1. Research / understand (`research/`)
Survey + synthesize the efficiency SOTA so we build on knowledge, not guesses:
- Architectures: MoE, MLA (multi-head latent attention), GQA, sliding-window attn.
- Distillation: logit/KD, sequence-level KD, on-policy distillation, teacher-trace SFT, DPO/RL from teacher.
- Quantization: AWQ, GPTQ, GGUF, FP8, QAT (which preserves coding quality).
- Inference: speculative decoding, vLLM/SGLang, KV-cache, flash-attention, batching.
- Data: code corpora, synthetic gen from teacher, eval-driven curation, decontamination.
Owner: the `modellab-research` specialist.

### 2. Eval harness — the actual BLACKBOX TEST (`eval/`)
The objective "as good, just smaller?" scorecard. Pluggable model runner (local HF / OpenRouter API /
llama.cpp), runs coding evals and reports quality **vs size / latency / cost**:
- Public: HumanEval, MBPP, LiveCodeBench, (later) SWE-bench-lite.
- **Our own held-out set:** real tasks from our repos/domain — the slice that actually matters.
- Output: pass@1, tokens/sec, VRAM, $/1k tasks → a leaderboard row per model.
This runs on a local GPU box/laptop NOW (scores existing open models via API) — it tells us the real gap BEFORE
we spend a GPU-hour. Build this first.

### 3. Distillation / optimization pipeline (`distill/`)
Reproducible teacher→student on free cloud:
- Data gen: sample OUR-domain prompts → teacher traces (reasoning + code) → SFT dataset.
- Train: QLoRA (4-bit) on Kaggle/Colab; config, checkpoints, logging.
- Compress: quantize (AWQ/GGUF) + optional prune → re-eval on track 2.
- Serve: llama.cpp/vLLM local inference on a local GPU box.

### 4. Iterate loop
Distill → eval → find the gap → more targeted data / bigger student / better quant → re-eval.
The eval harness is the fitness function.

## Build order (cheap-first, measure before spending)
1. **Eval harness** (track 2) + our held-out coding set → benchmark existing open models (Qwen-Coder,
   DeepSeek, Kimi) vs a frontier API. Establishes the gap. $0.
2. **Research survey** (track 1) → the cheap-infra distillation playbook (specialist-mined).
3. **First distillation** (track 3): QLoRA Qwen2.5-Coder-1.5B on OUR teacher traces, free Kaggle GPU →
   eval. Prove the pipeline small + cheap.
4. **Scale + specialize:** 7B student, more domain data, quantize → local near-frontier on our slice.

## Honest limits (say them, always)
- Small models won't match frontier GENERALLY. The win is NARROW specialization + local + cheap.
- All real training is on free-cloud 16GB GPUs (Kaggle/Colab), not our local hardware.
- Teacher-trace distillation quality caps at the teacher; pick the best teacher we can access.
