# Teacher-trace distillation DATA pipeline (frontier teacher → filtered SFT set)

Date: 2026-08-14 · Owner: modellab-research · Status: playbook (unverified until student runs through `eval/bench.py`)

Companion to `2026-08-14-qlora-distill-qwen2.5-coder-1.5b-kaggle.md` (that note covers TRAIN; this
covers the DATA gen that feeds it). Output artifact = `distill/sft.jsonl`.

## TL;DR
Five resumable JSONL stages, all runnable on laptop/a local GPU box for **$0 except teacher API tokens** (teacher
is remote via OpenRouter — same runner `eval/bench.py` uses, no local weights, no GPU for data gen):

```
prompts.jsonl → raw_traces.jsonl → filtered.jsonl → sft.jsonl → {train,val}.jsonl
 (1) source     (2) sample teacher   (3) execute+filter  (4) format  (5) split+decontaminate
```
The **execute-and-filter** step (rejection-sampling SFT) is the whole lever — unfiltered teacher output
plateaus fast.

## Stage 1 — Prompt sourcing
- Match the eval task distribution MINUS the held-out split. NEVER sample `eval/ours.jsonl`.
- Sources: real tasks mined from our repos + seed-and-expand (self-instruct: ~200 domain seeds →
  teacher generates variations).
- Row: `{"id","prompt","test"?,"entry"?,"lang","kind"}`. Attach executable tests where possible — that
  unlocks Stage 3 filtering. Target 5–15k unique prompts.

## Stage 2 — Sample teacher traces (`gen_traces.py`)
- Reuse `bench.run_openrouter`. k=4–8 per prompt @ temp ~0.7 for diversity (reject-sampling needs
  multiple shots to select from). Ask for reasoning + fenced code (teaches approach, not just answer).
- Habits: **resumable** (skip done prompt_ids — API runs die), **append+flush** (never lose paid
  tokens), cap workers to rate limit, log token usage for real $ cost.
- Teachers to try (measure on `ours.jsonl` first): `deepseek/deepseek-chat`, `moonshotai/kimi-k2`,
  frontier API (`anthropic/claude-*`) for best-but-pricey traces.

## Stage 3 — Execute + filter (`filter_traces.py`) — THE GAIN
- Rejection-sampling SFT: keep only completions that compile + pass their tests. Reuse the SAME sandbox
  `bench.py` executes in → "passes filter" == "would score on the eval."
- Near-dup dedup (whitespace-normalized hash). Cap ~2 kept traces/prompt (mode-collapse guard).
- Non-executable tasks (design/explain): LLM-judge rubric pass (cheap 2nd teacher call, score 1–5, keep
  ≥4). Prefer executable prompts — free to verify, honest signal.
- Log **acceptance rate**: teacher-quality signal. <20% ⇒ bad prompts or weak teacher.

## Stage 4 — Format for SFT (`format_sft.py`)
- Chat template, prompt MASKED, loss only on completion (matches train note). Emit
  `{"messages":[system,user,assistant]}` for TRL SFTTrainer.
- Decide: keep trimmed reasoning preamble (transfers method, longer seqs) vs code-only (cheaper). For
  narrow specialization, keep a trimmed reasoning preamble.

## Stage 5 — Split + DECONTAMINATE (`split.py`)
- Decontaminate training rows vs EVERY eval set (`ours.jsonl`, HumanEval, MBPP) via n-gram/MinHash
  overlap. Skip this and pass@1 is a lie.
- Split train/val (95/5) by **prompt_id**, never by row (completions of one prompt must not straddle).

## Cost / budget
- **No GPU for data gen** — only teacher API tokens.
- 10k prompts × 6 samples × ~1.5k tok ≈ 90M output tok. DeepSeek-V3 ~$0.28/M off-peak ≈ ~$25; frontier
  API 10–30×. **Validate on 1–2k prompts (~$3–5) before scaling.**
- Acceptance ~30–50% on well-tested prompts → ~15–25k kept examples (hits train note's 10–50k target).

## Honest limits
- Quality caps at the teacher — pick the best one `bench.py` shows leading on `ours.jsonl`.
- Executable filtering only where tests exist; non-executable slice leans on LLM judge, noisier.
- Nothing here is verified until the trained student passes through `eval/bench.py` (the fitness gate).

## Prereqs to confirm before coding
- Does `eval/bench.py` expose reusable `extract_code` / `run_tests` helpers? If inline in main, factor
  them out first so Stage 3 shares the exact executor.
- Do our domain prompts ship with executable tests? Determines executable-vs-judge mix.

## Sources to cite (verify)
- Rejection-sampling SFT (Llama-2/3 reports); sequence-level KD (Kim & Rush, 2016).
- Self-Instruct (Wang et al., 2022) for prompt expansion.
- Decontamination methodology (HumanEval/MBPP n-gram overlap; MinHash/LSH).
- OpenRouter API docs; TRL SFTTrainer chat-format spec.
