# OpenPangu Transformers Lab Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a new standalone Transformers/Accelerate/DeepSpeed repository that completes both OpenPangu notebooks, including the homework sections, on a 4 x RTX A6000 CUDA server.

**Architecture:** The project is split by experiment. `src/common` contains reusable model, data, metric, and report helpers; `src/exp2_1_prompt` implements prompt generation and homework analysis; `src/exp2_2_sft` implements SFT data preparation, training, inference, evaluation, and homework datasets. Shell scripts create the environment, install dependencies, and run each workflow from one command.

**Tech Stack:** Python 3.10+, PyTorch CUDA, Transformers, Datasets, Accelerate, DeepSpeed, Evaluate-compatible local metrics, pytest/unittest.

---

### Task 1: Repository Scaffold

**Files:**
- Create: `README.md`
- Create: `requirements.txt`
- Create: `.gitignore`
- Create: `configs/exp2_1.env.example`
- Create: `configs/exp2_2.env.example`
- Create: `configs/deepspeed_zero3.json`

- [ ] Create the project metadata, dependency list, and environment examples.
- [ ] Include explicit notes that this is a CUDA/Transformers implementation, not a MindSpeed/mcore migration.
- [ ] Provide safe defaults for 4 x A6000: bf16, ZeRO-3, global batch size 4, 100 training steps, and sequence length 4096.

### Task 2: Common Utilities

**Files:**
- Create: `src/common/env.py`
- Create: `src/common/io.py`
- Create: `src/common/text.py`
- Create: `src/common/metrics.py`
- Create: `src/common/modeling.py`
- Create: `src/common/report.py`
- Test: `tests/test_common.py`

- [ ] Implement env-file loading with shell-like `KEY=value` parsing.
- [ ] Implement JSONL helpers and report writing.
- [ ] Implement slow-thinking cleanup for `[unused16]...[unused17]`.
- [ ] Implement length, repetition, keyword, and diversity metrics without requiring network access.
- [ ] Implement lazy model/tokenizer loading helpers used by both experiments.

### Task 3: Experiment 2-1 Prompt Workflow

**Files:**
- Create: `src/exp2_1_prompt/data.py`
- Create: `src/exp2_1_prompt/prompts.py`
- Create: `src/exp2_1_prompt/main.py`
- Create: `src/exp2_1_prompt/homework.py`
- Test: `tests/test_exp2_1.py`

- [ ] Load IMDB from Hugging Face or a local fallback sample.
- [ ] Build baseline and improved Chinese film-review prompts from structured fields.
- [ ] Generate text with OpenPangu when `RUN_GENERATION=1`; otherwise emit deterministic dry-run samples.
- [ ] Evaluate baseline and improved outputs with automatic metrics and human-review templates.
- [ ] Implement LLM-as-Judge with OpenAI-compatible optional API and local fallback judge.
- [ ] Implement prompt sensitivity analysis comparing constraints, examples, and role prompts.

### Task 4: Experiment 2-2 SFT Workflow

**Files:**
- Create: `src/exp2_2_sft/data.py`
- Create: `src/exp2_2_sft/train.py`
- Create: `src/exp2_2_sft/evaluate.py`
- Create: `src/exp2_2_sft/homework.py`
- Create: `src/exp2_2_sft/main.py`
- Test: `tests/test_exp2_2.py`

- [ ] Convert Chinese-DeepSeek-R1-Distill records into instruction SFT examples.
- [ ] Support main experiment, multi-scene copywriting homework, and multi-task instruction homework.
- [ ] Train with Transformers `Trainer` using DeepSpeed ZeRO-3, bf16, cosine scheduler, AdamW betas 0.9/0.95, weight decay 0.1, max grad norm 1.0, 100 steps by default.
- [ ] Generate post-training copywriting outputs from the saved HF checkpoint.
- [ ] Evaluate length compliance, forbidden words, repetition, keyword coverage, lexical diversity, and human-review templates.

### Task 5: One-Command Scripts and Verification

**Files:**
- Create: `scripts/run_exp2_1_prompt.sh`
- Create: `scripts/run_exp2_1_homework.sh`
- Create: `scripts/run_exp2_2_sft.sh`
- Create: `scripts/run_exp2_2_homework_multiscene.sh`
- Create: `scripts/run_exp2_2_homework_multitask.sh`
- Create: `tests/__init__.py`

- [ ] Each script creates or reuses `.venv`, installs dependencies, and runs the corresponding module.
- [ ] Run `python -m unittest discover -s tests -v`.
- [ ] Initialize git, commit, create a public GitHub repository with `gh`, and push `main`.

### Self-Review

- Spec coverage: both notebook main experiments and homework sections are represented by tasks.
- Placeholder scan: no TBD/TODO placeholders are used in this plan.
- Type consistency: module names and script names match the target file layout.
