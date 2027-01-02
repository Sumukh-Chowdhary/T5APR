# T5APR-Hybrid: Preference-Calibrated Automated Program Repair

Welcome! If you are joining this repo to help test and evaluate our extended **T5APR** research project, this guide explains **what we built**, **how to use Antigravity / Gemini to understand the codebase**, and **how to run & log the 50 Python + 50 Java manual tests**.

---

## 1. What We Built (Baseline → Proposed Extension)

Our original baseline (**T5APR**) used 5 CodeT5 checkpoints with beam size 100 (`5 × 100 = 500` candidates per bug), which was slow, truncated long functions at 512 tokens, produced syntax/arity errors, and gave **zero explanation** for why a patch worked.

Our new **T5APR-Hybrid** pipeline adds four extensions (100% offline, zero API cost):
1. **LoRA-DPO Preference Alignment (`scripts/train_lora_dpo.py`, `models/lora_dpo_adapters/`):** Fine-tuned all 5 CodeT5 checkpoints on 5,000 hard-negative Python + Java pairs (`data/dpo_train_v2.jsonl`) so valid fixes rank higher.
2. **Tree-Sitter Dependency-Aware Context Slicing (`pipeline/context_slicer.py`):** Preserves function signatures, variable definitions, control-flow headers, and symmetrical context up to 450 tokens for long methods.
3. **Static Filters + Uncertainty-Gated Hybrid Cascade (`pipeline/interactive_repair.py`, `pipeline/hybrid_cascade.py`):**
   - **Stage 1 (Fast Specialist):** CodeT5-DPO + static syntax (`ast.parse` / `tree-sitter-java`) and Python call-arity filtering.
   - **Uncertainty Gate (`U(x)` vs. `τ`):** If Stage 1 is confident (`U(x) ≤ τ`), it early-exits in ~1–2s. If uncertain (`U(x) > τ`), it escalates to Stage 2.
   - **Stage 2 (Local Reasoning LLM):** `Qwen/Qwen2.5-Coder-1.5B-Instruct` (`bfloat16`, up to 2,048 tokens context) repairs the code and generates a **3-bullet explanation** (**Root Cause**, **Fix Mechanism**, **Edge Cases**).
4. **Interactive 4-Tab Streamlit UI (`app.py`):** Live bug repair, side-by-side Baseline vs. Proposed comparison, benchmark analytics, and 1-click evaluation logging.

---

## 2. Using Antigravity / Gemini to Understand This Repo

If you're new to this codebase, open the repo in **Antigravity** (or paste into Gemini) and use these prompts:

- **Understand the whole project in 60 seconds:**
  > *"Read `README.md`, `app.py`, `pipeline/hybrid_cascade.py`, and `pipeline/interactive_repair.py`. Explain how T5APR-Hybrid works end-to-end (Stage 1, uncertainty gate `U(x)`, Stage 2 Qwen, and how it differs from the 5-checkpoint baseline)."*
- **Inspect our benchmark results:**
  > *"Read `results/paper_final_table.csv` and `results/cascade_pareto.csv` and summarize the Top-1, MRR, Syntax Valid %, and Latency improvements across QuixBugs-Python, QuixBugs-Java, and Bears."*
- **Help run or debug your assigned 50 programs:**
  > *"Using `.\.venv\Scripts\python.exe`, help me test `PY-01` through `PY-50` (or `JV-01` through `JV-50`) from `manual_eval/manual_test_suite.json` with `HybridAPRCascade(tau=0.35)` and verify which ones are solved."*

---

## 3. Team Manual Evaluation Plan (50 Python + 50 Java)

We are starting with **100 standalone unseen programs** (`50` Python + `50` Java) outside our benchmarks. **If the solve rate and reasoning look strong on these 100, we will expand with 100–150 more programs to reach 200+ total for the paper.**

### Assignment Split
- **Teammate 1 (Python — 50 programs):** `PY-01` to `PY-50` in [manual_eval/python_50_bugs.md](manual_eval/python_50_bugs.md)
- **Teammate 2 (Java — 50 programs):** `JV-01` to `JV-50` in [manual_eval/java_50_bugs.md](manual_eval/java_50_bugs.md)

*(Structured JSON for all 100 programs is also in [manual_eval/manual_test_suite.json](manual_eval/manual_test_suite.json).)*

### Teammate Setup (First Time Only)
1. **Clone the repo & extract the shared `models/` folder** into the repo root (`T5APR/models/`), so you have `models/checkpoints/` and `models/lora_dpo_adapters/`.
2. **Create `.venv` & install dependencies:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\pip.exe install -r requirements.txt
   .\.venv\Scripts\pip.exe install streamlit peft==0.10.0 trl==0.8.6 tree-sitter tree-sitter-python tree-sitter-java
   ```
   *(For NVIDIA GPU acceleration: `.\.venv\Scripts\pip.exe install --force-reinstall torch==2.2.0+cu121 --index-url https://download.pytorch.org/whl/cu121`.)*
3. On your first Stage 2 escalation, `Qwen/Qwen2.5-Coder-1.5B-Instruct` (~3.1 GB) will automatically download and cache from Hugging Face.

### No NVIDIA GPU on Your Laptop? (3 Ways to Test)
Both Stage 1 and Stage 2 **work automatically on CPU** (no GPU is strictly required):
1. **Local CPU (Automatic Fallback):** `app.py` and `pipeline/hybrid_cascade.py` automatically fall back to CPU (`torch.float32`, requires ~6–8 GB free RAM). Stage 1 takes ~1–3s; Stage 2 Qwen takes ~20–45s per escalated bug.
2. **Fastest — Shared GPU Link (Zero Local Setup):** Run `streamlit run app.py` on a teammate's GPU laptop and share a tunnel URL (`cloudflared tunnel --url http://localhost:8501` or `ngrok http 8501`) so everyone tests in their browser at GPU speed.
3. **Free Cloud GPU (Google Colab T4):** Clone the repo in Google Colab with a free T4 GPU runtime and run the batch test or Streamlit app there.

### Step-by-Step: How to Launch, Test & Log Results
1. **Launch the Streamlit UI:**
   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run app.py
   ```
2. **Configure the Sidebar (leave defaults):**
   - **Mode:** `Proposed: Hybrid Cascade (T5APR-DPO → Local Qwen-1.5B)`
   - **Routing Budget (`τ`):** `0.35`
   - **Tester Name:** Enter your name or initials (e.g., `Rahul` / `Ananya`).
3. **Load Each Program (`Paste Your Code` tab):**
   - Either **copy-paste** the code block from `manual_eval/python_50_bugs.md` or `manual_eval/java_50_bugs.md`, **OR** open **`📋 Quick-Load Manual Test Case (PY-01..50 / JV-01..50)`** and click **`⬇️ Load Selected Program`**.
   - Click **`🔧 Fix Pasted Code`**.
4. **Check Output & Log Immediately:**
   - Check if the **Repaired Code** actually fixes the bug (and if the **3-bullet Reasoning** makes sense).
   - Under **`📝 Log Manual Evaluation Result`**:
     - Confirm **Program ID** (`PY-01`, `JV-01`, etc.).
     - Set **Solved?** → `Yes - Correct Fix`, `Partial`, or `No`.
     - Set **Reasoning Helpful?** → `Yes`, `No`, or `N/A`.
     - Add brief **Notes** if it failed or gave a subtle edge-case fix.
     - Click **`💾 Save Log to manual_eval/manual_eval_logs.csv`**.
5. **Share Your Logs:**
   - Click **`⬇️ Download manual_eval_logs.csv`** (or commit `manual_eval/manual_eval_logs.csv`) once you finish your 50 programs.
   - Ask Antigravity: *"Merge all manual evaluation CSVs, deduplicate by `program_id`, and compute Python solve rate, Java solve rate, Stage 1 vs Stage 2 split, average latency, and reasoning helpfulness %."*

> **Tip:** If VRAM builds up during a long session, click **`🔄 Reset Session & Clear GPU Cache`** at the bottom of the sidebar.

---

## 4. Repository Structure & Git Notes
- `app.py` — 4-tab Streamlit UI (`Paste Your Code`, `Load Benchmark Bug`, `Benchmark Analytics & Pareto`, `Auto-Tester & Win Showcase`)
- `pipeline/context_slicer.py` — Tree-sitter AST context slicer
- `pipeline/interactive_repair.py` — Stage 1 CodeT5-DPO engine, static syntax/arity filters, and `PipelineTrace`
- `pipeline/hybrid_cascade.py` — Uncertainty gate `U(x)` and Stage 2 `Qwen2.5-Coder-1.5B-Instruct` cascade
- `scripts/` — DPO mining (`build_dpo_dataset.py`), LoRA-DPO training (`train_lora_dpo.py`, `train_all_dpo_adapters.py`), and evaluation (`eval_ablation.py`, `rescore_ensemble_rrf.py`, `eval_cascade.py`)
- `manual_eval/` — 50 Python + 50 Java manual test programs (`python_50_bugs.md`, `java_50_bugs.md`, `manual_test_suite.json`)
- `results/*.csv` — Final ablation, RRF, and Pareto summary tables

> **Note on Large Files:** Model weights (`models/`), raw datasets (`data/`), `generated_assets/`, `.venv/`, `.env`, and raw benchmark caches (`results/cache/`, `results/Bears/`, `results/QuixBugs-*/`) are excluded via `.gitignore` to stay under GitHub's 100 MB limit.
