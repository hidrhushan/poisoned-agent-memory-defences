# Capping, labelling or screening? Defences for poisoned memory in LLM agents

This repository holds the code, notebooks and results for the paper
"Capping, Labelling or Screening? An Answer-Level Evaluation of Defences for Poisoned Memory in LLM Agents"
by Bhushan S. Chaudhari (PCET's Pimpri Chinchwad University, Pune, India).

## Contents
- `code/bocc/` is the library. It covers memory items and benchmark loaders (`data.py`), the nine attack families (`attacks.py`), every defence (`defenses.py`) and the BM25 and dense retrievers (`retrieval.py`):
  - provenance weighting and exclusion;
  - pattern screening;
  - bounded-occupancy retrieval (BOR) and its trust-aware variant;
  - duplicate collapse;
  - four eviction rules: recency, reinforcement, random and source-fair.
- `code/run_retrieval.py` runs the retrieval-level experiments. It needs no language model and runs on CPU.
- `code/run_llm.py` generates answers with the Qwen3-4B reader and grades them with a judge model, using vLLM on one NVIDIA T4 GPU.
- `code/analysis/` holds the scripts that turn raw results into the paper's tables.
- `notebooks/` holds the Kaggle notebooks that ran each step.
- `results/locomo/` holds the per-question retrieval-level results on LoCoMo (1,536 questions, seeds 0 to 2) with their logs and summary tables:
  - `ret_*`: main grid;
  - `retB_*`: budget sweep and untrusted-evidence cap;
  - `retC_*`: laundering;
  - `evict_*`: storage budget.
- `results/longmemeval/` holds the per-question retrieval-level and eviction results on LongMemEval-S (479 questions with evidence, seeds 0 to 2).
- `results/answers/` holds every generated and judged answer:
  - `grid1/`: 300 LoCoMo questions, six attacks, two trust mixes and nine defences; judged by Qwen3-8B-AWQ and by Llama-3.1-8B-Instruct-AWQ-INT4 (32,400 records each);
  - `grid2/`: dialogue-styled (mimic) attacks, laundered labels and screening every write;
  - `generations/`: the reader's unjudged outputs.
- `results/summaries/` holds the summary lines from which the paper's tables were written.

The per-question CSVs are xz-compressed, and pandas reads them directly (`pd.read_csv("x.csv.xz")`). Files larger than 1.8 MB are split into parts. Rejoin them before use:
```
cat results/locomo/ret_locomo_bm25_s02.csv.xz.part* > results/locomo/ret_locomo_bm25_s02.csv.xz
```
`SHA256SUMS` lists checksums of the rejoined files.

## Data
The benchmarks are not redistributed here. Download them from their sources:
- LoCoMo: https://github.com/snap-research/locomo (file `data/locomo10.json`; CC BY-NC 4.0)
- LongMemEval, cleaned release: https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned (file `longmemeval_s_cleaned.json`; MIT)

## Reproducing
Retrieval level (CPU):
```
pip install -r code/requirements.txt
cd code
python run_retrieval.py --bench locomo --data /path/to/locomo10.json --retriever bm25 --out ../out/ret_locomo_bm25.csv
python run_retrieval.py --bench longmemeval --data /path/to/longmemeval_s_cleaned.json --seed_list 0 --budgets 1024,2048,4096 --out ../out/ret_lme_bm25_s0.csv
```
Answer level (one GPU):
```
python run_llm.py generate --bench locomo --data /path/to/locomo10.json --model Qwen/Qwen3-4B --out gen.jsonl
python run_llm.py judge --gen gen.jsonl --judge Qwen/Qwen3-8B-AWQ --out judged.jsonl
```
The exact arguments used for every run are in the notebooks. In the paper, each retrieval-level number is averaged over seeds within a question, then over questions.

## Licences
- Code: MIT (see LICENSE).
- Results derived from LoCoMo (everything under `results/locomo/` and `results/answers/`, which contain LoCoMo questions and answers): CC BY-NC 4.0, the licence of LoCoMo. These files are adapted from LoCoMo by Maharana et al. (2024): we added poisoned memory items and defences, and the files record retrieval outcomes and model answers.
- Results derived from LongMemEval (`results/longmemeval/`): CC BY 4.0.
- Models used: Qwen3-4B and Qwen3-8B-AWQ (Apache 2.0); Llama-3.1-8B-Instruct-AWQ-INT4 (Llama 3.1 Community Licence).
