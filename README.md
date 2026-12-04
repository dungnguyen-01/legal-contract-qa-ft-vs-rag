# Comparing Domain-Specific Instruction Fine-Tuning and Retrieval-Augmented Generation for Legal Contract Question Answering: An Empirical Study on CUAD

This repository contains the experimental notebooks for a master's research project comparing domain-specific supervised instruction fine-tuning and advanced retrieval-augmented generation (RAG) for legal contract question answering.

The study investigates how a common instruction-following large language model performs when used without task-specific adaptation, adapted through QLoRA, or supplied with contractual evidence selected through hybrid retrieval and reranking. The target task is contractual evidence extraction, not general legal advice.

## 1. Research objectives

- Analyse, validate and preprocess the Contract Understanding Atticus Dataset (CUAD).
- Establish a zero-shot baseline using a common pretrained instruction-following model.
- Implement domain-specific supervised instruction fine-tuning using QLoRA.
- Implement advanced RAG using sparse and dense retrieval, rank fusion and cross-encoder reranking.
- Compare answer quality, answerability, evidence grounding, retrieval effectiveness and computational efficiency under a common evaluation framework.

## 2. Research workflow

```mermaid
flowchart TD
    A[CUAD-QA] --> B[Dataset Understanding and EDA]
    B --> C[Data Quality Assessment]
    C --> D[Preprocessing and Answer Aggregation]
    D --> E[Leakage Checks and Group-aware Splitting]
    E --> F[Baseline Development]
    F --> G[Instruction Fine-Tuning]
    F --> H[Advanced RAG]
    G --> I[Formal Held-out Evaluation]
    H --> I
    F --> I
    I --> J[Statistical Analysis and Error Diagnostics]
    J --> K[Tables, Figures and Research Handover]
```

Notebook execution is sequential: Notebook 08 also restores the handover from Notebook 07, and Notebook 09 restores the artefacts of all three experimental configurations.

## 3. Repository structure

The following is a recommended layout for publishing the notebook source files. The paths under `data/` and `reports/` are runtime locations, not a claim that their generated contents are already included in this repository.

```text
.
├── README.md
├── notebooks/
│   ├── 01_dataset_understanding.ipynb
│   ├── 02_exploratory_data_analysis.ipynb
│   ├── 03_data_quality_assessment.ipynb
│   ├── 04_data_preprocessing.ipynb
│   ├── 05_data_leakage_and_splitting.ipynb
│   ├── 06_baseline_model.ipynb
│   ├── 07_instruction_fine_tuning.ipynb
│   ├── 08_advanced_rag.ipynb
│   └── 09_comparative_evaluation.ipynb
├── data/                         # Dataset and generated data artefacts
│   └── raw/cuad_qa/
└── reports/                      # Generated reports and handover artefacts
```

| Notebook | Purpose |
| --- | --- |
| 01 — Dataset Understanding | Inspect dataset partitions, schema and question–answer records. |
| 02 — Exploratory Data Analysis | Analyse contractual categories, document lengths, answerability and multiple-span questions. |
| 03 — Data Quality Assessment | Validate annotations and character offsets; investigate duplicate contracts, overlapping spans and text quality. |
| 04 — Data Preprocessing | Construct structured document- and question-level datasets while preserving evidence and provenance. |
| 05 — Data Leakage and Splitting | Screen exact and near-duplicate contracts, construct document families and establish group-aware development splits. |
| 06 — Baseline Model | Establish the base model, shared prompt protocol, context-window strategy and evaluation framework. |
| 07 — Instruction Fine-Tuning | Prepare instruction examples, perform completion-only QLoRA training, save adapters and evaluate development performance. |
| 08 — Advanced RAG | Chunk contracts, create retrieval representations, fuse retrieval results, rerank candidates and construct evidence contexts. |
| 09 — Comparative Evaluation | Evaluate the three frozen configurations on held-out questions, analyse statistical differences and export final results. |

## 4. Dataset and experimental design

The research uses [CUAD-QA](https://huggingface.co/datasets/theatticusproject/cuad-qa), derived from the expert-annotated [CUAD project](https://github.com/TheAtticusProject/cuad). CUAD covers 41 contractual clause categories and includes questions with one, multiple or no annotated evidence spans.

The development workflow aggregates records at contract-question level, preserves original character offsets and screens for document-level leakage. Document-family grouping uses exact content matching, TF-IDF cosine similarity and word-shingle containment. Development and official test partitions are kept separate for model optimisation; the final test sample is used for formal evaluation.

### Formal test inventory

| Item | Count |
| --- | ---: |
| Held-out questions | 300 |
| Contracts represented | 99 |
| Clause categories represented | 41 |
| Single-span questions | 55 |
| Multiple-span questions | 34 |
| Questions without annotated answers | 211 |
| Question-level predictions across three methods | 900 |
| Original generation calls across three methods | 1,388 |

The formal evaluation uses a sampled subset of the official test partition, not the entire CUAD test set. The common random seed is 42.

## 5. Experimental configurations

All three configurations use [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) at the pinned revision `cdbee75f17c01a7cc42f958dc650907174af0554`.

| Configuration | Method |
| --- | --- |
| Baseline | Unadapted instruction-following model, with full-contract context or overlapping windows according to the established context plan. |
| Instruction Fine-Tuning | Completion-only supervised adaptation with QLoRA; the same context plan as the baseline. |
| Advanced RAG | Frozen generator with contract-local BM25 and dense retrieval, reciprocal rank fusion, cross-encoder reranking and context construction. |

### Instruction fine-tuning

- 4-bit NF4 base-weight quantisation with double quantisation during training.
- LoRA rank: 16; scaling alpha: 32; dropout: 0.05.
- Main training sample: 1,000 examples; one epoch.
- Training uses BF16 computation, with prompt tokens excluded from direct loss computation.
- The trained adapter is used with an FP16 base model for the formal inference comparison.

### Advanced RAG

- Token-based chunking: 384 source tokens, 96-token overlap.
- Sparse retriever: contract-local BM25.
- Dense retriever: [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3), using normalised embeddings and exact cosine similarity.
- Rank fusion: reciprocal rank fusion (RRF), constant 60.
- Cross-encoder: [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3).
- Up to 20 candidates per initial retriever, up to 20 fused candidates reranked and up to 15 passages selected for final context construction.
- Selected source intervals are merged and ordered within the associated contract, subject to the prompt budget.

The formal comparison uses NVIDIA L4 hardware, FP16 LLM inference, greedy decoding, a maximum formatted input of 7,648 tokens and a maximum generation budget of 512 tokens. The RAG configuration does not use the trained instruction fine-tuning adapter.

## 6. Main results

The following results are taken from the saved formal evaluation outputs in Notebook 09 (Sections 06C, 06D and 08C). They are not results of a new run.

| Metric | Baseline | Instruction Fine-Tuning | Advanced RAG |
| --- | ---: | ---: | ---: |
| Macro F1 (%) | 64.80 | **79.46** | 67.85 |
| Exact Match (%) | 55.00 | **71.00** | 59.33 |
| Answerable-only F1 (%) | 47.64 | **72.35** | 47.81 |
| Micro F1 (%) | 33.97 | **52.64** | 35.96 |
| Balanced answerability accuracy (%) | 77.59 | **86.74** | 79.72 |
| Verbatim grounding rate (%) | 64.14 | **95.57** | 51.23 |
| Mean measured pipeline duration per question (s) | 8.83 | 10.84 | **5.21** |

Both adapted configurations achieved statistically significant improvements in Macro F1 and Exact Match over the baseline after Holm correction. The statistical analysis includes paired comparisons and contract-cluster bootstrap confidence intervals (20,000 repetitions). The analysis plan was defined after descriptive results were available; the tests should not be interpreted as preregistered confirmatory evidence.

Advanced RAG reduced input-token consumption by 59.48% and measured pipeline duration by 40.97% relative to the baseline. These timings do not represent total training, indexing or deployment lifecycle costs.

For 74 of the 89 answerable questions, the final RAG context covered every reference span. Of those 74 questions, 57 did not achieve exact match, including four incomplete predictions. This descriptive finding indicates that complete reference-evidence coverage does not guarantee successful extraction.

### Evaluation notes

- The shared scoring protocol handles multiple reference spans using one-to-one alignment and token overlap, rather than reproducing the original CUAD AUPR scoring procedure.
- Verbatim grounding measures source-text support, not legal correctness or hallucination rate.
- Incomplete predictions are retained and scored according to the frozen evaluation protocol.
- The predominance of questions without annotated answers makes answerable-only and balanced metrics important alongside aggregate scores.

## 7. Running the notebooks

### Environment

The data preparation stages use Python/Jupyter. Model development and formal inference were conducted using Google Colab and persistent Google Drive storage. Core libraries include `datasets`, `pandas`, `numpy`, `pyarrow`, `scikit-learn`, `scipy`, `matplotlib`, `torch`, `transformers`, `accelerate`, `peft` and `bitsandbytes`.

For local CPU-based data preparation, an example environment is:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install jupyterlab datasets pandas numpy pyarrow scikit-learn scipy matplotlib
```

This is a starter environment, not a complete pinned dependency lockfile. For model notebooks, use the setup and version checks in the notebooks and a compatible GPU/CUDA environment. The saved formal evaluation records document the actual inference software versions.

### Dataset and project paths

Download the official CUAD-QA Parquet files from the dataset source, preserving the train/test split. The data preparation notebooks expect the following layout under the project root:

```text
data/raw/cuad_qa/default/train/*.parquet
data/raw/cuad_qa/default/test/*.parquet
```

Several Colab notebooks use the following project root:

```text
/content/drive/MyDrive/Master_Thesis/code
```

Mount Google Drive when prompted and ensure that the project is located at that path, or consistently update the root configuration in every affected notebook. For local data preparation, launch Jupyter from the repository root and open the notebooks there.

```bash
jupyter lab
```

Execute Notebooks 01–09 in numerical order. Later notebooks depend on previous saved datasets, configurations, evaluation modules, adapters and handover manifests. They are not standalone entry points. Use their built-in validation and recovery procedures before reusing existing artefacts, and do not mix artefacts from incompatible runs.

A fresh end-to-end run requires the original dataset, model downloads, compatible packages, adequate disk space and GPU resources. The README does not claim that the notebooks have been independently rerun in a clean environment.

## 8. Research outputs

Notebook 09 exports publication-ready results under:

```text
reports/comparative_evaluation/final_results/formal_test_v1/
```

The saved final handover reports 15 CSV tables, nine figures in PNG and PDF formats, a research summary, export manifests and a final handover manifest (38 managed files in total). These artefacts are generated during execution; they should not be assumed to be present in a source-only clone.

The automated formal experiments are complete in the saved notebook record. Manual qualitative review and final manuscript verification are separate research tasks.

## 9. Limitations and responsible use

The findings are specific to the sampled CUAD questions, selected model, training sample, retrieval configuration, hardware and scoring protocol. They do not establish the universal superiority of either adaptation approach. The integrated fine-tuning-plus-RAG configuration is a future research direction, not a tested fourth method.

This repository is intended for academic research. Its outputs must not be treated as legal advice or as a substitute for qualified contractual review.

## 10. References and acknowledgements

Key methodological and dataset sources:

- Hendrycks et al. (2021), [CUAD: An Expert-Annotated NLP Dataset for Legal Contract Review](https://arxiv.org/abs/2103.06268).
- Hu et al. (2021), [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685).
- Dettmers et al. (2023), [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314).
- Lewis et al. (2020), [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401).
- Robertson and Zaragoza (2009), [The Probabilistic Relevance Framework: BM25 and Beyond](https://doi.org/10.1561/1500000019).
- Cormack et al. (2009), [Reciprocal Rank Fusion](https://doi.org/10.1145/1571941.1572114).
- Chen et al. (2024), [M3-Embedding](https://aclanthology.org/2024.findings-acl.137/).
- Pipitone and Alami (2024), [LegalBench-RAG](https://arxiv.org/abs/2408.10343).

For the complete academic bibliography, consult the accompanying dissertation, if it is made available.

## 11. Data, model and code licensing

CUAD and the pretrained models are governed by their respective upstream licences and terms. Consult their original repositories before redistribution. This README does not grant a new licence for the research code or any third-party assets. A repository-level licence should be selected only after the author's and institution's publication requirements have been confirmed.

Before publication, review notebooks and their saved outputs for credentials, private file paths, identifying information and any material not authorised for redistribution. Keep raw data, model checkpoints, caches and large generated artefacts outside Git unless their redistribution is permitted and intentionally configured.
