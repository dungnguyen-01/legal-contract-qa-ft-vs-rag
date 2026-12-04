# Formal Comparative Evaluation — Research Handover

**Research title:** Bridging the Domain Gap in Complex Legal Document Analysis: Empirical Comparison of Instruction Fine-Tuning vs Advanced RAG

## 1. Experimental Scope

- Dataset: CUAD.
- Formal test sample: 300 questions from 99 contracts.
- Answerable questions: 89.
- Unanswerable questions: 211.
- Legal clause categories: 41.
- Base model: Qwen/Qwen3-4B-Instruct-2507.
- Model revision: cdbee75f17c01a7cc42f958dc650907174af0554.
- Hardware: NVIDIA L4; FP16 inference.
- Raw generations: 1,388.
- Evaluated question-level predictions: 900.

## 2. Principal Experimental Results

| Method | Macro F1 (%) | Exact Match (%) | Mean pipeline latency (s) | Grounding (%) |
|---|---:|---:|---:|---:|
| BASELINE | 64.80 | 55.00 | 8.83 | 64.14 |
| FINE_TUNED | 79.46 | 71.00 | 10.84 | 95.57 |
| ADVANCED_RAG | 67.85 | 59.33 | 5.21 | 51.23 |

Instruction Fine-Tuning achieved the highest observed answer quality. Advanced RAG achieved the lowest measured pipeline latency and input-token consumption.

All six paired hypothesis tests remained statistically significant after Holm-Bonferroni correction.

## 3. Statistical Comparisons

| Comparison | Metric | Difference (pp) | 95% bootstrap CI (pp) | Holm-adjusted p |
|---|---|---:|---|---:|
| FINE_TUNED_VS_BASELINE | token_f1 | 14.6642 | [10.2207, 19.1183] | 2.920698e-08 |
| FINE_TUNED_VS_BASELINE | normalized_exact_match | 16.0000 | [11.0749, 20.9059] | 2.920698e-08 |
| ADVANCED_RAG_VS_BASELINE | token_f1 | 3.0504 | [0.5370, 5.7464] | 2.458446e-02 |
| ADVANCED_RAG_VS_BASELINE | normalized_exact_match | 4.3333 | [1.6447, 7.2664] | 7.523328e-03 |
| FINE_TUNED_VS_ADVANCED_RAG | token_f1 | 11.6138 | [6.8751, 16.2779] | 1.977924e-05 |
| FINE_TUNED_VS_ADVANCED_RAG | normalized_exact_match | 11.6667 | [6.2937, 16.8920] | 1.128749e-04 |

## 4. Retrieval and Generation Diagnostics

- 74 of 89 answerable questions received full gold evidence.
- 17 of those 74 questions achieved Exact Match.
- 53 had complete but non-exact predictions.
- Four had incomplete predictions.

Full retrieval coverage did not guarantee exact answer extraction. This is a descriptive observation, not a causal finding.

## 5. Thesis Tables

- `tables/table_01_main_results.csv`
- `tables/table_02_quality_metrics.csv`
- `tables/table_03_method_confidence_intervals.csv`
- `tables/table_04_paired_statistical_tests.csv`
- `tables/table_05_computational_efficiency.csv`
- `tables/table_06_relative_efficiency.csv`
- `tables/table_07_retrieval_top15.csv`
- `tables/table_08_retrieval_all_k.csv`
- `tables/table_09_subgroup_comparison.csv`
- `tables/table_10_error_distribution.csv`
- `tables/table_11_answerability_diagnostics.csv`
- `tables/table_12_grounding_diagnostics.csv`
- `tables/table_13_rag_coverage_analysis.csv`
- `tables/table_14_runtime_environment.csv`
- `tables/table_15_paired_descriptive_analysis.csv`

## 6. Figures and Suggested Captions

### figure_01_overall_answer_quality

Macro Question Token F1 and Normalized Exact Match with pointwise 95% contract-level cluster bootstrap confidence intervals (n=300).

- PNG: `figures/figure_01_overall_answer_quality.png`
- PDF: `figures/figure_01_overall_answer_quality.pdf`

### figure_02_paired_statistical_differences

Paired mean differences with pointwise 95% cluster bootstrap confidence intervals and Holm-adjusted p-values from two-sided CR1 cluster-robust t-tests.

- PNG: `figures/figure_02_paired_statistical_differences.png`
- PDF: `figures/figure_02_paired_statistical_differences.pdf`

### figure_03_quality_efficiency_tradeoff

Observed answer quality versus measured inference pipeline latency. Training, model loading, offline indexing and unmeasured overheads are excluded.

- PNG: `figures/figure_03_quality_efficiency_tradeoff.png`
- PDF: `figures/figure_03_quality_efficiency_tradeoff.pdf`

### figure_04_computational_efficiency

Total LLM input and generated tokens and measured pipeline time over the identical 300-question test sample.

- PNG: `figures/figure_04_computational_efficiency.png`
- PDF: `figures/figure_04_computational_efficiency.pdf`

### figure_05_retrieval_performance

Retrieval effectiveness across four frozen retrieval stages on 89 answerable questions. The vertical line identifies the fixed experimental top-k of 15.

- PNG: `figures/figure_05_retrieval_performance.png`
- PDF: `figures/figure_05_retrieval_performance.pdf`

### figure_06_subgroup_performance

Descriptive performance by question type and original paired context strategy. Context-strategy labels refer to the Baseline and Fine-Tuned context plan.

- PNG: `figures/figure_06_subgroup_performance.png`
- PDF: `figures/figure_06_subgroup_performance.pdf`

### figure_07_error_distribution

Mutually exclusive diagnostic outcomes among non-exact predictions. Exact-match outcomes are excluded from the visualisation, not from the original evaluation.

- PNG: `figures/figure_07_error_distribution.png`
- PDF: `figures/figure_07_error_distribution.pdf`

### figure_08_rag_evidence_coverage

Descriptive association between actual retrieved gold evidence coverage and RAG answer quality. The partial coverage group contains only two questions. The comparison is not causal.

- PNG: `figures/figure_08_rag_evidence_coverage.png`
- PDF: `figures/figure_08_rag_evidence_coverage.pdf`

### figure_09_evidence_grounding

Grounded and ungrounded answer-entry proportions. Grounding is assessed against available model evidence and is not equivalent to factual correctness or hallucination rate.

- PNG: `figures/figure_09_evidence_grounding.png`
- PDF: `figures/figure_09_evidence_grounding.pdf`

## 7. Research Limitations

- Results are specific to the fixed CUAD test sample, base model and evaluated experimental configurations.
- The test sample contains 300 questions across 99 contracts, including 89 answerable and 211 unanswerable questions.
- The statistical analysis plan was defined after observing descriptive results and was not preregistered.
- Statistical inference assumes independence between contract clusters and does not capture training-seed variability.
- Confidence intervals are pointwise rather than simultaneous.
- Subgroup and error analyses are descriptive and exploratory; small legal categories require cautious interpretation.
- Measured pipeline latency excludes training, model loading, offline indexing, prompt preparation and unmeasured overheads.
- Peak GPU memory represents generation-stage allocated memory, not the complete RAG pipeline memory footprint.
- Identical reported runtime versions do not guarantee identical hardware load across separate inference sessions.
- Grounding rates are evidence-relative and are not equivalent to factual accuracy or hallucination rates.
- Retrieval coverage and answer quality associations do not establish causal effects.
- Representative error cases have not undergone manual qualitative review.
- Final file integrity verification does not replace complete visual inspection of all publication figures.

## 8. Supporting Research Artifacts

- Evaluation: `../../evaluation/common_evaluation_test_v1/`
- Analysis: `../../analysis/paired_analysis_test_v1/`
- Original predictions: `../../predictions/`
- Retrieval: `../../retrieval/`

## 9. Remaining Thesis Preparation Tasks

- Manually review representative error cases.
- Visually inspect the complete figure set.
- Improve figure layout where necessary.
- Prepare the final thesis manuscript.

The formal computational experiment is complete. The thesis manuscript and manual qualitative review remain separate tasks.
