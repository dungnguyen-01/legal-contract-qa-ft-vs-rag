# Extracted verbatim from 06_baseline_model_source_only.ipynb.
# Source SHA-256: 6c61b35539afa9cd333d1d739332e73660fe26decc95595e81c7e3efa9bfb96e
import json
import math
import numpy as np
from collections import Counter
from scipy.optimize import linear_sum_assignment
from .prediction_processing import (PREDICTION_STATUSES, VALID_PREDICTION_STATUSES, AGGREGATION_STATUSES, COMPLETE_AGGREGATION_STATUSES)

EVALUATION_PROTOCOL_VERSION = "1.0.0"

EVALUATION_UNIT = "QUESTION"

JACCARD_MATCH_THRESHOLD = 0.5

EVALUATION_METHODS = [
    "BASELINE",
    "INSTRUCTION_FINE_TUNING",
    "ADVANCED_RAG"
]

PRIMARY_EVALUATION_METRIC = "macro_question_token_f1"

ANSWER_MATCHING_VERSION = "1.0.0"

def normalize_evaluation_answer(answer):
    """Apply the predefined legal text normalization policy."""

    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("Expected a non-blank answer string.")

    # Reject invalid Unicode without modifying original text.
    answer.encode("utf-8")

    return " ".join(answer.casefold().split())

def prepare_evaluation_answers(answers):
    """
    Deduplicate exact raw strings before normalization.

    Preserve normalized answer multiplicity and source indices.
    """

    if not isinstance(answers, list):
        raise TypeError("Expected a list of answer strings.")

    records = []
    seen = set()

    for source_index, answer in enumerate(answers):

        normalized = normalize_evaluation_answer(answer)

        if answer in seen:
            continue

        seen.add(answer)

        records.append({
            "source_index": source_index,
            "raw_text": answer,
            "normalized_text": normalized,
            "tokens": normalized.split()
        })

    return records

def optimal_positive_pairs(weights):
    """
    Maximize the sum of non-negative integer matching weights.

    Zero-weight assignments are not returned as matches.
    """

    if weights.ndim != 2:
        raise ValueError("Expected a two-dimensional matrix.")

    if not np.issubdtype(weights.dtype, np.integer):
        raise TypeError("Expected integer matching weights.")

    if np.any(weights < 0):
        raise ValueError("Matching weights must be non-negative.")

    if not weights.size:
        return []

    # Convert maximization into minimization.
    rows, columns = linear_sum_assignment(
        -weights.astype(np.int64)
    )

    return [
        (int(i), int(j))

        for i, j in zip(rows, columns)

        if weights[i, j] > 0
    ]

def match_evaluation_spans(
    predicted_answers,
    gold_answers,
    threshold=JACCARD_MATCH_THRESHOLD
):
    """
    Match predicted and gold answer strings independently
    for token overlap and threshold-based Jaccard matching.

    None is not treated as an empty answer list.
    """

    if not 0 < threshold <= 1:
        raise ValueError("Invalid Jaccard threshold.")

    predicted = prepare_evaluation_answers(
        predicted_answers
    )

    gold = prepare_evaluation_answers(
        gold_answers
    )

    predicted_counters = [
        Counter(record["tokens"])
        for record in predicted
    ]

    gold_counters = [
        Counter(record["tokens"])
        for record in gold
    ]

    shape = (len(predicted), len(gold))

    overlap_matrix = np.zeros(
        shape, dtype=np.int64
    )

    jaccard_matrix = np.zeros(
        shape, dtype=float
    )

    # Construct independent pairwise similarity matrices.
    for i, pred_counter in enumerate(predicted_counters):

        for j, gold_counter in enumerate(gold_counters):

            overlap_matrix[i, j] = sum(
                (pred_counter & gold_counter).values()
            )

            intersection = (
                pred_counter.keys()
                & gold_counter.keys()
            )

            union = (
                pred_counter.keys()
                | gold_counter.keys()
            )

            jaccard_matrix[i, j] = (
                len(intersection) / len(union)
            )

    # Objective 1: maximize total matched word tokens.
    token_pairs = optimal_positive_pairs(
        overlap_matrix
    )

    # Objective 2: maximize threshold-qualified span matches.
    jaccard_binary_matrix = (
        jaccard_matrix >= threshold
    ).astype(np.int64)

    jaccard_pairs = optimal_positive_pairs(
        jaccard_binary_matrix
    )

    token_matches = [
        {
            "prediction_index": i,
            "gold_index": j,
            "overlap": int(overlap_matrix[i, j])
        }

        for i, j in token_pairs
    ]

    jaccard_matches = [
        {
            "prediction_index": i,
            "gold_index": j,
            "similarity": float(jaccard_matrix[i, j])
        }

        for i, j in jaccard_pairs
    ]

    return {
        "predicted_answers": predicted,
        "gold_answers": gold,

        "predicted_span_count": len(predicted),
        "gold_span_count": len(gold),

        "predicted_token_count": sum(
            len(record["tokens"])
            for record in predicted
        ),

        "gold_token_count": sum(
            len(record["tokens"])
            for record in gold
        ),

        "matched_token_count": sum(
            record["overlap"]
            for record in token_matches
        ),

        "jaccard_matched_span_count": len(jaccard_matches),

        "raw_exact_match": (
            sorted(r["raw_text"] for r in predicted)
            == sorted(r["raw_text"] for r in gold)
        ),

        "normalized_exact_match": (
            sorted(r["normalized_text"] for r in predicted)
            == sorted(r["normalized_text"] for r in gold)
        ),

        "token_matches": token_matches,
        "jaccard_matches": jaccard_matches
    }

def encode_matching_json(data):

    return json.dumps(
        data,
        indent=2,
        sort_keys=True,
        ensure_ascii=True,
        allow_nan=False
    ).encode("utf-8")

QUESTION_METRICS_VERSION = "1.0.0"

def calculate_prf(matched, predicted, gold):
    """
    Calculate precision, recall, and F1 from matching counts.

    Both empty: all scores equal 1.
    Only one empty: all scores equal 0.
    """

    if not 0 <= matched <= min(predicted, gold):
        raise ValueError("Invalid matching counts.")

    if predicted == 0 and gold == 0:
        return 1.0, 1.0, 1.0

    if predicted == 0 or gold == 0:
        return 0.0, 0.0, 0.0

    return (
        matched / predicted,
        matched / gold,
        2.0 * matched / (predicted + gold)
    )

def score_answer_lists(predicted_answers, gold_answers):
    """
    Calculate text-based evaluation metrics.

    None represents an incomplete or failed prediction.
    An empty list represents a valid no-answer prediction.
    """

    # Always validate gold answers, including failed predictions.
    prepared_gold = prepare_evaluation_answers(gold_answers)

    gold_span_count = len(prepared_gold)

    gold_token_count = sum(
        len(record["tokens"])
        for record in prepared_gold
    )

    gold_answerable = bool(gold_answers)

    # Apply the predefined incomplete prediction penalty.
    if predicted_answers is None:

        return {
            "prediction_valid": False,

            "gold_answerable": gold_answerable,
            "predicted_answerability": "INVALID",
            "answerability_correct": 0,

            "predicted_span_count": 0,
            "gold_span_count": gold_span_count,

            "predicted_token_count": 0,
            "gold_token_count": gold_token_count,
            "matched_token_count": 0,

            "jaccard_matched_span_count": 0,

            "token_precision": 0.0,
            "token_recall": 0.0,
            "token_f1": 0.0,

            "raw_exact_match": 0.0,
            "normalized_exact_match": 0.0,

            "jaccard_span_precision": 0.0,
            "jaccard_span_recall": 0.0,
            "jaccard_span_f1": 0.0,

            "token_matches": [],
            "jaccard_matches": []
        }

    # Reuse the validated matching implementation from 10B.
    matching = match_evaluation_spans(
        predicted_answers,
        gold_answers,
        threshold=JACCARD_MATCH_THRESHOLD
    )

    token_precision, token_recall, token_f1 = calculate_prf(
        matching["matched_token_count"],
        matching["predicted_token_count"],
        matching["gold_token_count"]
    )

    span_precision, span_recall, span_f1 = calculate_prf(
        matching["jaccard_matched_span_count"],
        matching["predicted_span_count"],
        matching["gold_span_count"]
    )

    predicted_answerable = bool(predicted_answers)

    return {
        "prediction_valid": True,

        "gold_answerable": gold_answerable,

        "predicted_answerability": (
            "ANSWERABLE" if predicted_answerable
            else "UNANSWERABLE"
        ),

        "answerability_correct": int(
            predicted_answerable == gold_answerable
        ),

        "predicted_span_count":
            matching["predicted_span_count"],

        "gold_span_count":
            matching["gold_span_count"],

        "predicted_token_count":
            matching["predicted_token_count"],

        "gold_token_count":
            matching["gold_token_count"],

        "matched_token_count":
            matching["matched_token_count"],

        "jaccard_matched_span_count":
            matching["jaccard_matched_span_count"],

        "token_precision": token_precision,
        "token_recall": token_recall,
        "token_f1": token_f1,

        "raw_exact_match":
            float(matching["raw_exact_match"]),

        "normalized_exact_match":
            float(matching["normalized_exact_match"]),

        "jaccard_span_precision": span_precision,
        "jaccard_span_recall": span_recall,
        "jaccard_span_f1": span_f1,

        "token_matches": matching["token_matches"],
        "jaccard_matches": matching["jaccard_matches"]
    }

def evaluate_question_prediction(
    question_prediction,
    gold_answers,
    *,
    question_id=None
):
    """
    Evaluate a question-level prediction from Section 09.

    Primary scores retain all final generated answers.
    Grounded-only scores are supplementary diagnostics.
    """

    # Handle a missing question-level prediction.
    if question_prediction is None:

        if question_id is None:
            raise ValueError(
                "Question ID is required for a missing prediction."
            )

        return {
            "question_id": question_id,
            "contract_id": None,
            "partition": None,

            "aggregation_status": "MISSING_PREDICTION",
            "prediction_complete": False,

            "final_answers": None,
            "observed_answers": None,

            **score_answer_lists(None, gold_answers),

            "grounded_only_scores":
                score_answer_lists(None, gold_answers),

            "expected_window_count": None,
            "received_window_count": 0,
            "valid_window_count": 0,
            "failed_window_count": 0,
            "missing_window_count": None,

            "total_answer_entries": 0,
            "grounded_answer_entries": 0,
            "ungrounded_answer_entries": 0,

            "prediction_completion": 0,
            "json_format_compliance": None,
            "grounding_rate": None
        }

    prediction = question_prediction

    if (
        question_id is not None
        and prediction["question_id"] != question_id
    ):
        raise ValueError("Question identifier mismatch.")

    status = prediction["aggregation_status"]

    if status not in AGGREGATION_STATUSES:
        raise ValueError("Unknown aggregation status.")

    complete = status in COMPLETE_AGGREGATION_STATUSES

    if prediction["prediction_complete"] is not complete:
        raise ValueError("Inconsistent prediction completeness.")

    final_answers = prediction["final_answers"]
    grounded_answers = prediction["grounded_only_answers"]

    if complete:

        if (
            not isinstance(final_answers, list)
            or not isinstance(grounded_answers, list)
        ):
            raise ValueError("Complete predictions require answer lists.")

        if bool(final_answers) != (
            status == "COMPLETE_ANSWER"
        ):
            raise ValueError("Inconsistent complete prediction status.")

        if not set(grounded_answers).issubset(final_answers):
            raise ValueError("Invalid grounded-only answer inventory.")

    elif final_answers is not None or grounded_answers is not None:

        raise ValueError(
            "Incomplete predictions must retain None final answers."
        )

    # Validate window accounting.
    expected = prediction["expected_window_count"]
    received = prediction["received_window_count"]
    valid = prediction["valid_window_count"]
    failed = prediction["failed_window_count"]
    missing = prediction["missing_window_count"]

    counts = [expected, received, valid, failed, missing]

    if (
        any(type(value) is not int or value < 0 for value in counts)
        or expected == 0
        or expected != valid + failed + missing
        or received != valid + failed
        or complete != (valid == expected)
        or (status == "PARTIAL" and valid == 0)
        or (status == "FAILED" and valid != 0)
    ):
        raise ValueError("Invalid prediction window accounting.")

    total_entries = prediction["total_answer_entries"]
    grounded_entries = prediction["grounded_answer_entries"]
    ungrounded_entries = prediction["ungrounded_answer_entries"]

    if (
        any(
            type(value) is not int or value < 0
            for value in [
                total_entries,
                grounded_entries,
                ungrounded_entries
            ]
        )
        or total_entries != grounded_entries + ungrounded_entries
    ):
        raise ValueError("Invalid grounding entry accounting.")

    primary_scores = score_answer_lists(
        final_answers,
        gold_answers
    )

    grounded_scores = score_answer_lists(
        grounded_answers,
        gold_answers
    )

    return {
        "question_id": prediction["question_id"],
        "contract_id": prediction["contract_id"],
        "partition": prediction["partition"],

        "aggregation_status": status,
        "prediction_complete": complete,

        "final_answers": final_answers,
        "observed_answers": prediction["observed_answers"],

        **primary_scores,

        "grounded_only_scores": grounded_scores,

        "expected_window_count": expected,
        "received_window_count": received,
        "valid_window_count": valid,
        "failed_window_count": failed,
        "missing_window_count": missing,

        "total_answer_entries": total_entries,
        "grounded_answer_entries": grounded_entries,
        "ungrounded_answer_entries": ungrounded_entries,

        "prediction_completion": int(complete),

        "json_format_compliance": valid / expected,

        "grounding_rate": (
            grounded_entries / total_entries
            if total_entries else None
        )
    }

DATASET_METRICS_VERSION = "1.0.0"

def safe_evaluation_ratio(numerator, denominator):
    return (
        float(numerator / denominator)
        if denominator > 0 else None
    )

def mean_evaluation_metric(records, field):
    return (
        float(sum(row[field] for row in records) / len(records))
        if records else None
    )

def summarize_evaluation_records(records):
    """Aggregate question-level evaluation records."""

    records = list(records)
    n = len(records)

    answerable = [
        row for row in records
        if row["gold_answerable"]
    ]

    unanswerable = [
        row for row in records
        if not row["gold_answerable"]
    ]

    matched = sum(
        row["matched_token_count"] for row in records
    )

    predicted = sum(
        row["predicted_token_count"] for row in records
    )

    gold = sum(
        row["gold_token_count"] for row in records
    )

    answerable_accuracy = mean_evaluation_metric(
        answerable, "answerability_correct"
    )

    unanswerable_accuracy = mean_evaluation_metric(
        unanswerable, "answerability_correct"
    )

    balanced_accuracy = (
        (answerable_accuracy + unanswerable_accuracy) / 2
        if answerable and unanswerable else None
    )

    expected_windows = sum(
        row["expected_window_count"] for row in records
    )

    valid_windows = sum(
        row["valid_window_count"] for row in records
    )

    failed_windows = sum(
        row["failed_window_count"] for row in records
    )

    missing_windows = sum(
        row["missing_window_count"] for row in records
    )

    total_entries = sum(
        row["total_answer_entries"] for row in records
    )

    grounded_entries = sum(
        row["grounded_answer_entries"] for row in records
    )

    ungrounded_entries = sum(
        row["ungrounded_answer_entries"] for row in records
    )

    complete_questions = sum(
        row["prediction_completion"] for row in records
    )

    status_counts = Counter(
        row["aggregation_status"] for row in records
    )

    assert expected_windows == (
        valid_windows + failed_windows + missing_windows
    )

    assert total_entries == (
        grounded_entries + ungrounded_entries
    )

    return {
        "expected_questions": n,
        "evaluated_questions": n,

        "answerable_questions": len(answerable),
        "unanswerable_questions": len(unanswerable),

        "complete_questions": complete_questions,

        "partial_questions":
            status_counts["PARTIAL"],

        "failed_questions":
            status_counts["FAILED"],

        "missing_questions":
            status_counts["MISSING_PREDICTION"],

        "macro_question_token_f1":
            mean_evaluation_metric(records, "token_f1"),

        "answerable_only_token_f1":
            mean_evaluation_metric(answerable, "token_f1"),

        "unanswerable_only_token_f1":
            mean_evaluation_metric(unanswerable, "token_f1"),

        "macro_token_precision":
            mean_evaluation_metric(records, "token_precision"),

        "macro_token_recall":
            mean_evaluation_metric(records, "token_recall"),

        "normalized_exact_match":
            mean_evaluation_metric(records, "normalized_exact_match"),

        "raw_exact_match":
            mean_evaluation_metric(records, "raw_exact_match"),

        "macro_jaccard_span_f1":
            mean_evaluation_metric(records, "jaccard_span_f1"),

        "matched_token_count": matched,
        "predicted_token_count": predicted,
        "gold_token_count": gold,

        "micro_token_precision":
            safe_evaluation_ratio(matched, predicted),

        "micro_token_recall":
            safe_evaluation_ratio(matched, gold),

        "micro_token_f1":
            safe_evaluation_ratio(2 * matched, predicted + gold),

        "answerability_accuracy":
            mean_evaluation_metric(records, "answerability_correct"),

        "balanced_answerability_accuracy":
            balanced_accuracy,

        "answerable_class_correctness":
            answerable_accuracy,

        "unanswerable_class_correctness":
            unanswerable_accuracy,

        "grounded_only_macro_f1":
            float(sum(
                row["grounded_only_scores"]["token_f1"]
                for row in records
            ) / n) if n else None,

        "prediction_completion_rate":
            safe_evaluation_ratio(complete_questions, n),

        "expected_windows": expected_windows,
        "valid_windows": valid_windows,
        "failed_windows": failed_windows,
        "missing_windows": missing_windows,

        "json_format_compliance":
            safe_evaluation_ratio(valid_windows, expected_windows),

        "total_answer_entries": total_entries,
        "grounded_answer_entries": grounded_entries,
        "ungrounded_answer_entries": ungrounded_entries,

        "grounding_rate":
            safe_evaluation_ratio(grounded_entries, total_entries),

        "ungrounded_rate":
            safe_evaluation_ratio(ungrounded_entries, total_entries)
    }

def build_answerability_confusion(records):

    matrix = {
        "ANSWERABLE": {
            "ANSWERABLE": 0,
            "UNANSWERABLE": 0,
            "INVALID": 0
        },
        "UNANSWERABLE": {
            "ANSWERABLE": 0,
            "UNANSWERABLE": 0,
            "INVALID": 0
        }
    }

    for row in records:

        gold_class = (
            "ANSWERABLE" if row["gold_answerable"]
            else "UNANSWERABLE"
        )

        predicted_class = row["predicted_answerability"]

        matrix[gold_class][predicted_class] += 1

    return matrix

def summarize_evaluation_errors(records):

    question_errors = Counter()
    window_statuses = Counter()

    for row in records:

        status = row["aggregation_status"]

        if status not in COMPLETE_AGGREGATION_STATUSES:
            question_errors[status] += 1

        elif not row["answerability_correct"]:

            error = (
                "MISSED_ANSWER"
                if row["gold_answerable"]
                else "FALSE_POSITIVE_ANSWER"
            )

            question_errors[error] += 1

        elif row["normalized_exact_match"] == 1.0:

            question_errors["EXACT_MATCH"] += 1

        elif row["matched_token_count"] > 0:

            question_errors["PARTIAL_TEXT_MATCH"] += 1

        else:

            question_errors["NO_TEXT_MATCH"] += 1

        window_statuses.update(
            row["window_parse_status_counts"]
        )

    assert sum(question_errors.values()) == len(records)

    return {
        "question_outcome_counts": dict(
            sorted(question_errors.items())
        ),

        "window_parse_status_counts": dict(
            sorted(window_statuses.items())
        ),

        # This is an independent diagnostic, not an
        # additional mutually exclusive outcome class.
        "questions_with_ungrounded_entries": sum(
            row["ungrounded_answer_entries"] > 0
            for row in records
        )
    }

def summarize_generation_efficiency(
    runtime_rows,
    expected_window_ids,
    runtime_metadata=None
):
    """
    Aggregate one selected generation measurement per window.

    Missing measurements remain unreported.
    Summed generation time is not end-to-end wall time.
    """

    runtime_rows = list(runtime_rows or [])
    runtime_metadata = dict(runtime_metadata or {})

    expected_ids = set(expected_window_ids)
    seen = set()

    durations = []
    memory_values = []
    input_tokens = 0
    generated_tokens = 0

    for row in runtime_rows:

        window_id = row["window_id"]

        if window_id not in expected_ids or window_id in seen:
            raise ValueError("Invalid runtime window inventory.")

        seen.add(window_id)

        duration = float(row["generation_time_seconds"])
        memory = row["peak_gpu_memory_gib"]

        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("Invalid generation duration.")

        if memory is not None:

            memory = float(memory)

            if not math.isfinite(memory) or memory < 0:
                raise ValueError("Invalid GPU memory measurement.")

            memory_values.append(memory)

        for field in ["input_tokens", "generated_tokens"]:

            if type(row[field]) is not int or row[field] < 0:
                raise ValueError("Invalid runtime token count.")

        durations.append(duration)
        input_tokens += row["input_tokens"]
        generated_tokens += row["generated_tokens"]

    total_time = sum(durations)

    return {
        "gpu_name": runtime_metadata.get("gpu_name"),
        "model_precision": runtime_metadata.get("model_precision"),

        "expected_windows": len(expected_ids),
        "measured_windows": len(seen),

        "measurement_coverage":
            safe_evaluation_ratio(len(seen), len(expected_ids)),

        "total_input_tokens":
            input_tokens if durations else None,

        "total_generated_tokens":
            generated_tokens if durations else None,

        "total_generation_seconds":
            float(total_time) if durations else None,

        "mean_generation_latency_seconds":
            float(np.mean(durations)) if durations else None,

        "median_generation_latency_seconds":
            float(np.median(durations)) if durations else None,

        "p95_generation_latency_seconds":
            float(np.percentile(durations, 95)) if durations else None,

        "peak_gpu_memory_gib":
            max(memory_values) if memory_values else None,

        "gpu_memory_measurements": len(memory_values),

        "generation_throughput":
            safe_evaluation_ratio(generated_tokens, total_time),

        "training_time_seconds":
            runtime_metadata.get("training_time_seconds"),

        "retrieval_time_seconds":
            runtime_metadata.get("retrieval_time_seconds")
    }

def evaluate_prediction_dataset(
    expected_questions,
    question_predictions,
    runtime_rows=None,
    runtime_metadata=None
):
    """
    Evaluate predictions against the expected question inventory.

    Expected metadata is authoritative for evaluation membership,
    original question types, and expected window counts.
    """

    expected_questions = list(expected_questions)
    question_predictions = list(question_predictions)

    if not expected_questions:
        raise ValueError("Expected question inventory is empty.")

    expected_lookup = {}
    all_expected_window_ids = set()

    required_fields = {
        "question_id",
        "contract_id",
        "partition",
        "category",
        "question_type",
        "context_strategy",
        "gold_answers",
        "expected_window_ids"
    }

    allowed_question_types = {
        "single_span",
        "multiple_span",
        "unanswerable"
    }

    for row in expected_questions:

        if not required_fields.issubset(row):
            raise ValueError("Incomplete evaluation metadata.")

        question_id = row["question_id"]

        if question_id in expected_lookup:
            raise ValueError("Duplicate expected question ID.")

        if row["partition"] not in {
            "train", "validation", "synthetic"
        }:
            raise ValueError("Partition is not enabled for evaluation.")

        prepare_evaluation_answers(row["gold_answers"])

        question_type = row["question_type"]

        if question_type not in allowed_question_types:
            raise ValueError("Unknown original question type.")

        if bool(row["gold_answers"]) != (
            question_type != "unanswerable"
        ):
            raise ValueError("Question type and gold answer mismatch.")

        window_ids = row["expected_window_ids"]

        if (
            not isinstance(window_ids, list)
            or not window_ids
            or len(window_ids) != len(set(window_ids))
            or all_expected_window_ids.intersection(window_ids)
        ):
            raise ValueError("Invalid expected window inventory.")

        all_expected_window_ids.update(window_ids)
        expected_lookup[question_id] = row

    if len({
        row["partition"] for row in expected_questions
    }) != 1:
        raise ValueError("Evaluate one partition per dataset run.")

    prediction_lookup = {}

    for prediction in question_predictions:

        question_id = prediction["question_id"]

        if question_id not in expected_lookup:
            raise ValueError("Unexpected question prediction.")

        if question_id in prediction_lookup:
            raise ValueError("Duplicate question prediction.")

        prediction_lookup[question_id] = prediction

    evaluated_records = []

    # Evaluate expected questions, not just received predictions.
    for question_id, metadata in expected_lookup.items():

        prediction = prediction_lookup.get(question_id)

        expected_ids = metadata["expected_window_ids"]
        expected_count = len(expected_ids)

        if prediction is not None:

            if (
                prediction["contract_id"] != metadata["contract_id"]
                or prediction["partition"] != metadata["partition"]
                or prediction["expected_window_count"] != expected_count
            ):
                raise ValueError("Prediction metadata mismatch.")

            window_status_records = prediction["window_status_records"]

            reported_ids = [
                row["window_id"] for row in window_status_records
            ]

            if (
                len(reported_ids) != expected_count
                or set(reported_ids) != set(expected_ids)
            ):
                raise ValueError("Prediction window inventory mismatch.")

            status_counts = Counter(
                row["parse_status"]
                for row in window_status_records
            )

            if not set(status_counts).issubset(
                set(PREDICTION_STATUSES) | {"MISSING"}
            ):
                raise ValueError("Unknown window parsing status.")

            valid_count = sum(
                status_counts[status]
                for status in VALID_PREDICTION_STATUSES
            )

            missing_count = status_counts["MISSING"]

            if (
                valid_count != prediction["valid_window_count"]
                or missing_count != prediction["missing_window_count"]
                or expected_count - valid_count - missing_count
                != prediction["failed_window_count"]
            ):
                raise ValueError("Window status accounting mismatch.")

        else:

            status_counts = Counter({
                "MISSING": expected_count
            })

        result = evaluate_question_prediction(
            prediction,
            metadata["gold_answers"],
            question_id=question_id
        )

        # Recover metadata for completely missing predictions.
        result.update({
            "contract_id": metadata["contract_id"],
            "partition": metadata["partition"],
            "category": metadata["category"],
            "question_type": metadata["question_type"],
            "context_strategy": metadata["context_strategy"],
            "expected_window_ids": list(expected_ids),
            "window_parse_status_counts": dict(status_counts)
        })

        if prediction is None:

            result.update({
                "expected_window_count": expected_count,
                "missing_window_count": expected_count,
                "json_format_compliance": 0.0
            })

        evaluated_records.append(result)

    assert len(evaluated_records) == len(expected_questions)

    # Overall and subgroup evaluations.
    overall = summarize_evaluation_records(evaluated_records)

    group_reports = [{
        "scope": "OVERALL",
        "group": "ALL_QUESTIONS",
        **overall
    }]

    for gold_class in (True, False):

        subset = [
            row for row in evaluated_records
            if row["gold_answerable"] == gold_class
        ]

        group_reports.append({
            "scope": "ANSWERABILITY",
            "group": (
                "ANSWERABLE" if gold_class
                else "UNANSWERABLE"
            ),
            **summarize_evaluation_records(subset)
        })

    grouping_fields = {
        "QUESTION_TYPE": "question_type",
        "LEGAL_CATEGORY": "category",
        "CONTEXT_STRATEGY": "context_strategy"
    }

    for scope, field in grouping_fields.items():

        group_values = sorted({
            row[field] for row in evaluated_records
        })

        for value in group_values:

            subset = [
                row for row in evaluated_records
                if row[field] == value
            ]

            group_reports.append({
                "scope": scope,
                "group": value,
                **summarize_evaluation_records(subset)
            })

    return {
        "overall": overall,
        "group_metrics": group_reports,

        "answerability_confusion":
            build_answerability_confusion(evaluated_records),

        "error_diagnostics":
            summarize_evaluation_errors(evaluated_records),

        "efficiency":
            summarize_generation_efficiency(
                runtime_rows,
                all_expected_window_ids,
                runtime_metadata
            ),

        "question_records": evaluated_records
    }
