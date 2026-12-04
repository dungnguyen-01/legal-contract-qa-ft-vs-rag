# Extracted verbatim from 06_baseline_model_source_only.ipynb.
# Source SHA-256: 6c61b35539afa9cd333d1d739332e73660fe26decc95595e81c7e3efa9bfb96e
import json
import hashlib

def get_baseline_window_payload(window_id):
    """
    Restore question and original context text.

    Return model input fields only.
    """

    window = context_window_lookup.loc[window_id]

    source = context_question_lookup[
        window["question_id"]
    ]

    assert window["partition"] == source["partition"]
    assert window["contract_id"] == source["contract_id"]

    original_context = context_source_lookup[
        (
            source["partition"],
            source["contract_id"]
        )
    ]

    context = original_context[
        int(window["char_start"]):
        int(window["char_end"])
    ]

    assert hashlib.sha256(
        context.encode("utf-8")
    ).hexdigest() == window["context_sha256"]

    return {
        "question": source["question"],
        "context": context
    }

PREDICTION_SCHEMA_VERSION = "1.0.0"

VALID_PREDICTION_STATUSES = {
    "VALID_ANSWER",
    "VALID_NO_ANSWER"
}

PREDICTION_STATUSES = {
    "VALID_ANSWER",
    "VALID_NO_ANSWER",
    "INVALID_JSON",
    "INVALID_SCHEMA",
    "TRUNCATED",
    "GENERATION_ERROR",
    "INCOMPLETE_GENERATION"
}

GENERATION_FINISH_REASONS = {
    "EOS",
    "TOKEN_LIMIT",
    "RUNTIME_ERROR",
    "OTHER"
}

WINDOW_PREDICTION_FIELDS = [
    "raw_response",
    "finish_reason",
    "parse_status",
    "format_valid",
    "parsed_answers",
    "parsed_answer_count",
    "duplicate_answer_count",
    "error_detail"
]

def reject_duplicate_json_keys(pairs):
    """Reject ambiguous JSON objects with repeated keys."""

    result = {}

    for key, value in pairs:

        if key in result:
            raise ValueError(
                f"Duplicate JSON key: {key}"
            )

        result[key] = value

    return result

def reject_nonstandard_json_constant(value):
    """Reject NaN, Infinity, and other non-standard constants."""

    raise ValueError(
        f"Non-standard JSON constant: {value}"
    )

def build_parsing_result(
    raw_response,
    finish_reason,
    status,
    answers=None,
    error_detail=None
):
    """Construct a consistent window-level parsing result."""

    assert status in PREDICTION_STATUSES

    return {
        "raw_response": raw_response,

        "finish_reason": finish_reason,

        "parse_status": status,

        "format_valid": (
            status in VALID_PREDICTION_STATUSES
        ),

        "parsed_answers": answers,

        "parsed_answer_count": (
            len(answers)
            if answers is not None else None
        ),

        "duplicate_answer_count": (
            len(answers) - len(set(answers))
            if answers is not None else None
        ),

        "error_detail": error_detail
    }

def parse_model_response(
    raw_response,
    finish_reason
):
    """
    Parse a generated response without repairing its content.

    Invalid and incomplete outputs retain parsed_answers=None.
    Explicit no-answer outputs retain parsed_answers=[].
    """

    if finish_reason not in GENERATION_FINISH_REASONS:
        raise ValueError(
            f"Unknown finish reason: {finish_reason}"
        )

    if raw_response is not None and not isinstance(
        raw_response, str
    ):
        raise TypeError(
            "Raw response must be a string or None."
        )

    # Generation termination takes precedence over parsing.
    incomplete_statuses = {
        "RUNTIME_ERROR": "GENERATION_ERROR",
        "TOKEN_LIMIT": "TRUNCATED",
        "OTHER": "INCOMPLETE_GENERATION"
    }

    if finish_reason in incomplete_statuses:

        return build_parsing_result(
            raw_response,
            finish_reason,
            incomplete_statuses[finish_reason],
            error_detail=(
                f"Generation finished with {finish_reason}."
            )
        )

    # Only normally terminated generations are parsed.
    if raw_response is None or not raw_response.strip():

        return build_parsing_result(
            raw_response,
            finish_reason,
            "INVALID_JSON",
            error_detail="Empty generated response."
        )

    try:

        parsed = json.loads(
            raw_response,
            object_pairs_hook=reject_duplicate_json_keys,
            parse_constant=reject_nonstandard_json_constant
        )

    except (ValueError, RecursionError) as error:

        return build_parsing_result(
            raw_response,
            finish_reason,
            "INVALID_JSON",
            error_detail=str(error)
        )

    # Validate the top-level object.
    if not isinstance(parsed, dict) or set(parsed) != {
        "answers"
    }:

        return build_parsing_result(
            raw_response,
            finish_reason,
            "INVALID_SCHEMA",
            error_detail=(
                "Expected an object containing only 'answers'."
            )
        )

    answers = parsed["answers"]

    # Validate answer list structure.
    if not isinstance(answers, list):

        return build_parsing_result(
            raw_response,
            finish_reason,
            "INVALID_SCHEMA",
            error_detail="'answers' must be an array."
        )

    for index, answer in enumerate(answers):

        # Whitespace-only strings are not usable evidence.
        if not isinstance(answer, str) or not answer.strip():

            return build_parsing_result(
                raw_response,
                finish_reason,
                "INVALID_SCHEMA",
                error_detail=(
                    f"Answer {index} must be a non-blank string."
                )
            )

        # Ensure that evidence can be encoded and stored safely.
        try:
            answer.encode("utf-8")

        except UnicodeEncodeError:

            return build_parsing_result(
                raw_response,
                finish_reason,
                "INVALID_SCHEMA",
                error_detail=(
                    f"Answer {index} contains invalid Unicode."
                )
            )

    status = (
        "VALID_ANSWER"
        if answers else "VALID_NO_ANSWER"
    )

    # Preserve wording, whitespace, punctuation, and duplicates.
    # Evidence grounding and deduplication occur later.
    return build_parsing_result(
        raw_response,
        finish_reason,
        status,
        answers=answers
    )

EVIDENCE_GROUNDING_VERSION = "1.0.0"

GROUNDING_STATUSES = {
    "ALL_GROUNDED",
    "PARTIALLY_GROUNDED",
    "UNGROUNDED",
    "NO_ANSWER",
    "NOT_APPLICABLE"
}

def find_exact_evidence_occurrences(
    answer,
    context,
    window_char_start=0
):
    """
    Find all exact occurrences within the supplied context.

    Character offsets use half-open intervals [start, end).
    Overlapping occurrences are preserved.
    """

    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("Answer must be a non-blank string.")

    if not isinstance(context, str):
        raise TypeError("Context must be a string.")

    if type(window_char_start) is not int:
        raise TypeError("Window offset must be an integer.")

    if window_char_start < 0:
        raise ValueError("Window offset must be non-negative.")

    occurrences = []
    search_position = 0

    while True:

        local_start = context.find(
            answer,
            search_position
        )

        if local_start == -1:
            break

        local_end = local_start + len(answer)

        global_start = (
            window_char_start + local_start
        )

        global_end = (
            window_char_start + local_end
        )

        assert context[local_start:local_end] == answer

        occurrences.append({
            "local_start": local_start,
            "local_end": local_end,
            "global_start": global_start,
            "global_end": global_end
        })

        # Advance by one character to preserve
        # potentially overlapping occurrences.
        search_position = local_start + 1

    return occurrences

def ground_parsed_response(
    parsed_result,
    context,
    window_char_start=0
):
    """
    Ground parsed answers against the supplied context only.

    Invalid predictions remain distinct from valid no-answer.
    Duplicate answer strings and ambiguous offsets are preserved.
    """

    if not isinstance(context, str):
        raise TypeError("Context must be a string.")

    if type(window_char_start) is not int or window_char_start < 0:
        raise ValueError("Invalid window character offset.")

    if parsed_result["parse_status"] not in PREDICTION_STATUSES:
        raise ValueError("Unknown parsing status.")

    if not parsed_result["format_valid"]:

        assert parsed_result["parsed_answers"] is None

        return {
            "grounding_status": "NOT_APPLICABLE",
            "answer_grounding_records": None,
            "grounded_answer_count": None,
            "ungrounded_answer_count": None,
            "ambiguous_answer_count": None,
            "candidate_occurrence_count": None,
            "grounding_rate": None
        }

    answers = parsed_result["parsed_answers"]

    assert isinstance(answers, list)
    assert len(answers) == parsed_result["parsed_answer_count"]

    assert parsed_result["parse_status"] == (
        "VALID_ANSWER" if answers else "VALID_NO_ANSWER"
    )

    grounding_records = []

    for answer_index, answer in enumerate(answers):

        occurrences = find_exact_evidence_occurrences(
            answer=answer,
            context=context,
            window_char_start=window_char_start
        )

        match_count = len(occurrences)

        grounding_records.append({
            "answer_index": answer_index,
            "answer_text": answer,
            "grounded": match_count > 0,
            "ambiguous_location": match_count > 1,
            "match_count": match_count,
            "candidate_offsets": occurrences
        })

    grounded_count = sum(
        record["grounded"]
        for record in grounding_records
    )

    ungrounded_count = len(answers) - grounded_count

    ambiguous_count = sum(
        record["ambiguous_location"]
        for record in grounding_records
    )

    candidate_occurrence_count = sum(
        record["match_count"]
        for record in grounding_records
    )

    if not answers:
        status = "NO_ANSWER"

    elif grounded_count == len(answers):
        status = "ALL_GROUNDED"

    elif grounded_count == 0:
        status = "UNGROUNDED"

    else:
        status = "PARTIALLY_GROUNDED"

    return {
        "grounding_status": status,

        "answer_grounding_records": grounding_records,

        "grounded_answer_count": grounded_count,

        "ungrounded_answer_count": ungrounded_count,

        "ambiguous_answer_count": ambiguous_count,

        "candidate_occurrence_count":
            candidate_occurrence_count,

        "grounding_rate": (
            grounded_count / len(answers)
            if answers else None
        )
    }

def ground_window_prediction(window_id, parsed_result):
    """
    Ground a prediction against its original context window.

    No ground-truth annotations are accessed.
    """

    window = context_window_lookup.loc[window_id]

    payload = get_baseline_window_payload(
        window_id
    )

    assert set(payload) == {"question", "context"}

    context = payload["context"]

    window_start = int(window["char_start"])
    window_end = int(window["char_end"])

    assert len(context) == window_end - window_start

    grounding_result = ground_parsed_response(
        parsed_result=parsed_result,
        context=context,
        window_char_start=window_start
    )

    original_context = context_source_lookup[
        (
            window["partition"],
            window["contract_id"]
        )
    ]

    # Verify document-global offsets against original text.
    for record in (
        grounding_result["answer_grounding_records"] or []
    ):

        for occurrence in record["candidate_offsets"]:

            start = occurrence["global_start"]
            end = occurrence["global_end"]

            assert window_start <= start < end <= window_end

            assert (
                original_context[start:end]
                == record["answer_text"]
            )

    return {
        "window_id": window_id,
        "question_id": window["question_id"],
        "contract_id": window["contract_id"],
        "partition": window["partition"],
        "window_char_start": window_start,
        "window_char_end": window_end,
        **parsed_result,
        **grounding_result
    }

PREDICTION_AGGREGATION_VERSION = "1.0.0"

AGGREGATION_STATUSES = {
    "COMPLETE_ANSWER",
    "COMPLETE_NO_ANSWER",
    "PARTIAL",
    "FAILED"
}

COMPLETE_AGGREGATION_STATUSES = {
    "COMPLETE_ANSWER",
    "COMPLETE_NO_ANSWER"
}

def aggregate_question_predictions(
    question_id,
    contract_id,
    partition,
    expected_window_ids,
    window_predictions
):
    """
    Aggregate window-level predictions without gold annotations.

    Incomplete predictions retain observed answers for diagnostics
    but do not produce a complete final answer list.
    """

    expected_ids = list(expected_window_ids)

    if not expected_ids:
        raise ValueError("Expected window inventory is empty.")

    if len(expected_ids) != len(set(expected_ids)):
        raise ValueError("Duplicate expected window identifiers.")

    expected_set = set(expected_ids)
    prediction_lookup = {}

    # Validate window membership and prediction identity.
    for prediction in window_predictions:

        window_id = prediction["window_id"]

        if window_id not in expected_set:
            raise ValueError(
                f"Unexpected window identifier: {window_id}"
            )

        if window_id in prediction_lookup:
            raise ValueError(
                f"Duplicate window prediction: {window_id}"
            )

        if (
            prediction["question_id"] != question_id
            or prediction["contract_id"] != contract_id
            or prediction["partition"] != partition
        ):
            raise ValueError("Prediction identity mismatch.")

        prediction_lookup[window_id] = prediction

    answer_lookup = {}

    missing_window_ids = []
    failed_window_ids = []
    valid_window_ids = []
    window_status_records = []

    total_answer_entries = 0
    grounded_answer_entries = 0
    ungrounded_answer_entries = 0

    # Use expected window order for deterministic aggregation.
    for window_id in expected_ids:

        if window_id not in prediction_lookup:

            missing_window_ids.append(window_id)

            window_status_records.append({
                "window_id": window_id,
                "parse_status": "MISSING",
                "grounding_status": "NOT_APPLICABLE"
            })

            continue

        prediction = prediction_lookup[window_id]
        parse_status = prediction["parse_status"]

        if parse_status not in PREDICTION_STATUSES:
            raise ValueError("Unknown prediction parsing status.")

        window_status_records.append({
            "window_id": window_id,
            "parse_status": parse_status,
            "grounding_status": prediction["grounding_status"]
        })

        if parse_status not in VALID_PREDICTION_STATUSES:

            assert not prediction["format_valid"]
            assert prediction["parsed_answers"] is None
            assert prediction["answer_grounding_records"] is None
            assert prediction["grounding_status"] == "NOT_APPLICABLE"

            failed_window_ids.append(window_id)
            continue

        valid_window_ids.append(window_id)

        answers = prediction["parsed_answers"]
        grounding_records = prediction["answer_grounding_records"]

        assert prediction["format_valid"]
        assert isinstance(answers, list)
        assert isinstance(grounding_records, list)
        assert len(answers) == len(grounding_records)

        assert parse_status == (
            "VALID_ANSWER" if answers else "VALID_NO_ANSWER"
        )

        for answer_index, record in enumerate(grounding_records):

            answer = record["answer_text"]

            assert record["answer_index"] == answer_index
            assert answer == answers[answer_index]

            occurrences = record["candidate_offsets"]
            grounded = bool(record["grounded"])

            assert grounded == bool(occurrences)
            assert record["match_count"] == len(occurrences)

            total_answer_entries += 1
            grounded_answer_entries += int(grounded)
            ungrounded_answer_entries += int(not grounded)

            if answer not in answer_lookup:

                answer_lookup[answer] = {
                    "answer_text": answer,
                    "source_window_ids": set(),
                    "grounded_window_ids": set(),
                    "ungrounded_window_ids": set(),
                    "candidate_locations": set(),
                    "source_entries": []
                }

            item = answer_lookup[answer]

            item["source_window_ids"].add(window_id)

            if grounded:
                item["grounded_window_ids"].add(window_id)
            else:
                item["ungrounded_window_ids"].add(window_id)

            for occurrence in occurrences:

                start = int(occurrence["global_start"])
                end = int(occurrence["global_end"])

                assert (
                    prediction["window_char_start"]
                    <= start < end
                    <= prediction["window_char_end"]
                )

                assert end - start == len(answer)

                assert start == (
                    prediction["window_char_start"]
                    + occurrence["local_start"]
                )

                assert end == (
                    prediction["window_char_start"]
                    + occurrence["local_end"]
                )

                # Identical global offsets are deduplicated.
                item["candidate_locations"].add((start, end))

            # Preserve original answer-level provenance.
            item["source_entries"].append({
                "window_id": window_id,
                "answer_index": answer_index,
                "grounded": grounded,
                "candidate_offsets": occurrences
            })

    # Convert internal sets into serializable records.
    aggregated_answer_records = []

    for answer, item in answer_lookup.items():

        locations = sorted(item["candidate_locations"])

        aggregated_answer_records.append({
            "answer_text": answer,

            "grounded": bool(item["grounded_window_ids"]),

            "mixed_grounding": bool(
                item["grounded_window_ids"]
                and item["ungrounded_window_ids"]
            ),

            "source_window_ids": sorted(
                item["source_window_ids"]
            ),

            "grounded_window_ids": sorted(
                item["grounded_window_ids"]
            ),

            "ungrounded_window_ids": sorted(
                item["ungrounded_window_ids"]
            ),

            "candidate_offsets": [
                {"global_start": start, "global_end": end}
                for start, end in locations
            ],

            "candidate_location_count": len(locations),

            "ambiguous_location": len(locations) > 1,

            "source_entry_count": len(item["source_entries"]),

            "source_entries": item["source_entries"]
        })

    observed_answers = list(answer_lookup)

    observed_grounded_answers = [
        record["answer_text"]
        for record in aggregated_answer_records
        if record["grounded"]
    ]

    observed_ungrounded_only_answers = [
        record["answer_text"]
        for record in aggregated_answer_records
        if not record["grounded"]
    ]

    complete = (
        len(valid_window_ids) == len(expected_ids)
    )

    if complete:
        aggregation_status = (
            "COMPLETE_ANSWER"
            if observed_answers else "COMPLETE_NO_ANSWER"
        )

    elif valid_window_ids:
        aggregation_status = "PARTIAL"

    else:
        aggregation_status = "FAILED"

    assert (
        len(valid_window_ids)
        + len(failed_window_ids)
        + len(missing_window_ids)
        == len(expected_ids)
    )

    assert (
        grounded_answer_entries
        + ungrounded_answer_entries
        == total_answer_entries
    )

    return {
        "question_id": question_id,
        "contract_id": contract_id,
        "partition": partition,

        "aggregation_status": aggregation_status,
        "prediction_complete": complete,

        "expected_window_count": len(expected_ids),
        "received_window_count": len(prediction_lookup),
        "valid_window_count": len(valid_window_ids),
        "failed_window_count": len(failed_window_ids),
        "missing_window_count": len(missing_window_ids),

        "valid_window_ids": valid_window_ids,
        "failed_window_ids": failed_window_ids,
        "missing_window_ids": missing_window_ids,

        "window_status_records": window_status_records,

        "total_answer_entries": total_answer_entries,
        "unique_answer_count": len(observed_answers),

        "duplicate_answer_entries": (
            total_answer_entries - len(observed_answers)
        ),

        "grounded_answer_entries": grounded_answer_entries,
        "ungrounded_answer_entries": ungrounded_answer_entries,

        "unique_grounded_answer_count": len(
            observed_grounded_answers
        ),

        "unique_ungrounded_only_answer_count": len(
            observed_ungrounded_only_answers
        ),

        "mixed_grounding_answer_count": sum(
            record["mixed_grounding"]
            for record in aggregated_answer_records
        ),

        "ambiguous_answer_count": sum(
            record["ambiguous_location"]
            for record in aggregated_answer_records
        ),

        # Partial observations remain available for diagnostics.
        "observed_answers": observed_answers,

        "observed_grounded_answers":
            observed_grounded_answers,

        "observed_ungrounded_only_answers":
            observed_ungrounded_only_answers,

        # Only complete predictions produce final answer lists.
        "final_answers": (
            observed_answers if complete else None
        ),

        "grounded_only_answers": (
            observed_grounded_answers if complete else None
        ),

        "aggregated_answer_records": aggregated_answer_records
    }

def aggregate_baseline_question(
    question_id,
    window_predictions
):
    """Aggregate predictions using the validated baseline plan."""

    source = context_question_lookup[question_id]

    predictions = list(window_predictions)

    for prediction in predictions:

        window_id = prediction["window_id"]

        if window_id not in context_window_lookup.index:
            raise ValueError("Unknown context window identifier.")

        window = context_window_lookup.loc[window_id]

        if (
            prediction["window_char_start"]
            != int(window["char_start"])

            or prediction["window_char_end"]
            != int(window["char_end"])
        ):
            raise ValueError("Window offset identity mismatch.")

    return aggregate_question_predictions(
        question_id=question_id,
        contract_id=source["contract_id"],
        partition=source["partition"],

        expected_window_ids=(
            expected_question_windows_lookup[question_id]
        ),

        window_predictions=predictions
    )

PREDICTION_FRAMEWORK_VERSION = "1.0.0"

RAW_WINDOW_RESPONSE_FIELDS = {
    "window_id",
    "raw_response",
    "finish_reason"
}

def process_baseline_question_predictions(
    question_id,
    raw_window_responses
):
    """
    Process raw responses through the complete prediction framework.

    Pipeline:
        Raw response -> JSON parsing -> Evidence grounding
        -> Question-level aggregation.

    Missing windows are retained as incomplete observations.
    """

    if question_id not in expected_question_windows_lookup:
        raise ValueError("Unknown question identifier.")

    expected_ids = expected_question_windows_lookup[
        question_id
    ]

    expected_set = set(expected_ids)
    response_lookup = {}

    # Validate all response identities before processing.
    for response in raw_window_responses:

        if (
            not isinstance(response, dict)
            or set(response) != RAW_WINDOW_RESPONSE_FIELDS
        ):
            raise ValueError("Invalid raw response schema.")

        window_id = response["window_id"]

        if window_id not in expected_set:
            raise ValueError(
                f"Unexpected window identifier: {window_id}"
            )

        if window_id in response_lookup:
            raise ValueError(
                f"Duplicate window response: {window_id}"
            )

        response_lookup[window_id] = response

    window_predictions = []

    # Process in the validated execution plan order.
    for window_id in expected_ids:

        if window_id not in response_lookup:
            continue

        response = response_lookup[window_id]

        parsed = parse_model_response(
            raw_response=response["raw_response"],
            finish_reason=response["finish_reason"]
        )

        grounded = ground_window_prediction(
            window_id,
            parsed
        )

        window_predictions.append(grounded)

    question_prediction = aggregate_baseline_question(
        question_id,
        window_predictions
    )

    return {
        "question_prediction": question_prediction,
        "window_predictions": window_predictions
    }

# New runtime binding only; original scoring/processing bodies are unchanged.
def bind_context(window_plan, question_lookup, source_lookup):
    global context_window_lookup, context_question_lookup
    global context_source_lookup, expected_question_windows_lookup
    context_window_lookup = window_plan.set_index("window_id", drop=False)
    context_question_lookup = question_lookup
    context_source_lookup = source_lookup
    expected_question_windows_lookup = {
        qid: group.sort_values("window_index")["window_id"].tolist()
        for qid, group in window_plan.groupby("question_id", sort=False)
    }
