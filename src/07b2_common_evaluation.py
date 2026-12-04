"""CPU-only paired CUAD evaluation using original Notebook 06 function bodies.
Run with %run from Colab after mounting Drive. --self-test is local-only.
"""
import ast
import hashlib
import importlib
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

SOURCE_SHA = '6c61b35539afa9cd333d1d739332e73660fe26decc95595e81c7e3efa9bfb96e'
ROOT = Path('/content/drive/MyDrive/Master_Thesis/code')
EVAL_DIR = ROOT / 'reports/instruction_fine_tuning/paired_validation_v1'
PACKAGE_NAME = 'cuad_common_v1'
PRED = {
    40: 'get_baseline_window_payload',
    42: 'PREDICTION_SCHEMA_VERSION VALID_PREDICTION_STATUSES PREDICTION_STATUSES GENERATION_FINISH_REASONS WINDOW_PREDICTION_FIELDS reject_duplicate_json_keys reject_nonstandard_json_constant build_parsing_result parse_model_response',
    44: 'EVIDENCE_GROUNDING_VERSION GROUNDING_STATUSES find_exact_evidence_occurrences ground_parsed_response ground_window_prediction',
    46: 'PREDICTION_AGGREGATION_VERSION AGGREGATION_STATUSES COMPLETE_AGGREGATION_STATUSES aggregate_question_predictions aggregate_baseline_question',
    48: 'PREDICTION_FRAMEWORK_VERSION RAW_WINDOW_RESPONSE_FIELDS process_baseline_question_predictions',
}
METRICS = {
    50: 'EVALUATION_PROTOCOL_VERSION EVALUATION_UNIT JACCARD_MATCH_THRESHOLD EVALUATION_METHODS PRIMARY_EVALUATION_METRIC',
    52: 'ANSWER_MATCHING_VERSION normalize_evaluation_answer prepare_evaluation_answers optimal_positive_pairs match_evaluation_spans encode_matching_json',
    54: 'QUESTION_METRICS_VERSION calculate_prf score_answer_lists evaluate_question_prediction',
    56: 'DATASET_METRICS_VERSION safe_evaluation_ratio mean_evaluation_metric summarize_evaluation_records build_answerability_confusion summarize_evaluation_errors summarize_generation_efficiency evaluate_prediction_dataset',
}

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024**2), b''):
            h.update(chunk)
    return h.hexdigest()

def object_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()

def put_once(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f'Existing artifact differs; preserved: {path}')
        return
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('wb') as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)
    assert path.read_bytes() == content

def put_json(path, value):
    put_once(path, (json.dumps(value, ensure_ascii=False, indent=2,
        sort_keys=True, allow_nan=False) + '\n').encode('utf-8'))

def extract(notebook, selection, literal_only=True):
    parts = []
    for index, names in selection.items():
        wanted = set(names.split())
        source = ''.join(notebook['cells'][index]['source'])
        found = set()
        for node in ast.parse(source).body:
            name = None
            if isinstance(node, ast.FunctionDef):
                name = node.name
            elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
            if name in wanted:
                if name in found:
                    raise ValueError(f'Duplicate definition: {name}')
                if isinstance(node, ast.Assign) and literal_only:
                    ast.literal_eval(node.value)
                parts.append(ast.get_source_segment(source, node))
                found.add(name)
        assert found == wanted, (index, wanted - found)
    return '\n\n'.join(parts) + '\n'

def install_framework(source_path, src_dir):
    if sha_file(source_path) != SOURCE_SHA:
        raise ValueError('Source notebook differs from the uploaded source-only notebook. Preserve the original and use the exact reviewed file.')
    nb = read_json(source_path)
    pkg = src_dir / PACKAGE_NAME
    header = '# Extracted verbatim from 06_baseline_model_source_only.ipynb.\n# Source SHA-256: ' + SOURCE_SHA + '\n'
    pred_code = header + 'import json\nimport hashlib\n\n' + extract(nb, PRED)
    pred_code += '''\n# New runtime binding only; original scoring/processing bodies are unchanged.\ndef bind_context(window_plan, question_lookup, source_lookup):\n    global context_window_lookup, context_question_lookup\n    global context_source_lookup, expected_question_windows_lookup\n    context_window_lookup = window_plan.set_index("window_id", drop=False)\n    context_question_lookup = question_lookup\n    context_source_lookup = source_lookup\n    expected_question_windows_lookup = {\n        qid: group.sort_values("window_index")["window_id"].tolist()\n        for qid, group in window_plan.groupby("question_id", sort=False)\n    }\n'''
    metric_code = header + ('import json\nimport math\nimport numpy as np\nfrom collections import Counter\n'
        'from scipy.optimize import linear_sum_assignment\n'
        'from .prediction_processing import (PREDICTION_STATUSES, VALID_PREDICTION_STATUSES, '
        'AGGREGATION_STATUSES, COMPLETE_AGGREGATION_STATUSES)\n\n') + extract(nb, METRICS)
    files = {'__init__.py': '# Shared CUAD evaluation framework v1.\n',
             'prediction_processing.py': pred_code, 'evaluation.py': metric_code}
    for name, code in files.items():
        compile(code, name, 'exec')
        put_once(pkg / name, code.encode('utf-8'))
    inventory = {name: sha_file(pkg / name) for name in files}
    put_json(pkg / 'source_manifest.json', {'source_sha256': SOURCE_SHA,
        'files': inventory, 'prediction_cells_zero_based': PRED,
        'evaluation_cells_zero_based': METRICS})
    sys.path.insert(0, str(src_dir))
    importlib.invalidate_caches()
    for name in [PACKAGE_NAME+'.evaluation', PACKAGE_NAME+'.prediction_processing', PACKAGE_NAME]:
        sys.modules.pop(name, None)
    pred = importlib.import_module(PACKAGE_NAME+'.prediction_processing')
    metrics = importlib.import_module(PACKAGE_NAME+'.evaluation')
    assert Path(pred.__file__).resolve() == (pkg / 'prediction_processing.py').resolve()
    assert Path(metrics.__file__).resolve() == (pkg / 'evaluation.py').resolve()
    return nb, pred, metrics, inventory

def regression_tests(nb, pred, metrics):
    # Reuse original, literal test fixtures without running notebook cells.
    fixtures = {}
    exec(extract(nb, {42: 'synthetic_parsing_cases',
                     52: 'matching_result_fields synthetic_matching_cases',
                     54: 'metric_test_fields synthetic_metric_cases'}, literal_only=False), {}, fixtures)
    counts = Counter()
    for name, raw, finish, status, answers in fixtures['synthetic_parsing_cases']:
        r = pred.parse_model_response(raw, finish)
        assert r['parse_status'] == status and r['parsed_answers'] == answers, name
        assert r['raw_response'] == raw and set(r) == set(pred.WINDOW_PREDICTION_FIELDS), name
        counts['parsing'] += 1
    for name, predicted, gold, expected in fixtures['synthetic_matching_cases']:
        r = metrics.match_evaluation_spans(predicted, gold)
        assert tuple(r[k] for k in fixtures['matching_result_fields']) == expected, name
        counts['matching'] += 1
    for name, predicted, gold, expected in fixtures['synthetic_metric_cases']:
        r = metrics.score_answer_lists(predicted, gold)
        assert all(math.isclose(r[k], v, rel_tol=1e-12, abs_tol=1e-12)
                   for k, v in zip(fixtures['metric_test_fields'], expected)), name
        counts['question_scoring'] += 1
    # Independent small end-to-end fixture: exact, empty and truncated.
    context = 'California and Texas.'
    plan, qmap, expected, raw = [], {}, [], {}
    for qid, gold, response, finish in [
        ('q1', ['California'], '{"answers":["California"]}', 'EOS'),
        ('q2', [], '{"answers":[]}', 'EOS'),
        ('q3', ['Texas'], '{"answers":["Texas"]}', 'TOKEN_LIMIT')]:
        wid = qid + ':0000'
        qmap[qid] = {'partition': 'validation', 'contract_id': 'c1', 'question': 'Synthetic question'}
        plan.append(dict(window_id=wid, question_id=qid, partition='validation', contract_id='c1',
            char_start=0, char_end=len(context), window_index=0,
            context_sha256=hashlib.sha256(context.encode()).hexdigest()))
        expected.append(dict(question_id=qid, contract_id='c1', partition='validation', category='SYNTHETIC',
            question_type='single_span' if gold else 'unanswerable', context_strategy='FULL_CONTEXT',
            gold_answers=gold, expected_window_ids=[wid]))
        raw[qid] = [dict(window_id=wid, raw_response=response, finish_reason=finish)]
    pred.bind_context(pd.DataFrame(plan), qmap, {('validation','c1'): context})
    result = metrics.evaluate_prediction_dataset(expected, [pred.process_baseline_question_predictions(q, raw[q])['question_prediction'] for q in qmap])
    assert math.isclose(result['overall']['macro_question_token_f1'], 2/3)
    assert result['overall']['valid_windows'] == 2 and result['overall']['failed_windows'] == 1
    assert result['question_records'][2]['token_f1'] == 0
    counts['end_to_end'] += 1
    return dict(counts)

def run(root=ROOT, eval_dir=EVAL_DIR):
    import pyarrow.parquet as pq
    source = eval_dir / '06_baseline_model_source_only.ipynb'
    nb, pred, metrics, module_hashes = install_framework(source, root / 'src')
    tests = regression_tests(nb, pred, metrics)
    print('PASS: Original framework recovered; regression cases:', tests)
    manifest_path = eval_dir / 'experiment_manifest.json'
    exp = read_json(manifest_path)
    exp_id = object_sha(exp)
    assert exp['partition'] == 'validation' and exp['official_test_accessed'] is False
    assert exp['methods'] == ['BASELINE', 'FINE_TUNED']
    qids, wids = exp['question_ids'], exp['window_ids']
    assert len(qids) == len(set(qids)) == 30
    assert len(wids) == len(set(wids)) == 56
    config_path = root / 'reports/instruction_fine_tuning/project_config.json'
    assert sha_file(config_path) == exp['project_config_sha256']
    config = read_json(config_path)
    assert config['model_id'] == exp['model_id'] and config['model_revision'] == exp['model_revision']
    def dataset_path(name):
        rec = config['datasets'][name]
        path = root / rec['path']
        assert sha_file(path) == rec['sha256'], name
        return path
    qpath = dataset_path('validation_questions')
    cpath = dataset_path('validation_contracts')
    plan_path = root / config['context_plan']['path']
    assert sha_file(plan_path) == config['context_plan']['sha256'] == exp['context_plan_sha256']
    # Gold is read only after inference has finished, for scoring only.
    qrows = pq.read_table(qpath, columns=['question_id','contract_id','question','category','question_type','answers','answer_count'],
        filters=[('question_id','in',qids)]).to_pylist()
    qlookup = {r['question_id']: r for r in qrows}
    assert len(qrows) == len(qlookup) == 30 and set(qlookup) == set(qids)
    cids = sorted({r['contract_id'] for r in qrows})
    crows = pq.read_table(cpath, columns=['contract_id','context'], filters=[('contract_id','in',cids)]).to_pylist()
    context_lookup = {('validation',r['contract_id']): r['context'] for r in crows}
    assert len(crows) == len(context_lookup) == 25
    plan = pd.read_csv(plan_path)
    plan = plan[plan['question_id'].isin(qids)].copy()
    assert len(plan) == 56 and plan['window_id'].is_unique and set(plan['window_id']) == set(wids)
    assert plan['partition'].eq('validation').all()
    assert not plan[['window_id','question_id','contract_id','char_start','char_end','window_index','context_sha256','formatted_input_tokens']].isna().any().any()
    for row in plan.itertuples(index=False):
        assert qlookup[row.question_id]['contract_id'] == row.contract_id
        ctx = context_lookup[('validation', row.contract_id)]
        assert 0 <= int(row.char_start) < int(row.char_end) <= len(ctx)
        assert hashlib.sha256(ctx[int(row.char_start):int(row.char_end)].encode('utf-8')).hexdigest() == row.context_sha256
    pred.bind_context(plan, {qid: {'partition':'validation','contract_id':r['contract_id'],'question':r['question']} for qid,r in qlookup.items()}, context_lookup)
    sample = pd.read_csv(eval_dir / 'evaluation_sample.csv')
    assert sample['question_id'].tolist() == qids
    sample_lookup = sample.set_index('question_id').to_dict('index')
    expected = []
    for qid in qids:
        q = qlookup[qid]
        ids = pred.expected_question_windows_lookup[qid]
        s = sample_lookup[qid]
        assert s['contract_id'] == q['contract_id'] and s['category'] == q['category'] and s['question_type'] == q['question_type']
        assert len(ids) == int(s['window_count'])
        strategy = 'FULL_CONTEXT' if len(ids) == 1 else 'SLIDING_WINDOW'
        assert strategy == s['context_strategy']
        gold = [a['text'] for a in q['answers']]
        assert len(gold) == q['answer_count']
        kind = 'unanswerable' if not gold else 'single_span' if len(gold) == 1 else 'multiple_span'
        assert q['question_type'].lower() == kind
        expected.append(dict(question_id=qid, contract_id=q['contract_id'], partition='validation', category=q['category'],
            question_type=kind, context_strategy=strategy, gold_answers=gold, expected_window_ids=ids))
    assert sum(bool(r['gold_answers']) for r in expected) == 20
    assert len({w for r in expected for w in r['expected_window_ids']}) == 56
    window_lookup = plan.set_index('window_id').to_dict('index')
    # Recheck all 112 raw predictions, including mapping to the original plan.
    raw_inventory, records_by_method = {}, {}
    for method in exp['methods']:
        folder = eval_dir / method.lower()
        files = {wid: folder / (hashlib.sha256(wid.encode()).hexdigest() + '.json') for wid in wids}
        assert set(folder.glob('*.json')) == set(files.values())
        records = []
        for wid, path in files.items():
            envelope = read_json(path)
            row = envelope['payload']
            assert object_sha(row) == envelope['sha256']
            assert row['experiment_id'] == exp_id and row['method'] == method and row['window_id'] == wid
            assert row['question_id'] == window_lookup[wid]['question_id']
            assert row['finish_reason'] in pred.GENERATION_FINISH_REASONS
            assert isinstance(row['raw_response'], str)
            if 'input_tokens' in row:
                assert row['input_tokens'] == int(window_lookup[wid]['formatted_input_tokens'])
            raw_inventory[str(path.relative_to(eval_dir))] = sha_file(path)
            records.append(row)
        records_by_method[method] = records
    assert len(raw_inventory) == 112
    print('PASS: 30 questions, 56 windows per method, 112 raw predictions verified')
    results = {}
    for method, records in records_by_method.items():
        by_question = defaultdict(list)
        for r in records:
            by_question[r['question_id']].append({k:r[k] for k in ('window_id','raw_response','finish_reason')})
        processed = [pred.process_baseline_question_predictions(q, by_question[q]) for q in qids]
        runtime = [{k:r[k] for k in ('window_id','input_tokens','generated_tokens','generation_time_seconds','peak_gpu_memory_gib')}
                   for r in records if 'generation_time_seconds' in r]
        metadata = {'gpu_name': exp['gpu'], 'model_precision': exp['base_precision']}
        if method == 'FINE_TUNED':
            training = read_json(root / 'models/instruction_fine_tuning/training_checkpoints/main_v1/training_results.json')
            assert training['status'] == 'MAIN_TRAINING_COMPLETE'
            metadata['training_time_seconds'] = training['recorded_training_seconds']
        result = metrics.evaluate_prediction_dataset(expected, [r['question_prediction'] for r in processed], runtime_rows=runtime, runtime_metadata=metadata)
        overall = result['overall']
        assert overall['expected_questions'] == overall['evaluated_questions'] == 30
        assert overall['expected_windows'] == 56 and overall['missing_windows'] == 0
        for r in result['question_records']:
            if not r['prediction_complete']:
                assert r['token_f1'] == 0 and r['normalized_exact_match'] == 0
        results[method] = result
    # Preserve full metric records and compact CSVs. No inference files rewritten.
    out = eval_dir / 'common_evaluation_v1'
    keys = ['macro_question_token_f1','answerable_only_token_f1','unanswerable_only_token_f1','normalized_exact_match',
            'macro_token_precision','macro_token_recall','micro_token_f1','macro_jaccard_span_f1','answerability_accuracy',
            'balanced_answerability_accuracy','grounded_only_macro_f1','grounding_rate','json_format_compliance','prediction_completion_rate']
    comparison = []
    for k in keys:
        b, f = (results[m]['overall'][k] for m in exp['methods'])
        comparison.append({'metric':k,'baseline':b,'fine_tuned':f,'delta_percentage_points':(f-b)*100 if b is not None and f is not None else None})
    comparison_df = pd.DataFrame(comparison)
    groups = pd.concat([pd.DataFrame(r['group_metrics']).assign(method=m) for m,r in results.items()], ignore_index=True)
    question_rows = pd.concat([pd.DataFrame(r['question_records']).assign(method=m) for m,r in results.items()], ignore_index=True)
    paired = question_rows.pivot(index='question_id', columns='method', values='token_f1').reset_index()
    paired['delta_f1'] = paired['FINE_TUNED'] - paired['BASELINE']
    efficiency = pd.DataFrame([{'method':m, **r['efficiency']} for m,r in results.items()])
    for m,r in results.items():
        put_json(out / (m.lower()+'_evaluation.json'), r)
    tables = {'quality_comparison.csv':comparison_df,'group_metrics.csv':groups,'paired_question_f1.csv':paired,'efficiency.csv':efficiency}
    for name, df in tables.items():
        put_once(out / name, df.to_csv(index=False).encode('utf-8'))
    for relative, digest in raw_inventory.items():
        assert sha_file(eval_dir / relative) == digest
    assert object_sha(read_json(manifest_path)) == exp_id
    artifact_hashes = {p.name:sha_file(p) for p in sorted(out.iterdir()) if p.is_file() and p.name != 'evaluation_manifest.json'}
    put_json(out / 'evaluation_manifest.json', {'experiment_id':exp_id,'source_sha256':SOURCE_SHA,'module_hashes':module_hashes,
        'regression_cases':tests,'raw_prediction_hashes':raw_inventory,'artifact_hashes':artifact_hashes,
        'expected_questions':30,'expected_windows_per_method':56,'diagnostic_only':True,'official_test_accessed':False})
    print('\nPAIRED QUALITY COMPARISON (delta in percentage points)')
    from IPython.display import display
    display(comparison_df.round(6))
    print('\nCONTEXT STRATEGY COMPARISON')
    display(groups.loc[groups['scope']=='CONTEXT_STRATEGY',['method','group','expected_questions','macro_question_token_f1','answerable_only_token_f1','normalized_exact_match','grounding_rate']].round(6))
    print('\nPAIRED QUESTION OUTCOMES')
    print('Fine-tuned improved:', int((paired['delta_f1'] > 1e-12).sum()))
    print('Fine-tuned worse:', int((paired['delta_f1'] < -1e-12).sum()))
    print('Tied:', int((paired['delta_f1'].abs() <= 1e-12).sum()))
    print('\nCOMPUTATIONAL EFFICIENCY')
    display(efficiency.round(6))
    print('\nFINAL PAIRED EVALUATION STATUS')
    print('Shared framework:', root / 'src' / PACKAGE_NAME)
    print('Original synthetic regression cases:', tests)
    print('Paired questions: 30; windows per method: 56; verified predictions: 112')
    print('Raw predictions preserved: True')
    print('No model inference or training performed. No official test data accessed.')
    print('Results directory:', out)
    print('Paired evaluation complete: True')
    return results

if __name__ == '__main__':
    if '--self-test' in sys.argv:
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            nb,pred,metrics,_ = install_framework(Path(sys.argv[sys.argv.index('--self-test')+1]), Path(tmp))
            print('PASS:', regression_tests(nb,pred,metrics))
    else:
        paired_evaluation_results = run()
        paired_evaluation_complete = True
