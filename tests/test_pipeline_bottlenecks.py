import json

import pytest

from scripts.analyze_pipeline_bottlenecks import analyze, hits


def test_information_parser_does_not_treat_dates_or_tool_metadata_as_facts():
    response = '<information>' + json.dumps({
        'result': [{'id': 'm1', 'fact': 'a bicycle', 'recorded_at': ['Paris']}],
        'queries_executed': ['Paris'],
    }) + '</information>'
    assert [h['fact'] for h in hits(response)] == ['a bicycle']
    assert hits('<information>not JSON</information>') == []


def test_loss_buckets_partition_loss_and_question_rates_use_question_count(tmp_path):
    val = tmp_path / 'val'; val.mkdir()
    (val / 'step_0001_memory.json').write_text(json.dumps({
        'c': {'entries': [{'id': 'm1', 'fact': 'Paris', 'source_span_ids': ['s1:1']}]},
    }))
    response = '<information>{"result":[{"id":"m1","fact":"Paris"}]}</information><answer>London</answer>'
    row = dict(conversation='c', question='Where?', gold='Paris', qtype='single_hop',
               evidence_ids=['s1:1'], responses=[response]*2, predictions=['London']*2,
               scores=[0.,0.], score=0.)
    (val / 'step_0001.jsonl').write_text(json.dumps(row)+'\n')
    result = analyze(tmp_path, 1, {'c': {'s1:1': 'Paris'}})
    assert result['rates']['all_cited_sources_in_current_bank'] == 1
    assert result['means']['f1_when_ret_fact_gold_80pct'] == 0
    primary = ('raw_lexical_gap', 'bank_lexical_gap', 'retrieval_lexical_gap', 'answer_selection_or_form')
    assert sum(result['loss_per_sample'].get(k, 0) for k in primary) == pytest.approx(1)
    assert result['loss_per_sample']['answer_other'] == 1
