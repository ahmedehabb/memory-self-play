#!/usr/bin/env python3
"""Read saved validation artifacts; lexical/provenance diagnostics are not semantic judgements."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import statistics

STOP = set('a an the of to in on at for and or is was were be been it its this that with by from as about did do does has have had he she they them his her their i you we our my your me us'.split())
INFO = re.compile(r'<information>(.*?)</information>', re.S)
ABSTAIN = re.compile(r'\b(?:unknown|nothing|none)\b|no (?:information|record)|not (?:mentioned|specified|provided)|cannot|can.t', re.I)

def tokens(s):
    return set(re.findall(r'\w+', str(s or '').lower())) - STOP

def coverage(gold, text):
    return len(gold & tokens(text)) / len(gold) if gold else 0.0

def hits(response):
    found = []
    for block in INFO.findall(response or ''):
        try:
            value = json.loads(block)
        except (ValueError, TypeError):
            continue
        value = value.get('result', []) if isinstance(value, dict) else value
        if isinstance(value, list):
            found.extend(h for h in value if isinstance(h, dict) and 'fact' in h)
    return found

def read(path):
    with path.open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def raw_turns(path):
    result = {}
    for sample in json.load(path.open()):
        conv = 'locomo_' + sample['sample_id']
        turns = {}
        for key, session in sample['conversation'].items():
            if re.fullmatch(r'session_\d+', key):
                for r in session:
                    sid = re.sub(r'^D', 's', str(r['dia_id']))
                    turns[sid] = str(r.get('text', ''))
        result[conv] = turns
    return result

def analyze(run, step, raw):
    bank = json.load((run / f'val/step_{step:04d}_memory.json').open())
    questions = list(read(run / f'val/step_{step:04d}.jsonl'))
    bank_text = {c:' '.join(e['fact'] for e in v['entries']) for c,v in bank.items()}
    source_ids = {c:set(x for e in v['entries'] for x in e.get('source_span_ids', [])) for c,v in bank.items()}
    by_conv = defaultdict(list)
    for r in questions:
        by_conv[r['conversation']].append(r)
    counts, sums, losses, types, examples = Counter(), Counter(), Counter(), defaultdict(Counter), defaultdict(list)
    null, actual = [], []
    for r in questions:
        conv, gold = r['conversation'], tokens(r['gold'])
        raw_text = ' '.join(raw.get(conv, {}).values())
        evidence = set(r.get('evidence_ids') or [])
        counts['questions'] += 1
        counts['all_cited_sources_in_current_bank'] += bool(evidence) and evidence <= source_ids.get(conv,set())
        counts['any_cited_source_in_current_bank'] += bool(evidence & source_ids.get(conv,set()))
        responses = r.get('responses') or [r.get('response')]
        predictions = r.get('predictions') or [r.get('prediction')]
        scores = r.get('scores') or [r.get('score_canonical',r['score'])]
        for response,pred,score in zip(responses,predictions,scores):
            hs = hits(response)
            ret = ' '.join(h['fact'] for h in hs)
            ids = {h.get('id') for h in hs}
            ret_sources = set(x for e in bank[conv]['entries'] if e['id'] in ids for x in e.get('source_span_ids',[]))
            counts['samples'] += 1
            counts['returned_hits'] += len(hs)
            counts['searches_two_plus'] += len(INFO.findall(response or ''))>=2
            counts['missing_answer'] += pred is None
            counts['any_cited_source_retrieved'] += bool(evidence & ret_sources)
            counts['all_cited_sources_retrieved'] += bool(evidence) and evidence <= ret_sources
            # Text after the final observation is a behavior diagnostic, not proof of reasoning.
            tail=(response or '').rsplit('</information>',1)[-1]
            pre=tail.split('<answer>',1)[0]
            words=len(re.findall(r'\w+', re.sub(r'</?think>','',pre)))
            counts['post_retrieval_text_20plus_words'] += bool(hs) and words>=20
            sums['post_retrieval_words'] += words
            sums['response_chars'] += len(response or '')
            sums['prediction_words'] += len(str(pred or '').split())
            raw_cov,bank_cov,ret_cov = coverage(gold,raw_text),coverage(gold,bank_text[conv]),coverage(gold,ret)
            category = 'raw_lexical_gap' if raw_cov<.8 else 'bank_lexical_gap' if bank_cov<.8 else 'retrieval_lexical_gap' if ret_cov<.8 else 'answer_selection_or_form'
            subtype=category
            if category=='answer_selection_or_form':
                pt=tokens(pred)
                subtype='abstain_despite_lexical_support' if pred is None or ABSTAIN.search(str(pred)) else 'answer_extra_words' if coverage(gold,pred)>=.8 else 'answer_incomplete' if pt and len(pt & gold)/len(pt)>=.8 else 'answer_other'
            lost=1-float(score)
            losses[category]+=lost
            losses[subtype] += lost if subtype!=category else 0
            sums['f1'] += float(score)
            types[r['qtype']][category] += lost
            types[r['qtype']]['samples'] += 1
            counts['ret_fact_gold_80pct'] += ret_cov>=.8
            if ret_cov>=.8:sums['f1_when_ret_fact_gold_80pct'] += float(score)
            if lost>.6 and len(examples[subtype])<5:
                examples[subtype].append({'question':r['question'],'gold':r['gold'],'prediction':pred,'f1':score,'qtype':r['qtype'],'raw_gold_coverage':raw_cov,'bank_gold_coverage':bank_cov,'retrieved_gold_coverage':ret_cov,'retrieved_facts':[h['fact'] for h in hs][:6],'evidence':sorted(evidence)})
        # A deterministic unrelated-question retrieval baseline in the same conversation.
        peers=by_conv[conv];other=peers[(peers.index(r)+1)%len(peers)]
        def single_span(texts):
            return max((coverage(gold,t) for t in texts),default=0)
        actual.append(single_span([h['fact'] for h in hits(responses[0])]))
        null.append(single_span([h['fact'] for h in hits((other.get('responses') or [other.get('response')])[0])]))
    n=counts['samples']
    means = {k:v/n for k,v in sums.items()}
    means['f1_when_ret_fact_gold_80pct'] = sums['f1_when_ret_fact_gold_80pct'] / max(1, counts['ret_fact_gold_80pct'])
    return {'run':str(run),'step':step,'counts':dict(counts),'rates':{k:v/(counts['questions'] if k in ('all_cited_sources_in_current_bank','any_cited_source_in_current_bank') else n) for k,v in counts.items() if k not in ['questions','samples']},'means':means,'loss_per_sample':{k:v/n for k,v in losses.items()},'by_type_loss':{q:{k:v/d['samples'] for k,v in d.items() if k!='samples'} for q,d in types.items()},'null_control':{'unit':'mean fraction of gold content tokens in best retrieved fact; not F1','actual':statistics.mean(actual),'other_question_same_conversation':statistics.mean(null)},'examples':dict(examples),'warning':'Lexical buckets are diagnostic, not semantic/causal loss attribution. Raw text excludes image captions and dates; temporal/inference gaps need manual checking. Current provenance is not semantic sufficiency; history omitted.'}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('--step',type=int,required=True);p.add_argument('--raw',type=Path,default=Path('data/raw/locomo10.json'));p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=analyze(a.run,a.step,raw_turns(a.raw));a.output.write_text(json.dumps(result,indent=2));print(json.dumps({k:result[k] for k in ['step','counts','means','loss_per_sample','null_control']},indent=2))

if __name__=='__main__':main()
