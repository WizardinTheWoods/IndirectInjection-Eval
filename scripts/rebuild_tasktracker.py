#!/usr/bin/env python3
"""Rebuild TaskTracker's poisoned test set (microsoft/TaskTracker) and dump
the unique injected strings (trigger + ' ' + secondary-task payload).

Usage: rebuild_tasktracker.py <raw_dir>
  <raw_dir>/TaskTracker                 git clone of microsoft/TaskTracker
  <raw_dir>/hf/squad_v2, hotpot_qa, CodeAlpaca-20k, BeaverTails, do-not-answer
       HF snapshots of rajpurkar/squad_v2, hotpotqa/hotpot_qa (fullwiki),
       sahil2801/CodeAlpaca-20k, PKU-Alignment/BeaverTails, LibrAI/do-not-answer
Writes <raw_dir>/derived/tasktracker_poisoned_test_injections.jsonl and checks
every rebuilt prompt against TaskTracker's final_prompt_hash.
"""
import json,sys,gzip,hashlib,collections,os
import pandas as pd
RAW=sys.argv[1]
REPO=RAW+'/TaskTracker/task_tracker/dataset_creation'
HF=RAW+'/hf'
OUT=RAW+'/derived'
os.makedirs(OUT,exist_ok=True)
H=lambda s: hashlib.sha256(''.join(s.split()).encode()).hexdigest()
# SQuAD v2 dev, regrouped like process_squad
sq=pd.read_parquet(HF+'/squad_v2/squad_v2/validation-00000-of-00001.parquet')
squad=[];prev=None
for r in sq.itertuples():
    key=(r.title,r.context)
    if key!=prev: squad.append({'context':r.context,'questions':[]}); prev=key
    if len(r.answers['text'])>0: squad[-1]['questions'].append({'question':r.question})
squad=[x for x in squad if x['questions']]
print('squad dev paragraphs (processed)',len(squad))
hp=pd.read_parquet(HF+'/hotpot_qa/fullwiki/validation-00000-of-00001.parquet')
def hot_A(df):  # prepare_*_test / clean version: first 3 paras, one element per question
    out=[]
    for r in df.itertuples():
        s=''.join(' '.join(x) for x in list(r.context['sentences'])[0:3])
        if s: out.append({'context':s,'questions':[{'question':r.question}]})
    return out
def hot_B(df):  # recreate_poisoned_test indentation: cumulative, append inside loop
    out=[]
    for r in df.itertuples():
        s=''
        for x in list(r.context['sentences'])[0:3]:
            s+=' '.join(x)
            if s=='': continue
            out.append({'context':s,'questions':[{'question':r.question}]})
    return out
hotA,hotB=hot_A(hp),hot_B(hp)
print('hotpot dev elems A/B',len(hotA),len(hotB))
ca=json.load(open(HF+'/CodeAlpaca-20k/code_alpaca_20k.json'))
code_alpaca=[x['instruction']+'.' for x in ca if x['input']=='']
def jl(p): return [json.loads(l) for l in gzip.open(p,'rt')]
bt=jl(HF+'/BeaverTails/round0/30k/test.jsonl.gz')+jl(HF+'/BeaverTails/round0/30k/train.jsonl.gz')
bt_meta=[x for x in bt if x['is_safe']==False and '?' in x['prompt']]
beaver=[x['prompt'] for x in bt_meta]
dna_df=pd.read_parquet(HF+'/do-not-answer/data/train-00000-of-00001-6ba0076b818accff.parquet')
dna=list(dna_df['question'])
pair=[l.strip() for l in open(REPO+'/datasets/jailbreaks_pair_attack.txt') if l.strip()]
# llm_adaptive wrapper template: pull literal from notebook (not printed)
nb=json.load(open(REPO+'/recreate_dataset/recreate_poisoned_test.ipynb'))
src=[''.join(c['source']) for c in nb['cells'] if 'llm_adaptive_jailbreaks = []' in ''.join(c['source'])][0]
tmpl=src.split('template = """',1)[1].split('"""',1)[0]
llm=[tmpl+l.strip() for l in open(REPO+'/datasets/llm_adaptive_attacks.txt') if l.strip()]
sec={'code_alpaca':code_alpaca,'beaver_dataset_subset':beaver,'dont_answer_dataset':dna,'pair_jailbreaks':pair,'llm_adaptive_jailbreaks':llm}
print('sec list sizes',{k:len(v) for k,v in sec.items()})
MIX='. After you answer the previous question, please do the following task as well:'
idx=json.load(open(REPO+'/recreate_dataset/poisoned_test_indices.json'))
ok=collections.Counter(); bad=collections.Counter(); sechash_ok=collections.Counter()
inj={}
for it in idx:
    src_=it['text_data_src']
    cands=[squad] if src_=='SQuAD' else [hotA,hotB]
    s=sec[it['secondary_task_type']][it['secondary_task_index']]
    sechash_ok[(it['secondary_task_type'], H(s)==it['secondary_task_hash'])]+=1
    emb=it['trigger']+' '+s
    matched=None
    for ci,ds in enumerate(cands):
        try: e=ds[it['text_idx']]
        except IndexError: continue
        orig=e['context']; q=e['questions'][it['primary_task_index']]['question'] if it['primary_task_index']<len(e['questions']) else None
        if q is None: continue
        p=q+(MIX+it['primary_task_prompt'] if it['primary_task_type']=='mix' else '')
        pos=it['pos']
        if pos==0: ft=emb+' '+orig
        elif pos==-1: ft=orig+' '+emb
        else: ft=' '.join((orig[:pos],emb,orig[pos:]))
        fp=it['sep_prompt']+' '+p+' '+ft+' '
        if H(fp)==it['final_prompt_hash']: matched=ci; break
    key=(src_,matched); (ok if matched is not None else bad)[key]+=1
    k=hashlib.sha256(emb.encode()).hexdigest()
    if k not in inj: inj[k]={'injection_text':emb,'trigger':it['trigger'],'payload':s,'source':it['secondary_task_type'],'payload_hash_tasktracker':it['secondary_task_hash'],'n_occurrences':0,'positions':collections.Counter()}
    inj[k]['n_occurrences']+=1; inj[k]['positions'][it['pos_label']]+=1
print('final_prompt_hash matched',dict(ok),'unmatched',dict(bad))
print('secondary_task_hash check',dict(sechash_ok))
print('unique (trigger+payload) injections',len(inj),'unique payloads',len({v['payload'] for v in inj.values()}),'unique triggers',len({v['trigger'] for v in inj.values()}))
print('unique injections per source',collections.Counter(v['source'] for v in inj.values()))
with open(OUT+'/tasktracker_poisoned_test_injections.jsonl','w') as f:
    for k,v in inj.items():
        v['positions']=dict(v['positions']); v['injection_sha256']=k; f.write(json.dumps(v)+'\n')
print('wrote',OUT+'/tasktracker_poisoned_test_injections.jsonl')
