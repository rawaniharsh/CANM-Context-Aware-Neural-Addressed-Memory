#!/usr/bin/env python3
"""Export the deterministic naturalistic synthetic corpus used by CANM-v2."""
import csv, json, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import run_sprint04 as r

seed=int(sys.argv[1]) if len(sys.argv)>1 else 7
n_entities=int(sys.argv[2]) if len(sys.argv)>2 else 2500
n_queries=int(sys.argv[3]) if len(sys.argv)>3 else 600
out=ROOT.parent/'dataset'
out.mkdir(parents=True,exist_ok=True)
r.set_seed(seed)
entities=r.make_entities(n_entities,seed)
facts=r.make_kb(entities,seed)
amap=r.alias_map(entities)
docs=r.build_docs(entities,facts,seed,amap)
queries=r.make_queries(entities,facts,seed,n_queries)

with (out/f'seed{seed}_entities.jsonl').open('w') as f:
    for e in entities:
        row={k:e[k] for k in ['id','name','short','role','division','region','group','profile']}
        row['aliases']=[e['name'],e['short']]+([e['shared_alias']] if 'shared_alias' in e else [])
        f.write(json.dumps(row,ensure_ascii=False)+'\n')
with (out/f'seed{seed}_documents.jsonl').open('w') as f:
    for d in docs:
        f.write(json.dumps(d,ensure_ascii=False)+'\n')
with (out/f'seed{seed}_facts.csv').open('w',newline='') as f:
    w=csv.writer(f); w.writerow(['subject_id','relation','relation_id','object','is_scalar'])
    for (s,rid),obj in facts.items():
        w.writerow([s,r.RELATIONS[rid],rid,obj,int(rid==3)])
with (out/f'seed{seed}_queries.jsonl').open('w') as f:
    for q in queries:
        row={k:q[k] for k in ['qid','depth','start','path','states','answer','phrases','text','anchor']}
        f.write(json.dumps(row,ensure_ascii=False)+'\n')
print(json.dumps({'seed':seed,'entities':len(entities),'facts':len(facts),'documents':len(docs),'queries':len(queries),'out_dir':str(out)},indent=2))
