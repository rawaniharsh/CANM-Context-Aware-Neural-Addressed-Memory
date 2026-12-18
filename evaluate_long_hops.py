#!/usr/bin/env python3
"""Evaluate address-only checkpoints on deeper compositions than training."""
import json, csv
from pathlib import Path
import numpy as np, torch
from learned_compositional_memory import AddressNet, evaluate
ROOT=Path(__file__).resolve().parent
rows=[]
for seed in (7,11,23):
    d=ROOT/f'address_only_seed_{seed}'
    s=json.loads((d/'summary.json').read_text())
    model=AddressNet(s['n_entities'],s['dim'])
    model.load_state_dict(torch.load(d/'canm_address_only.pt',map_location='cpu',weights_only=True))
    model.eval(); objects=np.load(d/'objects.npy')
    for soft in (True,False):
        metrics,_=evaluate(model,objects,depths=(2,3,4,5,6,7,8),n_queries=300,seed=seed+9000,soft=soft)
        for m in metrics:
            rows.append({'seed':seed,'mode':'soft' if soft else 'hard','depth':m.depth,'n':m.n,
                         'exact_accuracy':m.exact_accuracy,'hop_accuracy':m.hop_accuracy,
                         'mean_final_nll':m.mean_final_nll,'mean_latency_ms':m.mean_latency_ms})
with (ROOT/'long_hop_results.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print('wrote',ROOT/'long_hop_results.csv')
for mode in ('soft','hard'):
  print(mode)
  for depth in range(2,9):
    x=[r['exact_accuracy'] for r in rows if r['mode']==mode and r['depth']==depth]
    print(depth,round(float(np.mean(x)),4),round(float(np.std(x,ddof=1)),4))
