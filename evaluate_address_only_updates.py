#!/usr/bin/env python3
import json, csv
from pathlib import Path
import numpy as np, torch
from learned_compositional_memory import AddressNet, evaluate_updates
ROOT=Path(__file__).resolve().parent
rows=[]
for seed in (7,11,23):
    d=ROOT/f'address_only_seed_{seed}'
    s=json.loads((d/'summary.json').read_text())
    model=AddressNet(s['n_entities'],s['dim'])
    model.load_state_dict(torch.load(d/'canm_address_only.pt',map_location='cpu',weights_only=True)); model.eval()
    objects=np.load(d/'objects.npy')
    stats,targeted,random_df=evaluate_updates(model,objects,seed=seed+500,n_updates=100,n_queries=300)
    (d/'update_metrics.json').write_text(json.dumps(stats,indent=2))
    targeted.to_csv(d/'targeted_update_predictions.csv',index=False)
    random_df.to_csv(d/'random_post_update_predictions.csv',index=False)
    for k,v in stats.items():
        if isinstance(v,(int,float)):
            rows.append({'seed':seed,'metric':k,'value':v})
    print(seed, {k:stats[k] for k in ['missing_detection_auc','missing_recall_at_1pct_fpr','missing_recall_at_5pct_fpr','end_to_end_deletion_abstention_recall','end_to_end_present_false_abstain_rate','update_write_seconds']})
with (ROOT/'address_only_update_metrics.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=['seed','metric','value']);w.writeheader();w.writerows(rows)
