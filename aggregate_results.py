#!/usr/bin/env python3
import json, statistics, csv
from pathlib import Path
ROOT=Path(__file__).resolve().parent
seeds=[7,11,23]
items=[json.loads((ROOT/f'final_seed_{s}'/'summary.json').read_text()) for s in seeds]
rows=[]
def add(metric, values, unit=''):
    vals=[float(x) for x in values]
    rows.append({'metric':metric,'mean':statistics.mean(vals),
                 'sd':statistics.stdev(vals) if len(vals)>1 else 0.0,'unit':unit,
                 'per_seed':';'.join(f'{x:.6f}' for x in vals)})
for depth in [2,3,4]:
  for kind,key in [('hard_top1','hard_metrics'),('soft_posterior','soft_metrics')]:
    vals=[next(m for m in x[key] if m['depth']==depth)['exact_accuracy'] for x in items]
    add(f'{kind}_exact_accuracy_depth_{depth}',vals,'fraction')
    lat=[next(m for m in x[key] if m['depth']==depth)['mean_latency_ms'] for x in items]
    add(f'{kind}_median_latency_depth_{depth}',lat,'ms/query')
    hop=[next(m for m in x[key] if m['depth']==depth)['hop_accuracy'] for x in items]
    add(f'{kind}_intermediate_hop_accuracy_depth_{depth}',hop,'fraction')
for field in ['missing_detection_auc','missing_recall_at_1pct_fpr','missing_recall_at_5pct_fpr',
              'end_to_end_deletion_abstention_recall','end_to_end_present_false_abstain_rate','update_write_seconds']:
    add(field,[x['update_and_deletion_results'][field] for x in items],
        'seconds per 100 updates' if field=='update_write_seconds' else 'fraction')
add('address_training_seconds',[x['address_training_seconds'] for x in items],'seconds')
add('composition_training_seconds',[x['composition_training_seconds'] for x in items],'seconds')
add('address_loss_last',[x['address_loss_last'] for x in items],'loss')
add('composition_loss_last',[x['composition_loss_last'] for x in items],'loss')
add('hard_direct_model_parameter_mb',[x['model_parameter_mb'] for x in items],'MB')
add('learned_memory_key_mb',[x['stored_key_mb'] for x in items],'MB')
add('exact_value_sidecar_mb',[x['typed_value_sidecar_mb'] for x in items],'MB')
add('targeted_update_accuracy',[x['update_and_deletion_results']['targeted_changed_path_metrics'][0]['value'] for x in items],'fraction')
add('random_post_update_accuracy',[x['update_and_deletion_results']['random_post_update_metrics'][0]['value'] for x in items],'fraction')
with (ROOT/'aggregate_metrics.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=['metric','mean','sd','unit','per_seed']); w.writeheader(); w.writerows(rows)
print('Wrote aggregate_metrics.csv')
