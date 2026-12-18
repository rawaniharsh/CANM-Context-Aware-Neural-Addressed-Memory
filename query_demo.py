#!/usr/bin/env python3
"""Tiny CLI demo for a trained CANM-v1 checkpoint.

Example:
python query_demo.py --run final_seed_7 \
  --question 'Starting from entity_00042, follow reports_to then owns then annual_value and return the exact amount.'
"""
from __future__ import annotations
import argparse, json, re
from pathlib import Path
import torch
from learned_compositional_memory import AddressNet, LearnedCompositionalMemory, REL_NAMES

REL_TO_ID={name:i for i,name in enumerate(REL_NAMES)}

def parse_question(text: str):
    m=re.search(r'entity[_ -]?(\d+)',text.lower())
    if not m:
        raise ValueError('Question must contain an entity identifier such as entity_00042.')
    entity=int(m.group(1))
    rels=[]
    low=text.lower().replace(' ','_')
    positions=[]
    for name,rid in REL_TO_ID.items():
        at=low.find(name)
        if at>=0: positions.append((at,rid))
    rels=[rid for _,rid in sorted(positions)]
    if not rels:
        raise ValueError(f'Question must name one or more relations: {", ".join(REL_TO_ID)}')
    if rels[-1] != REL_TO_ID['annual_value']:
        raise ValueError('The final relation must be annual_value for this demo.')
    return entity,rels

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--run',required=True,help='Directory containing summary.json, a CANM checkpoint and objects.npy')
    ap.add_argument('--question',required=True)
    ap.add_argument('--abstain-threshold',type=float,default=None)
    args=ap.parse_args()
    p=Path(args.run); summary=json.loads((p/'summary.json').read_text())
    n=summary['n_entities']; dim=summary['dim']
    model=AddressNet(n,dim)
    checkpoint = p/'canm_address_only.pt' if (p/'canm_address_only.pt').exists() else p/'canm_v1.pt'
    if not checkpoint.exists():
        raise FileNotFoundError(f'No supported checkpoint found in {p}; expected canm_address_only.pt or canm_v1.pt')
    model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
    model.eval()
    objects=__import__('numpy').load(p/'objects.npy')
    memory=LearnedCompositionalMemory(model,objects)
    entity,rels=parse_question(args.question)
    if entity >= n: raise ValueError(f'Entity index {entity} outside [0,{n-1}]')
    starts=torch.tensor([entity],dtype=torch.long)
    paths=torch.tensor([rels],dtype=torch.long)
    with torch.no_grad():
        final,hopdata=memory.compose(starts,paths,soft=False,abstain_threshold=args.abstain_threshold)
    if final.sum().item()==0:
        print(json.dumps({'status':'ABSTAIN','reason':'No memory address passed the confidence threshold.'},indent=2))
        return
    value_id=int(final.argmax(-1).item())
    exact_value=100000.00 + value_id*37.13
    path_trace=[]
    for i,(obj_p,slot_p,confidence) in enumerate(hopdata):
        path_trace.append({'relation':REL_NAMES[rels[i]],'retrieved_object_id':int(obj_p.argmax(-1).item()),
                           'address_confidence':float(confidence.item())})
    print(json.dumps({'status':'ANSWERED','start_entity':entity,'relations':[REL_NAMES[r] for r in rels],
                      'exact_value_id':value_id,'exact_annual_value_usd':f'${exact_value:,.2f}',
                      'path_trace':path_trace},indent=2))

if __name__=='__main__': main()
