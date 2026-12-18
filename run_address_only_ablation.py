import argparse, json, time
from pathlib import Path
import torch, numpy as np, pandas as pd
from learned_compositional_memory import set_seed, make_kb, AddressNet, train_address, evaluate

def run(seed, n=2500, dim=48, epochs=10, outdir=None):
    set_seed(seed); objects=make_kb(n,seed); model=AddressNet(n,dim)
    t=time.perf_counter(); losses=train_address(model,objects,epochs=epochs,seed=seed); train_sec=time.perf_counter()-t
    hard,hard_df=evaluate(model,objects,seed=seed+100,soft=False)
    soft,soft_df=evaluate(model,objects,seed=seed+100,soft=True)
    d=Path(outdir or f'address_only_seed_{seed}'); d.mkdir(parents=True,exist_ok=True)
    summary={'seed':seed,'n_entities':n,'n_facts':int(objects.size),'dim':dim,'address_epochs':epochs,
             'path_supervision_epochs':0,'address_training_seconds':train_sec,
             'address_loss_first':losses[0],'address_loss_last':losses[-1],
             'hard_metrics':[m.__dict__ for m in hard],'soft_metrics':[m.__dict__ for m in soft],
             'note':'Address-only ablation. It trains every one-hop subject/relation pair; a shared learned address function is repeatedly applied along unseen path depths.'}
    (d/'summary.json').write_text(json.dumps(summary,indent=2)); torch.save(model.state_dict(),d/'canm_address_only.pt')
    np.save(d/'objects.npy',objects); hard_df.to_csv(d/'predictions_hard.csv',index=False); soft_df.to_csv(d/'predictions_soft.csv',index=False)
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--seed',type=int,required=True); p.add_argument('--outdir',default=None); a=p.parse_args()
    print(json.dumps(run(a.seed,outdir=a.outdir),indent=2))
