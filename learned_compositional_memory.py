#!/usr/bin/env python3
"""Learned-address, differentiable compositional neural memory (CANM-v1).

This is a research prototype, not a reproduction of PANINI/MEMORILLA/MoM.
It learns a query-address network and a separate memory-key network. Stored
values are exact integer IDs (a typed value sidecar); multi-hop retrieval is
composed differentiably by converting the retrieved object distribution into
the next entity state.

The query parser is deliberately outside the model: it resolves entity names
and relation phrases to IDs. A later study must include learned entity linking.
"""
from __future__ import annotations
import argparse, json, math, os, random, time, statistics, platform
from pathlib import Path
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

REL_NAMES = ["reports_to", "owns", "located_at", "annual_value"]
N_REL = len(REL_NAMES)
VALUE_REL = 3


def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(1)


def make_kb(n_entities: int, seed: int):
    rng = np.random.default_rng(seed)
    # Each entity has exactly one outgoing record per relation. First three
    # relations point to entities; the final relation points to an exact value.
    objects = np.zeros((N_REL, n_entities), dtype=np.int64)
    for r in range(3):
        for s in range(n_entities):
            o = int(rng.integers(0, n_entities - 1))
            if o >= s: o += 1
            objects[r, s] = o
    objects[VALUE_REL] = np.arange(n_entities, dtype=np.int64)
    return objects


def make_paths(objects: np.ndarray, depths: List[int], n_per_depth: int, seed: int):
    rng = np.random.default_rng(seed)
    n = objects.shape[1]
    out = []
    for depth in depths:
        # depth counts individual memory reads; last read always returns scalar.
        n_edges = depth - 1
        for _ in range(n_per_depth):
            start = int(rng.integers(0, n))
            edges = [int(x) for x in rng.integers(0, 3, size=n_edges)]
            rels = edges + [VALUE_REL]
            cur = start
            states = [cur]
            for r in edges:
                cur = int(objects[r, cur]); states.append(cur)
            value = int(objects[VALUE_REL, cur])
            out.append((start, tuple(rels), tuple(states), value))
    return out


class AddressNet(nn.Module):
    def __init__(self, n_entities: int, dim: int = 64):
        super().__init__()
        self.entity = nn.Embedding(n_entities, dim)
        self.relation = nn.Embedding(N_REL, dim)
        self.query_net = nn.Sequential(
            nn.Linear(2 * dim, 2 * dim), nn.GELU(),
            nn.Linear(2 * dim, dim), nn.LayerNorm(dim)
        )
        self.key_net = nn.Sequential(
            nn.Linear(2 * dim, 2 * dim), nn.GELU(),
            nn.Linear(2 * dim, dim), nn.LayerNorm(dim)
        )
        nn.init.normal_(self.entity.weight, std=0.35)
        nn.init.normal_(self.relation.weight, std=0.35)

    def all_keys(self):
        n = self.entity.num_embeddings
        ids = torch.arange(n, device=self.entity.weight.device)
        e = self.entity(ids)
        keys = []
        for r in range(N_REL):
            rr = self.relation.weight[r].expand(n, -1)
            k = self.key_net(torch.cat([e, rr], dim=-1))
            keys.append(F.normalize(k, dim=-1))
        return torch.stack(keys, dim=0)  # [R, N, D]

    def query(self, entity_state: torch.Tensor, relations: torch.Tensor):
        r = self.relation(relations)
        q = self.query_net(torch.cat([entity_state, r], dim=-1))
        return F.normalize(q, dim=-1)

    def initial_state(self, entity_ids: torch.Tensor):
        return self.entity(entity_ids)


@dataclass
class Metrics:
    depth: int
    n: int
    exact_accuracy: float
    hop_accuracy: float
    mean_final_nll: float
    mean_latency_ms: float


class LearnedCompositionalMemory:
    def __init__(self, model: AddressNet, objects: np.ndarray, temperature: float = 0.07):
        self.model = model
        self.temperature = temperature
        self.objects = torch.tensor(objects, dtype=torch.long)
        self.active = torch.ones_like(self.objects, dtype=torch.bool)
        self._keys = None
        self.refresh()

    @torch.no_grad()
    def refresh(self):
        self.model.eval()
        self._keys = self.model.all_keys().detach()

    def read(self, state: torch.Tensor, rels: torch.Tensor, soft: bool = True,
             abstain_threshold: float | None = None):
        """Address memory slots, then map slot mass onto typed exact values.

        If a calibrated address-similarity threshold is supplied, a query whose
        nearest active memory key falls below it yields an empty read.
        """
        q = self.model.query(state, rels)
        logits = torch.empty((len(rels), self.objects.shape[1]), device=q.device)
        for r in range(N_REL):
            m = rels == r
            if m.any():
                logits[m] = q[m] @ self._keys[r].T / self.temperature
                logits[m] = logits[m].masked_fill(~self.active[r].unsqueeze(0), -1e9)
        # Return cosine-scale confidence (undo temperature scaling) so the
        # threshold is calibrated on the same units as max_address_similarity.
        confidence = logits.max(dim=-1).values * self.temperature
        slot_p = torch.softmax(logits, dim=-1)
        if abstain_threshold is not None:
            present = confidence >= abstain_threshold
            slot_p = slot_p * present.float().unsqueeze(-1)
        if not soft:
            # Straight-through hard addressing for inference tests.
            idx = slot_p.argmax(dim=-1)
            hard = F.one_hot(idx, num_classes=slot_p.shape[-1]).float()
            slot_p = hard
        # Convert slot posterior into posterior over exact object IDs.
        out = torch.zeros_like(slot_p)
        for r in range(N_REL):
            m = rels == r
            if m.any():
                ids = self.objects[r]
                valid = self.active[r].float()
                # Boolean-indexed tensors are copies; assign the scatter result back.
                tmp = torch.zeros((int(m.sum()), out.shape[1]), device=out.device)
                tmp.scatter_add_(1, ids.expand(int(m.sum()), -1), slot_p[m] * valid)
                out[m] = tmp
        return out, slot_p, confidence

    @torch.no_grad()
    def max_address_similarity(self, subjects: torch.Tensor, relations: torch.Tensor):
        """Maximum cosine address similarity among currently active slots."""
        q = self.model.query(self.model.initial_state(subjects), relations)
        scores = torch.empty((len(relations), self.objects.shape[1]), device=q.device)
        for r in range(N_REL):
            m = relations == r
            if m.any():
                scores[m] = q[m] @ self._keys[r].T
                scores[m] = scores[m].masked_fill(~self.active[r].unsqueeze(0), -1e9)
        return scores.max(dim=-1).values

    def compose(self, starts, paths, soft=False, abstain_threshold: float | None = None):
        """Compositional multi-hop retrieval: each read's object becomes the next address state."""
        state = self.model.initial_state(starts)
        alive = torch.ones(len(starts), dtype=torch.bool, device=state.device)
        all_hop = []
        final_probs = None
        for h in range(paths.shape[1]):
            rel = paths[:, h]
            obj_p, slot_p, confidence = self.read(state, rel, soft=soft,
                                                   abstain_threshold=abstain_threshold)
            if abstain_threshold is not None:
                alive = alive & (confidence >= abstain_threshold)
                obj_p = obj_p * alive.float().unsqueeze(-1)
            all_hop.append((obj_p, slot_p, confidence))
            if h < paths.shape[1] - 1:
                state = obj_p @ self.model.entity.weight
            else:
                final_probs = obj_p
        return final_probs, all_hop

    @torch.no_grad()
    def write(self, updates: List[Tuple[int, int, int]]):
        """Update/delete exact sidecar values. obj=-1 denotes deletion."""
        for r, s, obj in updates:
            if obj < 0:
                self.active[r, s] = False
            else:
                self.objects[r, s] = int(obj)
                self.active[r, s] = True
        # Addresses are independent of values, so key vectors need not be retrained.


def train_address(model, objects, epochs=12, batch_size=256, negatives=192, lr=2e-3, seed=1):
    """Train learned query->memory-key addressing with sampled in-bank negatives."""
    device = model.entity.weight.device
    n = objects.shape[1]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    obj_t = torch.tensor(objects, dtype=torch.long, device=device)
    logs = []
    pairs = [(s, r) for r in range(N_REL) for s in range(n)]
    rng = np.random.default_rng(seed + 700)
    for ep in range(epochs):
        rng.shuffle(pairs)
        losses = []
        for st in range(0, len(pairs), batch_size):
            batch = pairs[st:st+batch_size]
            if not batch: continue
            s = torch.tensor([x[0] for x in batch], dtype=torch.long, device=device)
            r = torch.tensor([x[1] for x in batch], dtype=torch.long, device=device)
            keys = model.all_keys()
            q = model.query(model.entity(s), r)
            neg = torch.randint(0, n, (len(s), negatives), device=device)
            # Ensure negatives differ from the positive subject.
            neg = torch.where(neg == s[:, None], (neg + 1) % n, neg)
            cand = torch.cat([s[:, None], neg], dim=1)
            cand_keys = keys[r[:, None], cand]
            logits = torch.einsum('bd,bkd->bk', q, cand_keys) / 0.07
            target = torch.zeros(len(s), dtype=torch.long, device=device)
            loss = F.cross_entropy(logits, target)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); losses.append(float(loss.detach()))
        logs.append(float(np.mean(losses)))
    return logs


def train_composition(model, objects, epochs=10, batch_size=48, n_paths=384, lr=8e-4, seed=1):
    """Train end-to-end soft multi-hop reads on depths 2 and 3.

    Path-depth 4 is reserved for extrapolation evaluation.
    """
    device = model.entity.weight.device
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    mem = LearnedCompositionalMemory(model, objects)
    logs = []
    for ep in range(epochs):
        ep_losses = []
        for depth in (2, 3):
            paths = make_paths(objects, [depth], n_paths, seed + ep * 1009 + depth)
            rng = np.random.default_rng(seed + ep * 2003 + depth)
            rng.shuffle(paths)
            for st in range(0, len(paths), batch_size):
                batch = paths[st:st+batch_size]
                starts = torch.tensor([x[0] for x in batch], dtype=torch.long, device=device)
                rels = torch.tensor([x[1] for x in batch], dtype=torch.long, device=device)
                states = [torch.tensor([x[2][h] for x in batch], dtype=torch.long, device=device)
                          for h in range(depth-1)]
                targets = torch.tensor([x[3] for x in batch], dtype=torch.long, device=device)
                keys = model.all_keys()
                state = model.initial_state(starts)
                loss = torch.zeros((), device=device)
                for h in range(depth):
                    rr = rels[:, h]
                    q = model.query(state, rr)
                    # Full address-space scoring, relation-bank-specific.
                    logits = torch.empty((len(batch), objects.shape[1]), device=device)
                    for r in range(N_REL):
                        m = rr == r
                        if m.any(): logits[m] = q[m] @ keys[r].T / 0.07
                    slot_p = torch.softmax(logits, dim=-1)
                    # Address supervision: select the current subject slot.
                    current_subject = starts if h == 0 else states[h-1]
                    loss = loss + 0.35 * F.nll_loss(torch.log(slot_p.clamp_min(1e-9)), current_subject)
                    # Differentiable slot->typed-value aggregation.
                    obj_p = torch.zeros_like(slot_p)
                    for r in range(N_REL):
                        m = rr == r
                        if m.any():
                            ids = torch.as_tensor(objects[r], dtype=torch.long, device=device)
                            tmp = torch.zeros((int(m.sum()), obj_p.shape[1]), device=device)
                            tmp.scatter_add_(1, ids.expand(int(m.sum()), -1), slot_p[m])
                            obj_p[m] = tmp
                    if h < depth - 1:
                        target_obj = states[h]
                        loss = loss + 0.5 * F.nll_loss(torch.log(obj_p.clamp_min(1e-9)), target_obj)
                        # Straight-through discrete composition: the retrieved object
                        # becomes the next entity state in the forward pass; gradients
                        # flow through the soft posterior. The same learned address
                        # network is reused at every hop and receives path supervision.
                        hard_idx = obj_p.argmax(dim=-1)
                        hard_obj = F.one_hot(hard_idx, num_classes=objects.shape[1]).float()
                        st_obj = hard_obj + obj_p - obj_p.detach()
                        state = st_obj @ model.entity.weight
                    else:
                        loss = loss + F.nll_loss(torch.log(obj_p.clamp_min(1e-9)), targets)
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); ep_losses.append(float(loss.detach()))
        logs.append(float(np.mean(ep_losses)))
    return logs


@torch.no_grad()
def evaluate(model, objects, depths=(2,3,4), n_queries=300, seed=99, soft=True):
    device=model.entity.weight.device; n=objects.shape[1]
    mem=LearnedCompositionalMemory(model, objects)
    metrics=[]; rows=[]
    for depth in depths:
        qs=make_paths(objects,[depth],n_queries,seed+depth*100)
        starts=torch.tensor([x[0] for x in qs],dtype=torch.long,device=device)
        rels=torch.tensor([x[1] for x in qs],dtype=torch.long,device=device)
        y=torch.tensor([x[3] for x in qs],dtype=torch.long,device=device)
        # Batch to keep memory bounded.
        preds=[]; nlls=[]; hops_ok=[]; lat=[]
        for st in range(0,len(qs),64):
            sl=slice(st,st+64)
            t0=time.perf_counter()
            final, hopdata=mem.compose(starts[sl],rels[sl],soft=soft)
            if device.type=='cuda': torch.cuda.synchronize()
            lat.append((time.perf_counter()-t0)/len(starts[sl])*1000)
            p=final.argmax(-1); preds.extend(p.cpu().tolist())
            nlls.extend((-torch.log(final[torch.arange(len(final),device=device),y[sl]].clamp_min(1e-9))).cpu().tolist())
            # exact intermediate retrieval from retrieved object distributions
            for hi,(op,sp,conf) in enumerate(hopdata[:-1]):
                truth=torch.tensor([x[2][hi+1] for x in qs[st:st+len(op)]],device=device)
                hops_ok.extend((op.argmax(-1)==truth).cpu().tolist())
            for j,x in enumerate(qs[st:st+len(final)]):
                rows.append({'depth':depth,'start_entity':x[0],'path':'-'.join(map(str,x[1])),
                             'gold_value':x[3],'predicted_value':int(p[j]),'correct':int(p[j].item()==x[3])})
        acc=float(np.mean(np.array(preds)==np.array([x[3] for x in qs])))
        metrics.append(Metrics(depth,len(qs),acc,float(np.mean(hops_ok)) if hops_ok else float('nan'),
                               float(np.mean(nlls)),float(np.median(lat))))
    return metrics,pd.DataFrame(rows)


def evaluate_updates(model, objects, seed=321, n_updates=100, n_queries=300):
    """Test fact writes, multi-hop propagation and deletion-address detection."""
    rng=np.random.default_rng(seed); n=objects.shape[1]
    updated=objects.copy(); mem=LearnedCompositionalMemory(model,updated)
    changes=[]
    chosen=set()
    while len(changes) < n_updates:
        r=int(rng.integers(0,3)); s=int(rng.integers(0,n))
        if (r,s) in chosen: continue
        chosen.add((r,s)); old=int(updated[r,s])
        new=(old+int(rng.integers(1,n)))%n
        updated[r,s]=new; changes.append((r,s,new))
    t_write=time.perf_counter(); mem.write(changes); write_seconds=time.perf_counter()-t_write

    # Targeted paths start with an edited edge, then traverse another edge and
    # end in the exact numeric-value relation. These test change propagation.
    targeted=[]
    for r,s,new_obj in changes:
        for depth in (2,3,4):
            n_extra=depth-2
            extra=[int(x) for x in rng.integers(0,3,size=n_extra)]
            rels=tuple([r]+extra+[VALUE_REL])
            cur=int(new_obj); states=[cur]
            for rr in extra:
                cur=int(updated[rr,cur]); states.append(cur)
            gold=int(updated[VALUE_REL,cur])
            targeted.append((int(s),rels,tuple(states),gold))
    targeted_summary,targeted_df=evaluate_on_memory(mem,updated,targeted)

    # Random queries measure overall behaviour after edits.
    random_qs=make_paths(updated,[2,3,4],n_queries,seed+4)
    random_summary,random_df=evaluate_on_memory(mem,updated,random_qs)

    # Deletion-address calibration: compare the maximum learned address score
    # for removed keys with still-present keys from the same relation banks.
    deletes=[]
    for _ in range(max(40,n_updates//3)):
        r=int(rng.integers(0,3)); s=int(rng.integers(0,n)); deletes.append((r,s,-1))
    mem.write(deletes)
    deleted_s=torch.tensor([s for r,s,_ in deletes],dtype=torch.long)
    deleted_r=torch.tensor([r for r,s,_ in deletes],dtype=torch.long)
    deleted_pairs={(r,s) for r,s,_ in deletes}
    present=[]
    for _ in range(len(deletes)*3):
        r=int(rng.integers(0,3)); s=int(rng.integers(0,n))
        if (r,s) not in deleted_pairs: present.append((r,s))
    present_s=torch.tensor([s for r,s in present],dtype=torch.long)
    present_r=torch.tensor([r for r,s in present],dtype=torch.long)
    missing_scores=mem.max_address_similarity(deleted_s,deleted_r).cpu().numpy()
    present_scores=mem.max_address_similarity(present_s,present_r).cpu().numpy()
    threshold=float(np.quantile(present_scores,0.01))
    recall_1=float(np.mean(missing_scores < threshold))
    threshold_5=float(np.quantile(present_scores,0.05))
    recall_5=float(np.mean(missing_scores < threshold_5))
    auc=float(np.mean([(p > m) + 0.5*(m == p) for m in missing_scores for p in present_scores]))
    # Apply the calibrated threshold end-to-end and verify that a missing first
    # hop produces an explicit empty final distribution rather than a wrong answer.
    deleted_paths=torch.tensor([[r, VALUE_REL] for r,s,_ in deletes],dtype=torch.long)
    with torch.no_grad():
        deleted_final,_=mem.compose(deleted_s,deleted_paths,soft=False,abstain_threshold=threshold)
        present_paths=torch.tensor([[r, VALUE_REL] for r,s in present],dtype=torch.long)
        present_final,_=mem.compose(present_s,present_paths,soft=False,abstain_threshold=threshold)
    deletion_abstain=float((deleted_final.sum(-1)==0).float().mean())
    present_false_abstain=float((present_final.sum(-1)==0).float().mean())
    del_stats={'missing_detection_auc':auc,'missing_recall_at_1pct_fpr':recall_1,
               'end_to_end_deletion_abstention_recall':deletion_abstain,
               'end_to_end_present_false_abstain_rate':present_false_abstain,
               'missing_recall_at_5pct_fpr':recall_5,
               'present_score_mean':float(present_scores.mean()),
               'missing_score_mean':float(missing_scores.mean()),
               'similarity_threshold_1pct_fpr':threshold,
               'deleted_slots_tested':len(deletes),
               'update_write_seconds':write_seconds,
               'targeted_changed_path_metrics':targeted_summary,
               'random_post_update_metrics':random_summary}
    return del_stats,targeted_df,random_df


@torch.no_grad()
def evaluate_on_memory(mem, objects, qs):
    device=mem.model.entity.weight.device
    rows=[]; exact=[]
    for depth in sorted(set(len(x[1]) for x in qs)):
        subset=[x for x in qs if len(x[1])==depth]
        starts=torch.tensor([x[0] for x in subset],dtype=torch.long,device=device)
        rels=torch.tensor([x[1] for x in subset],dtype=torch.long,device=device)
        y=torch.tensor([x[3] for x in subset],dtype=torch.long,device=device)
        # Hard top-1 inference matches the straight-through forward path used in training.
        final,_=mem.compose(starts,rels,soft=False)
        p=final.argmax(-1); acc=(p==y)
        exact.extend(acc.cpu().tolist())
        for i,x in enumerate(subset):
            rows.append({'depth':depth,'gold_value':x[3],'predicted_value':int(p[i]),'correct':int(acc[i])})
    df=pd.DataFrame(rows)
    summary=[{'metric':'post_update_exact_accuracy','value':float(np.mean(exact))}]
    for depth,g in df.groupby('depth'):
        summary.append({'metric':f'post_update_exact_accuracy_depth_{depth}','value':float(g.correct.mean())})
    return summary,df


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--n_entities',type=int,default=2500)
    ap.add_argument('--dim',type=int,default=64)
    ap.add_argument('--address_epochs',type=int,default=14)
    ap.add_argument('--composition_epochs',type=int,default=10)
    ap.add_argument('--seed',type=int,default=7)
    ap.add_argument('--output',type=str,default='results')
    args=ap.parse_args()
    set_seed(args.seed); device=torch.device('cpu')
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    objects=make_kb(args.n_entities,args.seed)
    model=AddressNet(args.n_entities,args.dim).to(device)
    t0=time.perf_counter()
    address_losses=train_address(model,objects,epochs=args.address_epochs,seed=args.seed)
    t_address=time.perf_counter()-t0
    t0=time.perf_counter()
    comp_losses=train_composition(model,objects,epochs=args.composition_epochs,seed=args.seed)
    t_comp=time.perf_counter()-t0
    t0=time.perf_counter(); metrics_soft, pred_soft=evaluate(model,objects,seed=args.seed+100,soft=True); t_eval=time.perf_counter()-t0
    metrics_hard, pred_hard=evaluate(model,objects,seed=args.seed+100,soft=False)
    update_stats,targeted_update_df,random_update_df=evaluate_updates(model,objects,seed=args.seed+500,n_updates=max(50,args.n_entities//25))
    summary={
      'method':'CANM-v1 learned address + differentiable compositional retrieval',
      'training_mechanism':'Contrastive learned query/key address alignment plus multi-hop path supervision; each retrieved entity state is fed into the shared learned query-address network at the next hop using a straight-through hard-forward read.',
      'recommended_inference':'Hard top-1 memory read at each hop; soft probability-mixture composition is retained as a diagnostic and currently degrades with hop depth due to posterior blurring.',
      'seed':args.seed,'n_entities':args.n_entities,'n_facts':int(objects.size),'dim':args.dim,
      'address_epochs':args.address_epochs,'composition_epochs':args.composition_epochs,
      'address_training_seconds':t_address,'composition_training_seconds':t_comp,
      'evaluation_seconds':t_eval,'parameter_count':sum(p.numel() for p in model.parameters()),
      'model_parameter_mb':sum(p.numel()*p.element_size() for p in model.parameters())/1e6,
      'symbolic_graph_oracle_exact_accuracy':1.0,
      'symbolic_graph_oracle_note':'Exact traversal on this pre-parsed functional KB; provides an oracle ceiling, not an NLP baseline.',
      'stored_key_mb':int(args.n_entities*N_REL*args.dim*4)/1e6,
      'typed_value_sidecar_mb':int(objects.nbytes)/1e6,
      'update_and_deletion_results':update_stats,
      'address_loss_first':address_losses[0], 'address_loss_last':address_losses[-1],
      'composition_loss_first':comp_losses[0], 'composition_loss_last':comp_losses[-1],
      'soft_metrics':[m.__dict__ for m in metrics_soft],
      'hard_metrics':[m.__dict__ for m in metrics_hard],
      'device':str(device),'torch_version':torch.__version__,'python':platform.python_version(),
      'caveats':['Synthetic functional relational KB; no raw-document extraction.',
        'Query parser supplies entity and relation IDs; entity linking is not learned.',
        'Typed exact value sidecar remains external; this is not a fully parametric memory.',
        'Not an official reproduction of PANINI, MLP Memory, Memorilla or MoM.',
        'Training/evaluation uses synthetic IDs; natural-language ambiguity remains untested.']
    }
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    pd.DataFrame([m.__dict__ for m in metrics_soft]).to_csv(out/'metrics_soft.csv',index=False)
    pd.DataFrame([m.__dict__ for m in metrics_hard]).to_csv(out/'metrics_hard.csv',index=False)
    pred_soft.to_csv(out/'predictions_soft.csv',index=False)
    pred_hard.to_csv(out/'predictions_hard.csv',index=False)
    pd.json_normalize(update_stats).to_csv(out/'update_metrics.csv',index=False)
    targeted_update_df.to_csv(out/'targeted_update_predictions.csv',index=False)
    random_update_df.to_csv(out/'random_post_update_predictions.csv',index=False)
    torch.save(model.state_dict(),out/'canm_v1.pt')
    np.save(out/'objects.npy',objects)
    print(json.dumps(summary,indent=2))

if __name__=='__main__': main()
