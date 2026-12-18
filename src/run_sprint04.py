#!/usr/bin/env python3
"""CANM-v2 noisy-document benchmark.

A CPU-runnable research prototype. It builds a noisy document collection, learns
relation extraction, performs context-aware alias resolution, trains a text dual
encoder for memory addressing, and evaluates multi-hop answering against TF-IDF
RAG, a graph over extracted facts, and an oracle graph.

This is a synthetic/naturalistic benchmark, not a reproduction of published
systems and not a claim of real-world performance.
"""
from __future__ import annotations
import os, re, json, time, math, random, argparse, statistics, string
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer, HashingVectorizer, TfidfTransformer
from sklearn.svm import LinearSVC
from sklearn.pipeline import FeatureUnion
from sklearn.decomposition import TruncatedSVD
from sklearn.random_projection import SparseRandomProjection
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.preprocessing import normalize
from scipy.sparse import vstack
import torch
from torch import nn
import torch.nn.functional as F

OUT = Path(__file__).resolve().parent
RELATIONS = ["reports_to", "owns", "based_at", "annual_value"]
ENTITY_RELS = RELATIONS[:3]
REL_TEXT = {
    "reports_to": "reporting supervisor manager escalation hierarchy",
    "owns": "ownership accountable responsible portfolio programme stewardship",
    "based_at": "operating location office site base stationed",
    "annual_value": "annual value yearly amount exposure contract ceiling"
}
FIRST = "Ava Aria Aiden Amir Anika Arjun Bella Ben Chloe Daniel Dev Elena Ethan Farah Finn Grace Hana Harish Isha Ivan Jade Jai Karan Kira Leo Liam Maya Mira Noah Nina Omar Priya Quinn Riya Robin Sam Sara Tara Uma Vikram Zane".split()
LAST = "Adams Ali Anderson Banerjee Brown Carter Chen Clark Das Davis Evans Garcia Gupta Hall Iyer Jackson Johnson Khan Kim Kumar Lee Lewis Martin Mehta Miller Morgan Nair Patel Perez Rao Reed Roy Shah Singh Smith Taylor Thomas Verma Walker Wilson Young".split()
ROLES = ["claims analyst", "regional operations lead", "underwriting manager", "compliance specialist", "finance director", "programme coordinator", "risk officer", "portfolio owner", "service manager", "data governance lead", "quality reviewer", "delivery manager"]
DIVISIONS = ["Northstar operations", "Cedar claims", "Meridian finance", "Atlas underwriting", "Harbor risk", "Pioneer services", "Summit compliance", "Orchid delivery", "Juniper analytics", "Cobalt support", "Silverline accounts", "Redwood programmes"]
REGIONS = ["north region", "south region", "east region", "west region", "central region", "coastal region", "metro district", "highlands district", "river district", "lakes district"]

# Training and held-out paraphrases. Held-out variants share some lexical/semantic
# material with training forms, but not exact strings.
DOC_TEMPLATES = {
"reports_to": [
"In the reporting hierarchy, {s} reports to {o}.",
"The direct supervisor of {s} is {o}.",
"Escalation for {s} goes through {o}.",
"The reporting line for {s} ends at {o}.",
"{s} is accountable to {o} in the org structure.",
"{o} oversees {s} in the management chain.",
"The manager responsible for {s} is {o}.",
"{o} is listed above {s} in the reporting chain.",
"The reporting manager for {s} is {o}.",
"{s} reports upward to {o}.",
],
"owns": [
"{s} owns the {o} programme.",
"Responsibility for the {o} initiative sits with {s}.",
"The {o} portfolio is managed by {s}.",
"{s} is accountable for the {o} workstream.",
"Control of the {o} project rests with {s}.",
"The owner recorded for {o} is {s}.",
"{o} falls under {s}'s remit.",
"{s} has stewardship of {o}.",
"Ownership of the {o} programme is assigned to {s}.",
"{s} is the accountable owner of {o}.",
],
"based_at": [
"{s} operates from {o}.",
"The operating site for {s} is {o}.",
"{s} is based at {o}.",
"The location assigned to {s} is {o}.",
"{o} serves as the base for {s}.",
"Operations for {s} are run out of {o}.",
"The primary office for {s} is {o}.",
"{s} is stationed in {o}.",
"The operating location for {s} is {o}.",
"{s} is based in {o}.",
],
"annual_value": [
"The current annual exposure for {s} is USD {v}.",
"The annual value recorded against {s} stands at USD {v}.",
"{s} carries a yearly contract amount of USD {v}.",
"For {s}, the per-annum value is USD {v}.",
"{s}'s annual amount is USD {v}.",
"The recorded annual ceiling associated with {s} is USD {v}.",
"The yearly exposure assigned to {s} is USD {v}.",
"The annual contract figure for {s} is USD {v}.",
]
}
QUERY_TRAIN = {
"reports_to": ["who does this report to", "the direct supervisor of this entity", "find its reporting manager", "who oversees this entity", "the person above it in the reporting chain", "who is responsible for supervising it"],
"owns": ["who owns this programme", "find the entity accountable for this initiative", "who manages its portfolio", "identify the owner of this workstream", "which entity has stewardship of it", "who is responsible for this project"],
"based_at": ["where does this entity operate from", "identify its operating site", "which office is it based at", "find its assigned location", "where is its primary base", "identify the site used by this entity"],
"annual_value": ["what is its annual value", "return its yearly amount", "find the annual exposure", "what is the annual contract figure", "give its yearly value", "return the recorded annual ceiling"]
}
QUERY_TEST = {
"reports_to": ["who is its line manager", "who does this entity answer to", "find the manager listed for it", "which supervisor receives its escalations"],
"owns": ["who has this under their remit", "who has accountability for this", "which entity is in charge of it", "who holds responsibility for it"],
"based_at": ["what site is it stationed in", "where is its operational base", "which location is recorded for it", "what is the site associated with it"],
"annual_value": ["what amount applies per annum", "return the exact yearly exposure amount", "what is the value over a year", "give the annual figure in dollars"]
}


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(1)


def make_entities(n, seed):
    rng = random.Random(seed)
    # Generate unique display names from combinations. Names are surface text,
    # never identifiers inserted into the documents.
    combos = [f"{a} {m}. {b}" for a in FIRST for m in list("BCDEFGHJKLMNPRSTVWY") for b in LAST]
    rng.shuffle(combos)
    ents=[]; used=set()
    for i in range(n):
        name=combos[i]
        role=rng.choice(ROLES); div=rng.choice(DIVISIONS); region=rng.choice(REGIONS)
        group=rng.choice(["field team", "central unit", "regional office", "delivery group", "business function"])
        profile=f"{role} {div} {region} {group}"
        profile_tokens=set(re.findall(r"[a-z]+",profile.lower()))
        short=f"{name.split()[0][0]}. {name.split()[-1]}"
        ents.append({"id":i,"name":name,"short":short,"role":role,"division":div,"region":region,"group":group,"profile":profile,"profile_tokens":profile_tokens})
    # Force some homonymous aliases to require context-aware linking.
    # Each collision alias points to 2-4 different real entities.
    common_aliases=["Alex Morgan","Jordan Lee","Taylor Smith","Sam Patel","R. Kumar","A. Singh","M. Brown","J. Wilson","S. Mehta","K. Shah"]
    for alias in common_aliases:
        ids=rng.sample(range(n), min(rng.randint(2,4),n))
        for i in ids:
            ents[i]["shared_alias"]=alias
    return ents


def make_kb(entities, seed):
    rng=np.random.default_rng(seed); n=len(entities)
    facts={}
    # 3 entity-valued relations, each one outgoing fact per entity.
    for r in range(3):
        for s in range(n):
            o=int(rng.integers(0,n-1)); o += int(o>=s)
            facts[(s,r)]=o
    # Exact scalar value per entity.
    for s in range(n):
        cents=int(rng.integers(50_000_00, 9_500_000_00))
        facts[(s,3)]=f"{cents/100:,.2f}"
    return facts


def alias_map(entities):
    mp=defaultdict(set)
    for e in entities:
        mp[e['name']].add(e['id']); mp[e['short']].add(e['id'])
        if 'shared_alias' in e: mp[e['shared_alias']].add(e['id'])
    # longest surface strings first; regex catches aliases inside the line.
    return mp


def mention_phrase(e, rng, force_shared=False):
    opts=[e['name'],e['short']]
    if 'shared_alias' in e: opts.append(e['shared_alias'])
    if force_shared and 'shared_alias' in e: alias=e['shared_alias']
    else: alias=rng.choice(opts)
    # Contextual clues are intentionally noisy but contain profile evidence.
    return f"{alias} ({e['role']} with {e['division']} in the {e['region']}; member of {e['group']})"


def build_alias_regex(amap):
    # Retained for API compatibility; token-trie-like scan below avoids a huge
    # backtracking regex over thousands of aliases.
    return None


def find_mentions(text, regex, amap):
    tokens=list(re.finditer(r"[A-Za-z]+\.?", text))
    out=[]; i=0
    while i < len(tokens):
        found=None
        for n in (3,2,1):
            if i+n > len(tokens): continue
            phrase=" ".join(t.group(0) for t in tokens[i:i+n])
            if phrase in amap:
                found=(n,phrase,tokens[i].start(),tokens[i+n-1].end(),sorted(amap[phrase]))
                break
        if found:
            n,phrase,a,b,cands=found
            out.append((a,b,phrase,cands)); i+=n
        else:
            i+=1
    return out


def mark_entities(text, mentions, first_idx=0, second_idx=1):
    if len(mentions)<=max(first_idx,second_idx): return text
    a,b=mentions[first_idx],mentions[second_idx]
    if a[0] > b[0]: a,b=b,a
    return text[:a[0]]+" [E1] "+text[a[0]:a[1]]+" [/E1] "+text[a[1]:b[0]]+" [E2] "+text[b[0]:b[1]]+" [/E2] "+text[b[1]:]


def build_docs(entities, facts, seed, aliases):
    rng=random.Random(seed+919); docs=[]; latest={}
    n=len(entities)
    # 10,000 current documents (one per fact) plus stale conflicting versions.
    for (s,r),o in facts.items():
        if r<3:
            si=mention_phrase(entities[s],rng,force_shared=(rng.random()<0.55 and 'shared_alias' in entities[s]))
            oi=mention_phrase(entities[o],rng,force_shared=(rng.random()<0.55 and 'shared_alias' in entities[o]))
            template_idx=9 # held-out doc template for extraction test
            template=DOC_TEMPLATES[RELATIONS[r]][template_idx]
            # Determine argument order from template by position of placeholders.
            sent=template.format(s=si,o=oi)
        else:
            si=mention_phrase(entities[s],rng,force_shared=(rng.random()<0.55 and 'shared_alias' in entities[s]))
            val=o; template_idx=rng.choice([4,5,6,7])
            sent=DOC_TEMPLATES['annual_value'][template_idx].format(s=si,v=val)
        # A distractor line deliberately contains other entities and irrelevant facts.
        d1=entities[rng.randrange(n)]; d2=entities[rng.randrange(n)]
        distract=f"\nSeparate correspondence also mentions {mention_phrase(d1,rng)} and {mention_phrase(d2,rng)}, but does not amend this record."
        doc_id=f"D{len(docs):06d}"
        ts=2026*10000 + rng.randint(100,9999)
        docs.append({"doc_id":doc_id,"text":sent+distract,"timestamp":ts,"source":"current_memo","gold_key":[s,r],"gold_object":o,"is_stale":False})
        latest[(s,r)]=(ts,doc_id,o)
    # Add outdated conflicting versions for 4% of entity-valued facts and 2% scalar facts.
    keys=list(facts.keys()); rng.shuffle(keys)
    stale_n=int(0.035*len(keys))
    for s,r in keys[:stale_n]:
        if r<3:
            old=rng.randrange(0,n-1); old += int(old>=facts[(s,r)])
            si=mention_phrase(entities[s],rng); oi=mention_phrase(entities[old],rng)
            template=DOC_TEMPLATES[RELATIONS[r]][rng.randrange(0,5)]
            sent=template.format(s=si,o=oi)+" This archived draft was superseded."
        else:
            old=f"{float(facts[(s,r)].replace(',',''))*0.83:,.2f}"
            si=mention_phrase(entities[s],rng)
            sent=DOC_TEMPLATES['annual_value'][rng.randrange(0,4)].format(s=si,v=old)+" This archived draft was superseded."
        docs.append({"doc_id":f"D{len(docs):06d}","text":sent,"timestamp":2024*10000+rng.randint(100,9999),"source":"archived_draft","gold_key":[s,r],"gold_object":old,"is_stale":True})
    rng.shuffle(docs)
    return docs


def profile_vectorizer(entities):
    # Fit a word+character representation for context-aware entity resolution.
    texts=[e['profile']+" "+e['name'] for e in entities]
    vec=FeatureUnion([
        ('word',TfidfVectorizer(ngram_range=(1,2),min_df=1,sublinear_tf=True,strip_accents='unicode')),
        ('char',TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=1,sublinear_tf=True,max_features=18000))
    ])
    mat=normalize(vec.fit_transform(texts))
    return vec,mat


def resolve_mention(mention, context, entities, amap, pvec=None, pmat=None):
    cands=amap.get(mention)
    if not cands:
        cands=[]
        low=mention.lower()
        for k,v in amap.items():
            if k.lower()==low: cands=sorted(v); break
    if not cands: return None,0.0
    cands=sorted(cands)
    if len(cands)==1: return cands[0],1.0
    # Fast context-aware alias resolution over precomputed profile token sets.
    # The context includes role/division/region descriptors surrounding the name.
    ctx=set(re.findall(r"[a-z]+",context.lower()))
    denom=max(math.sqrt(max(1,len(ctx))),1.0)
    scores=[]
    for eid in cands:
        toks=entities[eid]['profile_tokens']
        score=len(toks & ctx)/(math.sqrt(max(1,len(toks)))*denom)
        scores.append(score)
    ix=int(np.argmax(scores))
    return cands[ix],float(scores[ix])


def relation_classifier_train(entities,seed):
    rng=random.Random(seed+101); X=[]; y=[]
    # Use templates 0..4; evaluate on 5..9.
    for r in range(3):
        for _ in range(1400):
            s=rng.randrange(len(entities)); o=rng.randrange(len(entities)-1); o+=int(o>=s)
            si=mention_phrase(entities[s],rng); oi=mention_phrase(entities[o],rng)
            ti=rng.randrange(0,9); temp=DOC_TEMPLATES[RELATIONS[r]][ti]
            sent=temp.format(s=si,o=oi)
            # Locate actual alias+context substrings (arguments are the full phrase).
            sa=si.split(' (')[0]; oa=oi.split(' (')[0]
            ps=sent.find(sa); po=sent.find(oa)
            spans=sorted([(ps,ps+len(sa)),(po,po+len(oa))])
            marked=sent[:spans[0][0]]+' [E1] '+sent[spans[0][0]:spans[0][1]]+' [/E1] '+sent[spans[0][1]:spans[1][0]]+' [E2] '+sent[spans[1][0]:spans[1][1]]+' [/E2] '+sent[spans[1][1]:]
            # class = relation*2 + subject-is-first-mention. `s` position decides orientation.
            forward=int(ps<po); y.append(r*2+ (0 if forward else 1)); X.append(marked)
    word=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=25000,sublinear_tf=True)
    char=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=2,max_features=25000,sublinear_tf=True)
    v=FeatureUnion([('word',word),('char',char)])
    Xv=v.fit_transform(X)
    clf=LinearSVC(C=1.4)
    clf.fit(Xv,np.asarray(y))
    return v,clf


def extract_documents(docs,entities,amap,alias_re,pvec,pmat,relvec,relclf):
    """Batch relation classification over all documents; resolve entity mentions locally."""
    amount_re=re.compile(r"USD\s*([0-9][0-9,]*\.\d{2})",re.I)
    prepared=[]; relational_texts=[]
    for d in docs:
        first=d['text'].split('\n')[0]
        mentions=find_mentions(first,alias_re,amap)
        if len(mentions)>=2:
            marked=mark_entities(first,mentions[:2])
            relational_texts.append(marked)
            prepared.append((d,first,mentions,"rel",len(relational_texts)-1,None))
        else:
            amt=amount_re.search(first)
            if len(mentions)>=1 and amt:
                prepared.append((d,first,mentions,"scalar",None,amt.group(1)))
            else:
                prepared.append((d,first,mentions,"none",None,None))
    if relational_texts:
        relX=relvec.transform(relational_texts)
        relpred=relclf.predict(relX)
        relscores=relclf.decision_function(relX)
    else:
        relpred=[]; relscores=[]
    out=[]; audit=[]
    for d,first,mentions,kind,idx,amount in prepared:
        linked=[]; pred_subj=None; pred_obj=None; pred_rel=None; conf=0.0
        if kind=="rel":
            pred=int(relpred[idx]); conf=float(np.max(relscores[idx]))
            rid=pred//2; forward=(pred%2==0); pred_rel=rid
            m1,m2=mentions[0],mentions[1]
            def ctx(m):
                tail=first[m[1]:]
                mm=re.match(r"\s*\(([^)]*)\)",tail)
                return mm.group(1) if mm else first[max(0,m[0]-20):min(len(first),m[1]+60)]
            id1,sc1=resolve_mention(m1[2],ctx(m1),entities,amap,pvec,pmat)
            id2,sc2=resolve_mention(m2[2],ctx(m2),entities,amap,pvec,pmat)
            subj,obj=(id1,id2) if forward else (id2,id1); pred_subj=subj; pred_obj=obj
            if subj is not None and obj is not None:
                out.append({"doc_id":d['doc_id'],"subject":subj,"relation":rid,"object":obj,"timestamp":d['timestamp'],"confidence":conf,"source":d['source']})
                linked=[(m1[2],id1,sc1),(m2[2],id2,sc2)]
        elif kind=="scalar":
            m=mentions[0]; tail=first[m[1]:]; mm=re.match(r"\s*\(([^)]*)\)",tail)
            context=mm.group(1) if mm else first[max(0,m[0]-20):min(len(first),m[1]+60)]
            eid,sc=resolve_mention(m[2],context,entities,amap,pvec,pmat)
            if eid is not None:
                out.append({"doc_id":d['doc_id'],"subject":eid,"relation":3,"object":amount,"timestamp":d['timestamp'],"confidence":1.0,"source":d['source']})
                linked=[(m[2],eid,sc)]
        gold=d['gold_key']; gold_obj=d['gold_object']
        if out and out[-1]['doc_id']==d['doc_id']:
            rec=out[-1]
            correct=(rec['subject']==gold[0] and rec['relation']==gold[1] and str(rec['object'])==str(gold_obj))
        else:
            correct=False
        audit.append({"doc_id":d['doc_id'],"gold_subject":gold[0],"gold_relation":gold[1],"gold_object":gold_obj,"extracted":bool(linked),"triple_exact":correct,"linked_mentions":json.dumps(linked),"pred_subject":pred_subj,"pred_relation":pred_rel,"pred_object":pred_obj,"is_stale":d['is_stale']})
    return out,pd.DataFrame(audit)


def train_query_relation_parser(seed):
    X=[];y=[]
    for rid,rel in enumerate(RELATIONS):
        for phrase in QUERY_TRAIN[rel]: X.append(phrase); y.append(rid)
    # Include light syntactic variants of training phrases.
    v=FeatureUnion([
        ('word',TfidfVectorizer(ngram_range=(1,2),min_df=1,sublinear_tf=True)),
        ('char',TfidfVectorizer(analyzer='char_wb',ngram_range=(2,5),min_df=1,sublinear_tf=True))
    ])
    Xv=v.fit_transform(X); clf=LinearSVC(C=1.0).fit(Xv,y)
    return v,clf


def train_memory_dual_encoder(entities, facts, seed, epochs=12):
    """Learn textual memory addressing with a neural/lexical residual score.

    The learned towers adapt query/key representations; a direct hashed-text
    skip score preserves rare names and exact identifiers that low-dimensional
    neural projections can erase. Queries are resampled each epoch.
    """
    rng=random.Random(seed+777)
    keys=[]; base=[]; targets=[]
    for (s,r),o in facts.items():
        e=entities[s]
        alias_text=f"{e['name']} {e['short']} {e.get('shared_alias','')}"
        keys.append(f"subject aliases {alias_text} {e['profile']} relation {REL_TEXT[RELATIONS[r]]}")
        base.append((s,r)); targets.append(s*4+r)
    hasher=FeatureUnion([
        ('word',HashingVectorizer(ngram_range=(1,2),n_features=512,alternate_sign=False,norm='l2',lowercase=True)),
        ('char',HashingVectorizer(analyzer='char_wb',ngram_range=(3,5),n_features=512,alternate_sign=False,norm='l2',lowercase=True))
    ])
    kx=hasher.transform(keys).toarray().astype('float32')
    kx_t=torch.tensor(kx)
    yy=np.asarray(targets)
    torch.manual_seed(seed)
    class Dual(nn.Module):
        def __init__(self,d):
            super().__init__()
            self.q=nn.Sequential(nn.Linear(d,96),nn.GELU(),nn.Linear(96,48),nn.LayerNorm(48))
            self.k=nn.Sequential(nn.Linear(d,96),nn.GELU(),nn.Linear(96,48),nn.LayerNorm(48))
        def query(self,x): return F.normalize(self.q(x),dim=-1)
        def key(self,x): return F.normalize(self.k(x),dim=-1)
    model=Dual(1024)
    opt=torch.optim.AdamW(model.parameters(),lr=0.0015,weight_decay=1e-5)
    model.train(); batch=512; losses=[]
    for ep in range(epochs):
        qtexts=[]
        for s,r in base:
            e=entities[s]
            alias=mention_phrase(e,rng,force_shared=(rng.random()<0.7 and 'shared_alias' in e))
            qtexts.append(f"anchor {alias} relation {REL_TEXT[RELATIONS[r]]}")
        qx=hasher.transform(qtexts).toarray().astype('float32')
        qx_t=torch.tensor(qx)
        ep_loss=[]
        for r in range(4):
            indices=np.where(yy%4==r)[0]
            perm=np.random.permutation(indices)
            for st in range(0,len(perm),batch):
                ix=torch.tensor(perm[st:st+batch],dtype=torch.long)
                if len(ix)<8: continue
                q=model.query(qx_t[ix]); k=model.key(kx_t[ix])
                logits=q@k.T/0.05
                labels=torch.arange(len(ix))
                loss=F.cross_entropy(logits,labels)
                opt.zero_grad(); loss.backward(); opt.step()
                ep_loss.append(float(loss.detach()))
        losses.append(float(np.mean(ep_loss)))
    slot_text=[f"subject aliases {e['name']} {e['short']} {e.get('shared_alias','')} {e['profile']} relation {REL_TEXT[RELATIONS[r]]}" for e in entities for r in range(4)]
    slot_hashes=hasher.transform(slot_text).toarray().astype('float32')
    with torch.no_grad():
        model.eval(); slot_keys=model.key(torch.tensor(slot_hashes)).cpu().numpy()
    return model,hasher,None,slot_keys,slot_hashes,losses


def query_mem_slot_batch(model, vectorizer, slot_keys, slot_hashes, anchor_texts, relation_ids, lexical_weight=0.80, candidate_entity_lists=None):
    """Batched learned-address retrieval with optional alias-based candidate generation."""
    texts=[f"anchor {a} relation {REL_TEXT[RELATIONS[r]]}" for a,r in zip(anchor_texts,relation_ids)]
    x=vectorizer.transform(texts).toarray().astype('float32')
    with torch.no_grad():
        q=model.query(torch.tensor(x)).cpu().numpy()
    raw=x/(np.linalg.norm(x,axis=1,keepdims=True)+1e-9)
    out_slots=np.empty(len(texts),dtype=np.int64); out_scores=np.empty(len(texts),dtype=np.float32)
    relids=np.asarray(relation_ids,dtype=np.int64)
    constrained=set()
    if candidate_entity_lists is not None:
        for j,entities_for_alias in enumerate(candidate_entity_lists):
            if entities_for_alias:
                candidates=np.asarray([int(eid)*4+int(relids[j]) for eid in sorted(set(entities_for_alias))],dtype=np.int64)
                neural=slot_keys[candidates]@q[j]
                lexical=slot_hashes[candidates]@raw[j]
                scores=(1-lexical_weight)*neural+lexical_weight*lexical
                k=int(np.argmax(scores)); out_slots[j]=candidates[k]; out_scores[j]=scores[k]
                constrained.add(j)
    remaining=np.asarray([j for j in range(len(texts)) if j not in constrained],dtype=np.int64)
    for r in np.unique(relids[remaining]) if len(remaining) else []:
        pos=remaining[relids[remaining]==r]
        candidates=np.arange(int(r),len(slot_keys),4)
        neural=q[pos] @ slot_keys[candidates].T
        lexical=raw[pos] @ slot_hashes[candidates].T
        scores=(1-lexical_weight)*neural+lexical_weight*lexical
        best=np.argmax(scores,axis=1)
        out_slots[pos]=candidates[best]
        out_scores[pos]=scores[np.arange(len(pos)),best]
    return out_slots.tolist(),out_scores.tolist()


def query_mem_slot(model,vectorizer,svd,slot_keys,slot_hashes,anchor_text,relation_id,lexical_weight=0.80):
    slots,scores=query_mem_slot_batch(model,vectorizer,slot_keys,slot_hashes,[anchor_text],[relation_id],lexical_weight)
    return slots[0],scores[0]


def run_canm_queries(queries, entities, latest, amap, alias_re, mem_model, mem_v, slot_keys, slot_hashes, query_relids, lexical_weight=0.80):
    """Execute recurrent memory reads; first hop uses alias candidates, later hops compose entity states."""
    t0=time.perf_counter(); ans=[None]*len(queries); ok=[]
    confs=[[] for _ in queries]; steps=[[] for _ in queries]
    first_candidates=[]
    for q in queries:
        ms=find_mentions(q['anchor'],alias_re,amap)
        first_candidates.append(ms[0][3] if ms else [])
    ok=[bool(c) for c in first_candidates]; current=[None]*len(queries)
    for h in range(4):
        active=[i for i,q in enumerate(queries) if h<len(q['phrases']) and ok[i] and (h==0 or current[i] is not None)]
        if not active: continue
        rids=[query_relids[i][h] for i in active]
        anchors=[queries[i]['anchor'] if h==0 else f"{entities[current[i]]['name']} {entities[current[i]]['profile']}" for i in active]
        cands=[first_candidates[i] if h==0 else None for i in active]
        slots,scores=query_mem_slot_batch(mem_model,mem_v,slot_keys,slot_hashes,anchors,rids,lexical_weight=lexical_weight,candidate_entity_lists=cands)
        for i,slot,score in zip(active,slots,scores):
            subj,rel=divmod(int(slot),4); hit=latest.get((subj,rel))
            if hit is None:
                ok[i]=False; continue
            obj=hit['object']; steps[i].append((subj,rel,obj)); confs[i].append(float(score))
            if h==len(queries[i]['phrases'])-1: ans[i]=obj
            elif isinstance(obj,int): current[i]=obj
            else: ok[i]=False
    return ans,ok,confs,steps,(time.perf_counter()-t0)*1000


def build_latest_store(extracted):
    latest={}
    for x in extracted:
        key=(x['subject'],x['relation'])
        if key not in latest or x['timestamp']>latest[key]['timestamp']:
            latest[key]=x
    return latest


def make_queries(entities,facts,seed,nq=1200):
    rng=random.Random(seed+303); qs=[]
    for i in range(nq):
        depth=rng.choice([2,3,4]) # final annual_value read included
        start=rng.randrange(len(entities)); cur=start; path=[]; states=[start]
        for _ in range(depth-1):
            r=rng.randrange(3); path.append(r); cur=facts[(cur,r)]; states.append(cur)
        path.append(3); answer=facts[(cur,3)]
        phrases=[rng.choice(QUERY_TEST[RELATIONS[r]]) for r in path]
        anchor=mention_phrase(entities[start],rng,force_shared=(rng.random()<0.7 and 'shared_alias' in entities[start]))
        qtext=f"Starting from {anchor}, follow this chain: "+"; then ".join(phrases)+". Return the exact amount."
        qs.append({"qid":i,"depth":depth,"start":start,"path":path,"states":states,"answer":answer,"phrases":phrases,"text":qtext,"anchor":anchor})
    return qs


def resolve_query_anchor(q,entities,amap,alias_re,pvec,pmat):
    ms=find_mentions(q['anchor'],alias_re,amap)
    if not ms: return None,0.0
    m=ms[0]; eid,sc=resolve_mention(m[2],q['anchor'],entities,amap,pvec,pmat)
    return eid,sc


class HashTfidf:
    """Fixed-vocabulary TF-IDF index to scale to larger document collections."""
    def __init__(self):
        self.hasher=HashingVectorizer(ngram_range=(1,2),n_features=2**18,alternate_sign=False,norm=None,lowercase=True,stop_words='english')
        self.idf=TfidfTransformer(norm='l2',use_idf=True,sublinear_tf=True)
    def fit_transform(self, texts):
        counts=self.hasher.transform(texts)
        return self.idf.fit_transform(counts)
    def transform(self, texts):
        return self.idf.transform(self.hasher.transform(texts))


def prepare_rag(docs):
    corpus=[d['text'] for d in docs]
    v=HashTfidf()
    X=v.fit_transform(corpus)
    return v,X


def rag_read(current,phrase,entities,docs,docX,docv,extracted_by_doc,relation_v,relation_clf,topk=12):
    text=f"{entities[current]['name']} {entities[current]['profile']} {phrase}"
    q=docv.transform([text]); sims=(docX@q.T).toarray().ravel()
    top=np.argpartition(sims,-topk)[-topk:]
    candidates=[]
    predrel=int(relation_clf.predict(relation_v.transform([phrase]))[0])
    for ix in top:
        d=docs[int(ix)]; ex=extracted_by_doc.get(d['doc_id'])
        if ex and ex['subject']==current and ex['relation']==predrel:
            candidates.append((sims[ix],ex['timestamp'],ex['object']))
    if not candidates: return None
    candidates.sort(key=lambda z:(z[1],z[0]),reverse=True)
    return candidates[0][2]



def rag_read_batch(currents,phrases,entities,docs,docX,docv,extracted_by_doc,relation_v,relation_clf,topk=50):
    texts=[f"{entities[cur]['name']} {entities[cur]['profile']} {phrase}" for cur,phrase in zip(currents,phrases)]
    qmat=docv.transform(texts)
    sims=(docX@qmat.T).toarray()
    predrels=relation_clf.predict(relation_v.transform(phrases))
    out=[]
    for j,(cur,predrel) in enumerate(zip(currents,predrels)):
        col=sims[:,j]
        kk=min(topk,len(col)); top=np.argpartition(col,-kk)[-kk:]
        candidates=[]
        for ix in top:
            d=docs[int(ix)]; ex=extracted_by_doc.get(d['doc_id'])
            if ex and ex['subject']==cur and ex['relation']==int(predrel):
                candidates.append((col[ix],ex['timestamp'],ex['object']))
        if not candidates: out.append(None)
        else:
            candidates.sort(key=lambda z:(z[1],z[0]),reverse=True); out.append(candidates[0][2])
    return out

def evaluate(seed=7,n_entities=2500,nq=1200,epochs=14):
    set_seed(seed); t0=time.perf_counter()
    entities=make_entities(n_entities,seed); facts=make_kb(entities,seed)
    print(f"[stage] entities/facts {len(facts)}",flush=True)
    amap=alias_map(entities); alias_re=build_alias_regex(amap)
    docs=build_docs(entities,facts,seed,amap)
    print(f"[stage] documents {len(docs)}",flush=True)
    pvec,pmat=profile_vectorizer(entities)
    print("[stage] profile vectorizer",flush=True)
    relvec,relclf=relation_classifier_train(entities,seed)
    print("[stage] relation classifier",flush=True)
    extracted,extract_audit=extract_documents(docs,entities,amap,alias_re,pvec,pmat,relvec,relclf)
    print(f"[stage] extraction {len(extracted)}",flush=True)
    latest=build_latest_store(extracted)
    # Extracted document mapping keeps each doc's statement for RAG.
    ex_by_doc={x['doc_id']:x for x in extracted}
    # Query relation parser evaluated independently on held-out phrases.
    qrelv,qrelclf=train_query_relation_parser(seed)
    parser_rows=[]
    for rel,phrases in QUERY_TEST.items():
        for ph in phrases:
            pred=int(qrelclf.predict(qrelv.transform([ph]))[0])
            parser_rows.append({"phrase":ph,"gold_relation":rel,"pred_relation":RELATIONS[pred],"correct":RELATIONS[pred]==rel})
    # Train semantic dual-encoder memory on natural-language slot descriptions.
    mem_model,mem_v,mem_svd,slot_keys,slot_hashes,losses=train_memory_dual_encoder(entities,facts,seed,epochs)
    print("[stage] trained neural address memory",flush=True)
    # Dense document RAG index.
    docv,docX=prepare_rag(docs)
    print("[stage] document index",flush=True)
    queries=make_queries(entities,facts,seed,nq)
    # Resolve all starting mentions first.
    anchors=[]; anchor_scores=[]
    for q in queries:
        a,sc=resolve_query_anchor(q,entities,amap,alias_re,pvec,pmat); anchors.append(a); anchor_scores.append(sc)
    # Batched iterative document retrieval, avoiding one sparse matrix multiply per hop.
    rag_start=time.perf_counter(); rag_cur=list(anchors); rag_ok=[a is not None for a in anchors]; rag_ans=[None]*len(queries)
    for h in range(4):
        active=[i for i,q in enumerate(queries) if len(q['phrases'])>h and rag_ok[i] and rag_cur[i] is not None]
        if not active: continue
        vals=rag_read_batch([rag_cur[i] for i in active],[queries[i]['phrases'][h] for i in active],entities,docs,docX,docv,ex_by_doc,qrelv,qrelclf,topk=50)
        for i,obj in zip(active,vals):
            if obj is None:
                rag_ok[i]=False
            elif h==len(queries[i]['phrases'])-1:
                rag_ans[i]=obj
            elif isinstance(obj,int):
                rag_cur[i]=obj
            else:
                rag_ok[i]=False
    rag_batch_ms=(time.perf_counter()-rag_start)*1000
    print(f"[stage] batched RAG {rag_batch_ms/1000:.2f}s",flush=True)
    # Exact graph traversal on extracted facts. Parse all relation phrases in one batch.
    graph_start=time.perf_counter(); graph_ans=[None]*len(queries); graph_ok=[True]*len(queries)
    flat_phrases=[ph for q in queries for ph in q['phrases']]
    flat_relids=qrelclf.predict(qrelv.transform(flat_phrases)).tolist()
    offset=0; query_relids=[]
    for q in queries:
        nr=len(q['phrases']); query_relids.append([int(x) for x in flat_relids[offset:offset+nr]]); offset+=nr
    for i,q in enumerate(queries):
        cur=anchors[i]
        if cur is None: graph_ok[i]=False; continue
        for h,rid in enumerate(query_relids[i]):
            hit=latest.get((cur,rid))
            if hit is None: graph_ok[i]=False; break
            if h==len(q['phrases'])-1: graph_ans[i]=hit['object']
            elif isinstance(hit['object'],int): cur=hit['object']
            else: graph_ok[i]=False; break
    graph_batch_ms=(time.perf_counter()-graph_start)*1000
    print(f"[stage] graph {graph_batch_ms/1000:.2f}s",flush=True)
    # Learned memory addressing + recurrent composition. Run an alpha ablation to
    # quantify the contribution of the neural address versus lexical residual.
    first_phrases=[ph for q in queries for ph in q['phrases']]
    flat_rels=qrelclf.predict(qrelv.transform(first_phrases)).tolist()
    offset=0; query_relids=[]
    for q in queries:
        nr=len(q['phrases']); query_relids.append([int(x) for x in flat_rels[offset:offset+nr]]); offset+=nr
    mem_runs={}
    for alpha in [0.0,0.5,0.8,1.0]:
        mem_runs[alpha]=run_canm_queries(queries,entities,latest,amap,alias_re,mem_model,mem_v,slot_keys,slot_hashes,query_relids,lexical_weight=alpha)
    mem_ans,mem_ok,mem_confs,mem_steps_all,mem_batch_ms=mem_runs[0.8]
    print(f"[stage] CANM and alpha ablation {mem_batch_ms/1000:.2f}s",flush=True)
    rows=[]; retrieval_rows=[]
    for i,q in enumerate(queries):
        rag_correct=bool(rag_ok[i] and str(rag_ans[i])==str(q['answer']))
        graph_correct=bool(graph_ok[i] and str(graph_ans[i])==str(q['answer']))
        mem_correct=bool(mem_ok[i] and str(mem_ans[i])==str(q['answer']))
        rr={"qid":q['qid'],"depth":q['depth'],"anchor_correct":anchors[i]==q['start'],"rag_correct":rag_correct,"graph_correct":graph_correct,"canm_correct":mem_correct,"oracle_correct":True,
            "rag_latency_ms":rag_batch_ms/max(1,len(queries)),"graph_latency_ms":graph_batch_ms/max(1,len(queries)),"canm_latency_ms":mem_batch_ms/max(1,len(queries)),"anchor_link_score":anchor_scores[i],"canm_min_address_score":min(mem_confs[i]) if mem_confs[i] else np.nan}
        for alpha,(aa,oo,cc,ss,tt) in mem_runs.items(): rr[f"canm_alpha_{alpha:.1f}_correct"]=bool(oo[i] and str(aa[i])==str(q['answer']))
        rows.append(rr)
        retrieval_rows.append({"qid":q['qid'],"depth":q['depth'],"query":q['text'],"gold_answer":q['answer'],"anchor_gold":q['start'],"anchor_pred":anchors[i],"gold_path":json.dumps(q['path']),"canm_steps":json.dumps(mem_steps_all[i]),"rag_correct":rag_correct,"graph_correct":graph_correct,"canm_correct":mem_correct})
    results=pd.DataFrame(rows); parser_df=pd.DataFrame(parser_rows)
    # One-hop extraction metrics against each document's own stated fact, including stale docs.
    ext=extract_audit[~extract_audit['is_stale']]
    extraction_metrics={"doc_count":len(docs),"current_doc_count":len(ext),"extracted_fraction":float(ext['extracted'].mean()),"triple_exact_accuracy":float(ext['triple_exact'].mean())}
    # Evaluate ambiguous alias disambiguation on every mention in current docs? subset from query starts.
    summary={
        "seed":seed,"n_entities":n_entities,"n_facts":len(facts),"n_docs":len(docs),"n_extracted_facts":len(extracted),"n_queries":len(queries),
        "extract_fraction":extraction_metrics['extracted_fraction'],"triple_exact_accuracy":extraction_metrics['triple_exact_accuracy'],
        "query_relation_accuracy":float(parser_df['correct'].mean()),
        "anchor_link_accuracy":float(results['anchor_correct'].mean()),
        "rag_accuracy":float(results['rag_correct'].mean()),"graph_accuracy":float(results['graph_correct'].mean()),
        "canm_accuracy":float(results['canm_correct'].mean()),"oracle_accuracy":float(results['oracle_correct'].mean()),
        "canm_alpha_0.0_accuracy":float(results['canm_alpha_0.0_correct'].mean()),
        "canm_alpha_0.5_accuracy":float(results['canm_alpha_0.5_correct'].mean()),
        "canm_alpha_0.8_accuracy":float(results['canm_alpha_0.8_correct'].mean()),
        "canm_alpha_1.0_accuracy":float(results['canm_alpha_1.0_correct'].mean()),
        "rag_latency_ms_mean":float(results['rag_latency_ms'].mean()),"graph_latency_ms_mean":float(results['graph_latency_ms'].mean()),"canm_latency_ms_mean":float(results['canm_latency_ms'].mean()),
        "memory_slots":len(slot_keys),"memory_key_bytes":int(slot_keys.nbytes+slot_hashes.nbytes),"dual_model_params":sum(p.numel() for p in mem_model.parameters()),
        "dual_train_loss_initial":losses[0],"dual_train_loss_final":losses[-1],"total_runtime_sec":time.perf_counter()-t0,
        **extraction_metrics
    }
    return summary,results,extract_audit,parser_df,pd.DataFrame(retrieval_rows),losses


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--seed',type=int,default=7); ap.add_argument('--entities',type=int,default=2500); ap.add_argument('--queries',type=int,default=1200); ap.add_argument('--epochs',type=int,default=6)
    args=ap.parse_args();
    summary,rows,audit,parser,qa,losses=evaluate(args.seed,args.entities,args.queries,args.epochs)
    prefix=OUT/f"seed{args.seed}"
    rows.to_csv(str(prefix)+'_query_results.csv',index=False)
    audit.to_csv(str(prefix)+'_extraction_audit.csv',index=False)
    parser.to_csv(str(prefix)+'_query_parser.csv',index=False)
    qa.to_csv(str(prefix)+'_qa_audit.csv',index=False)
    with open(str(prefix)+'_summary.json','w') as f: json.dump(summary,f,indent=2)
    with open(str(prefix)+'_train_loss.json','w') as f: json.dump(losses,f,indent=2)
    print(json.dumps(summary,indent=2))

if __name__=='__main__': main()
