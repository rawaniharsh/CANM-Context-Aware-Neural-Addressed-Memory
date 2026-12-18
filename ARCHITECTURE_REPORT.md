# CANM-v1.1: Learned Addressing with Recurrent Compositional Retrieval

**Status:** runnable research prototype and controlled synthetic experiments. This is not yet a demonstrated RAG replacement, not an official reproduction of competing systems, and not a validated novel research contribution.

## Executive summary

We implemented a CPU-runnable memory model with learned query addressing and learned memory keys. A query state and relation are mapped to a vector, which addresses a relation-specific bank of learned keys. The memory returns a distribution over typed object IDs. For an intermediate entity-valued fact, the expected entity embedding becomes the state for the next read. The same learned query/key networks are reused at every hop.

The most important experiment was an ablation of explicit multi-hop path fine-tuning:

- **Address-only supervision:** train on every one-hop `(entity, relation) -> object` fact, then compose by repeatedly applying the shared learned reader. This achieved **100% exact-match with both hard and soft reads across 2–8 hops**, on three seeds (300 questions per seed and depth).
- **Address + explicit path supervision:** additionally fine-tune on 2- and 3-hop paths using a straight-through hard-forward/soft-gradient objective. Hard top-1 inference remained 100% at 2–4 hops, but soft posterior composition collapsed with depth: 65.8% at 2 hops, 0.56% at 3 hops and 0.22% at 4 hops (mean across three seeds).

This is an unexpected negative ablation. In this synthetic setting, the extra path loss is unnecessary and appears to damage the calibrated soft address distribution. The recommended prototype therefore uses address-only training and recurrent soft composition. The operation composes learned reads, but a separate trainable path-composer module is not currently part of the model.

The result demonstrates that a learned, shared address function can compose known one-hop transitions into longer paths in a controlled functional knowledge base. It does **not** establish an advantage over exact symbolic graph traversal, which is simpler, smaller and also exact on this benchmark.

---

## 1. Research question

Can a learned memory-addressing function be applied recurrently so that the output of one memory read becomes the query state for the next read, enabling exact multi-hop retrieval without retrieving text chunks at inference time?

The initial hypotheses are:

1. **H1 — Learned addressing:** contrastive training can learn a high-precision mapping from `(entity state, relation)` to a memory slot.
2. **H2 — Compositional generalization:** reusing the same address/read operation can compose paths longer than one hop, without path-specific training.
3. **H3 — Local updates:** changing the typed value in a memory slot changes dependent downstream answers without retraining the address network.
4. **H4 — Deletion detection:** inactive/deleted slots can be rejected using address confidence, with a controllable false-abstention rate.

The experiment supports H1–H3 in this synthetic setting. H4 is promising but its threshold calibration remains weak.

## 2. Architecture

### 2.1 Memory representation

For each fact, the benchmark contains a typed record:

\[
f_i=(s_i,r_i,o_i,a_i),
\]

where `s` is a subject entity, `r` is a relation, `o` is an entity ID or exact numeric-value ID, and `a` indicates whether the slot is active.

The model learns entity embeddings \(E_s\), relation embeddings \(R_r\), a query network \(f_q\), and a key network \(f_k\):

\[
q_\theta(z,r)=\operatorname{norm}(f_q([z;R_r]))
\]

\[
k_\phi(s,r)=\operatorname{norm}(f_k([E_s;R_r])).
\]

For a query state `z` and relation `r`, the relation-specific bank is scored:

\[
\ell_{s,r}=\frac{q_\theta(z,r)^\top k_\phi(s,r)}{\tau},
\qquad
p(s\mid z,r)=\operatorname{softmax}_s(\ell_{s,r}).
\]

Each addressed slot points to a typed value ID. Slot probability is aggregated into an object distribution:

\[
p(o\mid z,r)=\sum_s p(s\mid z,r)\,\mathbf{1}[O_{s,r}=o].
\]

### 2.2 Recurrent compositional retrieval

The initial state is an entity embedding:

\[
z_0=E_{s_0}.
\]

For every relation in a query path, read the appropriate memory bank. If the returned object is another entity, its expected embedding becomes the next state:

\[
z_{t+1}=\sum_o p(o\mid z_t,r_t)E_o.
\]

The same query network, key network and entity embedding table are reused at every step. The terminal typed value is decoded from the exact-value sidecar.

This is **recurrent composition of learned retrieval operations**. There is no separate trainable path-composer MLP in the recommended v1.1 model. A residual composer variant was tested during development and not retained because it reduced exact hard-read performance.

### 2.3 Why two training variants exist

**Variant A — address-only (recommended):** train the query/key networks on one-hop address examples, then repeatedly apply the learned read operation at inference. No multi-hop path examples are used in training.

**Variant B — path-supervised (negative ablation):** continue training on 2- and 3-hop paths using intermediate-slot, intermediate-object and terminal-value losses. The forward pass uses straight-through hard entity selection, while gradients use soft posteriors.

The path-supervised variant was intended to explicitly teach composition. It achieved perfect hard reads, but damaged soft-posterior composition. This makes the address-only variant the better current result.

---

## 3. Training objective

Address training uses a contrastive classification objective. The positive slot is the true `(subject, relation)` address; 192 other subject slots from the same relation bank are sampled as negatives:

\[
\mathcal{L}_{addr}=-\log\frac{\exp(q^\top k_s/\tau)}
{\exp(q^\top k_s/\tau)+\sum_{n\in\mathcal{N}}\exp(q^\top k_n/\tau)}.
\]

The address-only model is trained for 10 epochs across all 10,000 one-hop facts. Compositional retrieval is then evaluated by applying the same learned operation repeatedly. Therefore, the model has seen all individual transitions but has not seen the evaluated multi-hop path sequences.

The path-supervised ablation adds:

\[
\mathcal{L}_{path}=0.35\mathcal{L}_{slot}+0.5\mathcal{L}_{intermediate}+\mathcal{L}_{terminal}.
\]

That additional objective is **not recommended** in the current configuration because it was associated with a severe decline in soft multi-hop accuracy.

---

## 4. Experimental setup

- CPU-only PyTorch implementation; no GPU or external model API.
- Three independent seeds: 7, 11 and 23.
- 2,500 entities and four relations per entity = 10,000 facts per seed.
- Three relations return another entity; one returns a deterministic exact numeric value ID.
- 48-dimensional embeddings.
- 10 address-training epochs, with 192 sampled negative addresses per positive.
- 300 held-out path queries per depth, per seed.
- Path depths of 2–8 reads for the address-only model; the path-supervised ablation was evaluated at depths 2–4.
- Each one-hop transition is present in the training knowledge base. The held-out property is path composition and path length, not unseen facts.
- Updates: 100 changed entity-valued facts per seed. Deletion tests use 40 randomly deactivated slots, with present-slot controls.

The generated KB is deliberately simple: every entity has exactly one outgoing object for each relation. The final numeric value is a deterministic function of an ID (`100000 + 37.13 * id`). This tests exact retrieval and composition, not mathematical reasoning over arbitrary real-world values.

---

## 5. Results

### 5.1 Address-only model: 2–8 hop generalization

| Path depth (memory reads) | Soft exact accuracy, mean ± SD | Hard exact accuracy, mean ± SD |
|---:|---:|---:|
| 2 | 100.0% ± 0.0 | 100.0% ± 0.0 |
| 3 | 100.0% ± 0.0 | 100.0% ± 0.0 |
| 4 | 100.0% ± 0.0 | 100.0% ± 0.0 |
| 5 | 100.0% ± 0.0 | 100.0% ± 0.0 |
| 6 | 100.0% ± 0.0 | 100.0% ± 0.0 |
| 7 | 100.0% ± 0.0 | 100.0% ± 0.0 |
| 8 | 100.0% ± 0.0 | 100.0% ± 0.0 |

Each row contains 900 queries (300 per seed). The 2–8 hop long-path evaluations use new query samples and new evaluation seeds. These results show path-length generalization over the known one-hop transition set; they do not show generalization to unseen facts or noisy natural-language statements.

### 5.2 Explicit path-supervision ablation

| Path depth | Address-only soft | Path-supervised soft | Both hard top-1 variants |
|---:|---:|---:|---:|
| 2 | 100.0% ± 0.0 | 65.8% ± 14.8 | 100.0% ± 0.0 |
| 3 | 100.0% ± 0.0 | 0.56% ± 0.51 | 100.0% ± 0.0 |
| 4 | 100.0% ± 0.0 | 0.22% ± 0.19 | 100.0% ± 0.0 |

This is the most useful result so far. It suggests that the additional path-level objective is mismatched with the desired soft iterative read or pushes the address model into a less calibrated regime. It does not prove that path-level supervision is generally harmful; loss weighting, optimization schedule, temperature and a learned state-composition module still need controlled study.

### 5.3 Updates and deletions on address-only model

| Metric | Mean across seeds |
|---|---:|
| Targeted changed-path exact accuracy | 100% |
| Random post-update exact accuracy | 100% |
| Missing-slot detection AUC | 1.000 |
| Missing recall at nominal 1% FPR threshold | 100% |
| Missing recall at nominal 5% FPR threshold | 100% |
| End-to-end deletion abstention recall | 100% |
| Present-slot false-abstention rate on evaluation controls | 4.46% ± 0.47 |
| Time for 100 sidecar writes | 0.000574 s ± 0.000106 |

The AUC and recall values are based on only 40 deleted slots per seed. The nominal 1% FPR threshold did not transfer cleanly to the separate present controls: observed false abstention was about 4.5%, likely due to small-sample calibration, ties and score distribution. The confidence calibration must be repeated with thousands of held-out controls and a separate threshold-selection set.

### 5.4 Model size and speed

| Component | Approximate size |
|---|---:|
| Trainable parameters (148,320) | 0.593 MB |
| Stored learned keys | 1.920 MB |
| Exact-value sidecar | 0.080 MB |
| Total model + keys + sidecar | 2.593 MB |

Mean address-training time is about 17.5 seconds per seed on this CPU environment. Soft-query latency averaged roughly 0.063 ms for 2 reads, 0.098 ms for 3 reads and 0.141 ms for 4 reads in the original evaluation batches. The 8-read long-path evaluation averaged approximately 0.335 ms per query.

These times are implementation microbenchmarks for a tiny local model; they exclude parsing, natural-language entity linking, persistence, batching overhead in a production service and answer generation. They are not comparable with end-to-end RAG latency.

---

## 6. Interpretation and research decision

### What is promising

1. The query and key networks learn a highly discriminative address function; contrastive loss falls from around 1.06 to around 0.0024.
2. A single shared read operation composes known one-hop transitions into held-out 2–8 read paths.
3. Soft composition remains exact in this controlled setting; the weighted expected entity embedding remains sufficiently concentrated for the next query.
4. Updating a typed value slot changes downstream results without retraining the address network.

### What failed

Explicit path-level fine-tuning made soft posterior composition much worse, despite preserving hard top-1 accuracy. The current hypothesis is optimization-induced loss of address sharpness/calibration, but we have not isolated the precise cause. We should test a frozen-address composer, lower path-loss weights, entropy regularization and temperature calibration before concluding why.

### What is not established

- No advantage over an exact symbolic graph. The graph oracle is simpler and also exact.
- No comparison against actual RAG, PANINI/GSW, MLP Memory, Latent Memory, MEMORILLA or MoM implementations.
- No raw document ingestion, PDF/OCR, language understanding, ambiguous entity linking, multi-valued relationships, source conflicts or unanswerable natural-language queries.
- All one-hop facts are known during training; only path sequences and path length are held out.
- The exact-value sidecar is external and uses synthetic IDs; this is not a fully parametric neural memory.
- No evidence yet of scaling beyond 10,000 facts.
- No established novelty claim.

### Next decisive experiment

The next experiment must replace entity/relation ID oracle inputs with raw text statements and ambiguous names, and include multi-valued relations, duplicate aliases, exact numbers, contradictory statements, missing evidence and updates. The main comparison should be against a strong dense RAG baseline and the actual PANINI/GSW implementation. We should test whether learned addressing still helps when it must resolve the subject and relation from language rather than receive clean IDs.

---

## 7. Related work to compare against

- **MLP Memory (ICLR 2026):** trains an MLP to imitate kNN retrieval over pretraining data and integrates it with language modeling. It is a learned-memory baseline, but not the same external typed relational slot setting. [Paper](https://proceedings.iclr.cc/paper_files/paper/2026/file/d72ae75abaa70a3b19c5d4f436c680d1-Paper-Conference.pdf) · [Code](https://github.com/LUMIA-Group/MLPMemory)
- **PANINI (ICML 2026):** uses entity/event-aware Generative Semantic Workspaces, dual indexes and reasoning-inference-chain retrieval for multi-hop evidence assembly. It is an important structured-memory competitor. [Paper](https://proceedings.mlr.press/v306/rajesh26a.html) · [Code](https://github.com/roychowdhuryresearch/gsw-memory)
- **MEMORILLA (2026):** encodes documents as reusable embeddings and uses learned query-dependent memory tokens with a frozen LLM; it explicitly discusses fine-grained information limitations. [Paper](https://arxiv.org/abs/2610.21375) · [Code](https://github.com/snap-stanford/memorilla)
- **Mixture-of-Memories (2026):** combines latent and lexical neural memory with writable explicit factual memory. A simple neural-plus-fact-store hybrid is therefore not a novel claim. [Paper](https://arxiv.org/abs/2610.25425)
- **MEM1 (2025):** trains recurrent internal memory for long-horizon tasks. It is relevant to iterative memory updates, although its setting differs from external key/value address memory. [Paper](https://arxiv.org/abs/2506.15841)

## 8. Reproducibility

The package includes:

- `learned_compositional_memory.py` — model, training, recurrent reads, updates, deletion tests and path-supervised ablation.
- `run_address_only_ablation.py` — recommended address-only training and evaluation.
- `run_address_only_three_seeds.sh` — full three-seed local run.
- `evaluate_long_hops.py` — new 2–8 hop length test.
- `evaluate_address_only_updates.py` — updates/deletions evaluation.
- `query_demo.py` — structured-query demo for both checkpoint types.
- Per-seed checkpoints, query audit CSVs, update audit CSVs, and aggregate results.

Run with Python 3.10+, NumPy, pandas and CPU PyTorch:

```bash
pip install -r requirements.txt
./run_address_only_three_seeds.sh
```

Try the saved checkpoint:

```bash
python query_demo.py --run address_only_seed_7 \
  --question 'Starting from entity_00042, follow reports_to then owns then annual_value and return the exact amount.'
```
