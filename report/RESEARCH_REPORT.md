# CANM-v2: Constructing and Composing Memory from Noisy Multi-Document Text

**Research status:** exploratory prototype and controlled synthetic evaluation  
**Hardware:** CPU only  
**Seeds:** 7, 19, 42  
**Corpus size:** 10,000 facts / 2,500 entities / 10,350 documents per seed  
**Evaluation:** 1,440 multi-step questions total

## Executive summary

We implemented a software-only pipeline that starts from natural-language documents rather than clean triples. It extracts relation records, resolves ambiguous aliases with local descriptors, maintains the latest dated fact, and composes multi-hop answers by repeatedly reading a learned addressable memory.

On the current generated corpus, CANM-v2 answered 1,440/1,440 questions correctly. An extracted-graph baseline also answered 1,440/1,440; a TF-IDF RAG proxy answered 1,420/1,440 (98.61%). CANM-v2 was faster than this RAG proxy in the measured batched CPU query loop (1.75 ms/query vs 3.29 ms/query averaged across seeds), but slower than direct graph lookup (0.22 ms/query).

**This is not evidence that neural memory is better than RAG or graphs.** The benchmark is synthetic, the extracted graph is an exact structured baseline, and an address-score ablation shows that the pure neural score alone reaches only 58.1% accuracy. A lexical-only slot score is already perfect on this corpus. The learned neural tower therefore has not demonstrated an accuracy contribution under the current data conditions.

The useful outcome is an end-to-end prototype and a reproducible test harness that exposes the next research question: how to make learned memory addressing useful when aliases and contextual descriptions are paraphrased, incomplete, noisy, or unseen—not merely when the same lexical descriptors appear in both memory keys and questions.

## Research question

Can we compile noisy multi-document text into addressable memory slots and perform compositional multi-hop reads without retrieving raw text chunks at answer time, while preserving exact values and resolving ambiguous entity mentions?

This question is deliberately narrower than “replace RAG.” The prototype tests whether natural-language memory keys and repeated addressable reads can support multi-hop reasoning over facts constructed from documents.

## Related work and novelty boundary

The broad idea of extracting structured information from documents and reasoning across documents is already established:

1. **DocSage (March 2026)** combines dynamic schema discovery, structured extraction with error-aware correction, and schema-aware relational reasoning over multiple documents. The authors report improvements over long-context LLM and RAG baselines on two multi-document/multi-entity QA benchmarks. This overlaps strongly with document-to-memory construction and cross-document joins. https://arxiv.org/abs/2603.11798
2. **BifrostRAG (Automation in Construction, March 2026)** builds entity and document graphs and combines semantic retrieval with graph traversal. The paper reports 92.8 precision, 85.5 recall and 87.3 F1 on OSHA multi-hop questions. This overlaps with hybrid retrieval and graph-structured multi-hop access. https://doi.org/10.1016/j.autcon.2026.106794
3. **MEMORILLA (arXiv:2610.21375, 2026)** reads a document-embedding collection through query-dependent learned memory slots, using 16 memory tokens in its supervised experiments. Its authors explicitly note that fixed-size latent memory can lose exact names and other fine detail. This is directly relevant to compact memory versus exact-value fidelity. https://arxiv.org/abs/2610.21375
4. **MEBench (EMNLP 2025)** provides 4,780 cross-document multi-entity questions across comparative, statistical and relational reasoning, and reports that strong LLMs in its study reached about 59% accuracy. It is a much stronger next evaluation target than our generated benchmark. https://aclanthology.org/2025.emnlp-main.77/

Consequently, we do **not** claim novelty for document extraction, graph construction, multi-hop QA, learned memory slots, or hybrid memory. The provisional research seam is the interaction between (a) ambiguity-aware candidate generation, (b) learned text-conditioned slot addressing, and (c) repeated value-pointer composition, evaluated under controlled changes to aliases, descriptions, and document versions. This seam still requires a systematic novelty review and comparison against the official implementations of DocSage, BifrostRAG, MEMORILLA and other relevant systems.

## System architecture

### 1. Document corpus

Each seed generates:
- 2,500 synthetic entities with names, initials, aliases, roles, divisions, regions and group descriptors;
- 10,000 facts: three entity-valued relations and one exact annual monetary value per entity;
- 10,000 current fact documents plus 350 older conflicting drafts (3.5% stale versions);
- unrelated entity mentions in distractor text;
- variant sentence templates and held-out relation phrasing;
- exact two-decimal USD values.

This is a **naturalistic synthetic corpus**, not a collection of real business, legal or insurance documents. It has controlled ambiguity and temporal conflicts, but does not contain OCR noise, tables, scanned PDFs, long documents, or open-world entity discovery.

### 2. Extraction and linking

- Entity mention candidates are found using an alias dictionary (canonical name, initial/surname alias and deliberately shared aliases).
- A `LinearSVC` relation classifier predicts one of three relation types and the direction of the subject/object arguments. It is trained on document templates 0–8 and evaluated on a held-out template.
- A context-overlap resolver uses the role/division/region/group description immediately following a mention to select among alias candidates.
- A regular expression extracts exact USD values.
- A timestamp-based latest-record store resolves older conflicting drafts in favour of the more recent record.

The extractor is therefore **partly learned and partly rule-based**. It is not an LLM-based open-domain IE system.

### 3. Learned memory addressing

Each memory slot represents a subject/relation pair. Its text key contains the entity name, known aliases, profile descriptors and relation description. A dual-tower MLP maps the natural-language query address and memory key into a 48-dimensional normalized vector. The towers are trained with an in-batch contrastive objective.

At inference:
- the first read uses the surface alias plus surrounding profile context;
- an alias index proposes the candidate entities;
- a combined score ranks candidates using the learned neural similarity and a hashed lexical similarity residual;
- later reads use the previously retrieved entity as the next-hop memory address;
- the final object is returned from a typed symbolic fact-value store.

This is a **hybrid neural-addressed symbolic memory**. The stored values are not all encoded into neural weights. No raw document chunk is retrieved by CANM during the answer loop, but the system still relies on an extracted fact store and alias candidate index.

### 4. Compositional retrieval

Questions contain 2–4 retrieval steps. The final step retrieves an exact annual USD value; preceding steps traverse one to three entity-valued relations. The system reuses the same address/read operation at each hop. The complete path combinations are not used as training targets; the learned tower is trained on one-step address/value pairs.

## Experimental setup

| Setting | Value |
|---|---:|
| Entities per seed | 2,500 |
| Facts per seed | 10,000 |
| Documents per seed | 10,350 |
| Stale conflicting drafts | 350 (3.5%) |
| Questions | 600 (seed 7), 600 (seed 19), 240 (seed 42) |
| Total evaluated questions | 1,440 |
| Path length | 2–4 steps, including final scalar read |
| Neural memory | 206,304 parameters; 10,000 slots |
| Memory key arrays | 42,880,000 bytes (neural keys + hashed slot features) |
| Training | 3 epochs, CPU, three independent seeds |

Baselines:
- **TF-IDF RAG proxy:** hashed word-unigram/bigram TF-IDF index; top-50 document candidates; extracted fact record is used after document retrieval.
- **Extracted graph:** same extracted records, looked up by subject and predicted relation.
- **CANM-v2:** learned dual-tower address plus lexical residual and recurrent value-pointer reads.
- **Oracle:** gold starting entity and gold relations, used as an upper bound.

The TF-IDF baseline is not a modern dense-embedding RAG pipeline, and the extracted graph is not a reproduction of PANINI or BifrostRAG. We did not execute official third-party implementations in this experiment.

## Results

### Overall exact answer accuracy

| Method | Correct | Queries | Accuracy |
|---|---:|---:|---:|
| TF-IDF RAG proxy | 1,420 | 1,440 | 98.61% |
| Extracted graph | 1,440 | 1,440 | 100.00% |
| CANM-v2 | 1,440 | 1,440 | 100.00% |
| Oracle | 1,440 | 1,440 | 100.00% |

### By path length

| Steps (including scalar read) | Queries | TF-IDF RAG | Extracted graph | CANM-v2 |
|---|---:|---:|---:|---:|
| 2 | 499 | 98.20% | 100.00% | 100.00% |
| 3 | 474 | 98.73% | 100.00% | 100.00% |
| 4 | 467 | 98.93% | 100.00% | 100.00% |

### Document construction metrics

Across 30,000 current fact documents from three seeds:
- 30,000/30,000 documents produced an extracted record;
- 29,993/30,000 records were exact on subject, relation and object (99.9767% mean exact triple accuracy);
- held-out query relation classification was 100%;
- starting-anchor resolution was 100% on the generated query sample.

The 7 extraction errors all came from seed 7. This should not be interpreted as real-world extraction accuracy: the templates, mention patterns and descriptors are generated from a known schema.

### Query latency and memory

Mean per-query timings across seed runs (CPU; batched query evaluation):
- TF-IDF RAG proxy: 3.29 ms;
- extracted graph: 0.22 ms;
- CANM-v2: 1.75 ms.

The graph baseline is the fastest because it performs direct structured lookups. CANM is faster than the text retrieval baseline in this implementation but slower than the graph. These timings exclude corpus construction, model training and index building. They are local prototype measurements, not deployment benchmarks.

The CANM key arrays consume 42.88 MB, including the dense hashed lexical features and 48-dimensional neural key vectors. This does not include Python dictionary/object overhead, the extracted fact-value store, the document index, or model/optimizer memory.

## Critical ablation: does the neural address help?

We varied the lexical residual weight `alpha`, where `alpha=0` is pure learned neural similarity and `alpha=1` is pure lexical similarity. The ablation is available across all three seeds (1,440 queries total).

| Lexical weight alpha | Meaning | Accuracy |
|---:|---|---:|
| 0.0 | Pure neural address score | 58.06% |
| 0.5 | Equal neural + lexical score | 100.00% |
| 0.8 | 20% neural + 80% lexical score | 100.00% |
| 1.0 | Pure lexical slot score | 100.00% |

This is the most important negative result. The current generated benchmark can be solved by lexical matching over entity aliases and profile descriptors. The neural address tower has **not** demonstrated incremental accuracy benefit. The 100% CANM-v2 result therefore belongs to the hybrid system, not to the neural component alone.

## What has and has not been demonstrated

### Demonstrated in this experiment
- The pipeline can construct 10,000 addressable subject/relation slots from 10,350 natural-language documents on CPU.
- The relation extraction model generalizes to one held-out document template in this controlled setting.
- Contextual alias candidate resolution handles the generated homonym collisions.
- A repeated memory read can compose 2–4 step questions and return exact numerical values.
- The extracted graph and CANM-v2 both match the oracle on this benchmark; TF-IDF RAG misses 20 answers.

### Not demonstrated
- Superiority over strong dense/hybrid RAG, graph RAG, DocSage, PANINI, BifrostRAG or MEMORILLA.
- End-to-end neural extraction or open-vocabulary entity linking.
- Generalization to real enterprise PDFs, OCR, tables, long documents, unseen entity aliases, or arbitrary relations.
- A measurable benefit from the neural address network versus lexical addressing.
- Deletion, correction and conflict-resolution guarantees beyond the latest-timestamp rule used in the synthetic generator.
- A publication-grade novelty claim.

## Threats to validity

1. **Synthetic templates:** documents follow generated templates and the entity schema is known.
2. **Descriptor leakage:** profile text in query and memory keys contains strong lexical clues.
3. **Candidate alias index:** first-hop candidate generation uses known aliases; unseen aliases are not tested.
4. **Relation vocabulary:** only four relations are evaluated.
5. **Path construction:** facts are known at training time; the test measures recombination across paths, not unseen fact acquisition.
6. **Weak RAG baseline:** TF-IDF is not a competitive modern dense retriever plus reranker.
7. **Exact graph baseline:** graph and CANM share extracted records; this is a strong upper bound once extraction succeeds.
8. **Small query sample relative to corpus:** 1,440 questions are useful for prototype validation but not enough to support broad generalization claims.

## Recommended next research phase

1. Evaluate on **MEBench** (4,780 cross-document multi-entity questions) and a document-level relation extraction benchmark; preserve train/test splits and entity attribution metrics.
2. Replace fixed alias detection with open-vocabulary entity mention detection and learned entity linking.
3. Create a paraphrase-shift test where document descriptions and query descriptions use different wording, including unseen aliases and ambiguous entity candidates.
4. Compare a true dense RAG baseline, a hybrid BM25+dense reranker, an extracted graph, and CANM with identical extraction outputs.
5. Train the neural address with hard negatives from the same alias-collision set and evaluate pure-neural addressing separately from lexical residuals.
6. Add explicit correction/deletion operations and measure downstream path invalidation, update latency and interference.
7. Only after those tests, decide whether the research contribution is the memory representation, the ambiguity-aware addressing objective, or simply a reproducible benchmark finding.

## Reproduction

From `src/`:

```bash
python run_sprint04.py --seed 7 --entities 2500 --queries 600 --epochs 3
python run_sprint04.py --seed 19 --entities 2500 --queries 600 --epochs 3
python run_sprint04.py --seed 42 --entities 2500 --queries 240 --epochs 3
```

To regenerate the example corpus:

```bash
python export_synthetic_corpus.py 7 2500 600
```

See `README.md`, `DATASET_CARD.md`, and `results/` for file definitions and the row-level audit trail.
