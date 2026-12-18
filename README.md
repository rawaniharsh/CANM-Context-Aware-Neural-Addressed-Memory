# CANM-v1.1: Learned Addressing + Recurrent Compositional Retrieval

A CPU-runnable research prototype for learned memory addressing and iterative multi-hop retrieval without raw text chunk retrieval at inference time.

## Recommended configuration

Use **address-only supervision** for now:

1. Train the shared query/key networks on one-hop `(entity, relation) -> object` address examples.
2. At inference, read a relation-specific memory bank.
3. Convert the returned object distribution into the next entity state.
4. Reuse the same learned reader for the next relation.

The three-seed experiment achieved 100% exact-match with both hard and soft reads from 2 through 8 hops on the current synthetic benchmark. The separate path-supervised fine-tuning variant preserved hard top-1 accuracy but severely damaged soft composition; see `ARCHITECTURE_REPORT.md`.

## Install and reproduce

Python 3.10+, NumPy, pandas and CPU PyTorch:

```bash
pip install -r requirements.txt
./run_address_only_three_seeds.sh
```

Each seed uses 2,500 entities × 4 relations = 10,000 facts. It trains the one-hop address map for 10 epochs, tests 300 queries per path depth and evaluates path depths 2–8, then performs fact corrections and deletions.

Run an individual seed:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python run_address_only_ablation.py --seed 7 --outdir address_only_seed_7
```

## Query demo

```bash
python query_demo.py --run address_only_seed_7 \
  --question 'Starting from entity_00042, follow reports_to then owns then annual_value and return the exact amount.'
```

The demo supports both `canm_address_only.pt` and `canm_v1.pt` checkpoints. The entity ID and relation names are parsed by a simple rule-based parser, not an LLM.

## Key files

- `learned_compositional_memory.py` — learned query/key model and recurrent read operation.
- `run_address_only_ablation.py` — recommended training variant.
- `run_three_seeds.sh` — path-supervised negative ablation runner.
- `run_address_only_three_seeds.sh` — recommended reproduction runner.
- `evaluate_long_hops.py` — 2–8 read path evaluation.
- `evaluate_address_only_updates.py` — updates and deletions.
- `query_demo.py` — sample query interface.
- `ARCHITECTURE_REPORT.md` — mathematical description, experiments, limitations and research decision.

## Scientific caveats

- Synthetic functional KB; one outgoing object per entity/relation.
- All one-hop facts are present in training; held-out property is path composition/length.
- Query parser supplies clean entity and relation IDs; natural-language entity linking is unsolved.
- Exact values are stored in an external typed sidecar.
- The symbolic graph baseline is equally accurate and simpler on this benchmark.
- No official PANINI, MLP Memory, MEMORILLA or MoM reproduction is included.
- No claim that CANM replaces RAG in general or that its novelty is established.
