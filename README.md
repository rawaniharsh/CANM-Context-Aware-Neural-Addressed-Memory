# CANM-v2 Research Package

This package contains a CPU-runnable prototype for constructing a hybrid neural-addressed memory from noisy multi-document text and answering compositional multi-hop queries.

## Quick start

Python 3.10+ recommended. Install dependencies:

```bash
pip install -r requirements.txt
```

Run the three experiment seeds:

```bash
cd src
python run_sprint04.py --seed 7 --entities 2500 --queries 600 --epochs 3
python run_sprint04.py --seed 19 --entities 2500 --queries 600 --epochs 3
python run_sprint04.py --seed 42 --entities 2500 --queries 240 --epochs 3
```

Regenerate the exported seed-7 dataset:

```bash
python export_synthetic_corpus.py 7 2500 600
```

## Package structure

- `src/run_sprint04.py`: document generator, extraction, entity linking, learned memory and evaluation.
- `src/export_synthetic_corpus.py`: export entities, documents, facts and questions.
- `dataset/`: generated seed-7 corpus and query set.
- `results/`: per-seed summaries, query audits, extraction audits, aggregate metrics and ablations.
- `report/RESEARCH_REPORT.md`: experiment design, results, limitations and next steps.
- `report/DATASET_CARD.md`: dataset documentation.

## Important interpretation

CANM-v2 is a hybrid neural-addressed symbolic memory, not a pure neural memory and not a proven RAG replacement. The current results are on a generated corpus. The address ablation shows that pure neural similarity is not sufficient on this benchmark, while lexical slot similarity alone performs perfectly. Do not claim a neural-memory advantage from these results.

## Compute

The reference runs were completed on CPU only. PyTorch is used for the small dual-tower address network; scikit-learn is used for relation/query classification and TF-IDF retrieval.
