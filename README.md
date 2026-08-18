# Sequential Session-Based Recommender with Self-Attention

Session-based recommender with a sequence model and a baseline built for comparison.

## The setup

This repo starts with timestamped user interactions, turns them into ordered sequences, and asks a
simple question: does sequence order improve the next-item prediction enough to matter?

## Model split

- Baseline: popularity or matrix-factorisation, no sequence awareness
- Sequential model: transformer encoder with positional embeddings and causal masking

## Evaluation lens

Use Recall@k and NDCG@k on a leave-last-interaction-out split. Then remove or randomise positional
encoding and see whether the gain survives.

## Minimal structure

```
src/data/   sequence building and split logic
src/models/ baseline + transformer model
src/eval/   ranking metrics and ablation
src/serve/  FastAPI endpoint plus Redis cache
tests/      claim-shape and metric tests
```

## What success looks like

The sequential model should beat the order-blind baseline, and the ablation should show that
recency/position is the real reason.
