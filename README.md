# Sequential Session-Based Recommender with Self-Attention

**Status: scaffolded** — skeleton only, no trained model yet.

## Problem

A recommender that scores items independently per user misses order and recency: a product viewed
five minutes ago should weigh differently than one viewed three months ago, and a session that
pivots from one style to another should shift what gets recommended next. This project builds the
smallest honest version of that: a sequential recommender that encodes a user's interaction history
as an ordered sequence and predicts the next likely interaction, benchmarked against an order-blind
baseline to isolate exactly how much sequence position is worth.

## Named mechanism

A transformer encoder over interaction sequences (multi-head self-attention across a user's
chronologically ordered item history, learned positional embeddings so recency is explicit rather
than implied, causal masking so the model only attends to past interactions when predicting the next
one) trained with a next-item prediction objective, benchmarked against a sequence-blind
popularity/matrix-factorisation baseline using ranking metrics (Recall@k, NDCG@k) on a
leave-last-interaction-out split per user.

## Stack

Python, PyTorch (self-attention sequence model), scikit-learn (baseline), FastAPI (serving
endpoint), Redis (session-sequence cache for low-latency next-item lookup), Docker.

## Scope

One person, 2-3 weekends. One public sequential-interaction dataset (e.g. MovieLens with
timestamps), a bounded sequence length (e.g. last 20-50 interactions per user), two model variants
(order-blind baseline vs. sequential transformer). Not a claim of large-scale production traffic,
not a re-implementation of any specific vendor tooling.

## Measured-claim target

Sequential transformer recommender improves Recall@10 / NDCG@10 by N% over an order-blind
popularity baseline on held-out next-interaction prediction, with the gap attributable specifically
to sequence position and recency (ablate positional encoding to confirm it drives the improvement,
not just model capacity).

## Build spec

1. Pick a public dataset with timestamped user-item interactions; build per-user sequences ordered
   by time, bounded to the most recent N interactions, with a leave-last-interaction-out split for
   evaluation.
2. Implement the order-blind baseline: a popularity or matrix-factorisation model with no sequence
   awareness, as the honest floor to beat.
3. Implement the sequential transformer: multi-head self-attention over the interaction sequence,
   learned positional embeddings, causal masking, trained with a next-item prediction loss.
4. Evaluate both with Recall@k and NDCG@k on the held-out next-interaction; record the delta.
5. Run an ablation: retrain the sequential model with positional encoding removed/randomised, and
   confirm the metric drop, to show the improvement is genuinely coming from sequence position and
   not just extra model capacity.
6. Precompute or cache recent session sequences in Redis; serve next-item recommendations via a
   FastAPI endpoint, measuring p95 latency.
7. Containerize with Docker; write up the measured claim, including the ablation result.

## Repo layout

```
src/data/    dataset loading, per-user sequence construction, leave-last-out split
src/models/  baseline (popularity/matrix-factorisation) + sequential transformer
src/eval/    Recall@k / NDCG@k metrics, positional-encoding ablation
src/serve/   FastAPI endpoint + Redis session-sequence cache
tests/       stub tests asserting the shape of the eventual measured claim
scripts/     CLI entry points (train, evaluate, ablate, serve)
```

## Status

`queued` → **`scaffolded`** (this commit) → `in-progress` → `built`. See `_Bank/TODO.md` in the JOBS
folder for the canonical spec this was scaffolded from.
