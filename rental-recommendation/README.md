# Kaggle Rental Product Recommendation Competition

## Transformer-Based Session Recommendation System

A session-based recommendation pipeline that combines candidate retrieval with a custom Transformer reranker to produce the **top 6 rental products** for each user session.

<p align="center">
  <img src="./images/generated_hero.png" alt="Rental product recommendation project overview" width="900">
</p>

[View the project presentation](./presentation.pdf)

## Results

- Public leaderboard: **0.42043 Recall@6**, Rank **#2**
- Private leaderboard: **0.39703 Recall@6**, Rank **#6**

<p align="center">
  <img src="./images/results.png" alt="Rental recommendation Kaggle leaderboard results" width="900">
</p>

## Problem

Users browse a rental e-commerce website through actions such as:

- entering a category page;
- viewing the products shown on that page; and
- clicking individual product pages.

The task is to use the current session context to predict the **six products most likely to be clicked next**.

```text
Session behavior
    -> candidate retrieval
    -> Transformer reranking
    -> top-6 product IDs
```

The competition metric is **Recall@6**.

## Session Representation

The model uses two main types of session information:

1. **Category context**
   - current category;
   - products shown on the category page; and
   - their impression positions.

2. **Clicked-product history**
   - products already clicked in the session;
   - click order; and
   - sequential context.

## Candidate Generation

Before neural reranking, the system builds a manageable candidate pool from:

- category-page impressions;
- next-click retrieval;
- co-click retrieval;
- category popularity; and
- global popularity.

This hybrid retrieval stage improves coverage while keeping Transformer inference efficient.

## Token Encoding

Each candidate is represented by the elementwise sum of learned embeddings:

```text
candidate token
  = item embedding
  + token-kind embedding
  + role embedding
  + retrieval-source embedding
  + impression-position embedding
  + retrieved-list-position embedding
```

Each component is projected into a **256-dimensional embedding space**.

The features help the model distinguish:

- which product the token represents;
- whether the token is history or a candidate;
- how the candidate entered the pool; and
- its position before neural reranking.

History tokens use the same embedding framework but do not require candidate-source or candidate-position values.

## Transformer Reranker

<p align="center">
  <img src="./images/architecture.png" alt="Three-layer eight-head Transformer reranker architecture" width="900">
</p>

The input sequence contains:

```text
[CLS] + session-history tokens + candidate tokens
```

The reranker uses:

- **3 Transformer encoder layers**
- **8 attention heads per layer**
- **256-dimensional token embeddings**

Self-attention allows:

- candidate products to interact with session history;
- candidates to compare against one another; and
- the CLS token to summarize the complete session.

## Candidate Scoring

After the Transformer encoder:

- the final CLS vector represents the session;
- the final candidate vectors represent context-aware products; and
- each candidate logit is computed with a dot product.

```text
logit_i = dot(CLS, candidate_i)
```

Candidates are sorted by their logits, and the six highest-scoring product IDs form the submission.

## Training Objective

The model is trained with cross-entropy loss over the candidate set.

For each training row:

- the next clicked product is the positive label;
- all other candidates are treated as negatives; and
- the model learns to increase the positive candidate's score while reducing incorrect candidate scores.

## Sequential Training-Data Construction

One user session can generate multiple next-click training examples.

Example:

```text
Category -> click P123 -> click P456 -> click P789
```

This becomes:

1. predict `P123` from the category and impression context;
2. predict `P456` from the category plus `P123`;
3. predict `P789` from the category plus `P123` and `P456`.

This converts raw browsing sessions into sequential next-click supervision.

## Chronological Validation

Sessions were sorted by time and split chronologically:

- earliest **90%** for training;
- latest **10%** for validation.

A time-based split prevents future-session leakage and better matches the competition test setting than a random split.

## End-to-End Pipeline

```text
Raw session
    |
    v
Parse category, impressions, and clicks
    |
    v
Generate retrieved candidates
    |
    v
Encode history and candidate features
    |
    v
3-layer, 8-head Transformer encoder
    |
    v
CLS-to-candidate dot-product scoring
    |
    v
Select top 6 products
```

## Key Takeaways

- Retrieval and reranking solved different parts of the problem: retrieval improved coverage, while the Transformer improved ordering.
- Candidate-source and position embeddings preserved useful pre-ranking signals.
- Sequential next-click rows extracted more supervision from each session.
- Chronological validation provided a more realistic estimate of leaderboard performance.

## Technologies

`Python` `PyTorch` `Transformer Encoder` `Session Recommendation` `Candidate Retrieval` `Neural Reranking` `Cross-Entropy Loss` `Recall@6`

## Visual Assets

- `images/generated_hero.png`: generated project banner for the README
- `images/architecture.png`: Transformer reranker slide from the presentation
- `images/results.png`: leaderboard/result slide from the presentation
