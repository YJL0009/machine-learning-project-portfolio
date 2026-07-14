# Kaggle CSIRO - Image2Biomass Prediction

## DINOv3-Large High-Resolution Biomass Regression

A high-resolution computer-vision system for estimating pasture dry biomass directly from **1024 x 2048 RGB field images**.

<p align="center">
  <img src="./images/generated_hero.png" alt="Kaggle CSIRO Image2Biomass project overview" width="900">
</p>

[View the project presentation](./presentation.pdf)

## Competition Result

- **Silver Medal**
- **Rank 18 of 3,805 teams**
- **Top 0.5%**
- Leaderboard score: **0.64420**

<p align="center">
  <img src="./images/results.png" alt="Image2Biomass Silver Medal and final competition result" width="900">
</p>

## Problem

The task is to estimate dry biomass components from field photographs. The final system directly predicts:

- `Dry_Green_g`
- `Dry_Clover_g`
- `Dry_Dead_g`

Additional evaluation targets are derived consistently:

```text
GDM = Dry_Green_g + Dry_Clover_g
Dry_Total_g = GDM + Dry_Dead_g
```

The competition uses a weighted R2-style metric across the biomass targets.

## Final Architecture

<p align="center">
  <img src="./images/architecture.png" alt="DINOv3-Large patch-mean pooling architecture" width="900">
</p>

```text
1024 x 2048 RGB image
        |
        v
DINOv3-Large backbone
        |
        v
8,192 patch tokens x 1,024 dimensions
        |
        v
Exclude CLS and register tokens
        |
        v
Mean pool patch tokens
        |
        v
1 x 1,024 image representation
        |
        v
MLP regression head
        |
        v
3 direct biomass predictions
```

## DINOv3-Large Backbone

The input image is divided into **16 x 16 patches**:

```text
1024 / 16 = 64
2048 / 16 = 128
64 x 128 = 8,192 patches
```

DINOv3-Large converts the image into **8,192 patch tokens**, each with **1,024 features**. The final model excludes special tokens and averages only the patch tokens, producing one global `1 x 1024` image representation.

Patch-mean pooling was selected because it:

- preserves information from the full high-resolution image;
- aggregates local vegetation patterns;
- avoids relying only on the CLS token; and
- provides a compact representation for regression.

## Regression Head

```text
1,024-dimensional pooled feature
    -> LayerNorm
    -> Linear(1024, 512)
    -> GELU + Dropout
    -> Linear(512, 256)
    -> GELU + Dropout
    -> Linear(256, 3)
```

The three outputs correspond to green biomass, clover biomass, and dead biomass.

## Preprocessing and Augmentation

Training-time transforms included:

- horizontal flipping;
- brightness adjustment;
- contrast adjustment;
- saturation adjustment;
- hue adjustment;
- gamma adjustment;
- optional soft-shadow augmentation; and
- DINOv3-compatible normalization.

Validation used deterministic preprocessing only.

These augmentations were designed to improve robustness to:

- left-right composition changes;
- sunlight and exposure variation;
- color differences between field images; and
- shadows that could otherwise be confused with biomass structure.

## Two-Stage Fine-Tuning

### Stage 1 - Frozen Backbone

- Freeze the pretrained DINOv3-Large backbone.
- Train only the patch-mean pooling path and MLP regression head.
- Learn an initial mapping from pretrained visual features to biomass targets.

### Stage 2 - Fine-Tune the Final Transformer Block

- Resume from the best Stage 1 checkpoint.
- Unfreeze the final DINOv3 transformer block.
- Use a small backbone learning rate.
- Continue training with the regression head unfrozen.
- Optionally tune the final normalization layer.

This strategy improved task adaptation while preserving pretrained visual representations.

## Training Setup

The final training workflow used:

- 5-fold cross-validation;
- AdamW optimization;
- automatic mixed precision;
- gradient clipping;
- learning-rate scheduling; and
- best-checkpoint selection using the competition validation metric.

## Explored Alternatives

Several additional approaches were investigated but were not used in the final submission:

### Sliding-Window / Tiled Images

The image was split into local crops, encoded independently, and aggregated before regression.

**Potential benefit:** stronger local detail.  
**Limitation:** expensive computation and weaker global context.

### Multi-Head Prediction

A shared DINOv3 feature was passed into separate target-specific regression heads.

**Potential benefit:** target specialization.  
**Limitation:** additional complexity without a clear gain over the shared three-output head.

### Segmentation and Depth Fusion

RGB features were combined with vegetation-mask and depth/structure features.

**Potential benefit:** explicit structural cues.  
**Limitation:** more preprocessing, noisy auxiliary signals, and a more complex pipeline.

## Key Takeaways

- High-resolution patch tokens were valuable for capturing fine vegetation patterns.
- Patch-mean pooling provided an effective global image representation.
- Two-stage fine-tuning balanced transfer learning and task-specific adaptation.
- The simplest shared regression head outperformed more complex explored alternatives in the final system.

## Technologies

`Python` `PyTorch` `DINOv3-Large` `Vision Transformer` `Image Regression` `Transfer Learning` `Mixed Precision` `Cross-Validation`

## Visual Assets

- `images/generated_hero.png`: generated project banner for the README
- `images/architecture.png`: model architecture slide from the presentation
- `images/results.png`: competition result slide from the presentation
