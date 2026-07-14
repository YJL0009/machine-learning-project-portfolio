# Machine Learning Project Portfolio

This repository documents three Kaggle projects across large-language-model reasoning, computer vision, and recommendation systems.

## Project Gallery

<table>
  <tr>
    <td width="33%" align="center">
      <a href="./aimo3/">
        <img src="./aimo3/images/generated_hero.png" alt="AIMO3 GPT-OSS-120B math reasoning system" width="100%">
      </a>
      <br><strong>AIMO3 Math Reasoning</strong>
    </td>
    <td width="33%" align="center">
      <a href="./image2biomass/">
        <img src="./image2biomass/images/generated_hero.png" alt="CSIRO Image2Biomass regression system" width="100%">
      </a>
      <br><strong>CSIRO Image2Biomass</strong>
    </td>
    <td width="33%" align="center">
      <a href="./rental-recommendation/">
        <img src="./rental-recommendation/images/generated_hero.png" alt="Rental product recommendation system" width="100%">
      </a>
      <br><strong>Rental Product Recommendation</strong>
    </td>
  </tr>
</table>

## Projects

| Project | Area | Main result |
|---|---|---|
| [Kaggle AIMO3 Math Reasoning Competition](./aimo3/) | LLM fine-tuning and tool-augmented reasoning | Competition score: **40.5 / 50**; **100% majority-vote accuracy** on AIME 2025 and 2026 |
| [Kaggle CSIRO - Image2Biomass Prediction](./image2biomass/) | High-resolution image regression | **Silver Medal**, Rank **18 of 3,805 teams**, leaderboard score **0.64420** |
| [Kaggle Rental Product Recommendation Competition](./rental-recommendation/) | Session-based recommendation | Public Rank **#2**; Private Rank **#6** |

## Technical Focus

- LoRA fine-tuning of GPT-OSS-120B
- Harmony-format Python tool-calling trajectories
- vLLM inference with persistent Jupyter execution
- DINOv3-Large for high-resolution image regression
- Transformer-based session recommendation
- Candidate retrieval, neural reranking, and chronological validation

## Repository Structure

```text
ml-project-portfolio/
├── README.md
├── aimo3/
│   ├── README.md
│   ├── presentation.pdf
│   └── images/
├── image2biomass/
│   ├── README.md
│   ├── presentation.pdf
│   └── images/
└── rental-recommendation/
    ├── README.md
    ├── presentation.pdf
    └── images/
```

Each project directory contains a concise technical overview and a PDF presentation with architecture diagrams, methodology, and results.

## Author

**Jinlong Yao**

This portfolio focuses on project design, experimentation, and competition outcomes. Competition datasets and proprietary or competition-sensitive code are not included.
