# Average Calibration Losses for Medical Segmentation

- Source: [arXiv:2506.03942](https://arxiv.org/abs/2506.03942)
- Authors: Theodore Barfoot et al.; year: 2025.
- Contribution: per-image differentiable marginal L1 ACE losses and dataset
  reliability histograms across four medical segmentation datasets.
- Relevance: calibration should be evaluated per image/class, not assumed from
  accuracy.
- Limitation: better calibration can trade against Dice and need not localize all
  errors, so SCTR must compare gate utility directly.

