# PUMA SCTR Literature Survey

Last refreshed: 2026-07-17. Sources below are primary papers, official challenge
pages, or official repositories. Local adaptations are not exact reproductions.

| Work | Existing contribution | Limitation relative to SCTR | Novelty implication |
|---|---|---|---|
| [PUMA dataset and benchmarks (GigaScience 2025)](https://doi.org/10.1093/gigascience/giaf011) | Melanoma nuclei/tissue dataset, five-fold and independent-test baselines; tissue-location post-processing for nuclei | Does not establish OOF learned selective residual risk-coverage | Tissue context and foundation features are prior art |
| [PUMA Auto-Context (2025)](https://arxiv.org/abs/2503.23958) | Multi-stage tissue→nuclei and nuclei→tissue context; winning Track-2 system | Context/post-processing is not framed as calibrated abstaining residuals; no local evidence here for OOF no-harm gates | Generic bidirectionality cannot be claimed novel |
| [CellViT++ + nnU-Net PUMA (2025)](https://arxiv.org/abs/2503.12269) | Deployable CellViT++ nuclei plus nnU-Net tissue; reported tissue Dice 0.750 | Nuclei result was comparable to baseline; no selective cross-task gate | Strong competitive component baseline, not SCTR novelty |
| [Official PUMA winner announcement](https://puma.grand-challenge.org/winner-announcement/) | Final Track-1 winner tissue micro Dice 0.7823 and averaged nuclei macro F1 0.6466; Track-2 winner tissue 0.7798 and macro 0.2707 | Hidden/final scores are not comparable to local fold-0 | Sets stretch targets only |
| [CellViT++ (2025/2026)](https://arxiv.org/abs/2501.05269) | Foundation-model cell embeddings and efficient taxonomy adaptation across datasets | Rare-event recall remains difficult; augmentation was not uniformly beneficial | Foundation embeddings are prior art and a backup feature source |
| [HoVer-NeXt (MIDL 2024)](https://openreview.net/forum?id=3vmB43oqIO) | Fast modern nuclei segmentation/classification pipeline | Does not solve PUMA selective cross-task risk control | Strong instance producer candidate for larger compute |
| [Cell Graph Transformer (2024)](https://arxiv.org/abs/2402.12946) | Sparse cell graph plus learnable node/edge interaction improves nuclei classification | Graph context is unconditional and not PUMA cross-task OOF selective residual reasoning | Graph transformer alone is not novel |
| [Structure Embedded Nucleus Classification (2023/2024)](https://arxiv.org/abs/2302.11416) | Polygon morphology, graph distribution, and background tissue texture | No calibrated abstention/no-harm contract | Morphology and tissue-texture edges are prior art |
| [HACT-Net (2021/2022)](https://arxiv.org/abs/2102.11057) | Hierarchical cell-to-tissue graphs | ROI/slide classification rather than panoptic residual correction | Hierarchical cell–tissue graph composition is prior art |
| [Uncertainty-Aware Training for Selective Segmentation (2020)](https://proceedings.mlr.press/v121/ding20a.html) | Joint segmentation/uncertainty training and risk–coverage evaluation | Not cross-task pathology co-reasoning or residual correction | Risk–coverage and selective segmentation are prior art; their OOF cross-task residual application is the gap |
| [SelectiveNet (ICML 2019)](https://proceedings.mlr.press/v97/geifman19a.html) | Learned reject option optimized at target coverage | Classification/regression framework, not PUMA panoptic co-reasoning | Learned abstention itself is prior art |
| [Average Calibration Losses (2025)](https://arxiv.org/abs/2506.03942) | Differentiable medical segmentation calibration losses; improved ACE while largely retaining Dice | Calibration improvements can trade against Dice and do not guarantee error localization | Calibration must be evaluated, not assumed |

## Gap conclusion

The defensible contribution is not any one component. It is the composition and
causal evaluation of: (1) strict OOF cross-task inputs, (2) residual corrections
that preserve a frozen base prediction, (3) a learned utility gate compared with
hard priors and entropy-only gating, and (4) risk–coverage/no-harm analysis for
rare melanoma nuclei and tissue classes. The claim is refuted if the learned gate
does not improve selective risk over entropy or if accepted residuals fail the
declared task metric gates.

