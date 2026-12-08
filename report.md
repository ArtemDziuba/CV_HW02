# Zero-shot vs trained

Oxford-IIIT Pet - 37 cat and dog breeds

### Abstract

We compare zero-shot vision-language models (VLMs) with supervised classifiers under a small-data, limited-compute setting. Frozen SigLIP B/16 reaches 94.41% test macro F1 without fitting on target labels. Conventional full fine-tuning reaches 92.80%; scratch training remains far behind after 40 epochs. Frozen-feature probes improve with more labels but do not surpass the strongest zero-shot baseline in mean accuracy. Partial fine-tuning gives the highest observed test F1 (95.35%), while the validation-selected model is ConvNeXt-Tiny (94.24% test F1). A controlled learning-rate intervention reverses severe encoder representation collapse. Training is therefore useful in some settings, but its benefit depends on the adaptation strategy and cost.

### Research question and hypotheses

How far can zero-shot models go on fine-grained breeds, what does training on target labels buy, and at what cost? Six experiments investigate complementary aspects of this question, with their recorded hypotheses stated below.

### Shared experimental protocol

| Split      | Images | Use                                                          |
|------------|--------|--------------------------------------------------------------|
| Training   | 2,944  | Supervised fitting (~80 images/breed)                        |
| Validation | 736    | Prompt, regularization, epoch, strategy and recipe selection |
| Test       | 3,669  | Evaluation of finalized configurations                       |

The official test split of timm/oxford-iiit-pet was preserved; its training split was stratified 80/20 using seed 42. All experiments share sample IDs and class ordering. Macro F1 (mean of 37 class F1 scores) is the primary selection metric; accuracy is the fraction correct. Test maxima are descriptive, not selection criteria.

VLMs use model-specific image/text similarity; trained VLMs instead use an image encoder and a new 37-way head. Neural training uses Adam, cross-entropy, batch 32, FP32, weight decay 10⁻⁴, seed 42, and LR 10⁻⁴ initially (10 epochs, or 40 for scratch). RGB, random resized crops (scale 0.8–1.0), flips and checkpoint-specific normalization are used for training; evaluation is deterministic. Exp. 06 also tests encoder LR 10⁻⁵.

Timings are compared within the relevant environment and scope. Fitting labels exclude the 736 shared validation labels used for selection. All scores below are percentages; pp denotes percentage points.

## Zero-shot recognition and prompting

### 01 - Checkpoint comparison

**Hypothesis.** Fine-grained zero-shot recognition will differ across pretrained checkpoints, with finer image patches expected to improve recognition of subtle breed characteristics.

**Method.** Five frozen VLMs span patch sizes, objectives and model families: OpenAI CLIP B/32 and B/16, LAION OpenCLIP B/32, SigLIP B/16 and MobileCLIP-S1. All use a fixed species-aware prompt (e.g., “A photo of a Bengal cat”). No weights are trained. The overall model is selected on validation F1.

| Model         | Macro F1 | Accuracy | Top-5 accuracy | Parameters (M) | Latency (ms/image) |
|---------------|----------|----------|----------------|----------------|--------------------|
| SigLIP B/16   | 94.41    | 94.44    | 99.75          | 203.16         | 7.47               |
| MobileCLIP-S1 | 92.78    | 92.80    | 99.86          | 84.97          | 6.13               |
| CLIP B/16     | 92.14    | 92.23    | 99.84          | 149.62         | 7.69               |
| OpenCLIP B/32 | 90.98    | 91.09    | 99.73          | 151.28         | 3.81               |
| CLIP B/32     | 89.21    | 89.53    | 99.81          | 151.28         | 3.67               |

Table 1. Experiment 01 fixed species-aware prompt test scores (%). Parameters include image and text encoders; latency is the repeated median amortized image latency on the RTX 5070 Laptop GPU.

**Result.** SigLIP leads at 94.44% accuracy; CLIP B/16 exceeds B/32 by 2.70 pp. All top-5 accuracies exceed 99.7%. Finer patches may help, but pretraining data, architecture and preprocessing are confounded. MobileCLIP has fewer parameters than CLIP B/32 (85M vs 151M) yet higher measured latency (6.13 vs 3.67 ms/image on the 5070), showing size is not a speed proxy.

**Conclusion.** The checkpoint hypothesis is supported; the contribution of patch size cannot be isolated from other pretraining and architecture differences.

### 02 - Prompt sensitivity

**Hypothesis.** Species-aware prompts and prompt ensembling will improve upon class names alone by providing relevant visual context, with model-dependent gains.

**Method.** Compare class names, generic photo, species-aware, descriptions and a four-template ensemble across five models (25 validation conditions; 14 unique test conditions). Image features are cached; only text prototypes change. Select by validation macro F1, accuracy, then fixed prompt order.

| Model         | Selected prompt | Macro F1 | Accuracy | Accuracy gain (pp) |
|---------------|-----------------|----------|----------|--------------------|
| SigLIP B/16   | Species-aware   | 94.41    | 94.44    | +0.00              |
| MobileCLIP-S1 | Ensemble        | 92.94    | 92.94    | +0.14              |
| CLIP B/16     | Ensemble        | 92.69    | 92.72    | +0.49              |
| OpenCLIP B/32 | Ensemble        | 91.12    | 91.22    | +0.14              |
| CLIP B/32     | Ensemble        | 89.63    | 89.86    | +0.33              |

Table 2. Experiment 02 validation-selected prompt test scores (%); accuracy gains are relative to the fixed species-aware baseline from Experiment 01.

![Species-aware prompts versus class names](report_figures/prompts.png)

Figure 1. Species context consistently improves validation accuracy over bare names. Plot reconstructed from saved summary values.

**Result and interpretation.** Descriptions lowered validation accuracy for every model; typical morphology may not be visible or may vary. Ensemble gains over a good species prompt were modest (0–0.49 pp accuracy). Only CLIP B/16’s paired exploratory 95% interval excluded zero (+0.49 pp \[0.16, 0.84\]); SigLIP retained its original prompt. Thus basic context matters more than adding detail, and validation-driven prompting uses labels for selection even without fitting weights.

**Conclusion.** Basic context supports the hypothesis, while ensemble benefits are small and model-dependent. Validation-driven prompting uses labels for selection even without fitting weights.

## Supervised training and pretraining

### 03 - Fully fine-tuned supervised benchmark

**Hypothesis.** Modern ImageNet-pretrained classifiers will outperform older architectures such as AlexNet after target-task training, while the strongest zero-shot models may remain competitive.

**Method.** Seven ImageNet-pretrained classifiers (older CNN, residual and efficient CNNs, modern ConvNeXt and hierarchical Swin transformer) were fully tuned for 10 epochs. Zero-shot configurations were rerun without caches on the same RTX 4060 Laptop for deployment comparisons. The original checkpoints and prompts were unchanged.

| Model           | Macro F1 | Accuracy | Training time (s) | Model           |
|-----------------|----------|----------|-------------------|-----------------|
| ConvNeXt-Tiny   | 92.80    | 93.00    | 387.13            | ConvNeXt-Tiny   |
| Swin-T          | 91.14    | 91.36    | 346.48            | Swin-T          |
| EfficientNet-B0 | 90.65    | 90.81    | 214.01            | EfficientNet-B0 |
| ResNet-50       | 90.01    | 90.24    | 279.03            | ResNet-50       |
| MobileNetV3-L   | 88.62    | 88.77    | 158.76            | MobileNetV3-L   |
| ResNet-34       | 87.83    | 87.98    | 207.51            | ResNet-34       |
| AlexNet         | 75.33    | 75.58    | 147.45            | AlexNet         |

Table 3. Experiment 03 held-out scores (%) after full fine-tuning. Training time is the 10-epoch training-pass total, excluding validation.

**Result.** All modern models beat AlexNet; ConvNeXt leads at 93.00% accuracy / 92.80% F1, below locally rerun zero-shot SigLIP (94.47% / 94.43%). Four pretrained models exceeded 90% validation F1 after one epoch; five of seven peaked before epoch 10. ConvNeXt offers a deployment alternative: 27.85M versus 203.16M total parameters, 30.94 versus 47.28 s for the full test pass, and 504 versus 1,025 MiB peak inference allocation. The VLM count includes the text encoder, so this is a pipeline-specific comparison.

**Conclusion.** Both parts of the hypothesis are supported. Full fine-tuning did not beat the strongest zero-shot baseline, but provided smaller deployment alternatives.

### 04 - Impact of removing pretraining

**Hypothesis.** ImageNet-pretrained models will converge faster and achieve higher classification performance under an equal training budget. Longer scratch training will narrow the gap but may not eliminate it.

**Method.** The same seven architectures were initialized randomly and trained for 40 epochs with the shared recipe. Best checkpoints within 10 and 40 epochs came from one trajectory per model. Pretrained 10-epoch references were reused. The convergence target was pretrained best validation F1 minus 1 pp.

| Model           | Scratch ≤10 | Scratch ≤40 | Pretrained ≤10 |
|-----------------|-------------|-------------|----------------|
| ConvNeXt-Tiny   | 5.72        | 12.00       | 92.80          |
| Swin-T          | 10.28       | 21.73       | 91.14          |
| EfficientNet-B0 | 11.84       | 28.75       | 90.65          |
| ResNet-50       | 15.34       | 30.54       | 90.01          |
| MobileNetV3-L   | 11.87       | 24.27       | 88.62          |
| ResNet-34       | 23.34       | 36.39       | 87.83          |
| AlexNet         | 13.54       | 25.19       | 75.33          |

Table 4. Experiment 04 test macro F1 (%) for the best validation-selected checkpoints within each epoch budget. Pretrained references are reused from Experiment 03.

![ConvNeXt-Tiny scratch versus pretrained loss curves](report_figures/convnext_loss.png)

Figure 2. Saved ConvNeXt loss panels: scratch fitting remains weak, unlike rapid pretrained adaptation.

**Result.** Extending scratch training improves every model (+6–17 pp test F1), but gaps of 50–81 pp persist; no model reaches its target. Even one pretrained epoch exceeds its scratch counterpart’s 40-epoch validation maximum. ResNet-34 rises from sixth to first (36.39% F1), while ConvNeXt falls from first to last (12.00%). AlexNet/ResNets show generalization gaps; ConvNeXt shows poor training fit. Pretraining matters under this recipe, not necessarily under optimized scratch training or larger datasets.

### 05 - Label efficiency

**Hypothesis.** Zero-shot should dominate with very few labelled examples. Frozen probes should improve with more fitting labels; at least one full-data probe was expected to outperform the strongest zero-shot baseline.

**Method.** ResNet-34, EfficientNet-B0 and SigLIP supply cached L2-normalized image features. Nested class-balanced subsets use 1, 2, 5, 10, 20, 40 or all images per breed, with seeds 42, 43 and 44; the same subsets are used across encoders. CPU multinomial logistic regression (LBFGS, up to 1,000 iterations) tests C = 0.1, 1, 10, 100 on validation. This gives 252 candidate fits and 63 selected test evaluations. No encoder weights change.

![Label efficiency learning curves](report_figures/labels.png)

Figure 3. Mean test accuracy ± population SD across subset seeds. All-data inputs are identical across seeds, so zero SD is not independent replication.

| All-data encoder | Test F1 | Test acc. | Δ acc. vs SigLIP ZS | 95% paired interval (pp) |
|------------------|---------|-----------|---------------------|--------------------------|
| ResNet-34        | 91.47   | 91.61     | −2.83               | \[−3.79, −1.88\]         |
| EfficientNet-B0  | 92.58   | 92.70     | −1.74               | \[−2.67, −0.87\]         |
| SigLIP B/16      | 94.05   | 94.11     | −0.33               | \[−1.06, +0.38\]         |

Table 3. Full-data probes; accuracy differences from original zero-shot SigLIP (94.44%). Intervals are pointwise paired bootstrap estimates.

**Results.** EfficientNet leads one-shot accuracy (72.08% vs SigLIP 63.47%), whereas SigLIP leads at larger budgets. Against CLIP B/32, EfficientNet/SigLIP first exceed mean accuracy at 10 images/breed, ResNet at 20. None crosses the strongest zero-shot reference in mean accuracy. SigLIP’s full-data interval includes zero: neither superiority nor equivalence is established. From 40/breed to all labels, gains shrink to 0.83–1.02 pp.

**Cost.** Training-feature extraction takes 8.51/9.96/21.06 s for ResNet/EfficientNet/SigLIP on the 5070; selected all-data CPU head fits average 0.84/1.52/1.86 s. Encoding is separate from cached scoring. Even one-shot fitting uses 37 training labels plus 736 shared validation labels.

**Conclusion.** The hypothesis is partially supported: more labels improve probes, but none surpasses the strongest zero-shot baseline in mean accuracy. This experiment tests frozen features, not encoder adaptation.

### 06 - Frozen feature extraction vs fine-tuning

**Hypothesis.** Training only a classification head will provide a substantial portion of the benefits of supervised learning. Partial or full fine-tuning may further improve classification performance, but at a higher computational cost.

**Method.** Twelve architectures × linear probe (LP), partial tuning (P; named final blocks + head) and full image-model tuning (F). Frozen modules stay in evaluation mode. Recipe A uses head/encoder LR 10⁻⁴; B keeps head LR 10⁻⁴ and lowers encoder LR to 10⁻⁵. Six architectures repeat all strategies in B: 54 conditions total, 47 newly trained and seven reused Exp. 03 runs. Each recipe/strategy is retained by validation F1, not test F1.

| Model           | LP    | P      | F      | Validation choice |
|-----------------|-------|--------|--------|-------------------|
| AlexNet         | 78.41 | 75.54  | 75.33  | LP                |
| ResNet-34       | 88.09 | 91.43  | 87.83  | P                 |
| ResNet-50       | 90.03 | 91.71  | 90.01  | P                 |
| EfficientNet-B0 | 91.35 | 92.50  | 90.65  | P                 |
| MobileNetV3-L   | 90.71 | 88.85  | 88.62  | P                 |
| ConvNeXt-Tiny   | 91.82 | 94.24  | 92.80  | P                 |
| Swin-T          | 90.84 | 93.34  | 93.31† | P                 |
| CLIP B/32       | 77.94 | 90.18  | 88.97† | P                 |
| CLIP B/16       | 86.11 | 94.35† | 93.56† | P                 |
| OpenCLIP B/32   | 86.33 | 91.27† | 89.26† | P                 |
| SigLIP B/16     | 93.05 | 95.35† | 93.97† | P                 |
| MobileCLIP-S1   | 76.62 | 90.14  | 86.63† | P                 |

Table 4. Test macro F1 (%) after validation-based recipe selection; † = B. LP is identical across recipes. P wins test F1 for 10/12 models; validation chooses it for 11/12.

**Unexpected result — encoder representation collapse.**

Original full tuning of CLIP B/16 reduced between-image feature variance by ~99.7% by update 5; predictions collapsed to one breed despite finite arithmetic. A fixed trained readout also failed. Four one-epoch diagnostics restarted from matching initial weights, data order and augmentation; only validation was used to choose candidate rates.

| Head LR | Encoder LR | Validation F1 (%) |
|---------|------------|-------------------|
| 1e-4    | 1e-4       | 0.14              |
| 1e-4    | 1e-5       | 91.22             |
| 1e-5    | 1e-4       | 0.14              |
| 1e-5    | 1e-5       | 91.23             |

Table 5. CLIP B/16 controlled diagnostic. Lowering the encoder rate, not the head rate alone, restored discrimination.

Full-tuning test F1 recovered for CLIP B/32 (9.89→88.97), CLIP B/16 (11.16→93.56) and OpenCLIP (10.12→89.26). All six full-tuning retests improved. Partial tuning generally remains stronger, but Swin-T full B (93.31) beats partial B (92.98). No universal optimal LR or freezing fraction is established.

**Cost.** Partial ConvNeXt updates 55.66% of weights, takes 189.71 s vs 387.13 s full, and gains 1.44 pp F1. Partial SigLIP B updates 15.29%, takes 294.55 s vs 597.44 s full, and gains 1.38 pp. Both cut training time ~51%.

**Conclusion.** The hypothesis is largely supported. Head-only adaptation is useful for some classifiers, while partial tuning generally offers a favorable performance-cost trade-off. Full tuning is not consistently better and its effectiveness depends on the encoder learning rate.

## Error analysis, limitations and conclusion

**Selection.** ConvNeXt-Tiny partial A has the highest Exp. 06 validation F1 (97.02%), with 94.24% test F1, 94.30% accuracy and 209 test errors. SigLIP partial B has the highest observed test F1 (95.35%, 95.42% accuracy, 168 errors; validation 96.05%). It improves upon its local zero-shot F1 by 0.92 pp, but is not the validation-selected winner; significance was not established.

![Experiment 06 confusion matrices](report_figures/confusion.png)

Figure 4. Supplied row-normalized confusion matrices: validation-selected ConvNeXt (left) and highest observed-test SigLIP (right). Dark diagonal cells indicate correct predictions.

ConvNeXt most often confuses Ragdoll → Birman (17), American Pit Bull Terrier → Staffordshire Bull Terrier (16), and the reverse terrier pair (13). Adapted SigLIP retains the pit bull → Staffordshire confusion (24). These are class-pair counts, not visually confirmed causes.

**Existing visual review.** Earlier zero-shot SigLIP and its full-data probe have separate random 50-error taxonomies. Similar breeds account for 39/50 and 31/50, respectively; remaining categories include occlusion/crop, atypical appearance, quality, ambiguous labels and unexplained errors. LLM-assisted reviews are subjective; saved pooling-attention overlays are not class-specific causal explanations. Earlier examples and overlays remain in their experiment figures.

**Outstanding requirement.** The final validation-selected ConvNeXt does not yet have a saved 50-error image review, typical error examples or GradCAM analysis. Its confusion matrix alone does not satisfy the assignment’s full best-model error-analysis requirement. Earlier SigLIP reviews cannot substitute for it.

### Limitations and compute accounting

One fixed dataset, largely one neural seed, unknown pretraining overlap, nonoptimized scratch settings and limited epochs constrain conclusions. Repeated test inspection makes test maxima exploratory. Partial tuning updates 1.30–81.35% depending on architecture; peak training memory is unavailable. Training/validation scopes total 8.225 h (Exp. 03: 0.562; 04: 2.261; 06: 5.401), excluding other evaluation/diagnostics. Reuse avoids double counting, but the expanded sweep exceeded the planned few GPU hours.

### Conclusion

Strong zero-shot recognition is already possible without fitting target labels. Training can buy a modest observed improvement or a smaller deployment model, not guaranteed gains. Under this small-data and compute-limited protocol, preserving pretrained features and validating adaptation extent and encoder LR are more useful than indiscriminately updating all parameters. These findings do not imply that training from scratch or full fine-tuning is generally inferior.

# APPENDICES

## Experiment journal and LLM use

Appendix A / One entry per experiment: recorded hypothesis → executed test → result → conclusion. Full logs, configuration details and plots remain in the accompanying repository.

| Exp. | Hypothesis → what ran                                                                                                   | Result → conclusion                                                                            |
|------|-------------------------------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------|
| 01   | Finer patches and checkpoint differences matter → five frozen VLMs, fixed prompt.                                       | 89.53–94.44% accuracy; SigLIP selected. Strong zero-shot reference; patch effect not isolated. |
| 02   | Context and ensembles help → 25 validation prompt conditions.                                                           | Species context helps all; description prompts hurt; ensemble gains small.                     |
| 03   | Modern supervised models beat AlexNet; zero-shot competitive → seven pretrained models, 10 epochs.                      | ConvNeXt 92.80% F1, below SigLIP; deployment savings possible.                                 |
| 04   | Pretraining accelerates learning; extra scratch epochs narrow gap → seven 40-epoch trajectories.                        | Every scratch model improves but none reaches target; rankings reverse.                        |
| 05   | More labels improve probes; at least one crosses strongest baseline → 3 encoders × 7 budgets × 3 seeds × 4 C values.    | No strongest-baseline crossover; diminishing returns. Hypothesis partly supported.             |
| 06   | Head-only captures useful features; adaptation may improve them → 36 original + 18 follow-up conditions, 4 diagnostics. | Partial usually leads; lowering encoder LR reverses collapse. Cost and architecture matter.    |

### Appendix B / Reproducibility and deviations

The repository README documents setup; data/splits and classes.json fix membership and labels. Shared dataset, evaluation and logging modules record configurations, seeds, hardware, epoch histories and predictions. Run Exp. 01 before 02/05; Exp. 04 and 06 reuse matching Exp. 03 references. Exp. 05 probes are not reused in 06 because protocols differ. Comparison notebooks read saved logs. Exact checkpoint revisions, module partitions, all 54 results and full timing records remain in experiment notebooks and logs. Diagnostic local logs/weights may require regeneration from 06-troubleshooting.ipynb.

Deviations: all seven supervised architectures were run instead of a representative subset; scratch budget extended to 40 epochs; local no-cache VLM comparisons and lower-rate adaptation follow-up were added. These choices improved coverage but increased compute beyond the planned limit.

### Appendix C / LLM assistance and caught mistakes

LLMs assisted with code, debugging, experimental logging, visual error review and report interpretation. A proposed evaluator key **per_class_metrics** was incorrect; it was replaced with the actual **per_class** field. A cached prompt-resume path deleted an uninitialized **prototypes** variable; initialization before the loop fixed the failure, and the failed run remained logged. Exp. 05 also required RGB conversion after a four-channel PIL image broke normalization. The diagnostic helper’s invalid two-mapping dict.update call was split into two valid updates and checked synthetically.

These corrections are recorded in the original study. The condensed report uses supplied saved results and the provided confusion figure; no models were retrained or new error reviews generated. Authors remain responsible for verifying the evidence and defending the choices.
