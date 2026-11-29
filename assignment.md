# Computer Vision · Master course · Module 2 (discriminative models)

## 1 Setup

Writing a training pipeline is no longer the hard part: an LLM writes one in a minute. This assignment is about what an LLM cannot do for you: decide what is worth testing on your data, predict what will happen, run the experiment, and explain what you see, in particular when it is not what you expected.

The hands-on notebook (EuroSAT) is your starting point. Reuse its code freely

## 2 What to do

### 2.1 Your research track

Each group works on one track, assigned together with the dataset (Section 3). A track gives a research question; the study is yours to design. Choose the experiments that answer the question best on your data within the compute budget, and justify the choice. 

The study needs real substance: at least five experiments, each testing a hypothesis you wrote down before running it (what you expect and why). Together they should look at the question from several angles and find something worth reporting: a clear effect, a surprise, a limit. Five runs of the same setup with one number changed count as one experiment.

Choose your models yourselves and say why. Use other models than in the hands-on (not its small CNN, ResNet-18 or DINOv2 ViT-S/14).

### 2.2 Error analysis

On your best model:

- a confusion matrix and a few typical errors, shown as images;
- an error taxonomy: group the errors into kinds (ambiguous label, look-alike classes, image quality, …) and count   them on a sample of at least 50 errors;
- a visual explanation (GradCAM for CNNs, attention maps for ViTs) for a few correct and wrong predictions;
- one result you did not expect, and your explanation of it;
- limitations: what your experiments do not show.

## 3 Research tracks

### 3.4 (d) Zero-shot vs trained: do you still need to train?

**Question:** how far does a zero-shot vision-language model (e.g. CLIP) get on your data, what does training on your labels buy you, and at what cost?

## 4 Rules
- Compute budget: everything must run within a few GPU hours per group. You cannot run everything: choose, and justify the choice in the report.
- Logging: log every run, with any tool you like (TensorBoard, Weights & Biases, a dashboard made with an LLM). A dump of training curves without explanation is not a result: show the plots that make your point, and say what each one shows.
- Experiment journal: one entry per experiment: hypothesis → what you ran → result → conclusion. Negative results count.
- Splits: never tune on the test set. Use the validation split (or make one from the training set) for every choice.
- LLMs are allowed, with a short appendix to the report: what you used them for, and at least one wrong suggestion or bug from an LLM that you caught, and how.

## 5 Groups and datasets

|Group|Dataset|Domain|Classes|Images|Size|Track|
| --- | --- | --- | --- | --- | --- | --- |
|6|Oxford-IIIT Pet|cat and dog breeds|37|7,349|1.6 GB|(d) zero-shot vs trained|

Sources: MedMNIST v2 (Yang et al., 2023) for BloodMNIST, PathMNIST and DermaMNIST (pip install medmnist); the others from the Hugging Face Hub: jxie/stl10, flwrlabs/pacs, tanganke/gtsrb, timm/oxford-iiit-pet, tanganke/dtd. STL-10 has 5,000 labelled training images, 8,000 test images and 100,000 unlabelled images; in jxie/stl10 the label names are the original class numbers sorted as text (label 1 is truck, not bird), and the label column of the unlabelled split is a placeholder. PACS comes as one split with a domain column: make your own splits and keep them fixed.

## 6 Deliverables
By 8 December, one submission per group:

1. Code: a repository or a zip with notebooks/scripts that reproduce the numbers in the report, and a README.
2. Report: at most 6 pages plus appendices, PDF. Introduction with your hypotheses, method, results (tables and plots), error analysis, limitations, and the LLM appendix. The experiment journal goes in an appendix.

## 7 Grading
- Report + code: 5 points for the group. Not awarded to a member whose oral score is below 8/20.
- Oral defense: 20 points, individual. About 15 minutes per group: 5 minutes of presentation, then questions to each member on any part of the project, whoever did it. Expect questions such as: explain this line and what breaks without it; predict what happens with half the labels; why do these two curves cross; which of your results could be noise; what would happen on your data if you changed one choice you did not test?
- The report is required to take the oral: no report, no defense.