# What does a random mutation split measure?
### A reproduction study of Graphinity · Harshavardhan

Graphinity predicts how a single amino acid substitution changes antibody–antigen binding free energy (ΔΔG). I studied a practical question about its evaluation. If a test mutation comes from a familiar complex, or its reverse appears in another fold, how much does its prediction tell us about an unfamiliar antibody?

I recovered the published experimental predictions’ pooled Pearson correlation of **0.870** under a random mutation split. With the same data treatment and identical antibody binding-loop sequences grouped together, the correlation fell to **0.152**. I then implemented a smaller Siamese equivariant graph neural network in PyTorch and trained it on four antibody–lysozyme complexes. A regression using one structural feature had lower mean absolute error in five of the six split-and-seed comparisons.

[Read the five-page report (PDF)](reproduction.pdf) · [Reproduce the analyses](graphinity-reproduction-study/docs/reproduction.md) · [Original Graphinity paper](https://doi.org/10.1038/s43588-025-00823-8)

## Following one measurement through the split

A hypothetical reverse mutation exchanges wild type and mutant and takes the negative of the forward ΔΔG. Both directions therefore trace back to one measurement. I matched each forward observation to its reciprocal and checked their fold assignments across 16 experimental settings, each with ten published test files.

In the headline random split, **602 of 645** forward observations had their reverse assigned to another fold. The published predictions gave a pooled correlation of 0.883 on those 602 observations and 0.544 on the other 43. All reciprocal pairs stayed together in the grouped splits. The fold assignments establish where the pairs landed. They cannot isolate how much of the performance difference arose from reverse labels, shared structures or the different composition of the folds. [Pair-level group summaries](graphinity-reproduction-study/results/reciprocal_pairs.csv)

<img src="graphinity-reproduction-study/docs/cdr-splits.png" alt="Pooled correlation by split for four combinations of reverse augmentation and assigned non-binders. The highest random-split correlations fall sharply under CDR grouping." width="480">

**Figure.** Each line follows one data treatment across four partitions. CDR denotes an antibody complementarity-determining region. NB denotes an assigned non-binder. Each point pools the forward test observations across folds. At the 100% cutoff with both treatments included, the unweighted mean of the fold correlations was 0.264, while pooling all predictions gave 0.152. [Figure data](graphinity-reproduction-study/results/experimental_metrics.csv)

## The model I trained

I represented the wild-type and mutant binding sites as paired atomic graphs. A shared two-layer equivariant encoder processes each graph, and a regression head uses the difference between their pooled representations. The cohort contains **57 distinct measured alanine substitutions**. I used the released fold assignments, a fixed-backbone approximation for the mutant, and three seeds. The random split contributed ten test folds per seed. The grouped split contributed four, each holding out an entire complex. This gave **42 fits on a Tesla V100** and one held-out prediction per observation, split and seed. [Model implementation](graphinity-reproduction-study/scripts/train.py) · [Run metadata](graphinity-reproduction-study/results/v100/run.json) · [Held-out predictions](graphinity-reproduction-study/results/v100/predictions.csv)

| Model on the same 57 test observations | Random-split MAE | Grouped-split MAE |
|---|---:|---:|
| Small Siamese GNN, seed 11 | 1.941 | 1.906 |
| Small Siamese GNN, seed 29 | 1.984 | 1.893 |
| Small Siamese GNN, seed 47 | 1.972 | 1.576 |
| Contact-count regression | 1.560 | 1.623 |
| Released Graphinity predictions | 1.386 | 1.631 |

MAE is in kcal/mol. The contact model uses the change in the number of atom contacts across the binding interface and fits its slope and intercept on the training fold set. Graphinity was trained on a larger population. Its row gives context for the held-out observations. [GPU and reference metrics](graphinity-reproduction-study/results/v100/metrics.csv) · [Contact regression metrics](graphinity-reproduction-study/results/contact_metrics.csv)

## What I learned

Seed 47 was the only run in which the small network beat the contact model on grouped MAE. Its error of 1.576 kcal/mol looked promising in isolation. The other two seeds both exceeded 1.89 kcal/mol. With only four complexes, I could report how the model behaved across the four holdouts, but I could not establish a consistent advantage for the network.

The synthetic benchmark raised a different issue. I recovered a pooled correlation of 0.893 on 942,723 released FoldX-labeled cases. That number measures agreement with a computational scoring method. It answers a different question from predicting a measured binding change. The independent training in this project covers the four-complex experimental pilot. The publication-scale results come from reanalyzing released predictions. [Synthetic benchmark scores](graphinity-reproduction-study/results/synthetic_metrics.csv)

## Repository guide

| Location | Contents |
|---|---|
| [Report and figures](graphinity-reproduction-study/manuscript/) | Editable LaTeX and seven vector figures |
| [Analysis and training code](graphinity-reproduction-study/scripts/) | Data retrieval, fold audit, graph construction, training, baselines, plots and validation |
| [Data manifests](graphinity-reproduction-study/data/) | Pinned upstream revisions, file digests and source notice |
| [Results](graphinity-reproduction-study/results/) | Aggregate tables, baseline predictions and archived runs |
| [V100 run](graphinity-reproduction-study/results/v100/) | Per-observation predictions, pooled and fold-level metrics, configuration and execution log |

## Sources

Hummer, Schneider, Chinery and Deane. *Investigating the volume and diversity of data needed for generalizable antibody–antigen ΔΔG prediction*. Nature Computational Science 5, 635–647 (2025). I used the authors’ data release for measurements, splits and predictions. The model implementation in this repository is independent. [Paper](https://doi.org/10.1038/s43588-025-00823-8) · [Pinned Graphinity data release](https://github.com/amhummer/Graphinity/tree/281a72fde123d89bf29a50a73fc787f5d355e1b9)

Sirin, Apgar, Bennett and Keating. *AB-Bind: Antibody binding mutational database for computational affinity predictions*. Protein Science 25, 393–409 (2016). The four coordinate files use AB-Bind chain names and residue numbering. [Pinned AB-Bind data](https://github.com/sarahsirin/AB-Bind-Database/tree/f5af13df80000ad9e438a6ccf1147bd5f9d55dba)

Satorras, Hoogeboom and Welling. *E(n) Equivariant Graph Neural Networks*. ICML (2021). This work supplies the message-passing architecture used in the independent model. [Paper](https://proceedings.mlr.press/v139/satorras21a.html)
