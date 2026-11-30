# Reproducing the study

Run the commands from the repository root. The report, tables and V100 predictions are included and can be read offline. The commands below restore the upstream data for recomputation. The experimental checks and score calculations run without an accelerator.

## Set up Python

The following environment targets Linux x86-64 with Python 3.11 and curl. For GPU training, allocate a CUDA device with a driver compatible with CUDA 11.8. On clusters that provide Conda, the environment can be created without system administrator access.

~~~bash
conda create -y -n graphinity-study python=3.11 pip
conda activate graphinity-study
python -m pip install -r requirements.txt
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu118
~~~

A Python 3.11 virtual environment with pip also works. For a CPU-only Linux environment, use the PyTorch CPU wheel index in the last command. The archived V100 metadata records PyTorch 2.5.1+cu118 and CUDA 11.8. [PyTorch installation matrix](https://docs.pytorch.org/get-started/previous-versions/)

## Check the experimental results

~~~bash
python scripts/fetch_release.py
python scripts/audit.py
python scripts/verify_v100.py
python scripts/verify.py
~~~

The first command checks 178 experimental release files and four coordinate files against Git blob digests. The audit rebuilds the experimental metrics, per-fold scores and reciprocal-pair summaries. The V100 check matches the archived predictions to released measurements and fold assignments, then independently recalculates the metric tables in a temporary directory. The final command checks rigid-motion invariance, graph batching, saved reference scores and coverage of the earlier pilot run.

## Train the four-complex pilot

~~~bash
bash run_gpu.sh results/gpu-repeat
~~~

The wrapper checks for CUDA, verifies the data, trains seeds 11, 29 and 47, and scores the held-out predictions. Use a new output directory for each repeat. The archived results are in `results/v100/`. Each seed produces 57 predictions on each of two partitions. Fold-level and pooled metrics use the same test rows for the GNN, training-median control and released reference predictions. Hardware and numerical differences can change a validation-selected epoch.

The four PDB identifiers are 1DQJ, 1MLC, 1VFB and 3HFM. Each fit uses the next nonempty fold in cyclic order for validation. Some validation folds contain as few as two measurements. The completed pilot uses element types and a fixed-backbone side-chain truncation to alanine. It does not establish parity with the paper's full structure preparation or training set.

## Rebuild the synthetic analysis, controls and figures

~~~bash
python scripts/fetch_sources.py
python scripts/synthetic.py
python scripts/contact_control.py
python scripts/graph_example.py
python scripts/figures.py
~~~

The publisher's three compressed source-data tables occupy about 253 MiB after retrieval. The fetcher extracts them from the Europe PMC supplementary bundle and checks SHA-256 digests. These files are needed only to recalculate the synthetic analysis. The plots can be regenerated from the included derived summaries after fetching the experimental data. The contact regression uses the recorded split assignments and fits its coefficients separately on the training observations of each fold. [Publisher data via Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12374841/supplementaryFiles)

## Build the paper

Use Tectonic with its standard TeX bundle. The first build can require network access. The repository includes the seven finished figure PDFs and the unmodified IEEEtran 1.8b class with its original LPPL notice. [Complete IEEEtran distribution](https://ctan.org/pkg/ieeetran)

~~~bash
(cd manuscript && tectonic --outdir ../output/pdf reproduction.tex)
~~~

The report describes the archived run. A separate training repeat writes its own scores. Rebuilding LaTeX typesets the supplied text, tables and figures.

## Reading the output

| File | Interpretation |
|---|---|
| [Experimental metrics](../results/experimental_metrics.csv) | One row per split and data treatment. The pooled Pearson correlation and mean fold correlation answer different aggregation questions. |
| [Reciprocal-pair audit](../results/reciprocal_pairs.csv) | Forward observations grouped by whether their reverse belongs to another fold. |
| [Synthetic metrics](../results/synthetic_metrics.csv) | Results on released FoldX scores, including sample-size, diversity and noise experiments. |
| [V100 predictions](../results/v100/predictions.csv) | One row per observation, partition and seed, including the model prediction, signed reference, test and validation fold IDs, and selected epoch. |
| [V100 fold metrics](../results/v100/fold_metrics.csv) | One row per evaluated model, test fold and applicable seed. A constant prediction or reference makes correlation undefined. |
| [Contact-control predictions](../results/contact_predictions.csv) | Held-out predictions, contact losses and fitted regression coefficients. |

The upstream Graphinity notice is included in [data/Graphinity-LICENSE](../data/Graphinity-LICENSE). Measurements, released predictions and structure files retain their upstream attribution.
