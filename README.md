# ReproBench: Reproducible ML Experimentation & Evaluation Harness

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/TanmayCK-Fcrit/reprobench-ml-harness/blob/main/demo_report.ipynb)

A lightweight, config-driven machine learning benchmarking pipeline designed for academic research workflows. It enforces fixed-seed reproducibility, prevents data leakage via Scikit-Learn pipelines, logs experiments with **MLflow**, and auto-generates publication-ready figures and LaTeX tables.

## Quickstart (Local)

```bash
git clone [https://github.com/TanmayCK-Fcrit/reprobench-ml-harness.git](https://github.com/TanmayCK-Fcrit/reprobench-ml-harness.git)
cd reprobench-ml-harness
pip install -r requirements.txt
python src/run_experiment.py --config configs/experiment_config.json