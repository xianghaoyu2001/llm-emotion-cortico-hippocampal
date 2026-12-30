# Cortico-hippocampal alignment of emotion representations in text-only language models

Code, scenario corpus, and Source Data accompanying the manuscript:

> **Cortico-hippocampal alignment of emotion representations in text-only language models**

## Overview

This repository provides the reproducible analysis, 3D neuroimaging rendering, figure-generation, and Supplementary Information build scripts used in the paper:

- **`src/analysis/`**: Core neuroimaging and LLM representation extraction scripts (`neuro_utils.py`, `exp_v210_all8models.py`, `exp_v210_master_figs1to4.py`, `exp_v210_searchlight_fdr.py`, `exp_v210_figs234.py`).
- **`src/rendering/`**: Off-screen PyVista 3D cortical surface and Harvard-Oxford subcortical rendering scripts (`render_v210_3d_brains.py`, `render_fig4_ab_options.py`).
- **`src/figures/`**: Publication figure, Source Data, and Supplementary Information builders (`build_v210_fig1.py`, `build_v210_figs2to5.py`, `build_v210_supp_figures.py`, `build_v210_source_data.py`, `build_v210_supplementary_info.py`).
- **`data/`**:
  - `Supplementary_Data_1_2730_Emotion_Scenarios.csv` — All 2,730 situation-matched everyday passages (210 situations × 13 discrete emotions; word counts and zero-keyword flags).
  - `Source_Data.xlsx` — Per-unit Source Data and exact two-sided *P* values (`Exact_P_Values`) for all panels of Main Figures 1–5.

## Public Datasets

Both naturalistic human fMRI datasets are publicly available on OpenNeuro (no raw neuroimaging files are redistributed here):

- **Narratives** (spoken stories; Nastase et al., *Sci. Data* 2021): [OpenNeuro ds002345](https://openneuro.org/datasets/ds002345)
- **Emo-FilM** (naturalistic films; Morgenroth et al., *Sci. Data* 2025): [OpenNeuro ds004892](https://openneuro.org/datasets/ds004892)
- **Emo-FilM behavioral annotations**: [OpenNeuro ds004872](https://openneuro.org/datasets/ds004872)

## Pretrained Language Models

All eight open-weight checkpoints are publicly available on Hugging Face:

1. `meta-llama/Llama-3.1-8B` (primary commit: `d04e592bb4f6aa9cfee91e2e20afa771667e1d4b`)
2. `meta-llama/Llama-3.1-8B-Instruct`
3. `meta-llama/Llama-3.2-3B-Instruct`
4. `Qwen/Qwen2.5-3B`
5. `Qwen/Qwen2.5-3B-Instruct`
6. `Qwen/Qwen3-4B-Base`
7. `Qwen/Qwen3-4B`
8. `huihui-ai/Huihui-Qwen3-4B-abliterated`

## Environment & Path Configuration

Install dependencies with Python 3.10+:

```bash
pip install -r requirements.txt
```

Configure input/output roots via environment variables before running the pipeline:

```bash
export DATA_ROOT=/path/to/preprocessed_datasets
export MODEL_ROOT=/path/to/huggingface_models
export OUTPUT_ROOT=/path/to/outputs
export SCENARIO_JSONL=/path/to/records_210.jsonl
export RATINGS_CSV=/path/to/consensus_ratings_wide.csv
export PROJECT_ROOT=/path/to/project_workspace
export XELATEX_BIN=xelatex
```

## Reproduction Order

1. **Cross-model LLM extraction and evaluation (GPU):**
   ```bash
   python src/analysis/exp_v210_all8models.py
   ```
2. **Primary cortical, dynamic, and subcortical analyses (CPU):**
   ```bash
   python src/analysis/exp_v210_master_figs1to4.py
   python src/analysis/exp_v210_searchlight_fdr.py
   python src/analysis/exp_v210_figs234.py
   ```
3. **3D cortical and subcortical brain rendering (off-screen PyVista):**
   ```bash
   python src/rendering/render_v210_3d_brains.py
   python src/rendering/render_fig4_ab_options.py
   ```
4. **Main figures, supplementary figures, Source Data, and Supplementary Information:**
   ```bash
   python src/figures/build_v210_fig1.py
   python src/figures/build_v210_figs2to5.py
   python src/figures/build_v210_supp_figures.py
   python src/figures/build_v210_source_data.py
   python src/figures/build_v210_supplementary_info.py
   ```

## License

Code is released under the [MIT License](LICENSE). Third-party neuroimaging datasets and model weights remain subject to their respective original licenses.
