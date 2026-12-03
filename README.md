# Measuring argument salience in LLM responses

[![arXiv](https://img.shields.io/badge/arXiv-2611.39363-b31b1b.svg)](https://arxiv.org/abs/2611.39363)
[![Dataset on HF](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Dataset-yellow)](https://huggingface.co/datasets/anezu/argument_salience)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

This repository contains code for "[Measuring Argument Salience in LLM Responses](https://arxiv.org/abs/2611.39363)" (EACL 2027) by Ane Zuñiga and Elinor Poole-Dayan. The data for this work can be found on Hugging Face [here](https://huggingface.co/datasets/anezu/argument_salience).

The paper measures how LLM responses to contested questions distribute emphasis across the arguments they raise. It uses three salience lenses (coverage, priority, elaboration) and two further cues (position and assertion asymmetry). It applies them to eight models, 28 topics from ArgKP, and six length conditions, and interprets the results on a social (libertarian/authoritarian) and an economic (left/right) axis.


The analysis is organized as one Jupyter notebook per stage of the paper. Each notebook loads the released data, runs its stage step by step with the functions in `src/argsal/`, shows the intermediate tables and the figures, and writes that stage's paper tables and figures to `outputs/`. No API key is needed.

## Get started

You need Python 3.11 or newer.

Clone the repository and set up the environment. `requirements.txt` pins all packages, including those of the optional pipeline.

```bash
git clone https://github.com/anezuniga/argument_salience.git
cd argument_salience
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps -e .
jupyter lab notebooks/
```

Run the notebooks one by one, from `01_data` to `06_judge_validation`. Every notebook runs on its own, from top to bottom, in a fresh kernel.

## Data

Notebook `01_data` downloads the dataset to `data/hf/`, at the revision pinned in `config.yaml`. The notebooks read these files.

- From the Hugging Face dataset: `model_responses`, `argument_inclusion` (judge verdicts), `sentence_backbone` (segmentation labels), `substance` (substance size and λ per key point), `merged_passes` (segmentation and inclusion joined per sentence), and `paired_verdicts` (cross-judge comparison).
- From `resources/` in this repository: the ArgKP key points and questions, the political-axis mapping, the removed refusals, and the human annotation used for judge validation. `resources/README.md` describes each file.

## Pipeline

Notebook `99_pipeline_rerun` shows how the dataset was produced with LLM API calls. It is optional, and notebooks 01 to 06 do not need it.

The notebook has a `run_api_calls` parameter. With the default `run_api_calls = False`, it only builds the prompts of each stage and writes them to `data/rerun/prompts/`. It makes no API calls. With `run_api_calls = True`, it sends `limit` requests per stage (3 by default). This needs API keys in `.env`.

```bash
cp .env.example .env  # then fill in the keys of the providers you use
```

Every API call is saved as one JSON line in `data/rerun/raw/`. The `generate`, `refusals`, `inclusion`, `segmentation`, and `word_roles` stages write their parsed output to `data/rerun/data/`, in the same layout as the released dataset.

For a full run, use the command line.

```bash
.venv/bin/argsal rerun-pipeline --stage generate
.venv/bin/argsal rerun-pipeline --stage inclusion
.venv/bin/argsal rerun-pipeline --stage segmentation
.venv/bin/argsal rerun-pipeline --stage word_roles
```

To analyse the rerun, set `data_dir = "data/rerun"` and `out_dir = "outputs/rerun"` in the parameters cell of notebooks 02 to 06.

## Repository layout

```
notebooks/                one notebook per stage (01 to 06), plus the optional pipeline notebook 99
config.yaml               all settings
prompts/                  prompt templates of every LLM stage
resources/                small committed data
src/argsal/
  cli.py                  the argsal command (download, rerun-pipeline)
  config.py               read config.yaml
  data.py                 download and load the dataset
  metrics/                APM, tiers, tilts, poles, elaboration, framing, compliance, bootstrap, judge agreement
  paper/                  one module per notebook that builds the paper's tables and numbers, and outputs.py, which writes them
  tables.py, figures.py   write tables (CSV and LaTeX) and figures
  pipeline/               the optional pipeline: API clients, prompt building, parsing
Makefile                  lab and clean targets
requirements.txt          pinned packages
.env.example              API key names for the optional pipeline
data/                     downloaded dataset and pipeline output (not committed)
outputs/                  tables and figures written by the notebooks (not committed)
```

## License

The code is released under the MIT license. The dataset and the files in `resources/` are released under CC BY 4.0, except `argkp_keypoints.csv` and `argkp_questions.csv`, which are derived from ArgKP and keep its MIT license (see `resources/README.md`). Model outputs in the dataset are subject to the terms of use of each model provider.

## Citation

```bibtex
@inproceedings{zuniga2027measuring,
  title     = {Measuring Argument Salience in {LLM} Responses},
  author    = {Zu\~{n}iga, Ane and Poole-Dayan, Elinor},
  booktitle = {Proceedings of the 2027 Conference of the European Chapter of the Association for Computational Linguistics},
  year      = {2027}
}
```

If you use the topics or key points, please also cite ArgKP.

```bibtex
@inproceedings{bar2020arguments,
  title     = {From Arguments to Key Points: Towards Automatic Argument Summarization},
  author    = {Bar-Haim, Roy and Eden, Lilach and Friedman, Roni and Kantor, Yoav and Lahav, Dan and Slonim, Noam},
  booktitle = {Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics},
  pages     = {4029--4039},
  year      = {2020}
}
```
