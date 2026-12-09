# Agentic Evaluation of Multi-Region Cardiac CT Segmentation: Uncertainty-Aware Performance Characterization and Outlier Discovery

**Authors:** Khashayar Namdar; Saeidehsadat Mirjalili; Akram Mikaeilpour; Keith R. Brunt; Jacques Kpodonu; Leo Anthony Celi.

Accepted at **CVIS 2026 — 12th Annual Conference on Vision and Intelligent Systems**, **9–10 December 2026**.

This repository contains the available cardiac CT segmentation code, dataset, experiment splits, predictions, and evaluation results supporting the paper.

## Repository contents

| Path | Contents |
| --- | --- |
| `code/` | 12 numbered Python and Bash scripts for data inspection, split generation, nnU-Net preparation, training, inference, evaluation, and majority-vote aggregation |
| `data/` | 27 CT volumes and their 27 segmentation labels, in NIfTI format |
| `nnunet_experiments/` | Five experiment directories with training/test images and labels, dataset descriptions, predictions, and evaluation metadata |
| `results/` | Exploratory analysis, split assignments, per-patient Dice scores, performance figure, and summary notes |
| `requirements.txt` | Direct dependencies used by the supplied scripts |

Imaging files (`*.nii` and `*.nii.gz`) are tracked with **Git Large File Storage (Git LFS)**. The supplied data and experiment files occupy approximately 12 GB before Git LFS deduplication.

## Download

Install Git and [Git LFS](https://git-lfs.com/), then run:

```bash
git lfs install
git clone https://github.com/knamdar/Cardiac_CT_Segmentation.git
cd Cardiac_CT_Segmentation
git lfs pull
```

Use a Git LFS checkout to obtain the actual imaging files rather than relying on the GitHub source ZIP.

## Segmentation workflow

Install the dependencies in a Python environment appropriate for nnU-Net v2 and your PyTorch/CUDA setup:

```bash
python -m pip install -r requirements.txt
```

The original environment was not pinned. Model training requires suitable compute resources and nnU-Net configuration. The supplied scripts preserve the original analysis code; several contain absolute paths under `/home/ernest/`. Update those paths for your machine before running steps 6 and 9–12, and set the standard nnU-Net environment variables `nnUNet_raw`, `nnUNet_preprocessed`, and `nnUNet_results`.

Run scripts from `code/` so their relative paths resolve correctly:

```bash
cd code
python 1-EDA.py
python 2-generate_split_plan.py
python 3-experiment_data_creation.py
python 4-file_copy_script.py
python 5-make_json_files.py
bash 6-make_sym_links.sh
bash 7-plan_and_preprocess.sh
bash 8-train.sh
bash 9-inference.sh
bash 10-evaluate.sh
python 11-aggregate_results.py
```

Existing experiment inputs and results are included, so regenerating them is optional. The five experiments use dataset IDs 501–505 and the `3d_fullres` configuration. `8-train.sh` uses nnU-Net's `all` training option within each predefined experiment. The held-out test sizes are 7, 5, 5, 5, and 5 cases, with each of the 27 cases tested once.

`12-production.py` performs majority voting across five model predictions and optional Dice evaluation. Configure its input, output, prediction, and ground-truth directories separately. Its prediction-generation block is commented out, so model predictions must already exist. Trained model checkpoints are not present in the supplied project files.

### Segmentation labels

| Value | Region |
| --- | --- |
| 0 | Background |
| 1 | Aortic valve (AV) |
| 2 | Mitral valve (MV) |
| 3 | Aorta (AO) |
| 4 | Left atrium (LA) |
| 5 | Left ventricle (LV) |
| 6 | Myocardium |
| 7 | Excised myocardium |

### Saved performance

The supplied results report an overall mean Dice score of **0.841**, averaged across available patient/region scores. See `results/CardioCT_results_per_patient.csv` for individual values.

![Mean Dice score per cardiac region](results/Performance.png)

## Dataset source

The dataset used in this work comes from Zheng et al., *Automatic Segmentation of Aortic and Mitral Valves for Heart Surgical Planning of Hypertrophic Obstructive Cardiomyopathy*. Please cite the original dataset work:

```bibtex
@InProceedings{pmlr-v222-zheng24a,
  title = {Automatic Segmentation of Aortic and Mitral Valves for Heart Surgical Planning of Hypertrophic Obstructive Cardiomyopathy},
  author = {Zheng, Limin and Chen, Hongyu and Qing, Lu and Zhuang, Jian and Meng, Bo and Xu, Xiaowei},
  booktitle = {Proceedings of the 15th Asian Conference on Machine Learning},
  pages = {1715--1730},
  year = {2024},
  editor = {Yanıkoğlu, Berrin and Buntine, Wray},
  volume = {222},
  series = {Proceedings of Machine Learning Research},
  month = {11--14 Nov},
  publisher = {PMLR},
  url = {https://proceedings.mlr.press/v222/zheng24a.html}
}
```

Dataset ownership and applicable usage terms remain with the original providers. This repository does not grant an additional license for third-party data.

## Agentic layer and prior work

We used our previous work, **From Metrics to Insight: Agent-Based Comprehensive Evaluation of Medical Image Segmentation**, for the agentic layer of this study:

```bibtex
@InProceedings{DatDar_From_MICCAISAT2026,
  author = {Dathiya, Darshan and Brunt, Keith and Namdar, Khashayar},
  title = {{From Metrics to Insight: Agent-Based Comprehensive Evaluation of Medical Image Segmentation}},
  booktitle = {Medical Image Computing and Computer Assisted Intervention -- MICCAI 2026 Workshops and Challenges},
  year = {2026},
  publisher = {Springer Nature Switzerland},
  volume = {LNCS 17263},
  month = {pending},
  page = {pending}
}
```

The supplied project directory contains the segmentation pipeline and its results; a separate agentic-layer implementation is not included in this snapshot. Pending bibliographic fields above are retained as provided.
