# Neural Response Prediction from Language

> Predicting voxel-level fMRI responses to natural-language stories with task-adapted BERT representations.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

This repository contains an end-to-end language encoding pipeline that maps word-level representations to whole-brain fMRI responses. It compares Bag-of-Words, Word2Vec, GloVe, vanilla BERT, and **LoRA-fine-tuned BERT**, then uses block-wise ridge regression to predict each voxel's held-out response. The project also includes SHAP and LIME analyses for examining word-level contributions to well-predicted voxels.

The selected model is a `bert-base-uncased` encoder adapted with LoRA through masked-language-model training on the story corpus. Across two held-out subjects, it outperformed every evaluated baseline and was stable under random voxel partitions. See the full [technical report](report/lab3.pdf) and the concise [experiment log](results/bert_lora_experiment_summary.md).

## Highlights

- **Best model:** LoRA-adapted BERT (`exp020`): rank 8, alpha 16, query/value targets, 5 epochs, learning rate `5e-4`, and 448-token stride.
- **Strongest test-set encoding performance:** top-5% voxel correlation (CC) of **0.2120** for Subject 2 and **0.2246** for Subject 3.
- **Meaningful improvement:** the final model improves top-5% CC by **32.2%** (Subject 2) and **34.2%** (Subject 3) over the best non-BERT baseline, Word2Vec.
- **Systematic selection:** 28 tracked LoRA experiments vary rank, scaling, learning rate, training duration, chunk stride, adapted attention modules, and random seed.
- **Interpretability:** SHAP and LIME surface word-level attributions for high-performing voxels, with the report documenting their complementary strengths and limitations.

<p align="center">
  <img src="figs/voxel_subset_stability_top5_final.png" alt="Top 5 percent voxel encoding performance is consistently highest for fine-tuned BERT across five random voxel subsets and two subjects." width="100%">
  <br>
  <em>Fine-tuned BERT remains the top performer across five random voxel subsets for both subjects.</em>
</p>

## Results

Performance is Pearson correlation coefficient (CC) between predicted and observed responses on held-out stories. Because most voxels are not expected to be language-selective, the upper tail of the voxel-wise distribution is especially informative.

| Representation | Subject 2 mean CC | Subject 2 top 5% CC | Subject 3 mean CC | Subject 3 top 5% CC |
| --- | ---: | ---: | ---: | ---: |
| Bag-of-Words | 0.0291 | 0.1180 | 0.0315 | 0.1257 |
| Word2Vec | 0.0495 | 0.1604 | 0.0521 | 0.1674 |
| GloVe | 0.0466 | 0.1555 | 0.0485 | 0.1615 |
| Pre-trained BERT | 0.0190 | 0.0606 | 0.0278 | 0.0851 |
| **LoRA-fine-tuned BERT (`exp020`)** | **0.0740** | **0.2120** | **0.0803** | **0.2246** |

The complete metrics, including median CC, top-1% CC, variance, and selected ridge penalty, are in [the comparison table](results/comparison/model_summary.csv). The final configuration's detailed results are in [`results/bert_lora_exp020/analysis/summary.json`](results/bert_lora_exp020/analysis/summary.json).

## Approach

```text
Natural-language stories
        │
        ├── Baselines: BoW / Word2Vec / GloVe / pre-trained BERT
        └── bert-base-uncased + LoRA masked-language-model adaptation
                              │
                    768-d contextual word embeddings
                              │
         timestamp alignment → Lanczos downsampling → trim 10/5 TRs
                              │
                     delayed features at lags [1, 2, 3, 4]
                              │
              block-wise ridge regression for every whole-brain voxel
                              │
          held-out voxel-wise CC + stability + SHAP/LIME interpretation
```

Each subject is modeled independently. The final feature matrix has 3,072 columns (768 BERT dimensions × 4 temporal lags). A shared ridge penalty is selected on a story-level validation split; fitting and evaluation process voxels in blocks to make whole-brain prediction tractable.

## Repository layout

```text
code/
  configs/                  # 28 LoRA experiment configs plus SHAP/LIME configs
  fine_tune_bert.py         # LoRA masked-language-model adaptation
  get_embedding_*.py        # Representation extraction for all baselines
  run_ridge_pipeline.py     # Block-wise, story-level ridge workflow
  run_shap.py, run_lime.py  # Word-level attribution workflows
  *_jobs/                   # SLURM job scripts used for the experiments
ridge_utils/                # Alignment, temporal-delay, and ridge utilities
results/                    # Adapters, metrics, summaries, and attribution artifacts
figs/                       # Figures used in this README and the report
report/                     # Source and PDF of the technical report
```

## Reproducing the pipeline

### 1. Create the environment

```bash
conda env create -f code/environment.yaml
conda activate env_214
```

Python 3.11, PyTorch, `transformers`, `peft`, `scikit-learn`, SHAP, and LIME are specified in the environment file. A CUDA-capable GPU is recommended for fine-tuning.

### 2. Obtain and configure the data

The raw story text and subject fMRI arrays are **not distributed in this repository**. The original experiment used 101 stories and whole-brain recordings from two subjects (94,251 and 95,556 voxels respectively). You will need authorized access to equivalent source data.

Before running, replace the machine-specific paths in:

- [`code/configs/config_bert_lora_exp020.yaml`](code/configs/config_bert_lora_exp020.yaml) (`data.raw_text_path` and output locations)
- [`code/run_ridge_pipeline.py`](code/run_ridge_pipeline.py) (`TEXT_FILE_PATH`, `SUBJECT2_DATA_PATH`, and `SUBJECT3_DATA_PATH`)

The text file must contain the story records expected by the embedding scripts; the ridge stage expects one `*.npy` response matrix per story in each subject directory. The included configuration and SLURM files are a concrete reference for the expected artifact layout.

### 3. Fine-tune and export the selected encoder

Run these commands from `code/` after editing the paths above:

```bash
python fine_tune_bert.py configs/config_bert_lora_exp020.yaml
python eval_mlm.py configs/config_bert_lora_exp020.yaml \
  --num_holdout_stories 5 --batch_size 2 --max_length 128 --stride 64
python get_embedding_bert_lora.py configs/config_bert_lora_exp020.yaml
```

To reproduce the sweep, iterate through [`code/configs/config_bert_lora_exp001.yaml`](code/configs/config_bert_lora_exp001.yaml) to [`code/configs/config_bert_lora_exp028.yaml`](code/configs/config_bert_lora_exp028.yaml), or submit the matching scripts in [`code/bert_lora_jobs`](code/bert_lora_jobs).

### 4. Fit the encoding model

```bash
python run_ridge_pipeline.py \
  --embedding bert_lora_exp020 \
  --subject subject2 \
  --embedding_path /path/to/bert_lora_exp020_embedding.pkl \
  --results_dir /path/to/results/bert_lora_exp020_subject2 \
  --block_size 5000 --valid_ratio 0.2 --random_state 1
```

Repeat with `--subject subject3`. The shipped [`ridge_bert_lora2_exp020.sbatch`](code/ridge_jobs/ridge_bert_lora2_exp020.sbatch) and [`ridge_bert_lora3_exp020.sbatch`](code/ridge_jobs/ridge_bert_lora3_exp020.sbatch) scripts show the production commands used on the cluster.

### 5. Run attribution analyses (optional)

SHAP and LIME configurations for the selected Subject 2 voxels and held-out stories are under [`code/configs/shap`](code/configs/shap) and [`code/configs/lime`](code/configs/lime). For example:

```bash
python run_shap.py --config configs/shap/config_shap_sub2_vol0_story0.yaml
python run_lime.py --config configs/lime/config_lime_sub2_vol0_story0.yaml
```

Generated artifacts include serialized explanations, metadata, and ranked-word CSVs in [`results/shap`](results/shap) and [`results/lime`](results/lime).

## Released artifacts

This repository includes the LoRA adapter weights and analysis outputs for all 28 tracked experiments, including the final `exp020` adapter in [`results/bert_lora_exp020/adapter`](results/bert_lora_exp020/adapter). Large ridge models and embedding files are hosted separately due to storage constraints:

- [Hugging Face artifact repository](https://huggingface.co/stat214-lab3-group7/stat214-fmri-results) (request access if needed)
- [`results/MODEL_INFO.txt`](results/MODEL_INFO.txt) for the artifact inventory

## Interpretation and limitations

The attribution results are exploratory rather than causal. SHAP yielded more semantically coherent rankings in this setting, while LIME was more scalable over long stories but often elevated frequent function words because of deletion-based perturbations. Interpretation is limited to a small number of high-performing voxels and two held-out stories. The project also uses one global ridge penalty per subject, a practical computational trade-off that may leave voxel-specific predictive performance on the table.

## References

- Jain, S. & Huth, A. G. (2018). *Incorporating Context into Language Encoding Models for fMRI.* [bioRxiv](https://doi.org/10.1101/327601).
- Devlin, J. et al. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.* [NAACL](https://aclanthology.org/N19-1423/).
- Hu, E. J. et al. (2022). *LoRA: Low-Rank Adaptation of Large Language Models.* [ICLR](https://openreview.net/forum?id=nZeVKeeFYf9).
- Lundberg, S. M. & Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions.* [NeurIPS](https://proceedings.neurips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html).
- Ribeiro, M. T. et al. (2016). *“Why Should I Trust You?”: Explaining the Predictions of Any Classifier.* [KDD](https://doi.org/10.1145/2939672.2939778).

## License

Distributed under the [MIT License](LICENSE).
