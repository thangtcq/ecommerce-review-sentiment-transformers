# Sentiment Analysis of E-commerce Product Reviews with Fine-tuned Transformers

Code for the MSc Data Science thesis *"Sentiment Analysis of E-commerce Product Reviews Using NLP and Deep Learning"* (Liverpool John Moores University, 2026).

**Author:** Truong Cong Quoc Thang  ·  **Supervisor:** Mr. Amit Sahoo

## Overview

The study classifies English product reviews into three classes (positive, neutral, negative) and answers three research questions:

| RQ | Question | Experiment |
|---|---|---|
| RQ1 | How accurately do fine-tuned BERT and RoBERTa classify three-class sentiment, compared with VADER and TextCNN? | Baselines vs. fine-tuned transformers |
| RQ2 | Does adding product metadata (product name and price) improve classification compared with text alone? | Input-level concatenation vs. embedding-level fusion |
| RQ3 | How does class imbalance affect performance, and can class balancing improve the minority classes? | Natural vs. balanced training data, with a size-matched control |

## Main results (test set, macro-F1, mean ± SD over 3 seeds)

| Model | Macro-F1 |
|---|---|
| VADER | 0.666 |
| TextCNN + GloVe | 0.819 |
| BERT-base | 0.854 ± 0.002 |
| RoBERTa-base (text only) | 0.859 ± 0.003 |
| RoBERTa-base + input concatenation (name + price) | **0.890 ± 0.003** |
| RoBERTa-base + embedding fusion | 0.875 ± 0.002 |
| RoBERTa-base, balanced training (27,153 rows) | 0.832 ± 0.006 |
| RoBERTa-base, natural_small control (27,153 rows) | 0.837 ± 0.001 |

## Dataset

[171K Product Review with Sentiment Dataset](https://www.kaggle.com/datasets/mansithummar67/171k-product-review-with-sentiment-dataset) (Thummar, 2023, Kaggle), licensed under **CC0: Public Domain**. A copy of the raw files is included in `data/` so that the notebooks run without downloading anything:

```
data/
├── sentiment.csv     # main file (renamed from the Kaggle download)
├── Equal.csv         # examined in notebook 01, not used for training
└── RATIO.csv         # examined in notebook 01, not used for training
```

The processed files (`data/processed/`, including the train / validation / test split) are not included. They are recreated by running notebooks 01 and 02.

After the data-quality audit (duplicates, label casing, broken characters), 144,466 unique reviews remain. They are split once into train / validation / test (70 / 15 / 15, stratified, seed 42).

## Repository structure

| Notebook | Purpose | Environment |
|---|---|---|
| `notebooks/eda/01-eda-and-data-cleaning.ipynb` | Data audit, cleaning, EDA figures | Local CPU |
| `notebooks/eda/ch4_extra_eda.py` | Additional EDA figures and statistics for Chapter 4 | Local CPU |
| `notebooks/baselines/02-split-and-baselines.ipynb` | Model input, stratified split, VADER baseline | Local CPU |
| `notebooks/baselines/03-textcnn-baseline.ipynb` | TextCNN baseline with GloVe 100d | Local CPU |
| `notebooks/finetune/04-finetune-bert.ipynb` | Fine-tuning BERT-base and RoBERTa-base (RQ1) | Kaggle, T4 GPU |
| `notebooks/metadata/05-metadata-fusion.ipynb` | Metadata fusion: concatenation and embedding fusion (RQ2) | Kaggle, T4 GPU |
| `notebooks/imbalance/06-class-imbalance.ipynb` | Balanced and natural_small training sets (RQ3) | Kaggle, T4 GPU |
| `notebooks/evaluation/07-significance-tests.ipynb` | Welch's t-test and McNemar's test on saved predictions | Local CPU |

## How to run

1. Install the main libraries: `pandas`, `numpy`, `scikit-learn`, `scipy`, `statsmodels`, `gensim`, `vaderSentiment`, `torch`, `transformers`, `matplotlib`, `seaborn`.
2. Run notebooks **01 → 03** locally. Notebook 02 writes the fixed split to `data/processed/splits/`.
3. Upload `train.csv`, `val.csv` and `test.csv` as a Kaggle dataset and run notebooks **04 → 06** on a Kaggle GPU. Each notebook finds the split under `/kaggle/input` automatically. Change only the config cell for each run:
   - `04`: `MODEL_NAME` (`bert-base-uncased` or `roberta-base`) and `SEED` (42, 43, 44)
   - `05`: `STRATEGY` (`input_concat` or `embed_fusion`) and `SEED`
   - `06`: `TRAIN_SET` (`balanced` or `natural_small`) and `SEED`
4. Copy the saved `test_predictions_*.csv` files to `data/processed/results/` and run notebook **07**.

Transformer settings (all runs): AdamW, learning rate 2e-5 with 10% warm-up, batch size 16, max length 128 tokens, up to 5 epochs with early stopping on validation macro-F1 (patience 2), mixed precision.

## Citation

Truong, C.Q.T. (2026) *Sentiment Analysis of E-commerce Product Reviews Using NLP and Deep Learning*. MSc thesis, Liverpool John Moores University.
