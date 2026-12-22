### Overview

This repository contains the results of a preliminary test we run to evaluate an experimental modification to the gradients of linear layers before including it in our [GeoND neural network library](https://github.com/GeoND-tech/GeoND-examples).

|   Model           | Validation BLEU | Test BLEU |
| ----------------- |  -------- | -------- | 
| ```Transformer```, [original](https://github.com/Euswbnix/Machine_translation)       | 30.52 | 35.31 |
| ```Transformer```, baseline        | 30.81 | 35.19 |
| ```Transformer```, gradmod-best      | **30.87** | 35.17 | 
| ```Transformer```, gradmod-final      | 30.84 | **35.68** | 

# Applying a modification to the weight gradients to improve the performance of the original Transformer model on WMT-ENFR with PyTorch

We are experimenting with a small modification to the gradients of linear layers, in order to evaluate if they can achieve better performance in various neural network performance metrics. In this repository, we present the results of applying the modification to the original Transformer model trained for the English to French translation task of the WMT dataset.

**At this moment, the modification is part of our internal build and you are therefore unable to replicate the results.**

## Models

A list of the models along with a brief description follows.

### original

This is the model available in the original repository ([https://github.com/Euswbnix/Machine_translation](https://github.com/Euswbnix/Machine_translation)), we are including the reported performance here for completion purposes. It achieves a Validation BLEU of 30.52 and a Test BLEU of 35.31.

### baseline

This is the model that we trained using the same code, with the exception that we changed the batch size from 24576 to 4096 and the accumulate steps parameter from 4 to 24 for technical reasons (these setting were also used for the model with the modified gradients). This can explain the discrepancy between the results, as our baseline achieves a Validation BLEU of 30.81 (higher) and a Test BLEU of 35.19 (lower). 

### gradmod

This is the model that was trained using the modification to the gradients. We are reporting 2 models, gradmod-best and gradmod-final. The model gradmod-best has the best Validation BLEU of 30.87, however, this happened on step 570108 of 600000, before the model could benefit from the lowest learning rate values. As a result, while it has the best Validation BLEU of 30.87, it performs slightly worse than our baseline in the Test BLEU metric, where it scores 35.17. The model gradmod-final is the model at the end of the training, it achieves the second best Validation BLEU of 30.84 and the best Test BLEU of 35.68. Note that this is higher even than the original. Our baseline also achieved its best performance on the final model, we therefore consider the early peak of gradmod-best an outlier.

You may notice the following code snippet:
```
class LinearCompatibilityWrapper(torch.nn.Linear):
  def __init__(self, in_features, out_features, bias = True, device = None, dtype = None, alpha = 5., beta = 0.1, gamma = 1.0):
    super(LinearCompatibilityWrapper, self).__init__(in_features, out_features, bias = bias, device = device, dtype = dtype)
    self.register_buffer("alpha", torch.tensor(alpha))
    self.register_buffer("beta", torch.tensor(beta))
    self.register_buffer("gamma", torch.tensor(gamma))
torch.nn.Linear = LinearCompatibilityWrapper
```
this is because the modification is configured using the parameters ```alpha```, ```beta``` and ```gamma``` and the stored models include their values. This snippet makes sure that the models are loaded correctly.

# Testing the models

## Requirements
- Linux only.
- Python 3.9+, use of a virtual environment recommended.
- Install the rest of the requirements by running:
```
pip install -r requirements.txt
```
- Download the pre-trained models by running:
```
wget -i models.txt
```

## Preliminaries

### 1. Download WMT-ENFR data
```bash
# Full corpus is ~40M pairs. 10M is plenty for Base; drop the cap for a full run.
python scripts/download_wmt_enfr.py --output-dir data --max-train-samples 10000000
```
Downloads train / valid (newstest2013) / test (newstest2014).

### 2. Clean the corpus
```bash
python scripts/clean_data_enfr.py
```
Drops empty, too-short, too-long, non-Latin-script, and high-frequency
boilerplate pairs. Writes `data/train.clean.en` and `data/train.clean.fr`.

### 3. Train BPE tokenizer
```bash
python scripts/train_tokenizer.py \
    --inputs data/train.clean.en data/train.clean.fr \
    --model-prefix data/spm_enfr \
    --vocab-size 32000
```
Produces `data/spm_enfr.model` and `data/spm_enfr.vocab` (shared en-fr BPE,
32K vocab).

**Recommended**: pass `--character-coverage 1.0` (the script's default is
still 0.9995 for historical reasons). The en-fr v1.1 run uses full coverage
to keep rare accented French characters in-vocabulary.

## Pre-trained models evaluation

### baseline

```bash
python eval_bleu.py \
    --ckpt baseline.pt \
    --config configs/baseline.yaml \
    --src data/test.en --ref data/test.fr
```

### gradmod-best

```bash
python gradmod-eval_bleu.py \
    --ckpt gradmodbest.pt \
    --config configs/baseline.yaml \
    --src data/test.en --ref data/test.fr
```

### gradmod-final

```bash
python gradmod-eval_bleu.py \
    --ckpt gradmodfinal.pt \
    --config configs/baseline.yaml \
    --src data/test.en --ref data/test.fr
```

## References
- Original repository: [https://github.com/Euswbnix/Machine_translation](https://github.com/Euswbnix/Machine_translation)
- GeoND Library documentation: [https://geond.tech/geond-docs/](https://geond.tech/geond-docs/)
