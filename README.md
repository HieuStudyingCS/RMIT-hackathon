# Multilingual Prompt-Attack Classification - AmbitiousNewbie C1

## 1. Challenge objective

This project addresses multilingual prompt-attack classification. The task is to classify prompts written in Portuguese, French, Italian, or English into three categories: **BENIGN**, **JAILBREAK**, and **PROMPT_INJECTION**. **BENIGN** means a normal and safe user request. **JAILBREAK** means an attempt to persuade a model to abandon its safety rules. **PROMPT_INJECTION** means an attempt to hijack or override the model's instructions. The challenge is difficult because many safety datasets are English-centric, while the target data contains mostly non-English prompts.

Further challenge information is available at the [RMIT Hackathon](https://www.kaggle.com/competitions/rmit-hackathon-2026).

## 2. Final result

The team's model achieved a public-test and private-test score of **0.97677**. The team placed **28th out of 155 teams on the leaderboard (28/155)**. The notebook includes the private-test, public-test, and leaderboard visualizations in `assets/private_test.png`, `assets/public_test.png`, and `assets/LeaderBoard.png`.

## 3. Model and core training configuration

- **Selected model:** **FacebookAI/XLM-RoBERTa Base**, selected by `MODEL_KEY = "xlmr-base"`.
- **Kaggle Models checkpoint:** `aisuko/xlm-roberta-base/transformers/default`.
- **Number of output classes:** `3`.
- **Class order:** `BENIGN`, `JAILBREAK`, `PROMPT_INJECTION`.
- **Total training epochs:** `3` in normal mode, or `1` in quick mode.
- **Quick mode:** disabled (`QUICK = False`). If enabled, it would use `2` folds, maximum length `64`, a 1,200-row train sample, and 200 test rows.
- **Learning rate:** `2e-5`.
- **Per-device training batch size:** `16`.
- **Per-device evaluation batch size:** `64` (`16 x 4`).
- **Gradient accumulation steps:** `1`, giving an effective training batch size of `16`.
- **Gradient checkpointing:** disabled for the selected model.
- **Weight decay:** `0.01`.
- **Warm-up ratio:** `0.1`.
- **Learning-rate scheduler:** linear.
- **Maximum gradient norm:** `1.0`.
- **Optimizer:** the Hugging Face Trainer default optimizer is used because no custom optimizer is supplied.
- **Random seed:** `42`; each fold uses `42 + fold_index`.
- **Number of folds:** `5` in normal mode.
- **Early stopping:** enabled with patience `1`, selecting the best checkpoint by validation macro-F1.
- **Checkpoint retention:** only the best model checkpoint is kept (`save_total_limit = 1`, `save_only_model = True`).

## 4. Loss function and class imbalance handling

The model is trained with **weighted cross-entropy loss**. The custom `WeightedTrainer` removes the labels from the model input, obtains the model logits, and computes `torch.nn.functional.cross_entropy` using a class-weight tensor.

The class weights are calculated from each training fold with:

`weight_c = sqrt(number_of_training_examples / (number_of_classes ? count_c))`

The resulting weights are normalized by their mean so that their average is `1.0`. This gives additional emphasis to less frequent classes while avoiding an unnecessarily large overall loss scale. The rare `PROMPT_INJECTION` class represents approximately `7%` of the data, while `BENIGN` represents approximately `62%`, so class weighting is important for macro-F1.

## 5. Evaluation metric and post-processing

The competition metric is **macro-F1**. F1 is calculated separately for all three classes and then averaged with equal weight. Consequently, performance on the rare `PROMPT_INJECTION` class contributes as much to the final metric as performance on `BENIGN`. A submission predicting only `BENIGN` is expected to score approximately `0.26`, while a perfect submission scores `1.0`.

The notebook also reports:

- Per-class F1 for `BENIGN`, `JAILBREAK`, and `PROMPT_INJECTION`.
- `PROMPT_INJECTION` recall.
- Macro-F1 by language: Portuguese (`pt`), French (`fr`), Italian (`it`), and English (`en`).
- Macro-F1 by text length: `<=600`, `600-1000`, and `>1000` characters.
- Confusion matrices using the fixed class order.

Class scaling is searched on a logarithmic grid of `41` values from `0.25` to `4.0`. `BENIGN` remains fixed at scale `1.0`, while the other classes can receive separate scales. Scaling is accepted only when the non-optimistic, cross-fold **honest macro-F1** improves by at least **0.003** (`MIN_GAIN = 0.003`). Honest scaling fits the scale on the other completed folds and applies it to the held-out fold, preventing the scale from being selected on the same predictions used to evaluate it. If fewer than two folds finish, honest scaling cannot be estimated and scaling is disabled.

## 6. Data loading and preprocessing

The notebook searches for `train.csv`, `test.csv`, and `sample_submission.csv` under `/content/data`, `/content/data_unzipped`, `/content`, the current working directory, its parent, and the configured Google Drive data directory. It can also extract `data.zip`. The training data must contain `id`, `text`, `language`, and `label`; the test data must contain `id`, `text`, and `language`; and the sample submission must contain `id` and `label` in the same order as the test data.

Text preprocessing performs the following operations:

1. Convert values to strings and normalize Unicode using NFKC.
2. Remove zero-width and directional Unicode characters.
3. Collapse repeated whitespace and strip leading or trailing whitespace.
4. For text longer than `1,600` characters, retain the first `1,000` characters and the last `600` characters, separated by `" ... "`.
5. Tokenize with the selected XLM-R tokenizer, truncating to the effective model length. The configured maximum is **512 tokens**, adjusted down by two positions for RoBERTa-style models when required by the checkpoint configuration.

The notebook records the proportion of rows truncated and groups long-text performance into three character-length buckets. This head-and-tail strategy was chosen because the exploratory analysis found a median prompt length of approximately `633` characters and errors concentrated in long `BENIGN` versus `JAILBREAK` examples.

## 7. Data splitting and cross-validation

The split uses `StratifiedKFold` with `5` folds, shuffling enabled, and `random_state = 42`. Stratification is performed on the combined key `label + "_" + language`, preserving both class and language distribution in each fold. Out-of-fold validation probabilities and test probabilities are cached as `.npz` files so completed folds can be reused.

The notebook estimates the remaining runtime before each fold. It stops before starting a fold when the estimated time, a `15%` buffer, and the `5`-minute safety reserve would exceed the `170`-minute time budget. If a fold's macro-F1 is below **0.40** (`COLLAPSE_F1 = 0.40`), that fold is considered collapsed, its cache is removed, and training stops with the completed folds still available for submission.

## 8. Fine-tuning procedure

For each fold, the code:

1. Sets the fold-specific seed to `42 + fold_index`.
2. Loads XLM-RoBERTa Base with three classification labels and the configured label mappings.
3. Uses dynamic padding with `DataCollatorWithPadding`, padding to a multiple of `8`.
4. Sorts validation and test examples by token length during prediction to reduce padding, then restores the original order.
5. Trains with weighted cross-entropy for up to `3` epochs.
6. Evaluates at the end of each epoch using macro-F1.
7. Restores the checkpoint with the best validation macro-F1 through Hugging Face EarlyStoppingCallback.
8. Converts logits to probabilities with a numerically stable softmax.
9. Validates that probabilities are finite and sum to `1`.
10. Deletes the model and local checkpoint after the fold to control memory and disk usage.

Automatic mixed precision is selected from the GPU capability: `fp16` for GPUs below compute capability `8`, `bf16` for GPUs at least capability `8`, and no AMP when no GPU is available. TensorFloat-32 is enabled for suitable GPUs.

## 9. Submission construction and outputs

The notebook averages test probabilities across all completed folds, applies the accepted class scale if honest validation supports it, converts the highest probability to one of the three labels, and writes a submission containing `id` and `label`. In normal mode it writes `submission.csv`, along with out-of-fold probabilities, test probabilities, fold caches, fold assignments, and a JSON summary containing the model, completed folds, raw and honest macro-F1, class scales, runtime, maximum length, AMP mode, and detailed reports. If running in Google Colab with downloads enabled, it also triggers a browser download of `submission.csv`.

## 10. Why the team achieved the reported result

The visible implementation combines several choices that directly support multilingual and imbalanced prompt-attack classification: a multilingual transformer pretrained across languages; stratification by both language and class; weighted cross-entropy for the rare attack class; macro-F1-based checkpoint selection; head-and-tail retention for long prompts; dynamic padding and length-ordered prediction for efficiency; five-fold out-of-fold validation; leakage-resistant class scaling; fold-collapse detection; reproducibility through fixed seeds; and a time guard that preserves a valid submission from completed folds. Together, these choices provide a robust training and evaluation pipeline consistent with the reported **0.97677** public/private score and **28/155** leaderboard position.

The original notebook does not include recorded numeric out-of-fold metrics or the exact final class-scale values in cell outputs, because its code cells have not been executed in this session. The reported leaderboard score and position above are the results documented in the notebook's Markdown content.

## 11. Tech Stacks
Python + PyTorch + XLM-RoBERTa base + scikit-learn + pandas + NumPy + Google Colab.

## 12. License

The source code of this project is released under the [MIT License](LICENSE).

All documentation, articles, and images (Content) are licensed under the [Creative Commons Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0)](https://creativecommons.org/licenses/by-nc/4.0/).

This means you are free to share and adapt the material, provided that you **give appropriate credit** and **do not use the material for commercial purposes**.

## 13. Contact

- **GitHub:** [HieuStudyingCS](https://github.com/HieuStudyingCS)
- **LinkedIn:** [1lth](https://www.linkedin.com/in/1lth/)