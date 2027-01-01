# Wine classification with PyTorch

Predict one of three grape cultivars from 13 chemical measurements. This is the Wine project from Day 16–20 of your study plan and the ML QA chat. It is a supervised multiclass classification task.

**You have enough foundation after Learn PyTorch Chapters 00–02, including Chapter 02's multiclass section.** Learn CSV loading, stratified three-way splitting, and training-only feature scaling as you build. Full-batch training is suitable for this small dataset; a CPU is sufficient.

The data and starter notebook are ready. You will implement the splitting, preprocessing, models, training, evaluation, and prediction workflow. No model has been trained and no performance result is claimed.

## Start here

1. Open this folder as a PyCharm project and select a Python interpreter, or use the terminal setup below.
2. Open `notebooks/01_wine_classification.ipynb` and select that environment's kernel.
3. Run the provided loading cell. Expect `X: (178, 13)` and `y: (178,)`.
4. Implement one notebook section at a time using the checkpoints below.

Optional local environment setup, from a terminal:

```bash
cd "$HOME/Desktop/Machine Learning/wine_classification_DL"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyter lab
```

For Colab, upload `data/wine.csv` and this notebook, then set `DATA_PATH` to the uploaded CSV. Saving in Colab does not automatically save your work back to this Mac folder.

## What is already in this folder

| Path | Purpose |
|---|---|
| `data/raw/wine.zip` | Original archive downloaded from UCI |
| `data/raw/wine.data` | Original rows: class 1–3 in the first column, followed by 13 features |
| `data/raw/wine.names` | Original dataset description and feature documentation |
| `data/wine.csv` | Same 178 samples, with a header, 13 features first, and target 0–2 last |
| `data/DATASET_INFO.json` | Source, feature order, label mapping, class counts, and file checksums |
| `notebooks/01_wine_classification.ipynb` | Loading cell and implementation checkpoints |
| `models/` | Destination for your future selected checkpoint and preprocessing metadata |
| `reports/` | Destination for your future learning curves, experiment table, and final results |

The CSV is the **entire unsplit dataset**, containing future training, validation, and test rows. It has 178 rows, 13 inputs, three classes, no missing values, and class counts 59/71/48. The labels identify three cultivars; actual grape variety names are not supplied. Chemical measurements are required at prediction time.

## Complete workflow

### 1. Define the input and output

Write a one-sentence task statement: “Given a wine sample's 13 chemical measurements, predict its cultivar class.” Inspect the feature names in `DATASET_INFO.json` and the original description in `wine.names`.

Expected shapes:

```text
All inputs X:       [178, 13]
All targets y:      [178]
Model logits:       [N, 3]
Predicted classes:  [N]
One new input:      [1, 13]
```

**Checkpoint:** explain what one row and each output score represent. This project predicts cultivar rather than a quality score or a bottle brand.

### 2. Inspect the data

Run the provided loading cell. Check missing values, feature types, class counts, and summary statistics. Notice that proline and alcohol have very different numeric scales. Preserve the documented feature order and exclude `target` from the model inputs.

**Checkpoint:** `X.shape == (178, 13)`, `y.shape == (178,)`, and unique labels are `[0, 1, 2]`.

### 3. Make fixed training, validation, and test splits

Use `train_test_split` twice with `random_state=42` and `stratify`:

- First hold out 20% for testing: 36 rows. This leaves 142 development rows.
- Then hold out 25% of those development rows for validation: 36 rows, leaving 106 training rows.
- Stratify by the labels of the array being split at each step. Save original row indices in `data/split_indices.json` so every model uses identical rows.

Training updates weights. Validation chooses the model and epoch. Testing measures the final selected model. Shuffle when splitting: the original data is grouped by class.

**Checkpoint:** sizes 106/36/36, every class represented in each partition, no overlapping indices, and all 178 rows accounted for. Do not inspect test predictions or test metrics during model selection.

### 4. Scale using training rows, then create tensors

Use `StandardScaler` from `sklearn.preprocessing`:

```text
scaler.fit(X_train)
X_train_scaled = scaler.transform(X_train)
X_val_scaled   = scaler.transform(X_val)
X_test_scaled  = scaler.transform(X_test)  # can defer until final evaluation
```

For each feature, scaling computes `(x - training_mean) / training_std`. `StandardScaler` handles constant features. Fitting it on all rows would allow held-out data to affect training. Never fit a second scaler on validation, test, or a new sample.

Convert inputs to `torch.float32`; convert class targets to `torch.long`, shaped `[N]`. Use CPU initially. Store the feature order, training mean and scale, and class mapping for later predictions.

**Checkpoint:** scaled training feature means are approximately 0 and standard deviations approximately 1 for nonconstant features; validation means need not be exactly 0.

### 5. Establish two baselines

First predict the most frequent **training** label for every validation row. Record its validation accuracy. This tells you how well a classifier can perform without using the input features.

Then train a learned linear classifier:

```python
model = nn.Linear(13, 3)
```

Set `torch.manual_seed(42)` before constructing it. Use `nn.CrossEntropyLoss()` and start with `torch.optim.SGD(model.parameters(), lr=0.1)`, with a fixed budget of 200 epochs.

The loss receives raw `[N, 3]` logits and integer `[N]` targets. For classification, use `logits.argmax(dim=1)`. Apply `softmax(dim=1)` only when you want to display probabilities.

**Checkpoint:** the forward pass has shape `[106, 3]`, the loss is finite, and weights change after an optimizer step. A good model should improve on the majority baseline, but record the measured result.

### 6. Train and validate each epoch

Reuse your Chapter 02 loop:

1. `model.train()` → forward pass on training tensors → training loss.
2. `optimizer.zero_grad()` → `loss.backward()` → `optimizer.step()`.
3. `model.eval()` and `torch.inference_mode()` → validation loss and accuracy.
4. Record epoch, training loss, validation loss, and validation accuracy.
5. Keep a copy of the best weights by **lowest validation loss**, breaking ties with the earlier epoch. Use `copy.deepcopy(model.state_dict())` or save immediately; a plain in-memory reference can change during later updates.

Plot both losses. If learning fails, check the optimizer references the current model, labels are `long`, features are scaled, and variable names refer to the current predictions. A decreasing training loss with a rising validation loss suggests overfitting.

**Checkpoint:** save the linear model's best validation result and learning curves. Leave the test set unused.

### 7. Compare one small neural network

Try the architecture specified in your plan:

```python
model = nn.Sequential(
    nn.Linear(13, 16),
    nn.ReLU(),
    nn.Linear(16, 3),
)
```

Trace the shapes `[N,13] → [N,16] → [N,16] → [N,3]`. Reset the seed before construction and create a fresh optimizer. Reuse the same split, scaler, loss, learning rate, and 200-epoch budget so this first comparison changes the architecture alone.

Allow at most one additional configuration, changing just learning rate or hidden width. Record each trial, including unsuccessful ones. Select a checkpoint by validation loss; when results are effectively tied, favor the simpler model. A hidden layer may not improve this small dataset.

**Checkpoint:** an experiment table with architecture, seed, optimizer, learning rate, epoch budget, best epoch, validation loss, and validation accuracy. Freeze your chosen configuration and checkpoint.

### 8. Evaluate the frozen model on the test set

Reload the selected weights. Transform test inputs with the saved training scaler. Use `eval()` and `inference_mode()`. Record:

- Accuracy **and correct predictions / 36**.
- A 3×3 confusion matrix, with actual classes as rows and predicted classes as columns.
- Per-class precision, recall, and F1 using `classification_report(..., zero_division=0)`.

Inspect errors for your report after selection. Do not retune using this score. Each test sample changes accuracy by about 2.78 percentage points, so the estimate is coarse. Strong performance here does not establish performance on all wines or new laboratory conditions.

**Checkpoint:** save `reports/test_metrics.json`, the confusion matrix, and a short interpretation. Later improvements require a new, clearly documented evaluation protocol.

### 9. Save the entire inference pipeline and reload it

Save `models/best_model.pt` with a state dictionary and JSON-compatible metadata or accompanying JSON files containing:

- Selected architecture and dimensions.
- Exact feature order and training scaler means/scales.
- Label mapping, seed, split indices, optimizer, learning rate, best epoch, and validation selection rule.

For inference: read a sample's 13 finite numeric measurements → put them in the saved feature order → apply the saved scaler → make a float32 tensor `[1,13]` → run the loaded model in evaluation mode → return the class and optional three softmax scores.

Use a known validation sample to check that predictions before and after reload agree in a fresh Python process. The scores are model probabilities and have not been calibrated as confidence estimates.

**Checkpoint:** a future `predict.py` can run without training, refuses missing/extra/nonfinite measurements, and reproduces the saved-model prediction.

### 10. Document and demonstrate

Replace this starter README's status with your measured results when finished. Keep the source attribution, setup commands, split protocol, experiment table, learning curves, final metrics, inference example, and limitations. Record package versions after your working environment is established, for example `python -m pip freeze > requirements-lock.txt`.

**Checkpoint:** restart the notebook kernel and run all cells in order; then run inference from a fresh terminal. Explain the whole pipeline in five minutes without reading the code.

## Suggested five-session schedule

| Session | Work | Evidence to keep |
|---|---|---|
| 1 / Day 16 | Inspect, split, scale, majority baseline | Shapes, split indices, scaler, baseline |
| 2 / Day 17 | Linear classifier and training loop | Curves and validation result |
| 3 / Day 18 | Hidden model, limited comparison, freeze selection | Experiment table and selected checkpoint |
| 4 / Day 19 | Final test, save/reload, prediction function | Metrics and matching reload prediction |
| 5 / Day 20 | Fresh-run checks, documentation, demonstration | Reproducible project and explanation |

Aim for roughly 2–3 hours per session, allowing extra time for debugging. This is a foundation project. Its strongest evidence is that you independently implement, explain, and reproduce a fair evaluation; the tiny dataset alone makes a limited standalone resume claim.

## References and attribution

- UCI Wine: https://archive.ics.uci.edu/dataset/109/wine
- Dataset DOI: https://doi.org/10.24432/C5PC7J
- UCI lists a CC BY 4.0 license: https://creativecommons.org/licenses/by/4.0/
- Dataset citation supplied by UCI: Aeberhard, S., and Forina, M. (1992). Wine [Dataset].
- Scikit-learn loader for the same dataset: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html
- Course classification chapter: https://www.learnpytorch.io/02_pytorch_classification/
- Course saving/loading section: https://www.learnpytorch.io/01_pytorch_workflow/#5-saving-and-loading-a-pytorch-model
- Scaling reference: https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html

The downloaded UCI originals are preserved. The derived CSV adds a header, moves the class column to the end, and maps class IDs 1–3 to 0–2. No feature values or row order were changed.
