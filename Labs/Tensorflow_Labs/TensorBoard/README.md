# TensorBoard Labs

| Notebook | Topic |
| --- | --- |
| `Lab1.ipynb` | Scalars + Debugger V2 on a toy regression |
| `Lab2.ipynb` | Op-level, conceptual and `tf.function` graphs |
| `lAB3.ipynb` | TensorFlow Profiler |
| `Lab4.ipynb` | **Hyperparameter tuning with the HParams dashboard** (completed lab, see below) |

## Lab 4 — Hyperparameter tuning with the HParams dashboard

Tunes a Fashion-MNIST classifier and records every trial in TensorBoard's HParams dashboard.

### What I changed from the original lab

| Original | This version |
| --- | --- |
| `enable_dump_debug_info(FULL_HEALTH)` on every run | Removed — slowed training and filled `logs/` with debug files the HParams tab never uses |
| Hyperparameters chosen by **test** accuracy | Stratified 10k **validation** split for tuning; test set used once, on the final model |
| Grid over units {16, 32}, dropout {0.1, 0.2}, optimizer — 8 trials, 1 epoch | **Random search** (12 seeded trials, up to 6 epochs, early stopping) over model type (MLP / CNN), units {64, 128}, dropout ∈ [0.1, 0.4] sampled continuously, optimizer {Adam, SGD+momentum}, learning rate {1e-3, 1e-2} |
| One metric (accuracy) | Best val accuracy, training time, and per-epoch val accuracy / loss curves per trial |
| — | Leaderboard (`hparam_results.csv`) + mean effect of each hyperparameter |
| — | Best config retrained, evaluated on test, per-class report, confusion matrix logged to TensorBoard's **Images** tab |
| No seeding | `tf.keras.utils.set_random_seed(42)` — re-running reproduces the same numbers |

### Run it

TensorFlow does not support the repo's Python 3.14 `.venv`, so use Python 3.10–3.12:

```bash
cd Labs/Tensorflow_Labs/TensorBoard
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook Lab4.ipynb          # or: jupyter nbconvert --to notebook --execute Lab4.ipynb
tensorboard --logdir logs            # http://localhost:6006
```

The full notebook runs in about 4 minutes on a laptop CPU. `logs/` is gitignored.

> If the `%tensorboard` cell fails with an import error, Jupyter is finding a different
> `tensorboard` binary on your `PATH` — activate the venv before launching Jupyter.

### Results

| Rank | Run | Model | Units | Dropout | Optimizer | LR | Val acc | Train time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | run-00 | CNN | 128 | 0.232 | Adam | 0.01 | **0.898** | 22.7 s |
| 2 | run-08 | MLP | 128 | 0.158 | Adam | 0.001 | 0.885 | 2.0 s |
| 3 | run-01 | CNN | 128 | 0.128 | SGD | 0.01 | 0.883 | 21.9 s |
| 4 | run-09 | CNN | 64 | 0.146 | SGD | 0.01 | 0.878 | 22.1 s |
| 5 | run-10 | MLP | 128 | 0.390 | Adam | 0.001 | 0.877 | 2.1 s |
| … | | | | | | | | |
| 12 | run-05 | CNN | 64 | 0.266 | SGD | 0.001 | 0.788 | 20.6 s |

Full table: [`hparam_results.csv`](hparam_results.csv).

**Final model (run-00 config, retrained): test accuracy 0.892**, test loss 0.305 — close to its
validation accuracy, so the validation split gave an honest estimate.

![Confusion matrix](assets/lab4_confusion_matrix.png)

### Findings

- **Optimizer × learning rate matters most.** Adam averaged 0.871 vs. 0.835 for SGD. SGD at lr 1e-3
  was the slowest learner every time; the worst trial was a CNN with SGD at 1e-3 (0.788), so a
  stronger architecture doesn't help if it can't train within the epoch budget.
- **Accuracy vs. cost.** The best MLP reached 0.885 in ~2 s; the best CNN reached 0.898 in ~22 s.
  The HParams *Scatter Plot Matrix* view shows this ~1.3-point vs. ~10x time trade-off directly.
- **Hardest class: Shirt** (F1 0.675). It is mostly confused with T-shirt/top (120), Pullover (79)
  and Coat (62), and 134 T-shirts are predicted as Shirt. Trouser, Sandal and Bag are all above 0.97 F1.

### Where to look in TensorBoard

- **HParams → Table View:** all 12 trials with their hyperparameters and metrics.
- **HParams → Parallel Coordinates View:** filter for high *Best val accuracy* to see that the
  top runs share Adam or lr 0.01.
- **HParams → Scatter Plot Matrix View:** *Best val accuracy* vs. *Train time (s)*.
- **Scalars:** per-epoch train/validation curves for each `run-XX` and for `best_model`.
- **Images:** `best_model/cm` holds the test-set confusion matrix.
