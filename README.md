# Molecular Graph Captioning

Generates a text description of a molecule from its graph, for the ALTEGRAD Molecular Graph Captioning Challenge.

## Architecture

- A 3-layer GINE network encodes the graph from 9 atom features and 3 bond features.
- The atom vectors are pooled (sum plus mean) into one vector per molecule.
- A linear layer projects this vector to one GPT-2 embedding, which is placed before the caption as a prefix.
- A pretrained GPT-2 style decoder (`distilgpt2` by default) is fine-tuned with the encoder and writes the caption with greedy decoding.

## Installation

```bash
pip install -r requirements_complete.txt
```

## Data

The data files are not part of the repository. Put them in `data_baseline/data/`:

- `train_graphs.pkl`
- `validation_graphs.pkl`

Each file is a pickled list of PyTorch Geometric `Data` objects with `x`, `edge_index`, `edge_attr` and `description`. The features are category indices. Formal charge (column 3 of `x`) is stored as charge + 5.

## Training

Run from the project root:

```bash
python -m src.train
```

This saves `model_checkpoint_epoch_<n>.pt` after every epoch.

| Option | Default |
| --- | --- |
| `--data_path` | `data_baseline/data/train_graphs.pkl` |
| `--val_path` | `data_baseline/data/validation_graphs.pkl` |
| `--epochs` | `5` |
| `--batch_size` | `32` |
| `--lr` | `1e-4` |
| `--device` | `cuda` if available, otherwise `cpu` |
| `--decoder_model` | `distilgpt2` |

## Evaluation

```bash
python -m src.evaluate --checkpoint <path>
```

This captions the validation set, writes `evaluation_results.csv` and prints BLEU-4 and BERTScore F1. Use the same `--decoder_model` as for training.

Checkpoints trained before the end-of-text token was added to the captions never learned to stop. They must be retrained.

## Tests

```bash
python -m unittest tests.test_captioning
```
