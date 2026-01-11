# Molecular Graph Captioning

This project implements a Deep Learning solution for the ALTEGRAD Molecular Graph Captioning Challenge.

## Installation

1.  Clone the repository (if you haven't already).
2.  Install the required dependencies:

```bash
pip install -r requirements_complete.txt
```

> **Note:** If you encounter issues installing `rdkit`, try `pip install rdkit-pypi`.

## Usage

### Training

To train the model, run the following command from the project root:

```bash
python -m src.train
```

### Arguments

You can customize the training process with the following arguments:

-   `--data_path`: Path to the training data (default: `data_baseline/data/train_graphs.pkl`)
-   `--val_path`: Path to the validation data (default: `data_baseline/data/validation_graphs.pkl`)
-   `--epochs`: Number of training epochs (default: `5`)
-   `--batch_size`: Batch size (default: `32`)
-   `--lr`: Learning rate (default: `1e-4`)
-   `--device`: Device to use (`cuda` or `cpu`) (default: auto-detect)
-   `--decoder_model`: Decoder model name (default: `distilgpt2`)

**Example:**

```bash
python -m src.train --epochs 10 --batch_size 16 --decoder_model gpt2
```

## Data

The data is expected to be in `data_baseline/data/`.
