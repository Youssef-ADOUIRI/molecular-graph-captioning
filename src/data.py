import torch
from torch.utils.data import Dataset
from torch_geometric.data import Batch
import pickle

class MoleculeDataset(Dataset):
    """Molecule graphs loaded from a pickle file, with their tokenized descriptions.

    Each item is (data, input_ids, attention_mask, labels); the last three have shape [max_length].
    """

    def __init__(self, pickle_path, tokenizer, max_length=128):
        print(f"Loading data from {pickle_path}...")
        with open(pickle_path, 'rb') as f:
            self.data_list = pickle.load(f)

        self.tokenizer = tokenizer
        self.max_length = max_length
        print(f"Loaded {len(self.data_list)} molecules.")

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        data = self.data_list[idx]

        # Leave room for the EOS token, which the tokenizer does not add.
        token_ids = self.tokenizer(
            data.description,
            truncation=True,
            max_length=self.max_length - 1
        )['input_ids']
        token_ids.append(self.tokenizer.eos_token_id)
        num_padding = self.max_length - len(token_ids)

        input_ids = torch.tensor(token_ids + [self.tokenizer.pad_token_id] * num_padding)
        attention_mask = torch.tensor([1] * len(token_ids) + [0] * num_padding)

        # Pad and EOS share the same id, so padding is found through the mask.
        labels = input_ids.masked_fill(attention_mask == 0, -100)

        data.x = data.x.long()
        data.edge_attr = data.edge_attr.long()

        return data, input_ids, attention_mask, labels

def custom_collate_fn(batch):
    """Merge the graphs into one PyG batch and stack the token tensors to [batch, max_length]."""
    data_list = [item[0] for item in batch]
    input_ids = torch.stack([item[1] for item in batch])
    attention_mask = torch.stack([item[2] for item in batch])
    labels = torch.stack([item[3] for item in batch])

    batch_data = Batch.from_data_list(data_list)

    return batch_data, input_ids, attention_mask, labels
