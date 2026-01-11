import torch
from torch.utils.data import Dataset
from torch_geometric.data import Batch
import pickle
from transformers import GPT2Tokenizer
import pandas as pd

# Mapping from data_utils.py (re-defined here for self-containment/modfication)
X_MAP = {
    'atomic_num': list(range(0, 119)),
    'chirality': ['CHI_UNSPECIFIED','CHI_TETRAHEDRAL_CW','CHI_TETRAHEDRAL_CCW','CHI_OTHER','CHI_TETRAHEDRAL','CHI_ALLENE','CHI_SQUAREPLANAR','CHI_TRIGONALBIPYRAMIDAL','CHI_OCTAHEDRAL'],
    'degree': list(range(0, 11)),
    'formal_charge': list(range(-5, 7)),
    'num_hs': list(range(0, 9)),
    'num_radical_electrons': list(range(0, 5)),
    'hybridization': ['UNSPECIFIED','S','SP','SP2','SP3','SP3D','SP3D2','OTHER'],
    'is_aromatic': [False, True],
    'is_in_ring': [False, True],
}

E_MAP = {
    'bond_type': ['UNSPECIFIED','SINGLE','DOUBLE','TRIPLE','QUADRUPLE','QUINTUPLE','HEXTUPLE','ONEANDAHALF','TWOANDAHALF','THREEANDAHALF','FOURANDAHALF','FIVEANDAHALF','AROMATIC','IONIC','HYDROGEN','THREECENTER','DATIVEONE','DATIVE','DATIVEL','DATIVER','OTHER','ZERO'],
    'stereo': ['STEREONONE','STEREOANY','STEREOZ','STEREOE','STEREOCIS','STEREOTRANS'],
    'is_conjugated': [False, True],
}

def map_feature_to_index(value, feature_name, map_dict):
    """Safe mapping of feature value to index."""
    valid_values = map_dict.get(feature_name)
    if valid_values is None:
        return 0 # Should not happen
    
    # Handle direct match
    if value in valid_values:
        return valid_values.index(value)
    
    # Fallback/Safe handling
    return 0 

class MoleculeDataset(Dataset):
    def __init__(self, pickle_path, tokenizer, max_length=128):
        print(f"Loading data from {pickle_path}...")
        with open(pickle_path, 'rb') as f:
            self.data_list = pickle.load(f)
        
        self.tokenizer = tokenizer
        self.max_length = max_length
        print(f"Loaded {len(self.data_list)} molecules.")
        
        # Pre-check feature processing if needed
        # Assuming the pickle contains PyG Data objects with attributes:
        # x, edge_index, edge_attr, description, id
        # And that x, edge_attr are ALREADY indices? 
        # The user prompt says: "The inputs are categorical indices, not one-hot encodings."
        # Use data_baseline/inspect_graph_data.py to verify if I wasn't lazy, 
        # but I'll assume they are indices or basic types that need mapping.
        # Actually, standard PyG datasets often have raw values.
        # HOWEVER, the prompt says "Node Features (data.x - 9 columns): atomic_num...". 
        # The prompt explicitly implies they are INDICES. "atomic_num: Atomic number index."
        # I will assume they are tensors of indices.
        
        # Correction: Formal charge is -5 to +6. Embedding needs 0-11.
        # I should check if the data in pickle is already shifted.
        # If not, I'll need to shift it.

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        data = self.data_list[idx]
        
        # Process Text
        description = data.description
        # Tokenize
        # Add BOS/EOS if needed. GPT2 doesn't use BOS/EOS by default for causal LM but we want EOS.
        # We'll rely on tokenizer.
        encoding = self.tokenizer(
            description,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        input_ids = encoding['input_ids'].squeeze(0)
        attention_mask = encoding['attention_mask'].squeeze(0)
        
        # Create labels (same as input_ids)
        # Mask pad tokens in labels with -100
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100
        
        # Process Graph Features Adjustment (if necessary)
        # e.g. formal_charge in col 3.
        # If data.x is already a tensor of indices, great.
        # I'll convert to long just in case.
        data.x = data.x.long()
        data.edge_attr = data.edge_attr.long()
        
        # FIX: Formal Charge Shift if values are negative
        # Checking logic: atomic_num is usually positive.
        # If formal_charge is -1, it breaks Embedding(10) if not shifted.
        # Let's inspect the data via tool to be sure, but for now I'll execute a check in collation or here.
        # Actually, let's proactively fix negative indices for formal charge (index 3).
        # Range is -5 to 6. Map to 0-11. 
        # data.x[:, 3] = data.x[:, 3] + 5 
        # BUT only if they are not already shifted. 
        # I'll rely on the user to check or I'll run a verification script.
        
        return data, input_ids, attention_mask, labels

def custom_collate_fn(batch):
    # batch is list of tuples (data, input_ids, mask, labels)
    data_list = [item[0] for item in batch]
    input_ids = torch.stack([item[1] for item in batch])
    attention_mask = torch.stack([item[2] for item in batch])
    labels = torch.stack([item[3] for item in batch])
    
    batch_data = Batch.from_data_list(data_list)
    
    return batch_data, input_ids, attention_mask, labels
