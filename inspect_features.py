import pickle
import torch
import os

def check_features():
    """Print the range of each node feature column over the first 100 training graphs."""
    path = "data_baseline/data/train_graphs.pkl"
    if not os.path.exists(path):
        print(f"Path not found: {path} (cwd: {os.getcwd()})")
        return

    print(f"Loading {path}...")
    with open(path, 'rb') as f:
        data = pickle.load(f)
    
    print(f"Loaded {len(data)} graphs.")
    
    all_x = []
    for i in range(min(100, len(data))):
        all_x.append(data[i].x)
    
    if not all_x:
        print("No x found")
        return
        
    all_x = torch.cat(all_x, dim=0)
    print(f"Aggregated x shape: {all_x.shape}")
    
    col_names = [
        'atomic_num', 'chirality', 'degree', 'formal_charge', 
        'num_hs', 'num_radical', 'hybridization', 'is_aromatic', 'is_in_ring'
    ]
    
    for i in range(9):
        col_vals = all_x[:, i]
        min_v = col_vals.min().item()
        max_v = col_vals.max().item()
        unique = torch.unique(col_vals).tolist()
        if len(unique) > 10:
            unique_str = str(unique[:5]) + " ... " + str(unique[-5:])
        else:
            unique_str = str(unique)
            
        print(f"Col {i} ({col_names[i]}): Min={min_v}, Max={max_v}, Unique={unique_str}")

if __name__ == "__main__":
    check_features()
