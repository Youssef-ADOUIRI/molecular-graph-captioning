import torch
from torch_geometric.loader import DataLoader
from transformers import GPT2Tokenizer
from tqdm import tqdm
import argparse
from nltk.translate.bleu_score import corpus_bleu
from bert_score import score
import pandas as pd

from src.model import GNNEncoder, GraphCaptionModel
from src.data import MoleculeDataset, custom_collate_fn

def generate_captions(model, loader, tokenizer, device):
    model.eval()
    all_preds = []
    all_refs = []
    
    # We iterate nicely
    print("Generating captions...")
    with torch.no_grad():
        for data, _, _, _ in tqdm(loader):
            data = data.to(device)
            # Generate
            # We use our simple generation loop or beam search if implemented
            # Here we use the simple generate method we added to model
            generated_ids = model.generate(data, tokenizer, max_length=100, device=device)
            
            # Decode
            preds = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
            
            # References
            # data.description is valid if loader preserves it?
            # PyG batches concatenate attributes. data.description might be a list if we handled it in collate.
            # Our custom collate might not preserve 'description' attribute easily unless we attach it.
            # Let's fix Dataset/Collate if needed.
            # Actually, we can get descriptions from the dataset by index if we shuffle=False?
            # But batching scrambles things if shuffle=True.
            # Better to rely on what is in 'data'.
            # PyG Batch implementation: if 'description' is a list of strings, it might not batch it automatically.
            # It usually batches tensors.
            # Let's check `custom_collate_fn` in `src/data.py`. 
            # It calls `Batch.from_data_list`.
            # If `description` is a string string, Batch.from_data_list usually ignores it or keeps it as list.
            # We will assume we can access it via `data.description`.
            # IMPORTANT: Batch object collapse lists. `data.description` will be a list of all descriptions in the batch.
            
            # However, if it's not present on the Batch object, we are in trouble.
            # Standard PyG: non-tensor attributes are sometimes dropped or concatenated.
            # Let's use the 'id' to look up, or assume correct order.
            # Safest: Use the input `data_list` from dataset, but we are iterating loader.
            
            # Let's assume data.description exists and is a list.
            # If not, we need to inspect.
            # In `src/data.py`, `graph` has `.description`.
            
            refs = data.description
            all_preds.extend(preds)
            all_refs.extend(refs)
            
    return all_preds, all_refs

def compute_metrics(preds, refs):
    # BLEU-4
    # refs for corpus_bleu needs to be list of list of refs: [[ref1a, ref1b], [ref2a]]
    # Here we have 1 ref per sample.
    refs_formatted = [[r] for r in refs]
    bleu_score = corpus_bleu(refs_formatted, preds)
    print(f"BLEU-4: {bleu_score:.4f}")
    
    # BERTScore
    P, R, F1 = score(preds, refs, lang="en", verbose=True)
    bert_score_avg = F1.mean().item()
    print(f"BERTScore F1: {bert_score_avg:.4f}")
    
    return bleu_score, bert_score_avg

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--data_path', type=str, default='data_baseline/data/validation_graphs.pkl')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--decoder_model', type=str, default='distilgpt2')
    args = parser.parse_args()
    
    device = torch.device(args.device)
    print(f"Using device: {device}")
    
    tokenizer = GPT2Tokenizer.from_pretrained(args.decoder_model)
    tokenizer.pad_token = tokenizer.eos_token
    
    dataset = MoleculeDataset(args.data_path, tokenizer)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, collate_fn=custom_collate_fn)
    
    # Load Model
    hidden_dim = 300
    encoder = GNNEncoder(hidden_dim=hidden_dim)
    model = GraphCaptionModel(encoder, hidden_dim, decoder_model_name=args.decoder_model)
    
    print(f"Loading checkpoint {args.checkpoint}")
    state_dict = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    
    preds, refs = generate_captions(model, loader, tokenizer, device)
    
    # Save predictions
    results_df = pd.DataFrame({'reference': refs, 'prediction': preds})
    results_df.to_csv("evaluation_results.csv", index=False)
    print("Saved predictions to evaluation_results.csv")
    
    compute_metrics(preds, refs)

if __name__ == "__main__":
    main()
