import torch
from torch.utils.data import DataLoader
from transformers import GPT2Tokenizer
from tqdm import tqdm
import argparse
from nltk.translate.bleu_score import corpus_bleu
from bert_score import score
import pandas as pd

from src.model import GNNEncoder, GraphCaptionModel
from src.data import MoleculeDataset, custom_collate_fn

def generate_captions(model, loader, tokenizer, device):
    """Return the generated captions and the reference descriptions, in loader order."""
    model.eval()
    all_preds = []
    all_refs = []
    
    print("Generating captions...")
    with torch.no_grad():
        for data, _, _, _ in tqdm(loader):
            data = data.to(device)
            generated_ids = model.generate(data, tokenizer, max_length=100)
            
            preds = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
            
            # PyG collects string attributes into a list.
            refs = data.description
            all_preds.extend(preds)
            all_refs.extend(refs)
            
    return all_preds, all_refs

def compute_metrics(preds, refs):
    """Print and return corpus BLEU-4 and the mean BERTScore F1."""
    # NLTK iterates over its inputs, so raw strings would be scored per character.
    bleu_score = corpus_bleu([[ref.split()] for ref in refs], [pred.split() for pred in preds])
    print(f"BLEU-4: {bleu_score:.4f}")
    
    P, R, F1 = score(preds, refs, lang="en", verbose=True)
    bert_score_avg = F1.mean().item()
    print(f"BERTScore F1: {bert_score_avg:.4f}")
    
    return bleu_score, bert_score_avg

def main():
    """Caption a dataset with a trained checkpoint, save the captions and print the metrics."""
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
    
    hidden_dim = 300
    encoder = GNNEncoder(hidden_dim=hidden_dim)
    model = GraphCaptionModel(encoder, hidden_dim, decoder_model_name=args.decoder_model)
    
    print(f"Loading checkpoint {args.checkpoint}")
    state_dict = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    
    preds, refs = generate_captions(model, loader, tokenizer, device)
    
    results_df = pd.DataFrame({'reference': refs, 'prediction': preds})
    results_df.to_csv("evaluation_results.csv", index=False)
    print("Saved predictions to evaluation_results.csv")
    
    compute_metrics(preds, refs)

if __name__ == "__main__":
    main()
