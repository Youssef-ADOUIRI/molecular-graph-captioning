import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import GPT2Tokenizer
import argparse

from src.model import GNNEncoder, GraphCaptionModel
from src.data import MoleculeDataset, custom_collate_fn

def train_epoch(model, loader, optimizer, device):
    """Train for one epoch and return the mean batch loss."""
    model.train()
    total_loss = 0
    
    for batch_idx, (data, input_ids, attention_mask, labels) in enumerate(tqdm(loader, desc="Training")):
        data = data.to(device)
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        labels = labels.to(device)
        
        if batch_idx == 0:
            if data.x.min() < 0:
                raise ValueError(f"Found negative values in data.x: {data.x.min()}. Embedding layers require positive indices.")
        
        optimizer.zero_grad()
        
        outputs = model(data, input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
    return total_loss / len(loader)

@torch.no_grad()
def evaluate(model, loader, device):
    """Return the mean batch loss on a validation loader."""
    model.eval()
    total_loss = 0
    
    for data, input_ids, attention_mask, labels in tqdm(loader, desc="Evaluating"):
        data = data.to(device)
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        labels = labels.to(device)
        
        outputs = model(data, input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        total_loss += outputs.loss.item()
        
    return total_loss / len(loader)

def main():
    """Train the caption model and save a checkpoint after every epoch."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', type=str, default='data_baseline/data/train_graphs.pkl')
    parser.add_argument('--val_path', type=str, default='data_baseline/data/validation_graphs.pkl')
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--decoder_model', type=str, default='distilgpt2')
    args = parser.parse_args()
    
    device = torch.device(args.device)
    print(f"Using device: {device}")
    
    tokenizer = GPT2Tokenizer.from_pretrained(args.decoder_model)
    # GPT-2 has no pad token by default.
    tokenizer.pad_token = tokenizer.eos_token
    
    train_dataset = MoleculeDataset(args.data_path, tokenizer)
    val_dataset = MoleculeDataset(args.val_path, tokenizer)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=custom_collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=custom_collate_fn)
    
    hidden_dim = 300
    encoder = GNNEncoder(hidden_dim=hidden_dim)
    model = GraphCaptionModel(encoder, hidden_dim, decoder_model_name=args.decoder_model)
    model.to(device)
    
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)
    
    for epoch in range(args.epochs):
        print(f"Epoch {epoch+1}/{args.epochs}")
        train_loss = train_epoch(model, train_loader, optimizer, device)
        val_loss = evaluate(model, val_loader, device)
        
        print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        
        torch.save(model.state_dict(), f"model_checkpoint_epoch_{epoch+1}.pt")

if __name__ == "__main__":
    main()
