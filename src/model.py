import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINEConv, global_add_pool, global_mean_pool
from transformers import GPT2LMHeadModel, GPT2Config

class GNNEncoder(nn.Module):
    def __init__(self, hidden_dim, num_layers=3, drop_ratio=0.5):
        super(GNNEncoder, self).__init__()
        self.num_layers = num_layers
        self.drop_ratio = drop_ratio

        # Node Feature Embeddings (9 features)
        # Dimensions based on data_utils.py maps:
        # atomic_num(119), chirality(9), degree(11), formal_charge(12 + offset?), num_hs(9),
        # num_radical(5), hybridization(8), is_aromatic(2), is_in_ring(2)
        
        # We'll embed everything to `hidden_dim`
        self.atom_emb = nn.ModuleList([
            nn.Embedding(119, hidden_dim), # atomic_num
            nn.Embedding(10, hidden_dim),  # chirality
            nn.Embedding(11, hidden_dim),  # degree
            nn.Embedding(12, hidden_dim),  # formal_charge (-5 to 6 -> shift by +5? data_utils says range -5 to 6, need to check if inputs are shifted)
            nn.Embedding(9, hidden_dim),   # num_hs
            nn.Embedding(5, hidden_dim),   # num_radical_electrons
            nn.Embedding(8, hidden_dim),   # hybridization
            nn.Embedding(2, hidden_dim),   # is_aromatic
            nn.Embedding(2, hidden_dim),   # is_in_ring
        ])

        # Edge Feature Embeddings (3 features)
        # bond_type(22), stereo(6), is_conjugated(2)
        self.edge_emb = nn.ModuleList([
            nn.Embedding(22, hidden_dim),
            nn.Embedding(6, hidden_dim),
            nn.Embedding(2, hidden_dim)
        ])

        # GNN Layers
        self.convs = nn.ModuleList()
        for _ in range(num_layers):
            # Using GINEConv which supports edge features
            mlp = nn.Sequential(
                nn.Linear(hidden_dim, 2 * hidden_dim),
                nn.ReLU(),
                nn.Linear(2 * hidden_dim, hidden_dim)
            )
            self.convs.append(GINEConv(mlp, train_eps=True))
            
        self.batch_norm = nn.ModuleList([nn.BatchNorm1d(hidden_dim) for _ in range(num_layers)])

    def forward(self, x, edge_index, edge_attr, batch):
        # 1. Embed Node Features
        # x shape: [num_nodes, 9]
        # We verify inputs are indices elsewhere. Assuming they are.
        # Feature 3 is formal_charge (-5 to 6). We need to shift it to 0-11 if it comes in as signed int.
        # IMPORTANT: We assume the dataloader handles shifting or inputs are already 0-indexed indices.
        # Based on typical PyG flows, raw values might be passed. I will handle shifting in the encoder or dataset.
        # Let's assume the dataset handles "indexification" or check data_utils. 
        # data_utils.x_map has values, implying we map value -> index.
        
        node_embeddings = 0
        for i, emb_layer in enumerate(self.atom_emb):
            node_embeddings += emb_layer(x[:, i])

        # 2. Embed Edge Features
        # edge_attr shape: [num_edges, 3]
        edge_embeddings = 0
        for i, emb_layer in enumerate(self.edge_emb):
            edge_embeddings += emb_layer(edge_attr[:, i])

        h = node_embeddings

        # 3. GNN Message Passing
        for layer, bn in zip(self.convs, self.batch_norm):
            h = layer(h, edge_index, edge_attr=edge_embeddings)
            h = bn(h)
            h = F.relu(h)
            h = F.dropout(h, p=self.drop_ratio, training=self.training)

        # 4. Global Pooling
        # Combine mean and add pooling for better representation
        h_pool = global_add_pool(h, batch) + global_mean_pool(h, batch)
        
        return h_pool

class GraphCaptionModel(nn.Module):
    def __init__(self, encoder, hidden_dim, decoder_model_name='gpt2'):
        super(GraphCaptionModel, self).__init__()
        self.encoder = encoder
        
        # Load GPT-2 Decoder
        # If we want to train from scratch, we use GPT2Config. 
        # For this task, pre-trained might be allowed/better, but 'small compute' suggests maybe training tiny.
        # Let's default to loading 'gpt2' (124M params) but allow config.
        # We can also use distilgpt2.
        
        self.decoder = GPT2LMHeadModel.from_pretrained(decoder_model_name)
        
        # Project Graph Embedding to Decoder Dimension
        self.graph_proj = nn.Linear(hidden_dim, self.decoder.config.n_embd)
        
        # Adapter / Prefix length
        self.prefix_len = 1 # We project entire graph to 1 or k tokens

    def forward(self, data, input_ids=None, attention_mask=None, labels=None):
        # 1. Encode Graph
        # data is a PyG Batch object
        graph_emb = self.encoder(data.x, data.edge_index, data.edge_attr, data.batch) # [batch_size, hidden_dim]
        
        # 2. Project to Text Space
        prefix_emb = self.graph_proj(graph_emb) # [batch_size, n_embd]
        prefix_emb = prefix_emb.unsqueeze(1) # [batch_size, 1, n_embd]
        
        # 3. Prepare Decoder Inputs
        if input_ids is not None:
            # We are in training mode
            # Get embeddings for input_ids
            # inputs_embeds: [batch, seql_len, n_embd]
            token_embeds = self.decoder.transformer.wte(input_ids)
            
            # Concatenate Prefix + Token Embeddings
            inputs_embeds = torch.cat((prefix_emb, token_embeds), dim=1)
            
            # Extend Attention Mask (1 for prefix)
            if attention_mask is not None:
                prefix_mask = torch.ones((attention_mask.shape[0], 1), device=attention_mask.device)
                attention_mask = torch.cat((prefix_mask, attention_mask), dim=1)
            
            # Labels should be shifted? 
            # Hugging Face GPT2 calculates loss internally if labels are provided.
            # We need to align labels. 
            # If we prepend 1 token, the labels should also be shifted or ignored for that token.
            # Usually we put -100 for the prefix.
            if labels is not None:
                prefix_labels = torch.full((labels.shape[0], 1), -100, device=labels.device)
                labels = torch.cat((prefix_labels, labels), dim=1)

            outputs = self.decoder(inputs_embeds=inputs_embeds, attention_mask=attention_mask, labels=labels)
            return outputs
        else:
            # Inference mode logic (handled in generate)
            pass

    @torch.no_grad()
    def generate(self, data, tokenizer, max_length=50, num_beams=5, device='cpu'):
        # 1. Encode
        graph_emb = self.encoder(data.x, data.edge_index, data.edge_attr, data.batch)
        prefix_emb = self.graph_proj(graph_emb).unsqueeze(1) # [batch, 1, n_embd]
        
        # 2. Generate with Hugging Face generate()
        # We need to construct input_ids or utilize inputs_embeds if supported.
        # Unfortunately, standard .generate() usually expects input_ids.
        # Some versions support inputs_embeds. 
        # Standard trick: Use a dummy BOS token and modify the model to inject embeddings, 
        # or use the bare-bones loop.
        
        # Easier path: Pass input_ids=[BOS] and hook the model OR just use the loop.
        # Or, since we only have 1 prefix token, we can just say "input_ids" are starting with BOS,
        # but we want the FIRST embedding to be our graph.
        
        # Cleanest way with minimal hacking:
        # We can inherit from GPT2LMHeadModel and override prepare_inputs_for_generation,
        # but composing is safer.
        
        # Simple Loop Generation for transparency:
        batch_size = prefix_emb.shape[0]
        cur_input_embeds = prefix_emb
        
        # Start tokens (if we want to prompt with BOS, but GPT2 has no BOS usually, just starts)
        # We will assume the model generates from the graph embedding immediately.
        
        generated_ids = []
        
        # Initial step
        outputs = self.decoder(inputs_embeds=cur_input_embeds)
        next_token_logits = outputs.logits[:, -1, :]
        next_token = torch.argmax(next_token_logits, dim=-1).unsqueeze(1)
        generated_ids.append(next_token)
        
        cur_input_ids = next_token
        
        # Subsequent steps
        for _ in range(max_length - 1):
            outputs = self.decoder(input_ids=cur_input_ids, past_key_values=outputs.past_key_values)
            next_token_logits = outputs.logits[:, -1, :]
            next_token = torch.argmax(next_token_logits, dim=-1).unsqueeze(1)
            generated_ids.append(next_token)
            cur_input_ids = next_token
            
            # Simple greedy stopping if EOS
            # (Handling batch stopping properly requires more code, simplifed here)
            if tokenizer.eos_token_id and (next_token == tokenizer.eos_token_id).all():
                break
                
        return torch.cat(generated_ids, dim=1)
