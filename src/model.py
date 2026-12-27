import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINEConv, global_add_pool, global_mean_pool
from transformers import GPT2LMHeadModel

class GNNEncoder(nn.Module):
    """GINE network that encodes each molecule graph as one vector of size hidden_dim."""

    def __init__(self, hidden_dim, num_layers=3, drop_ratio=0.5):
        super(GNNEncoder, self).__init__()
        self.num_layers = num_layers
        self.drop_ratio = drop_ratio

        self.atom_emb = nn.ModuleList([
            nn.Embedding(119, hidden_dim), # atomic_num
            nn.Embedding(10, hidden_dim),  # chirality
            nn.Embedding(11, hidden_dim),  # degree
            nn.Embedding(12, hidden_dim),  # formal_charge, stored as charge + 5
            nn.Embedding(9, hidden_dim),   # num_hs
            nn.Embedding(5, hidden_dim),   # num_radical_electrons
            nn.Embedding(8, hidden_dim),   # hybridization
            nn.Embedding(2, hidden_dim),   # is_aromatic
            nn.Embedding(2, hidden_dim),   # is_in_ring
        ])

        self.edge_emb = nn.ModuleList([
            nn.Embedding(22, hidden_dim), # bond_type
            nn.Embedding(6, hidden_dim),  # stereo
            nn.Embedding(2, hidden_dim)   # is_conjugated
        ])

        self.convs = nn.ModuleList()
        for _ in range(num_layers):
            mlp = nn.Sequential(
                nn.Linear(hidden_dim, 2 * hidden_dim),
                nn.ReLU(),
                nn.Linear(2 * hidden_dim, hidden_dim)
            )
            self.convs.append(GINEConv(mlp, train_eps=True))

        self.batch_norm = nn.ModuleList([nn.BatchNorm1d(hidden_dim) for _ in range(num_layers)])

    def forward(self, x, edge_index, edge_attr, batch):
        """Return graph embeddings of shape [num_graphs, hidden_dim].

        x is [num_nodes, 9] and edge_attr is [num_edges, 3], both holding category indices.
        """
        node_embeddings = 0
        for i, emb_layer in enumerate(self.atom_emb):
            node_embeddings += emb_layer(x[:, i])

        edge_embeddings = 0
        for i, emb_layer in enumerate(self.edge_emb):
            edge_embeddings += emb_layer(edge_attr[:, i])

        h = node_embeddings
        for layer, bn in zip(self.convs, self.batch_norm):
            h = layer(h, edge_index, edge_attr=edge_embeddings)
            h = bn(h)
            h = F.relu(h)
            h = F.dropout(h, p=self.drop_ratio, training=self.training)

        return global_add_pool(h, batch) + global_mean_pool(h, batch)

class GraphCaptionModel(nn.Module):
    """GPT-2 decoder that receives the graph embedding as a single prefix token."""

    def __init__(self, encoder, hidden_dim, decoder_model_name='gpt2'):
        super(GraphCaptionModel, self).__init__()
        self.encoder = encoder
        self.decoder = GPT2LMHeadModel.from_pretrained(decoder_model_name)
        self.graph_proj = nn.Linear(hidden_dim, self.decoder.config.n_embd)

    def forward(self, data, input_ids, attention_mask=None, labels=None):
        """Return the decoder output for a batch of graphs and captions.

        input_ids, attention_mask and labels are [batch, seq_len]; logits cover seq_len + 1 positions.
        """
        graph_emb = self.encoder(data.x, data.edge_index, data.edge_attr, data.batch)
        prefix_emb = self.graph_proj(graph_emb).unsqueeze(1) # [batch, 1, n_embd]

        token_embeds = self.decoder.transformer.wte(input_ids)
        inputs_embeds = torch.cat((prefix_emb, token_embeds), dim=1)

        if attention_mask is not None:
            prefix_mask = torch.ones((attention_mask.shape[0], 1), device=attention_mask.device)
            attention_mask = torch.cat((prefix_mask, attention_mask), dim=1)

        if labels is not None:
            # The prefix is not a word, so -100 keeps it out of the loss.
            prefix_labels = torch.full((labels.shape[0], 1), -100, device=labels.device)
            labels = torch.cat((prefix_labels, labels), dim=1)

        return self.decoder(inputs_embeds=inputs_embeds, attention_mask=attention_mask, labels=labels)

    @torch.no_grad()
    def generate(self, data, tokenizer, max_length=50):
        """Greedily decode one caption per graph.

        Returns token ids of shape [batch, length], where length <= max_length
        and every position after a caption's end holds EOS.
        """
        graph_emb = self.encoder(data.x, data.edge_index, data.edge_attr, data.batch)
        prefix_emb = self.graph_proj(graph_emb).unsqueeze(1) # [batch, 1, n_embd]

        outputs = self.decoder(inputs_embeds=prefix_emb)
        next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        finished = next_token == tokenizer.eos_token_id
        generated_ids = [next_token]

        for _ in range(max_length - 1):
            if finished.all():
                break
            outputs = self.decoder(input_ids=next_token, past_key_values=outputs.past_key_values)
            next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            next_token = next_token.masked_fill(finished, tokenizer.eos_token_id)
            finished = finished | (next_token == tokenizer.eos_token_id)
            generated_ids.append(next_token)

        return torch.cat(generated_ids, dim=1)
