import json
import os
import pickle
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from torch_geometric.data import Data
from transformers import GPT2Config, GPT2LMHeadModel, GPT2Tokenizer
from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode

from src import evaluate, train
from src.data import MoleculeDataset, custom_collate_fn
from src.model import GNNEncoder, GraphCaptionModel

MAX_LENGTH = 32
DESCRIPTIONS = ["An acid.", "A very long description that has to be truncated.", "A salt.", "An ester."]

def make_molecule(description):
    x = torch.tensor([[6, 0, 1, 5, 3, 0, 4, 0, 0], [8, 0, 1, 4, 0, 0, 4, 0, 0]])
    edge_index = torch.tensor([[0, 1], [1, 0]])
    edge_attr = torch.tensor([[1, 0, 0], [1, 0, 0]])
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, description=description)

def save_tiny_decoder(path):
    """Save a one-layer GPT-2 and a byte-level tokenizer, so that nothing is downloaded."""
    vocab = {char: i for i, char in enumerate(bytes_to_unicode().values())}
    eos_id = len(vocab)
    vocab["<|endoftext|>"] = eos_id
    with open(os.path.join(path, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump(vocab, f)
    with open(os.path.join(path, "merges.txt"), "w", encoding="utf-8") as f:
        f.write("#version: 0.2\n")
    config = GPT2Config(vocab_size=len(vocab), n_positions=128, n_embd=16, n_layer=1, n_head=2,
                        bos_token_id=eos_id, eos_token_id=eos_id)
    GPT2LMHeadModel(config).save_pretrained(path)

class ScriptedDecoder(torch.nn.Module):
    """Decoder that predicts one column of the given token ids per call."""

    def __init__(self, token_ids, vocab_size):
        super().__init__()
        self.logits = torch.nn.functional.one_hot(token_ids, vocab_size).float()
        self.step = 0

    def forward(self, **kwargs):
        logits = self.logits[:, self.step:self.step + 1]
        self.step += 1
        return SimpleNamespace(logits=logits, past_key_values=None)

class CaptioningTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        save_tiny_decoder(tmp.name)
        self.tokenizer = GPT2Tokenizer.from_pretrained(tmp.name)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.eos_id = self.tokenizer.eos_token_id

        data_path = os.path.join(tmp.name, "graphs.pkl")
        with open(data_path, "wb") as f:
            pickle.dump([make_molecule(d) for d in DESCRIPTIONS], f)
        self.dataset = MoleculeDataset(data_path, self.tokenizer, max_length=MAX_LENGTH)
        self.model = GraphCaptionModel(GNNEncoder(hidden_dim=8), 8, decoder_model_name=tmp.name)

    def make_loader(self, module=train):
        return module.DataLoader(self.dataset, batch_size=2, collate_fn=custom_collate_fn)

    def test_labels_end_with_eos_and_mask_padding(self):
        for i, description in enumerate(DESCRIPTIONS):
            _, input_ids, attention_mask, labels = self.dataset[i]
            length = min(len(description), MAX_LENGTH - 1) + 1
            self.assertEqual(len(labels), MAX_LENGTH)
            self.assertEqual(attention_mask.sum().item(), length)
            self.assertEqual(self.tokenizer.decode(labels[:length - 1]), description[:MAX_LENGTH - 1])
            self.assertEqual(labels[length - 1].item(), self.eos_id)
            self.assertTrue((labels[length:] == -100).all())
            self.assertTrue((input_ids[length:] == self.tokenizer.pad_token_id).all())

    def test_nothing_is_generated_after_eos(self):
        short = self.tokenizer.encode("ab") + [self.eos_id] + self.tokenizer.encode("xyz") + [self.eos_id]
        long = self.tokenizer.encode("abcdef") + [self.eos_id]
        self.model.decoder = ScriptedDecoder(torch.tensor([short, long]), len(self.tokenizer))
        self.model.eval()
        data = next(iter(self.make_loader()))[0]

        generated_ids = self.model.generate(data, self.tokenizer, max_length=20)

        self.assertEqual(generated_ids.shape, (2, 7))
        self.assertTrue((generated_ids[0, 2:] == self.eos_id).all())
        captions = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
        self.assertEqual(captions, ["ab", "abcdef"])

    def test_bleu_compares_words(self):
        reference = "the molecule is a monocarboxylic acid that derives from butane"
        scrambled = " ".join(reversed(reference.split()))
        with mock.patch.object(evaluate, "score", return_value=(torch.ones(1),) * 3) as bert_score:
            exact_bleu, _ = evaluate.compute_metrics([reference], [reference])
            scrambled_bleu, _ = evaluate.compute_metrics([scrambled], [reference])

        self.assertAlmostEqual(exact_bleu, 1.0)
        self.assertLess(scrambled_bleu, 0.01)
        self.assertEqual(bert_score.call_args.args, ([scrambled], [reference]))

    def test_loaders_call_custom_collate_fn(self):
        for module in (train, evaluate):
            collate_fn = mock.Mock(side_effect=custom_collate_fn)
            loader = module.DataLoader(self.dataset, batch_size=2, collate_fn=collate_fn)
            self.assertEqual(len(list(loader)), 2)
            self.assertEqual(collate_fn.call_count, 2)

    def test_train_and_evaluate_steps(self):
        device = torch.device("cpu")
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-3)
        train_loss = train.train_epoch(self.model, self.make_loader(), optimizer, device)
        val_loss = train.evaluate(self.model, self.make_loader(), device)
        self.assertGreater(train_loss, 0)
        self.assertGreater(val_loss, 0)

        captions, references = evaluate.generate_captions(
            self.model, self.make_loader(evaluate), self.tokenizer, device)
        self.assertEqual(len(captions), len(DESCRIPTIONS))
        self.assertEqual(references, DESCRIPTIONS)

if __name__ == "__main__":
    unittest.main()
