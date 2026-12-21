import types

import pytest
import torch

from cir.vocab_prune import VocabPruner, keep_ids


def _owner(vocab=50, dim=4):
    torch.manual_seed(0)
    o = types.SimpleNamespace()
    o.embed_tokens = torch.nn.Embedding(vocab, dim)
    return o


def test_pruned_lookup_matches_original():
    o = _owner()
    W = o.embed_tokens.weight.data.clone()
    cfg = types.SimpleNamespace(image_token_id=45, vision_start_token_id=44)
    p = VocabPruner(o, "embed_tokens", [0, 1, 2, 7, 44, 45], configs=[cfg])
    ids = torch.tensor([[7, 45, 44, 2]])
    assert torch.equal(o.embed_tokens(p.remap(ids)), W[ids])
    assert o.embed_tokens.weight.shape == (6, 4)
    assert p.removed_params == (50 - 6) * 4
    assert (cfg.image_token_id, cfg.vision_start_token_id) == (5, 4)


def test_pruned_id_raises():
    o = _owner()
    p = VocabPruner(o, "embed_tokens", [0, 1, 2])
    with pytest.raises(KeyError):
        p.remap(torch.tensor([[1, 9]]))


def test_pruning_a_special_token_raises():
    o = _owner()
    with pytest.raises(ValueError):
        VocabPruner(o, "embed_tokens", [0, 1], configs=[types.SimpleNamespace(image_token_id=40)])


def test_keep_ids_includes_base_specials_and_text():
    class Tok:
        all_special_ids = [99]

        def __len__(self):
            return 100

        def get_added_vocab(self):
            return {"<x>": 98}

        def __call__(self, t, add_special_tokens=False):
            return {"input_ids": [int(c) for c in t.split()]}

    k = keep_ids(Tok(), ["5 60 61"], n_base=10)
    assert k == list(range(10)) + [60, 61, 98, 99]
