"""load_lens_head: the final norm and unembedding alone give the same readout as the full model."""

import numpy as np
import pytest
import torch

from analysis.depth import option_probs
from crystal.lens import lens_logits
from crystal.models import load_lens_head, load_model_and_tokenizer
from run.tune_lens import TunedLens
from tests.fixtures import N_LAYERS, VOCAB, char_tokenizer, tiny_model


@pytest.mark.parametrize("family", ["llama", "qwen2", "gemma2"])
@pytest.mark.parametrize("tie", [False, True])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_lens_head_matches_full_model_bitwise(tmp_path, family, tie, dtype):
    # the checkpoint is saved in fp32, so the bfloat16 case also covers the cast at load time
    tiny_model(family, tie=tie).save_pretrained(tmp_path)
    char_tokenizer().save_pretrained(tmp_path)
    mcfg = {"key": "tiny", "id": "tiny", "local_path": str(tmp_path), "n_layers": N_LAYERS, "dtype": dtype}
    if family == "gemma2":
        mcfg["attn_implementation"] = "eager"
    full, _ = load_model_and_tokenizer(mcfg, "cpu")
    head = load_lens_head(mcfg, "cpu")

    assert next(head.parameters()).dtype == next(full.parameters()).dtype
    assert torch.equal(head.get_decoder().norm.weight, full.get_decoder().norm.weight)
    assert torch.equal(head.get_output_embeddings().weight, full.get_output_embeddings().weight)

    g = torch.Generator().manual_seed(0)
    acts = (torch.randn(37, N_LAYERS + 1, 64, generator=g) * 3).half().numpy()
    opt = [5, 6, 7, 8]
    lens = TunedLens(N_LAYERS + 1, 64)
    with torch.no_grad():
        lens.A.normal_(0, 0.05, generator=g)
        lens.b.normal_(0, 0.1, generator=g)
    for translator in (None, lens):
        a = option_probs(full, acts, opt, translator=translator, batch=16)
        b = option_probs(head, acts, opt, translator=translator, batch=16)
        assert np.array_equal(a, b), (family, tie, dtype, translator is not None)
    h = torch.from_numpy(acts[:, -1])
    assert torch.equal(lens_logits(full, h, N_LAYERS), lens_logits(head, h, N_LAYERS))
    assert lens_logits(head, h, N_LAYERS).shape[-1] == VOCAB
