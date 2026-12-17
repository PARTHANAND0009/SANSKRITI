"""Model and tokenizer loading for every stage that runs a model."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import torch

from crystal.io import resolve
from crystal.lens import decoder_layers
from crystal.tokens import option_ids

DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}


def offload_device_map(n_layers: int, cpu_layers: int) -> dict:
    """Keep embeddings, final norm, rotary embedding, LM head and the first `cpu_layers`
    blocks in RAM; accelerate streams the remaining blocks from disk on each forward.
    The head and norm must stay resident because crystal.lens reads them directly."""
    dm = {"model.embed_tokens": "cpu", "model.norm": "cpu", "model.rotary_emb": "cpu", "lm_head": "cpu"}
    for i in range(n_layers):
        dm[f"model.layers.{i}"] = "cpu" if i < cpu_layers else "disk"
    return dm


def load_model_and_tokenizer(mcfg: dict, device: str, cpu_layers: int | None = None, offload_dir=None):
    """Load a model from config/models.yaml in eval mode.

    Args:
        cpu_layers: CPU only. Keep this many decoder blocks in RAM and offload the rest to
            disk, for models larger than RAM. None loads the whole model on `device`.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    src = str(resolve(mcfg["local_path"])) if mcfg.get("local_path") else mcfg["id"]
    tok = AutoTokenizer.from_pretrained(src)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = {"dtype": DTYPES[mcfg["dtype"]]}
    if mcfg.get("attn_implementation"):
        kw["attn_implementation"] = mcfg["attn_implementation"]
    if cpu_layers is None:
        model = AutoModelForCausalLM.from_pretrained(src, **kw).to(device).eval()
    else:
        if device != "cpu":
            raise ValueError("disk offload (--cpu-layers) is only supported with --device cpu")
        offload_dir = Path(offload_dir or resolve("acts") / ".offload" / mcfg["key"])
        offload_dir.mkdir(parents=True, exist_ok=True)
        model = AutoModelForCausalLM.from_pretrained(
            src,
            device_map=offload_device_map(mcfg["n_layers"], cpu_layers),
            offload_folder=str(offload_dir),
            offload_state_dict=True,
            **kw,
        ).eval()
    n = len(decoder_layers(model))
    if n != mcfg["n_layers"]:
        raise RuntimeError(f"{mcfg['id']}: {n} decoder layers, models.yaml says {mcfg['n_layers']}")
    return model, tok


class LensHead(torch.nn.Module):
    """A model's final norm and unembedding without its blocks: all that crystal.lens reads.

    It answers get_decoder().norm, get_decoder().layers (for len only), get_output_embeddings(),
    config and parameters() as the full model does, so the lens functions run unchanged and
    give the same result as on the full model.
    """

    def __init__(self, config, norm: torch.nn.Module, head: torch.nn.Module, n_layers: int):
        super().__init__()
        self.config = config
        self.lm_head = head  # registered first: next(parameters()) sets the lens input dtype, as embed_tokens does
        self.norm = norm
        self._decoder = SimpleNamespace(norm=norm, layers=[None] * n_layers)

    def get_decoder(self):
        return self._decoder

    def get_output_embeddings(self):
        return self.lm_head


def checkpoint_files(src: str) -> list[Path]:
    """The safetensors files of a local directory or a Hub repo (from the local HF cache when present)."""
    local = Path(src)
    if local.is_dir():
        idx = local / "model.safetensors.index.json"
        names = (
            sorted(set(json.loads(idx.read_text())["weight_map"].values())) if idx.exists() else ["model.safetensors"]
        )
        return [local / n for n in names]
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError

    try:
        idx = Path(hf_hub_download(src, "model.safetensors.index.json"))
        names = sorted(set(json.loads(idx.read_text())["weight_map"].values()))
    except EntryNotFoundError:
        names = ["model.safetensors"]
    return [Path(hf_hub_download(src, n)) for n in names]


def read_tensors(files: list[Path], keys: set[str]) -> dict[str, torch.Tensor]:
    """Only the named tensors from a sharded safetensors checkpoint (each shard is memory-mapped, not read whole)."""
    from safetensors import safe_open

    out = {}
    for f in files:
        with safe_open(str(f), framework="pt", device="cpu") as z:
            for k in keys & set(z.keys()):
                out[k] = z.get_tensor(k)
    missing = keys - set(out)
    if missing:
        raise KeyError(f"{sorted(missing)} not in {[f.name for f in files]}")
    return out


def load_lens_head(mcfg: dict, device: str) -> LensHead:
    """The final norm and unembedding of a model in config/models.yaml, read from its checkpoint.

    For readouts from stored activations (analysis.depth table), which need nothing else: about
    1 GB instead of the whole model. Module classes, dtypes and the cast come from the same
    from_config/dtype path as load_model_and_tokenizer (the skeleton is built on the meta
    device), so the lens output is bit-identical to the one computed on the full model.
    """
    from transformers import AutoConfig, AutoModelForCausalLM

    src = str(resolve(mcfg["local_path"])) if mcfg.get("local_path") else mcfg["id"]
    config = AutoConfig.from_pretrained(src)
    kw = {"dtype": DTYPES[mcfg["dtype"]]}
    if mcfg.get("attn_implementation"):
        kw["attn_implementation"] = mcfg["attn_implementation"]
    with torch.device("meta"):
        skel = AutoModelForCausalLM.from_config(config, **kw)
    n = len(decoder_layers(skel))
    if n != mcfg["n_layers"]:
        raise RuntimeError(f"{mcfg['id']}: {n} decoder layers, models.yaml says {mcfg['n_layers']}")
    norm, head = skel.get_decoder().norm, skel.get_output_embeddings()
    names = {id(m): name for name, m in skel.named_modules()}
    tied = head.weight is skel.get_input_embeddings().weight
    head_src = skel.get_input_embeddings() if tied else head
    keys = {"norm": f"{names[id(norm)]}.weight", "head": f"{names[id(head_src)]}.weight"}
    if head.bias is not None or list(norm.named_buffers()) or [p for p, _ in norm.named_parameters() if p != "weight"]:
        raise NotImplementedError(f"{mcfg['id']}: head bias or extra norm state is not supported by load_lens_head")
    w = read_tensors(checkpoint_files(src), set(keys.values()))
    norm.to_empty(device="cpu")
    head.to_empty(device="cpu")
    with torch.no_grad():
        norm.weight.copy_(w[keys["norm"]].to(norm.weight.dtype))
        head.weight.copy_(w[keys["head"]].to(head.weight.dtype))
    return LensHead(skel.config, norm, head, n).to(device).eval()


def resolve_option_ids(mcfg: dict, tok) -> list[int]:
    v = mcfg.get("option_token_variant", "pending")
    if v in ("pending", "none"):
        raise SystemExit(f"{mcfg['key']}: option_token_variant is {v!r}; run `make tokens` first")
    return option_ids(tok, v)
