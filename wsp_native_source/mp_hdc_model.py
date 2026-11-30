#!/usr/bin/env python3
"""Standalone MP-HDC model definition, compatible with V4.1--V4.4 weights.

This module contains the original architecture and quantization-aware forward
math from mp_hdc_v44_strengths.py, without the training/data/teacher code.
Use load_model() for weight-space editing. Use save_encoder() to export an
edited model, retaining its exact tokenizer and token budgets. No network IO.
Only load checkpoints you trust; pickle-based unrestricted loading is disabled.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 29528
    width: int = 128
    bottleneck: int = 128
    cells: int = 1024
    planes: int = 5
    context_width: int = 0
    context_layers: int = 2
    anchor_mix: float = 0.15
    pad_id: int = 0
    unk_id: int = 100
    architecture: str = "legacy"  # old exported checkpoints remain readable


class ContextMixer(nn.Module):
    def __init__(self, width: int, dilation: int):
        super().__init__()
        self.depth = nn.Conv1d(width, width, 3, padding=dilation,
                               dilation=dilation, groups=width)
        self.point = nn.Linear(width, width)
        # Exactly identity at initialization; the residual learns gradually.
        nn.init.zeros_(self.point.weight)
        nn.init.zeros_(self.point.bias)

    def forward(self, x, mask):
        h = self.depth((x * mask).transpose(1, 2)).transpose(1, 2)
        return (x + self.point(F.gelu(h))) * mask


class MPHDC(nn.Module):
    """P2 uses a static semantic path; P1/P3/P4/P5 use contextual pooling.

    Total projection MACs equal a single 128 -> 5120 projection. P2 does not
    share the contextual mixer or the anchor, to protect lexical geometry.
    """
    def __init__(self, cfg=ModelConfig()):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab_size, cfg.width, padding_idx=cfg.pad_id)
        cw = cfg.context_width or cfg.width
        self.input_mix = nn.Identity() if cw == cfg.width else nn.Linear(cfg.width,cw,bias=False)
        native=cfg.architecture=='hdc_native'
        self.mixers = nn.ModuleList([] if native else [ContextMixer(cw, 2**i) for i in range(cfg.context_layers)])
        self.pool = nn.Identity() if native else nn.Linear(cw, 1)
        in_width=4*cw if native else cw
        self.compress = (nn.Identity() if in_width == cfg.bottleneck else
                         nn.Linear(in_width, cfg.bottleneck, bias=False))
        if native:
            # Fixed bipolar role vectors. The table is tiny and is regenerated
            # from a local seed, independently of training RNG and sequence length.
            gen=torch.Generator().manual_seed(41713)
            roles=(torch.randint(0,2,(8,cw),generator=gen)*2-1).float()
            self.register_buffer('roles',roles,persistent=True)
        self.head = nn.Linear(cfg.bottleneck, cfg.cells * 4)
        # Keep the lexical projection in the original teacher dimensions. In the
        # enhanced model this costs 131072 extra MACs/parameters, not a new layer.
        self.lex_head = nn.Linear(cfg.width, cfg.cells)
        nn.init.normal_(self.emb.weight, std=.15)
        with torch.no_grad():
            self.emb.weight[cfg.pad_id].zero_()
            self.emb.weight[cfg.unk_id].zero_()
            if isinstance(self.pool,nn.Linear): self.pool.weight.zero_(); self.pool.bias.zero_()
            for layer in (self.input_mix,self.compress):
                if isinstance(layer,nn.Linear):
                    nn.init.orthogonal_(layer.weight)

        for head in (self.head, self.lex_head):
            nn.init.normal_(head.weight, std=1/math.sqrt(head.in_features))
            nn.init.zeros_(head.bias)

    @staticmethod
    def quant_units(x):
        # Fixed scale, quantization-aware training. Values are in int8 units;
        # STE preserves gradients of the original scale transform.
        x=x.float()*64.
        return x+(x.round().clamp(-127,127)-x).detach()

    def native_forward(self,ids):
        cfg=self.cfg
        mask=((ids!=cfg.pad_id)&(ids!=cfg.unk_id)).unsqueeze(-1)
        # Keep the fake-quantized lookup and integer-valued accumulation in
        # FP32 even during BF16 training; accumulation stays within exact FP32
        # integer range for the supported sequence budgets.
        with torch.autocast(device_type=ids.device.type,enabled=False):
            emb=self.emb(ids).float()*mask
            lex_sum=self.quant_units(emb).sum(1)
            lex=self.lex_head(F.normalize(lex_sum,dim=-1,eps=1e-8)*math.sqrt(cfg.width)).float()
            x=self.quant_units(self.input_mix(emb))*mask
            count=mask.sum(1).clamp_min(1).float()
            role=self.roles[torch.arange(ids.shape[1],device=ids.device)%8]
            base=x.sum(1)/(64.*count)
            position=(x*role).sum(1)/(64.*count)
            # Asymmetric permutations preserve direction: AB != BA in general.
            # Padding contributes zeros. Slicing handles one-token/empty inputs.
            adjacent=(x[:,1:]*torch.roll(x[:,:-1],1,dims=-1)).sum(1)/(1024.*count)
            skip=(x[:,2:]*torch.roll(x[:,:-2],17,dims=-1)).sum(1)/(1024.*count)
            pooled=torch.cat((base,position,adjacent,skip),-1)
            z=self.compress(pooled)
            z=F.normalize(z,dim=-1,eps=1e-8)*math.sqrt(cfg.bottleneck)
            raw=self.head(z).float().reshape(-1,4,cfg.cells)
            if cfg.anchor_mix:
                raw=torch.cat((raw[:,:1],raw[:,1:]+cfg.anchor_mix*raw[:,:1]),1)
            return torch.cat((raw[:,:1],lex[:,None],raw[:,1:]),1)

    def forward(self, ids):
        if self.cfg.architecture=='hdc_native': return self.native_forward(ids)
        mask = ((ids != self.cfg.pad_id) & (ids != self.cfg.unk_id)).unsqueeze(-1)
        x = self.emb(ids) * mask
        base = x.sum(1) / mask.sum(1).clamp_min(1)
        lex = self.lex_head(F.normalize(base.float(),dim=-1,eps=1e-8)*math.sqrt(self.cfg.width)).float()
        x = self.input_mix(x) * mask
        for layer in self.mixers:
            x = layer(x, mask)
        w = self.pool(x).float().masked_fill(~mask, -1e4).softmax(1) * mask
        w = w / w.sum(1, keepdim=True).clamp_min(1e-8)
        pooled = (x * w.to(x.dtype)).sum(1)
        z = self.compress(pooled)
        z = F.normalize(z.float(),dim=-1,eps=1e-8)*math.sqrt(self.cfg.bottleneck)
        raw = self.head(z).float().reshape(-1,4,self.cfg.cells)
        if self.cfg.anchor_mix:
            raw = torch.cat((raw[:,:1],raw[:,1:]+self.cfg.anchor_mix*raw[:,:1]),1)
        return torch.cat((raw[:,:1],lex[:,None],raw[:,1:]),1)

    def folded(self):
        cfg = ModelConfig(**{**asdict(self.cfg),'anchor_mix':0.0})
        with torch.random.fork_rng(devices=[]):
            result=MPHDC(cfg)
        result.load_state_dict({k:v.detach().cpu() for k,v in self.state_dict().items()})
        with torch.no_grad():
            w=result.head.weight.view(4,cfg.cells,cfg.bottleneck)
            b=result.head.bias.view(4,cfg.cells)
            w[1:].add_(w[:1]*self.cfg.anchor_mix)
            b[1:].add_(b[:1]*self.cfg.anchor_mix)
        return result.eval()


def binary_ste(logits):
    """Hard bipolar forward, smooth straight-through backward."""
    soft = torch.tanh(logits * 2.0)
    hard = torch.where(logits >= 0, 1.0, -1.0)
    return hard + (soft - soft.detach())


def pack_bits(logits):
    """[N,5,1024] -> [N,640] uint8, P1 contiguous then P2 etc."""
    b = (logits.detach().cpu().numpy() >= 0).astype(np.uint8)
    return np.packbits(b.reshape(len(b), -1), axis=1, bitorder='little')


POPCOUNT = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)


@dataclass(frozen=True)
class EncoderInfo:
    """Metadata separate from the model's state_dict. Preserve when editing."""
    query_len: int
    passage_len: int
    step: int | None = None
    training_version: int | None = None
    checkpoint_sha256: str | None = None
    tokenizer_sha256: str | None = None
    source: str | None = None


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def validate_config(cfg):
    if cfg.architecture not in ('hdc_native', 'legacy'):
        raise ValueError(f'Unsupported architecture: {cfg.architecture}')
    if cfg.planes != 5 or cfg.cells <= 0 or cfg.cells % 8:
        raise ValueError('Expected five planes and a positive byte-aligned cell count')
    if min(cfg.vocab_size, cfg.width, cfg.bottleneck) <= 0 or cfg.context_width < 0 or cfg.context_layers < 0:
        raise ValueError('Invalid model dimensions')
    if not (0 <= cfg.pad_id < cfg.vocab_size and 0 <= cfg.unk_id < cfg.vocab_size and cfg.pad_id != cfg.unk_id):
        raise ValueError('Invalid padding/unknown token IDs')
    if not math.isfinite(cfg.anchor_mix):
        raise ValueError('Invalid anchor_mix')


def validate_lengths(query_len, passage_len):
    # The original quantized FP32 binding sums are exact at typical budgets
    # (32/192). At most 1024 tokens keeps worst-case pair sums < 2**24.
    if not (1 <= query_len <= 1024 and 1 <= passage_len <= 1024):
        raise ValueError('Expected token budgets in [1, 1024] for native parity')


def load_tokenizer(path, cfg):
    from tokenizers import Tokenizer
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Missing matching tokenizer: {path}. Copy tokenizer.json from the original run directory.')
    tok = Tokenizer.from_file(str(path))
    if (tok.get_vocab_size() != cfg.vocab_size or tok.token_to_id('[PAD]') != cfg.pad_id
            or tok.token_to_id('[UNK]') != cfg.unk_id):
        raise ValueError('Tokenizer vocabulary or special-token IDs do not match checkpoint')
    tok.no_padding(); tok.no_truncation()
    return tok


def load_model(checkpoint, device='cpu', *, hash_file=False):
    """Return (MPHDC, EncoderInfo) from an explicit .pt file.

    Supports full training checkpoints and already-folded encoder exports.
    Does not fold the weights, so raw checkpoint parameter coordinates are
    preserved for WSP. Strict state_dict load; no unsafe pickle fallback.
    """
    path = Path(checkpoint)
    if not path.is_file():
        raise FileNotFoundError(f'Expected explicit checkpoint .pt file: {path}')
    state = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(state, dict) or not isinstance(state.get('config'), dict) or not isinstance(state.get('model'), dict):
        raise ValueError('Not an MP-HDC checkpoint: expected config and model mappings')
    cfg = ModelConfig(**state['config']); validate_config(cfg)
    args = state.get('args', {})
    if not isinstance(args, dict): args = {}
    query_len = state.get('query_len', args.get('query_len'))
    passage_len = state.get('passage_len', args.get('passage_len'))
    if query_len is None or passage_len is None:
        raise ValueError('Checkpoint lacks original query_len/passage_len; do not guess token budgets')
    query_len, passage_len = int(query_len), int(passage_len)
    validate_lengths(query_len, passage_len)
    # Do not change caller RNG when allocating the model before loading.
    with torch.random.fork_rng(devices=[]):
        model = MPHDC(cfg)
    model.load_state_dict(state['model'], strict=True)
    for name, tensor in model.state_dict().items():
        if not torch.isfinite(tensor).all().item():
            raise ValueError(f'Non-finite checkpoint tensor: {name}')
    info = EncoderInfo(query_len, passage_len, state.get('step'), state.get('training_version'),
                       file_sha256(path) if hash_file else None,
                       state.get('tokenizer_sha256'), str(path.resolve()))
    del state
    return model.to(device).eval(), info


def tokenize(tok, texts, max_len, device='cpu'):
    """Original tokenization: no specials, truncate, then remove unknown IDs."""
    if not texts: return torch.empty((0, 1), dtype=torch.long, device=device)
    tok.no_padding(); tok.enable_truncation(max_length=max_len)
    pad = tok.token_to_id('[PAD]'); unk = tok.token_to_id('[UNK]')
    enc = tok.encode_batch([x[:16000] for x in texts], add_special_tokens=False)
    rows = [[i for i in e.ids if i != unk] for e in enc]
    length = max(1, max(map(len, rows), default=0))
    return torch.tensor([r + [pad] * (length-len(r)) for r in rows], dtype=torch.long, device=device)


def _atomic_write(path, writer, overwrite=False):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite: raise FileExistsError(path)
    fd, tmp = tempfile.mkstemp(prefix=f'.{path.name}.', suffix='.tmp', dir=path.parent)
    os.close(fd)
    try:
        writer(Path(tmp))
        if path.exists() and not overwrite: raise FileExistsError(path)
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def save_encoder(model, output, info, tokenizer_path, *, fold=False, overwrite=False):
    """Write an inference-only PT, plus the matching tokenizer.json.

    Never overwrites the source checkpoint. By default preserves exact raw
    tensor coordinates. fold=True folds the P1 anchor once, as legacy exports
    did, and is intended for deployment only (not weight-space arithmetic).
    """
    out = Path(output); token_path = Path(tokenizer_path)
    if out.suffix.lower() != '.pt': raise ValueError('Output must be a .pt file')
    if info.source and out.resolve() == Path(info.source).resolve():
        raise ValueError('Refusing to overwrite the source checkpoint')
    validate_config(model.cfg); validate_lengths(info.query_len, info.passage_len)
    load_tokenizer(token_path, model.cfg)
    token_sha = file_sha256(token_path)
    if info.tokenizer_sha256 and info.tokenizer_sha256 != token_sha:
        raise ValueError('Tokenizer hash does not match checkpoint metadata')
    dest_token = out.parent / 'tokenizer.json'
    if dest_token.exists() and file_sha256(dest_token) != token_sha:
        raise ValueError(f'Output directory already contains a different tokenizer: {dest_token}')
    if out.exists() and not overwrite: raise FileExistsError(out)
    result = model.folded() if fold else model
    tensors = {k: v.detach().cpu().contiguous().clone() for k,v in result.state_dict().items()}
    if any(not torch.isfinite(v).all().item() for v in tensors.values()):
        raise ValueError('Cannot export non-finite weights')
    state = {'config': asdict(result.cfg), 'model': tensors, 'query_len': info.query_len,
             'passage_len': info.passage_len, 'step': info.step, 'training_version': info.training_version,
             'tokenizer_sha256': token_sha, 'source_checkpoint_sha256': info.checkpoint_sha256}
    if not dest_token.exists():
        _atomic_write(dest_token, lambda p: shutil.copyfile(token_path, p))
    _atomic_write(out, lambda p: torch.save(state, p), overwrite=overwrite)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd', required=True)
    inspect = sub.add_parser('inspect', help='Inspect weights and original token budgets')
    inspect.add_argument('checkpoint'); inspect.add_argument('--tokenizer')
    export = sub.add_parser('export', help='Export model-only PT and tokenizer')
    export.add_argument('checkpoint'); export.add_argument('output'); export.add_argument('--tokenizer')
    export.add_argument('--fold', action='store_true'); export.add_argument('--overwrite', action='store_true')
    args = p.parse_args(argv)
    torch.set_num_threads(1)
    model, info = load_model(args.checkpoint, hash_file=True)
    token_path = Path(args.tokenizer) if args.tokenizer else Path(args.checkpoint).parent/'tokenizer.json'
    if args.cmd == 'inspect':
        token_ok = False
        if token_path.is_file():
            load_tokenizer(token_path, model.cfg)
            if info.tokenizer_sha256 and file_sha256(token_path) != info.tokenizer_sha256:
                raise ValueError('Tokenizer hash mismatch')
            token_ok = True
        print(json.dumps({'config':asdict(model.cfg),'metadata':asdict(info),
                          'parameters':sum(p.numel() for p in model.parameters()),
                          'tensors':{n:list(t.shape) for n,t in model.state_dict().items()},
                          'tokenizer':str(token_path),'tokenizer_shape_and_ids_checked':token_ok},indent=2))
    else:
        print(save_encoder(model,args.output,info,token_path,fold=args.fold,overwrite=args.overwrite))


if __name__ == '__main__':
    main()
