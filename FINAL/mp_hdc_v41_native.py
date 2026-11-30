#!/usr/bin/env python3
"""MP-HDC V4.1 Native: quantization-aware HDC binding, offline Stella distillation, 5-plane search.
Prepare teacher: python mp_hdc_v41_native.py --prepare-teacher --trust-stella-code
Repair teacher: python mp_hdc_v41_native.py --repair-teacher-cache --trust-stella-code
Fresh run: python mp_hdc_v41_native.py
Encoder latency: python mp_hdc_v41_native.py --encoder-speed-test --minilm --minilm-int8
Preflight: python mp_hdc_v41_native.py --teacher-test --trust-stella-code
Resume: python mp_hdc_v41_native.py --resume
Data-only: python mp_hdc_v41_native.py --prepare-data
Benchmark: python mp_hdc_v41_native.py --benchmark --backend faiss
MiniLM reference: add --minilm to benchmark; no teacher required.
Dependencies: existing torch, numpy, datasets, requests, tokenizers, huggingface_hub,
safetensors, faiss-cpu, threadpoolctl, transformers==4.48.3 (compatible with Torch 2.5).
Stella custom repository code is pinned and requires explicit consent. Research datasets
have independent licenses; review before commercial use. Data budgets are upper bounds.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import sqlite3
import itertools
import time
from dataclasses import asdict, dataclass
from collections import Counter, OrderedDict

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


def hamming(a, b, planes=5, cells=1024):
    """Broadcast a and b packed vectors; return cumulative Hamming distance."""
    if not 1 <= planes <= 5 or cells % 8:
        raise ValueError('Invalid planes or cell width')
    size = planes * cells // 8
    return POPCOUNT[np.bitwise_xor(a[..., :size], b[..., :size])].sum(axis=-1, dtype=np.int32)


def binary_search(query, index, k=10, candidates=1000, cells=1024):
    """Illustrative two-stage packed search, not a native optimized ANN kernel."""
    if index.ndim != 2 or len(index) == 0 or k < 1:
        raise ValueError('Expected nonempty 2D index and k >= 1')
    k = min(k, len(index))
    n = min(len(index), max(k, candidates))
    coarse = hamming(query, index, 1, cells)
    ids = np.argpartition(coarse, n - 1)[:n] if n < len(index) else np.arange(len(index))
    final = hamming(query, index[ids], 5, cells)
    order = np.lexsort((ids, final))[:k]
    return ids[order], final[order]


# Dataset adapters: each batch stays in its original supervision type.
@dataclass
class Pair:
    a: str
    b: str
    targets: tuple[float, ...]  # NaN = plane is not supervised by this record


@dataclass
class Triplet:
    a: str
    p: str
    n: str = ''  # empty only for positive-only retrieval datasets


@dataclass
class Source:
    name: str
    task: str
    rows: list


NAN = float('nan')
LEXICAL = 'relbert/lexical_relation_classification'
NLI = 'sentence-transformers/all-nli'
PAWS = 'google-research-datasets/paws'
NQ = 'sentence-transformers/natural-questions'
MARCO = 'sentence-transformers/msmarco-msmarco-distilbert-base-tas-b'
SIMLEX = 'Yuti/SimLex-999'
STSB = 'sentence-transformers/stsb'
TRAINING_VERSION = 41
COUNTER = 'https://raw.githubusercontent.com/nmrksic/counter-fitting/master/linguistic_constraints/'
GLOVE = 'https://github.com/RaRe-Technologies/gensim-data/releases/download/glove-wiki-gigaword-100/glove-wiki-gigaword-100.gz'


def say(message):
    print(message, flush=True)


def download(url, dest):
    import requests
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_suffix(dest.suffix + '.part')
    for attempt in range(3):
        try:
            say(f'Downloading {url}')
            with requests.get(url, stream=True, timeout=(20, 120)) as r:
                r.raise_for_status()
                with tmp.open('wb') as f:
                    for block in r.iter_content(1024 * 1024):
                        f.write(block)
            if tmp.stat().st_size == 0:
                raise RuntimeError('Empty download')
            os.replace(tmp, dest)
            return dest
        except Exception:
            tmp.unlink(missing_ok=True)
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def load_public(repo, config, split, cache, limit=0, seed=42):
    """Use HF cache; fallback to official dataset-server parquet for legacy repos."""
    from datasets import load_dataset
    say(f'Loading {repo} / {config or "default"} / {split}')
    if repo == LEXICAL:
        # The original repo uses a legacy Python dataset script. Read its public
        # JSONL files directly, avoiding trust_remote_code and datasets 4.x issues.
        from urllib.parse import quote
        name = 'val' if split == 'validation' else split
        url = f'https://huggingface.co/datasets/{repo}/resolve/main/dataset/{quote(config, safe="")}/{name}.jsonl'
        path = download(url, cache / 'relbert' / config / (name + '.jsonl'))
        return load_dataset('json', data_files={'train':str(path)}, split='train', cache_dir=str(cache / 'hf'))
    try:
        ds = load_dataset(repo, config, split=split, cache_dir=str(cache / 'hf'))
    except Exception as original:
        import requests
        say(f'Normal loader failed ({type(original).__name__}); trying converted Parquet.')
        try:
            r = requests.get('https://datasets-server.huggingface.co/parquet',
                             params={'dataset': repo}, timeout=90)
            r.raise_for_status()
            entries = r.json()['parquet_files']
            files = [x['url'] for x in entries if x['split'] == split and
                     (config is None or x['config'] == config)]
            if not files:
                raise RuntimeError('No matching converted parquet files')
            ds = load_dataset('parquet', data_files={'train': files}, split='train',
                              cache_dir=str(cache / 'hf'))
        except Exception as fallback:
            raise RuntimeError(f'Cannot load {repo}/{config}/{split}: {original}; fallback: {fallback}') from fallback
    if limit and len(ds) > limit:
        ids = np.random.default_rng(seed).choice(len(ds), limit, replace=False)
        ds = ds.select(sorted(ids.tolist()))
    return ds


def lexical_target(relation):
    """Bipolar similarity targets, not binary match probabilities."""
    r = str(relation).lower().strip().replace('_', '').replace('-', '').replace(' ', '')
    if r in {'coord', 'coordinate', 'cohyponym', 'cohyponymy', 'cohyp', 'sibling'}:
        return (.70, .45, NAN, NAN, NAN)
    if r in {'hyper', 'hypo', 'hypernym', 'hypernymy', 'hyponym', 'hyponymy', 'isa', 'isatypeof'}:
        return (.65, .30, NAN, NAN, NAN)
    if r in {'syn', 'synonym', 'synonymy', 'synonymous', 'sim', 'similar', 'similarity'}:
        return (.75, .82, NAN, NAN, NAN)
    if r in {'ant', 'antonym', 'antonymy', 'antonymous', 'opposite', 'antonymsof', 'antonymof'}:
        return (NAN, .00, NAN, NAN, NAN)
    if r in {'attri', 'attr', 'attribute', 'hasproperty', 'property', 'hasattribute',
             'mero', 'meronym', 'meronymy', 'holo', 'holonymy', 'partof', 'part', 'haspart',
             'event', 'usedfor', 'capableof', 'madeof', 'hasmaterial', 'hasmember', 'memberof', 'hasa', 'entails', 'entailment'}:
        return (NAN, NAN, .55, NAN, NAN)
    if r in {'random', 'rand', 'unrelated', 'none', 'other', 'false', 'negative', 'no'} or r.startswith('random'):
        return (.00, .00, .00, NAN, NAN)
    return None  # do not silently mislabel unknown relationships


def valid_text(x):
    return isinstance(x, str) and bool(x.strip())


def read_lexical(ds, name):
    result = []
    skipped = Counter()
    for x in ds:
        a, b = x['head'], x['tail']
        relation = x['relation']
        if isinstance(relation, (int, np.integer)):
            feature = ds.features['relation']
            if hasattr(feature, 'int2str'):
                relation = feature.int2str(int(relation))
        target = lexical_target(relation)
        if target is None:
            skipped[str(relation)] += 1
            continue
        if valid_text(a) and valid_text(b) and a.casefold() != b.casefold():
            result.append(Pair(a, b, target))
    if skipped:
        say(f'{name}: ignored unsupported relation labels: {dict(skipped)}')
    return result


def read_counter(cache, limit, seed):
    result = []
    for filename, target in [('ppdb_synonyms.txt', (.75,.82,NAN,NAN,NAN)),
                             ('ppdb_antonyms.txt', (NAN,.0,NAN,NAN,NAN)),
                             ('wordnet_antonyms.txt', (NAN,.0,NAN,NAN,NAN))]:
        path = download(COUNTER + filename, cache / 'counter-fitting' / filename)
        # Reservoir sampling avoids loading large raw constraint lists into memory.
        rng = random.Random(seed)
        sample = []
        seen = 0
        with path.open(encoding='utf-8', errors='replace') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 2 or parts[0].casefold() == parts[1].casefold():
                    continue
                record = Pair(parts[0].replace('_',' '), parts[1].replace('_',' '), target)
                seen += 1
                if len(sample) < limit:
                    sample.append(record)
                else:
                    j = rng.randrange(seen)
                    if j < limit:
                        sample[j] = record
        if not sample:
            raise RuntimeError(f'No pairs parsed from {path}')
        say(f'{filename}: {len(sample):,} original labeled pairs')
        result.extend(sample)
    return result


def read_triplets(ds, anchor, positive, negative=None):
    result = []
    for x in ds:
        a, p = x[anchor], x[positive]
        n = x[negative] if negative else ''
        if valid_text(a) and valid_text(p) and (not negative or (valid_text(n) and p.strip().casefold() != n.strip().casefold())):
            result.append(Triplet(a, p, n))
    return result


def read_paws(ds):
    return [Pair(x['sentence1'], x['sentence2'], (NAN,NAN,NAN,.80 if int(x['label']) == 1 else .0,NAN))
            for x in ds if int(x['label']) in (0,1) and valid_text(x['sentence1']) and valid_text(x['sentence2'])]


def read_stsb(ds):
    result=[]
    for row in ds:
        a,b=row['sentence1'],row['sentence2']
        score=float(row['score'])
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError('Expected normalized STS-B scores in [0, 1].')
        if valid_text(a) and valid_text(b):
            # Unrelated text targets near-zero bipolar correlation, not -1.
            t=.90*score
            result.append(Pair(a,b,(NAN,t,NAN,t,NAN)))
    return result


def normalized(text):
    return ' '.join(text.casefold().split())


def pair_key(a,b):
    return tuple(sorted((normalized(a),normalized(b))))


def exclude_simlex_pairs(sources,cache):
    # Only use benchmark pair identities, never scores. Reduces direct lexical
    # supervision overlap; cannot guarantee that all pretraining is disjoint.
    try:
        ds=load_public(SIMLEX,None,'train',cache)
        blocked={pair_key(x['word1'],x['word2']) for x in ds}
    except Exception as e:
        say(f'WARNING: SimLex exact-pair exclusion unavailable: {e}')
        return
    for src in sources:
        if src.task=='lexical':
            before=len(src.rows)
            src.rows=[r for r in src.rows if pair_key(r.a,r.b) not in blocked]
            if not src.rows:
                raise RuntimeError(f'No training pairs remain in {src.name}')
            say(f'{src.name}: excluded {before-len(src.rows)} exact SimLex benchmark pairs.')


def query_holdout(rows):
    train, val = [], []
    for row in rows:
        h = hashlib.blake2b(' '.join(row.a.lower().split()).encode(), digest_size=8).digest()
        (val if int.from_bytes(h, 'little') % 50 == 0 else train).append(row)
    if not train or not val:
        raise RuntimeError('Too few retrieval records for query-group validation; increase --data-scale')
    return train, val


def original_datasets_for_training(args, cache):
    def get(repo, cfg, split='train', n=0):
        limit = max(1000, int(n * args.data_scale)) if n and split == 'train' else n
        return load_public(repo, cfg, split, cache, limit, args.seed)
    train, val = [], []
    def add(dst, name, task, rows):
        if not rows:
            raise RuntimeError(f'No usable records in {name}')
        dst.append(Source(name, task, rows))
        say(f'{name}: {len(rows):,} usable records')
    for cfg in ['BLESS','K&H+N','EVALution']:
        add(train, cfg, 'lexical', read_lexical(get(LEXICAL, cfg), cfg))
        add(val, cfg+'-validation', 'lexical', read_lexical(get(LEXICAL, cfg, 'validation'), cfg))
    add(train, 'Counter-Fitting', 'lexical', read_counter(cache, max(1000,int(40000*args.data_scale)), args.seed))
    add(train, 'AllNLI', 'nli', read_triplets(get(NLI, 'triplet', n=180000),'anchor','positive','negative'))
    add(val, 'AllNLI-validation', 'nli', read_triplets(get(NLI, 'triplet','dev',n=1500),'anchor','positive','negative'))
    add(train, 'PAWS', 'paws', read_paws(get(PAWS, 'labeled_final')))
    add(val, 'PAWS-validation', 'paws', read_paws(get(PAWS, 'labeled_final','validation',n=2000)))
    rows = read_triplets(get(NQ, 'pair', n=100000),'query','answer')
    a,b = query_holdout(rows)
    add(train, 'NaturalQuestions', 'retrieval', a)
    add(val, 'NaturalQuestions-holdout', 'retrieval', b)
    add(train,'STSB','sts',read_stsb(get(STSB,'default','train')))
    add(val,'STSB-validation','sts',read_stsb(get(STSB,'default','validation')))
    if not args.skip_msmarco:
        # Preserve the old holdout sampling and query-hash split for comparison.
        rows = read_triplets(get(MARCO,'triplet',n=300000),'query','positive','negative')
        a,b = query_holdout(rows)
        add(val, 'MSMARCO-holdout', 'retrieval', b)
        if args.skip_filtered_marco:
            say('WARNING: using the original unfiltered mined triplets for training.')
            add(train, 'MSMARCO', 'retrieval', a)
        else:
            # The publisher screened these negatives with a cross-encoder margin.
            # The same query hash excludes validation queries across both subsets.
            del a,b,rows
            rows=read_triplets(get(MARCO,'triplet-hard',n=300000),'query','positive','negative')
            a,b=query_holdout(rows)
            add(train,'MSMARCO-filtered','retrieval',a)
            add(val,'MSMARCO-filtered-holdout','retrieval',b)
    exclude_simlex_pairs(train,cache)
    return train, val


POTION_REPOS={'compact':'minishlab/potion-base-4M','enhanced':'minishlab/potion-base-8M','extended':'minishlab/potion-base-8M'}


def load_potion(variant, cache):
    """Use original unquantized table, with exact tokenizer-row alignment."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from tokenizers import Tokenizer
    repo=POTION_REPOS[variant]
    path=lambda f: hf_hub_download(repo, f, cache_dir=str(cache/'models'))
    tok=Tokenizer.from_file(path('tokenizer.json'))
    vocab=tok.get_vocab(); n=tok.get_vocab_size()
    if set(vocab.values())!=set(range(n)):
        raise RuntimeError('Non-contiguous Potion vocabulary; refusing unsafe row alignment.')
    pad=tok.token_to_id('[PAD]'); unk=tok.token_to_id('[UNK]')
    if pad is None or unk is None or pad==unk:
        raise RuntimeError('Expected distinct [PAD] and [UNK] token IDs.')
    tensors=load_file(path('model.safetensors'))
    width=128 if variant=='compact' else 256
    candidates=[(k,v) for k,v in tensors.items() if v.shape==(n,width) and v.is_floating_point()]
    if len(candidates)!=1:
        raise RuntimeError(f'Unexpected Potion tensor layout: {[(k,tuple(v.shape)) for k,v in tensors.items()]}')
    key,table=candidates[0]
    if len(tensors)!=1:
        raise RuntimeError('Expected the original unquantized Potion model with no separate token mapping/weights.')
    table=table.float().contiguous().clone()
    if not torch.isfinite(table).all() or float(table.square().mean())<=0:
        raise RuntimeError('Invalid pretrained table.')
    # Model2Vec excludes special/unknown tokens during mean pooling. Uniform
    # rescaling preserves cosine geometry and makes residual training stable.
    tok.no_padding(); tok.no_truncation()
    fingerprint=hashlib.sha256(tok.to_str().encode()+table.numpy().tobytes()).hexdigest()
    table[pad].zero_(); table[unk].zero_()
    table*=.15/table.square().mean().sqrt().clamp_min(1e-8)
    if variant=='extended':
        table=F.pad(table,(0,192))
        width=448
        cfg=ModelConfig(vocab_size=n,width=width,context_width=192,context_layers=3,bottleneck=256,pad_id=pad,unk_id=unk)
    else:
        cfg=ModelConfig(vocab_size=n,width=width,pad_id=pad,unk_id=unk)
    say(f'Loaded {repo}: {n:,} tokens x {width}, tensor {key}; fingerprint {fingerprint[:12]}')
    return tok,table,cfg,fingerprint


def tokenize(tok,texts,max_len,device):
    # No BOS/EOS: preserves the original Potion static pooling semantics.
    tok.no_padding(); tok.enable_truncation(max_length=max_len)
    pad=tok.token_to_id('[PAD]'); unk=tok.token_to_id('[UNK]')
    enc=tok.encode_batch([x[:16000] for x in texts],add_special_tokens=False)
    rows=[[i for i in e.ids if i!=unk] for e in enc]
    length=max(1,max(map(len,rows),default=0))
    return torch.tensor([r+[pad]*(length-len(r)) for r in rows],dtype=torch.long,device=device)


class StaticTeacher(nn.Module):
    def __init__(self,table,cfg):
        super().__init__(); self.cfg=cfg
        self.register_buffer('table',table.detach().clone(),persistent=False)
    @torch.no_grad()
    def forward(self,ids):
        mask=((ids!=self.cfg.pad_id)&(ids!=self.cfg.unk_id)).unsqueeze(-1)
        pooled=(F.embedding(ids,self.table)*mask).sum(1)/mask.sum(1).clamp_min(1)
        return F.normalize(pooled,dim=-1,eps=1e-8)


class CounterfitTeacher:
    """Optional published lexical vectors; never part of deployment.

    These vectors were optimized using the SimLex-999 benchmark in the original
    work. Enabling this teacher invalidates SimLex as an independent evaluation.
    Download the authors' plain-text ZIP; never load a remote pickle.
    """
    def __init__(self,sources,cache,device):
        import zipfile
        url='https://raw.githubusercontent.com/nmrksic/counter-fitting/master/word_vectors/counter-fitted-vectors.txt.zip'
        path=download(url,cache/'counter-fitting'/'counter-fitted-vectors.txt.zip')
        wanted={normalized(x) for src in sources if src.task=='lexical' for r in src.rows for x in (r.a,r.b)}
        vectors={}; dim=None
        with zipfile.ZipFile(path) as archive:
            names=[n for n in archive.namelist() if n.lower().endswith('counter-fitted-vectors.txt')]
            if len(names)!=1: raise RuntimeError('Unexpected counter-fitted vector ZIP layout.')
            with archive.open(names[0]) as f:
                for raw in f:
                    word,sep,rest=raw.decode('utf-8',errors='replace').strip().partition(' ')
                    word=normalized(word.replace('_',' '))
                    if not sep or word not in wanted: continue
                    vec=np.fromstring(rest,sep=' ',dtype=np.float32)
                    if not len(vec) or not np.isfinite(vec).all(): continue
                    if dim is None: dim=len(vec)
                    if len(vec)!=dim: continue
                    norm=np.linalg.norm(vec)
                    if norm>0: vectors[word]=vec/norm
        if not vectors: raise RuntimeError('No counter-fitted vectors match lexical training vocabulary.')
        self.ids={w:i+1 for i,w in enumerate(vectors)}
        self.table=torch.from_numpy(np.vstack([np.zeros(dim,np.float32),*vectors.values()])).to(device)
        say(f'Optional counter-fitted teacher: {len(vectors):,} matched lexical entries. SimLex-999 student test disabled due to benchmark tuning.')

    @torch.no_grad()
    def encode(self,texts):
        ids=torch.tensor([self.ids.get(normalized(t),0) for t in texts],device=self.table.device,dtype=torch.long)
        return self.table[ids]


def counterfit_loss(bits,teacher):
    target=angular_similarity(teacher); mask=offdiag_mask(teacher)
    lexical=bits[:,1]; sim=lexical@lexical.T/lexical.shape[-1]
    return ((sim-target).square()*mask).sum()/mask.sum().clamp_min(1)


class NativeBGEEmbeddings(nn.Module):
    def __init__(self,c):
        super().__init__(); h=c['hidden_size']
        self.word_embeddings=nn.Embedding(c['vocab_size'],h,padding_idx=c['pad_token_id'])
        self.position_embeddings=nn.Embedding(c['max_position_embeddings'],h)
        self.token_type_embeddings=nn.Embedding(c['type_vocab_size'],h)
        self.LayerNorm=nn.LayerNorm(h,eps=c['layer_norm_eps'])

    def forward(self,ids,types):
        positions=torch.arange(ids.shape[1],device=ids.device)
        return self.LayerNorm(self.word_embeddings(ids)+self.token_type_embeddings(types)+self.position_embeddings(positions))


class NativeBGESelfAttention(nn.Module):
    def __init__(self,c):
        super().__init__(); h=c['hidden_size']; self.heads=c['num_attention_heads']; self.dim=h//self.heads
        self.query=nn.Linear(h,h); self.key=nn.Linear(h,h); self.value=nn.Linear(h,h)

    def forward(self,x,mask):
        b,l,h=x.shape
        def split(proj): return proj(x).reshape(b,l,self.heads,self.dim).transpose(1,2)
        q,k,v=split(self.query),split(self.key),split(self.value)
        # Boolean SDPA mask: True means a key may participate in attention.
        z=F.scaled_dot_product_attention(q,k,v,attn_mask=mask[:,None,None,:],dropout_p=0.0)
        return z.transpose(1,2).reshape(b,l,h)


class NativeBGEOutput(nn.Module):
    def __init__(self,c,input_width):
        super().__init__(); h=c['hidden_size']
        self.dense=nn.Linear(input_width,h); self.LayerNorm=nn.LayerNorm(h,eps=c['layer_norm_eps'])

    def forward(self,x,residual): return self.LayerNorm(self.dense(x)+residual)


class NativeBGEAttention(nn.Module):
    def __init__(self,c):
        super().__init__(); self.self=NativeBGESelfAttention(c); self.output=NativeBGEOutput(c,c['hidden_size'])

    def forward(self,x,mask): return self.output(self.self(x,mask),x)


class NativeBGEIntermediate(nn.Module):
    def __init__(self,c):
        super().__init__(); self.dense=nn.Linear(c['hidden_size'],c['intermediate_size'])

    def forward(self,x): return F.gelu(self.dense(x),approximate='none')


class NativeBGELayer(nn.Module):
    def __init__(self,c):
        super().__init__(); self.attention=NativeBGEAttention(c)
        self.intermediate=NativeBGEIntermediate(c); self.output=NativeBGEOutput(c,c['intermediate_size'])

    def forward(self,x,mask):
        x=self.attention(x,mask)
        return self.output(self.intermediate(x),x)


class NativeBGEEncoder(nn.Module):
    def __init__(self,c):
        super().__init__(); self.layer=nn.ModuleList([NativeBGELayer(c) for _ in range(c['num_hidden_layers'])])

    def forward(self,x,mask):
        for layer in self.layer: x=layer(x,mask)
        return x


class NativeBGE(nn.Module):
    """Inference-only BERT encoder for the published BGE-base-en-v1.5 weights.

    Matches absolute-position BERT with post-LayerNorm, exact GELU, masked
    self-attention, and no dropout. BGE uses final hidden-state CLS pooling,
    so the unused BERT pooler is deliberately not instantiated. This teacher
    never participates in deployment or in the student's optimizer.
    """
    def __init__(self,c):
        super().__init__()
        if (c.get('model_type')!='bert' or c.get('hidden_act')!='gelu' or
            c.get('position_embedding_type','absolute')!='absolute' or
            c.get('is_decoder',False) or c.get('add_cross_attention',False) or
            c['hidden_size']%c['num_attention_heads']):
            raise ValueError('Unsupported BGE configuration; refusing an approximate teacher.')
        self.embeddings=NativeBGEEmbeddings(c); self.encoder=NativeBGEEncoder(c)

    def forward(self,ids,mask,types):
        return self.encoder(self.embeddings(ids,types),mask.bool())

    @classmethod
    def from_safetensors(cls,config,path,device):
        from safetensors import safe_open
        # Meta initialization avoids a redundant 438 MB random tensor allocation.
        # assign=True is available in PyTorch 2.5.1. Every used tensor is mandatory.
        with torch.device('meta'): model=cls(config)
        with safe_open(str(path),framework='pt',device='cpu') as f:
            available=set(f.keys()); state={}; used=set()
            for name,expected in model.state_dict().items():
                choices=[k for k in (name,'bert.'+name,'model.'+name,'model.bert.'+name) if k in available]
                if len(choices)!=1: raise RuntimeError(f'BGE checkpoint: missing or ambiguous tensor {name}: {choices}')
                key=choices[0]; tensor=f.get_tensor(key)
                if tensor.shape!=expected.shape or not tensor.is_floating_point():
                    raise RuntimeError(f'BGE checkpoint: invalid shape or dtype for {key}: {tuple(tensor.shape)} {tensor.dtype}')
                state[name]=tensor; used.add(key)
            # Fail closed on unexpected encoder weights; only unused pooler and
            # legacy position/token-type buffers may be ignored.
            unused=available-used
            ignored=lambda k: k.endswith(('embeddings.position_ids','embeddings.token_type_ids','pooler.dense.weight','pooler.dense.bias'))
            if any(not ignored(k) for k in unused):
                raise RuntimeError(f'Unexpected BGE tensors: {sorted(k for k in unused if not ignored(k))}')
            model.load_state_dict(state,strict=True,assign=True)
        model.requires_grad_(False).eval()
        return model.to(device=device,dtype=torch.float16 if device.type=='cuda' else torch.float32)


class BGETeacher:
    """Training-only native-PyTorch BGE; no transformers dependency."""
    def __init__(self,args,cache,device):
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer
        self.device=device_for(args.teacher_device) if args.teacher_device!='auto' else device
        self.repo='BAAI/bge-base-en-v1.5'
        path=lambda filename: hf_hub_download(self.repo,filename,cache_dir=str(cache/'models'))
        config=json.loads(Path(path('config.json')).read_text(encoding='utf-8'))
        self.tok=Tokenizer.from_file(path('tokenizer.json'))
        self.pad=self.tok.token_to_id('[PAD]'); self.cls=self.tok.token_to_id('[CLS]'); self.sep=self.tok.token_to_id('[SEP]')
        if (self.pad!=config['pad_token_id'] or self.cls is None or self.sep is None or
            self.tok.get_vocab_size()!=config['vocab_size']):
            raise RuntimeError('BGE tokenizer and checkpoint vocabulary do not match.')
        self.tok.no_padding(); self.tok.no_truncation()
        probe=self.tok.encode('semantic meaning',add_special_tokens=True).ids
        if not probe or probe[0]!=self.cls or probe[-1]!=self.sep:
            raise RuntimeError('BGE tokenizer is missing expected BERT special-token processing.')
        self.max_positions=config['max_position_embeddings']
        self.model=NativeBGE.from_safetensors(config,path('model.safetensors'),self.device)
        self.cache=OrderedDict(); self.capacity=args.teacher_cache; self.batch=args.teacher_batch
        say(f'Training-only native PyTorch BGE teacher on {self.device}; torch {torch.__version__}; cache {self.capacity:,} texts')

    @torch.no_grad()
    def _encode_batch(self,texts,maxlen):
        self.tok.enable_truncation(max_length=max(2,min(self.max_positions,maxlen+16)))
        self.tok.enable_padding(direction='right',pad_id=self.pad,pad_type_id=0,pad_token='[PAD]')
        enc=self.tok.encode_batch(texts,add_special_tokens=True)
        ids=torch.tensor([e.ids for e in enc],device=self.device,dtype=torch.long)
        mask=torch.tensor([e.attention_mask for e in enc],device=self.device,dtype=torch.bool)
        types=torch.tensor([e.type_ids for e in enc],device=self.device,dtype=torch.long)
        if not bool((ids[:,0]==self.cls).all()): raise RuntimeError('BGE requires CLS as first token.')
        return F.normalize(self.model(ids,mask,types)[:,0].float(),dim=-1).cpu().half()

    @torch.no_grad()
    def encode(self,texts,lengths,query_flags,device):
        keys=[(t,int(l),bool(q)) for t,l,q in zip(texts,lengths,query_flags)]
        found={}; missing=[]
        for k in dict.fromkeys(keys):
            if k in self.cache:
                found[k]=self.cache[k]; self.cache.move_to_end(k)
            else: missing.append(k)
        for maxlen in sorted({k[1] for k in missing}):
            group=[k for k in missing if k[1]==maxlen]
            for start in range(0,len(group),self.batch):
                chunk=group[start:start+self.batch]
                text=[('Represent this sentence for searching relevant passages: '+k[0]) if k[2] else k[0] for k in chunk]
                vec=self._encode_batch(text,maxlen)
                if not torch.isfinite(vec).all(): raise FloatingPointError('Nonfinite BGE teacher embedding.')
                for k,v in zip(chunk,vec):
                    found[k]=v.clone()
                    if self.capacity:
                        self.cache[k]=found[k]
                        if len(self.cache)>self.capacity: self.cache.popitem(last=False)
        return F.normalize(torch.stack([found[k] for k in keys]).to(device,dtype=torch.float32),dim=-1)

# Training: the actual forward similarities are bipolar/Hamming-equivalent.
def regularize(logits, bits):
    balance = bits.mean(dim=0).square().mean()
    stable = F.relu(.30 - logits.abs()).square().mean()
    # Prevent five positions of the same cell from becoming copies.
    centered = bits - bits.mean(0,keepdim=True)
    norm = (centered.square().mean(0) + 1e-4).sqrt()
    correlations = []
    for p in range(1,bits.shape[1]):
        corr = (centered[:,0] * centered[:,p]).mean(0) / (norm[0]*norm[p])
        correlations.append(F.relu(corr.abs() - .45).square().mean())
    redundancy = torch.stack(correlations).mean() if correlations else logits.new_zeros(())
    return .02*balance + .01*stable + .01*redundancy


def pair_loss(a,b,targets,task='lexical'):
    similarity=(a*b).mean(-1)
    valid=torch.isfinite(targets)
    target=torch.nan_to_num(targets,nan=0.0)
    if task=='paws':
        # Same topic is allowed on other planes. P4 must discriminate equivalence.
        labels=target[:,3]>.15
        score=similarity[:,3]
        error=torch.where(labels,F.relu(.80-score),F.relu(score-.35))
        # Balance the class contributions even in a skewed batch.
        pos=(error*labels).sum()/labels.sum().clamp_min(1)
        neg=(error*~labels).sum()/(~labels).sum().clamp_min(1)
        count=labels.any().float()+(~labels).any().float()
        return 2.0*(pos+neg)/count.clamp_min(1)
    # Unlike V1, positive relationships are graded, not merely lower bounds.
    # The existing lexical relation labels are heuristic targets, not human scores.
    error=F.smooth_l1_loss(similarity,target,reduction='none',beta=.20)
    loss=(error*valid).sum()/valid.sum().clamp_min(1)
    if task=='sts':
        # Human similarity scores also supervise the final cumulative code.
        loss=loss+.35*F.smooth_l1_loss(similarity.mean(1),target[:,3],beta=.20)
    return loss


def duplicate_mask(rows,device):
    anchors=[normalized(r.a) for r in rows]
    positives=[normalized(r.p) for r in rows]
    return torch.tensor([[i != j and (anchors[i]==anchors[j] or positives[i]==positives[j])
                          for j in range(len(rows))] for i in range(len(rows))],device=device,dtype=torch.bool)


def valid_hard_negatives(rows,device):
    # A passage known to be a positive for the same query in this batch
    # is not a reliable hard negative. Ignore it in both retrieval objectives.
    positives={}
    for r in rows:
        positives.setdefault(normalized(r.a),set()).add(normalized(r.p))
    return torch.tensor([bool(r.n) and normalized(r.n) not in positives[normalized(r.a)]
                         for r in rows],device=device,dtype=torch.bool)


def hard_margin_loss(a,p,n,valid,margin=.15):
    # Bipolar similarity s = 1 - 2*d_H/D. A .15 similarity margin is
    # a normalized Hamming-distance margin of .075 (7.5% of the bits).
    ap=(a*p).mean(-1)
    an=(a*n).mean(-1)
    denominators=torch.arange(1,a.shape[1]+1,device=a.device)
    gap=(ap-an).cumsum(1)/denominators
    weights=a.new_tensor([.10,.10,.10,.25,.45])
    penalty=(F.relu(margin-gap)*weights).sum(1)
    # Direct pressure on the final relevance plane, in addition to prefixes.
    penalty=penalty+.25*F.relu(margin-(ap[:,4]-an[:,4]))
    return (penalty*valid).sum()/valid.sum().clamp_min(1)


def retrieval_loss(a,p,n,rows,margin=.15,margin_weight=2.0):
    b,planes,cells=a.shape
    scores=torch.bmm(a.transpose(0,1),p.transpose(0,1).transpose(1,2))/cells
    scores=scores.cumsum(0)/torch.arange(1,planes+1,device=a.device).view(-1,1,1)
    scores=scores.masked_fill(duplicate_mask(rows,a.device).unsqueeze(0),-1e4)
    hard=a.new_zeros(())
    if n is not None:
        valid=valid_hard_negatives(rows,a.device)
        negative=(a*n).mean(-1).cumsum(1)/torch.arange(1,planes+1,device=a.device)
        negative=negative.masked_fill(~valid[:,None],-1e4)
        scores=torch.cat((scores,negative.T.unsqueeze(-1)),dim=-1)
        hard=hard_margin_loss(a,p,n,valid,margin)
    weights=a.new_tensor([.25,.15,.10,.10,.40])
    labels=torch.arange(b,device=a.device)
    # Keep the progressive in-batch objective; add an explicit per-query margin.
    return sum(weights[i]*F.cross_entropy(scores[i]/.08,labels) for i in range(planes))+margin_weight*hard


def nli_loss(a,p,n):
    # Contradictory statements are not necessarily topically irrelevant.
    # Concentrate the explicit contradiction margin on contextual plane P4.
    ap = (a*p).mean(-1)
    an = (a*n).mean(-1)
    margin = F.relu(.35-ap[:,3]+an[:,3]).mean()
    full = F.relu(.12-ap.mean(1)+an.mean(1)).mean()
    return margin + .35*full + .25*F.relu(.50-ap[:,3]).mean()


def angular_similarity(teacher):
    # For random hyperplanes E[bipolar similarity] = 1 - 2*angle/pi.
    cosine=(teacher.float()@teacher.float().T).clamp(-1+1e-6,1-1e-6)
    return 1-2*torch.acos(cosine)/math.pi


def offdiag_mask(teacher):
    good=teacher.float().norm(dim=-1)>1e-7
    return good[:,None]&good[None,:]&~torch.eye(len(teacher),device=teacher.device,dtype=torch.bool)


def geometry_loss(bits,teacher,task,paired_count=None):
    """Preserve angular geometry and neighbor rankings from the frozen table.

    Static P2 gets a strong independent geometry target. P1 and full prefixes
    also receive a weaker target, except contextual tasks where the teacher
    cannot distinguish word order. All target computations are training-only.
    """
    target=angular_similarity(teacher); mask=offdiag_mask(teacher)
    sim=torch.bmm(bits.transpose(0,1),bits.transpose(0,1).transpose(1,2))/bits.shape[-1]
    cum=sim.cumsum(0)/torch.arange(1,6,device=bits.device)[:,None,None]
    def mse(s):
        errors=(s-target).square()
        loss=(errors*mask).sum()/mask.sum().clamp_min(1)
        # All-pairs loss is dominated by unrelated examples. Keep the actual
        # lexical/sentence training pairs visible as a separate geometry term.
        if paired_count and task in ('lexical','sts'):
            i=torch.arange(paired_count,device=bits.device); j=i+paired_count
            loss=.70*loss+.30*(errors[i,j]*mask[i,j]).sum()/mask[i,j].sum().clamp_min(1)
        return loss
    if task in ('paws','nli'):
        return mse(sim[1])
    return .50*mse(sim[1])+.20*mse(sim[0])+.10*mse(cum[1])+.20*mse((sim[0]+sim[1]+sim[2]+sim[4])/4)


def ranking_distill(bits,teacher,task):
    """Match contextual teacher rankings (not raw BGE cosine calibration)."""
    t=teacher.float()@teacher.float().T
    mask=offdiag_mask(teacher)
    eligible=mask.sum(1)>=2
    if not bool(eligible.any()): return bits.sum()*0
    # Use only contextual planes; do not overwrite the protected lexical path.
    active=torch.cat((bits[:,:1],bits[:,2:]),1)
    s=torch.bmm(active.transpose(0,1),active.transpose(0,1).transpose(1,2))/bits.shape[-1]
    s=s.cumsum(0)/torch.arange(1,5,device=bits.device)[:,None,None]
    t=t[eligible].masked_fill(~mask[eligible],-1e4)/.06
    prob=t.softmax(-1)
    out=0.
    for idx,w in ((0,.30),(3,.70)):
        pred=s[idx,eligible].masked_fill(~mask[eligible],-1e4)/.10
        out=out+w*F.kl_div(pred.log_softmax(-1),prob,reduction='batchmean')
    return out


def protected(bits):
    # Retrieval and compositional objectives can see P2's value, but cannot
    # update the lexical projection through that plane.
    return torch.cat((bits[:,:1],bits[:,1:2].detach(),bits[:,2:]),1)


def run_batch_v3(model,tok,source,rows,device,args,static,bge,step,amp,phase,lexical_teacher=None):
    is_pair=isinstance(rows[0],Pair); nrows=len(rows)
    retrieval=source.task=='retrieval'
    if is_pair:
        maxlen=args.query_len if source.task=='lexical' else args.passage_len
        texts=[r.a for r in rows]+[r.b for r in rows]
        groups=[(texts,maxlen,False)]
    else:
        docs=[r.p for r in rows]+([r.n for r in rows] if rows[0].n else [])
        groups=[([r.a for r in rows],args.query_len if retrieval else args.passage_len,retrieval),
                (docs,args.passage_len,False)]
    logits=[]; teacher=[]; alltexts=[]; lengths=[]; qflags=[]
    for texts,length,queryflag in groups:
        ids=tokenize(tok,texts,length,device)
        with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=amp):
            logits.append(model(ids))
        teacher.append(static(ids))
        alltexts.extend(texts); lengths.extend([length]*len(texts)); qflags.extend([queryflag]*len(texts))
    logits=torch.cat(logits); teacher=torch.cat(teacher); bits=binary_ste(logits)
    supervised=protected(bits) if source.task in ('retrieval','nli','paws') else bits
    a=supervised[:nrows]; p=supervised[nrows:2*nrows]
    if is_pair:
        target=torch.tensor([r.targets for r in rows],device=device,dtype=torch.float32)
        if source.task=='lexical':
            # Heuristic relation targets should refine, not replace, geometry.
            main=.35*pair_loss(a,p,target,'lexical')
        else: main=pair_loss(a,p,target,source.task)
        if source.task=='paws':
            # Smooth auxiliary uses the same P4 logits, not another inference head.
            # Label supervision, not the teacher, determines PAWS distinctions.
            u=F.normalize(torch.tanh(2*logits[:nrows,3]),dim=-1,eps=1e-8)
            v=F.normalize(torch.tanh(2*logits[nrows:2*nrows,3]),dim=-1,eps=1e-8)
            sim=(u*v).sum(-1); positive=target[:,3]>.15
            err=torch.where(positive,F.relu(.80-sim),F.relu(sim-.35))
            pos=(err*positive).sum()/positive.sum().clamp_min(1)
            neg=(err*~positive).sum()/(~positive).sum().clamp_min(1)
            soft=(pos+neg)/(positive.any().float()+(~positive).any().float()).clamp_min(1)
            main=getattr(args,'paws_weight',2.)*main+getattr(args,'paws_soft_weight',.5)*soft
    else:
        n=supervised[2*nrows:] if rows[0].n else None
        main=retrieval_loss(a,p,n,rows,args.hard_margin,args.hard_margin_weight) if retrieval else nli_loss(a,p,n)
    geom=geometry_loss(bits,teacher,source.task,nrows)
    # Geometry-first warmup; lower pressure after retrieval specialization.
    geom_weight=args.geometry_weight*(2.0 if phase==0 else 1.0)
    main_weight=.15 if phase==0 else 1.
    kd=bits.sum()*0.
    if bge is not None and phase>0 and source.task not in ('lexical','paws') and step%args.bge_every==0:
        contextual=bge.encode(alltexts,lengths,qflags,device)
        kd=ranking_distill(bits,contextual,source.task)
    word_kd=bits.sum()*0.
    if lexical_teacher is not None and source.task=='lexical':
        word_kd=counterfit_loss(bits,lexical_teacher.encode(alltexts))
    loss=main_weight*main+geom_weight*geom+args.bge_weight*kd+word_kd+regularize(logits,bits)
    return loss,{'task':float(main.detach()),'geometry':float(geom.detach()),'bge':float(kd.detach()),'word_kd':float(word_kd.detach())}

@torch.inference_mode()
def encode_logits(model,tok,texts,device,maxlen=128,batch=128):
    model.eval()
    output = []
    for i in range(0,len(texts),batch):
        output.append(model(tokenize(tok,texts[i:i+batch],maxlen,device)).cpu())
    return torch.cat(output)


def rank_values(x):
    x = np.asarray(x)
    order = np.argsort(x,kind='stable')
    ranks = np.empty(len(x),dtype=float)
    start = 0
    while start < len(x):
        end = start + 1
        while end < len(x) and x[order[end]] == x[order[start]]:
            end += 1
        ranks[order[start:end]] = (start+end-1)/2
        start=end
    return ranks


def spearman(a,b):
    a,b = rank_values(a),rank_values(b)
    return float(np.corrcoef(a,b)[0,1]) if a.std() and b.std() else 0.0


def balanced_accuracy(scores,labels,threshold):
    scores,labels=np.asarray(scores),np.asarray(labels,dtype=bool)
    if not labels.any() or not (~labels).any():
        return None
    return float(((scores[labels]>=threshold).mean()+(scores[~labels]<threshold).mean())/2)


def roc_auc(scores,labels):
    labels=np.asarray(labels,dtype=bool)
    n=int(labels.sum()); m=len(labels)-n
    if not n or not m:
        return None
    ranks=rank_values(scores)
    return float((ranks[labels].sum()-n*(n-1)/2)/(n*m))


def calibrate_threshold(scores,labels):
    values=np.unique(scores)
    if balanced_accuracy(scores,labels,0) is None:
        return None
    cuts=np.r_[values[0]-1e-6,(values[:-1]+values[1:])/2,values[-1]+1e-6]
    # Tie break toward the midpoint of the bipolar similarity range.
    return float(max(cuts,key=lambda t:(balanced_accuracy(scores,labels,t),-abs(t))))


def paws_metrics(rows,sim,target):
    label=target[:,3]>.15
    scores=sim[:,3]
    # Calibration and evaluation use disjoint unordered text-pair groups.
    cal=np.array([int.from_bytes(hashlib.blake2b(repr(pair_key(r.a,r.b)).encode(),digest_size=8).digest(),'little')%2==0 for r in rows])
    threshold=calibrate_threshold(scores[cal],label[cal]) if cal.any() else None
    return {'p4_mean_positive':float(scores[label].mean()) if label.any() else None,
            'p4_mean_negative':float(scores[~label].mean()) if (~label).any() else None,
            'p4_balanced_accuracy_at_0.4':balanced_accuracy(scores,label,.4),
            'p4_roc_auc':roc_auc(scores,label),
            'p4_calibrated_threshold':threshold,
            'p4_balanced_accuracy_calibrated':balanced_accuracy(scores[~cal],label[~cal],threshold) if threshold is not None else None,
            'calibration_count':int(cal.sum()),'calibrated_eval_count':int((~cal).sum())}


@torch.inference_mode()
def evaluate(model,tok,sources,device,args):
    model.eval()
    report = {}
    for src in sources:
        if src.task=='word_eval':
            score=eval_word_relatedness(model,tok,src,device,args)
            report[src.name]=score; say(f'Validation {src.name}: {json.dumps(score)}'); continue
        rows = src.rows if src.task=='sts' or len(src.rows)<=args.eval_samples else random.Random(args.seed).sample(src.rows,args.eval_samples)
        if isinstance(rows[0],Pair):
            a = pack_bits(encode_logits(model,tok,[r.a for r in rows],device,args.passage_len))
            b = pack_bits(encode_logits(model,tok,[r.b for r in rows],device,args.passage_len))
            diff = POPCOUNT[np.bitwise_xor(a,b)].reshape(len(rows),5,-1).sum(-1)
            sim = 1 - 2*diff/model.cfg.cells
            target = np.array([r.targets for r in rows])
            valid = np.isfinite(target)
            score = {'supervised_plane_mae': float(np.abs(sim[valid]-target[valid]).mean())}
            if src.task=='paws':
                score.update(paws_metrics(rows,sim,target))
            if src.task=='sts':
                score.update({f'p{i}_spearman':spearman(-hamming(a,b,i),target[:,3]) for i in range(1,6)})
                score['p2_only_spearman']=spearman(sim[:,1],target[:,3])
        else:
            q = pack_bits(encode_logits(model,tok,[r.a for r in rows],device,args.query_len if src.task=='retrieval' else args.passage_len))
            p = pack_bits(encode_logits(model,tok,[r.p for r in rows],device,args.passage_len))
            score = {}
            if rows[0].n:
                n = pack_bits(encode_logits(model,tok,[r.n for r in rows],device,args.passage_len))
                for plane in [1,2,3,4,5]:
                    ap,an = hamming(q,p,plane),hamming(q,n,plane)
                    score[f'p{plane}_triplet_win'] = float(((ap<an)+.5*(ap==an)).mean())
                    score[f'p{plane}_mean_normalized_margin'] = float((2*(an-ap)/(plane*model.cfg.cells)).mean())
            # Fixed sampled candidate pool; not a full-corpus retrieval benchmark.
            if src.task=='retrieval':
                # Use the same positive-only sampled pool as V1, and separately
                # measure hard-negative ordering. Neither is full-corpus MRR.
                rr=[[] for _ in range(5)]
                hard_rr=[[] for _ in range(5)]
                own_neg=valid_hard_negatives(rows,torch.device('cpu')).numpy() if rows[0].n else None
                recalls=[]
                ids=np.arange(len(rows))
                qa=np.array([r.a for r in rows],dtype=object)
                pa=np.array([r.p for r in rows],dtype=object)
                pool_normalized={normalized(r.p) for r in rows}
                k=min(10,len(rows)); c=min(100,len(rows))
                for i in range(len(rows)):
                    good=(qa==qa[i])|(pa==pa[i])
                    # One XOR per document, then accumulate plane distances.
                    per=POPCOUNT[np.bitwise_xor(q[i],p)].reshape(len(rows),5,-1).sum(-1,dtype=np.int32)
                    distances=per.cumsum(1)
                    for plane in range(5):
                        d=distances[:,plane]
                        best=d[good].min(); bad=d[~good]
                        rank=1+int((bad<best).sum())+.5*int((bad==best).sum())
                        rr[plane].append(1/rank)
                        if own_neg is not None and own_neg[i]:
                            # Add the paired hard negative to the positive-only pool,
                            # unless already present as a known positive or a pool item.
                            neg_text=normalized(rows[i].n)
                            if neg_text not in pool_normalized:
                                nd=int(hamming(q[i],n[i],plane+1))
                                rank+=float(nd<best)+.5*float(nd==best)
                            hard_rr[plane].append(1/rank)
                    first=np.lexsort((ids,distances[:,0]))[:c]
                    full=np.lexsort((ids,distances[:,4]))[:k]
                    recalls.append(np.isin(full,first).mean())
                for plane in range(5):
                    score[f'p{plane+1}_sampled_mrr']=float(np.mean(rr[plane]))
                    if hard_rr[plane]: score[f'p{plane+1}_sampled_mrr_with_own_negative']=float(np.mean(hard_rr[plane]))
                score['p1_full_top10_recall_at100_sampled']=float(np.mean(recalls))
                score['sampled_pool_rows']=len(rows)
        report[src.name] = score
        say(f'Validation {src.name}: {json.dumps(score)}')
    return report


def external_eval(model,tok,cache,device,args):
    report={}
    # Never use these scores/splits for optimization or checkpoint selection.
    specs=[(SIMLEX,None,'train','word1','word2','similarity'),
           (STSB,'default','test','sentence1','sentence2','score')]
    for repo,cfg,split,left,right,label in specs:
        if repo==SIMLEX and getattr(args,'counterfit_teacher',False):
            report[repo]={'skipped':'Counter-fitted teacher was tuned on SimLex-999; not independent.'}
            say(f'External {repo}: skipped (counter-fitted teacher benchmark exposure).'); continue
        try:
            ds=load_public(repo,cfg,split,cache)
            a=pack_bits(encode_logits(model,tok,list(ds[left]),device,args.passage_len))
            b=pack_bits(encode_logits(model,tok,list(ds[right]),device,args.passage_len))
            report[repo]={f'p{i}_spearman':spearman(-hamming(a,b,i),ds[label]) for i in range(1,6)}
            report[repo]['p2_only_spearman']=spearman(hamming(a,b,1)-hamming(a,b,2),ds[label])
            say(f'External {repo}: {json.dumps(report[repo])}')
        except Exception as e:
            say(f'External evaluation unavailable for {repo}: {e}')
            report[repo]={'error':str(e)}
    return report


def atomic_save(obj,path):
    tmp=path.with_suffix(path.suffix+'.tmp')
    torch.save(obj,tmp)
    os.replace(tmp,path)


def save_checkpoint(path,model,opt,scheduler,step,rng,args):
    atomic_save({'training_version':TRAINING_VERSION,'config':asdict(model.cfg),'model':model.state_dict(),
                 'optimizer':opt.state_dict(),'scheduler':scheduler.state_dict(),'step':step,
                 'rng':rng.getstate(),'torch_rng':torch.get_rng_state(),
                 'cuda_rng':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                 'args':{k:v for k,v in vars(args).items() if not k.startswith('_')}},path)


def export(model,out,args,filename='encoder.pt',step=None):
    folded=model.folded()
    atomic_save({'config':asdict(folded.cfg),'model':folded.state_dict(),
                 'query_len':args.query_len,'passage_len':args.passage_len,'step':step,'training_version':TRAINING_VERSION},out/filename)
    (out/'index_format.json').write_text(json.dumps({'planes':5,'cells':model.cfg.cells,
        'vector_bits':5*model.cfg.cells,'vector_bytes':5*model.cfg.cells//8,
        'layout':'plane-major','bitorder':'little','metric':'Hamming','pad_id':model.cfg.pad_id,'unk_id':model.cfg.unk_id},indent=2))


def curriculum_phase(progress):
    return 0 if progress<.12 else (1 if progress<.30 else (2 if progress<.75 else 3))


def original_choose_batch(sources,rng,progress,batch_size):
    phase=curriculum_phase(progress)
    mixtures=[{'lexical':.48,'paws':.02,'nli':.08,'sts':.22,'retrieval':.20},
              {'lexical':.20,'paws':.20,'nli':.25,'sts':.20,'retrieval':.15},
              {'lexical':.15,'paws':.15,'nli':.12,'sts':.13,'retrieval':.45},
              {'lexical':.18,'paws':.18,'nli':.13,'sts':.15,'retrieval':.36}]
    weights=mixtures[phase]
    tasks=[t for t in weights if any(s.task==t for s in sources)]
    task=rng.choices(tasks,weights=[weights[t] for t in tasks])[0]
    eligible=[s for s in sources if s.task==task]
    w=[3 if s.name.startswith('MSMARCO') else (2 if s.name=='Counter-Fitting' else 1) for s in eligible]
    src=rng.choices(eligible,weights=w)[0]
    return src,rng.sample(src.rows,min(batch_size,len(src.rows)))


def device_for(arg):
    if arg=='auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if arg=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; install an appropriate PyTorch build.')
    return torch.device(arg)


def legacy_lr_schedule(steps, lr, warmup):
    return {'kind':'legacy','end':steps,'peak':lr,
            'warmup':min(warmup,max(1,steps//10))}


def scheduled_lr(schedule, i):
    peak, warmup, end = schedule['peak'], schedule['warmup'], schedule['end']
    if schedule['kind'] in ('legacy','long'):
        if i<warmup:
            return peak*max(.01,(i+1)/warmup)
        progress=min(1,max(0,(i-warmup)/max(1,end-warmup)))
    else:
        start=schedule['start']
        if i<start+warmup:
            progress=min(1,max(0,(i-start)/max(1,warmup)))
            return schedule['start_lr']+(peak-schedule['start_lr'])*progress
        progress=min(1,max(0,(i-start-warmup)/max(1,end-start-warmup)))
    return peak*(.1+.9*.5*(1+math.cos(math.pi*progress)))


def backup_run(out, step):
    # Keep the original model, vocabulary, optimizer and evaluation results.
    dest=out/f'backup_step_{step:06d}'
    suffix=1
    while dest.exists():
        dest=out/f'backup_step_{step:06d}_{suffix}'
        suffix+=1
    dest.mkdir()
    for name in ('checkpoint.pt','best_checkpoint.pt','encoder.pt','encoder_latest.pt','tokenizer.json','index_format.json','validation.json','validation_latest.json','validation_history.jsonl','best_selection.json','baseline_validation.json'):
        src=out/name
        if src.is_file():
            shutil.copy2(src,dest/name)
    say(f'Original run backed up to {dest.resolve()}')


def original_selection_score(report):
    """Balanced validation selection; deliberately excludes external test scores."""
    def metric(source,key):
        return report.get(source,{}).get(key)
    components=[]
    def add(name,weight,value):
        if value is not None and math.isfinite(value):
            components.append((name,weight,float(value)))
    retrieval=[metric(k,'p5_sampled_mrr') for k in ('NaturalQuestions-holdout','MSMARCO-holdout')]
    retrieval=[v for v in retrieval if v is not None]
    if retrieval: add('retrieval_mrr',.25,float(np.mean(retrieval)))
    add('filtered_mrr_with_hard_negative',.10,metric('MSMARCO-filtered-holdout','p5_sampled_mrr_with_own_negative'))
    hard=metric('MSMARCO-filtered-holdout','p5_triplet_win')
    if hard is None: hard=metric('MSMARCO-holdout','p5_triplet_win')
    add('hard_negative_win',.20,hard)
    add('sts_spearman',.17,metric('STSB-validation','p5_spearman'))
    add('word_relatedness',.10,metric('WordSim353-validation','p2_only_spearman'))
    add('paws_auc',.15,metric('PAWS-validation','p4_roc_auc'))
    add('nli_win',.05,metric('AllNLI-validation','p5_triplet_win'))
    lexical=[metric(k,'supervised_plane_mae') for k in ('BLESS-validation','K&H+N-validation','EVALution-validation')]
    lexical=[v for v in lexical if v is not None]
    if lexical: add('lexical_agreement',.03,1-float(np.mean(lexical))/2)
    if not components: raise RuntimeError('No valid checkpoint-selection metrics')
    return sum(w*v for _,w,v in components)/sum(w for _,w,v in components),{n:v for n,w,v in components}


def write_json(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2),encoding='utf-8')
    os.replace(tmp,path)


def update_early_stop(args,step,score):
    """Persistent patience on validation checks, independent of exact best selection."""
    es=args.early_state
    anchor=es.get('reference')
    improved=anchor is None or score>anchor+args.min_delta
    if improved:
        es.update(reference=float(score),reference_step=int(step),bad_checks=0)
    elif step>=args.min_steps:
        es['bad_checks']=int(es.get('bad_checks',0))+1
    else:
        es['bad_checks']=0
    es['last_eval_step']=int(step)
    covered=coverage_ready(args)
    es['stopped']=bool(args.patience>0 and step>=args.min_steps and es['bad_checks']>=args.patience and covered)
    return es['stopped']


def validate_and_save(model,tok,valid,device,args,out,opt,scheduler,step,rng,best):
    report=evaluate(model,tok,valid,device,args)
    if getattr(args,'_dev_sets',None): report.update(evaluate_development(model,tok,device,args))
    score,components=selection_score(report)
    update_early_stop(args,step,score)
    entry={'step':step,'selection_score':score,'selection_components':components,'metrics':report,'early_stopping':dict(args.early_state)}
    say(f'Patience: {args.early_state["bad_checks"]}/{args.patience or "disabled"}; meaningful improvement reference {args.early_state["reference"]:.5f}; min steps {args.min_steps:,}')
    write_json(out/'validation_latest.json',entry)
    with (out/'validation_history.jsonl').open('a',encoding='utf-8') as f:
        f.write(json.dumps(entry)+'\n')
    if best is None or score>best['selection_score']:
        best=entry
        save_checkpoint(out/'best_checkpoint.pt',model,opt,scheduler,step,rng,args)
        export(model,out,args,'encoder.pt',step)
        write_json(out/'best_selection.json',best)
        say(f'NEW BEST: step {step:,}, composite validation score {score:.5f}')
    else:
        say(f'Validation score {score:.5f}; best {best["selection_score"]:.5f} at step {best["step"]:,}')
    # Latest checkpoint always remains resumable; best and latest exports separate.
    save_checkpoint(out/'checkpoint.pt',model,opt,scheduler,step,rng,args)
    export(model,out,args,'encoder_latest.pt',step)
    return best,report


@torch.inference_mode()
def encode_teacher(static,tok,texts,device,length,batch=128):
    return torch.cat([static(tokenize(tok,texts[i:i+batch],length,device)).cpu()
                      for i in range(0,len(texts),batch)])


def random_hyperplanes(width,seed,cells=1024):
    rng=torch.Generator().manual_seed(seed)
    return torch.randn(width,5*cells,generator=rng)/math.sqrt(width)


def baseline_eval(static,tok,cache,device,args,external=False):
    """Identical text/token budget, float cosine and random-hyperplane Hamming."""
    specs=[(STSB,'default','test' if external else 'validation','sentence1','sentence2','score')]
    if external: specs.append((SIMLEX,None,'train','word1','word2','similarity'))
    report={}; projection=random_hyperplanes(static.cfg.width,args.seed)
    for repo,cfg,split,left,right,label in specs:
        ds=load_public(repo,cfg,split,cache)
        a=encode_teacher(static,tok,list(ds[left]),device,args.passage_len)
        b=encode_teacher(static,tok,list(ds[right]),device,args.passage_len)
        pa=pack_bits((a@projection).reshape(-1,5,1024)); pb=pack_bits((b@projection).reshape(-1,5,1024))
        metrics={'float_cosine_spearman':spearman((a*b).sum(1).numpy(),ds[label])}
        metrics.update({f'p{i}_spearman':spearman(-hamming(pa,pb,i),ds[label]) for i in range(1,6)})
        report[repo+'/'+split]=metrics
        say(f'POTION BASELINE {repo}/{split}: {json.dumps(metrics)}')
    return report


def eval_word_relatedness(model,tok,source,device,args):
    rows=source.rows
    a=pack_bits(encode_logits(model,tok,[r.a for r in rows],device,args.query_len))
    b=pack_bits(encode_logits(model,tok,[r.b for r in rows],device,args.query_len))
    target=[r.targets[1] for r in rows]
    report={f'p{i}_spearman':spearman(-hamming(a,b,i),target) for i in range(1,6)}
    report['p2_only_spearman']=spearman(hamming(a,b,1)-hamming(a,b,2),target)
    return report


def load_word_validation(cache,sources):
    # WordSim-353 is validation only and measures relatedness, not pure similarity.
    ds=load_public('almogtavor/WordSim353',None,'train',cache)
    rows=[Pair(x['Word 1'],x['Word 2'],(NAN,float(x['Human (Mean)'])/10,NAN,NAN,NAN)) for x in ds]
    # Remove direct label overlap with this validation benchmark from lexical training.
    excluded={pair_key(r.a,r.b) for r in rows}
    for s in sources:
        if s.task=='lexical':
            s.rows=[r for r in s.rows if pair_key(r.a,r.b) not in excluded]
            if not s.rows: raise RuntimeError(f'Empty source after evaluation pair exclusion: {s.name}')
    return Source('WordSim353-validation','word_eval',rows)


def train(args):
    out,cache=Path(args.output),Path(args.cache)
    out.mkdir(parents=True,exist_ok=True); cache.mkdir(parents=True,exist_ok=True)
    ckpt=out/'checkpoint.pt'; state=None; step=0; extending=False
    if args.resume:
        if not ckpt.exists(): raise FileNotFoundError(f'No V4 checkpoint: {ckpt}')
        if not (out/'tokenizer.json').is_file(): raise FileNotFoundError('Original tokenizer missing.')
        state=torch.load(ckpt,map_location='cpu',weights_only=False) # own checkpoints only
        if state.get('training_version')!=TRAINING_VERSION: raise RuntimeError('Not a V4.1 training checkpoint. Use a fresh V4.1 output. Older exported encoders remain readable for benchmarks.')
        saved=state['args']; step=int(state['step']); old_target=int(saved['steps'])
        # Resume original data/architecture/training settings without requiring flags again.
        for key in TRAIN_KEYS:
            if key in saved:
                if key in args.explicit and getattr(args,key)!=saved[key]:
                    raise RuntimeError(f'Resume requires original --{key.replace("_","-")} setting.')
                setattr(args,key,saved[key])
        args.steps=old_target if args.steps is None else args.steps
        if args.steps<old_target or step>args.steps: raise RuntimeError('Cannot shorten a saved run.')
        extending=args.steps>old_target
        args.curriculum_steps=int(saved.get('curriculum_steps',old_target))
        args.schedule=saved['schedule']
        args.early_state=dict(saved.get('early_state',{}))
        if args.reset_early_stopping or extending:
            args.early_state={'reference':None,'bad_checks':0,'stopped':False}
        elif args.early_state.get('stopped'):
            say('Run already stopped by validation. Use --resume --reset-early-stopping to continue.'); return
        if extending:
            args.schedule={'kind':'extension','start':step,'end':args.steps,
                           'start_lr':float(state['optimizer']['param_groups'][0]['lr']),
                           'peak':args.continue_lr or min(args.lr,1e-4),
                           'warmup':min(500,max(0,(args.steps-step)//10))}
        elif args.continue_lr is not None: raise RuntimeError('--continue-lr requires extending --steps.')
        if step==args.steps:
            say(f'Already completed {step:,} steps. Use --resume --steps {step+10000} to extend.'); return
    else:
        if any((out/name).exists() for name in ('checkpoint.pt','encoder.pt','best_checkpoint.pt','encoder_latest.pt','tokenizer.json','best_selection.json')):
            raise RuntimeError('Output contains a run. Use --resume or a different --output. V1/V2 are never loaded.')
        if args.continue_lr is not None: raise RuntimeError('--continue-lr requires --resume.')
        args.steps=args.steps or 1000000; args.curriculum_steps=min(args.steps,args.curriculum_steps)
        args.schedule=legacy_lr_schedule(min(args.steps,args.decay_steps),args.lr,args.warmup)
        args.schedule['kind']='long'
        args.early_state={'reference':None,'bad_checks':0,'stopped':False}
    say('RESEARCH DATA: MS MARCO, RelBERT and the selected StackExchange export have research/noncommercial restrictions. Review all source licenses before commercial use.')
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(args.cpu_threads); device=device_for(args.device)
    amp=device.type=='cuda' and torch.cuda.is_bf16_supported() and not args.no_amp
    say(f'Device {device}; BF16 {amp}; variant {args.variant}; teacher {args.teacher}')
    say(f'Maximum {args.steps:,} sampled optimizer steps; curriculum horizon {args.curriculum_steps:,}; decay horizon {args.schedule["end"]:,}; early stopping min {args.min_steps:,}, patience {args.patience} checks, delta {args.min_delta:g}.')
    tok,table,cfg,fingerprint=load_potion(args.variant,cache)
    cfg=ModelConfig(**{**asdict(cfg),'anchor_mix':0. if args.flat_baseline else .15,'architecture':args.architecture,'context_layers':0 if args.architecture=='hdc_native' else cfg.context_layers})
    args.teacher_fingerprint=fingerprint
    if args.teacher=='stella' and args.live_teacher and not args.trust_stella_code: raise RuntimeError('Live Stella requires --trust-stella-code.')
    if state is not None:
        if state['config']!=asdict(cfg) or state['args'].get('teacher_fingerprint')!=fingerprint:
            raise RuntimeError('Pretrained tokenizer/table or model configuration changed; refusing unsafe resume.')
        from tokenizers import Tokenizer
        restored=Tokenizer.from_file(str(out/'tokenizer.json'))
        restored.no_padding(); restored.no_truncation()
        if restored.to_str()!=tok.to_str(): raise RuntimeError('Saved tokenizer differs from pretrained tokenizer.')
        tok=restored
    static=StaticTeacher(table,cfg).to(device).eval()
    model=MPHDC(cfg)
    with torch.no_grad():
        model.emb.weight.copy_(table)
        if args.variant=='extended':
            model.emb.weight[:,256:].normal_(0,.015)
            model.emb.weight[cfg.pad_id].zero_(); model.emb.weight[cfg.unk_id].zero_()
    del table
    model.to(device)
    say(f'Parameters: {sum(p.numel() for p in model.parameters()):,}; 5 planes x 1024 bits; 640 bytes/vector.')
    # Cache-only Stella training never constructs the teacher model or imports
    # its custom code. Live mode is explicit and is retained for experiments.
    bge=None
    if args.teacher=='stella' and args.live_teacher:
        bge=StellaTeacher(args,cache,device); bge.preflight()
    elif args.teacher=='bge':
        bge=BGETeacher(args,cache,device)
    if args.teacher=='stella': args.stella_revision=STELLA_REV
    sources,valid=datasets_for_training(args,cache)
    if args.teacher=='stella' and not args.live_teacher:
        bge,plan=load_offline_teacher(args,cache,sources,state)
        args.teacher_plan=plan
        args._teacher_ready=plan['ready']
    else: args._teacher_ready={}
    args._dev_sets=load_development(cache,args)
    if state is not None:
        if state['args'].get('data_manifest')!=args.data_manifest: raise RuntimeError('Data manifest changed; use a fresh output.')
        args.coverage=state['args'].get('coverage',{})
    else: args.coverage={}
    write_json(out/'data_manifest.json',args.data_manifest)
    if not args.resume and not args.skip_baseline:
        write_json(out/'baseline_validation.json',baseline_eval(static,tok,cache,device,args))
    lexical_teacher=CounterfitTeacher(sources,cache,device) if args.counterfit_teacher else None
    if not args.resume:
        tok.no_padding(); tok.no_truncation(); tok.save(str(out/'tokenizer.json'))
    # Separate lookup-table LR limits semantic drift. Unfreeze after geometry
    # warmup so newly added embedding dimensions have time to learn.
    table_params=[model.emb.weight]
    rest=[p for n,p in model.named_parameters() if n!='emb.weight']
    opt=torch.optim.AdamW([{'params':rest,'lr':args.lr,'weight_decay':.01},
                           {'params':table_params,'lr':args.lr*args.embedding_lr_scale,'weight_decay':0.}],lr=args.lr)
    def factor(i): return scheduled_lr(args.schedule,i)/args.lr
    scheduler=torch.optim.lr_scheduler.LambdaLR(opt,factor)
    rng=random.Random(args.seed); best=None
    if state is not None:
        model.load_state_dict(state['model']); opt.load_state_dict(state['optimizer'])
        if extending:
            for group,base in zip(opt.param_groups,(args.lr,args.lr*args.embedding_lr_scale)): group['initial_lr']=base
            scheduler=torch.optim.lr_scheduler.LambdaLR(opt,factor,last_epoch=step-1)
        else: scheduler.load_state_dict(state['scheduler'])
        rng.setstate(state['rng']); torch.set_rng_state(state['torch_rng'])
        if device.type=='cuda' and state['cuda_rng'] is not None and len(state['cuda_rng'])==torch.cuda.device_count():
            torch.cuda.set_rng_state_all(state['cuda_rng'])
        if (out/'best_selection.json').is_file():
            best=json.loads((out/'best_selection.json').read_text(encoding='utf-8'))
            if not (out/'encoder.pt').is_file() or not (out/'best_checkpoint.pt').is_file(): raise RuntimeError('Best checkpoint files missing.')
        if extending: backup_run(out,step)
        say(f'Resuming at {step:,} / {args.steps:,} steps.')
        del state
    # Save step zero as well, so an interrupted first stage can resume.
    save_checkpoint(ckpt,model,opt,scheduler,step,rng,args)
    if not args.resume:
        export(model,out,args,'encoder_latest.pt',0)
    losses=[]; parts={}; t=time.perf_counter(); last_phase=-1; last_eval=-1; records=0; distilled_records=0
    try:
        model.train()
        for i in range(step,args.steps):
            progress=i/max(1,args.curriculum_steps); phase=curriculum_phase(progress)
            if phase!=last_phase:
                model.emb.weight.requires_grad_(phase>=1 and not args.freeze_embeddings)
                # Geometry phase updates only projection heads/compression.
                for module in (model.mixers,model.pool,model.input_mix): module.requires_grad_(phase>0)
                say(f'PHASE {phase+1}: {("geometry warmup","contextual refinement","retrieval specialization","joint fine-tuning")[phase]}; token table trainable={model.emb.weight.requires_grad}')
                last_phase=phase
            args._use_teacher_batch=(args.teacher=='stella' and not args.live_teacher and (i+1)%args.teacher_every==0)
            args._batch_has_teacher=False
            src,rows=choose_batch(sources,rng,progress,args)
            batch_teacher=bge if args.live_teacher or args.teacher=='bge' or args._batch_has_teacher else None
            records+=len(rows); distilled_records+=len(rows) if batch_teacher is not None and src.task in ('retrieval','semantic') else 0
            opt.zero_grad(set_to_none=True)
            if src.task in ('retrieval','semantic'):
                loss,detail=run_retrieval_v4(model,tok,src,rows,device,args,static,batch_teacher,i+1,amp,phase)
            else:
                loss,detail=run_batch_v3(model,tok,src,rows,device,args,static,batch_teacher,i+1,amp,phase,lexical_teacher)
                if not torch.isfinite(loss): raise FloatingPointError(f'Nonfinite loss at step {i+1}')
                loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step(); scheduler.step(); step=i+1
            losses.append(float(loss.detach()))
            for k,v in detail.items(): parts.setdefault(k,[]).append(v)
            if step%args.log_every==0 or step==1:
                summary=' '.join(f'{k}={np.mean(v):.4f}' for k,v in sorted(parts.items()))
                say(f'Step {step:6d}/{args.steps} | {src.name:18s} | loss {np.mean(losses):.4f} | lr {opt.param_groups[0]["lr"]:.2e} | {len(losses)/max(1e-6,time.perf_counter()-t):.2f} steps/s | {records/max(1e-6,time.perf_counter()-t):.1f} records/s | teacher records={distilled_records} | {summary}')
                losses=[]; parts={}; t=time.perf_counter(); records=0; distilled_records=0
            if step%args.eval_every==0 or step==args.steps:
                best,report=validate_and_save(model,tok,valid,device,args,out,opt,scheduler,step,rng,best)
                last_eval=step; model.train(); t=time.perf_counter(); losses=[]; parts={}; records=0; distilled_records=0
                if args.early_state.get('stopped'):
                    say(f'EARLY STOP at {step:,}: no material validation improvement for {args.patience} checks.'); break
            elif step%args.save_every==0:
                save_checkpoint(ckpt,model,opt,scheduler,step,rng,args)
                export(model,out,args,'encoder_latest.pt',step)
    except KeyboardInterrupt:
        say('Interrupted. Resume from the last completed periodic checkpoint (partial steps are not saved).'); return
    if last_eval!=step: best,report=validate_and_save(model,tok,valid,device,args,out,opt,scheduler,step,rng,best)
    state=torch.load(out/'encoder.pt',map_location='cpu',weights_only=True)
    selected=MPHDC(ModelConfig(**state['config'])); selected.load_state_dict(state['model']); selected.to(device).eval()
    final={'best_step':best['step'],'latest_step':step,'selection_score':best['selection_score'],
           'validation':best['metrics'],'latest_validation':report,'variant':args.variant,'teacher':args.teacher,
           'parameters':sum(p.numel() for p in selected.parameters()),'broad_coverage':{r['name']:{'retained':r['retained'],'unique_consumed':min(r['retained'],args.coverage.get(r['name'],0)),'total_sampled':args.coverage.get(r['name'],0)} for r in args.data_manifest.get('broad',[])},'early_stopping':dict(args.early_state),'stop_reason':'early_stopping' if args.early_state.get('stopped') else 'max_steps'}
    if not args.no_external_eval:
        final['external_test']=external_eval(selected,tok,cache,device,args)
        if not args.skip_baseline:
            try: final['potion_external_baseline']=baseline_eval(static,tok,cache,device,args,external=True)
            except Exception as e:
                say(f'External baseline unavailable: {e}'); final['potion_external_baseline']={'error':str(e)}
    write_json(out/'validation.json',final)
    say(f'Done. Best validation step {best["step"]:,}; latest {step:,}. Files: {out.resolve()}')


def load_encoder(out,device='cpu',latest=False):
    from tokenizers import Tokenizer
    out=Path(out)
    filename='encoder_latest.pt' if latest else 'encoder.pt'
    if not (out/filename).exists():
        raise FileNotFoundError(f'Missing {out/filename}. Train through the first validation or use --latest.')
    state=torch.load(out/filename,map_location='cpu',weights_only=True)
    model=MPHDC(ModelConfig(**state['config']))
    model.load_state_dict(state['model']); model.to(device).eval()
    return model,Tokenizer.from_file(str(out/'tokenizer.json')),state


def compare(args):
    model,tok,state=load_encoder(args.output,latest=args.latest)
    texts=args.compare
    vectors=pack_bits(encode_logits(model,tok,texts,torch.device('cpu'),state['query_len']))
    say(f'Anchor: {texts[0]} | checkpoint step {state.get("step")} (similarities are matching-bit fractions, not probabilities)')
    def distance(j):
        if args.compare_mode=='lexical': return int(hamming(vectors[0],vectors[j],2)-hamming(vectors[0],vectors[j],1))
        if args.compare_mode=='context': return int(hamming(vectors[0],vectors[j],4)-hamming(vectors[0],vectors[j],3))
        return int(hamming(vectors[0],vectors[j],1 if args.compare_mode=='coarse' else 5))
    for i in sorted(range(1,len(texts)),key=distance):
        sims=[round(1-int(hamming(vectors[0],vectors[i],p))/(p*model.cfg.cells),4) for p in range(1,6)]
        lexical=1-int(hamming(vectors[0],vectors[i],2)-hamming(vectors[0],vectors[i],1))/model.cfg.cells
        say(f'{texts[i]:40s} P2-only={lexical:.4f} P1..P5 cumulative={sims}')


def latency_summary(times):
    return {'p50_ms':float(np.percentile(times,50)*1000),'p95_ms':float(np.percentile(times,95)*1000),
            'p99_ms':float(np.percentile(times,99)*1000)}


def rank_metrics(rank_ids,good):
    gain=np.array([good.get(str(x),0) for x in rank_ids],dtype=float)
    rel=gain>0; ideal=np.array(sorted(good.values(),reverse=True)[:len(gain)],dtype=float)
    discounts=np.log2(np.arange(2,len(gain)+2)); idcg=((2**ideal-1)/discounts[:len(ideal)]).sum()
    ranks=np.flatnonzero(rel)
    return {'ndcg@10':float(((2**gain-1)/discounts).sum()/idcg) if idcg else 0.,
            'mrr@10':float(1/(ranks[0]+1)) if len(ranks) else 0.,
            'recall@10':float(rel.sum()/sum(v>0 for v in good.values())) if any(v>0 for v in good.values()) else 0.}


def topk_distance(distance,k):
    # Deterministic tie-breaking, including ties exactly at the kth boundary.
    k=min(k,len(distance)); ids=np.arange(len(distance)); threshold=np.partition(distance,k-1)[k-1]
    strictly=ids[distance<threshold]; tied=ids[distance==threshold][:k-len(strictly)]
    chosen=np.r_[strictly,tied]; return chosen[np.lexsort((chosen,distance[chosen]))]


def search_backend(args):
    """Lazy import: training does not depend on FAISS or a new Torch version."""
    if args.backend in ('auto','faiss'):
        try:
            import faiss
            faiss.omp_set_num_threads(args.search_threads)
            return 'faiss',faiss
        except (ImportError,OSError,AttributeError) as exc:
            if args.backend=='faiss' or args.ann:
                raise RuntimeError('Native FAISS is unavailable. Install faiss-cpu in this Python environment.') from exc
            say(f'WARNING: FAISS unavailable ({exc}); selecting a labeled NumPy fallback.')
    if args.ann: raise RuntimeError('--ann requires --backend faiss (or auto with FAISS installed).')
    if args.backend!='reference' and hasattr(np,'bitwise_count'):
        return 'numpy_bitwise_count',None
    if args.backend=='numpy':
        say('WARNING: NumPy lacks bitwise_count; using the reference LUT.')
    return 'numpy_reference_lut',None


def packed_distance(q,docs,backend,chunk=16384):
    """Exact integer Hamming; chunked fallback avoids giant temporary arrays."""
    q=np.ascontiguousarray(q,dtype=np.uint8).reshape(-1)
    docs=np.asarray(docs,dtype=np.uint8)
    if docs.ndim!=2 or docs.shape[1]!=len(q): raise ValueError('Packed dimensions differ')
    result=np.empty(len(docs),dtype=np.int32)
    use_count=backend!='numpy_reference_lut' and hasattr(np,'bitwise_count') and len(q)%8==0
    if use_count:
        q64=q.view(np.uint64)
        for start in range(0,len(docs),chunk):
            block=np.ascontiguousarray(docs[start:start+chunk]).view(np.uint64)
            result[start:start+len(block)]=np.bitwise_count(np.bitwise_xor(block,q64)).sum(1,dtype=np.int32)
    else:
        for start in range(0,len(docs),chunk):
            block=docs[start:start+chunk]
            result[start:start+len(block)]=POPCOUNT[np.bitwise_xor(block,q)].sum(1,dtype=np.int32)
    return result


class NativeFlat:
    """FAISS native exhaustive top-k, or chunked exact NumPy fallback.

    Native FAISS can choose different document IDs at a distance tie on the
    top-k boundary; returned members are sorted by distance then ID.
    """
    def __init__(self,codes,backend,faiss=None):
        self.codes=np.ascontiguousarray(codes,dtype=np.uint8)
        if self.codes.ndim!=2 or not len(self.codes): raise ValueError('Expected a nonempty packed index')
        self.backend=backend; self.faiss=faiss; self.native=None
        if faiss is not None:
            self.native=faiss.IndexBinaryFlat(self.codes.shape[1]*8)
            self.native.add(self.codes)
    def search(self,query,k):
        query=np.ascontiguousarray(query,dtype=np.uint8).reshape(1,-1)
        if query.shape[1]!=self.codes.shape[1]: raise ValueError('Wrong query width')
        k=min(max(1,int(k)),len(self.codes))
        if self.native is not None:
            distances,ids=self.native.search(query,k)
            distances=distances[0]; ids=ids[0]
            good=ids>=0; ids=ids[good]; distances=distances[good]
            order=np.lexsort((ids,distances))
            return ids[order],distances[order]
        d=packed_distance(query[0],self.codes,self.backend)
        ids=topk_distance(d,k)
        return ids,d[ids]


class TurboSearchIndex:
    """Public packed-code search API. P1 is indexed once; refine only candidates.

    For a production progressive-only index, set full_scan=False to avoid
    constructing the extra full-width native copy. HNSW is optional.
    """
    def __init__(self,codes,args,backend=None,faiss=None,full_scan=True):
        self.codes=np.ascontiguousarray(codes,dtype=np.uint8)
        if self.codes.ndim!=2 or self.codes.shape[1]!=640 or not len(self.codes):
            raise ValueError('Expected [N,640] plane-major uint8 codes')
        if backend is None: backend,faiss=search_backend(args)
        self.backend=backend
        self.first=NativeFlat(self.codes[:,:128],backend,faiss)
        self.full=NativeFlat(self.codes,backend,faiss) if full_scan else None
        self.ann=None; self.ef_search=args.ann_ef_search
        if args.ann:
            if faiss is None: raise RuntimeError('HNSW requires FAISS')
            start=time.perf_counter()
            self.ann=faiss.IndexBinaryHNSW(1024,args.ann_m)
            self.ann.hnsw.efConstruction=args.ann_ef_construction
            self.ann.hnsw.efSearch=args.ann_ef_search
            self.ann.add(self.first.codes)
            say(f'Binary HNSW construction: {time.perf_counter()-start:.3f}s for {len(self.codes):,} vectors')
    def weighted(self,q,k=10,candidates=100,weights=(1,1,1,1,1)):
        if len(weights)!=5 or any(w<0 for w in weights) or not any(weights): raise ValueError('Expected five nonnegative integer plane weights')
        cand,_=self.first.search(q[:128],min(len(self.codes),max(k,candidates)))
        d=np.zeros(len(cand),dtype=np.int64)
        for i,w in enumerate(weights):
            if w:
                lo=i*128; hi=lo+128
                d+=int(w)*packed_distance(q[lo:hi],self.codes[cand,lo:hi],self.backend)
        order=np.lexsort((cand,d))[:k]
        return cand[order],d[order]
    def search(self,q,k=10,candidates=100,mode='progressive'):

        q=np.ascontiguousarray(q,dtype=np.uint8).reshape(-1)
        if len(q)!=640: raise ValueError('Expected a 640-byte query')
        k=min(max(1,int(k)),len(self.codes))
        n=min(len(self.codes),max(k,int(candidates)))
        if mode=='coarse': return self.first.search(q[:128],k)
        if mode=='full':
            if self.full is None: raise RuntimeError('Full-width index was not constructed')
            return self.full.search(q,k)
        if mode=='ann':
            if self.ann is None: raise RuntimeError('ANN index was not constructed')
            self.ann.hnsw.efSearch=max(self.ef_search,n)
            _,ids=self.ann.search(q[:128].reshape(1,-1),n)
            cand=np.unique(ids[0][ids[0]>=0])
            # Fallback for an underfilled approximate result set, not silent short results.
            if len(cand)<k: cand,_=self.first.search(q[:128],n)
            d=packed_distance(q,self.codes[cand],self.backend)
        elif mode=='progressive':
            cand,cd=self.first.search(q[:128],n)
            d=cd+packed_distance(q[128:],self.codes[cand,128:],self.backend)
        else: raise ValueError(f'Unknown mode: {mode}')
        order=np.lexsort((cand,d))[:k]
        return cand[order],d[order]


@torch.inference_mode()
def make_fast_encoder(model,tok,probe_texts,length,args):
    """Trace/freeze the already-folded model; guard packed-code agreement.

    No quantization, no new model parameters. A failed check selects eager.
    The finite probe is a regression check, not proof for all possible inputs.
    """
    model=model.cpu().eval()
    if args.eager: return model,'eager'
    if model.cfg.architecture=='hdc_native':
        return build_native_encoder(model,tok,probe_texts,length,args)
    device=torch.device('cpu')
    probes=[tokenize(tok,[s],length,device) for s in probe_texts]
    if not probes: probes=[tokenize(tok,['semantic search'],length,device)]
    probes.extend([tokenize(tok,['dog','a longer query about science'],length,device),
                   tokenize(tok,[''],length,device)])
    try:
        traced=torch.jit.trace(model,probes[0],check_trace=False)
        optimized=torch.jit.freeze(traced.eval())
        for ids in probes:
            reference=model(ids); candidate=optimized(ids)
            if not torch.allclose(reference,candidate,atol=3e-5,rtol=1e-4) or not np.array_equal(pack_bits(reference),pack_bits(candidate)):
                say('TorchScript probe changed logits/bits; using eager encoder.')
                return model,'eager_fallback'
        say(f'TorchScript frozen encoder passed {len(probes)} numerical/bit probes.')
        return optimized,'torchscript_frozen'
    except Exception as exc:
        say(f'TorchScript optimization unavailable ({exc}); using eager encoder.')
        return model,'eager_fallback'


@torch.inference_mode()
def encode_one(model,tok,text,length):
    if isinstance(model,IntegerHDCEncoder): return model.encode_text(tok,text,length)
    return pack_bits(model(tokenize(tok,[text],length,torch.device('cpu'))))[0]


@torch.inference_mode()
def static_one(static,tok,text,length):
    return static(tokenize(tok,[text],length,torch.device('cpu'))).contiguous()


def benchmark(args):
    """BEIR test full corpus; equal text budgets and native kernels when available."""
    torch.set_num_threads(args.encoder_threads); device=torch.device('cpu'); cache=Path(args.cache)
    backend,faiss=search_backend(args)
    model,tok,state=load_encoder(args.output,'cpu',args.latest)
    variant='compact' if model.cfg.width==128 else 'enhanced'
    ptok,table,pcfg,_=load_potion(variant,cache)
    static=StaticTeacher(table,pcfg); del table
    name=args.benchmark_dataset
    corpus=load_public(f'BeIR/{name}','corpus','corpus',cache)
    queries=load_public(f'BeIR/{name}','queries','queries',cache)
    qrels=load_public(f'BeIR/{name}-qrels',None,'test',cache)
    relevance={}
    for row in qrels:
        relevance.setdefault(str(row['query-id']),{})[str(row['corpus-id'])]=int(row['score'])
    doc_ids=np.array([str(r['_id']) for r in corpus],dtype=object)
    doc_text=[((r.get('title') or '')+' '+r['text']).strip() for r in corpus]
    qlist=[(str(r['_id']),r['text']) for r in queries if str(r['_id']) in relevance]
    if not qlist or not len(doc_text): raise RuntimeError('Invalid benchmark data')
    doc_len=state['passage_len']; qlen=state['query_len']; projection=random_hyperplanes(pcfg.width,args.seed)
    say(f'Benchmarking full {name} corpus: {len(doc_ids):,} docs; {len(qlist):,} test queries; search={backend}; encoder threads={args.encoder_threads}; search threads={args.search_threads}.')
    # Encode documents with the original FP32 model. Optimized query path must
    # match the stored code format; compare it to eager over actual test queries.
    fast,encoder_backend=make_fast_encoder(model,tok,[t for _,t in qlist[:16]],qlen,args)
    native=isinstance(fast,IntegerHDCEncoder)
    d=encode_packed_batched(fast if native else model,tok,doc_text,device,doc_len)
    if fast is not model and not native:
        eager_q=pack_bits(encode_logits(model,tok,[t for _,t in qlist],device,qlen))
        fast_q=pack_bits(encode_logits(fast,tok,[t for _,t in qlist],device,qlen))
        if not np.array_equal(eager_q,fast_q):
            say('Batch query code regression check failed; using eager.')
            fast,encoder_backend=model,'eager_fallback'
        del eager_q,fast_q
    dense=np.ascontiguousarray(encode_teacher(static,ptok,doc_text,device,doc_len).numpy(),dtype=np.float32)
    d_baseline=np.concatenate([pack_bits((torch.from_numpy(dense[i:i+512])@projection).reshape(-1,5,1024)) for i in range(0,len(dense),512)])
    # Fair control: the random-binary Potion model also gets progressive search.
    base_args=argparse.Namespace(**vars(args)); base_args.ann=False
    ix=TurboSearchIndex(d,args,backend,faiss)
    bx=TurboSearchIndex(d_baseline,base_args,backend,faiss)
    dense_index=None
    if faiss is not None:
        dense_index=faiss.IndexFlatIP(dense.shape[1]); dense_index.add(dense)
    modes=['potion_float','potion_random_binary_p1','potion_random_binary_full','potion_random_binary_progressive','v4_p1','v4_full','v4_progressive']
    if args.ann: modes.append('v4_ann_progressive')
    if args.plane_weights is not None: modes.append('v4_weighted')
    quality={m:[] for m in modes}; timings={m:[] for m in modes}
    encode_times={'potion':[],'v4':[],'v4_eager':[],'potion_binary_projection':[]}
    recalls={m:[] for m in modes if 'progressive' in m}; coarse_recall=[]; baseline_coarse=[]; bit_disagreements=[]
    for index,(qid,text) in enumerate(qlist):
        t=time.perf_counter(); q=encode_one(fast,tok,text,qlen); e_v3=time.perf_counter()-t
        t=time.perf_counter(); q_ref=encode_one(model,tok,text,qlen); e_eager=time.perf_counter()-t
        if native: bit_disagreements.append(int(POPCOUNT[np.bitwise_xor(q,q_ref)].sum())/5120.)
        if not native and not np.array_equal(q,q_ref):
            # No incompatible query codes. Report the extra guard cost separately;
            # if this happens discard timings and rerun with --eager.
            raise RuntimeError('Optimized single-query bits differ; rerun with --eager.')
        t=time.perf_counter(); qe=static_one(static,ptok,text,qlen); e_p=time.perf_counter()-t
        t=time.perf_counter(); qb=pack_bits((qe@projection).reshape(-1,5,1024))[0]; e_proj=time.perf_counter()-t
        record=index>=min(5,max(0,len(qlist)-1))
        if record:
            encode_times['potion'].append(e_p); encode_times['v4'].append(e_v3); encode_times['v4_eager'].append(e_eager); encode_times['potion_binary_projection'].append(e_proj)
        answers={}
        for mode in modes:
            start=time.perf_counter()
            if mode=='potion_float':
                if dense_index is not None:
                    dd,ii=dense_index.search(qe.numpy(),min(10,len(dense)))
                    ranked=ii[0][np.lexsort((ii[0],-dd[0]))]
                else: ranked=topk_distance(-(dense@qe.numpy()[0]),10)
            elif mode.startswith('potion_random_binary'):
                sub={'potion_random_binary_p1':'coarse','potion_random_binary_full':'full','potion_random_binary_progressive':'progressive'}[mode]
                ranked,_=bx.search(qb,10,args.candidates,sub)
            elif mode=='v4_weighted':
                ranked,_=ix.weighted(q,10,args.candidates,args.plane_weights)
            else:
                sub={'v4_p1':'coarse','v4_full':'full','v4_progressive':'progressive','v4_ann_progressive':'ann'}[mode]
                ranked,_=ix.search(q,10,args.candidates,sub)
            elapsed=time.perf_counter()-start
            if record:
                extra=e_v3 if mode.startswith('v4') else e_p+(e_proj if 'binary' in mode else 0.)
                timings[mode].append((elapsed,elapsed+extra))
            answers[mode]=ranked
            quality[mode].append(rank_metrics(doc_ids[ranked],relevance[qid]))
        for m in recalls:
            full=answers['potion_random_binary_full' if m.startswith('potion') else 'v4_full']
            recalls[m].append(float(np.isin(full,answers[m]).mean()))
        # Compare exact full-code IDs to the *coarse candidate pool*, separately from final rerank ties.
        ids,_=ix.first.search(q[:128],min(len(d),max(10,args.candidates)))
        coarse_recall.append(float(np.isin(answers['v4_full'],ids).mean()))
        ids,_=bx.first.search(qb[:128],min(len(d),max(10,args.candidates)))
        baseline_coarse.append(float(np.isin(answers['potion_random_binary_full'],ids).mean()))
    report={'dataset':f'{name} test / complete corpus','documents':len(doc_ids),'queries':len(qlist),
            'backend':backend,'encoder_backend':encoder_backend,'encoder_threads':args.encoder_threads,'search_threads':args.search_threads,
            'query_len':qlen,'passage_len':doc_len,'candidates':args.candidates,'checkpoint_step':state.get('step'),
            'native_eager_mean_bit_disagreement':float(np.mean(bit_disagreements)) if bit_disagreements else 0.,'potion_variant':variant,'student_parameters':sum(p.numel() for p in model.parameters()),
            'encoding_latency':{m:latency_summary(v) for m,v in encode_times.items()},
            'progressive_full_top10_recall':float(np.mean(recalls['v4_progressive'])),
            'full_top10_recall_by_mode':{m:float(np.mean(v)) for m,v in recalls.items()},
            'coarse_candidate_full_top10_recall':{'v3':float(np.mean(coarse_recall)),'potion_random_binary':float(np.mean(baseline_coarse))},
            'tie_note':'FAISS can choose different IDs at kth-distance ties. Native and NumPy tie membership may differ.',
            'models':{}}
    for m in modes:
        report['models'][m]={k:float(np.mean([r[k] for r in quality[m]])) for k in quality[m][0]}
        report['models'][m]['search_latency']=latency_summary([r[0] for r in timings[m]])
        report['models'][m]['end_to_end_latency']=latency_summary([r[1] for r in timings[m]])
    if args.plane_weights is not None: report['plane_weights']=args.plane_weights
    if args.minilm or args.minilm_int8: report['models'].update(minilm_benchmark(args,doc_ids,doc_text,qlist,relevance,qlen,doc_len,backend,faiss))
    if args.minilm_int8:
        try: report['models'].update(minilm_benchmark(args,doc_ids,doc_text,qlist,relevance,qlen,doc_len,backend,faiss,quantized=True))
        except (RuntimeError,NotImplementedError,AttributeError) as e:
            report['minilm_int8_error']=str(e); say(f'MiniLM INT8 backend unavailable: {e}')
    say(json.dumps(report,indent=2)); write_json(Path(args.output)/f'benchmark_{name}_{backend}.json',report)


def speed_test(args):
    """Random packed vectors measure kernel speed, NOT semantic accuracy."""
    torch.set_num_threads(args.encoder_threads)
    backend,faiss=search_backend(args); rng=np.random.default_rng(args.seed); n=args.index_size
    say(f'Synthetic packed scan: {n:,} vectors; {640*n/1e6:.1f} MB raw; {backend}. Full+coarse indexes require additional RAM.')
    codes=rng.integers(0,256,size=(n,640),dtype=np.uint8)
    start=time.perf_counter(); ix=TurboSearchIndex(codes,args,backend,faiss)
    build_seconds=time.perf_counter()-start
    modes=['full','progressive']+(['ann'] if args.ann else [])
    ts={m:[] for m in modes}; recalls={m:[] for m in modes if m!='full'}
    for i in range(args.speed_queries+1):
        q=rng.integers(0,256,size=640,dtype=np.uint8); results={}
        for m in modes:
            t=time.perf_counter(); ids,_=ix.search(q,10,args.candidates,m); elapsed=time.perf_counter()-t
            results[m]=ids
            if i: ts[m].append(elapsed)
        if i:
            for m in recalls: recalls[m].append(float(np.isin(results['full'],results[m]).mean()))
    say(json.dumps({'vectors':n,'queries':args.speed_queries,'candidates':args.candidates,'backend':backend,
        'search_threads':args.search_threads,'build_seconds':build_seconds,'synthetic_only':True,
        'timing':{('full_scan' if m=='full' else m):latency_summary(v) for m,v in ts.items()},
        'random_code_full_top10_recall':{m:float(np.mean(v)) for m,v in recalls.items()},
        'note':'Excludes query encoding. Random independent planes do not measure semantic recall; ANN construction and duplicate storage add overhead.'},indent=2))


def native_bge_self_test():
    """Offline verification of BERT math, checkpoint mapping and teacher cache."""
    import tempfile
    from safetensors.torch import save_file
    c={'model_type':'bert','hidden_act':'gelu','position_embedding_type':'absolute',
       'hidden_size':24,'num_attention_heads':4,'num_hidden_layers':2,
       'intermediate_size':48,'vocab_size':64,'max_position_embeddings':32,
       'type_vocab_size':2,'pad_token_id':0,'layer_norm_eps':1e-12}
    ref=NativeBGE(c).eval(); ids=torch.tensor([[2,8,9,3,0],[2,5,6,7,3]])
    mask=ids.ne(0); types=torch.zeros_like(ids)
    with tempfile.TemporaryDirectory() as d, torch.no_grad():
        # Test the actual safe-tensor loading path, including optional prefix
        # and ignored pooler/buffer tensors, and compare against manual math.
        path=Path(d)/'model.safetensors'; state={'bert.'+k:v.contiguous() for k,v in ref.state_dict().items()}
        state['bert.pooler.dense.weight']=torch.zeros(24,24)
        state['bert.pooler.dense.bias']=torch.zeros(24)
        state['bert.embeddings.position_ids']=torch.arange(32).view(1,-1)
        save_file(state,str(path))
        m=NativeBGE.from_safetensors(c,path,torch.device('cpu'))
        x=ref.embeddings(ids,types)
        for layer in ref.encoder.layer:
            att=layer.attention.self; b,l,h=x.shape
            q=att.query(x).view(b,l,4,6).transpose(1,2)
            k=att.key(x).view(b,l,4,6).transpose(1,2)
            v=att.value(x).view(b,l,4,6).transpose(1,2)
            score=(q@k.transpose(-2,-1))/math.sqrt(6)
            score=score.masked_fill(~mask[:,None,None,:],float('-inf'))
            z=(score.softmax(-1)@v).transpose(1,2).reshape(b,l,h)
            y=layer.attention.output.LayerNorm(x+layer.attention.output.dense(z))
            ff=layer.intermediate.dense(y); ff=.5*ff*(1+torch.erf(ff/math.sqrt(2)))
            x=layer.output.LayerNorm(y+layer.output.dense(ff))
        got=m(ids,mask,types)
        torch.testing.assert_close(got,x,rtol=2e-5,atol=2e-6)
        torch.testing.assert_close(got[0,:4],m(ids[:1,:4],mask[:1,:4],types[:1,:4])[0],rtol=2e-5,atol=2e-6)
        assert not any(p.requires_grad for p in m.parameters())
        # Test rejection of an incomplete checkpoint.
        # Release the mapped file before TemporaryDirectory cleanup on Windows.
        m.load_state_dict({k:v.clone() for k,v in m.state_dict().items()},strict=True,assign=True)
        bad_path=Path(d)/'incomplete.safetensors'
        del state['bert.encoder.layer.0.attention.self.query.weight']; save_file(state,str(bad_path))
        try: NativeBGE.from_safetensors(c,bad_path,torch.device('cpu'))
        except RuntimeError as e: assert 'missing or ambiguous' in str(e)
        else: raise AssertionError('Missing BGE weight was not rejected.')
    class FakeEncoding:
        def __init__(self,row):
            self.ids=row; self.attention_mask=[int(i!=0) for i in row]; self.type_ids=[0]*len(row)
    class FakeTokenizer:
        def enable_truncation(self,max_length): self.max_length=max_length
        def enable_padding(self,**kwargs): pass
        def encode_batch(self,texts,add_special_tokens=True):
            rows=[[2]+[4+sum(map(ord,w))%60 for w in t.split()][:self.max_length-2]+[3] for t in texts]
            width=max(map(len,rows)); return [FakeEncoding(r+[0]*(width-len(r))) for r in rows]
    teacher=BGETeacher.__new__(BGETeacher); teacher.device=torch.device('cpu'); teacher.tok=FakeTokenizer()
    teacher.pad=0; teacher.cls=2; teacher.sep=3; teacher.max_positions=32; teacher.model=m
    teacher.cache=OrderedDict(); teacher.capacity=2; teacher.batch=2
    texts=['a dog','a wolf','a dog','a car']; lens=[8]*4; flags=[False,False,False,True]
    v=teacher.encode(texts,lens,flags,torch.device('cpu'))
    assert v.shape==(4,24) and len(teacher.cache)==2 and torch.isfinite(v).all()
    torch.testing.assert_close(v[0],v[2]); torch.testing.assert_close(v.norm(dim=-1),torch.ones(4))
    again=teacher.encode(['a car'],[8],[True],torch.device('cpu'))
    torch.testing.assert_close(again[0],v[-1]); say('PASS: native BGE strict Safetensors load, manual attention/GELU parity, padding invariance, frozen weights, missing-weight rejection, CLS encoding and bounded cache.')


def turbo_self_test(model,tok):
    """Offline native/fallback parity, dynamic inference, early-stop persistence."""
    import tempfile
    rng=np.random.default_rng(17)
    data=rng.integers(0,256,size=(513,640),dtype=np.uint8)
    queries=[data[0].copy(),rng.integers(0,256,size=640,dtype=np.uint8)]
    args=argparse.Namespace(backend='numpy',ann=False,ann_ef_search=32,ann_m=8,
                            ann_ef_construction=32,search_threads=1,eager=False)
    ref=TurboSearchIndex(data,args,'numpy_reference_lut')
    fast=TurboSearchIndex(data,args,'numpy_bitwise_count')
    for q in queries:
        np.testing.assert_array_equal(packed_distance(q,data,'numpy_bitwise_count'),hamming(q,data))
        for mode in ('coarse','full','progressive'):
            a,ad=ref.search(q,10,100,mode); b,bd=fast.search(q,10,100,mode)
            np.testing.assert_array_equal(a,b); np.testing.assert_array_equal(ad,bd)
    try:
        import faiss
    except (ImportError,OSError):
        say('SKIP: live FAISS tests (faiss-cpu not installed). Exact NumPy and LUT tests passed.')
    else:
        faiss.omp_set_num_threads(1)
        ix=TurboSearchIndex(data,args,'faiss',faiss)
        for q in queries:
            for mode in ('coarse','full','progressive'):
                ii,dd=ix.search(q,10,100,mode)
                expected=packed_distance(q[:128],data[ii,:128],'numpy_reference_lut') if mode=='coarse' else hamming(q,data[ii])
                np.testing.assert_array_equal(dd,expected)
                if mode!='progressive': np.testing.assert_array_equal(dd,ref.search(q,10,100,mode)[1])
        args.ann=True
        ann=TurboSearchIndex(data,args,'faiss',faiss,full_scan=False)
        ii,dd=ann.search(queries[0],10,32,'ann')
        np.testing.assert_array_equal(dd,hamming(queries[0],data[ii]))
        say('PASS: actual FAISS native flat and HNSW distance checks.')
    frozen=model.folded()
    opt,backend=make_fast_encoder(frozen,tok,['dog','the man chased a dog',''],12,args)
    for text in ('wolf','a much longer test sentence','', 'a cat'):
        np.testing.assert_array_equal(encode_one(frozen,tok,text,12),encode_one(opt,tok,text,12))
    say(f'PASS: encoder packed-bit parity; selected backend={backend}.')
    es=argparse.Namespace(early_state={},min_steps=10,patience=2,min_delta=.001)
    assert not update_early_stop(es,1,.7)
    assert not update_early_stop(es,5,.7002) and es.early_state['bad_checks']==0
    assert not update_early_stop(es,10,.7003) and es.early_state['bad_checks']==1
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'checkpoint.pt'
        optimizer=torch.optim.AdamW(frozen.parameters(),lr=.0001)
        schedule=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda _:1.)
        save_checkpoint(path,frozen,optimizer,schedule,10,random.Random(1),es)
        restored=torch.load(path,map_location='cpu',weights_only=False)
        resumed=argparse.Namespace(**restored['args'])
        assert resumed.early_state['bad_checks']==1
        assert update_early_stop(resumed,15,.7004) and resumed.early_state['stopped']
        assert not update_early_stop(resumed,20,.702) and resumed.early_state['bad_checks']==0
    lr=legacy_lr_schedule(250000,.0002,500); lr['kind']='long'
    assert math.isclose(scheduled_lr(lr,500),.0002)
    assert math.isclose(scheduled_lr(lr,250000),.00002)
    assert math.isclose(scheduled_lr(lr,1000000),.00002)
    assert [curriculum_phase(s/50000) for s in (0,6000,15000,37500,999999)]==[0,1,2,3,3]
    evargs=argparse.Namespace(query_len=12,passage_len=12,seed=1,eval_samples=32)
    report=evaluate(frozen,tok,[Source('MSMARCO-filtered-holdout','retrieval',[
        Triplet('dog','wolf','banana'),Triplet('cat','kitten','engine'),Triplet('car','vehicle','cat')])],torch.device('cpu'),evargs)
    metrics=report['MSMARCO-filtered-holdout']
    assert metrics['p5_sampled_mrr_with_own_negative']<=metrics['p5_sampled_mrr']+1e-12
    say('PASS: early-stop state roundtrip, patience reset, long LR floor, phase timing, hard-negative-inclusive validation.')


def self_test():
    """Network-free tests. Mock tokenizer and public supervision, no semantic claim."""
    torch.set_num_threads(2); torch.manual_seed(1)
    class Enc:
        def __init__(self,ids): self.ids=ids
    class FakeTokenizer:
        def token_to_id(self,t): return {'[PAD]':0,'[UNK]':1}[t]
        def no_padding(self): pass
        def enable_truncation(self,max_length): self.length=max_length
        def encode_batch(self,texts,add_special_tokens=False):
            return [Enc([2+sum(map(ord,w))%50 for w in t.split()][:self.length]) for t in texts]
    cfg=ModelConfig(vocab_size=64,width=32,bottleneck=16,unk_id=1)
    model=MPHDC(cfg); tok=FakeTokenizer(); device=torch.device('cpu')
    static=StaticTeacher(model.emb.weight.detach(),cfg)
    args=argparse.Namespace(query_len=8,passage_len=12,hard_margin=.15,hard_margin_weight=2.,geometry_weight=2.,bge_every=1,bge_weight=.5)
    pairs=[Pair('a dog','a wolf',(.7,.5,NAN,NAN,NAN)),Pair('car','vehicle',(.7,.5,NAN,NAN,NAN)),Pair('cat','tree',(0.,0.,0.,NAN,NAN))]
    st=[Pair('a dog','a wolf',(NAN,.7,NAN,.7,NAN)),Pair('a car','a cat',(NAN,.2,NAN,.2,NAN))]
    paws=[Pair('a dog bites','dog bites a',(NAN,NAN,NAN,.8,NAN)),Pair('a man bites','bites a man',(NAN,NAN,NAN,0.,NAN))]
    trips=[Triplet('a dog','wolf','blue car'),Triplet('a cat','kitten','the bus')]
    class FakeBGE:
        def encode(self,texts,lengths,flags,dev):
            return F.normalize(torch.randn(len(texts),12,device=dev),dim=-1)
    opt=torch.optim.AdamW(model.parameters(),lr=.001)
    for task,rows in [('lexical',pairs),('sts',st),('paws',paws),('nli',trips),('retrieval',trips),('retrieval',[Triplet(r.a,r.p) for r in trips])]:
        for phase in (0,2):
            opt.zero_grad(set_to_none=True)
            loss,detail=run_batch_v3(model,tok,Source(task,task,rows),rows,device,args,static,FakeBGE(),1,False,phase)
            assert torch.isfinite(loss), (task,phase,detail)
            loss.backward(); assert model.head.weight.grad is not None and torch.isfinite(model.head.weight.grad).all(); opt.step()
    ids=torch.randint(2,64,(9,12)); ids[:,-2:]=0
    model.eval(); z=model(ids); bits=binary_ste(z); assert z.shape==(9,5,1024)
    packed=pack_bits(z); assert packed.shape==(9,640)
    for p in range(1,6): assert int(hamming(packed[0],packed[1],p))==int(((z[0,:p]>=0)!=(z[1,:p]>=0)).sum())
    torch.testing.assert_close(model(ids),model.folded()(ids),atol=2e-5,rtol=1e-4)
    torch.testing.assert_close(model(ids[:1]),model(torch.cat((ids[:1],torch.zeros(1,5,dtype=torch.long)),1)),atol=2e-5,rtol=1e-4)
    # Context mixer changes must not change the protected P2 static projection.
    original=model(ids)[:,1].detach().clone()
    with torch.no_grad(): model.mixers[0].point.weight.add_(.25)
    torch.testing.assert_close(model(ids)[:,1],original)
    detached=protected(bits); assert detached.shape==bits.shape
    assert topk_distance(np.array([3,1,1,1,2]),2).tolist()==[1,2]
    assert rank_metrics(['a','b'],{'a':1})=={'ndcg@10':1.,'mrr@10':1.,'recall@10':1.}
    assert torch.isfinite(geometry_loss(bits,torch.zeros(9,12),'lexical'))
    assert torch.isfinite(counterfit_loss(bits,F.normalize(torch.randn(9,12),dim=-1)))
    compact=MPHDC(ModelConfig()); enhanced=MPHDC(ModelConfig(width=256));
    say(f'Compact parameter count: {sum(p.numel() for p in compact.parameters()):,}; enhanced: {sum(p.numel() for p in enhanced.parameters()):,}')
    say('PASS: all six supervision paths, geometry loss, mocked BGE distillation, STE gradients, independent P2, padding, packing, Hamming, folded anchors, ranking metrics and ties.')
    native_bge_self_test()
    turbo_self_test(model,tok)


TRAIN_KEYS=['variant','teacher','seed','data_scale','skip_msmarco','skip_filtered_marco','batch_size','query_len','passage_len','lr','warmup','hard_margin','hard_margin_weight','eval_samples','eval_every','geometry_weight','bge_weight','bge_every','embedding_lr_scale','freeze_embeddings','flat_baseline','skip_word_validation','skip_baseline','no_external_eval','counterfit_teacher','paws_weight','paws_soft_weight','min_steps','patience','min_delta','decay_steps','curriculum_steps','retrieval_batch','microbatch','corpus_records','min_coverage','allow_source_shortfall','include_paq','dev_datasets','teacher_max_len','architecture','live_teacher','teacher_every']


def main():
    import sys
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--output',default='mp_hdc_v41_native_run'); p.add_argument('--cache',default='mp_hdc_cache')
    p.add_argument('--variant',choices=['compact','enhanced','extended'],default='extended')
    p.add_argument('--architecture',choices=['hdc_native','legacy'],default='hdc_native')
    p.add_argument('--live-teacher',action='store_true',help='Explicit opt-in: use live Stella during training, much slower.')
    p.add_argument('--teacher-records',type=int,default=500000,help='Total distinct training records to prepare for offline Stella; resumable prefix per source.')
    p.add_argument('--teacher-every',type=int,default=2,help='Every N optimizer steps, eligible retrieval/semantic batches use prepared Stella rows.')
    p.add_argument('--teacher-prep-chunk',type=int,default=512,help='Rows per persistent teacher preparation transaction.')
    p.add_argument('--minilm-int8',action='store_true',help='Also measure PyTorch dynamically quantized MiniLM linear layers.')
    p.add_argument('--encoder-probes',type=int,default=300,help='Single-query latency repetitions.')
    p.add_argument('--teacher',choices=['potion','bge','stella'],default='stella',help='Frozen Potion geometry plus Stella (default) or optional BGE teacher.')
    p.add_argument('--teacher-device',choices=['auto','cpu','cuda','mps'],default='auto')
    p.add_argument('--counterfit-teacher',action='store_true',help='Use published counter-fitted lexical vectors; disables independent SimLex student test.')
    p.add_argument('--teacher-cache',type=int,default=50000); p.add_argument('--teacher-batch',type=int,default=32)
    p.add_argument('--bge-every',type=int,default=4); p.add_argument('--bge-weight',type=float,default=1.0)
    p.add_argument('--geometry-weight',type=float,default=.75)
    p.add_argument('--embedding-lr-scale',type=float,default=.15); p.add_argument('--freeze-embeddings',action='store_true')
    p.add_argument('--steps',type=int,default=None,help='Total optimizer steps; 1000000 for a fresh run, saved target on resume.')
    p.add_argument('--batch-size',type=int,default=64); p.add_argument('--lr',type=float,default=2e-4)
    p.add_argument('--continue-lr',type=float,default=None); p.add_argument('--warmup',type=int,default=500)
    p.add_argument('--query-len',type=int,default=32); p.add_argument('--passage-len',type=int,default=192)
    p.add_argument('--device',choices=['auto','cpu','cuda','mps'],default='auto')
    p.add_argument('--cpu-threads',type=int,default=min(8,os.cpu_count() or 1)); p.add_argument('--seed',type=int,default=42)
    p.add_argument('--data-scale',type=float,default=1.0); p.add_argument('--save-every',type=int,default=2000)
    p.add_argument('--eval-every',type=int,default=10000); p.add_argument('--eval-samples',type=int,default=512)
    p.add_argument('--log-every',type=int,default=100); p.add_argument('--hard-margin',type=float,default=.15)
    p.add_argument('--hard-margin-weight',type=float,default=2.0)
    p.add_argument('--paws-weight',type=float,default=2.0)
    p.add_argument('--paws-soft-weight',type=float,default=.5)
    p.add_argument('--curriculum-steps',type=int,default=50000,help='Original phase horizon; independent of maximum step budget.')
    p.add_argument('--decay-steps',type=int,default=500000,help='Cosine decay reaches LR floor at this step; then stays at floor.')
    p.add_argument('--min-steps',type=int,default=100000,help='Do not early-stop before this many total steps.')
    p.add_argument('--patience',type=int,default=20,help='Validation checks without material improvement; 0 disables.')
    p.add_argument('--min-delta',type=float,default=.0005,help='Minimum absolute composite improvement that resets patience.')
    p.add_argument('--reset-early-stopping',action='store_true',help='Explicitly reset patience when resuming a stopped run.')
    p.add_argument('--backend',choices=['auto','faiss','numpy','reference'],default='auto',help='Native FAISS preferred; NumPy2 bit count or reference fallback.')
    p.add_argument('--encoder-threads',type=int,default=1,help='Single-query Torch CPU threads.')
    p.add_argument('--search-threads',type=int,default=1,help='FAISS CPU threads; single-query default 1.')
    p.add_argument('--eager',action='store_true',help='Disable validated TorchScript encoder optimization.')
    p.add_argument('--ann',action='store_true',help='Also build a binary HNSW index and measure its recall/latency.')
    p.add_argument('--ann-m',type=int,default=16)
    p.add_argument('--ann-ef-construction',type=int,default=80)
    p.add_argument('--ann-ef-search',type=int,default=256)
    p.add_argument('--benchmark-dataset',choices=['scifact','nfcorpus','fiqa','quora'],default='scifact')

    p.add_argument('--trust-stella-code',action='store_true',help='Explicit consent to execute pinned public Stella custom model code.')
    p.add_argument('--teacher-max-len',type=int,default=256)
    p.add_argument('--retrieval-batch',type=int,default=256,help='Exact effective contrastive batch via gradient caching.')
    p.add_argument('--microbatch',type=int,default=64)
    p.add_argument('--corpus-records',type=int,default=20000000,help='Requested expanded-source budget; actual counts may be lower.')
    p.add_argument('--min-coverage',type=float,default=.25,help='Fraction of broad disk corpus consumed before patience can stop training.')
    p.add_argument('--allow-source-shortfall',action='store_true',help='Explicitly allow unavailable broad sources; report gaps.')
    p.add_argument('--include-paq',action='store_true',help='Optional published automatically generated QA, excluded by default.')
    p.add_argument('--minilm',action='store_true',help='Benchmark MiniLM FP32 and random binary on same test corpus.')
    p.add_argument('--plane-weights',type=int,nargs=5,default=None,help='Optional candidate rerank weights P1..P5. Select on development data, not test.')
    p.add_argument('--minilm-max-len',type=int,default=256,help='MiniLM token budget; 0 matches student query and passage budgets.')
    p.add_argument('--dev-datasets',default='scifact,nfcorpus,fiqa',help='Use train SciFact and validation NFCorpus/FiQA qrels, never test labels.')
    p.add_argument('--skip-msmarco',action='store_true'); p.add_argument('--skip-filtered-marco',action='store_true')
    p.add_argument('--skip-word-validation',action='store_true'); p.add_argument('--skip-baseline',action='store_true')
    p.add_argument('--no-amp',action='store_true'); p.add_argument('--no-external-eval',action='store_true')
    p.add_argument('--flat-baseline',action='store_true',help='Disable cell-anchor coupling; retains protected P2 and prefix training.')
    p.add_argument('--latest',action='store_true'); p.add_argument('--candidates',type=int,default=100)
    p.add_argument('--compare-mode',choices=['full','lexical','coarse','context'],default='full')
    p.add_argument('--index-size',type=int,default=100000); p.add_argument('--speed-queries',type=int,default=10)
    modes=p.add_mutually_exclusive_group(); modes.add_argument('--resume',action='store_true'); modes.add_argument('--self-test',action='store_true')
    modes.add_argument('--compare',nargs='+'); modes.add_argument('--benchmark',action='store_true'); modes.add_argument('--baseline-only',action='store_true'); modes.add_argument('--speed-test',action='store_true'); modes.add_argument('--teacher-test',action='store_true',help='Load and probe the selected teacher only.'); modes.add_argument('--prepare-data',action='store_true'); modes.add_argument('--prepare-teacher',action='store_true'); modes.add_argument('--repair-teacher-cache',action='store_true',help='Recover prepared Stella vectors into a separate clean database; recompute missing entries, then atomically switch this plan. Stop other cache writers first.'); modes.add_argument('--encoder-speed-test',action='store_true')
    args=p.parse_args(); args.explicit=[x[2:].split('=')[0].replace('-','_') for x in sys.argv[1:] if x.startswith('--')]
    if args.self_test: self_test(); v4_self_test(); native_v41_self_test(); teacher_repair_self_test(); return
    if min(args.retrieval_batch,args.microbatch,args.teacher_max_len)<2 or args.minilm_max_len<0 or args.corpus_records<1 or not 0<=args.min_coverage<=1: p.error('Invalid V4 configuration')
    if args.plane_weights is not None and (min(args.plane_weights)<0 or not any(args.plane_weights)): p.error('Plane weights must be nonnegative and not all zero')
    if min(args.teacher_records,args.teacher_every,args.teacher_prep_chunk,args.encoder_probes,args.query_len,args.passage_len,args.teacher_batch,args.encoder_threads)<1: p.error("Invalid offline teacher or encoder probe settings")
    if args.architecture=='hdc_native' and max(args.query_len,args.passage_len)>1024: p.error('HDC-native supports at most 1024 tokens per sequence to preserve exact integer accumulation in FP32 training.')
    if args.encoder_speed_test: encoder_speed_test(args); return
    if args.repair_teacher_cache: repair_offline_teacher(args); return
    if args.prepare_teacher: prepare_offline_teacher(args); return
    if args.prepare_data:
        cache=Path(args.cache); cache.mkdir(parents=True,exist_ok=True); datasets_for_training(args,cache); say(json.dumps(args.data_manifest,indent=2)); return
    if args.compare is not None:
        if len(args.compare)<2: p.error('--compare requires anchor and candidate')
        torch.set_num_threads(args.cpu_threads); compare(args); return
    if min(args.steps if args.steps is not None else 1000000,args.batch_size,args.query_len,args.passage_len,args.cpu_threads,args.eval_every,args.eval_samples,args.save_every,args.log_every,args.warmup,args.bge_every,args.teacher_batch,args.candidates)<1 or args.batch_size<2 or args.teacher_cache<0 or not 0<args.data_scale<=1 or not 0<args.embedding_lr_scale<=1 or not 0<=args.hard_margin<=2 or any(not math.isfinite(v) or v<0 for v in [args.geometry_weight,args.bge_weight,args.hard_margin_weight]) or not math.isfinite(args.lr) or args.lr<=0 or (args.continue_lr is not None and (not math.isfinite(args.continue_lr) or args.continue_lr<=0)):
        p.error('Invalid training/benchmark settings.')
    if min(args.curriculum_steps,args.decay_steps,args.encoder_threads,args.search_threads,args.ann_m,args.ann_ef_construction,args.ann_ef_search)<1 or args.min_steps<0 or args.patience<0 or not all(math.isfinite(x) and x>=0 for x in (args.min_delta,args.paws_weight,args.paws_soft_weight)):
        p.error('Invalid Turbo training or search settings.')
    if args.reset_early_stopping and not args.resume: p.error('--reset-early-stopping requires --resume')
    if args.teacher_test:
        torch.set_num_threads(args.cpu_threads)
        device=device_for(args.device)
        if args.teacher=='potion': p.error('Choose stella or bge for teacher-test')
        teacher=StellaTeacher(args,Path(args.cache),device) if args.teacher=='stella' else BGETeacher(args,Path(args.cache),device)
        if isinstance(teacher,StellaTeacher): teacher.preflight()
        texts=['dog and wolf','a domestic canine','a computer processor','dog and wolf']
        vectors=teacher.encode(texts,[32]*len(texts),[False]*len(texts),device)
        if not torch.isfinite(vectors).all() or not torch.allclose(vectors[0],vectors[3],atol=1e-5,rtol=1e-5):
            raise RuntimeError(f'{args.teacher} teacher smoke test failed.')
        say(json.dumps({'backend':args.teacher,'shape':list(vectors.shape),'similarity':(vectors@vectors.T).cpu().tolist()},indent=2)); return
    if args.speed_test:
        if args.index_size<10 or args.speed_queries<1: p.error('Index size must be >=10 and speed queries >=1')
        speed_test(args); return
    if args.benchmark: benchmark(args); return
    if args.baseline_only:
        torch.set_num_threads(args.cpu_threads); device=device_for(args.device); cache=Path(args.cache)
        tok,table,cfg,_=load_potion(args.variant,cache); static=StaticTeacher(table,cfg).to(device)
        baseline_eval(static,tok,cache,device,args,external=True); return
    train(args)


# ----------------------------- V4 extensions -----------------------------
STELLA_REPO='NovaSearch/stella_en_400M_v5'
# Official repository revision containing the updated attention implementation.
STELLA_REV='ffeb2b7ee715c226d4ffe5e4619f7dbb48624c20'
STELLA_RETRIEVAL='Instruct: Given a web search query, retrieve relevant passages that answer the query.\nQuery: '
STELLA_SIMILARITY='Instruct: Retrieve semantically similar text.\nQuery: '


def text_hash(text):
    return hashlib.blake2b(normalized(text).encode('utf-8'),digest_size=16).digest()


def record_hash(a,p,n=''):
    return hashlib.blake2b(b'\0'.join(text_hash(t) for t in (a,p,n)),digest_size=16).digest()


def load_stella_source(cache,download=None):
    """Compile pinned upstream source, then import it without HF's dynamic-code cache.

    The caller must have explicit permission to execute the repository code.
    Never edit the user's cached files and never silently switch model revisions.
    """
    import sys
    import types
    if download is None:
        from huggingface_hub import hf_hub_download as download
    compiled={}; digest=hashlib.sha256()
    opts=dict(revision=STELLA_REV,cache_dir=str(cache/'models'))
    for name in ('configuration','modeling'):
        filename=name+'.py'
        for attempt in range(2):
            path=Path(download(STELLA_REPO,filename,**opts,force_download=bool(attempt)))
            raw=path.read_bytes()
            try:
                code=compile(raw,str(path),'exec',dont_inherit=True)
                break
            except SyntaxError as e:
                if attempt:
                    raise RuntimeError(f'Pinned Stella source {filename} is invalid even after a fresh download: {e}') from e
                say(f'Stella {filename} failed syntax validation; refetching pinned source once.')
        digest.update(filename.encode('ascii')); digest.update(raw)
        compiled[name]=(path,code)
    fingerprint=digest.hexdigest()
    package='_mp_hdc_stella_'+STELLA_REV+'_'+fingerprint[:16]
    if package+'.configuration' not in sys.modules or package+'.modeling' not in sys.modules:
        root=types.ModuleType(package); root.__path__=[]; root.__package__=package
        sys.modules[package]=root
        try:
            for name,(path,code) in compiled.items():
                fullname=package+'.'+name
                mod=types.ModuleType(fullname); mod.__file__=str(path); mod.__package__=package
                sys.modules[fullname]=mod
                setattr(root,name,mod)
                exec(code,mod.__dict__)
        except BaseException:
            for name in (package+'.modeling',package+'.configuration',package):
                sys.modules.pop(name,None)
            raise
    say(f'Stella source syntax validated: revision {STELLA_REV[:12]}, source SHA256 {fingerprint[:16]}; isolated module loader.')
    return sys.modules[package+'.configuration'].NewConfig,sys.modules[package+'.modeling'].NewModel,fingerprint


class StellaTeacher:
    """Pinned published Stella, masked mean + official 1024-D dense head.

    Only the training teacher uses Transformers. Persistent SQLite cache stores
    normalized FP16 vectors keyed by model revision, instruction and text budget.
    """
    def __init__(self,args,cache,device,db_path=None):
        if not args.trust_stella_code:
            raise RuntimeError('Review the pinned Stella repository code, then pass --trust-stella-code.')
        import transformers
        from transformers import BertTokenizerFast
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        self.device=device_for(args.teacher_device) if args.teacher_device!='auto' else device
        self.batch=args.teacher_batch; self.max_len=args.teacher_max_len
        self.cache=OrderedDict(); self.capacity=args.teacher_cache
        dtype=torch.float16 if self.device.type=='cuda' else torch.float32
        if self.device.type=='cuda' and torch.cuda.is_bf16_supported(): dtype=torch.bfloat16
        opts=dict(revision=STELLA_REV,cache_dir=str(cache/'models'))
        try:
            Config,Model,source_fingerprint=load_stella_source(cache)
            self.tok=BertTokenizerFast.from_pretrained(STELLA_REPO,**opts)
            config=Config.from_pretrained(STELLA_REPO,**opts,
                    use_memory_efficient_attention=False,unpad_inputs=False)
            self.model,info=Model.from_pretrained(STELLA_REPO,**opts,config=config,
                    use_safetensors=True,attn_implementation='eager',torch_dtype=dtype,
                    output_loading_info=True)
            # Never distill from a model with randomly initialized parameters.
            params=set(dict(self.model.named_parameters()))
            missing=[k for k in info.get('missing_keys',[]) if k in params or k.removeprefix('new.') in params]
            if missing or info.get('mismatched_keys') or info.get('error_msgs'):
                raise RuntimeError(f'Stella weight loading incomplete: {info}')
            self.model.eval()
            path=hf_hub_download(STELLA_REPO,'2_Dense_1024/model.safetensors',**opts)
            weights={k.removeprefix('linear.'):v for k,v in load_file(path).items()}
            self.head=nn.Linear(self.model.config.hidden_size,1024)
            self.head.load_state_dict(weights,strict=True)
        except Exception as e:
            raise RuntimeError(f'Stella loading failed at pinned revision {STELLA_REV[:12]} with Torch {torch.__version__}, Transformers {transformers.__version__}: {type(e).__name__}: {e}') from e
        self.model.to(device=self.device,dtype=dtype).requires_grad_(False)
        self.head.to(device=self.device,dtype=torch.float32).eval().requires_grad_(False)
        cache.mkdir(parents=True,exist_ok=True)
        # Version the key by numerical backend as well as model/config.
        self.namespace=f'{STELLA_REPO}@{STELLA_REV}|{source_fingerprint}|1024|eager|{dtype}|{torch.__version__}|{transformers.__version__}|v2'
        self.db_path=Path(db_path) if db_path is not None else cache/LEGACY_STELLA_CACHE
        self.db=open_teacher_db(self.db_path,readonly=False)
        say(f'Stella 1024-D on {self.device} ({dtype}); persistent FP16 cache; teacher max tokens {self.max_len}.')

    @torch.no_grad()
    def _encode_batch(self,texts,maxlen):
        inputs=self.tok(texts,padding=True,truncation=True,max_length=maxlen,return_tensors='pt')
        inputs={k:v.to(self.device) for k,v in inputs.items()}
        hidden=self.model(**inputs)[0].float()
        mask=inputs['attention_mask'].unsqueeze(-1)
        pooled=(hidden*mask).sum(1)/mask.sum(1).clamp_min(1)
        vec=F.normalize(self.head(pooled),dim=-1)
        if not torch.isfinite(vec).all() or bool((vec.norm(dim=-1)<.9).any()): raise FloatingPointError('Invalid Stella teacher vectors')
        return vec.cpu().half()

    @torch.no_grad()
    def preflight(self):
        # Use uncached forward passes to exercise attention masks and the head.
        short='dog and wolf'
        long='A domestic canine is an animal, not a computer processor.'
        solo=self._encode_batch([short],64).float()
        batched=self._encode_batch([short,long],64).float()
        cosine=float(F.cosine_similarity(solo,batched[:1]).item())
        if solo.shape!=(1,1024) or batched.shape!=(2,1024) or cosine<.995:
            raise RuntimeError(f'Stella forward/padding probe failed: cosine={cosine:.6f}')
        queries=self.encode([short,short,long],[32,32,64],[True,'s2s',False],self.device)
        if queries.shape!=(3,1024) or not torch.isfinite(queries).all():
            raise RuntimeError('Stella retrieval/similarity prompt probe failed')
        say(f'Stella preflight passed: 1024-D, padding cosine {cosine:.6f}, retrieval and similarity prompts.')

    @torch.no_grad()
    def encode(self,texts,lengths,query_flags,device):
        # Flags may be True (retrieval query), False (plain document), or 's2s'.
        specs=stella_specs(self.namespace,self.max_len,texts,lengths,query_flags)
        unique={k:(t,l) for k,t,l in specs}; found={}
        missing=[]
        for k in unique:
            if k in self.cache:
                found[k]=self.cache[k]; self.cache.move_to_end(k)
            else: missing.append(k)
        for k,blob in strict_teacher_read(self.db,missing,self.db_path).items():
            found[k]=torch.from_numpy(np.frombuffer(blob,dtype='<f2').copy())
        todo=[k for k in missing if k not in found]
        for limit in sorted({unique[k][1] for k in todo}):
            group=sorted((k for k in todo if unique[k][1]==limit),key=lambda k:len(unique[k][0]))
            off=0
            while off<len(group):
                chunk=group[off:off+self.batch]
                try:
                    vals=self._encode_batch([unique[k][0] for k in chunk],limit)
                except torch.cuda.OutOfMemoryError:
                    if self.batch<=1 or self.device.type!='cuda': raise
                    self.batch=max(1,self.batch//2)
                    torch.cuda.empty_cache()
                    say(f'Stella teacher CUDA OOM; reducing teacher microbatch to {self.batch} and retrying.')
                    continue
                for k,v in zip(chunk,vals): found[k]=v.clone()
                try:
                    self.db.executemany('INSERT OR IGNORE INTO embeddings VALUES (?,?)',[(k,found[k].numpy().astype('<f2',copy=False).tobytes()) for k in chunk])
                except sqlite3.DatabaseError as exc:
                    if is_cache_corruption(exc): raise cache_repair_error(self.db_path) from exc
                    raise
                off+=len(chunk)
        try: self.db.commit()
        except sqlite3.DatabaseError as exc:
            if is_cache_corruption(exc): raise cache_repair_error(self.db_path) from exc
            raise
        if self.capacity:
            for k,v in found.items():
                self.cache[k]=v; self.cache.move_to_end(k)
                while len(self.cache)>self.capacity: self.cache.popitem(last=False)
        return F.normalize(torch.stack([found[k] for k,_,_ in specs]).to(device,dtype=torch.float32),dim=-1)


# Quotas are scalable targets, not claims about retained records. StackExchange
# is split by domain; small communities remain useful independently of size.
# (name, repo, config, columns, task, quota)
BROAD_SPECS=[
 ('MSMARCO-large',MARCO,'triplet-hard',('query','positive','negative'),'retrieval',6000000),
 ('S2ORC-abstract','sentence-transformers/s2orc','title-abstract-pair',('title','abstract'),'retrieval',4000000),
 ('S2ORC-citations','sentence-transformers/s2orc','title-citation-pair',('title','citation'),'semantic',1500000),
 ('GooAQ','sentence-transformers/gooaq','pair',('question','answer'),'retrieval',2800000),
 ('WikiAnswers','sentence-transformers/wikianswers-duplicates','pair',('anchor','positive'),'semantic',3000000),
 ('AmazonQA','sentence-transformers/amazon-qa','pair',('query','answer'),'retrieval',1000000),
 ('YahooQA','sentence-transformers/yahoo-answers','question-answer-pair',('question','answer'),'retrieval',600000),
 ('SPECTER','sentence-transformers/specter','triplet',('anchor','positive','negative'),'semantic',600000),
 ('HotpotQA','sentence-transformers/hotpotqa','triplet',('anchor','positive','negative'),'retrieval',80000),
 ('StackDuplicate','sentence-transformers/stackexchange-duplicates','title-title-pair',('title1','title2'),'semantic',250000),
]
# The domain subsets use the published title/answer fields; schema checked on load.
STACK_REPO='flax-sentence-embeddings/stackexchange_title_best_voted_answer_jsonl'
for _domain,_quota in [('money',29000),('economics',8500),('quant',12500),('health',4300),('stats',110000),('serverfault',230000),('superuser',340000),('physics',135000),('softwareengineering',49000),('mathoverflow',80000),('askubuntu',250000),('law',15000),('security',49000),('engineering',8000)]:
    BROAD_SPECS.append(('Stack-'+_domain,STACK_REPO,_domain,('title_body','upvoted_answer'),'retrieval',_quota))


class DiskRows:
    def __init__(self,db,name,count): self.db=db; self.name=name; self.count=int(count)
    def __len__(self): return self.count
    def __getitem__(self,i):
        if not 0<=i<self.count: raise IndexError(i)
        row=self.db.execute('SELECT a,p,n FROM rows WHERE source=? AND idx=?',(self.name,int(i))).fetchone()
        if row is None: raise RuntimeError('Missing disk corpus row')
        return Triplet(*row)
    def take(self,start,n):
        # Ingestion order is shuffled; contiguous batches avoid random SSD I/O.
        n=min(n,self.count); start%=self.count; end=start+n
        def read(a,b):
            return [Triplet(*r) for r in self.db.execute('SELECT a,p,n FROM rows WHERE source=? AND idx>=? AND idx<? ORDER BY idx',(self.name,a,b))]
        out=read(start,min(end,self.count))
        if end>self.count: out+=read(0,end-self.count)
        if len(out)!=n: raise RuntimeError('Disk corpus row count mismatch')
        return out


def benchmark_identity_block(cache):
    # Only identities/text, never test relevance judgments or scores.
    blocked=set()
    for name in ('scifact','nfcorpus','fiqa','quora'):
        for cfg in ('corpus','queries'):
            ds=load_public('BeIR/'+name,cfg,cfg,cache)
            for r in ds:
                text=r.get('text') or ''; title=r.get('title') or ''
                for t in (text,title,(title+' '+text).strip()):
                    if t: blocked.add(text_hash(t))
    for split in ('validation','test'):
        for r in load_public(STSB,'default',split,cache):
            blocked.update((text_hash(r['sentence1']),text_hash(r['sentence2'])))
    say(f'Exact-text exclusion set: {len(blocked):,} texts (test labels never loaded).')
    return blocked


def stream_public(repo,cfg,cache,revision,seed,skip=0):
    from datasets import load_dataset
    # Prefer a deterministic bounded shuffle; it randomizes shard order and a
    # local buffer, not a perfect uniform sample from the whole collection.
    if repo==STACK_REPO:
        from huggingface_hub import HfApi
        files=HfApi().list_repo_files(repo,repo_type='dataset',revision=revision)
        names=sorted(f for f in files if f.startswith(cfg+'/train/') and f.endswith('.parquet'))
        if not names: raise RuntimeError(f'No converted Parquet train files for {repo}/{cfg} at {revision}')
        paths=[f'hf://datasets/{repo}@{revision}/{f}' for f in names]
        ds=load_dataset('parquet',data_files={'train':paths},split='train',streaming=True,cache_dir=str(cache/'hf'))
    else:
        ds=load_dataset(repo,cfg,split='train',streaming=True,revision=revision,cache_dir=str(cache/'hf'))
    ds=ds.shuffle(seed=seed,buffer_size=8192)
    if skip: ds=ds.skip(skip)
    return iter(ds)


def extract_public(row,cols,repo):
    if repo==STACK_REPO and not all(k in row for k in cols):
        # Published legacy JSONL exports may use a two-item 'text' list.
        if isinstance(row.get('text'),(list,tuple)) and len(row['text'])==2:
            a,p=row['text']; n=''
        elif isinstance(row.get('question'),str) and isinstance(row.get('answer'),str):
            a,p=row['question'],row['answer']; n=''
        else: raise RuntimeError(f'Unsupported StackExchange columns: {list(row)}')
    else:
        if not all(k in row for k in cols): raise RuntimeError(f'{repo}: expected {cols}; got {list(row)}')
        a,p=row[cols[0]],row[cols[1]]; n=row[cols[2]] if len(cols)==3 else ''
    if not valid_text(a) or not valid_text(p) or (len(cols)==3 and not valid_text(n)): return None
    a,p,n=a.strip()[:16000],p.strip()[:16000],n.strip()[:16000]
    if normalized(a)==normalized(p) or (n and normalized(p)==normalized(n)): return None
    return a,p,n


def prepare_broad(args,cache,core,blocked):
    from huggingface_hub import HfApi
    specs=[s for s in BROAD_SPECS if not (args.skip_msmarco and s[1]==MARCO)]
    if args.skip_filtered_marco: specs=[(n,r,'triplet-all' if r==MARCO else c,cols,t,q) for n,r,c,cols,t,q in specs]
    if args.include_paq: specs.append(('PAQ','sentence-transformers/paq','pair',('query','answer'),'retrieval',3000000))
    total=sum(s[-1] for s in specs)
    core_keys={record_hash(r.a,r.p,r.n) for s in core if s.task=='retrieval' for r in s.rows}
    exclusions=hashlib.sha256(b''.join(sorted(blocked))+b''.join(sorted(core_keys))).hexdigest()
    key=hashlib.sha256(json.dumps([specs,args.corpus_records,args.seed,exclusions,'v4-2']).encode()).hexdigest()[:16]
    root=cache/'v4_corpus'/key; root.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect(str(root/'corpus.sqlite'),timeout=120)
    db.execute('PRAGMA journal_mode=WAL'); db.execute('PRAGMA synchronous=NORMAL')
    db.execute('CREATE TABLE IF NOT EXISTS rows (source TEXT, idx INTEGER, fingerprint BLOB UNIQUE NOT NULL, a TEXT, p TEXT, n TEXT, PRIMARY KEY(source,idx)) WITHOUT ROWID')
    db.execute('CREATE TABLE IF NOT EXISTS progress (source TEXT PRIMARY KEY, revision TEXT, scanned INTEGER, retained INTEGER, status TEXT)')
    db.commit()
    report=[]; sources=[]; api=HfApi()
    say(f'Disk-backed corpus: {root}; free disk {shutil.disk_usage(root).free/1e9:.1f} GB. Teacher cache is incremental and may grow substantially.')
    for name,repo,cfg,cols,task,quota in specs:
        target=max(1,round(args.corpus_records*quota/total))
        old=db.execute('SELECT revision,scanned,retained,status FROM progress WHERE source=?',(name,)).fetchone()
        revision,scanned,count,status=old if old else (None,0,0,'new')
        try:
            if status!='complete':
                if revision is None: revision=api.dataset_info(repo,revision='refs/convert/parquet' if repo==STACK_REPO else None).sha
                if not revision: raise RuntimeError('Unable to pin dataset revision')
                say(f'Preparing {name}: {count:,}/{target:,}, scanned {scanned:,}; {repo}@{revision[:10]}')
                iterator=stream_public(repo,cfg,cache,revision,args.seed,scanned) if count<target else ()
                since=0
                for row in iterator:
                    scanned+=1; since+=1
                    rec=extract_public(row,cols,repo)
                    if rec:
                        a,p,n=rec; ah=text_hash(a)
                        # Same normalized query hash partition as Turbo's NQ/MARCO.
                        held=int.from_bytes(hashlib.blake2b(' '.join(a.lower().split()).encode(),digest_size=8).digest(),'little')%50==0
                        if not held and not any(text_hash(t) in blocked for t in rec if t):
                            fp=record_hash(*rec)
                            if fp not in core_keys:
                                cursor=db.execute('INSERT OR IGNORE INTO rows VALUES (?,?,?,?,?,?)',(name,count,fp,a,p,n))
                                count+=int(cursor.rowcount==1)
                    if since>=5000 or count>=target:
                        db.execute('INSERT OR REPLACE INTO progress VALUES (?,?,?,?,?)',(name,revision,scanned,count,'partial')); db.commit(); since=0
                        if scanned%50000<5000 or count>=target: say(f'  {name}: {count:,}/{target:,} retained; {scanned:,} scanned')
                    if count>=target: break
                status='complete'
                db.execute('INSERT OR REPLACE INTO progress VALUES (?,?,?,?,?)',(name,revision,scanned,count,status)); db.commit()
            if not count: raise RuntimeError('No valid records retained')
        except Exception as e:
            db.rollback()  # only complete, committed chunks survive an interruption/failure
            if not args.allow_source_shortfall: raise RuntimeError(f'Cannot prepare {name}. Resume preparation with the same flags after resolving the source, or explicitly allow shortfall.') from e
            old=db.execute('SELECT revision,scanned,retained,status FROM progress WHERE source=?',(name,)).fetchone()
            revision,scanned,count,status=old if old else (revision,0,0,'failed')
            say(f'WARNING: {name} incomplete: {e}'); status='partial_error'
        report.append(dict(name=name,repo=repo,config=cfg,revision=revision,target=target,scanned=scanned,retained=count,status=status))
        if count: sources.append(Source(name,task,DiskRows(db,name,count)))
    if not sources: raise RuntimeError('No expanded training data available')
    write_json(root/'manifest.json',report)
    say(f'Expanded corpus: {sum(len(s.rows) for s in sources):,} retained, requested {args.corpus_records:,}.')
    return sources,report


def datasets_for_training(args,cache):
    core,valid=original_datasets_for_training(args,cache)
    if not args.skip_word_validation: valid.append(load_word_validation(cache,core))
    blocked=benchmark_identity_block(cache)
    # Also exclude direct validation overlap from newly added sources, with the
    # exceptions of common single words (which would destroy lexical training).
    for s in valid:
        if s.task not in ('lexical','word_eval'):
            for r in s.rows:
                for t in (r.a,r.b if isinstance(r,Pair) else r.p): blocked.add(text_hash(t))
    for s in core:
        if s.task=='lexical': continue
        s.rows=[r for r in s.rows if not any(text_hash(t) in blocked for t in ([r.a,r.b] if isinstance(r,Pair) else [r.a,r.p,r.n]) if t)]
        if not s.rows: raise RuntimeError('Evaluation exclusion emptied '+s.name)
    extra,manifest=prepare_broad(args,cache,core,blocked)
    core_digest=hashlib.sha256()
    for source in core:
        core_digest.update(source.name.encode())
        for r in source.rows:
            if isinstance(r,Pair): core_digest.update(record_hash(r.a,r.b,repr(r.targets)))
            else: core_digest.update(record_hash(r.a,r.p,r.n))
    args.data_manifest={'broad':manifest,'core':{s.name:len(s.rows) for s in core},'core_fingerprint':core_digest.hexdigest(),'seed':args.seed,'excluded_text_count':len(blocked)}
    return core+extra,valid


def choose_batch(sources,rng,progress,args):
    phase=curriculum_phase(progress)
    weights=[{'lexical':.28,'paws':.05,'nli':.07,'sts':.15,'retrieval':.30,'semantic':.15},
             {'lexical':.12,'paws':.12,'nli':.10,'sts':.06,'retrieval':.42,'semantic':.18},
             {'lexical':.10,'paws':.08,'nli':.08,'sts':.05,'retrieval':.50,'semantic':.19},
             {'lexical':.10,'paws':.10,'nli':.09,'sts':.06,'retrieval':.47,'semantic':.18}][phase]
    tasks=[t for t in weights if any(s.task==t for s in sources)]
    task=rng.choices(tasks,weights=[weights[t] for t in tasks])[0]
    eligible=[s for s in sources if s.task==task]
    def w(s):
        if isinstance(s.rows,DiskRows):
            # Temper size; favor underexposed sources and finance/medicine.
            f=min(1,args.coverage.get(s.name,0)/len(s.rows))
            domain=2.5 if s.name in ('Stack-money','Stack-economics','Stack-quant','Stack-health') else 1.
            return domain*max(.25,math.sqrt(len(s.rows)/100000))*(1.5-f)
        return .8 if task in ('retrieval','semantic') else (2. if s.name=='Counter-Fitting' else 1.)
    src=rng.choices(eligible,weights=[w(s) for s in eligible])[0]
    n=min(len(src.rows),args.retrieval_batch if task in ('retrieval','semantic') else args.batch_size)
    prepared=getattr(args,'_teacher_ready',{}).get(src.name,0)
    if getattr(args,'_use_teacher_batch',False) and task in ('retrieval','semantic') and prepared>=2:
        n=min(n,prepared)
        pos=rng.randrange(prepared)
        if isinstance(src.rows,DiskRows):
            first=min(n,prepared-pos)
            rows=src.rows.take(pos,first)
            if first<n: rows+=src.rows.take(0,n-first)
        else: rows=[src.rows[(pos+j)%prepared] for j in range(n)]
        # Conservative coverage: only the separate sequential broad-data cursor
        # counts toward the early-stop coverage gate, not repeated teacher rows.
        args._batch_has_teacher=True
        return src,rows
    if isinstance(src.rows,DiskRows):
        pos=args.coverage.get(src.name,0); rows=src.rows.take(pos,n); args.coverage[src.name]=pos+n
    else: rows=rng.sample(src.rows,n)
    return src,rows


def coverage_ready(args):
    manifest=getattr(args,'data_manifest',{}).get('broad',[])
    total=sum(r['retained'] for r in manifest)
    if not total: return True
    seen=sum(min(r['retained'],getattr(args,'coverage',{}).get(r['name'],0)) for r in manifest)
    say(f'Broad record coverage: {seen:,}/{total:,} ({seen/total:.2%}); early-stop gate {args.min_coverage:.0%}')
    return seen/total>=args.min_coverage


def duplicate_mask(rows,device):
    # Avoid a Python O(B^2) list construction for large contrastive batches.
    def labels(values):
        mapping={}; return torch.tensor([mapping.setdefault(normalized(v),len(mapping)) for v in values],device=device)
    a=labels([r.a for r in rows]); p=labels([r.p for r in rows])
    return ((a[:,None]==a[None,:])|(p[:,None]==p[None,:]))&~torch.eye(len(rows),device=device,dtype=torch.bool)


def listwise_v4(bits,rows,teacher,args,task):
    b=len(rows); a=protected(bits[:b]); p=protected(bits[b:2*b]); n=protected(bits[2*b:]) if rows[0].n else None
    dup=duplicate_mask(rows,bits.device); labels=torch.arange(b,device=bits.device)
    t=None
    if teacher is not None:
        t=teacher[:b]@teacher[b:2*b].T
        # All other positives are potential candidates, not necessarily negatives.
        # Mask exact duplicates and unusually strong teacher-rated false negatives
        # from the *label* loss but retain them in the teacher distribution.
        tpositive=t.diag(); false_neg=(t>=tpositive[:,None]-.025)&~torch.eye(b,device=t.device,dtype=torch.bool)
        tk=t.masked_fill(dup,-1e4)
        if n is not None: tk=torch.cat((tk,(teacher[:b]*teacher[2*b:]).sum(-1,keepdim=True)),1)
    else: false_neg=torch.zeros_like(dup)
    scores=torch.bmm(a.transpose(0,1),p.transpose(0,1).transpose(1,2))/bits.shape[-1]
    # Store prefix scores separately; P2 remains detached in retrieval.
    scores=scores.cumsum(0)/torch.arange(1,6,device=bits.device)[:,None,None]
    valid=valid_hard_negatives(rows,bits.device) if n is not None else None
    if n is not None:
        neg=(a*n).mean(-1).cumsum(1)/torch.arange(1,6,device=bits.device)
        scores=torch.cat((scores,neg.T.unsqueeze(-1)),dim=-1)
        if teacher is not None:
            tn=(teacher[:b]*teacher[2*b:]).sum(-1)
            valid=valid & (tpositive-tn>.035)
            tk[:, -1]=tk[:,-1].masked_fill(~valid,-1e4)
    mask=dup|false_neg
    if n is not None: mask=torch.cat((mask,~valid[:,None]),1)
    loss=bits.sum()*0.; kd=bits.sum()*0.
    for i,w in enumerate((.27,.13,.10,.10,.40)):
        pred=scores[i].masked_fill(mask,-1e4)
        loss=loss+w*F.cross_entropy(pred/.08,labels)
        if teacher is not None:
            kd_mask=dup if n is None else torch.cat((dup,~valid[:,None]),1)
            student=scores[i].masked_fill(kd_mask,-1e4)/.10
            prob=(tk/.06).softmax(-1)
            kd=kd+w*F.kl_div(student.log_softmax(-1),prob,reduction='batchmean')
    if n is not None: loss=loss+args.hard_margin_weight*hard_margin_loss(a,p,n,valid,args.hard_margin)
    # Teach P1 to preserve full-code neighbor distributions. Stop gradient on
    # the full-width target; teacher and label terms prevent trivial collapse.
    coarse=scores[0].masked_fill(mask,-1e4)/.10
    full=scores[-1].detach().masked_fill(mask,-1e4)/.10
    loss=loss+.20*F.kl_div(coarse.log_softmax(-1),full.softmax(-1),reduction='batchmean')
    # For noisy associations (citations, WikiAnswers), rely more on the teacher
    # than treating every linked pair as equivalent; do not use retrieval prompt.
    if task=='semantic': loss=.35*loss
    return loss,kd


def run_retrieval_v4(model,tok,source,rows,device,args,static,teacher,step,amp,phase):
    """Exact gradient caching: no-grad encoder pass, full-batch loss on logits,
    then recompute microbatches and backpropagate cached output gradients.
    The student has no dropout, and weights are unchanged between the passes.
    """
    b=len(rows); retrieval=source.task=='retrieval'; qlen=args.query_len if retrieval else args.passage_len
    groups=[([r.a for r in rows],qlen,True if retrieval else 's2s'),([r.p for r in rows],args.passage_len,False)]
    if rows[0].n: groups.append(([r.n for r in rows],args.passage_len,False))
    chunks=[]; outputs=[]; alltexts=[]; lengths=[]; flags=[]
    for texts,length,flag in groups:
        for off in range(0,len(texts),args.microbatch):
            ids=tokenize(tok,texts[off:off+args.microbatch],length,device)
            chunks.append(ids)
            with torch.no_grad(),torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=amp): outputs.append(model(ids))
        alltexts.extend(texts); lengths.extend([length]*len(texts)); flags.extend([flag]*len(texts))
    logits=torch.cat(outputs).detach().requires_grad_(True); bits=binary_ste(logits)
    # Every expanded retrieval batch receives teacher supervision, including
    # warmup. Legacy BGE fallback treats s2s as unprompted, not a retrieval query.
    teacher_vec=None
    if teacher is not None:
        flags=flags if isinstance(teacher,(StellaTeacher,OfflineStella)) else [f is True for f in flags]
        teacher_vec=teacher.encode(alltexts,lengths,flags,device)
    main,kd=listwise_v4(bits,rows,teacher_vec,args,source.task)
    # Static geometry is evaluated on a bounded sample of aligned pairs; this
    # avoids the quadratic full text-by-text tensor at 1024 queries.
    m=min(b,64); ids=torch.arange(m,device=device)
    sel=torch.cat((ids,ids+b)); sample_logits=logits[sel]; sample_bits=bits[sel]
    sa=static(tokenize(tok,[r.a for r in rows[:m]],qlen,device)); sp=static(tokenize(tok,[r.p for r in rows[:m]],args.passage_len,device))
    geom=geometry_loss(sample_bits,torch.cat((sa,sp)),source.task,m)
    # Semantic paraphrase pairs also train protected P2 toward contextual teacher
    # geometry, softly rather than forcing the noisy publisher label.
    if source.task=='semantic' and teacher_vec is not None:
        target=angular_similarity(teacher_vec[sel]); pred=sample_bits[:,1]@sample_bits[:,1].T/1024
        geom=geom+.5*F.mse_loss(pred,target)
    loss=(.20 if phase==0 else 1.)*main+args.bge_weight*kd+args.geometry_weight*geom+regularize(sample_logits,sample_bits)
    if not torch.isfinite(loss): raise FloatingPointError('Nonfinite V4 retrieval loss')
    grad=torch.autograd.grad(loss,logits)[0].detach(); offset=0
    for ids,z in zip(chunks,outputs):
        with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=amp): current=model(ids)
        current.backward(grad[offset:offset+len(z)]); offset+=len(z)
    return loss.detach(),dict(task=float(main.detach()),stella=float(kd.detach()),geometry=float(geom.detach()))


def load_development(cache,args):
    sets=[]
    for name in [s.strip() for s in args.dev_datasets.split(',') if s.strip()]:
        if name not in ('scifact','nfcorpus','fiqa'): raise ValueError('Allowed development corpora: scifact,nfcorpus,fiqa')
        split='train' if name=='scifact' else 'validation'
        corpus=load_public('BeIR/'+name,'corpus','corpus',cache)
        queries=load_public('BeIR/'+name,'queries','queries',cache)
        qrels=load_public('BeIR/'+name+'-qrels',None,split,cache)
        rel={}
        for r in qrels: rel.setdefault(str(r['query-id']),{})[str(r['corpus-id'])]=int(r['score'])
        docs=[((r.get('title') or '')+' '+r['text']).strip() for r in corpus]
        ids=np.array([str(r['_id']) for r in corpus],dtype=object)
        q=[(str(r['_id']),r['text']) for r in queries if str(r['_id']) in rel]
        if not q or not docs: raise RuntimeError('Empty development collection '+name)
        sets.append((name,split,ids,docs,q,rel))
    if not sets: raise ValueError('At least one full-corpus development collection is required.')
    return sets


@torch.inference_mode()
def encode_packed_batched(model,tok,texts,device,length,batch=128):
    return np.concatenate([pack_bits(encode_logits(model,tok,texts[i:i+batch],device,length,batch)) for i in range(0,len(texts),batch)],axis=0)


@torch.inference_mode()
def evaluate_development(model,tok,device,args):
    report={}; backend,faiss=search_backend(args)
    options=argparse.Namespace(**vars(args)); options.ann=False
    for name,split,ids,docs,qlist,rel in args._dev_sets:
        d=encode_packed_batched(model,tok,docs,device,args.passage_len,args.microbatch)
        q=encode_packed_batched(model,tok,[t for _,t in qlist],device,args.query_len,args.microbatch)
        ix=TurboSearchIndex(d,options,backend,faiss)
        full=[]; progressive=[]; recalls=[]
        for (qid,_),query in zip(qlist,q):
            a,_=ix.search(query,10,args.candidates,'full'); b,_=ix.search(query,10,args.candidates,'progressive')
            full.append(rank_metrics(ids[a],rel[qid])['ndcg@10']); progressive.append(rank_metrics(ids[b],rel[qid])['ndcg@10'])
            recalls.append(float(np.isin(a,b).mean()))
        v={'ndcg@10':float(np.mean(progressive)),'full_ndcg@10':float(np.mean(full)),'full_top10_recall':float(np.mean(recalls)),'documents':len(d),'queries':len(q),'split':split}
        report['Development-'+name]=v; say(f'Development {name}/{split}: {json.dumps(v)}')
    return report


def selection_score(report):
    _,base=original_selection_score(report)
    dev=[v for k,v in report.items() if k.startswith('Development-')]
    if not dev: raise RuntimeError('Full-corpus development metrics required for V4 selection')
    vals={'dev_progressive_ndcg':float(np.mean([v['ndcg@10'] for v in dev])),
          'dev_candidate_recovery':float(np.mean([v['full_top10_recall'] for v in dev])),**base}
    weights={'dev_progressive_ndcg':.50,'dev_candidate_recovery':.05,'filtered_mrr_with_hard_negative':.10,
             'hard_negative_win':.10,'sts_spearman':.08,'word_relatedness':.05,'paws_auc':.08,'nli_win':.04}
    present=[(weights[k],v) for k,v in vals.items() if k in weights and math.isfinite(v)]
    return sum(w*v for w,v in present)/sum(w for w,v in present),vals


def minilm_benchmark(args,doc_ids,doc_text,qlist,relevance,qlen,doc_len,backend,faiss,quantized=False):
    # Standard public all-MiniLM-L6-v2, normally its native 256-token budget.
    # Separate optional comparison; never used in training/checkpoint selection.
    from transformers import AutoModel,AutoTokenizer
    repo='sentence-transformers/all-MiniLM-L6-v2'
    if args.minilm_max_len: qlen=doc_len=min(256,args.minilm_max_len)
    tok=AutoTokenizer.from_pretrained(repo,cache_dir=str(Path(args.cache)/'models'))
    model=AutoModel.from_pretrained(repo,cache_dir=str(Path(args.cache)/'models'),use_safetensors=True).cpu().eval()
    if quantized: model=torch.ao.quantization.quantize_dynamic(model,{nn.Linear},dtype=torch.qint8).eval()
    @torch.inference_mode()
    def encode(texts,length):
        ids=tok(texts,padding=True,truncation=True,max_length=length,return_tensors='pt')
        h=model(**ids)[0]; mask=ids['attention_mask'].unsqueeze(-1)
        return F.normalize((h*mask).sum(1)/mask.sum(1).clamp_min(1),dim=-1).contiguous()
    dense=torch.cat([encode(doc_text[i:i+64],doc_len) for i in range(0,len(doc_text),64)]).numpy()
    proj=random_hyperplanes(dense.shape[1],args.seed)
    code=np.concatenate([pack_bits((torch.from_numpy(dense[i:i+512])@proj).reshape(-1,5,1024)) for i in range(0,len(dense),512)])
    ix=TurboSearchIndex(code,args,backend,faiss); di=None
    if faiss is not None: di=faiss.IndexFlatIP(dense.shape[1]); di.add(dense)
    names=('minilm_float','minilm_binary_full','minilm_binary_progressive'); quality={m:[] for m in names}; times={m:[] for m in names}
    for j,(qid,text) in enumerate(qlist):
        t=time.perf_counter(); q=encode([text],qlen); et=time.perf_counter()-t
        t=time.perf_counter(); qb=pack_bits((q@proj).reshape(-1,5,1024))[0]; pt=time.perf_counter()-t
        for mode in names:
            t=time.perf_counter()
            if mode=='minilm_float':
                ranked=di.search(q.numpy(),10)[1][0] if di is not None else topk_distance(-(dense@q.numpy()[0]),10)
            else: ranked,_=ix.search(qb,10,args.candidates,'full' if mode.endswith('full') else 'progressive')
            st=time.perf_counter()-t; quality[mode].append(rank_metrics(doc_ids[ranked],relevance[qid]))
            if j>=min(5,max(0,len(qlist)-1)): times[mode].append((st,st+et+(pt if mode!='minilm_float' else 0)))
    return {(m.replace('minilm_','minilm_int8_',1) if quantized else m):{**{k:float(np.mean([v[k] for v in quality[m]])) for k in quality[m][0]},'query_len':qlen,'passage_len':doc_len,'search_latency':latency_summary([v[0] for v in times[m]]),'end_to_end_latency':latency_summary([v[1] for v in times[m]])} for m in names}


def v4_self_test():
    import tempfile
    # Verify full extended parameter count and protected plane, plus actual
    # gradient-cached training with a deterministic tiny mock teacher.
    cfg=ModelConfig(width=448,context_width=192,context_layers=3,bottleneck=256)
    model=MPHDC(cfg); say(f'V4 Extended parameters: {sum(p.numel() for p in model.parameters()):,}')
    assert 14_000_000<=sum(p.numel() for p in model.parameters())<=16_000_000
    del model
    cfg=ModelConfig(vocab_size=64,width=24,bottleneck=16,context_width=12,context_layers=3,unk_id=1)
    model=MPHDC(cfg); static=StaticTeacher(model.emb.weight.detach(),cfg)
    class Tok:
        def no_padding(self): pass
        def token_to_id(self,t): return {'[PAD]':0,'[UNK]':1}[t]
        def enable_truncation(self,max_length): self.length=max_length
        def encode_batch(self,texts,add_special_tokens=False): return [argparse.Namespace(ids=[2+sum(map(ord,w))%50 for w in t.split()][:self.length]) for t in texts]
    class Teacher:
        def encode(self,texts,lengths,flags,device):
            return F.normalize(torch.stack([torch.randn(16,generator=torch.Generator().manual_seed(sum(map(ord,t)))) for t in texts]).to(device),dim=-1)
    args=argparse.Namespace(query_len=8,passage_len=12,microbatch=2,bge_weight=1.,geometry_weight=.75,hard_margin=.15,hard_margin_weight=2.)
    rows=[Triplet('dog '+str(i),'canine '+str(i),'bus '+str(i)) for i in range(5)]
    for task in ('retrieval','semantic'):
        model.zero_grad(set_to_none=True)
        loss,detail=run_retrieval_v4(model,Tok(),Source('mock',task,rows),rows,torch.device('cpu'),args,static,Teacher(),1,False,3)
        assert torch.isfinite(loss) and model.head.weight.grad is not None and torch.isfinite(model.head.weight.grad).all()
    # Verify cursor wrap, dedup, and coverage gate.
    with tempfile.TemporaryDirectory() as tmp:
        db=sqlite3.connect(str(Path(tmp)/'t.sqlite')); db.execute('CREATE TABLE rows(source,idx,a,p,n)')
        db.executemany('INSERT INTO rows VALUES(?,?,?,?,?)',[('mock',i,r.a,r.p,r.n) for i,r in enumerate(rows)])
        disk=DiskRows(db,'mock',len(rows)); assert disk.take(4,3)==[rows[4],rows[0],rows[1]]; db.close()
    assert not coverage_ready(argparse.Namespace(data_manifest={'broad':[{'name':'a','retained':100}]},coverage={'a':10},min_coverage=.25))
    assert coverage_ready(argparse.Namespace(data_manifest={'broad':[{'name':'a','retained':100}]},coverage={'a':25},min_coverage=.25))
    say('PASS: V4 extended parameter budget, gradient-cache training, disk row cursor and coverage gate.')


# ---------------- V4.1 native deployment and offline teacher ----------------
def stella_specs(namespace,max_len,texts,lengths,query_flags):
    specs=[]
    for t,l,q in zip(texts,lengths,query_flags):
        prefix=STELLA_SIMILARITY if q=='s2s' else (STELLA_RETRIEVAL if q else '')
        limit=min(max_len,max(64,int(l)*2+32))
        text=prefix+t[:16000]
        key=hashlib.sha256((namespace+'|'+str(limit)+'|'+text).encode()).digest()
        specs.append((key,text,limit))
    return specs


def teacher_plan_id(args):
    # Identical text ordering, prompt budgets and data manifest are required.
    payload=[args.data_manifest,args.query_len,args.passage_len,args.teacher_max_len,STELLA_REV]
    return hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':')).encode()).hexdigest()[:24]


def teacher_plan_path(cache,args):
    return cache/'stella_offline_plans'/f'{teacher_plan_id(args)}.json'


def prefix_rows(source,start,n):
    if isinstance(source.rows,DiskRows): return source.rows.take(start,n)
    return source.rows[start:start+n]


def stella_batch_specs(source,rows,args):
    retrieval=source.task=='retrieval'
    qlen=args.query_len if retrieval else args.passage_len
    b=len(rows)
    texts=[r.a for r in rows]+[r.p for r in rows]
    lengths=[qlen]*b+[args.passage_len]*b
    flags=[True if retrieval else 's2s']*b+[False]*b
    if rows[0].n:
        texts.extend(r.n for r in rows); lengths.extend([args.passage_len]*b); flags.extend([False]*b)
    return texts,lengths,flags


def allocate_teacher_records(sources,budget):
    # Cap by each source size; distribute according to sqrt(size), with
    # deliberate finance/medical domain emphasis. Largest-remainder cycling
    # redistributes unused allocations instead of overpromising small sources.
    eligible=[s for s in sources if s.task in ('retrieval','semantic') and len(s.rows)>=2]
    total=min(budget,sum(len(s.rows) for s in eligible)); alloc={s.name:0 for s in eligible}
    if total<2: raise RuntimeError('No retrieval/semantic data available for offline teacher.')
    # A tiny requested budget may omit sources; the manifest reports this.
    remaining=total
    while remaining:
        active=[s for s in eligible if alloc[s.name]<len(s.rows)]
        if not active: break
        weights=[math.sqrt(len(s.rows))*(2.5 if s.name in ('Stack-money','Stack-economics','Stack-quant','Stack-health') else 1.) for s in active]
        denom=sum(weights); initial=remaining
        for src,w in zip(active,weights):
            take=min(remaining,len(src.rows)-alloc[src.name],max(1,int(initial*w/denom)))
            alloc[src.name]+=take; remaining-=take
            if remaining==0: break
    return alloc


LEGACY_STELLA_CACHE='stella_fp16_v4.sqlite'


def plan_cache_path(cache,plan):
    name=plan.get('cache_file',LEGACY_STELLA_CACHE)
    if not isinstance(name,str) or not name.startswith('stella_fp16_') or not name.endswith('.sqlite') or Path(name).name!=name or '/' in name or '\\' in name:
        raise RuntimeError('Unsafe teacher cache filename in manifest')
    return Path(cache)/name


def is_cache_corruption(exc):
    # Python 3.10 may not expose sqlite_errorcode. Never treat lock, full-disk
    # or I/O errors as missing embeddings.
    code=getattr(exc,'sqlite_errorcode',None)
    return (code is not None and code&255 in (11,26)) or any(x in str(exc).lower() for x in ('malformed','not a database','database disk image is malformed','database corruption'))


def cache_repair_error(path):
    return RuntimeError(f'Stella cache is damaged or contains invalid vectors: {path}. Stop all teacher-cache writers; run --repair-teacher-cache --trust-stella-code with the original data/token-budget settings, then --resume. The corpus and checkpoints are not affected.')


def open_teacher_db(path,readonly=True):
    path=Path(path)
    if readonly and not path.is_file(): raise FileNotFoundError(f'Missing teacher cache: {path}. Run --repair-teacher-cache --trust-stella-code.')
    db=None
    try:
        if readonly:
            db=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True,timeout=120)
            db.execute('PRAGMA query_only=ON')
        else:
            db=sqlite3.connect(str(path),timeout=120)
            db.execute('PRAGMA journal_mode=WAL')
            # Commit durable cache chunks before advancing the external manifest.
            db.execute('PRAGMA synchronous=FULL')
            db.execute('CREATE TABLE IF NOT EXISTS embeddings (key BLOB PRIMARY KEY, vector BLOB NOT NULL) WITHOUT ROWID')
            db.commit()
        return db
    except sqlite3.DatabaseError as exc:
        if db is not None: db.close()
        if is_cache_corruption(exc): raise cache_repair_error(path) from exc
        raise


def check_teacher_db(db,path):
    say(f'Checking Stella cache integrity: {Path(path).name} (may take a few minutes for large caches).')
    try:
        result=[str(row[0]) for row in db.execute('PRAGMA quick_check(5)')]
        if result!=['ok']:
            say('SQLite quick_check: '+ '; '.join(result)[:1000])
            raise cache_repair_error(path)
        # Verify the expected schema and read access as well.
        db.execute('SELECT key,vector FROM embeddings LIMIT 1').fetchall()
    except sqlite3.DatabaseError as exc:
        if is_cache_corruption(exc) or 'no such table: embeddings' in str(exc).lower(): raise cache_repair_error(path) from exc
        raise
    say('Stella cache SQLite quick_check passed.')


def valid_teacher_blob(blob,verify_norm=False):
    if not isinstance(blob,bytes) or len(blob)!=2048: return False
    if not verify_norm: return True
    v=np.frombuffer(blob,dtype='<f2').astype(np.float32)
    return bool(np.isfinite(v).all() and .90 <= np.linalg.norm(v) <= 1.10)


def strict_teacher_read(db,keys,path,verify_norm=False):
    found={}; keys=list(dict.fromkeys(keys))
    try:
        for off in range(0,len(keys),400):
            chunk=keys[off:off+400]; marks=','.join('?' for _ in chunk)
            for k,blob in db.execute(f'SELECT key,vector FROM embeddings WHERE key IN ({marks})',chunk):
                if not valid_teacher_blob(blob,verify_norm): raise cache_repair_error(path)
                found[k]=blob
    except sqlite3.DatabaseError as exc:
        if is_cache_corruption(exc) or 'no such table: embeddings' in str(exc).lower(): raise cache_repair_error(path) from exc
        raise
    return found


def salvage_teacher_read(db,keys):
    """Best effort primary-key reads; bisect damaged batches down to individual keys.
    No mutations, no reliance on scanning a damaged b-tree, no placeholder vectors.
    """
    if db is None: return {}
    found={}; keys=list(dict.fromkeys(keys))
    def recover(chunk):
        if not chunk: return
        try:
            marks=','.join('?' for _ in chunk)
            # Materialize first: a cursor can raise after yielding some rows.
            rows=db.execute(f'SELECT key,vector FROM embeddings WHERE key IN ({marks})',chunk).fetchall()
        except sqlite3.DatabaseError as exc:
            if not is_cache_corruption(exc): raise
            if len(chunk)>1:
                mid=len(chunk)//2; recover(chunk[:mid]); recover(chunk[mid:])
            return
        for k,blob in rows:
            if valid_teacher_blob(blob,True): found[k]=blob
    for off in range(0,len(keys),400): recover(keys[off:off+400])
    return found


class OfflineStella:
    """Strict read-only FP16 cache: never constructs a teacher or runs inference."""
    def __init__(self,cache,plan,capacity=10000):
        self.namespace=plan['namespace']; self.max_len=int(plan['teacher_max_len'])
        self.cache=OrderedDict(); self.capacity=min(capacity,100000)
        self.db_path=plan_cache_path(cache,plan)
        self.db=open_teacher_db(self.db_path)

    @torch.no_grad()
    def encode(self,texts,lengths,query_flags,device):
        specs=stella_specs(self.namespace,self.max_len,texts,lengths,query_flags)
        keys=list(dict.fromkeys(k for k,_,_ in specs)); found={}
        for k in keys:
            if k in self.cache:
                found[k]=self.cache[k]; self.cache.move_to_end(k)
        missing=[k for k in keys if k not in found]
        for key,blob in strict_teacher_read(self.db,missing,self.db_path).items():
            found[key]=torch.from_numpy(np.frombuffer(blob,dtype='<f2').copy())
        if len(found)!=len(keys):
            raise RuntimeError(f'Offline Stella cache missing {len(keys)-len(found)} prepared text vectors. Run --repair-teacher-cache --trust-stella-code; no online fallback.')
        if self.capacity:
            for k,v in found.items(): self.cache[k]=v; self.cache.move_to_end(k)
            while len(self.cache)>self.capacity: self.cache.popitem(last=False)
        return F.normalize(torch.stack([found[k] for k,_,_ in specs]).to(device,dtype=torch.float32),dim=-1)


def prepare_offline_teacher(args):
    if args.teacher!='stella': raise RuntimeError('--prepare-teacher is for Stella only.')
    if not args.trust_stella_code: raise RuntimeError('Review Stella code and pass --trust-stella-code.')
    cache=Path(args.cache); cache.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(args.cpu_threads); device=device_for(args.device)
    sources,_=datasets_for_training(args,cache)
    path=teacher_plan_path(cache,args); path.parent.mkdir(parents=True,exist_ok=True)
    pending=path.with_suffix('.repair.json')
    if pending.exists(): raise RuntimeError('An interrupted teacher repair exists. Finish --repair-teacher-cache before extending preparation.')
    old=json.loads(path.read_text(encoding='utf-8')) if path.exists() else None
    db_path=plan_cache_path(cache,old or {})
    if old is not None or db_path.exists():
        if not db_path.exists(): raise cache_repair_error(db_path)
        db=open_teacher_db(db_path)
        try: check_teacher_db(db,db_path)
        finally: db.close()
    teacher=StellaTeacher(args,cache,device,db_path=db_path)
    try:
        if old is not None and old['namespace']!=teacher.namespace:
            raise RuntimeError('Prepared cache uses a different numerical teacher namespace. Use the original teacher settings or a new cache directory.')
        teacher.preflight()
        plan=old or {'version':1,'id':teacher_plan_id(args),'namespace':teacher.namespace,'teacher_max_len':args.teacher_max_len,'ready':{},'cache_file':db_path.name}
        # Never shrink the previously prepared set when extending.
        targets=allocate_teacher_records(sources,args.teacher_records)
        for key,n in plan.get('ready',{}).items(): targets[key]=max(targets.get(key,0),n)
        for key,n in plan.get('targets',{}).items(): targets[key]=max(targets.get(key,0),n)
        plan['requested_records']=max(args.teacher_records,int(plan.get('requested_records',0))); plan['targets']=targets
        write_json(path,plan)
        start=time.perf_counter(); completed=0
        say(f'Offline teacher preparation: {sum(targets.values()):,} requested rows; already prepared {sum(plan["ready"].values()):,}. This is a separate GPU-intensive job.')
        try:
            for src in sources:
                if src.name not in targets: continue
                target=targets[src.name]; pos=int(plan['ready'].get(src.name,0))
                if max(pos,target)>len(src.rows): raise RuntimeError('Teacher plan exceeds source size')
                if pos>=target: continue
                say(f'Preparing Stella {src.name}: {pos:,}/{target:,} rows')
                while pos<target:
                    n=min(args.teacher_prep_chunk,target-pos); rows=prefix_rows(src,pos,n)
                    texts,lengths,flags=stella_batch_specs(src,rows,args)
                    teacher.encode(texts,lengths,flags,torch.device('cpu'))
                    pos+=n; completed+=n; plan['ready'][src.name]=pos; write_json(path,plan)
                    say(f'  {src.name}: {pos:,}/{target:,}; new rows {completed:,}; {completed/max(.001,time.perf_counter()-start):.1f} rows/s; free disk {shutil.disk_usage(cache).free/1e9:.1f} GB')
        except KeyboardInterrupt:
            say('Teacher preparation interrupted. Rerun same command to continue from last committed chunk.'); return
        say(f'Offline teacher ready: {sum(plan["ready"].values()):,} rows; manifest {path}. Run training without --trust-stella-code.')
    finally: teacher.db.close()


def repair_offline_teacher(args):
    """Recover the exact existing plan, never overwrite the corrupt database.
    The pending repair manifest is advanced only after a durable chunk commit.
    The training plan is switched atomically after all required keys are verified.
    """
    import uuid
    if args.teacher!='stella': raise RuntimeError('--repair-teacher-cache is for Stella only.')
    if not args.trust_stella_code: raise RuntimeError('Repair may need to run Stella. Review its code and pass --trust-stella-code.')
    cache=Path(args.cache); torch.set_num_threads(args.cpu_threads)
    device=device_for(args.device)
    sources,_=datasets_for_training(args,cache)
    path=teacher_plan_path(cache,args); pending=path.with_suffix('.repair.json')
    if not path.exists(): raise RuntimeError('No matching offline plan. Use the same corpus, seed and token budgets as the original preparation.')
    old=json.loads(path.read_text(encoding='utf-8'))
    if old['id']!=teacher_plan_id(args): raise RuntimeError('Offline teacher manifest mismatch')
    old_db=plan_cache_path(cache,old)
    targets=dict(old.get('targets',{}))
    for k,n in old['ready'].items(): targets[k]=max(int(n),int(targets.get(k,0)))
    eligible={src.name:len(src.rows) for src in sources if src.task in ('retrieval','semantic')}
    if not targets or not any(n>=2 for n in targets.values()) or any(k not in eligible or not 0<=n<=eligible[k] for k,n in targets.items()):
        raise RuntimeError('Repair plan no longer matches source row counts')
    if pending.exists():
        progress=json.loads(pending.read_text(encoding='utf-8'))
        if progress.get('cache_file')==old_db.name:
            # Crash after final atomic switch but before removing journal.
            pending.unlink(); say('Repair already completed and activated.'); return
        if progress['id']!=old['id'] or progress['namespace']!=old['namespace'] or progress['targets']!=targets or progress['source_cache_file']!=old_db.name:
            raise RuntimeError('Interrupted repair does not match original plan; refusing to mix cache generations.')
    else:
        progress={**old,'version':2,'cache_file':f'stella_fp16_repair_{old["id"]}_{uuid.uuid4().hex[:12]}.sqlite',
                  'source_cache_file':old_db.name,'ready':{},'targets':targets,
                  'recovery_stats':{'salvaged_vectors':0,'recomputed_vectors':0,'already_present_vectors':0}}
        write_json(pending,progress)
    dest_path=plan_cache_path(cache,progress)
    if dest_path.exists():
        db=open_teacher_db(dest_path)
        try: check_teacher_db(db,dest_path)
        finally: db.close()
    elif any(progress['ready'].values()):
        raise RuntimeError('Repair database missing but progress exists; preserve the repair journal and restore the missing file before continuing.')
    dest=open_teacher_db(dest_path,readonly=False); original=None; teacher=None
    stats=progress['recovery_stats']; start=time.perf_counter(); session_rows=0
    try:
        if old_db.exists():
            try:
                original=open_teacher_db(old_db)
                if not original.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='embeddings'").fetchone():
                    original.close(); original=None; say('Original cache has no embeddings table; required vectors will be regenerated.')
            except (RuntimeError,sqlite3.DatabaseError) as exc:
                cause=exc.__cause__ if isinstance(exc.__cause__,sqlite3.DatabaseError) else exc
                if not isinstance(cause,sqlite3.DatabaseError) or not is_cache_corruption(cause): raise
                if original is not None: original.close(); original=None
                say('Original cache cannot be opened; missing required vectors will be regenerated.')
        else: say('Original cache file missing; required vectors will be regenerated.')
        say(f'Repairing {sum(targets.values()):,} planned rows; {sum(progress["ready"].values()):,} verified so far. Original kept at {old_db}; clean destination {dest_path}.')
        for src in sources:
            target=int(targets.get(src.name,0)); pos=int(progress['ready'].get(src.name,0))
            if not 0<=pos<=target: raise RuntimeError('Invalid repair progress')
            if pos>=target: continue
            say(f'Repairing {src.name}: {pos:,}/{target:,} rows')
            while pos<target:
                n=min(args.teacher_prep_chunk,target-pos); rows=prefix_rows(src,pos,n)
                if len(rows)!=n: raise RuntimeError('Source row count changed during repair')
                texts,lengths,flags=stella_batch_specs(src,rows,args)
                keys=list(dict.fromkeys(k for k,_,_ in stella_specs(old['namespace'],int(old['teacher_max_len']),texts,lengths,flags)))
                present=strict_teacher_read(dest,keys,dest_path,True)
                recovered=salvage_teacher_read(original,[k for k in keys if k not in present])
                if recovered:
                    dest.executemany('INSERT OR IGNORE INTO embeddings VALUES (?,?)',recovered.items()); dest.commit()
                missing=len(keys)-len(present)-len(recovered)
                if missing:
                    if teacher is None:
                        say('Some vectors cannot be recovered. Loading Stella once to regenerate missing entries only.')
                        teacher=StellaTeacher(args,cache,device,db_path=dest_path)
                        if teacher.namespace!=old['namespace']:
                            raise RuntimeError('Stella numerical namespace differs from the original cache. Use the original Torch/Transformers/device dtype settings; no incompatible vectors will be mixed.')
                        teacher.preflight()
                    # All recovered entries have already been committed; encode() only computes cache misses.
                    teacher.encode(texts,lengths,flags,torch.device('cpu'))
                verified=strict_teacher_read(dest,keys,dest_path,True)
                if len(verified)!=len(keys): raise RuntimeError('Repair verification failed: missing regenerated entries')
                pos+=n; session_rows+=n; progress['ready'][src.name]=pos
                stats['salvaged_vectors']+=len(recovered); stats['recomputed_vectors']+=missing; stats['already_present_vectors']+=len(present)
                write_json(pending,progress)
                say(f'  {src.name}: {pos:,}/{target:,}; salvaged {stats["salvaged_vectors"]:,}; regenerated {stats["recomputed_vectors"]:,}; {session_rows/max(.001,time.perf_counter()-start):.1f} rows/s; free disk {shutil.disk_usage(cache).free/1e9:.1f} GB')
        if any(progress['ready'].get(k,0)!=n for k,n in targets.items()): raise RuntimeError('Incomplete repair; refusing to activate')
        if teacher is not None: teacher.db.close(); teacher=None
        check_teacher_db(dest,dest_path)
        # Close/flush the new database before activating it. No writes to old DB.
        dest.execute('PRAGMA wal_checkpoint(TRUNCATE)'); dest.close(); dest=None
        backup=path.with_name(path.stem+'.before_'+dest_path.stem+'.json')
        write_json(backup,old)
        activated={k:v for k,v in progress.items() if k!='source_cache_file'}
        write_json(path,activated)
        pending.unlink()
        say(f'Repair complete: {sum(activated["ready"].values()):,} verified rows. {json.dumps(stats)}. Active cache {dest_path}; original and manifest backup retained. Resume training.')
    except KeyboardInterrupt:
        say('Repair interrupted; completed chunks preserved. Rerun --repair-teacher-cache with the same settings.')
    finally:
        if teacher is not None: teacher.db.close()
        if original is not None: original.close()
        if dest is not None: dest.close()


def load_offline_teacher(args,cache,sources,state):
    path=teacher_plan_path(cache,args)
    if not path.exists():
        raise RuntimeError('No matching offline Stella plan. Run --prepare-teacher --trust-stella-code with the same data and text-budget flags first. The student never runs live Stella by default.')
    if path.with_suffix('.repair.json').exists(): raise RuntimeError('Teacher cache repair is in progress. Finish --repair-teacher-cache before training.')
    plan=json.loads(path.read_text(encoding='utf-8'))
    if plan['id']!=teacher_plan_id(args): raise RuntimeError('Offline teacher manifest mismatch.')
    if state is not None:
        saved=state['args'].get('teacher_plan')
        if not saved or saved['namespace']!=plan['namespace'] or saved['id']!=plan['id'] or any(plan['ready'].get(k,0)<n for k,n in saved['ready'].items()):
            raise RuntimeError('Resume requires the original offline teacher plan and cached rows.')
        # Keep the original sampling distribution for deterministic resume.
        # A repaired database is interchangeable only for the original namespace
        # and exact saved rows; retain the checkpoint sampling plan.
        plan={**saved,'cache_file':plan.get('cache_file',LEGACY_STELLA_CACHE)}
    eligible={s.name:len(s.rows) for s in sources if s.task in ('retrieval','semantic')}
    ready=plan['ready']
    if not any(n>=2 for n in ready.values()) or any(k not in eligible or n>eligible[k] for k,n in ready.items()):
        raise RuntimeError('No usable matching offline teacher rows.')
    if any(ready.get(k,0)<n for k,n in plan.get('targets',{}).items()):
        say('WARNING: offline preparation is incomplete; this run freezes the currently prepared subset. Finish preparation first for maximum coverage.')
    say(f'Offline Stella: {sum(ready.values()):,} prepared rows across {sum(n>=2 for n in ready.values())} sources; every {args.teacher_every} steps eligible batches use cached knowledge; no live teacher on GPU.')
    offline=OfflineStella(cache,plan,args.teacher_cache)
    try: check_teacher_db(offline.db,offline.db_path)
    except BaseException:
        offline.db.close(); raise
    return offline,plan


class IntegerHDCEncoder:
    """Deployment-only CPU encoder. Precomputed int8 tables; integer bundling,
    positional and pair binding; small float32 pooled heads; packed bits.
    Build documents and queries with the same backend. No torch graph per query.
    """
    def __init__(self,model):
        cfg=model.cfg
        if cfg.architecture!='hdc_native': raise ValueError('Not an HDC-native model')
        self.cfg=cfg
        with torch.no_grad():
            emb=model.emb.weight.detach().cpu().float().clone()
            emb[cfg.pad_id].zero_(); emb[cfg.unk_id].zero_()
            # Fold input projection into token table once, at index build/startup.
            ctx=model.input_mix.cpu()(emb)
            self.lex_table=(emb*64).round().clamp(-127,127).to(torch.int8).numpy()
            self.ctx_table=(ctx*64).round().clamp(-127,127).to(torch.int8).numpy()
            self.roles=model.roles.detach().cpu().numpy().astype(np.int32)
            self.cw=self.ctx_table.shape[1]
            self.compress=None if isinstance(model.compress,nn.Identity) else model.compress.weight.detach().cpu().float().numpy().T.copy()
            self.hw=model.head.weight.detach().cpu().float().numpy().T.copy(); self.hb=model.head.bias.detach().cpu().float().numpy().copy()
            self.lw=model.lex_head.weight.detach().cpu().float().numpy().T.copy(); self.lb=model.lex_head.bias.detach().cpu().float().numpy().copy()
        self.rot1=np.roll(np.arange(self.cw),1); self.rot17=np.roll(np.arange(self.cw),17)

    def eval(self): return self

    def features(self,ids):
        ids=np.asarray(ids,dtype=np.int64)
        # Retain position indices across any embedded masked tokens, as training
        # does; tokenizer usually already removes unknown tokens.
        valid=(ids!=self.cfg.pad_id)&(ids!=self.cfg.unk_id)
        count=max(1,int(valid.sum()))
        lex=self.lex_table[ids].sum(0,dtype=np.int32).astype(np.float32)
        x=self.ctx_table[ids].astype(np.int32)
        a=x.sum(0,dtype=np.int32).astype(np.float32)/(64.*count)
        b=(x*self.roles[np.arange(len(x))%8]).sum(0,dtype=np.int32).astype(np.float32)/(64.*count)
        c=(x[1:]*x[:-1][:,self.rot1]).sum(0,dtype=np.int32).astype(np.float32)/(1024.*count)
        d=(x[2:]*x[:-2][:,self.rot17]).sum(0,dtype=np.int32).astype(np.float32)/(1024.*count)
        return lex,np.concatenate((a,b,c,d)).astype(np.float32,copy=False)

    @staticmethod
    def norm(x,width):
        return x*(np.float32(math.sqrt(width))/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),np.float32(1e-8)))

    def logits(self,rows):
        features=[self.features(r) for r in rows]
        l=np.stack([f[0] for f in features]); z=np.stack([f[1] for f in features])
        l=self.norm(l,self.cfg.width)@self.lw+self.lb
        if self.compress is not None: z=z@self.compress
        z=self.norm(z,self.cfg.bottleneck)
        raw=(z@self.hw+self.hb).reshape(-1,4,self.cfg.cells)
        if self.cfg.anchor_mix: raw[:,1:]+=np.float32(self.cfg.anchor_mix)*raw[:,:1]
        return np.concatenate((raw[:,:1],l[:,None],raw[:,1:]),axis=1)

    def __call__(self,ids):
        return torch.from_numpy(self.logits(ids.detach().cpu().numpy() if torch.is_tensor(ids) else ids))

    def encode_text(self,tok,text,length):
        tok.no_padding(); tok.enable_truncation(max_length=length)
        enc=tok.encode(text[:16000],add_special_tokens=False) if hasattr(tok,'encode') else tok.encode_batch([text[:16000]],add_special_tokens=False)[0]
        ids=[i for i in enc.ids if i!=self.cfg.unk_id] or [self.cfg.pad_id]
        return np.packbits((self.logits([ids])[0]>=0).reshape(-1),bitorder='little')

    @property
    def storage_bytes(self):
        return sum(v.nbytes for v in vars(self).values() if isinstance(v,np.ndarray))


def build_native_encoder(model,tok,probe_texts,length,args):
    # NumPy BLAS thread pools otherwise make short matrix-vector operations
    # unpredictable. A single-query benchmark explicitly sets both thread pools.
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=args.encoder_threads,user_api='blas')
    except ImportError: say('Install threadpoolctl for predictable NumPy BLAS thread counts.')
    native=IntegerHDCEncoder(model)
    texts=list(probe_texts)+['','dog','a longer query about science','dog wolf','wolf dog']
    ids=tokenize(tok,texts,length,torch.device('cpu'))
    with torch.inference_mode(): ref=model(ids); alt=native(ids)
    mismatch=float(np.mean((ref.numpy()>=0)!=(alt.numpy()>=0)))
    if not torch.allclose(ref,alt,atol=1e-3,rtol=2e-3) or mismatch>.001:
        say(f'Native parity failed (bit difference {mismatch:.4%}); using eager encoder.')
        return model,'eager_fallback'
    say(f'Integer HDC encoder passed {len(texts)} probes; bit difference {mismatch:.6%}; deployment arrays {native.storage_bytes/1e6:.2f} MB.')
    return native,'int8_lookup_integer_binding'


def encoder_speed_test(args):
    """Inference-only latency before training; no teacher/data downloads needed
    for student random weights. MiniLM download only when explicitly requested.
    """
    torch.set_num_threads(args.encoder_threads); cache=Path(args.cache)
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=args.encoder_threads,user_api='blas')
    out=Path(args.output); filename='encoder_latest.pt' if args.latest else 'encoder.pt'
    if (out/filename).exists():
        model,tok,state=load_encoder(out,latest=args.latest); init='checkpoint'; qlen=state['query_len']
    else:
        tok,table,cfg,_=load_potion(args.variant,cache)
        cfg=ModelConfig(**{**asdict(cfg),'architecture':args.architecture,'context_layers':0 if args.architecture=='hdc_native' else cfg.context_layers})
        torch.manual_seed(args.seed); model=MPHDC(cfg).eval()
        with torch.no_grad(): model.emb.weight.copy_(table)
        state={'step':None}; init='untrained_student'; qlen=args.query_len
    # Representative lengths and distinct texts, not a semantic benchmark.
    texts=['dog wolf animal behavior','how do interest rates affect inflation and savings','explain the role of protein folding in cellular biology','What is the difference between binary and floating point vector search?', 'A patient with elevated blood pressure and persistent headaches needs further medical evaluation.', 'How do changes in employment, wages, consumer spending, and monetary policy influence economic growth over the next several years?']
    fast,backend=make_fast_encoder(model,tok,texts,qlen,args)
    counts=[len(tokenize(tok,[t],qlen,torch.device('cpu'))[0]) for t in texts]
    def measure(fn):
        for i in range(24): fn(texts[i%len(texts)])
        times=[]
        for i in range(args.encoder_probes):
            start=time.perf_counter(); fn(texts[i%len(texts)]); times.append(time.perf_counter()-start)
        return latency_summary(times)
    report={'initialization':init,'checkpoint_step':state.get('step'),'parameters':sum(p.numel() for p in model.parameters()),'query_len':qlen,'example_token_counts':counts,'cpu_threads':args.encoder_threads,'repetitions':args.encoder_probes,'backend':backend,'student_eager':measure(lambda t:encode_one(model,tok,t,qlen)),'student_optimized':measure(lambda t:encode_one(fast,tok,t,qlen))}
    if isinstance(fast,IntegerHDCEncoder):
        report['deployment_array_bytes']=fast.storage_bytes
        report['probe_bit_disagreement']=float(np.mean([POPCOUNT[np.bitwise_xor(encode_one(fast,tok,t,qlen),encode_one(model,tok,t,qlen))].sum()/5120 for t in texts]))
    if args.minilm or args.minilm_int8:
        from transformers import AutoModel,AutoTokenizer
        repo='sentence-transformers/all-MiniLM-L6-v2'
        mtok=AutoTokenizer.from_pretrained(repo,cache_dir=str(cache/'models'))
        ref=AutoModel.from_pretrained(repo,cache_dir=str(cache/'models'),use_safetensors=True).cpu().eval()
        @torch.inference_mode()
        def mini(text,net):
            ids=mtok(text,truncation=True,max_length=qlen,return_tensors='pt'); h=net(**ids)[0]; mask=ids['attention_mask'].unsqueeze(-1)
            return F.normalize((h*mask).sum(1)/mask.sum(1).clamp_min(1),dim=-1)
        report['minilm_fp32']=measure(lambda t:mini(t,ref))
        if args.minilm_int8:
            try:
                qnet=torch.ao.quantization.quantize_dynamic(ref,{nn.Linear},dtype=torch.qint8).eval()
                report['minilm_dynamic_int8']=measure(lambda t:mini(t,qnet))
            except (RuntimeError,NotImplementedError,AttributeError) as e:
                report['minilm_int8_error']=str(e); say(f'MiniLM INT8 backend unavailable: {e}')
        report['speedup_vs_minilm_fp32']=report['minilm_fp32']['p50_ms']/report['student_optimized']['p50_ms']
        if 'minilm_dynamic_int8' in report: report['speedup_vs_minilm_dynamic_int8']=report['minilm_dynamic_int8']['p50_ms']/report['student_optimized']['p50_ms']
    report['note']='Single-query CPU tokenizer + encoder; no search. Untrained weights measure latency only, not accuracy. MiniLM uses matching maximum query length; dynamic INT8 is not a best-case ONNX/OpenVINO baseline.'
    say(json.dumps(report,indent=2))


def native_v41_self_test():
    import tempfile
    torch.set_num_threads(1); torch.manual_seed(123)
    cfg=ModelConfig(vocab_size=72,width=32,bottleneck=16,context_width=24,context_layers=0,unk_id=1,architecture='hdc_native')
    model=MPHDC(cfg).eval(); ids=torch.randint(2,72,(10,16)); ids[:,-4:]=0; ids[0,:]=0; ids[1,1:]=0; ids[2,3]=1
    with torch.no_grad():
        native=IntegerHDCEncoder(model); z=model(ids); zn=native(ids)
        torch.testing.assert_close(z,zn,atol=1e-4,rtol=1e-4)
        assert np.array_equal(pack_bits(z),pack_bits(zn))
        padded=torch.cat((ids,torch.zeros(10,7,dtype=torch.long)),1)
        torch.testing.assert_close(z,model(padded),atol=1e-5,rtol=1e-4)
        pair=torch.tensor([[2,3,4],[4,3,2]])
        out=model(pair); torch.testing.assert_close(out[0,1],out[1,1]); assert not torch.allclose(out[0,3],out[1,3])
        folded=model.folded(); torch.testing.assert_close(z,folded(ids),atol=3e-5,rtol=1e-4)
        assert np.array_equal(pack_bits(folded(ids)),pack_bits(IntegerHDCEncoder(folded)(ids)))
    model.train(); loss=binary_ste(model(ids)).mean(); loss.backward(); assert model.emb.weight.grad is not None and torch.isfinite(model.emb.weight.grad).all()
    assert model.input_mix.weight.grad is not None and model.compress.weight.grad is not None
    with tempfile.TemporaryDirectory() as tmp:
        cache=Path(tmp); db=sqlite3.connect(str(cache/'stella_fp16_v4.sqlite')); db.execute('CREATE TABLE embeddings(key BLOB PRIMARY KEY,vector BLOB) WITHOUT ROWID')
        plan={'namespace':'test','teacher_max_len':256,'ready':{'mock':3}}
        texts=['alpha','beta','alpha']; lengths=[32]*3; flags=[True,'s2s',True]
        specs=stella_specs('test',256,texts,lengths,flags)
        v=np.ones(1024,dtype='<f2')/32
        db.executemany('INSERT OR IGNORE INTO embeddings VALUES(?,?)',[(k,v.astype('<f2').tobytes()) for k,_,_ in specs]); db.commit(); db.close()
        offline=OfflineStella(cache,plan,4); ans=offline.encode(texts,lengths,flags,torch.device('cpu'))
        assert ans.shape==(3,1024) and torch.allclose(ans[0],ans[2]); assert torch.allclose(ans.norm(dim=-1),torch.ones(3))
        try: offline.encode(['missing'],[32],[False],torch.device('cpu'))
        except RuntimeError as e: assert 'missing' in str(e)
        else: raise AssertionError('Cache miss did not fail')
        offline.db.close()
        rows=[Triplet(str(i),str(i+1),'neg') for i in range(20)]; src=Source('mock','retrieval',rows)
        alloc=allocate_teacher_records([src],7); assert alloc=={'mock':7}
        args=argparse.Namespace(retrieval_batch=6,batch_size=4,_teacher_ready={'mock':7},_use_teacher_batch=True,coverage={})
        for i in range(20):
            args._batch_has_teacher=False; _,batch=choose_batch([src],random.Random(i),.9,args)
            assert len(batch)==6 and args._batch_has_teacher and all(int(r.a)<7 for r in batch)
    full=MPHDC(ModelConfig(width=448,context_width=192,bottleneck=256,context_layers=0,architecture='hdc_native'))
    say(f'V4.1 native parameters: {sum(p.numel() for p in full.parameters()):,}.')
    say('PASS: integer encoder parity, padding, directional binding, protected P2, quantization-aware gradients, folded anchors, offline teacher strict reads and prepared sampling.')


def teacher_repair_self_test():
    """Damage a real SQLite leaf page, repair missing/invalid vectors with a
    fake teacher, interrupt and restart; verify old checkpoint plan still works."""
    import tempfile
    from unittest.mock import patch
    import sys
    module=sys.modules[__name__]
    with tempfile.TemporaryDirectory() as tmp:
        cache=Path(tmp); old_db=cache/LEGACY_STELLA_CACHE
        src=Source('repair_mock','retrieval',[Triplet(f'query {i}',f'doc {i}',f'negative {i}') for i in range(48)])
        args=argparse.Namespace(cache=tmp,teacher='stella',trust_stella_code=True,cpu_threads=1,device='cpu',teacher_max_len=256,query_len=32,passage_len=192,teacher_prep_chunk=8,teacher_cache=10,teacher_every=2,data_manifest={'mock':True})
        pid=teacher_plan_id(args); path=teacher_plan_path(cache,args); path.parent.mkdir(parents=True)
        old={'id':pid,'version':1,'namespace':'test-repair','teacher_max_len':256,'ready':{src.name:48},'targets':{src.name:48},'requested_records':48}
        write_json(path,old)
        texts,lengths,flags=stella_batch_specs(src,src.rows,args)
        keys=list(dict.fromkeys(k for k,_,_ in stella_specs(old['namespace'],256,texts,lengths,flags)))
        vector=np.full(1024,1/32,dtype='<f2').tobytes()
        db=sqlite3.connect(str(old_db)); db.execute('PRAGMA page_size=4096'); db.execute('CREATE TABLE embeddings(key BLOB PRIMARY KEY,vector BLOB NOT NULL) WITHOUT ROWID')
        db.executemany('INSERT INTO embeddings VALUES (?,?)',[(k,vector) for k in keys[:-1]])
        # One malformed vector with a valid SQLite record. One absent key.
        db.execute('UPDATE embeddings SET vector=? WHERE key=?',(b'invalid',keys[0])); db.commit()
        try:
            page=db.execute("SELECT pageno FROM dbstat WHERE name='embeddings' AND pagetype='leaf' LIMIT 1").fetchone()
        except sqlite3.DatabaseError: page=None
        db.close()
        if page:
            with open(old_db,'r+b') as f:
                f.seek((int(page[0])-1)*4096); f.write(b'\x00'*64); f.flush(); os.fsync(f.fileno())
        old_hash=hashlib.sha256(old_db.read_bytes()).hexdigest()
        ro=open_teacher_db(old_db)
        recovered=salvage_teacher_read(ro,keys); ro.close()
        assert 0<len(recovered)<len(keys) and keys[0] not in recovered and keys[-1] not in recovered
        if page:
            ro=open_teacher_db(old_db)
            try:
                check_teacher_db(ro,old_db)
            except RuntimeError: pass
            else: raise AssertionError('Corrupt leaf passed integrity check')
            finally: ro.close()
        class FakeTeacher:
            namespace=old['namespace']; generated=0
            def __init__(self,args,cache,device,db_path=None): self.db=open_teacher_db(db_path,False)
            def preflight(self): pass
            def encode(self,texts,lengths,flags,device):
                wanted=list(dict.fromkeys(k for k,_,_ in stella_specs(self.namespace,256,texts,lengths,flags)))
                found=strict_teacher_read(self.db,wanted,'mock')
                missing=[k for k in wanted if k not in found]; FakeTeacher.generated+=len(missing)
                self.db.executemany('INSERT INTO embeddings VALUES (?,?)',[(k,vector) for k in missing]); self.db.commit()
        original_salvage=salvage_teacher_read; calls=0
        def interrupted(db,keys):
            nonlocal calls
            calls+=1
            if calls==2: raise KeyboardInterrupt
            return original_salvage(db,keys)
        with patch.object(module,'datasets_for_training',return_value=([src],[])), patch.object(module,'StellaTeacher',FakeTeacher):
            with patch.object(module,'salvage_teacher_read',side_effect=interrupted): repair_offline_teacher(args)
            assert json.loads(path.read_text())==old
            pending=path.with_suffix('.repair.json'); assert pending.exists()
            assert json.loads(pending.read_text())['ready'][src.name]==8
            repair_offline_teacher(args)
        assert not pending.exists() and hashlib.sha256(old_db.read_bytes()).hexdigest()==old_hash
        new=json.loads(path.read_text()); assert new['ready']==old['ready'] and new['cache_file']!=old_db.name
        assert FakeTeacher.generated==len(keys)-len(recovered)
        offline,restored=load_offline_teacher(args,cache,[src],{'args':{'teacher_plan':old}})
        try:
            assert restored['ready']==old['ready'] and offline.db_path==cache/new['cache_file']
            actual=offline.encode(texts,lengths,flags,torch.device('cpu'))
            assert actual.shape==(len(texts),1024) and torch.allclose(actual.norm(dim=-1),torch.ones(len(texts)))
        finally: offline.db.close()
        assert new['recovery_stats']['recomputed_vectors']==FakeTeacher.generated
        say(f'PASS: SQLite repair ({"real leaf corruption" if page else "invalid and missing vectors"}), salvaged {len(recovered)} of {len(keys)}, interruption/resume, unchanged original, exact checkpoint-plan restoration.')


if __name__=='__main__': main()
