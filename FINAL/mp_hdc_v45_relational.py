#!/usr/bin/env python3
"""MP-HDC V4.5 Native Relational Distillation (standalone).
Original V4.1 integer HDC architecture and deployed weighted P1+2*P2 scoring.
Reuse the selected V4.1 offline Stella plan and matching disk corpus, plus the
completed V4.2 supervised data and V4.3 judgment index. No live teacher.
Preflight: python mp_hdc_v45_relational.py --distill-status --parent-latest --from-run mp_hdc_v41_native_run
Pilot: python mp_hdc_v45_relational.py --parent-latest --from-run mp_hdc_v41_native_run --max-steps 5000
Resume: python mp_hdc_v45_relational.py --resume
Extend: python mp_hdc_v45_relational.py --resume --extend-pilot
Diagnostics: python mp_hdc_v45_relational.py --diagnose-retrieval --diagnostic-checkpoint parent
Sweep: python mp_hdc_v45_relational.py --candidate-sweep --diagnostic-checkpoint parent
Review dataset licenses before commercial use. No supervisor code is executed.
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
        if args.compare_mode=='weighted':
            p1=int(hamming(vectors[0],vectors[j],1)); p2=int(hamming(vectors[0],vectors[j],2))-p1
            return p1+2*p2
        if args.compare_mode=='lexical': return int(hamming(vectors[0],vectors[j],2)-hamming(vectors[0],vectors[j],1))
        if args.compare_mode=='context': return int(hamming(vectors[0],vectors[j],4)-hamming(vectors[0],vectors[j],3))
        return int(hamming(vectors[0],vectors[j],1 if args.compare_mode=='coarse' else 5))
    for i in sorted(range(1,len(texts)),key=distance):
        sims=[round(1-int(hamming(vectors[0],vectors[i],p))/(p*model.cfg.cells),4) for p in range(1,6)]
        lexical=1-int(hamming(vectors[0],vectors[i],2)-hamming(vectors[0],vectors[i],1))/model.cfg.cells
        p1=int(hamming(vectors[0],vectors[i],1)); p2=int(hamming(vectors[0],vectors[i],2))-p1
        say(f'{texts[i]:40s} P1+2*P2={1-(p1+2*p2)/(3*model.cfg.cells):.4f} P2-only={lexical:.4f} P1..P5 cumulative={sims}')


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
    p.add_argument('--compare-mode',choices=['weighted','full','lexical','coarse','context'],default='weighted')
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
        for key,blob in strict_teacher_read(self.db,missing,self.db_path,verify_norm=getattr(self,'verify_norm',False)).items():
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



# ------------------ V4.2 supervised continuation ------------------
# The V4.1 encoder and benchmark implementation above are retained verbatim.
# Preparation is CPU-only, uses a separate database, and never opens a parent
# checkpoint. Training consumes that immutable prepared collection.
import contextlib
import sys

SFT_VERSION=45
SFT_RECIPE='sft-v42-targeted-1'
SFT_MARCO='sentence-transformers/msmarco'
SFT_DEFAULT_OUT='mp_hdc_v45_relational_run'
SFT_DEFAULT_DATA='mp_hdc_v42_targeted_data'
SFT_PROFILES=((1,1,1,1,1),(1,1,0,0,0),(1,2,0,0,0),(2,2,1,0,1),
              (2,3,1,1,1),(2,1,1,0,2),(2,2,1,1,2),(1,2,1,0,1),(1,1,1,0,1))
# Fixed exposure mixture. Preparation caps are independent of these weights.
# No new synthetic question generation. Train splits only. Citation/QA/preference
# labels are explicitly weaker than query-document relevance judgments.
import re
import html
from functools import lru_cache
SFT_DOMAIN_WEIGHTS={'finance':.30,'science':.25,'medical':.15,'general':.20,'context':.075,'lexical':.025}
SFT_DEV_WEIGHTS={'fiqa':.45,'scifact':.35,'nfcorpus':.20}
SFT_PREF='HuggingFaceH4/stack-exchange-preferences'
SFT_SCI='allenai/scirepeval'
SFT_GRADED_CAPS={'finance':750000,'science':300000,'medical':300000,'general':450000}
SFT_HARD_CAPS={'finance':300000,'science':180000,'medical':180000,'general':220000}
# source, task, publisher, config, nominal cap, format, provenance, domain
SFT_SPECS=[
 ('Finance-FinQA','retrieval','bevaya/FinQA','default',6251,'finqa','human-annotated gold financial evidence','finance'),
 ('Finance-TATQA','retrieval','hellotayssir/FinQA_TAT-QA_financial_finetuning_dataset','default',19418,'contextqa','published FinQA/TAT-QA train questions and report context; context-level positive','finance'),
 ('Science-QASPER','retrieval','allenai/qasper','qasper',8000,'contextqa','annotated textual evidence from answerable scientific questions','science'),
 ('Science-Search','retrieval',SFT_SCI,'search',300000,'scisearch','published scientific query/document candidate scores; relative ranking, not BERT logit margins','science'),
 ('Science-Citations','retrieval',SFT_SCI,'cite_prediction_new',550000,'citation','SPECTER2 citation triplets; weak document relationship supervision','science'),
 ('Science-Citations-original','retrieval','sentence-transformers/specter','triplet',150000,'triplet','citation-related and unrelated scientific titles; weak relation supervision','science'),
 ('Medical-MedMCQA','retrieval','openlifescienceai/medmcqa','default',150000,'medical','published exam question and expert explanation','medical'),
 ('General-HotpotQA','retrieval','sentence-transformers/hotpotqa','triplet',80000,'triplet','supporting evidence and publisher negatives','general'),
 ('General-SQuAD','retrieval','sentence-transformers/squad','pair',40000,'qa','annotated question and answer-bearing paragraph','general'),
 ('Context-AllNLI','nli',NLI,'triplet',250000,'triplet','annotated entailment and contradiction','context'),
]
# Ranked real answers, using only a high-score/accepted answer vs a low-score
# answer. Store attribution and raw preference scores; never as BERT margins.
for _domain,_sites in [('finance',('money','economics','quant')),('science',('physics','chemistry','biology','astronomy','earthscience')),('medical',('health','medicalsciences'))]:
    for _site in _sites:
        SFT_SPECS.append((f'{_domain.title()}-Preference-{_site}','retrieval',SFT_PREF,_site,60000 if _domain=='finance' else 22000,'preference','community-ranked real answers, weak preference supervision with attribution',_domain))
# Legacy domain-specific positive pairs are useful as a fallback/additional
# coverage. Only configs already used by V4.1 are included here.
for _site,_n,_domain in [('money',29000,'finance'),('economics',8500,'finance'),('quant',12500,'finance'),('health',4300,'medical'),('physics',100000,'science')]:
    SFT_SPECS.append((f'{_domain.title()}-Stack-{_site}','retrieval',STACK_REPO,_site,_n,'stack','community-upvoted answer; weak positive supervision',_domain))
SFT_SOURCE_DOMAINS={r[0]:r[-1] for r in SFT_SPECS}
for _kind in ('graded','hard'):
    for _d in SFT_GRADED_CAPS: SFT_SOURCE_DOMAINS[f'MSMARCO-{_kind}-{_d}']=_d

# Conservative query-only routing. No benchmark queries, labels, teacher calls,
# or generated questions are used for routing. This is an approximate topic tag,
# not new supervision. Ambiguous isolated terms (interest, stock, cell, bank,
# model, rate) are deliberately not sufficient.
SFT_TOPIC_PATTERNS={
 'finance':r'\b(?:financ(?:e|es|ial|ing)|mortgages?|refinanc\w*|loans?|lend(?:er|ing)|borrow\w*|credit cards?|credit scores?|credit reports?|credit unions?|bank accounts?|banking|checking accounts?|savings|retirement|401\s*k|ira accounts?|roth ira|pensions?|tax(?:es|ation|able|payer|payers)?|tax return|irs|annuities|annuity|invest(?:ing|ment|ments|or|ors)|mutual funds?|index funds?|stock markets?|stock prices?|shares of stock|dividends?|capital gains?|interest rates?|compound interest|inflation|deflation|economics|economic growth|gdp|exchange rates?|currency exchange|insurance|premiums?|deductibles?|deductions?|debt|debts|bankrupt\w*|foreclos\w*|budget(?:ing|s)?|accounting|cash flows?|balance sheets?|income statements?|earnings per share|financial statements?|asset allocation|securities|bonds? yields?|treasury bonds?|hedge funds?|etfs?|cryptocurrency|bitcoin|rent(?:al)? income|payroll|wages?|salary|unemployment benefits?|social security|down payments?|real estate invest\w*|portfolio(?:s)?|liabilities|net worth|net income|price to earnings|bond markets?|monetary policy|fiscal policy)\b',
 'medical':r'\b(?:medical|medicine|medications?|drug dosage|prescriptions?|disease(?:s)?|disorders?|symptoms?|diagnos\w*|treatment(?:s)?|therap(?:y|ies|eutic)|patients?|clinically|clinical|physicians?|healthcare|health care|surgery|surgeries|cancer|tumou?r(?:s)?|diabetes|insulin|hypertension|blood pressure|cholesterol|cardiovascular|stroke|vaccin\w*|infect\w*|antibiotics?|antivirals?|inflammation|immune system|pneumonia|asthma|arthritis|obesity|depression|anxiety disorder|pregnan\w*|pharmac\w*|hematolog\w*|oncolog\w*|dementia|kidney disease|liver disease|biopsy|epidemiolog\w*|mortality|patholog\w*|nutrition|vitamins?|pubmed|randomized controlled trial)\b',
 'science':r'\b(?:scientific|science|research papers?|research studies|experiments?|experimental|hypothes(?:is|es)|theory of|physics|chemistry|biology|biological|genetics|genomes?|genomic|molecular|molecules?|atoms?|atomic|chemical(?:s)?|reactions?|enzymes?|proteins?|dna|rna|photosynthesis|evolutionary|ecosystems?|species|biodiversity|climate change|global warming|greenhouse gases|geolog\w*|astronom\w*|planet(?:s|ary)?|galax\w*|quantum|electromagnet\w*|thermodynam\w*|neutrinos?|particles?|radiation|gravity|gravitational|acceleration due to gravity|velocity|spectroscop\w*|microscop\w*|sediment\w*|erosion|volcan\w*|earthquakes?|ocean acidification|laborator\w*|statistical significance|peer review|meta.analysis|systematic review|cellular|mitochondri\w*|neuron\w*|materials science|nanotechnolog\w*|biochem\w*)\b',
}
SFT_TOPIC_PATTERNS={k:re.compile(v,re.I) for k,v in SFT_TOPIC_PATTERNS.items()}
@lru_cache(maxsize=250000)
def sft_query_domain(query):
    query=normalized(query)
    for domain,pattern in SFT_TOPIC_PATTERNS.items():
        if pattern.search(query): return domain
    return 'general'

def sft_domain_of(source,task):
    if source in SFT_SOURCE_DOMAINS: return SFT_SOURCE_DOMAINS[source]
    if task in ('nli','paws'): return 'context'
    if task in ('lexical','sts','word_eval'): return 'lexical'
    return 'general'

def sft_clean_html(x):
    if not valid_text(x): return ''
    x=re.sub(r'<(?:script|style)\b[^>]*>.*?</(?:script|style)>',' ',x,flags=re.I|re.S)
    return ' '.join(html.unescape(re.sub(r'<[^>]+>',' ',x)).split())

_SFT_WORDS=re.compile(r"\b\w+\b",re.UNICODE)
def sft_word_tokens(text):
    return _SFT_WORDS.findall(sft_clean_html(text).casefold())

def sft_fiqa_signature(tokens):
    return b'F'+hashlib.blake2b(' '.join(tokens).encode('utf-8'),digest_size=16).digest()

def sft_fiqa_add(blocked,text):
    tokens=sft_word_tokens(text)
    if len(tokens)>=12:
        blocked.update((sft_fiqa_signature(tokens[:12]),sft_fiqa_signature(tokens[-12:])))
    elif len(tokens)>=4:
        blocked.add(sft_fiqa_signature(tokens))

def sft_fiqa_overlaps(blocked,text):
    tokens=sft_word_tokens(text)
    if len(tokens)<4: return False
    if sft_fiqa_signature(tokens) in blocked: return True
    return any(sft_fiqa_signature(tokens[i:i+12]) in blocked for i in range(max(0,len(tokens)-11)))


def sft_paper(x):
    if not isinstance(x,dict): raise ValueError('Expected published paper struct')
    return ' '.join(y.strip() for y in (x.get('title'),x.get('abstract')) if valid_text(y))

def sft_qasper_rows(paper):
    qas=paper['qas']
    # HF sequence-of-struct is exposed as a dict of lists or list of dicts.
    if isinstance(qas,dict): qas=[{'question':q,'answers':a} for q,a in zip(qas['question'],qas['answers'])]
    for qa in qas:
        answers=qa['answers']
        if isinstance(answers,dict): answers=answers['answer']
        else: answers=[a.get('answer',a) for a in answers]
        evidence=[]
        for a in answers:
            if a.get('unanswerable',False): continue
            evidence.extend(t for t in a.get('evidence',[]) if valid_text(t) and not t.startswith('FLOAT SELECTED'))
        # Exclude paper identity if the title/abstract is in a protected corpus;
        # also check the evidence itself during ingestion.
        if evidence: yield {'question':qa['question'],'context':' '.join(dict.fromkeys(evidence)),
                            '_block_texts':[paper.get('title',''),paper.get('abstract',''),sft_paper(paper),*evidence]}

class SFTOptionalMissing(RuntimeError): pass


def sft_digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
    return h.hexdigest()


@contextlib.contextmanager
def sft_lock(path):
    # OS lock, not a stale PID file. Automatically released on process exit.
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a+b') as f:
        f.seek(0,2)
        if not f.tell(): f.write(b'0'); f.flush()
        f.seek(0)
        if os.name=='nt':
            import msvcrt
            try: msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            except OSError as e: raise RuntimeError(f'Another process is using {path.parent}') from e
        else:
            import fcntl
            try: fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except OSError as e: raise RuntimeError(f'Another process is using {path.parent}') from e
        try: yield
        finally:
            f.seek(0)
            if os.name=='nt': msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
            else: fcntl.flock(f,fcntl.LOCK_UN)


def sft_db(path,readonly=False):
    if readonly:
        db=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True,timeout=60)
        db.execute('PRAGMA query_only=ON')
    else:
        db=sqlite3.connect(str(path),timeout=60,uri=True)
        # Full synchronous rollback-journal transactions. No shared V4.1 DB.
        db.execute('PRAGMA journal_mode=DELETE'); db.execute('PRAGMA synchronous=FULL')
    db.execute('PRAGMA cache_size=-32768')
    return db


def sft_schema(db):
    db.executescript('''
    CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS progress(source TEXT PRIMARY KEY, task TEXT, quota INTEGER, seen INTEGER, retained INTEGER, done INTEGER, note TEXT, provenance TEXT);
    CREATE TABLE IF NOT EXISTS rows(source TEXT NOT NULL, idx INTEGER NOT NULL, digest BLOB NOT NULL UNIQUE, a TEXT NOT NULL, p TEXT NOT NULL, n TEXT NOT NULL, margin REAL, targets TEXT, PRIMARY KEY(source,idx)) WITHOUT ROWID;
    CREATE TABLE IF NOT EXISTS refs(kind TEXT NOT NULL, id INTEGER NOT NULL, text TEXT NOT NULL, PRIMARY KEY(kind,id)) WITHOUT ROWID;
    CREATE TABLE IF NOT EXISTS ref_progress(kind TEXT PRIMARY KEY, seen INTEGER, done INTEGER);
    CREATE TABLE IF NOT EXISTS attribution(digest BLOB PRIMARY KEY, metadata TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS route_queries(source TEXT NOT NULL, qhash BLOB NOT NULL, n INTEGER NOT NULL, PRIMARY KEY(source,qhash)) WITHOUT ROWID;
    '''); db.commit()


def sft_meta(db,k,default=None):
    r=db.execute('SELECT value FROM metadata WHERE key=?',(k,)).fetchone()
    return json.loads(r[0]) if r else default


def sft_setmeta(db,k,v):
    db.execute('INSERT OR REPLACE INTO metadata VALUES (?,?)',(k,json.dumps(v,sort_keys=True)))


def sft_revisions(db,repos):
    from huggingface_hub import HfApi
    revs=sft_meta(db,'revisions',{})
    api=HfApi()
    for repo in sorted(set(repos)):
        if repo not in revs:
            rev=api.dataset_info(repo,revision='refs/convert/parquet' if repo in (STACK_REPO,'allenai/qasper') else None).sha
            if not rev: raise RuntimeError('Cannot pin dataset revision: '+repo)
            revs[repo]=rev
            with db: sft_setmeta(db,'revisions',revs)
            say(f'Pinned {repo} @ {rev[:12]}')
    return revs


@lru_cache(maxsize=32)
def sft_repo_files(repo,revision):
    from huggingface_hub import HfApi
    return tuple(HfApi().list_repo_files(repo,repo_type='dataset',revision=revision))

def sft_stream(repo,cfg,cache,revision,seed,skip=0,shuffle=True):
    from datasets import load_dataset
    if repo==STACK_REPO:
        return stream_public(repo,cfg,cache,revision,seed,skip)
    if repo=='allenai/qasper':
        # The converted revision has qasper/train/0000.parquet, but the
        # generic datasets builder may expose only 'default' for that revision.
        # Load the actual pinned train files, never validation/test or main.
        from huggingface_hub import hf_hub_download
        repo_files=sft_repo_files(repo,revision)
        files=sorted(f for f in repo_files if f.startswith(cfg+'/train/') and f.endswith('.parquet'))
        if not files:
            files=sorted(f for f in repo_files if f.startswith('default/train/') and f.endswith('.parquet'))
        if not files:
            raise RuntimeError(f'No pinned QASPER training Parquet found at {revision}; expected {cfg}/train/ or default/train/.')
        paths=[hf_hub_download(repo_id=repo,repo_type='dataset',revision=revision,filename=f,cache_dir=str(cache/'hf')) for f in files]
        say(f'QASPER: loading {len(paths)} pinned train-only Parquet shard(s) directly.')
        ds=load_dataset('parquet',data_files={'train':paths},split='train',streaming=True,cache_dir=str(cache/'hf'))
    elif repo==SFT_PREF:
        # Read only the relevant public community parquet shards, not the
        # entire 10M-question collection. Do not include meta communities.
        prefixes=(f'data/{cfg}.stackexchange.com/',f'data/{cfg}/')
        files=sorted(f for f in sft_repo_files(repo,revision) if f.lower().startswith(prefixes) and f.endswith('.parquet'))
        if not files: raise SFTOptionalMissing(f'No published preference Parquet for {cfg} at {revision}')
        ds=load_dataset('parquet',data_files={'train':[f'hf://datasets/{repo}@{revision}/{f}' for f in files]},split='train',streaming=True,cache_dir=str(cache/'hf'))
    else:
        ds=load_dataset(repo,cfg,split='train',streaming=True,revision=revision,cache_dir=str(cache/'hf'))
    if shuffle: ds=ds.shuffle(seed=seed,buffer_size=8192 if repo!=SFT_SCI or cfg!='search' else 1024)
    if repo=='allenai/qasper':
        flat=itertools.chain.from_iterable(sft_qasper_rows(paper) for paper in ds)
        return itertools.islice(flat,skip,None)
    if skip: ds=ds.skip(skip)
    return iter(ds)


def sft_chunks(rows,n):
    it=iter(rows)
    while True:
        chunk=list(itertools.islice(it,n))
        if not chunk: break
        yield chunk


def sft_make_refs(db,cache,revision,args):
    # Resolve the publisher's actual IDs; never interpret an ID as text.
    for kind,cfg,idcol,textcol in [('q','queries','query_id','query'),('p','corpus','passage_id','passage')]:
        old=db.execute('SELECT seen,done FROM ref_progress WHERE kind=?',(kind,)).fetchone()
        seen,done=old or (0,0)
        if done: continue
        say(f'Building disk ID lookup {cfg}; resume at raw row {seen:,}.')
        it=sft_stream(SFT_MARCO,cfg,cache,revision,args.seed,seen,shuffle=False)
        for chunk in sft_chunks(it,8192):
            values=[(kind,int(x[idcol]),x[textcol]) for x in chunk if valid_text(x[textcol])]
            with db:
                db.executemany('INSERT OR IGNORE INTO refs VALUES (?,?,?)',values)
                seen+=len(chunk)
                db.execute('INSERT OR REPLACE INTO ref_progress VALUES (?,?,0)',(kind,seen))
            if seen//250000!=(seen-len(chunk))//250000: say(f'  {cfg}: {seen:,} scanned')
        with db: db.execute('INSERT OR REPLACE INTO ref_progress VALUES (?,?,1)',(kind,seen))
        say(f'Completed {cfg}: {seen:,} scanned')


def sft_reuse_refs(db,args,revision):
    path=Path(args.reuse_refs_from) if args.reuse_refs_from else None
    if path is None or not path.is_file() or path.resolve()==(Path(args.data_dir)/'supervised.sqlite').resolve(): return
    if db.execute('SELECT COUNT(*) FROM ref_progress').fetchone()[0]: return
    # Read-only source; never modify an earlier preparation database. Only
    # copy if pinned revisions match and cursor transactions were committed.
    with sft_lock(path.parent/'prepare.lock'):
        try:
            db.execute('ATTACH DATABASE ? AS previous_refs',(path.resolve().as_uri()+'?mode=ro',))
            try:
                rv=db.execute("SELECT value FROM previous_refs.metadata WHERE key='revisions'").fetchone()
                if not rv or json.loads(rv[0]).get(SFT_MARCO)!=revision:
                    say('Previous MS MARCO ID lookup revision differs; build fresh lookup.'); return
                progress=db.execute('SELECT kind,seen,done FROM previous_refs.ref_progress').fetchall()
                for kind,seen,done in progress:
                    if kind not in ('q','p'): continue
                    say(f'Reusing previous committed {kind} ID lookup ({seen:,} scanned) from {path}.')
                    with db:
                        db.execute('INSERT OR IGNORE INTO refs SELECT kind,id,text FROM previous_refs.refs WHERE kind=?',(kind,))
                        db.execute('INSERT OR REPLACE INTO ref_progress VALUES (?,?,?)',(kind,seen,done))
            finally: db.execute('DETACH DATABASE previous_refs')
        except sqlite3.DatabaseError as exc:
            say(f'Could not reuse prior lookup ({exc}); will use completed copies or build missing lookups. Original unchanged.')


def sft_resolve(db,kind,ids):
    out={}
    for batch in sft_chunks(sorted(set(map(int,ids))),800):
        marks=','.join('?' for _ in batch)
        out.update(db.execute(f'SELECT id,text FROM refs WHERE kind=? AND id IN ({marks})',(kind,*batch)))
    return out


@lru_cache(maxsize=250000)
def sft_holdout(text):
    h=hashlib.blake2b(' '.join(text.lower().split()).encode(),digest_size=8).digest()
    return int.from_bytes(h,'little')%50==0


def sft_extract(chunk,fmt,db,args):
    if fmt=='margin':
        q=sft_resolve(db,'q',[x['query_id'] for x in chunk])
        p=sft_resolve(db,'p',[x[k] for x in chunk for k in ('positive_id','negative_id')])
        for x in chunk:
            a=q.get(int(x['query_id'])); b=p.get(int(x['positive_id'])); n=p.get(int(x['negative_id']))
            m=float(x['score'])
            # Reject ambiguous or reversed teacher judgments. Preserve raw margin.
            yield (a,b,n,m,None) if a and b and n and math.isfinite(m) and m>=args.min_teacher_margin else None
        return
    for x in chunk:
        if fmt=='marco': yield (x['query'],x['positive'],x['negative'],None,None)
        elif fmt=='triplet': yield (x['anchor'],x['positive'],x['negative'],None,None)
        elif fmt=='qa': yield (x['question'],x['answer'],'',None,None)
        elif fmt=='medical':
            # Use the published explanation, not generated negatives or an
            # assumed indexing of the answer-choice labels.
            yield (x['question'],x['exp'],'',None,None) if valid_text(x.get('exp')) else None
        elif fmt=='finqa':
            ev=x['gold_inds']; ev=json.loads(ev) if isinstance(ev,str) else ev
            if not isinstance(ev,dict): raise ValueError('Unexpected FinQA evidence schema')
            evidence=' '.join(v for v in ev.values() if valid_text(v))
            yield (x['question'],evidence,'',None,None)
        elif fmt=='contextqa':
            yield (x['question'],x['context'],'',None,None,{'block_texts':x.get('_block_texts',[])})
        elif fmt=='citation':
            papers=[x[k] for k in ('query','pos','neg')]
            texts=list(map(sft_paper,papers))
            yield (*texts,None,None,{'block_texts':[t for z in papers for t in (z.get('title'),z.get('abstract')) if valid_text(t)]}) if all(texts) else None
        elif fmt=='scisearch':
            cand=x['candidates']
            if isinstance(cand,dict): cand=[dict(zip(cand,vals)) for vals in zip(*cand.values())]
            cand=[c for c in cand if sft_paper(c) and isinstance(c.get('score'),(int,float))]
            cand=sorted(cand,key=lambda c:(-c['score'],str(c.get('doc_id',''))))
            # Only use an explicit publisher score difference. Do not convert
            # search relevance scores into BERT_CAT score margins.
            if len(cand)<2 or cand[0]['score']<=cand[-1]['score'] or cand[0]['score']<=0:
                yield None; continue
            p,n=cand[0],cand[-1]
            yield (x['query'],sft_paper(p),sft_paper(n),None,None,{'block_texts':[p.get('title'),p.get('abstract'),n.get('title'),n.get('abstract')], 'published_scores':[p['score'],n['score']]})
        elif fmt=='preference':
            ans=x['answers']
            if isinstance(ans,dict): ans=[dict(zip(ans,vals)) for vals in zip(*ans.values())]
            ans=[a for a in ans if valid_text(a.get('text')) and isinstance(a.get('pm_score'),(int,float))]
            ans=sorted(ans,key=lambda a:(-a['pm_score'],not a.get('selected',False),str(a.get('answer_id',''))))
            if len(ans)<2 or ans[0]['pm_score']<3 or ans[-1]['pm_score']>0 or ans[0]['pm_score']-ans[-1]['pm_score']<3:
                yield None; continue
            p,n=ans[0],ans[-1]
            attrs={'qid':x.get('qid'),'metadata':x.get('metadata'),'date':x.get('date'),
                   'positive':{k:v for k,v in p.items() if k!='text'},'negative':{k:v for k,v in n.items() if k!='text'}}
            texts=[sft_clean_html(t) for t in (x['question'],p['text'],n['text'])]
            yield (*texts,None,None,attrs) if all(texts) else None
        elif fmt=='stack':
            row=extract_public(x,('title_body','upvoted_answer'),STACK_REPO)
            yield (*row,None,None) if row else None
        elif fmt=='core':
            if isinstance(x,Pair): yield (x.a,x.b,'',None,x.targets)
            else: yield (x.a,x.p,x.n,None,None)
        else: raise ValueError(fmt)


def sft_insert(db,name,task,idx,item,blocked,blocked_pairs):
    if item is None: return 0
    a,p,n,m,t=item[:5]; extra=item[5] if len(item)>5 else {}
    if not valid_text(a) or not valid_text(p) or not isinstance(n,str): return 0
    if any(text_hash(x) in blocked for x in extra.get('block_texts',[]) if valid_text(x)): return 0
    if task!='lexical' and any(text_hash(x) in blocked for x in (a,p,n) if x): return 0
    if task=='retrieval' and ('Stack-' in name or '-Preference-' in name):
        was_triplet=bool(n)
        a,p,n=map(sft_clean_html,(a,p,n))
        if was_triplet and not n: return 0
        if name.startswith('Finance-') and any(sft_fiqa_overlaps(blocked,x) for x in (a,p,n) if x): return 0
    a,p,n=a.strip()[:16000],p.strip()[:16000],n.strip()[:16000]
    if not a or not p or normalized(a)==normalized(p) or (n and normalized(n) in (normalized(a),normalized(p))): return 0
    if task in ('lexical','sts','paws') and pair_key(a,p) in blocked_pairs: return 0
    if task!='lexical' and any(text_hash(x) in blocked for x in (a,p,n) if x): return 0
    if (name.startswith('MSMARCO') or name=='NaturalQuestions') and sft_holdout(a): return 0
    # Graded sources are prepared before ungraded sources; exact triplets
    # cannot be counted a second time with a weaker label.
    if t is not None:
        x,y=pair_key(a,p); digest=record_hash(x,y,task+repr(tuple(t)))
    else: digest=record_hash(a,p,n)
    targets=json.dumps([None if not math.isfinite(v) else float(v) for v in t]) if t is not None else None
    cur=db.execute('INSERT OR IGNORE INTO rows VALUES (?,?,?,?,?,?,?,?)',(name,idx,digest,a,p,n,m,targets))
    added=int(cur.rowcount==1)
    if added and extra:
        attrs={k:v for k,v in extra.items() if k!='block_texts'}
        if attrs: db.execute('INSERT INTO attribution VALUES (?,?)',(digest,json.dumps(attrs,ensure_ascii=False,default=str)))
    return added


def sft_ingest(db,name,task,quota,provenance,iterator,fmt,blocked,blocked_pairs,args):
    old=db.execute('SELECT seen,retained,done FROM progress WHERE source=?',(name,)).fetchone()
    seen,retained,done=old or (0,0,0)
    if done:
        say(f'{name}: {retained:,} retained (already prepared).'); return
    if old is None:
        with db: db.execute('INSERT INTO progress VALUES (?,?,?,?,?,?,?,?)',(name,task,quota,0,0,0,'',provenance))
    say(f'Preparing {name}: target {quota:,}; resume scanned={seen:,}, retained={retained:,}')
    try:
        stream=iterator(seen) if retained<quota else ()
        for chunk in sft_chunks(stream,args.prep_chunk):
            prev=retained
            with db:
                for item in sft_extract(chunk,fmt,db,args):
                    seen+=1
                    if item is not None and fmt in ('margin','marco','triplet','citation','scisearch','preference') and not valid_text(item[2]): continue
                    retained+=sft_insert(db,name,task,retained,item,blocked,blocked_pairs)
                    if retained>=quota: break
                db.execute('UPDATE progress SET seen=?,retained=? WHERE source=?',(seen,retained,name))
            if retained//50000!=prev//50000: say(f'  {name}: {retained:,}/{quota:,} retained; scanned {seen:,}')
            if retained>=quota: break
        note='quota reached' if retained>=quota else 'source exhausted or filtered'
    except SFTOptionalMissing as e:
        if fmt!='preference': raise
        note='unavailable optional preference shard: '+str(e)
    with db: db.execute('UPDATE progress SET done=1,note=? WHERE source=?',(note,name))
    say(f'{name}: {retained:,} retained; {seen:,} scanned; {note}')


def sft_ingest_pending(db,name,task,quota,provenance,iterator,fmt,blocked,blocked_pairs,args):
    # A publisher/config/network failure should not discard already committed
    # data, or prevent independent sources from being downloaded. Leave the
    # failed source unfinished; never finalize a collection with such failures.
    # Storage corruption, permissions, out-of-space and interruption propagate.
    try:
        sft_ingest(db,name,task,quota,provenance,iterator,fmt,blocked,blocked_pairs,args)
        return None
    except (sqlite3.Error,MemoryError,PermissionError):
        raise
    except OSError as exc:
        import errno
        if exc.errno in (errno.ENOSPC,errno.EIO,errno.EROFS,errno.EACCES,errno.EPERM,getattr(errno,'EDQUOT',-1)) or getattr(exc,'winerror',None) in (5,39,112):
            raise
        error=f'{type(exc).__name__}: {exc}'
    except Exception as exc:
        error=f'{type(exc).__name__}: {exc}'
    state=db.execute('SELECT seen,retained,done FROM progress WHERE source=?',(name,)).fetchone()
    # sft_ingest creates its progress row before opening the source. A missing
    # row means the error was not an ordinary publisher/stream failure.
    if state is None or state[2]:
        raise RuntimeError(f'Unexpected preparation failure for {name}: {error}')
    with db:
        db.execute('UPDATE progress SET note=? WHERE source=? AND done=0',('RETRY REQUIRED: '+error,name))
    say(f'WARNING: {name} deferred at committed cursor {state[0]:,}; {state[1]:,} retained. {error}')
    say('Continuing independent sources. Rerun --prepare-supervised to retry this source; no data-ready manifest until all required sources finish.')
    return error


def sft_preparation_status(db,root):
    # Only read committed counters, not the large passage/record tables.
    progress=db.execute('SELECT source,seen,retained,done,note FROM progress ORDER BY source').fetchall()
    refs=db.execute('SELECT kind,seen,done FROM ref_progress ORDER BY kind').fetchall()
    say(f'Preparation database: {root.resolve() / "supervised.sqlite"}')
    settings=sft_meta(db,'settings',{})
    if settings: say('Stored preparation settings: '+json.dumps(settings,sort_keys=True))
    for kind,seen,done in refs:
        say(f'  ID lookup {kind}: {seen:,} scanned; {"complete" if done else "pending"}')
    for kind in ('graded','hard'):
        seen=sft_meta(db,'route_seen_'+kind,0); done=sft_meta(db,'route_done_'+kind,False)
        say(f'  MS MARCO {kind}: {seen:,} raw rows scanned; {"complete (will skip)" if done else "pending"}')
    say(f'  Committed training records: {sum(r[2] for r in progress):,}; completed sources: {sum(bool(r[3]) for r in progress)}/{len(progress)} started')
    for source,seen,retained,done,note in progress:
        say(f'  {source}: {retained:,} retained; {seen:,} scanned; {"complete" if done else "pending"}'+(f' ({note})' if note else ''))
    say('Collection ready: '+str(bool(sft_meta(db,'complete',False))))


def sft_ingest_routed(db,kind,iterator,caps,limit,blocked,blocked_pairs,args):
    # One deterministic stream for all four topical subsets. Commit stream
    # cursor and all output counters in the same transaction. On resume skip
    # exactly committed raw rows, not each domain independently.
    seen=int(sft_meta(db,'route_seen_'+kind,0)); done=sft_meta(db,'route_done_'+kind,False)
    names={d:f'MSMARCO-{kind}-{d}' for d in caps}; counts={}
    if done:
        say(f'{kind} topic routing already completed at {seen:,} raw rows.'); return
    prov='published BERT_CAT ensemble score difference' if kind=='graded' else 'annotated positive; publisher-filtered mined negative'
    prov+='; approximate query-keyword topical subset'
    with db:
        for d,name in names.items():
            db.execute('INSERT OR IGNORE INTO progress VALUES (?,?,?,?,?,?,?,?)',(name,'retrieval',caps[d],0,0,0,'',prov))
            counts[d]=db.execute('SELECT retained FROM progress WHERE source=?',(name,)).fetchone()[0]
    query_limit=args.graded_query_cap if kind=='graded' else args.hard_query_cap
    # Load only query counters, not passages. Limits distinct judgments per
    # normalized question in each source; persist them in the same transaction.
    query_counts={d:dict(db.execute('SELECT qhash,n FROM route_queries WHERE source=?',(name,))) for d,name in names.items()}
    say(f'Routing {kind} MS MARCO: scan up to {limit:,} raw rows; resume {seen:,}; per-query cap {query_limit}; targets {caps}')
    stream=itertools.islice(iterator(seen),max(0,limit-seen)) if not all(counts[d]>=caps[d] for d in caps) else ()
    for chunk in sft_chunks(stream,args.prep_chunk):
        old=seen; wanted=[]
        if kind=='graded':
            q=sft_resolve(db,'q',[x['query_id'] for x in chunk])
            for x in chunk:
                a=q.get(int(x['query_id'])); m=float(x['score'])
                if not a or not math.isfinite(m) or m<args.min_teacher_margin or text_hash(a) in blocked or sft_holdout(a): continue
                d=sft_query_domain(a)
                if counts[d]<caps[d] and query_counts[d].get(text_hash(a),0)<query_limit: wanted.append((d,x,a,m))
            passages=sft_resolve(db,'p',[x[k] for _,x,_,_ in wanted for k in ('positive_id','negative_id')])
            items=((d,(a,passages.get(int(x['positive_id'])),passages.get(int(x['negative_id'])),m,None)) for d,x,a,m in wanted)
        else:
            items=((sft_query_domain(x['query']),(x['query'],x['positive'],x['negative'],None,None)) for x in chunk if valid_text(x['query']))
        with db:
            for d,item in items:
                if counts[d]>=caps[d] or not valid_text(item[0]) or not valid_text(item[2]): continue
                qh=text_hash(item[0]); oldq=query_counts[d].get(qh,0)
                if oldq>=query_limit: continue
                if sft_insert(db,names[d],'retrieval',counts[d],item,blocked,blocked_pairs):
                    counts[d]+=1; query_counts[d][qh]=oldq+1
                    db.execute('INSERT OR REPLACE INTO route_queries VALUES (?,?,?)',(names[d],qh,oldq+1))
            seen+=len(chunk)
            for d,name in names.items(): db.execute('UPDATE progress SET seen=?,retained=? WHERE source=?',(seen,counts[d],name))
            sft_setmeta(db,'route_seen_'+kind,seen)
        if old//100000!=seen//100000: say(f'  {kind}: {seen:,} scanned; '+', '.join(f'{d}={counts[d]:,}/{caps[d]:,}' for d in caps))
        if all(counts[d]>=caps[d] for d in caps): break
    with db:
        for d,name in names.items(): db.execute('UPDATE progress SET done=1,note=? WHERE source=?',('quota reached' if counts[d]>=caps[d] else 'scan limit or source exhausted; no general replacement',name))
        sft_setmeta(db,'route_done_'+kind,True)
    say(f'{kind} routing complete: {seen:,} scanned; retained {counts}; distinct queries '+str({d:len(q) for d,q in query_counts.items()}))


def sft_validation_payload(sources):
    return [{'name':s.name,'task':s.task,'rows':[
        [r.a,r.b,[None if not math.isfinite(x) else float(x) for x in r.targets]] if isinstance(r,Pair) else [r.a,r.p,r.n] for r in s.rows]} for s in sources]


def sft_load_validation(path):
    data=json.loads(path.read_text(encoding='utf-8'))
    out=[]
    for s in data:
        rows=[Pair(a,b,tuple(NAN if x is None else x for x in c)) if s['task'] in ('lexical','sts','paws','word_eval') else Triplet(a,b,c) for a,b,c in s['rows']]
        out.append(Source(s['name'],s['task'],rows))
    return out


def sft_core(args,cache):
    # Original validation definitions and exact hash holdout, including hard
    # negatives. Core labels are reused; no new synthetic examples are made.
    original=argparse.Namespace(seed=args.seed,data_scale=1.,skip_msmarco=False,skip_filtered_marco=False)
    core,valid=original_datasets_for_training(original,cache)
    valid.append(load_word_validation(cache,core))
    blocked=benchmark_identity_block(cache)
    # FiQA and finance Stack Exchange have common origins. Add formatting-
    # tolerant word signatures of benchmark text bookends for the latter,
    # without using test relevance judgments. This is a conservative partial
    # overlap guard, not exhaustive semantic near-duplicate detection.
    for config in ('corpus','queries'):
        for r in load_public('BeIR/fiqa',config,config,cache):
            for t in (r.get('title'),r.get('text')):
                if valid_text(t): sft_fiqa_add(blocked,t)
    pairs=set()
    for s in valid:
        for r in s.rows:
            if isinstance(r,Pair):
                pairs.add(pair_key(r.a,r.b)); texts=(r.a,r.b)
            else: texts=(r.a,r.p,r.n)
            if s.task not in ('lexical','word_eval'):
                blocked.update(text_hash(t) for t in texts if t)
    # Fail closed on SimLex identities rather than silently leaking the test.
    sim=load_public(SIMLEX,None,'train',cache)
    pairs.update(pair_key(r['word1'],r['word2']) for r in sim)
    return [s for s in core if s.task in ('lexical','paws','sts') or s.name=='NaturalQuestions'],valid,blocked,pairs


def sft_apportion(total,weights,caps=None):
    """Integer, deterministic, capacity-limited proportional allocation."""
    keys=list(weights); result={k:0 for k in keys}
    caps={k:total for k in keys} if caps is None else dict(caps)
    if total<0 or sum(caps.values())<total: raise ValueError('Insufficient allocation capacity')
    remaining=int(total)
    while remaining:
        active=[k for k in keys if result[k]<caps[k] and weights[k]>0]
        if not active: raise ValueError('No allocation capacity with positive weights')
        w=sum(weights[k] for k in active); exact={k:remaining*weights[k]/w for k in active}
        saturated=[k for k in active if exact[k]>=caps[k]-result[k]]
        if saturated:
            for k in saturated:
                n=caps[k]-result[k]; result[k]+=n; remaining-=n
            continue
        for k in active:
            n=int(exact[k]); result[k]+=n; remaining-=n
        # Largest remainder, not repeated proportional allocation of the
        # leftovers (which biases small quotas toward the biggest domains).
        for k in sorted(active,key=lambda k:(-(exact[k]-int(exact[k])),keys.index(k))):
            if remaining and result[k]<caps[k]: result[k]+=1; remaining-=1
    return result


def sft_source_priority(name):
    # Tilt towards explicit retrieval judgments and annotated evidence while
    # not repeating tiny datasets without bounds.
    if name.startswith('MSMARCO-graded'): return 1.5
    if name in ('Science-QASPER','Finance-FinQA','Science-Search'): return 2.
    if 'Citations' in name: return .65
    if '-Stack-' in name: return .75
    if '-Preference-' in name: return 1.25
    return 1.


def sft_exposure_plan(sources,requested,max_repeat):
    groups={d:[] for d in SFT_DOMAIN_WEIGHTS}
    for r in sources:
        if r['retained']>0: groups[r['domain']].append(r)
    counts={d:sum(r['retained'] for r in rows) for d,rows in groups.items()}
    if any(n==0 for n in counts.values()): raise RuntimeError(f'Missing required domain: unique counts={counts}. No silent general-data substitution.')
    # Each scheduled record has at most max_repeat appearances per balanced
    # epoch. If the rarest domain cannot sustain the desired budget, reduce
    # the whole epoch proportionally rather than substituting general data.
    cap={d:int(n*max_repeat) for d,n in counts.items()}
    size=min(int(requested),min(int(cap[d]/SFT_DOMAIN_WEIGHTS[d]) for d in cap))
    if size<1: raise RuntimeError('No feasible domain-balanced training epoch.')
    alloc=sft_apportion(size,SFT_DOMAIN_WEIGHTS,cap)
    per_source={}
    for d,rows in groups.items():
        ws={r['source']:r['retained']*sft_source_priority(r['source']) for r in rows}
        cs={r['source']:r['retained']*max_repeat for r in rows}
        per_source.update(sft_apportion(alloc[d],ws,cs))
    return {'requested_exposures':int(requested),'epoch_exposures':size,'domain_weights':dict(SFT_DOMAIN_WEIGHTS),
            'domain_unique':counts,'domain_exposures':alloc,'source_exposures':per_source,'max_repeat_per_epoch':max_repeat,
            'shortened_for_repeat_limit':size<int(requested)}


def sft_manifest(db,args):
    rows=[]
    for r in db.execute('SELECT source,task,quota,seen,retained,done,note,provenance FROM progress ORDER BY source'):
        row=dict(zip(('source','task','quota','scanned','retained','done','note','provenance'),r)); row['domain']=sft_domain_of(row['source'],row['task'])
        if row['source'].startswith(('MSMARCO-graded-','MSMARCO-hard-')):
            row['distinct_normalized_queries']=db.execute('SELECT COUNT(*) FROM route_queries WHERE source=?',(row['source'],)).fetchone()[0]
        rows.append(row)
    return {'recipe':SFT_RECIPE,'requested_records':args.supervised_records,'retained':sum(r['retained'] for r in rows),
            'sources':rows,'revisions':sft_meta(db,'revisions',{}),'seed':args.seed,'min_teacher_margin':args.min_teacher_margin,
            'validation_sha256':sft_meta(db,'validation_sha256'),'exclusion_sha256':sft_meta(db,'exclusion_sha256'),
            'note':'Source quotas are caps, not guaranteed counts. Training uses a separate balanced exposure schedule. Labels include human annotations, mined relations, community preferences and published teacher scores. Exact deduplication and a partial finance Stack Exchange/FiQA text-fragment guard; no guarantee of near-duplicate exclusion.'}


def sft_prepare(args):
    # This function does not inspect any checkpoint, instantiate an encoder,
    # or call torch.cuda. It can run in parallel with the V4.1 training process.
    torch.set_num_threads(args.cpu_threads)
    os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
    if os.name=='nt' and not args.normal_priority:
        try:
            import ctypes
            ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x00004000)
        except Exception: pass
    root=Path(args.data_dir); cache=Path(args.cache); root.mkdir(parents=True,exist_ok=True); cache.mkdir(parents=True,exist_ok=True)
    with sft_lock(root/'prepare.lock'),contextlib.closing(sft_db(root/'supervised.sqlite')) as db:
        sft_schema(db)
        settings={'recipe':SFT_RECIPE,'requested_records':args.supervised_records,'seed':args.seed,'min_teacher_margin':args.min_teacher_margin,'max_repeat_per_epoch':args.max_repeat_per_epoch,'graded_scan_limit':args.graded_scan_limit,'hard_scan_limit':args.hard_scan_limit,'graded_query_cap':args.graded_query_cap,'hard_query_cap':args.hard_query_cap}
        previous=sft_meta(db,'settings')
        if previous is not None and previous!=settings: raise RuntimeError('Preparation settings changed. Use the original settings or a separate --data-dir.')
        with db: sft_setmeta(db,'settings',settings)
        if sft_meta(db,'complete',False):
            say('Supervised collection already prepared.'); say(json.dumps(sft_meta(db,'manifest'),indent=2)); return
        say(f'CPU-only supervised preparation; no Stella, no CUDA, no parent checkpoint. Separate SQLite database; free disk {shutil.disk_usage(root).free/1e9:.1f} GB.')
        if previous is not None:
            say('RESUMING EXISTING PREPARATION (same recipe/settings and pinned revisions).')
            sft_preparation_status(db,root)
            say('Rechecking validation/exclusion identities; this reloads the original core/benchmark inputs, not completed broad-source scans.')
        core,valid,blocked,blocked_pairs=sft_core(args,cache)
        valpath=root/'validation_sources.json'
        payload=sft_validation_payload(valid)
        encoded=json.dumps(payload,sort_keys=True,separators=(',',':')).encode('utf-8')
        valhash=hashlib.sha256(encoded).hexdigest()
        # Hash the exact exclusion identities so interrupted preparation cannot
        # accidentally continue against a changed validation collection.
        h=hashlib.sha256()
        for x in sorted(blocked): h.update(x)
        for a,b in sorted(blocked_pairs): h.update(record_hash(a,b))
        exhash=h.hexdigest()
        if sft_meta(db,'validation_sha256',valhash)!=valhash or sft_meta(db,'exclusion_sha256',exhash)!=exhash:
            raise RuntimeError('Validation/exclusion data changed during preparation. Use a new data directory.')
        tmp=valpath.with_suffix('.tmp'); tmp.write_bytes(encoded); os.replace(tmp,valpath)
        with db: sft_setmeta(db,'validation_sha256',valhash); sft_setmeta(db,'exclusion_sha256',exhash)
        revs=sft_revisions(db,[SFT_MARCO,MARCO]+[r[2] for r in SFT_SPECS])
        sft_reuse_refs(db,args,revs[SFT_MARCO]); sft_make_refs(db,cache,revs[SFT_MARCO],args)
        scale=args.supervised_records/4000000
        for kind,repo,cfg,caps,limit in [('graded',SFT_MARCO,'bert-ensemble-margin-mse',SFT_GRADED_CAPS,args.graded_scan_limit),('hard',MARCO,'triplet-hard',SFT_HARD_CAPS,args.hard_scan_limit)]:
            actual={d:max(1,int(n*scale)) for d,n in caps.items()}
            sft_ingest_routed(db,kind,lambda skip,repo=repo,cfg=cfg:sft_stream(repo,cfg,cache,revs[repo],args.seed,skip),actual,limit,blocked,blocked_pairs,args)
        failures={}
        for name,task,repo,cfg,quota,fmt,prov,domain in SFT_SPECS:
            cap=max(1,int(quota*scale))
            def iterator(skip,repo=repo,cfg=cfg): return sft_stream(repo,cfg,cache,revs[repo],args.seed,skip)
            error=sft_ingest_pending(db,name,task,cap,prov,iterator,fmt,blocked,blocked_pairs,args)
            if error is not None: failures[name]=error
        for src in core:
            cap=len(src.rows)
            sft_ingest(db,src.name,src.task,cap,'original V4.1 targeted labels; lexical targets are heuristic',lambda skip,s=src:iter(s.rows[skip:]),'core',blocked,blocked_pairs,args)
        if failures:
            sft_preparation_status(db,root)
            say('PREPARATION INCOMPLETE. All successful sources are committed. Pending sources: '+json.dumps(failures,indent=2))
            raise RuntimeError('Retry required for '+', '.join(failures)+'. Rerun --prepare-supervised with the same options and directory. No completed collection has been published.')
        # Defense in depth: never publish a manifest if any committed source
        # cursor still says unfinished, including one left by an older build.
        unfinished=db.execute('SELECT source FROM progress WHERE done=0 ORDER BY source').fetchall()
        if unfinished:
            raise RuntimeError(f'Unfinished source cursors: {unfinished}; refusing to finalize.')
        manifest=sft_manifest(db,args)
        if not any(r['source'].startswith('MSMARCO-graded-') and r['retained']>0 for r in manifest['sources']): raise RuntimeError('No graded retrieval records.')
        manifest['exposure_plan']=sft_exposure_plan(manifest['sources'],args.supervised_records,args.max_repeat_per_epoch)
        plan=manifest['exposure_plan']
        say(f'Unique retained rows: {manifest["retained"]:,}; domain counts {plan["domain_unique"]}')
        say(f'Balanced epoch: {plan["epoch_exposures"]:,} exposures; domain targets {plan["domain_exposures"]}')
        if plan['shortened_for_repeat_limit']: say('WARNING: epoch shortened to respect maximum repeat limit; no substitution from general sources.')
        if plan['domain_unique']['finance']<args.supervised_records*.05:
            say('WARNING: finance has fewer than 5% of requested total unique rows. Review source counts; consider larger scan limits/new directory before training.')
        say('Checking prepared database integrity (may take time).')
        if db.execute('PRAGMA quick_check').fetchall()!=[('ok',)]: raise RuntimeError('Supervised data database integrity check failed.')
        # The mapping tables are retained for repair/reproducibility; training
        # never needs them. Finalize only after all source transactions complete.
        write_json(root/'manifest.json',manifest)
        with db: sft_setmeta(db,'complete',True); sft_setmeta(db,'manifest',manifest)
        say(json.dumps(manifest,indent=2)); say(f'SUPERVISED DATA READY: {manifest["retained"]:,} rows in {root.resolve()}')


@dataclass
class ScoredTriplet(Triplet):
    margin: float | None = None


def sft_read_rows(db,src,start,n,count=None):
    if count is not None and start+n>count:
        return sft_read_rows(db,src,start,count-start)+sft_read_rows(db,src,0,n-(count-start))
    vals=db.execute('SELECT a,p,n,margin,targets FROM rows WHERE source=? AND idx>=? AND idx<? ORDER BY idx',(src,start,start+n)).fetchall()
    if len(vals)!=n: raise RuntimeError(f'Damaged supervised collection: {src} {start}+{n}')
    return [Pair(a,p,tuple(NAN if t is None else t for t in json.loads(targets))) if targets is not None else ScoredTriplet(a,p,neg,margin) for a,p,neg,margin,targets in vals]


def sft_epoch_plan(manifest,args,epoch):
    # Exposure quotas, not uniform passes. Cyclic contiguous ranges make each
    # source's per-row repeat count differ by at most one within an epoch.
    # Number of steps is invariant across epochs; resume index is exact.
    quotas=manifest['exposure_plan']['source_exposures']; plan=[]
    for s in manifest['sources']:
        count=int(s['retained']); target=int(quotas.get(s['source'],0))
        if not count or not target: continue
        batch=min(count,args.retrieval_batch if s['task']=='retrieval' else args.batch_size)
        offset=(epoch*target)%count
        for k in range(0,target,batch): plan.append((s['source'],s['task'],(offset+k)%count,min(batch,target-k)))
    random.Random(args.seed+100003*epoch).shuffle(plan)
    return plan


class SFTParentLex(nn.Module):
    def __init__(self,model):
        super().__init__(); self.cfg=model.cfg
        self.register_buffer('table',(model.emb.weight.detach().float()*64).round().clamp(-127,127))
        self.register_buffer('w',model.lex_head.weight.detach().float().clone())
        self.register_buffer('b',model.lex_head.bias.detach().float().clone())
    @torch.no_grad()
    def forward(self,ids):
        mask=((ids!=self.cfg.pad_id)&(ids!=self.cfg.unk_id)).unsqueeze(-1)
        x=(F.embedding(ids,self.table)*mask).sum(1)
        return F.linear(F.normalize(x,dim=-1,eps=1e-8)*math.sqrt(self.cfg.width),self.w,self.b)


def sft_rank_objective(logits,rows,args,hard_scale=1.):
    b=len(rows); bits=binary_ste(logits); v=protected(bits)
    a,p=v[:b],v[b:2*b]; n=v[2*b:] if rows[0].n else None
    dup=duplicate_mask(rows,logits.device); lab=torch.arange(b,device=logits.device)
    sim=torch.bmm(a.transpose(0,1),p.transpose(0,1).transpose(1,2))/bits.shape[-1]
    pos=(a*p).mean(-1)
    valid=None; neg=None
    if n is not None:
        neg=(a*n).mean(-1); valid=valid_hard_negatives(rows,logits.device)
    weights=[((1,0,0,0,0),.35),((1,1,0,0,0),.30),((2,2,1,1,2),.35)]
    main=logits.sum()*0.; grade=logits.sum()*0.
    for w,alpha in weights:
        ww=logits.new_tensor(w); ww=ww/ww.sum()
        scores=(sim*ww[:,None,None]).sum(0).masked_fill(dup,-1e4)
        if n is not None:
            sn=(neg*ww).sum(-1).masked_fill(~valid,-1e4)
            scores=torch.cat((scores,sn[:,None]),1)
        main=main+alpha*F.cross_entropy(scores/.08,lab)
    if n is not None:
        gap=pos-neg
        # Independently train retrieval refinement P3/P5; P4 is primarily
        # trained by PAWS and NLI. Ranking uses binary forward values.
        hinge=(F.relu(args.hard_margin*hard_scale-gap[:,0])+.35*F.relu(args.hard_margin*hard_scale-gap[:,2])+.6*F.relu(args.hard_margin*hard_scale-gap[:,4]))
        main=main+hard_scale*args.hard_margin_weight*(hinge*valid).sum()/valid.sum().clamp_min(1)
        margins=logits.new_tensor([float('nan') if r.margin is None else r.margin for r in rows])
        graded=torch.isfinite(margins)&valid
        # The external scores are unbounded cross-encoder logit differences,
        # not cosine similarities. Monotone bounded mapping to Hamming margin.
        target=.85*torch.tanh(torch.nan_to_num(margins,nan=0.)/8.)
        for w,alpha in weights:
            ww=logits.new_tensor(w); ww=ww/ww.sum()
            err=F.smooth_l1_loss((gap*ww).sum(-1),target,reduction='none',beta=.15)
            grade=grade+alpha*(err*graded).sum()/graded.sum().clamp_min(1)
        err=F.smooth_l1_loss(gap[:,4],target,reduction='none',beta=.15)
        grade=grade+.3*(err*graded).sum()/graded.sum().clamp_min(1)
    return main,grade,bits


def sft_retrieval_step(model,tok,rows,device,args,parentlex,source=""):
    weak=("Citations" in source or "-Preference-" in source or "-Stack-" in source)
    strength=.7 if weak else 1.
    b=len(rows); groups=[([r.a for r in rows],args.query_len),([r.p for r in rows],args.passage_len)]
    if rows[0].n: groups.append(([r.n for r in rows],args.passage_len))
    chunks=[]; outputs=[]
    for texts,length in groups:
        for start in range(0,len(texts),args.microbatch):
            ids=tokenize(tok,texts[start:start+args.microbatch],length,device); chunks.append(ids)
            with torch.no_grad(): outputs.append(model(ids))
    logits=torch.cat(outputs).detach().requires_grad_(True)
    main,grade,bits=sft_rank_objective(logits,rows,args,hard_scale=.5 if weak else 1.)
    m=min(b,32); ids=tokenize(tok,[r.a for r in rows[:m]],args.query_len,device)
    target=parentlex(ids)
    anchor=F.mse_loss(torch.tanh(logits[:m,1]*2),torch.tanh(target*2))
    loss=strength*main+args.margin_weight*grade+args.lexical_anchor_weight*anchor+regularize(logits[:min(128,len(logits))],bits[:min(128,len(bits))])
    if not torch.isfinite(loss): raise FloatingPointError('Nonfinite supervised retrieval loss')
    grad=torch.autograd.grad(loss,logits)[0].detach(); off=0
    for ids,old in zip(chunks,outputs):
        current=model(ids); current.backward(grad[off:off+len(old)]); off+=len(old)
    return float(loss.detach()),{'ranking':float(main.detach()),'graded':float(grade.detach()),'lex_anchor':float(anchor.detach())}


@torch.inference_mode()
def sft_dev_evaluate(model,tok,device,args):
    # All profiles use the same P1 candidates. Choose weights only on development
    # labels, never the benchmark test. Candidate coverage relative to unweighted
    # full top-10 is reported explicitly (not weighted exhaustive recall).
    report={}; backend,faiss=search_backend(args)
    sums=np.zeros(len(SFT_PROFILES),dtype=np.float64); total_weight=0.
    profiles=np.asarray(SFT_PROFILES,dtype=np.int32)
    for name,split,ids,docs,qlist,rel in args._dev_sets:
        d=encode_packed_batched(model,tok,docs,device,args.passage_len,args.microbatch)
        q=encode_packed_batched(model,tok,[t for _,t in qlist],device,args.query_len,args.microbatch)
        ix=TurboSearchIndex(d,args,backend,faiss); nd=np.zeros(len(profiles)); recover=[]; fullnd=[]
        for (qid,_),query in zip(qlist,q):
            cand,_=ix.first.search(query[:128],min(len(d),max(10,args.candidates)))
            exact,_=ix.search(query,10,args.candidates,'full')
            recover.append(float(np.isin(exact,cand).mean()))
            fullnd.append(rank_metrics(ids[exact],rel[qid])['ndcg@10'])
            # Candidate pool is tiny; one exact integer per-plane distance matrix.
            per=np.stack([packed_distance(query[i*128:(i+1)*128],d[cand,i*128:(i+1)*128],backend) for i in range(5)],1)
            distances=per@profiles.T
            for i in range(len(profiles)):
                rank=cand[np.lexsort((cand,distances[:,i]))[:10]]
                nd[i]+=rank_metrics(ids[rank],rel[qid])['ndcg@10']
        nd/=len(q); weight=SFT_DEV_WEIGHTS[name]; sums+=weight*nd; total_weight+=weight
        report['Development-'+name]={'split':split,'documents':len(d),'queries':len(q),'full_ndcg@10':float(np.mean(fullnd)),
            'unweighted_progressive_ndcg@10':float(nd[0]),'full_top10_candidate_recall':float(np.mean(recover)),
            'profiles_ndcg@10':{','.join(map(str,w)):float(s) for w,s in zip(SFT_PROFILES,nd)}}
    means=sums/total_weight; i=int(np.argmax(means)); profile=list(SFT_PROFILES[i]); key=','.join(map(str,profile))
    for name,v in report.items():
        v['ndcg@10']=v['profiles_ndcg@10'][key]; v['plane_weights']=profile
        say(f'{name}: {json.dumps(v)}')
    return report,profile,float(means[i]),float(means[0])


def sft_select(report,dev):
    def read(s,k):
        v=report.get(s,{}).get(k)
        if v is None or not math.isfinite(v): raise RuntimeError(f'Missing validation metric {s}/{k}')
        return float(v)
    vals={'dev_ndcg':dev,'filtered_hard_mrr':read('MSMARCO-filtered-holdout','p5_sampled_mrr_with_own_negative'),
          'paws_auc':read('PAWS-validation','p4_roc_auc'),'sts_p2':read('STSB-validation','p2_only_spearman'),
          'word_p2':read('WordSim353-validation','p2_only_spearman')}
    score=.75*dev+.10*vals['filtered_hard_mrr']+.05*(vals['paws_auc']+vals['sts_p2']+vals['word_p2'])
    return float(score),vals


def sft_save(path,model,opt,step,args,manifest_sha,parent_sha,best,baseline,patience,done=False):
    atomic_save({'training_version':SFT_VERSION,'config':asdict(model.cfg),'model':model.state_dict(),'optimizer':opt.state_dict(),
                 'step':step,'args':{k:v for k,v in vars(args).items() if not k.startswith('_')},'manifest_sha':manifest_sha,
                 'parent_sha':parent_sha,'best':best,'baseline':baseline,'patience':patience,'done':done},path)


def sft_lr(args,step,total):
    if step<args.warmup: return args.lr*max(.05,(step+1)/max(1,args.warmup))
    frac=min(1.,max(0.,(step-args.warmup)/max(1,total-args.warmup)))
    return args.lr*(.1+.9*.5*(1+math.cos(math.pi*frac)))


def sft_parent(args):
    from tokenizers import Tokenizer
    root=Path(args.from_run)
    latest=bool(getattr(args,'parent_latest',False))
    ck=root/('checkpoint.pt' if latest else 'best_checkpoint.pt')
    if not ck.is_file(): raise FileNotFoundError(f'Parent {"latest" if latest else "best"} checkpoint missing: {ck}. Finish V4.1 first.')
    if not args.allow_unfinished_parent:
        if not (root/'validation.json').is_file(): raise RuntimeError('Parent final validation.json is missing. Wait until V4.1 finishes.')
    digest=sft_digest(ck); state=torch.load(ck,map_location='cpu',weights_only=True)
    if state.get('training_version')!=41: raise RuntimeError('Expected a V4.1 training checkpoint.')
    if not args.allow_unfinished_parent:
        final=json.loads((root/'validation.json').read_text(encoding='utf-8'))
        step_key='latest_step' if latest else 'best_step'
        if int(final[step_key])!=int(state['step']): raise RuntimeError(f'Parent {step_key} does not match final report: checkpoint {state["step"]}, report {final[step_key]}.')
    cfg=ModelConfig(**state['config'])
    if cfg.architecture!='hdc_native' or cfg.width!=448 or cfg.planes!=5 or cfg.cells!=1024: raise RuntimeError('Expected the 15M Extended Native architecture.')
    model=MPHDC(cfg); model.load_state_dict(state['model'],strict=True)
    tok=Tokenizer.from_file(str(root/'tokenizer.json')); tok.no_padding(); tok.no_truncation()
    if tok.get_vocab_size()!=cfg.vocab_size or tok.token_to_id('[PAD]')!=cfg.pad_id or tok.token_to_id('[UNK]')!=cfg.unk_id: raise RuntimeError('Parent tokenizer/config mismatch.')
    meta={'parent_step':int(state['step']),'parent_sha256':digest,'tokenizer_sha256':hashlib.sha256(tok.to_str().encode()).hexdigest(),
          'query_len':int(state['args']['query_len']),'passage_len':int(state['args']['passage_len'])}
    args._v45_parent_saved={k:state['args'].get(k) for k in ('teacher','live_teacher','cache','data_manifest','teacher_plan','query_len','passage_len','teacher_max_len')}
    del state
    say(f'Parent checkpoint: {ck.resolve()} | {"latest" if latest else "best"} | step {meta["parent_step"]:,}')
    return model,tok,meta


def sft_restore_parent_args(args,saved):
    # Preserve the selected, unfurled V4.1 training checkpoint on every SFT
    # resume. Old SFT checkpoints predate this option and used best only.
    saved_latest=bool(saved.get('parent_latest',False))
    saved_root=saved.get('from_run','mp_hdc_v41_native_run')
    if 'parent_latest' in args._explicit and args.parent_latest!=saved_latest:
        raise RuntimeError('Cannot change the parent checkpoint selection on resume; start a new --output.')
    if 'from_run' in args._explicit and Path(args.from_run).resolve()!=Path(saved_root).resolve():
        raise RuntimeError('Cannot change --from-run on resume; start a new --output.')
    args.parent_latest=saved_latest
    args.from_run=saved_root
    args.allow_unfinished_parent=bool(saved.get('allow_unfinished_parent',False))


def sft_train(args):
    root=Path(args.data_dir).resolve(); out=Path(args.output); cache=Path(args.cache)
    args.data_dir=str(root)
    if out.resolve() in (root,Path('mp_hdc_v42_targeted_run').resolve(),Path('mp_hdc_v43_two_plane_run').resolve(),Path('mp_hdc_v44_strengths_run').resolve()): raise RuntimeError('Use a fresh V4.5 output directory, not the prepared data or a previous run.')
    if out.resolve()==Path(args.from_run).resolve(): raise RuntimeError('Never use the parent run as the fine-tuning output.')
    if not (root/'manifest.json').is_file(): raise RuntimeError('Run --prepare-supervised first; no complete manifest found.')
    # Prevent preparation/repair from writing while the student reads the DB.
    with sft_lock(root/'prepare.lock'),sft_lock(out/'training.lock'),contextlib.closing(sft_db(root/'supervised.sqlite',True)) as db,contextlib.ExitStack() as stack:
        if not sft_meta(db,'complete',False): raise RuntimeError('Preparation has not finalized.')
        manifest=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
        if manifest!=sft_meta(db,'manifest') or manifest.get('recipe')!=SFT_RECIPE: raise RuntimeError('Manifest and DB metadata differ or preparation recipe is unsupported.')
        if manifest['seed']!=args.seed and not args.resume: raise RuntimeError('Training --seed must match the prepared validation/data split.')
        if sft_digest(root/'validation_sources.json')!=manifest['validation_sha256']: raise RuntimeError('Validation sources changed.')
        manifest_sha=sft_digest(root/'manifest.json')
        ckpt=out/'checkpoint.pt'; state=None; requested_cap=args.max_steps
        if args.extend_pilot and not args.resume: raise RuntimeError('--extend-pilot requires --resume')
        if args.resume:
            bestfile=out/'best_checkpoint.pt'
            if not ckpt.is_file() and not bestfile.is_file(): raise FileNotFoundError(ckpt)
            state=torch.load(ckpt if ckpt.is_file() else bestfile,map_location='cpu',weights_only=True)
            # An interruption between an atomic best save and latest save must
            # not lose a completed validation/checkpoint.
            if bestfile.is_file() and bestfile.stat().st_mtime_ns>=(ckpt.stat().st_mtime_ns if ckpt.is_file() else 0):
                candidate=torch.load(bestfile,map_location='cpu',weights_only=True)
                if candidate['step']>state['step']: state=candidate
                del candidate
            if state['manifest_sha']!=manifest_sha or state['training_version']!=SFT_VERSION: raise RuntimeError('Checkpoint/data version mismatch.')
            sft_restore_parent_args(args,state['args'])
            if out.resolve()==Path(args.from_run).resolve(): raise RuntimeError('Never use the parent run as the fine-tuning output.')
            # Resume the exact epoch schedule and loss settings; hardware options
            # may change. Reject explicit conflicting options.
            for k in ('epochs','min_epochs','retrieval_batch','batch_size','seed','lr','embedding_lr_scale','freeze_steps','warmup','eval_every','save_every','patience','min_delta','margin_weight','hard_margin','hard_margin_weight','lexical_anchor_weight','geometry_weight','paws_weight','paws_soft_weight','max_steps','candidates','dev_datasets','max_semantic_drop','max_domain_drop','max_general_drop','eval_samples','objective','mixture','source_priority','supervised_records','max_repeat_per_epoch','p2_gradient_scale','extra_queries','extra_positives','extra_negatives','temperature','order_temperature','ambiguity_gap','ambiguity_threshold','quora_dev','quora_queries','quora_distractors','max_weighted_dev_drop','no_external_eval','specialized_batch','lexical_step_share','context_step_share','parent_weight','candidate_weight','candidate_temperature','parent_temperature','context_loss_weight','max_candidate_drop','gradient_probe_every')+V45_RESUME_KEYS:
                if k=='max_steps' and args.extend_pilot: continue
                if k in args._explicit and getattr(args,k)!=state['args'][k]: raise RuntimeError(f'Cannot change --{k.replace("_","-")} on resume.')
                setattr(args,k,state['args'][k])
            if args.extend_pilot:
                old=int(state['args']['max_steps']); new=int(requested_cap)
                if old<=0 or (new and new<=old) or state['patience'].get('stopped',False): raise RuntimeError('Can only extend a capped pilot to a larger budget or zero (full run), before early stopping.')
                args.max_steps=new
                say(f'Extending pilot cap {old:,} to {new or "full schedule"}; optimizer and original LR horizon retained.')
            elif state.get('done'):
                say('Fine-tuning already completed. Selected checkpoint: '+str(out/'encoder.pt')); return
        elif ckpt.exists() or (out/'encoder.pt').exists(): raise RuntimeError('Output already contains a run. Use --resume or a new --output.')
        torch.set_num_threads(args.cpu_threads); torch.manual_seed(args.seed)
        if manifest['seed']!=args.seed: raise RuntimeError('Prepared validation seed differs.')
        # Derive a run-local exposure plan; never alter the prepared manifest.
        raw_manifest=manifest; manifest=dict(raw_manifest); manifest['exposure_plan']=v44_plan(raw_manifest,args)
        manifest['training_recipe']=V45_RECIPE; manifest['objective']=args.objective
        args._data_db=db
        if args.objective=='ordered':
            ixpath=v43_build_judgments(db,root,raw_manifest,manifest_sha,args)
            args._judgments=stack.enter_context(contextlib.closing(sft_db(ixpath,True)))
        else: args._judgments=None
        say(f'V4.5 objective={args.objective}; mixture={args.mixture}; source priority={args.source_priority}; P2 retrieval gradient={0. if args.objective=="aligned" else args.p2_gradient_scale:.2f}; deployed weights={V43_PROFILE}')
        device=device_for(args.device)
        args.from_run=str(Path(args.from_run).resolve())
        model,tok,parent=sft_parent(args); args.query_len=parent['query_len']; args.passage_len=parent['passage_len']
        if state is not None and parent['parent_sha256']!=state['parent_sha']: raise RuntimeError('Parent checkpoint changed since fine-tuning began.')
        reader,teacher_sources,teacher_info=v45_open_teacher(args,stack)
        manifest['distillation']=teacher_info; manifest['loss_coefficients']=v45_loss_weights(args)
        if state is not None and json.loads((out/'data_manifest.json').read_text(encoding='utf-8'))!=manifest:
            raise RuntimeError('Run-local teacher or supervised data plan changed; refusing incompatible resume.')
        if state is not None:
            saved=json.loads((out/'parent.json').read_text(encoding='utf-8'))
            if saved!=parent: raise RuntimeError('Parent tokenizer or lengths changed.')
        else:
            write_json(out/'parent.json',parent); tok.save(str(out/'tokenizer.json')); write_json(out/'data_manifest.json',manifest)
        model.to(device); parentlex=V44Parent(model).to(device).eval()
        # The teacher is a read-only embedding cache, not a running model.
        valid=sft_load_validation(root/'validation_sources.json'); args._dev_sets=load_development(cache,args)
        if args.quora_dev:
            args._quora_set=v43_quora_dev(cache,args)
            name,split,ids,docs,qlist,rel=args._quora_set
            qsig=hashlib.sha256(json.dumps([ids.tolist(),docs,qlist,rel],sort_keys=True,ensure_ascii=False).encode('utf-8')).hexdigest()
            qmeta=out/'quora_dev_identity.json'
            if state is not None and json.loads(qmeta.read_text(encoding='utf-8'))['sha256']!=qsig: raise RuntimeError('Quora validation subcorpus changed.')
            if state is None: write_json(qmeta,{'sha256':qsig,'queries':len(qlist),'documents':len(docs)})
        frozen_w=model.head.weight.detach()[model.cfg.cells:].clone(); frozen_b=model.head.bias.detach()[model.cfg.cells:].clone()
        opt=torch.optim.AdamW([{'params':[p for n,p in model.named_parameters() if n!='emb.weight'],'lr':args.lr,'weight_decay':.01},
                               {'params':[model.emb.weight],'lr':args.lr*args.embedding_lr_scale,'weight_decay':0.}])
        per_epoch=len(v45_epoch_plan(manifest,args,0)); schedule_total=per_epoch*args.epochs; total=schedule_total
        source_counts={r['source']:r['retained'] for r in manifest['sources']}
        if args.max_steps: total=min(total,args.max_steps)
        if total<1: raise RuntimeError('Empty training schedule.')
        step=0; best=None; baseline=None; patience={'reference':None,'bad_checks':0,'stopped':False}
        if state is not None:
            model.load_state_dict(state['model']); opt.load_state_dict(state['optimizer']); step=int(state['step']); best=state['best']; baseline=state['baseline']; patience=state['patience']; del state
            selection=out/'best_selection.json'
            if not (out/'encoder.pt').is_file() or not selection.is_file() or json.loads(selection.read_text(encoding='utf-8')).get('step')!=best['step']:
                saved_best=torch.load(out/'best_checkpoint.pt',map_location='cpu',weights_only=True)
                if saved_best['step']!=best['step'] or saved_best['parent_sha']!=parent['parent_sha256']: raise RuntimeError('Best checkpoint metadata mismatch.')
                best_model=MPHDC(ModelConfig(**saved_best['config'])); best_model.load_state_dict(saved_best['model']); export(best_model,out,args,'encoder.pt',best['step']); write_json(selection,best)
                del saved_best,best_model
        say(f'V4.5 native relational continuation | parent step {parent["parent_step"]:,} | {sum(p.numel() for p in model.parameters()):,} parameters | device {device}')
        say(f'{manifest["retained"]:,} unique supervised records available; {teacher_info["train_rows"]:,} cached teacher rows; {per_epoch:,} mixed optimizer steps/teacher epoch; maximum {total:,} steps ({args.epochs} teacher epochs); no live teacher.')
        say('Normalized loss coefficients: '+json.dumps(manifest['loss_coefficients']))
        say('Every optimizer update accumulates one relational teacher batch and one supplementary supervised batch before AdamW. Teacher pass defines the epoch; supervised records advance through their own balanced schedule.')
        say('Supplementary full-cycle domain exposures (not teacher-epoch exposures): '+json.dumps(manifest['exposure_plan']['domain_exposures']))
        say('Domain unique records: '+json.dumps(manifest['exposure_plan']['domain_unique']))
        say('Supplementary full-cycle source exposures: '+json.dumps(manifest['exposure_plan']['source_exposures']))
        say('Supplementary full-cycle optimizer steps: '+json.dumps(manifest['exposure_plan']['domain_steps']))
        say('Supplementary task shares: '+json.dumps(manifest['exposure_plan']['optimizer_step_shares']))
        say(f'Full LR horizon {schedule_total:,} steps; pilot cap {args.max_steps or "none"}. P3-P5 projection rows frozen; shared embedding/encoder changes can still alter their codes.')
        say('Exposure and repeat caps count scheduled base rows; additional judged documents are bounded per step, not counted as new corpus rows.')
        args.ann=False; args.bge_weight=0.; args.bge_every=1
        def validate(step):
            nonlocal best,baseline,patience
            report=evaluate(model,tok,valid,device,args)
            dev,profile,nd,unweighted=v43_dev_evaluate(model,tok,device,args); report.update(dev)
            gen=v43_general_eval(model,tok,valid,device,args)
            if args.quora_dev: gen.update(v43_quora_eval(model,tok,device,args)); say('Quora validation subcorpus: '+json.dumps(gen))
            report['V43-general']=gen; score,components=v44_select(report,nd)
            report['V45-teacher-fidelity']=v45_fidelity_eval(model,tok,device,args,parentlex,reader,teacher_sources,teacher_info)
            dev_weights={k:SFT_DEV_WEIGHTS[k.removeprefix('Development-')] for k in dev}
            exhaustive_nd=sum(dev_weights[k]*report[k]['exhaustive_weighted_ndcg@10'] for k in dev)/sum(dev_weights.values())
            entry={'step':step,'parent_step':parent['parent_step'],'selection_score':score,'components':components,'plane_weights':profile,
                   'weighted_dev_ndcg':nd,'weighted_exhaustive_ndcg':exhaustive_nd,'unweighted_dev_ndcg':unweighted,'metrics':report}
            if baseline is None: baseline=entry
            # The selected parent remains a candidate at step 0. Do not export
            # a fine-tuned model that regresses dev retrieval or loses >2.5 pp
            # of protected semantic correlation, even if another metric rises.
            domain_guard={k: report[k]['ndcg@10']>=baseline['metrics'][k]['ndcg@10']-args.max_domain_drop for k in dev}
            general_guard=all(components[k]>=baseline['components'][k]-args.max_general_drop for k in ('filtered_hard_mrr','nq_pooled_mrr10','quora_dev_ndcg10') if k in components)
            acceptable=(nd>=baseline['weighted_dev_ndcg']-args.max_weighted_dev_drop and all(domain_guard.values()) and general_guard and all(components[k]>=baseline['components'][k]-args.max_semantic_drop for k in ('sts_p2','word_p2','sts_weighted','word_weighted')))
            candidate_guard={k:report[k]['weighted_top10_candidate_recall']>=baseline['metrics'][k]['weighted_top10_candidate_recall']-args.max_candidate_drop for k in dev}
            if args.quora_dev: candidate_guard['quora']=gen['quora_weighted_candidate_recall']>=baseline['metrics']['V43-general']['quora_weighted_candidate_recall']-args.max_candidate_drop
            exhaustive_guard={k:report[k]['exhaustive_weighted_ndcg@10']>=baseline['metrics'][k]['exhaustive_weighted_ndcg@10']-args.max_domain_drop for k in dev}
            acceptable=acceptable and all(candidate_guard.values()) and all(exhaustive_guard.values()) and exhaustive_nd>=baseline['weighted_exhaustive_ndcg']-args.max_weighted_dev_drop
            entry['exhaustive_guard']=exhaustive_guard
            entry['domain_guard']=domain_guard; entry['general_guard']=general_guard; entry['candidate_guard']=candidate_guard
            entry['eligible_for_best']=acceptable
            new_best=best is None or (acceptable and score>best['selection_score'])
            if acceptable and (patience['reference'] is None or score>patience['reference']+args.min_delta):
                patience.update(reference=score,bad_checks=0)
            elif step>=per_epoch*args.min_epochs: patience['bad_checks']+=1
            if step>=per_epoch*args.min_epochs and args.patience>0 and patience['bad_checks']>=args.patience: patience['stopped']=True
            entry['patience']=dict(patience)
            if new_best:
                best=entry
                sft_save(out/'best_checkpoint.pt',model,opt,step,args,manifest_sha,parent['parent_sha256'],best,baseline,patience)
                export(model,out,args,'encoder.pt',step); write_json(out/'best_selection.json',best)
                say(f'NEW BEST SFT step {step:,}; score={score:.5f}; weights={profile}; dev nDCG={nd:.5f}')
            write_json(out/'validation_latest.json',entry)
            with (out/'validation_history.jsonl').open('a',encoding='utf-8') as f: f.write(json.dumps(entry)+'\n')
            say(f'SFT validation {step:,}: {score:.5f}; best {best["selection_score"]:.5f}; patience {patience["bad_checks"]}/{args.patience}; guard={acceptable}')
            sft_save(ckpt,model,opt,step,args,manifest_sha,parent['parent_sha256'],best,baseline,patience)
            export(model,out,args,'encoder_latest.pt',step); model.train()
        if args.extend_pilot and step>=total: raise RuntimeError('The extended budget has no remaining steps. Start a new experiment to change the full epoch horizon.')
        if best is None: validate(step)
        start=time.perf_counter(); rec=0; losses=[]; parts={}; last_eval=step if best is not None and step==0 else -1
        try:
            while step<total and not patience['stopped']:
                epoch=step//per_epoch; plan=v45_epoch_plan(manifest,args,epoch)
                for teacher_item,sup_item in plan[step%per_epoch:]:
                    tsource,ttask,toffset,tn=teacher_item; source,task,offset,n=sup_item
                    if step>=total or patience['stopped']: break
                    rows=sft_read_rows(db,source,offset,n,source_counts[source])
                    trows=prefix_rows(teacher_sources[tsource],toffset,tn)
                    if len(trows)!=tn: raise RuntimeError('Missing committed teacher corpus rows')
                    model.train(); model.emb.weight.requires_grad_(step>=args.freeze_steps)
                    lr=sft_lr(args,step,schedule_total); opt.param_groups[0]['lr']=lr; opt.param_groups[1]['lr']=lr*args.embedding_lr_scale
                    opt.zero_grad(set_to_none=True)
                    args._probe_grad=bool(args.gradient_probe_every and (step+1)%args.gradient_probe_every==0)
                    teacher_loss,teacher_detail=v45_distill_step(model,tok,trows,ttask,device,args,parentlex,reader)
                    sup_loss,sup_detail=v45_supervised_step(model,tok,rows,device,args,parentlex,source,task,step+1)
                    loss=teacher_loss+sup_loss; detail={**teacher_detail,**sup_detail,'teacher_loss':teacher_loss,'supervised_loss':sup_loss,'teacher_rows':float(tn),'supervised_rows':float(len(rows))}
                    group='retrieval' if task=='retrieval' else ('context' if task in ('nli','paws') else 'lexical')
                    detail['update_'+group]=1.
                    # No direct updates or AdamW decay to the unused plane rows.
                    # Shared token/context representations and anchor folding
                    # can still change P3-P5 outputs; they are not trained targets.
                    if model.head.weight.grad is not None: model.head.weight.grad[model.cfg.cells:].zero_()
                    if model.head.bias.grad is not None: model.head.bias.grad[model.cfg.cells:].zero_()
                    detail['preclip_grad_'+group]=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)); opt.step()
                    with torch.no_grad():
                        model.head.weight[model.cfg.cells:].copy_(frozen_w); model.head.bias[model.cfg.cells:].copy_(frozen_b)
                    step+=1
                    rec+=len(rows)+len(trows); losses.append(loss)
                    for k,v in detail.items(): parts.setdefault(k,[]).append(v)
                    if step%args.log_every==0 or step==1:
                        elapsed=max(1e-6,time.perf_counter()-start); detail=' '.join(f'{k}={sum(v)/len(losses):.4f}' if k.startswith('update_') else f'{k}={np.mean(v):.4f}' for k,v in sorted(parts.items()))
                        say(f'DISTILL {step:,}/{total:,} | teacher epoch {epoch+1}/{args.epochs} | teacher {tsource} + supervised {source} | loss {np.mean(losses):.4f} | lr {lr:.2e} | {len(losses)/elapsed:.2f} steps/s | {rec/elapsed:.1f} records/s | {detail}')
                        start=time.perf_counter(); rec=0; losses=[]; parts={}
                    if step%args.eval_every==0 or step==total:
                        validate(step); last_eval=step; start=time.perf_counter(); rec=0; losses=[]; parts={}
                    elif step%args.save_every==0:
                        sft_save(ckpt,model,opt,step,args,manifest_sha,parent['parent_sha256'],best,baseline,patience)
                        export(model,out,args,'encoder_latest.pt',step)
        except KeyboardInterrupt:
            say('Interrupted. Resume from the last committed checkpoint; no partial optimizer step saved.'); return
        if last_eval!=step: validate(step)
        selected,_,_=load_encoder(out,device)
        final={'parent':parent,'best_step':best['step'],'latest_step':step,'best_selection':best,'baseline':baseline,
               'patience':patience,'stop_reason':'early_stopping' if patience['stopped'] else ('pilot_cap' if args.max_steps and total<schedule_total else 'max_steps'),
               'retained_supervised_records':manifest['retained'],'steps_per_epoch':per_epoch,'completed_teacher_epochs':step//per_epoch,'exposure_plan':manifest['exposure_plan'],'distillation':teacher_info,'loss_coefficients':manifest['loss_coefficients']}
        if not args.no_external_eval and not args.max_steps: final['external_test']=external_eval(selected,tok,cache,device,args)
        write_json(out/'validation.json',final)
        sft_save(ckpt,model,opt,step,args,manifest_sha,parent['parent_sha256'],best,baseline,patience,done=True)
        say(f'Done. Parent step {parent["parent_step"]:,}; best SFT step {best["step"]:,}; latest {step:,}; weights {best["plane_weights"]}. Files: {out.resolve()}')


def sft_parser():
    p=argparse.ArgumentParser(description='MP-HDC V4.5 native relational distillation. Reuse V4.1 offline Stella cache, V4.2 data and V4.3 judgments.')
    p.add_argument('--prepare-supervised','--prepare-data','--prepare-judgments',dest='prepare_supervised',action='store_true',help='Build only the resumable local judgment index from the existing V4.2 dataset.')
    p.add_argument('--prepare-status',action='store_true',help='Read committed preparation progress without downloading, training or modifying the database.')
    p.add_argument('--resume',action='store_true'); p.add_argument('--self-test',action='store_true')
    p.add_argument('--from-run',default='mp_hdc_v41_native_run'); p.add_argument('--output',default=SFT_DEFAULT_OUT)
    p.add_argument('--parent-latest',action='store_true',default=True,help='Initialize SFT from the final V4.1 checkpoint.pt rather than best_checkpoint.pt. Saved in SFT checkpoint for resume.')
    p.add_argument('--parent-best',dest='parent_latest',action='store_false'); p.add_argument('--extend-pilot',action='store_true')
    p.add_argument('--data-dir',default=SFT_DEFAULT_DATA); p.add_argument('--cache',default='mp_hdc_cache')
    p.add_argument('--supervised-records',type=int,default=4000000,help='Target base record exposures per balanced epoch; additional judgments are bounded separately.'); p.add_argument('--prep-chunk',type=int,default=2048)
    p.add_argument('--graded-scan-limit',type=int,default=20000000); p.add_argument('--hard-scan-limit',type=int,default=8000000)
    p.add_argument('--graded-query-cap',type=int,default=16); p.add_argument('--hard-query-cap',type=int,default=8)
    p.add_argument('--max-repeat-per-epoch',type=int,default=6,help='Cap on per-record repeats. Shortens epoch rather than replacing a scarce domain.')
    p.add_argument('--reuse-refs-from',default='mp_hdc_v42_supervised_data/supervised.sqlite',help='Optional read-only prior MS MARCO ID lookup if revision matches.')
    p.add_argument('--min-teacher-margin',type=float,default=1.); p.add_argument('--normal-priority',action='store_true')
    p.add_argument('--allow-unfinished-parent',action='store_true',help='Explicit experimental override; normal training requires finished parent.')
    p.add_argument('--device',choices=['auto','cpu','cuda','mps'],default='auto'); p.add_argument('--cpu-threads',type=int,default=2)
    p.add_argument('--backend',choices=['auto','faiss','numpy','reference'],default='auto'); p.add_argument('--search-threads',type=int,default=1)
    p.add_argument('--seed',type=int,default=42); p.add_argument('--epochs',type=int,default=5); p.add_argument('--min-epochs',type=int,default=1)
    p.add_argument('--max-steps',type=int,default=0,help='Optional pilot cap; default complete at most --epochs balanced epochs.')
    p.add_argument('--retrieval-batch',type=int,default=128); p.add_argument('--batch-size',type=int,default=64); p.add_argument('--microbatch',type=int,default=64)
    p.add_argument('--lr',type=float,default=3e-5); p.add_argument('--embedding-lr-scale',type=float,default=.1); p.add_argument('--freeze-steps',type=int,default=500)
    p.add_argument('--warmup',type=int,default=500); p.add_argument('--eval-every',type=int,default=1000); p.add_argument('--save-every',type=int,default=1000)
    p.add_argument('--log-every',type=int,default=100); p.add_argument('--eval-samples',type=int,default=512)
    p.add_argument('--patience',type=int,default=10); p.add_argument('--min-delta',type=float,default=.0005); p.add_argument('--max-semantic-drop',type=float,default=.01)
    p.add_argument('--max-domain-drop',type=float,default=.015); p.add_argument('--max-general-drop',type=float,default=.03)
    p.add_argument('--hard-margin',type=float,default=.15); p.add_argument('--hard-margin-weight',type=float,default=1.5); p.add_argument('--margin-weight',type=float,default=2.)
    p.add_argument('--lexical-anchor-weight',type=float,default=.5); p.add_argument('--geometry-weight',type=float,default=.15)
    p.add_argument('--paws-weight',type=float,default=2.); p.add_argument('--paws-soft-weight',type=float,default=.5)
    p.add_argument('--candidates',type=int,default=100); p.add_argument('--dev-datasets',default='scifact,nfcorpus,fiqa')
    p.add_argument('--no-external-eval',action='store_true')
    p.add_argument('--objective',choices=['aligned','scaled','ordered'],default='ordered',help='Aligned: P2 retrieval detached; scaled: controlled P2 gradient; ordered: relative ranking, local judgment groups, negative screening.')
    p.add_argument('--mixture',choices=['original','rebalanced'],default='rebalanced')
    p.add_argument('--source-priority',choices=['original','quality'],default='quality')
    p.add_argument('--p2-gradient-scale',type=float,default=.20)
    p.add_argument('--specialized-batch',type=int,default=64,help='Effective specialized update size; --batch-size controls accumulation microbatches.')
    p.add_argument('--lexical-step-share',type=float,default=.15); p.add_argument('--context-step-share',type=float,default=.10)
    p.add_argument('--parent-weight',type=float,default=.10); p.add_argument('--candidate-weight',type=float,default=.05)
    p.add_argument('--candidate-temperature',type=float,default=.08); p.add_argument('--parent-temperature',type=float,default=.10)
    p.add_argument('--context-loss-weight',type=float,default=.25); p.add_argument('--max-candidate-drop',type=float,default=.02)
    p.add_argument('--gradient-probe-every',type=int,default=100,help='Weighted objective gradient norms at output logits; zero disables.')
    p.add_argument('--candidate-sweep',action='store_true'); p.add_argument('--sweep-candidates',nargs='+',type=int,default=[100,250,500,1000])
    p.add_argument('--extra-queries',type=int,default=16); p.add_argument('--extra-positives',type=int,default=2); p.add_argument('--extra-negatives',type=int,default=4)
    p.add_argument('--temperature',type=float,default=.08); p.add_argument('--order-temperature',type=float,default=.10)
    p.add_argument('--ambiguity-gap',type=float,default=.08); p.add_argument('--ambiguity-threshold',type=float,default=.45)
    p.add_argument('--judgment-chunk',type=int,default=8192)
    p.add_argument('--quora-dev',action=argparse.BooleanOptionalAction,default=True); p.add_argument('--quora-queries',type=int,default=256); p.add_argument('--quora-distractors',type=int,default=20000)
    p.add_argument('--max-weighted-dev-drop',type=float,default=.005)
    p.add_argument('--diagnose-retrieval',action='store_true'); p.add_argument('--diagnostic-checkpoint',choices=['parent','best','latest'],default='parent'); p.add_argument('--diagnostic-doc-block',type=int,default=2048)
    p.add_argument('--distill-status',action='store_true',help='Verify the selected parent, exact corpus and cached teacher prefix samples on CPU; no training or downloads.')
    p.add_argument('--teacher-cache-dir',default='',help='Original V4.1 mp_hdc_cache root; auto-discover matching plan by default.')
    p.add_argument('--broad-db',default='',help='Optional explicit original V4.1 corpus.sqlite path, verified against saved manifest.')
    p.add_argument('--check-teacher-cache',action='store_true',help='Also perform the full SQLite quick_check; may take minutes.')
    p.add_argument('--teacher-batch-size',type=int,default=128,help='Prepared original broad rows per distillation optimizer step.')
    p.add_argument('--teacher-holdout-rows',type=int,default=32,help='Maximum held-out teacher fidelity probe rows per source (not independent of parent).')
    p.add_argument('--teacher-cache-capacity',type=int,default=20000,help='RAM LRU capacity for normalized FP16 cache vectors.')
    p.add_argument('--teacher-temperature',type=float,default=.06); p.add_argument('--teacher-student-temperature',type=float,default=.10)
    p.add_argument('--teacher-neighborhood-weight',type=float,default=.35); p.add_argument('--teacher-geometry-weight',type=float,default=.30)
    p.add_argument('--supervised-weight',type=float,default=.15); p.add_argument('--distill-stability-weight',type=float,default=.05)
    p.set_defaults(ann=False,ann_m=16,ann_ef_construction=80,ann_ef_search=256)
    return p


def sft_main():
    # Delegate all compatible inference/benchmark commands to the unchanged
    # V4.1 interface. Use selected dev weights by default for test benchmarks.
    if any(x in sys.argv for x in ('--benchmark','--encoder-speed-test','--speed-test','--compare','--baseline-only')):
        def argval(flag,default):
            for i,x in enumerate(sys.argv):
                if x==flag and i+1<len(sys.argv): return sys.argv[i+1]
                if x.startswith(flag+'='): return x.split('=',1)[1]
            return default
        out=argval('--output',SFT_DEFAULT_OUT)
        if not any(x=='--output' or x.startswith('--output=') for x in sys.argv): sys.argv+=['--output',out]
        sel=Path(out)/'best_selection.json'
        if '--benchmark' in sys.argv and not any(x=='--plane-weights' or x.startswith('--plane-weights=') for x in sys.argv):
            sys.argv+=['--plane-weights',*map(str,V43_PROFILE)]
        return main()
    p=sft_parser(); args=p.parse_args(); args._explicit={x[2:].split('=')[0].replace('-','_') for x in sys.argv[1:] if x.startswith('--')}
    if 'parent_best' in args._explicit: args._explicit.add('parent_latest')
    if 'no_quora_dev' in args._explicit: args._explicit.add('quora_dev')
    if args.self_test: return v45_self_test()
    if args.prepare_status:
        root=Path(args.data_dir); path=root/'supervised.sqlite'
        if not path.is_file(): p.error(f'No preparation database at {path.resolve()}')
        with contextlib.closing(sft_db(path,readonly=True)) as db:
            sft_preparation_status(db,root)
        ixpath=v43_judgment_path(root)
        if ixpath.is_file():
            with contextlib.closing(sft_db(ixpath,True)) as ix:
                say('V4.3 judgment index: '+json.dumps({'complete':sft_meta(ix,'complete',False),'cursors':dict(ix.execute('SELECT source,next_idx FROM cursor'))}))
        else: say('V4.3 judgment index not yet built.')
        return
    if min(args.supervised_records,args.prep_chunk,args.graded_scan_limit,args.hard_scan_limit,args.graded_query_cap,args.hard_query_cap,args.max_repeat_per_epoch,args.cpu_threads,args.search_threads,args.epochs,args.retrieval_batch,args.batch_size,args.microbatch,args.eval_every,args.save_every,args.log_every,args.eval_samples,args.candidates)<1 or not 0<=args.min_epochs<=args.epochs or min(args.max_steps,args.freeze_steps,args.patience,args.warmup)<0 or not 0<args.lr or not 0<args.embedding_lr_scale<=1 or any(not math.isfinite(x) or x<0 for x in (args.min_teacher_margin,args.min_delta,args.margin_weight,args.hard_margin,args.hard_margin_weight,args.lexical_anchor_weight,args.max_semantic_drop,args.max_domain_drop,args.max_general_drop,args.geometry_weight,args.paws_weight,args.paws_soft_weight)):
        p.error('Invalid supervised configuration')
    if not 0<=args.p2_gradient_scale<=1 or not 0<=args.ambiguity_threshold<=1 or not 0<=args.ambiguity_gap<=2 or not 0<args.temperature or not 0<args.order_temperature or not 0<=args.max_weighted_dev_drop or min(args.extra_queries,args.extra_positives,args.extra_negatives)<0 or min(args.judgment_chunk,args.quora_queries,args.quora_distractors,args.diagnostic_doc_block)<1:
        p.error('Invalid V4.3 objective or diagnostic configuration')
    if args.specialized_batch<1 or not 0<args.lexical_step_share<1 or not 0<args.context_step_share<1 or args.lexical_step_share+args.context_step_share>=1 or args.gradient_probe_every<0 or min(args.sweep_candidates)<10 or any(not math.isfinite(x) or x<0 for x in (args.parent_weight,args.candidate_weight,args.context_loss_weight,args.max_candidate_drop)) or not 0<args.candidate_temperature or not 0<args.parent_temperature:
        p.error('Invalid V4.4 update schedule, loss, or sweep configuration')
    if min(args.teacher_batch_size,args.retrieval_batch)<2 or args.teacher_holdout_rows<0 or args.teacher_cache_capacity<0 or any(not math.isfinite(x) or x<=0 for x in (args.teacher_temperature,args.teacher_student_temperature)):
        p.error('Invalid V4.5 teacher batch, holdout, cache or temperature settings')
    try: v45_loss_weights(args)
    except ValueError as exc: p.error(str(exc))
    if args.distill_status: return v45_distill_status(args)
    if args.candidate_sweep: return v44_candidate_sweep(args)
    if args.diagnose_retrieval: return v43_diagnostics(args)
    if args.prepare_supervised and args.resume:
        path=Path(args.data_dir)/'supervised.sqlite'
        if not path.is_file(): p.error(f'No existing preparation database at {path.resolve()}; refusing to start a fresh collection with --resume.')
        say('Preparation resume requested; existing committed progress is used automatically.')
    say('RESEARCH DATA: MS MARCO, RelBERT and selected Stack Exchange exports have independent restrictions. Review all licenses before commercial use.')
    return v43_prepare_judgments(args) if args.prepare_supervised else sft_train(args)


def sft_self_test():
    import tempfile
    from types import SimpleNamespace
    torch.set_num_threads(1)
    args=sft_parser().parse_args([]); args.prep_chunk=2
    with tempfile.TemporaryDirectory() as td:
        root=Path(td)
        with contextlib.closing(sft_db(root/'supervised.sqlite')) as db:
            sft_schema(db)
            with db:
                db.executemany('INSERT INTO refs VALUES (?,?,?)',[('q',1,'a specific query'),('p',2,'correct evidence'),('p',3,'wrong evidence'),('q',4,'second question'),('p',5,'unrelated wrong'),('p',6,'answer evidence')])
            raw=[dict(query_id='1',positive_id='2',negative_id='3',score=9.),dict(query_id='1',positive_id='2',negative_id='3',score=8.),dict(query_id='4',positive_id='6',negative_id='5',score=-1.),dict(query_id='4',positive_id='6',negative_id='5',score=7.)]
            sft_ingest(db,'graded','retrieval',3,'mock',lambda skip:iter(raw[skip:]),'margin',set(),set(),args)
            assert db.execute('SELECT COUNT(*) FROM rows').fetchone()[0]==2
            sft_ingest(db,'graded','retrieval',3,'mock',lambda skip:iter(raw[skip:]),'margin',set(),set(),args)
            rows=sft_read_rows(db,'graded',0,2); assert rows[0].margin==9. and rows[1].margin==7.
            x=[Pair('dog','wolf',(.5,.8,NAN,NAN,NAN)),Pair('dog','cat',(.5,.2,NAN,NAN,NAN))]
            sft_ingest(db,'words','lexical',2,'mock',lambda skip:iter(x[skip:]),'core',set(),{pair_key('dog','cat')},args)
            assert len(sft_read_rows(db,'words',0,1))==1
            manifest=sft_manifest(db,args); assert manifest['retained']==3
            assert sft_query_domain('how much interest is charged on a mortgage')=='finance'
            assert sft_query_domain('how does insulin affect blood glucose')=='medical'
            assert sft_query_domain('what is the molecular structure of water')=='science'
            assert sft_query_domain('where is the nearest grocery store')=='general'
            assert sft_apportion(4000000,SFT_DOMAIN_WEIGHTS)=={'finance':1200000,'science':1000000,'medical':600000,'general':800000,'context':300000,'lexical':100000}
            assert sum(sft_apportion(24,SFT_DOMAIN_WEIGHTS).values())==24
            assert sft_apportion(24,SFT_DOMAIN_WEIGHTS)['lexical']==1
            sample='This sample benchmark passage contains more than twelve words for overlap detection here.'
            block=set(); sft_fiqa_add(block,sample)
            assert sft_fiqa_overlaps(block,'Intro <p>'+sample+'</p> additional commentary')
            fake=[{'source':d,'task':'retrieval' if d not in ('context','lexical') else ('nli' if d=='context' else 'lexical'),'domain':d,'retained':17 if d=='finance' else 101} for d in SFT_DOMAIN_WEIGHTS]
            alloc=sft_exposure_plan(fake,1000,3)
            assert alloc['shortened_for_repeat_limit'] and alloc['epoch_exposures']==170 and alloc['domain_exposures']['finance']==51
            fm={'sources':fake,'exposure_plan':alloc}; args.retrieval_batch=13; args.batch_size=9
            for ep in range(3):
                plan=sft_epoch_plan(fm,args,ep); counts=Counter(); visits={d:Counter() for d in SFT_DOMAIN_WEIGHTS}
                for name,task,offset,n in plan:
                    counts[name]+=n; size=next(r['retained'] for r in fake if r['source']==name)
                    visits[name].update((offset+j)%size for j in range(n))
                assert dict(counts)==alloc['source_exposures'] and all(max(c.values(),default=0)<=3 for c in visits.values())
                assert len(plan)==len(sft_epoch_plan(fm,args,0))
            assert [r.a for r in sft_read_rows(db,'graded',1,2,2)]==['second question','a specific query']
            assert db.execute('PRAGMA quick_check').fetchall()==[('ok',)]
        with contextlib.closing(sft_db(root/'route.sqlite')) as db:
            sft_schema(db); args.graded_query_cap=2; args.hard_query_cap=1
            qs=['how do mortgage rates work','why is insulin used','what is quantum entanglement','where are local libraries']
            with db:
                db.executemany('INSERT INTO refs VALUES (?,?,?)',[('q',i+1,q) for i,q in enumerate(qs)])
                db.executemany('INSERT INTO refs VALUES (?,?,?)',[('p',i,'passage evidence '+str(i)) for i in range(1,101)])
            raw=[dict(query_id=i+1,positive_id=2*j+1,negative_id=2*j+2,score=7.) for i in range(4) for j in range(i*4,i*4+4)]
            caps={d:4 for d in SFT_GRADED_CAPS}
            def interrupted(skip):
                for j,r in enumerate(raw[skip:]):
                    if j==4: raise KeyboardInterrupt
                    yield r
            try: sft_ingest_routed(db,'graded',interrupted,caps,100,set(),set(),args)
            except KeyboardInterrupt: pass
            assert sft_meta(db,'route_seen_graded')==4
            sft_ingest_routed(db,'graded',lambda skip:iter(raw[skip:]),caps,100,set(),set(),args)
            assert db.execute('SELECT SUM(retained) FROM progress').fetchone()[0]==8
            assert db.execute('SELECT MAX(n) FROM route_queries').fetchone()[0]==2
            assert all(r[0]==1 for r in db.execute('SELECT COUNT(*) FROM route_queries GROUP BY source'))
            # Scientific claim evidence and preference label formats.
            paper={'title':'Research article','abstract':'Abstract text','qas':{'question':['What does the study find?'],'answers':[{'answer':[{'unanswerable':False,'evidence':['Evidence sentence.','FLOAT SELECTED figure']}]}]}}
            flat=list(sft_qasper_rows(paper)); assert flat[0]['context']=='Evidence sentence.'
            pref={'qid':1,'question':'<p>What are mortgage fees?</p>','metadata':['https://money.stackexchange.com/questions/1'],'answers':[{'text':'<p>Origination fee</p>','pm_score':5,'answer_id':2,'author':'A'},{'text':'<p>Unclear fee</p>','pm_score':0,'answer_id':3,'author':'B'}]}
            item=next(sft_extract([pref],'preference',db,args)); assert item[:5]==('What are mortgage fees?','Origination fee','Unclear fee',None,None)
            with db: assert sft_insert(db,'Finance-Preference-money','retrieval',0,item,set(),set())==1
            assert db.execute('SELECT COUNT(*) FROM attribution').fetchone()[0]==1
            papers=[{'title':t,'abstract':a} for t,a in [('Claim','study'),('Evidence','support'),('Different','other')]]
            cite=next(sft_extract([dict(zip(('query','pos','neg'),papers))],'citation',db,args))
            assert cite[0]=='Claim study' and sft_insert(db,'Science-Citations','retrieval',0,cite,{text_hash('Evidence')},set())==0
            cand=[dict(title='Evidence',abstract='support',score=3),dict(title='Different',abstract='other',score=0)]
            sci=next(sft_extract([{'query':'scientific question','candidates':cand}],'scisearch',db,args)); assert sci[3] is None and sci[5]['published_scores']==[3,0]
        # Verify copying a committed old ID lookup does not modify its DB.
        prior=root/'prior'; prior.mkdir(); oldpath=prior/'supervised.sqlite'
        with contextlib.closing(sft_db(oldpath)) as db:
            sft_schema(db)
            with db:
                sft_setmeta(db,'revisions',{SFT_MARCO:'mock-rev'}); db.execute('INSERT INTO refs VALUES (?,?,?)',('q',3,'mortgage question')); db.execute('INSERT INTO ref_progress VALUES (?,?,?)',('q',1,1))
        oldsha=sft_digest(oldpath); args.reuse_refs_from=str(oldpath); args.data_dir=str(root/'new')
        with contextlib.closing(sft_db(root/'copy.sqlite')) as db:
            sft_schema(db); sft_reuse_refs(db,args,'mock-rev'); assert sft_resolve(db,'q',[3])[3]=='mortgage question'
        assert sft_digest(oldpath)==oldsha
        args.query_len=32; args.passage_len=32; args.microbatch=1; args.ann=False
        cfg=ModelConfig(vocab_size=40,width=32,context_width=16,bottleneck=16,context_layers=0,pad_id=0,unk_id=1,architecture='hdc_native')
        model=MPHDC(cfg); parent=SFTParentLex(model)
        class Tok:
            def no_padding(self): pass
            def enable_truncation(self,max_length): self.length=max_length
            def token_to_id(self,x): return 0 if x=='[PAD]' else 1
            def encode_batch(self,texts,add_special_tokens=False): return [SimpleNamespace(ids=[2+ord(c)%38 for c in t[:self.length]]) for t in texts]
        tok=Tok(); loss,parts=sft_retrieval_step(model,tok,rows,torch.device('cpu'),args,parent)
        assert math.isfinite(loss) and parts['graded']>0 and model.head.weight.grad.abs().sum()>0
        assert model.emb.weight.grad is not None
        # All ordinary and weighted Hamming distances have unchanged format.
        ids=tokenize(tok,['dog','wolf','computer'],32,torch.device('cpu'))
        with torch.no_grad(): a=pack_bits(model(ids)); b=pack_bits(IntegerHDCEncoder(model)(ids))
        assert a.shape==(3,640) and np.array_equal(a,b)
        ix=TurboSearchIndex(a,args,'numpy_reference_lut',None)
        for w in SFT_PROFILES:
            ranked,d=ix.weighted(a[0],3,3,w); assert ranked[0]==0 and d[0]==0
        say('PASS: graded ID resolution, duplicate/negative-margin filtering, lexical exclusion, immutable ingestion, topical routing and interruption recovery, per-query caps, published evidence/preference extraction, prior ID lookup reuse, exact domain-balanced exposure/repeat bounds, gradient-cached supervised loss, integer encoder parity, weighted Hamming.')


# V4.3: two-plane specialization. The V4.2 prepared corpus is immutable.
V43_PROFILE=(1,2,0,0,0)
V43_MIX={'finance':.25,'science':.20,'medical':.15,'general':.25,'context':.10,'lexical':.05}
V43_INDEX_VERSION=1


def v43_priority(name):
    if name.startswith('MSMARCO-graded') or name in ('Science-Search','Science-QASPER','Finance-FinQA','Finance-TATQA'): return 4.
    if name.startswith('MSMARCO-hard') or name=='General-HotpotQA': return 2.5
    if 'Citations' in name: return .20
    if '-Stack-' in name: return .35
    if '-Preference-' in name or name=='Medical-MedMCQA': return .8
    return 1.5


def v43_plan(manifest,args):
    weights=SFT_DOMAIN_WEIGHTS if args.mixture=='original' else V43_MIX
    priority=sft_source_priority if args.source_priority=='original' else v43_priority
    groups={d:[r for r in manifest['sources'] if r['domain']==d and r['retained']>0] for d in weights}
    counts={d:sum(r['retained'] for r in rs) for d,rs in groups.items()}
    if any(not n for n in counts.values()): raise RuntimeError(f'Missing domain: {counts}')
    caps={d:n*args.max_repeat_per_epoch for d,n in counts.items()}
    requested=args.supervised_records
    size=min(requested,min(int(caps[d]/weights[d]) for d in weights))
    alloc=sft_apportion(size,weights,caps); per={}
    for d,rs in groups.items():
        per.update(sft_apportion(alloc[d],{r['source']:r['retained']*priority(r['source']) for r in rs},
                                 {r['source']:r['retained']*args.max_repeat_per_epoch for r in rs}))
    return dict(requested_exposures=requested,epoch_exposures=size,domain_weights=dict(weights),domain_unique=counts,
                domain_exposures=alloc,source_exposures=per,max_repeat_per_epoch=args.max_repeat_per_epoch,
                shortened_for_repeat_limit=size<requested,source_priority=args.source_priority)


def v43_reliable(name):
    return name.startswith(('MSMARCO-graded','MSMARCO-hard')) or name in ('Science-Search','General-HotpotQA')


def v43_judgment_path(root): return root/'v43_judgments.sqlite'


def v43_build_judgments(db,root,manifest,sha,args):
    """Local, resumable normalized query/document hashes; no copied corpus texts.
    Index every retrieval row, including weaker positives, for conservative
    false-negative exclusion. Only selected explicit judgments supply extras.
    """
    path=v43_judgment_path(root)
    with sft_lock(root/'v43_judgments.lock'),contextlib.closing(sft_db(path)) as ix:
        ix.executescript('''CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS cursor(source TEXT PRIMARY KEY,next_idx INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS judgments(q BLOB NOT NULL,source TEXT NOT NULL,idx INTEGER NOT NULL,
          p BLOB NOT NULL,n BLOB, reliable INTEGER NOT NULL,lower_relevant INTEGER NOT NULL,
          PRIMARY KEY(q,source,idx)) WITHOUT ROWID;''')
        spec={'version':V43_INDEX_VERSION,'manifest_sha256':sha}
        old=sft_meta(ix,'spec')
        if old is not None and old!=spec: raise RuntimeError(f'Judgment index belongs to another dataset/version: {path}. Move this derived file aside; do not delete supervised.sqlite.')
        with ix: sft_setmeta(ix,'spec',spec)
        if sft_meta(ix,'complete',False):
            if ix.execute('PRAGMA quick_check').fetchall()!=[('ok',)]: raise RuntimeError(f'Derived judgment database {path} is damaged. Preserve the supervised database; move only the derived index aside and rerun --prepare-judgments.')
            say('V4.3 judgment index already complete; no corpus rescan.'); return path
        for src in manifest['sources']:
            name,count=src['source'],int(src['retained'])
            if src['task']!='retrieval' or not count: continue
            res=ix.execute('SELECT next_idx FROM cursor WHERE source=?',(name,)).fetchone(); start=int(res[0]) if res else 0
            if start==count: continue
            say(f'Judgment index {name}: {start:,}/{count:,} already committed')
            while start<count:
                end=min(count,start+args.judgment_chunk)
                sql=('SELECT r.idx,r.a,r.p,r.n,x.metadata FROM rows r LEFT JOIN attribution x ON r.digest=x.digest WHERE r.source=? AND r.idx>=? AND r.idx<? ORDER BY r.idx' if name=='Science-Search' else 'SELECT idx,a,p,n,NULL FROM rows WHERE source=? AND idx>=? AND idx<? ORDER BY idx')
                rows=db.execute(sql,(name,start,end)).fetchall()
                if len(rows)!=end-start: raise RuntimeError(f'Incomplete prepared source {name}: {start}:{end}')
                data=[]
                for idx,a,p,n,attr in rows:
                    lower=False
                    if name=='Science-Search' and n:
                        if attr:
                            scores=json.loads(attr).get('published_scores',[])
                            lower=len(scores)!=2 or float(scores[1])>0
                        else:
                            # The low-ranked paper may itself be relevant. Treat
                            # unknown scientific labels conservatively.
                            lower=True
                    data.append((text_hash(a),name,idx,text_hash(p),text_hash(n) if n else None,int(v43_reliable(name)),int(lower)))
                with ix:
                    ix.executemany('INSERT OR IGNORE INTO judgments VALUES (?,?,?,?,?,?,?)',data)
                    ix.execute('INSERT OR REPLACE INTO cursor VALUES (?,?)',(name,end))
                start=end
                if start==count or start%(args.judgment_chunk*100)==0: say(f'  {name}: {start:,}/{count:,}')
        if ix.execute('PRAGMA quick_check').fetchall()!=[('ok',)]: raise RuntimeError('Derived judgment database failed SQLite integrity check.')
        expected=sum(r['retained'] for r in manifest['sources'] if r['task']=='retrieval')
        actual=ix.execute('SELECT COUNT(*) FROM judgments').fetchone()[0]
        if actual!=expected: raise RuntimeError(f'Judgment row count mismatch {actual}/{expected}')
        with ix: sft_setmeta(ix,'complete',True)
        say(f'V4.3 judgment index ready: {actual:,} retrieval records; original supervised database unchanged.')
    return path


def v43_prepare_judgments(args):
    root=Path(args.data_dir)
    if not (root/'manifest.json').is_file() or not (root/'supervised.sqlite').is_file(): raise RuntimeError('Completed V4.2 supervised data directory required. No downloads are performed by V4.3.')
    with sft_lock(root/'prepare.lock'),contextlib.closing(sft_db(root/'supervised.sqlite',True)) as db:
        manifest=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
        if not sft_meta(db,'complete',False) or manifest!=sft_meta(db,'manifest') or manifest.get('recipe')!=SFT_RECIPE: raise RuntimeError('Incomplete or incompatible V4.2 data.')
        return v43_build_judgments(db,root,manifest,sft_digest(root/'manifest.json'),args)


def v43_query_judgments(ix,keys):
    result={k:[] for k in keys}
    keys=list(result)
    for i in range(0,len(keys),500):
        chunk=keys[i:i+500]; marks=','.join('?' for _ in chunk)
        for q,src,idx,p,n,reliable,lower in ix.execute(f'SELECT q,source,idx,p,n,reliable,lower_relevant FROM judgments WHERE q IN ({marks}) ORDER BY q,source,idx',chunk):
            result[q].append((src,idx,p,n,bool(reliable),bool(lower)))
    return result


def v43_make_batch(rows,source,args,step):
    """Group identical normalized queries. All queries receive cross-source
    positive masking; bounded additional judgments enrich only queries with
    genuinely new positives/negatives. No unrelated negative generation."""
    qs=[]; keys=[]; qmap={}; base=[]
    for r in rows:
        k=text_hash(r.a)
        if k not in qmap: qmap[k]=len(qs); qs.append(r.a); keys.append(k)
        base.append((qmap[k],r))
    b=len(qs)
    known=v43_query_judgments(args._judgments,keys) if args.objective=='ordered' else {k:[] for k in keys}
    posknown={k:{r[2] for r in rr}|{r[3] for r in rr if r[5] and r[3] is not None} for k,rr in known.items()}
    basep={k:set() for k in keys}; basen={k:set() for k in keys}
    for i,r in base:
        k=keys[i]; ph=text_hash(r.p); posknown[k].add(ph); basep[k].add(ph)
        if r.n: basen[k].add(text_hash(r.n))
    docs=[]; dmap={}; pool=set(); edges=[]
    def add(text,global_pool=False):
        h=text_hash(text)
        if h not in dmap: dmap[h]=len(docs); docs.append(text)
        j=dmap[h]
        if global_pool: pool.add(j)
        return j
    for _,r in base: add(r.p,True)
    def add_edge(i,p,n,margin,src,lower=False):
        if not n: return False
        ph,nh=text_hash(p),text_hash(n)
        if ph==nh or nh==keys[i]: return False
        # A known relevant document is never a hard negative. A published
        # Science-Search preference between two relevant papers remains an
        # ordering edge, not a relevance/nonrelevance classification.
        if nh in posknown[keys[i]] and not lower: return False
        pj=add(p,True); nj=add(n,False)
        reliable=v43_reliable(src) and not lower
        if args.objective!='ordered': reliable=True
        weight=1. if v43_reliable(src) else (.25 if ('Citations' in src or '-Preference-' in src or '-Stack-' in src) else .65)
        edges.append((i,pj,nj,margin,weight,reliable)); return True
    for i,r in base:
        lower=any(x[2]==text_hash(r.p) and x[3]==text_hash(r.n) and x[5] for x in known[keys[i]]) if r.n else False
        add_edge(i,r.p,r.n,r.margin,source,lower)
    if args.objective=='ordered' and args.extra_queries and (args.extra_negatives or args.extra_positives):
        candidates=[]
        for i,k in enumerate(keys):
            if any((args.extra_positives and x[2] not in basep[k]) or (args.extra_negatives and x[4] and x[3] is not None and x[3] not in basen[k] and x[3] not in posknown[k]) for x in known[k]): candidates.append(i)
        rng=random.Random(args.seed+7919*step); rng.shuffle(candidates)
        for i in candidates[:args.extra_queries]:
            k=keys[i]; rr=known[k]; usedp=set(basep[k]); usedn=set(basen[k])
            ordered=sorted(rr,key=lambda x:(not x[4],x[0],x[1])); pcount=0; ncount=0
            for src,idx,ph,nh,rel,lower in ordered:
                wantp=ph not in usedp and pcount<args.extra_positives
                # A negative belongs to its original judged positive; never
                # invent an ordering against another positive. If that positive
                # is new it consumes the same additional-positive budget.
                wantn=rel and nh is not None and nh not in posknown[k] and nh not in usedn and ncount<args.extra_negatives and (ph in usedp or wantp)
                if not (wantp or wantn): continue
                rec=sft_read_rows(args._data_db,src,idx,1)[0]
                if text_hash(rec.a)!=k or text_hash(rec.p)!=ph: raise RuntimeError('Derived judgment index does not match prepared data.')
                if wantp: add(rec.p,True); usedp.add(ph); pcount+=1
                if wantn:
                    if text_hash(rec.n)!=nh: raise RuntimeError('Derived negative hash mismatch.')
                    if add_edge(i,rec.p,rec.n,rec.margin,src,lower): usedn.add(nh); ncount+=1
                if pcount>=args.extra_positives and ncount>=args.extra_negatives: break
    # Remove duplicate edges and contradictory reverse preferences for the
    # same query. Keep maximum confidence without summing repeated labels.
    grouped={}
    for e in edges:
        i,p,n,m,w,rel=e; key=(i,p,n)
        old=grouped.get(key)
        if old is None or (rel,w,m or 0.)>(old[5],old[4],old[3] or 0.): grouped[key]=e
    edges=[e for (i,p,n),e in grouped.items() if (i,n,p) not in grouped]
    positive=np.zeros((b,len(docs)),dtype=bool); allowed=np.zeros_like(positive); judged=np.zeros_like(positive)
    poolidx=list(pool)
    for i,k in enumerate(keys):
        allowed[i,poolidx]=True
        for h in posknown[k]:
            j=dmap.get(h)
            if j is not None: positive[i,j]=True; allowed[i,j]=True
    for i,p,n,m,w,rel in edges:
        if rel and not positive[i,n]: judged[i,n]=True; allowed[i,n]=True
    return qs,docs,positive,allowed,judged,edges


def v43_scaled_bits(logits,scale):
    b=binary_ste(logits[:,:2]); p2=b[:,1:2]
    return torch.cat((b[:,:1],p2.detach()+scale*(p2-p2.detach())),1)


def v43_scores(bits,b):
    q,d=bits[:b],bits[b:]
    one=q[:,0]@d[:,0].T/bits.shape[-1]; two=q[:,1]@d[:,1].T/bits.shape[-1]
    return one,(one+2*two)/3


def v43_multi_positive(scores,pos,neg,temp):
    """Each known positive must beat the available negatives; no fake ordering
    between different positives. Stable zero loss when no negatives exist."""
    s=scores/temp; lse=torch.logsumexp(s.masked_fill(~neg,-1e4),1,keepdim=True)
    err=F.softplus(lse-s)*pos
    return (err.sum(1)/pos.sum(1).clamp_min(1)).mean()


def v43_parent_anchor(logits,target):
    # Target is the frozen parent's exact quantization-aware P2 path. All
    # encoded query and document inputs are anchored, including extra negatives.
    return F.mse_loss(torch.tanh(logits[:,1]*2),torch.tanh(target*2))


def v43_bit_penalty(logits):
    b=binary_ste(logits[:,:2]); x=logits[:,:2]
    bal=b.mean(0).square().mean(); stab=F.relu(.30-x.abs()).square().mean()/.09
    c=b-b.mean(0,keepdim=True); norm=(c.square().mean(0)+1e-4).sqrt()
    corr=(c[:,0]*c[:,1]).mean(0)/(norm[0]*norm[1]); diversity=F.relu(corr.abs()-.45).square().mean()/.55**2
    return (bal+stab+diversity)/3


def v43_retrieval_objective(logits,target,pos,allowed,judged,edges,args):
    b=pos.shape[0]; device=logits.device
    pos=torch.as_tensor(pos,device=device); allowed=torch.as_tensor(allowed,device=device); judged=torch.as_tensor(judged,device=device)
    scale=0. if args.objective=='aligned' else args.p2_gradient_scale
    bits=v43_scaled_bits(logits,scale); one,weighted=v43_scores(bits,b)
    neg=allowed&~pos
    masked=logits.new_zeros(())
    if args.objective=='ordered':
        # Frozen parent P2 screens only *unjudged* negatives; never override
        # a reliable explicit negative or invent a positive. Similarity near
        # the known positive is ambiguous. This is heuristic, not a new teacher.
        with torch.no_grad():
            pb=torch.where(target>=0,1.,-1.); ps=pb[:b]@pb[b:].T/pb.shape[-1]
            best=ps.masked_fill(~pos,-2.).max(1,keepdim=True).values
            ambiguous=(ps>=torch.maximum(best-args.ambiguity_gap,ps.new_tensor(args.ambiguity_threshold)))&neg&~judged
            neg=neg&~ambiguous; masked=ambiguous.sum()/allowed.sum().clamp_min(1)
    contrast=(.25*v43_multi_positive(one,pos,neg,args.temperature)+.75*v43_multi_positive(weighted,pos,neg,args.temperature))/math.log1p(args.retrieval_batch)
    grade=logits.sum()*0.
    if edges:
        ix=torch.tensor([e[0] for e in edges],device=device); p=torch.tensor([e[1] for e in edges],device=device); n=torch.tensor([e[2] for e in edges],device=device)
        margin=logits.new_tensor([float('nan') if e[3] is None else e[3] for e in edges]); conf=logits.new_tensor([e[4] for e in edges])
        gap1=one[ix,p]-one[ix,n]; gap2=weighted[ix,p]-weighted[ix,n]
        if args.objective=='ordered':
            # Margin magnitude is confidence only, not a target distance.
            confidence=(1.+.25*torch.log1p(torch.nan_to_num(margin,nan=0.).clamp_min(0.))).clamp_max(2.)*conf
            err=(.25*F.softplus(-gap1/args.order_temperature)+.75*F.softplus(-gap2/args.order_temperature))/math.log(2.)
            # Per-query edge normalization prevents large judgment groups from
            # outweighing other queries. Weak edges remain downweighted.
            sums=logits.new_zeros(b).scatter_add_(0,ix,err*confidence)
            counts=logits.new_zeros(b).scatter_add_(0,ix,torch.ones_like(err))
            pair=(sums/counts.clamp_min(1)).sum()/(counts>0).sum().clamp_min(1)
            # Joint listwise (multi-positive) ordering over explicitly judged
            # reliable negatives. Relative pairs alone do not supply absolute
            # comparable scores across sources.
            has=judged.any(1)
            lst=(.25*v43_multi_positive(one[has],pos[has],judged[has],args.order_temperature)+.75*v43_multi_positive(weighted[has],pos[has],judged[has],args.order_temperature))/math.log1p(max(1,args.extra_negatives+1)) if bool(has.any()) else pair
            grade=.75*pair+.25*lst
        else:
            # Controlled pilot B/C: keep the previous bounded margin mapping,
            # but align it and all ranking gradients to P1/P2 only.
            t=.85*torch.tanh(torch.nan_to_num(margin,nan=0.)/8.)
            valid=torch.isfinite(margin)
            reg=F.smooth_l1_loss(gap2,t,reduction='none',beta=.15)
            err=torch.where(valid,reg,F.relu(args.hard_margin-gap2))
            grade=(err*conf).mean()/.15
    anchor=v43_parent_anchor(logits,target)/.25
    stability=v43_bit_penalty(logits)
    return contrast,grade,anchor,stability,masked


def v43_retrieval_step(model,tok,rows,device,args,parentlex,source,step):
    qs,docs,pos,allowed,judged,edges=v43_make_batch(rows,source,args,step)
    chunks=[]; outputs=[]; targets=[]
    for texts,length in ((qs,args.query_len),(docs,args.passage_len)):
        for start in range(0,len(texts),args.microbatch):
            ids=tokenize(tok,texts[start:start+args.microbatch],length,device); chunks.append(ids)
            with torch.no_grad(): outputs.append(model(ids)); targets.append(parentlex(ids))
    logits=torch.cat(outputs).detach().requires_grad_(True); target=torch.cat(targets)
    ranking,grade,anchor,stability,masked=v43_retrieval_objective(logits,target,pos,allowed,judged,edges,args)
    strength=.45 if 'Citations' in source else (.65 if ('-Preference-' in source or '-Stack-' in source) else (.8 if source=='Medical-MedMCQA' else 1.))
    # Fixed reference normalization above makes the weights interpretable;
    # contextual discrimination is supplied by dedicated supervised batches.
    loss=strength*(.50*ranking+.30*grade)+.10*anchor+.05*stability
    if not torch.isfinite(loss): raise FloatingPointError('Nonfinite V4.3 retrieval loss')
    grad=torch.autograd.grad(loss,logits)[0].detach(); offset=0
    for ids,old in zip(chunks,outputs):
        model(ids).backward(grad[offset:offset+len(old)]); offset+=len(old)
    return float(loss.detach()),dict(ranking=float(ranking.detach()),ordering=float(grade.detach()),parent_anchor=float(anchor.detach()),bit_stability=float(stability.detach()),ambiguous_masked=float(masked.detach()),judged_edges=float(len(edges)),encoded_texts=float(len(logits)),unique_queries=float(len(qs)))


def v43_specialized_step(model,tok,rows,device,args,parentlex,task):
    b=len(rows); pair=isinstance(rows[0],Pair)
    length=args.query_len if task=='lexical' else args.passage_len
    texts=[r.a for r in rows]+([r.b for r in rows] if pair else [r.p for r in rows]+[r.n for r in rows])
    ids=tokenize(tok,texts,length,device); logits=model(ids); target=parentlex(ids)
    scale=1. if task in ('lexical','sts') else (0. if args.objective=='aligned' else args.p2_gradient_scale)
    bits=v43_scaled_bits(logits,scale); sim=(bits[:b]*bits[b:2*b]).mean(-1); weighted=(sim[:,0]+2*sim[:,1])/3
    if task=='paws':
        label=logits.new_tensor([r.targets[3] for r in rows])>.15
        sign=label.float()*2-1
        # PAWS teaches order sensitivity on P1 and the deployed weighted score.
        err=.5*F.softplus(-sign*(sim[:,0]-.4)/.15)+.5*F.softplus(-sign*(weighted-.4)/.15)
        main=(err[label].mean() if bool(label.any()) else err.sum()*0)+(err[~label].mean() if bool((~label).any()) else err.sum()*0)
        main=main/(int(bool(label.any()))+int(bool((~label).any())))/math.log(2.)
    elif task=='nli':
        neg=(bits[:b]*bits[2*b:]).mean(-1); gap=sim-neg
        main=(.5*F.softplus(-gap[:,0]/.10)+.5*F.softplus(-(gap[:,0]+2*gap[:,1])/.30)).mean()/math.log(2.)
    else:
        labels=logits.new_tensor([r.targets for r in rows]); t=labels[:,:2].clone()
        if task=='sts': t=labels[:,3:4].expand(-1,2)
        ok=torch.isfinite(t); err=F.smooth_l1_loss(sim,torch.nan_to_num(t,nan=0.),reduction='none',beta=.20)
        main=(err*ok).sum()/ok.sum().clamp_min(1)/.20
    anchor=v43_parent_anchor(logits,target)/.25; stability=v43_bit_penalty(logits)
    # Dedicated supervised batches carry their own primary objective; 5% is
    # the approximate context share of the composite design, not a claim of
    # exact global gradient share under heterogeneous batch schedules.
    loss=.50*main+.10*anchor+.05*stability
    if not torch.isfinite(loss): raise FloatingPointError('Nonfinite V4.3 specialized loss')
    loss.backward()
    return float(loss.detach()),dict(task=float(main.detach()),parent_anchor=float(anchor.detach()),bit_stability=float(stability.detach()))


def v43_weighted_codes(packed):
    # Repeating P2 is mathematically exact for integer weights (1,2).
    return np.ascontiguousarray(np.concatenate((packed[:,:128],packed[:,128:256],packed[:,128:256]),axis=1))


def v43_dev_evaluate(model,tok,device,args):
    report={}; backend,faiss=search_backend(args); weighted=[]; unweighted=[]; ws=[]
    for name,split,ids,docs,qlist,rel in args._dev_sets:
        d=encode_packed_batched(model,tok,docs,device,args.passage_len,args.microbatch)
        q=encode_packed_batched(model,tok,[t for _,t in qlist],device,args.query_len,args.microbatch)
        coarse=NativeFlat(d[:,:128],backend,faiss); exhaustive=NativeFlat(v43_weighted_codes(d),backend,faiss)
        full=NativeFlat(d,backend,faiss); qweight=v43_weighted_codes(q)
        prog=[]; exacts=[]; rec=[]; fullnd=[]; p1nd=[]; equal=[]
        for j,((qid,_),query) in enumerate(zip(qlist,q)):
            cand,_=coarse.search(query[:128],min(len(d),max(10,args.candidates)))
            exact,_=exhaustive.search(qweight[j],10); ff,_=full.search(query,10)
            d1=packed_distance(query[:128],d[cand,:128],backend); d2=packed_distance(query[128:256],d[cand,128:256],backend)
            rank=cand[np.lexsort((cand,d1+2*d2))[:10]]; eq=cand[np.lexsort((cand,d1+d2))[:10]]
            metric=lambda r:rank_metrics(ids[r],rel[qid])['ndcg@10']
            prog.append(metric(rank)); exacts.append(metric(exact)); fullnd.append(metric(ff)); equal.append(metric(eq)); p1nd.append(metric(cand[:10])); rec.append(float(np.isin(exact,cand).mean()))
        val={'split':split,'documents':len(d),'queries':len(q),'ndcg@10':float(np.mean(prog)),
             'exhaustive_weighted_ndcg@10':float(np.mean(exacts)),'weighted_top10_candidate_recall':float(np.mean(rec)),
             'p1_ndcg@10':float(np.mean(p1nd)),'p12_equal_progressive_ndcg@10':float(np.mean(equal)),
             'full_ndcg@10':float(np.mean(fullnd)),'plane_weights':list(V43_PROFILE),'candidates':args.candidates}
        report['Development-'+name]=val; w=SFT_DEV_WEIGHTS[name]; ws.append(w); weighted.append(w*val['ndcg@10']); unweighted.append(w*val['full_ndcg@10'])
        say(f'Development-{name}: {json.dumps(val)}')
    return report,list(V43_PROFILE),sum(weighted)/sum(ws),sum(unweighted)/sum(ws)


@torch.inference_mode()
def v43_general_eval(model,tok,valid,device,args):
    """Deployment-score validation on held-out general retrieval and PAWS.
    NQ uses all held-out positives as a pooled corpus, not the Wikipedia corpus."""
    out={}; backend,faiss=search_backend(args)
    for src in valid:
        if src.name not in ('NaturalQuestions-holdout','MSMARCO-filtered-holdout','PAWS-validation','STSB-validation','WordSim353-validation','AllNLI-validation'): continue
        rows=src.rows
        if src.name not in ('NaturalQuestions-holdout','STSB-validation','WordSim353-validation') and len(rows)>args.eval_samples: rows=random.Random(args.seed).sample(rows,args.eval_samples)
        if src.name in ('STSB-validation','WordSim353-validation'):
            length=args.passage_len if src.name=='STSB-validation' else args.query_len
            a=encode_packed_batched(model,tok,[r.a for r in rows],device,length,args.microbatch); b=encode_packed_batched(model,tok,[r.b for r in rows],device,length,args.microbatch)
            dist=POPCOUNT[np.bitwise_xor(a[:,:256],b[:,:256])].reshape(len(rows),2,128).sum(2); scores=-(dist[:,0]+2*dist[:,1]).astype(np.float64)
            key='p12_sts_spearman' if src.name=='STSB-validation' else 'p12_word_spearman'; index=3 if src.name=='STSB-validation' else 1
            out[key]=spearman(scores,[r.targets[index] for r in rows]); continue
        if src.name=='AllNLI-validation':
            q=encode_packed_batched(model,tok,[r.a for r in rows],device,args.passage_len,args.microbatch); p=encode_packed_batched(model,tok,[r.p for r in rows],device,args.passage_len,args.microbatch); n=encode_packed_batched(model,tok,[r.n for r in rows],device,args.passage_len,args.microbatch)
            ap=POPCOUNT[np.bitwise_xor(q[:,:256],p[:,:256])].reshape(len(rows),2,128).sum(2); an=POPCOUNT[np.bitwise_xor(q[:,:256],n[:,:256])].reshape(len(rows),2,128).sum(2); ap=ap[:,0]+2*ap[:,1]; an=an[:,0]+2*an[:,1]
            out['p12_nli_triplet_win']=float(((ap<an)+.5*(ap==an)).mean()); continue
        if src.name=='PAWS-validation':
            a=encode_packed_batched(model,tok,[r.a for r in rows],device,args.passage_len,args.microbatch); b=encode_packed_batched(model,tok,[r.b for r in rows],device,args.passage_len,args.microbatch)
            dist=POPCOUNT[np.bitwise_xor(a[:,:256],b[:,:256])].reshape(len(rows),2,128).sum(2)
            sim=1.-2.*(dist[:,0]+2*dist[:,1])/3072.; labels=np.array([r.targets[3]>.15 for r in rows])
            out['p12_paws_auc']=float(roc_auc(sim,labels)); continue
        docs=list({normalized(r.p):r.p for r in rows}.values()); lookup={normalized(t):i for i,t in enumerate(docs)}
        q=encode_packed_batched(model,tok,[r.a for r in rows],device,args.query_len,args.microbatch); d=encode_packed_batched(model,tok,docs,device,args.passage_len,args.microbatch)
        dw=v43_weighted_codes(d); qw=v43_weighted_codes(q); ix=NativeFlat(dw,backend,faiss)
        positives={}
        for r in rows: positives.setdefault(normalized(r.a),set()).add(lookup[normalized(r.p)])
        if src.name=='NaturalQuestions-holdout':
            rr=[]; nd=[]; ids=np.arange(len(docs))
            for r,code in zip(rows,qw):
                rank,_=ix.search(code,10); m=rank_metrics(ids[rank],{str(i):1 for i in positives[normalized(r.a)]}); rr.append(m['mrr@10']); nd.append(m['ndcg@10'])
            out.update(nq_pooled_mrr10=float(np.mean(rr)),nq_pooled_ndcg10=float(np.mean(nd)),nq_pooled_documents=len(docs))
        else:
            n=encode_packed_batched(model,tok,[r.n for r in rows],device,args.passage_len,args.microbatch); nw=v43_weighted_codes(n); rr=[]; wins=[]
            for i,(r,code) in enumerate(zip(rows,qw)):
                good=positives[normalized(r.a)]; dist=packed_distance(code,dw,backend); best=min(dist[j] for j in good)
                bad=np.delete(dist,list(good)); own=normalized(r.n)
                if own not in lookup and own!=normalized(r.p): bad=np.r_[bad,packed_distance(code,nw[i:i+1],backend)]
                rr.append(1./(1+int((bad<best).sum())+.5*int((bad==best).sum())))
                if own not in {normalized(docs[j]) for j in good}:
                    dn=packed_distance(code,nw[i:i+1],backend)[0]; dp=dist[lookup[normalized(r.p)]]; wins.append(float(dp<dn)+.5*float(dp==dn))
            out.update(filtered_hard_mrr=float(np.mean(rr)),filtered_hard_win=float(np.mean(wins)) if wins else 0.)
    say('V4.3 deployment-score heldout: '+json.dumps(out)); return out


def v43_select(report,dev):
    gen=report['V43-general']
    vals={'dev_ndcg':dev,'filtered_hard_mrr':gen['filtered_hard_mrr'],'nq_pooled_mrr10':gen['nq_pooled_mrr10'],
          'paws_auc':gen['p12_paws_auc'],'sts_p2':report['STSB-validation']['p2_only_spearman'],
          'word_p2':report['WordSim353-validation']['p2_only_spearman'],
          'sts_weighted':gen['p12_sts_spearman'],'word_weighted':gen['p12_word_spearman']}
    # More general-purpose weight, same fixed profile throughout.
    if 'quora_dev_ndcg10' in gen: vals['quora_dev_ndcg10']=gen['quora_dev_ndcg10']
    general=.05*vals['nq_pooled_mrr10']+.05*vals.get('quora_dev_ndcg10',vals['nq_pooled_mrr10'])
    score=.60*dev+.15*vals['filtered_hard_mrr']+general+.05*vals['paws_auc']+.025*(vals['sts_p2']+vals['word_p2']+vals['sts_weighted']+vals['word_weighted'])
    if not all(math.isfinite(v) for v in vals.values()): raise RuntimeError('Nonfinite validation metric')
    return float(score),vals


@torch.inference_mode()
def v43_diagnose_set(model,tok,device,args,dataset):
    """Exact same documents, qrels and token budgets for all representations.
    Stream document blocks; retain per-query top-10 only, avoiding a huge
    [queries,documents,planes] array or changing encoder weights."""
    name,split,ids,docs,qlist,rel=dataset; backend,faiss=search_backend(args)
    qlog=encode_logits(model,tok,[t for _,t in qlist],device,args.query_len,args.microbatch).float(); qpack=pack_bits(qlog)
    modes=('continuous','soft','hard'); profiles={'p1':(1,0,0,0,0),'p12':V43_PROFILE,'p5_equal':(1,1,1,1,1)}
    # Cosine per plane; hard bipolar dot / cells is exactly Hamming ranking.
    def vec(x,mode):
        x=x.to(device)
        if mode=='soft': x=torch.tanh(x*2)
        elif mode=='hard': x=torch.where(x>=0,1.,-1.)
        return F.normalize(x,dim=-1,eps=1e-8)
    Q={m:vec(qlog,m) for m in modes}; nq=len(qlist); k=min(10,len(docs)); best={}
    for m in modes:
        for prof in profiles: best[m,prof]=(np.full((nq,k),-np.inf,dtype=np.float32),np.full((nq,k),-1,dtype=np.int64))
    dpack=[]
    for start in range(0,len(docs),args.diagnostic_doc_block):
        raw=encode_logits(model,tok,docs[start:start+args.diagnostic_doc_block],device,args.passage_len,args.microbatch).float(); dpack.append(pack_bits(raw))
        for mode in modes:
            D=vec(raw,mode)
            for qs in range(0,nq,64):
                qe=min(nq,qs+64); sim=torch.bmm(Q[mode][qs:qe].transpose(0,1),D.transpose(0,1).transpose(1,2))
                for prof,w in profiles.items():
                    # Hard similarities rounded to the integer correlation
                    # grid so floating normalization cannot break distance ties.
                    s=sum(sim[i]*int(weight) for i,weight in enumerate(w) if weight)/sum(w)
                    if mode=='hard': s=(s*model.cfg.cells*sum(w)).round()/(model.cfg.cells*sum(w))
                    scores=s.cpu().numpy(); prevs,previ=best[mode,prof]
                    for j,ss in enumerate(scores):
                        i=qs+j; loc=topk_distance(-ss,k); ns=np.r_[prevs[i],ss[loc]]; ni=np.r_[previ[i],start+loc]
                        order=np.lexsort((ni,-ns))[:k]; prevs[i]=ns[order]; previ[i]=ni[order]
        say(f'Diagnostic {name}: encoded {min(len(docs),start+len(raw)):,}/{len(docs):,} documents')
    packed=np.concatenate(dpack); coarse=NativeFlat(packed[:,:128],backend,faiss); prog=[]; recover=[]
    for i,((qid,_),code) in enumerate(zip(qlist,qpack)):
        cand,_=coarse.search(code[:128],min(len(docs),max(k,args.candidates)))
        d=packed_distance(code[:128],packed[cand,:128],backend)+2*packed_distance(code[128:256],packed[cand,128:256],backend)
        rank=cand[np.lexsort((cand,d))[:k]]; prog.append(rank_metrics(ids[rank],rel[qid])['ndcg@10']); recover.append(float(np.isin(best['hard','p12'][1][i],cand).mean()))
    result={f'{m}_{prof}_exhaustive_ndcg@10':float(np.mean([rank_metrics(ids[best[m,prof][1][i]],rel[qid])['ndcg@10'] for i,(qid,_) in enumerate(qlist)])) for m in modes for prof in profiles}
    result.update(hard_p12_progressive_ndcg10=float(np.mean(prog)),weighted_top10_candidate_recall=float(np.mean(recover)),documents=len(docs),queries=nq,split=split,metric='per-plane cosine; hard is exact weighted Hamming up to ties')
    return result


def v43_diagnostics(args):
    torch.set_num_threads(args.cpu_threads); device=device_for(args.device)
    if args.diagnostic_checkpoint=='parent':
        model,tok,meta=sft_parent(args); args.query_len=meta['query_len']; args.passage_len=meta['passage_len']; step=meta['parent_step']
    else:
        model,tok,state=load_encoder(args.output,device,args.diagnostic_checkpoint=='latest'); args.query_len=state['query_len']; args.passage_len=state['passage_len']; step=state.get('step')
    model.to(device).eval(); args.ann=False
    sets=load_development(Path(args.cache),args); report={'checkpoint':args.diagnostic_checkpoint,'step':step,'datasets':{}}
    for ds in sets:
        val=v43_diagnose_set(model,tok,device,args,ds); report['datasets'][ds[0]]=val; say(json.dumps({ds[0]:val},indent=2))
    path=Path(args.output); path.mkdir(parents=True,exist_ok=True); write_json(path/f'diagnostics_{args.diagnostic_checkpoint}.json',report)
    return report


def v43_quora_dev(cache,args):
    # Fixed held-out validation subcorpus: all judged positives for a seeded
    # sample of queries plus seeded background documents. Not BEIR full-corpus.
    qrels=load_public('BeIR/quora-qrels',None,'validation',cache)
    rel={}
    for r in qrels:
        if int(r['score'])>0: rel.setdefault(str(r['query-id']),{})[str(r['corpus-id'])]=int(r['score'])
    queries=load_public('BeIR/quora','queries','queries',cache)
    available=sorted([(str(r['_id']),r['text']) for r in queries if str(r['_id']) in rel])
    rng=random.Random(args.seed+43001); qlist=rng.sample(available,min(len(available),args.quora_queries)); qlist.sort()
    if not qlist: raise RuntimeError('Empty Quora validation sample.')
    rel={qid:dict((did,s) for did,s in rel[qid].items() if did!=qid) for qid,_ in qlist}
    qlist=[(qid,t) for qid,t in qlist if rel[qid]]
    needed=set().union(*(set(rel[qid]) for qid,_ in qlist)); corpus=load_public('BeIR/quora','corpus','corpus',cache)
    picked={}; distractors=[]; seen=0
    for r in corpus:
        did=str(r['_id']); text=((r.get('title') or '')+' '+r['text']).strip()
        if did in needed: picked[did]=text; continue
        seen+=1
        if len(distractors)<args.quora_distractors: distractors.append((did,text))
        else:
            j=rng.randrange(seen)
            if j<len(distractors): distractors[j]=(did,text)
    if set(picked)!=needed: raise RuntimeError('Quora validation corpus lacks judged documents.')
    picked.update(distractors); ids=np.array(sorted(picked),dtype=object); docs=[picked[did] for did in ids]
    say(f'Quora validation fixed subcorpus: {len(qlist):,} queries, {len(docs):,} documents, all known positives retained; not full BEIR.')
    return ('quora','validation-subcorpus',ids,docs,qlist,rel)


@torch.inference_mode()
def v43_quora_eval(model,tok,device,args):
    name,split,ids,docs,qlist,rel=args._quora_set; backend,faiss=search_backend(args)
    d=encode_packed_batched(model,tok,docs,device,args.passage_len,args.microbatch); q=encode_packed_batched(model,tok,[t for _,t in qlist],device,args.query_len,args.microbatch)
    first=NativeFlat(d[:,:128],backend,faiss); exact=NativeFlat(v43_weighted_codes(d),backend,faiss); qw=v43_weighted_codes(q)
    prog=[]; exhaustive=[]; recover=[]
    for i,((qid,_),code) in enumerate(zip(qlist,q)):
        cand,_=first.search(code[:128],min(len(d),max(11,args.candidates+1))); cand=cand[ids[cand]!=qid][:args.candidates]
        rank,_=exact.search(qw[i],min(len(d),11)); rank=rank[ids[rank]!=qid][:10]
        dist=packed_distance(code[:128],d[cand,:128],backend)+2*packed_distance(code[128:256],d[cand,128:256],backend)
        rr=cand[np.lexsort((cand,dist))[:10]]; prog.append(rank_metrics(ids[rr],rel[qid])['ndcg@10']); exhaustive.append(rank_metrics(ids[rank],rel[qid])['ndcg@10']); recover.append(float(np.isin(rank,cand).mean()))
    return {'quora_dev_ndcg10':float(np.mean(prog)),'quora_exhaustive_ndcg10':float(np.mean(exhaustive)),'quora_weighted_candidate_recall':float(np.mean(recover)),'quora_dev_documents':len(d),'quora_dev_queries':len(q)}


def v43_self_test():
    import tempfile
    from types import SimpleNamespace
    torch.set_num_threads(1); torch.manual_seed(17)
    args=sft_parser().parse_args([]); args.judgment_chunk=2; args.retrieval_batch=4; args.microbatch=2; args.query_len=32; args.passage_len=32
    cfg=ModelConfig(vocab_size=40,width=32,context_width=16,bottleneck=16,context_layers=0,pad_id=0,unk_id=1,architecture='hdc_native')
    model=MPHDC(cfg); parent=SFTParentLex(model); device=torch.device('cpu')
    class Tok:
        def no_padding(self): pass
        def enable_truncation(self,max_length): self.length=max_length
        def token_to_id(self,x): return 0 if x=='[PAD]' else 1
        def encode_batch(self,texts,add_special_tokens=False): return [SimpleNamespace(ids=[2+ord(c)%38 for c in t[:self.length]]) for t in texts]
    tok=Tok()
    with tempfile.TemporaryDirectory() as td:
        root=Path(td); path=root/'supervised.sqlite'
        with contextlib.closing(sft_db(path)) as db:
            sft_schema(db)
            # p2 is an additional known positive, not a valid negative. The
            # exact same query occurs in multiple sources.
            data={'MSMARCO-graded-finance':[('query alpha','relevant a','bad a',9.,None),('query alpha','relevant b','bad b',5.,None),('query beta','other answer','bad other',7.,None)],
                  'Finance-FinQA':[('query alpha','also correct','',None,None)],
                  'MSMARCO-hard-finance':[('query alpha','relevant a','also correct',None,None),('query alpha','relevant a','bad c',None,None)]}
            sources=[]
            with db:
                for name,rr in data.items():
                    sources.append(dict(source=name,task='retrieval',retained=len(rr),domain='finance'))
                    for i,r in enumerate(rr): assert sft_insert(db,name,'retrieval',i,r,set(),set())==1
            manifest={'sources':sources}; before=sft_digest(path)
            # Simulate a previously interrupted partial cursor, then resume.
            ip=v43_judgment_path(root)
            with contextlib.closing(sft_db(ip)) as j:
                j.executescript('CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL); CREATE TABLE cursor(source TEXT PRIMARY KEY,next_idx INTEGER NOT NULL); CREATE TABLE judgments(q BLOB NOT NULL,source TEXT NOT NULL,idx INTEGER NOT NULL,p BLOB NOT NULL,n BLOB,reliable INTEGER NOT NULL,lower_relevant INTEGER NOT NULL,PRIMARY KEY(q,source,idx)) WITHOUT ROWID;')
                with j:
                    sft_setmeta(j,'spec',{'version':V43_INDEX_VERSION,'manifest_sha256':'mock'}); j.execute('INSERT INTO judgments VALUES (?,?,?,?,?,?,?)',(text_hash('query alpha'),'MSMARCO-graded-finance',0,text_hash('relevant a'),text_hash('bad a'),1,0)); j.execute('INSERT INTO cursor VALUES (?,?)',('MSMARCO-graded-finance',1))
            v43_build_judgments(db,root,manifest,'mock',args); v43_build_judgments(db,root,manifest,'mock',args)
            assert sft_digest(path)==before
            with contextlib.closing(sft_db(ip,True)) as j:
                args._judgments=j; args._data_db=db
                rows=sft_read_rows(db,'MSMARCO-hard-finance',0,2)
                qs,docs,pos,allowed,judged,edges=v43_make_batch(rows,'MSMARCO-hard-finance',args,1)
                assert len(qs)==1 and 'also correct' in docs and pos[:,docs.index('also correct')].all()
                assert not judged[:,docs.index('also correct')].any()
                assert all(docs[e[2]]!='also correct' for e in edges)
                assert any(docs[e[2]]=='bad a' for e in edges) and any(docs[e[2]]=='bad b' for e in edges)
                loss,detail=v43_retrieval_step(model,tok,rows,device,args,parent,'MSMARCO-hard-finance',1)
                assert math.isfinite(loss) and detail['judged_edges']>=2 and model.lex_head.weight.grad.abs().sum()>0
                assert model.head.weight.grad[:1024].abs().sum()>0 and model.head.weight.grad[1024:].abs().sum()==0
                # Retrieval-only P2 scale is exact, not a changed forward value.
                x=torch.randn(3,5,32,requires_grad=True); g=[]
                for scale in (0.,.2,1.):
                    b=v43_scaled_bits(x,scale); g.append(torch.autograd.grad(b.sum(),x)[0]); assert torch.equal(b,binary_ste(x[:,:2]))
                assert g[0][:,1].abs().sum()==0 and torch.allclose(g[1][:,1],g[2][:,1]*.2) and torch.equal(g[0][:,0],g[2][:,0])
                assert g[2][:,2:].abs().sum()==0
                for task,rr in [('lexical',[Pair('dog','wolf',(.4,.8,NAN,NAN,NAN))]),('sts',[Pair('a sentence','another sentence',(NAN,.8,NAN,.8,NAN))]),('paws',[Pair('dog bites man','man bites dog',(NAN,NAN,NAN,-.5,NAN))]),('nli',[ScoredTriplet('dog runs','dog moves','dog sleeps')])]:
                    model.zero_grad(set_to_none=True); l,_=v43_specialized_step(model,tok,rr,device,args,parent,task)
                    assert math.isfinite(l) and model.head.weight.grad[1024:].abs().sum()==0
        # Exact score and integer encoder parity.
        ids=tokenize(tok,['dog','wolf','computer'],32,device)
        with torch.no_grad(): a=pack_bits(model(ids)); b=pack_bits(IntegerHDCEncoder(model)(ids))
        assert a.shape==(3,640) and np.array_equal(a,b)
        w=v43_weighted_codes(a); dd=packed_distance(w[0],w,'numpy_reference_lut')
        assert np.array_equal(dd,packed_distance(a[0,:128],a[:,:128],'numpy_reference_lut')+2*packed_distance(a[0,128:256],a[:,128:256],'numpy_reference_lut'))
        # Miniature exact-vs-progressive and continuous/soft/hard diagnostic.
        args.backend='reference'; args.ann=False; args.candidates=3; args.diagnostic_doc_block=2
        ds=('scifact','train',np.array(['1','2','3'],dtype=object),['dog','wolf','computer'],[('q','dog')],{'q':{'1':1}})
        args._dev_sets=[ds]; r,prof,nd,_=v43_dev_evaluate(model,tok,device,args); diag=v43_diagnose_set(model,tok,device,args,ds)
        assert prof==list(V43_PROFILE) and r['Development-scifact']['weighted_top10_candidate_recall']==1.
        assert abs(diag['hard_p12_exhaustive_ndcg@10']-r['Development-scifact']['exhaustive_weighted_ndcg@10'])<1e-8
        fake={'sources':[dict(source=d,task='retrieval',retained=100,domain=d) for d in V43_MIX]}; args.supervised_records=1000; args.max_repeat_per_epoch=3
        plan=v43_plan(fake,args); assert plan['epoch_exposures']==1000 and plan['domain_exposures']=={k:int(1000*v) for k,v in V43_MIX.items()}
        say('PASS V4.3: resumable immutable judgment index, cross-source positive exclusion, multi-positive/multi-negative batches, controlled P2 gradient, P3-P5 zero direct gradient, specialized two-plane objectives, exact weighted search, diagnostic parity, integer encoder parity, balanced exposure.')



# V4.4 keeps the V4.3 judgment schema and all native inference functions.
# The new schedule allocates optimizer updates, not merely record exposures.
class V44Parent(nn.Module):
    def __init__(self,model):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            self.encoder=MPHDC(model.cfg)
        self.encoder.load_state_dict(model.state_dict(),strict=True)
        self.encoder.requires_grad_(False).eval()
    @torch.no_grad()
    def forward(self,ids):
        return self.encoder(ids)[:,:2]


def v44_plan(manifest,args):
    base=SFT_DOMAIN_WEIGHTS if args.mixture=='original' else V43_MIX
    retrieval=1.-args.lexical_step_share-args.context_step_share
    den=sum(base[d] for d in ('finance','science','medical','general'))
    weights={d:retrieval*base[d]/den for d in ('finance','science','medical','general')}
    weights.update(context=args.context_step_share,lexical=args.lexical_step_share)
    groups={d:[r for r in manifest['sources'] if r['domain']==d and r['retained']>0] for d in weights}
    counts={d:sum(int(r['retained']) for r in rs) for d,rs in groups.items()}
    if any(not counts[d] for d in weights if weights[d]>0): raise RuntimeError(f'Missing domain: {counts}')
    batches={r['source']:min(int(r['retained']),args.retrieval_batch if r['task']=='retrieval' else args.specialized_batch) for rs in groups.values() for r in rs}
    caps={r['source']:int(r['retained'])*args.max_repeat_per_epoch//batches[r['source']] for rs in groups.values() for r in rs}
    dcaps={d:sum(caps[r['source']] for r in rs) for d,rs in groups.items()}
    nominal=weights['context']*args.specialized_batch+weights['lexical']*args.specialized_batch+retrieval*args.retrieval_batch
    requested=args.supervised_records
    steps=min(int(requested/nominal),min(int(dcaps[d]/w) for d,w in weights.items() if w>0))
    if steps<1: raise RuntimeError('No feasible optimizer-aware epoch under repeat cap and exposure budget.')
    priority=sft_source_priority if args.source_priority=='original' else v43_priority
    # Allocate full updates only; no extra optimizer step for a short tail.
    # All source cycles advance by their actual exposures each epoch.
    while steps:
        ds=sft_apportion(steps,weights,dcaps); ss={}
        for d,rs in groups.items():
            if not rs: continue
            sw={r['source']:int(r['retained'])*priority(r['source'])*(2. if r['source']=='STSB' and args.source_priority=='quality' else 1.) for r in rs}
            ss.update(sft_apportion(ds[d],sw,{k:caps[k] for k in sw}))
        per={k:n*batches[k] for k,n in ss.items()}; size=sum(per.values())
        if size<=requested: break
        steps-=1
    if not steps: raise RuntimeError('Empty optimizer-aware plan')
    de={d:sum(per.get(r['source'],0) for r in rs) for d,rs in groups.items()}
    task_steps={'retrieval':sum(ds[d] for d in ('finance','science','medical','general')),'lexical':ds['lexical'],'context':ds['context']}
    return dict(requested_exposures=requested,epoch_exposures=size,domain_weights=weights,domain_unique=counts,
                domain_exposures=de,source_exposures=per,source_steps=ss,source_batch_sizes=batches,domain_steps=ds,
                optimizer_group_steps=task_steps,optimizer_step_shares={k:n/steps for k,n in task_steps.items()},
                max_repeat_per_epoch=args.max_repeat_per_epoch,shortened_for_repeat_limit=steps<int(requested/nominal),source_priority=args.source_priority)


def v44_epoch_plan(manifest,args,epoch):
    ep=manifest['exposure_plan']; plan=[]
    for s in manifest['sources']:
        name=s['source']; count=int(s['retained']); steps=ep['source_steps'].get(name,0)
        if not steps: continue
        batch=ep['source_batch_sizes'][name]; target=steps*batch
        offset=(epoch*target)%count
        for k in range(steps): plan.append((name,s['task'],(offset+k*batch)%count,batch))
    random.Random(args.seed+100003*epoch).shuffle(plan)
    return plan


def v44_kl(student,teacher,mask,temp):
    # A detached teacher distribution; exact zero for identical scores, up to
    # rounding. Masked entries have zero mass, not undefined -inf * 0.
    with torch.no_grad():
        t=F.log_softmax((teacher.detach()/temp).masked_fill(~mask,-1e4),dim=1)
        p=t.exp()
    s=F.log_softmax((student/temp).masked_fill(~mask,-1e4),dim=1)
    return (p*(t-s)).sum(1).mean()


def v44_probe(components,logits,args):
    if not getattr(args,'_probe_grad',False): return {}
    result={}
    for k,v in components.items():
        g=torch.autograd.grad(v,logits,retain_graph=True,allow_unused=True)[0] if v.requires_grad else None
        result['logit_grad_'+k]=float(g.detach().norm()) if g is not None else 0.
    return result


def v44_retrieval_terms(logits,target,pos,allowed,judged,edges,args):
    # Existing relative-ordering and screening logic remains unchanged.
    ranking,grade,_,stability,masked=v43_retrieval_objective(logits,target[:,1],pos,allowed,judged,edges,args)
    b=pos.shape[0]; mask=torch.as_tensor(allowed,device=logits.device,dtype=torch.bool)
    one,weighted=v43_scores(v43_scaled_bits(logits,0. if args.objective=='aligned' else args.p2_gradient_scale),b)
    with torch.no_grad(): parent_one,_=v43_scores(binary_ste(target),b)
    # P1 follows the combined *hard* ranking over the actual eligible pool.
    # No direct candidate-alignment gradient is sent to P2.
    align=v44_kl(one,weighted,mask,args.candidate_temperature)
    p1_anchor=v44_kl(one,parent_one,mask,args.parent_temperature)
    p2_anchor=v43_parent_anchor(logits,target[:,1])/.25
    anchor=.60*p1_anchor+.40*p2_anchor
    return ranking,grade,anchor,stability,masked,align,p1_anchor,p2_anchor


def v44_retrieval_step(model,tok,rows,device,args,parentlex,source,step):
    qs,docs,pos,allowed,judged,edges=v43_make_batch(rows,source,args,step)
    chunks=[]; outputs=[]; targets=[]
    for texts,length in ((qs,args.query_len),(docs,args.passage_len)):
        for start in range(0,len(texts),args.microbatch):
            ids=tokenize(tok,texts[start:start+args.microbatch],length,device); chunks.append(ids)
            with torch.no_grad(): outputs.append(model(ids)); targets.append(parentlex(ids))
    logits=torch.cat(outputs).detach().requires_grad_(True); target=torch.cat(targets)
    ranking,grade,anchor,stability,masked,align,a1,a2=v44_retrieval_terms(logits,target,pos,allowed,judged,edges,args)
    strength=.45 if 'Citations' in source else (.65 if ('-Preference-' in source or '-Stack-' in source) else (.8 if source=='Medical-MedMCQA' else 1.))
    terms=dict(ranking=strength*.40*ranking,ordering=strength*.25*grade,parent=args.parent_weight*anchor,
               candidate=args.candidate_weight*align,stability=.05*stability)
    loss=sum(terms.values())
    if not torch.isfinite(loss): raise FloatingPointError('Nonfinite V4.4 retrieval loss')
    probe=v44_probe(terms,logits,args)
    grad=torch.autograd.grad(loss,logits)[0].detach(); offset=0
    for ids,old in zip(chunks,outputs):
        model(ids).backward(grad[offset:offset+len(old)]); offset+=len(old)
    return float(loss.detach()),dict(ranking=float(ranking.detach()),ordering=float(grade.detach()),parent_anchor=float(anchor.detach()),
        p1_parent=float(a1.detach()),p2_parent=float(a2.detach()),candidate_alignment=float(align.detach()),bit_stability=float(stability.detach()),
        ambiguous_masked=float(masked.detach()),judged_edges=float(len(edges)),encoded_texts=float(len(logits)),unique_queries=float(len(qs)),**probe)


def v44_specialized_micro(model,tok,rows,device,args,parentlex,task,weight,task_only=False):
    b=len(rows); pair=isinstance(rows[0],Pair)
    length=args.query_len if task=='lexical' else args.passage_len
    texts=[r.a for r in rows]+([r.b for r in rows] if pair else [r.p for r in rows]+[r.n for r in rows])
    ids=tokenize(tok,texts,length,device); logits=model(ids); target=parentlex(ids)
    scale=1. if task in ('lexical','sts') else (0. if args.objective=='aligned' else args.p2_gradient_scale)
    bits=v43_scaled_bits(logits,scale); sim=(bits[:b]*bits[b:2*b]).mean(-1); weighted=(sim[:,0]+2*sim[:,1])/3
    if task=='paws':
        label=logits.new_tensor([r.targets[3] for r in rows])>.15; sign=label.float()*2-1
        err=.5*F.softplus(-sign*(sim[:,0]-.4)/.15)+.5*F.softplus(-sign*(weighted-.4)/.15)
        main=((err[label].mean() if bool(label.any()) else err.sum()*0)+(err[~label].mean() if bool((~label).any()) else err.sum()*0))/(int(bool(label.any()))+int(bool((~label).any())))/math.log(2.)
    elif task=='nli':
        neg=(bits[:b]*bits[2*b:]).mean(-1); gap=sim-neg
        main=(.5*F.softplus(-gap[:,0]/.10)+.5*F.softplus(-(gap[:,0]+2*gap[:,1])/.30)).mean()/math.log(2.)
    else:
        labels=logits.new_tensor([r.targets for r in rows]); t=labels[:,:2].clone()
        if task=='sts': t=labels[:,3:4].expand(-1,2)
        ok=torch.isfinite(t); err=F.smooth_l1_loss(sim,torch.nan_to_num(t,nan=0.),reduction='none',beta=.20)
        main=(err*ok).sum()/ok.sum().clamp_min(1)/.20
    with torch.no_grad(): pb=binary_ste(target); par=(pb[:b]*pb[b:2*b]).mean(-1)[:,0]
    # Preserve P1 pair similarities (and negative relationships in triplets),
    # not its individual bit identities. P2 remains activation-anchored.
    a1=F.mse_loss(sim[:,0],par)/.25
    if not pair:
        pn=(pb[:b]*pb[2*b:]).mean(-1)[:,0]; a1=.5*(a1+F.mse_loss(neg[:,0],pn)/.25)
    a2=v43_parent_anchor(logits,target[:,1])/.25; anchor=.60*a1+.40*a2; stability=v43_bit_penalty(logits)
    terms=dict(task=(args.context_loss_weight if task in ('paws','nli') else .50)*main,parent=args.parent_weight*anchor,stability=.05*stability)
    if task_only: terms={'task':terms['task']}
    loss=sum(terms.values())
    if not torch.isfinite(loss): raise FloatingPointError('Nonfinite V4.4 specialized loss')
    probe=v44_probe({k:weight*v for k,v in terms.items()},logits,args)
    (weight*loss).backward()
    return float(loss.detach()),dict(task=float(main.detach()),parent_anchor=float(anchor.detach()),p1_parent=float(a1.detach()),p2_parent=float(a2.detach()),bit_stability=float(stability.detach()),**probe)


def v44_specialized_step(model,tok,rows,device,args,parentlex,task):
    # One AdamW update for the full specialized batch. Normalize each
    # microbatch by its fraction of base records; no per-microbatch step.
    loss=0.; detail={}; micros=0
    for start in range(0,len(rows),args.batch_size):
        rr=rows[start:start+args.batch_size]; w=len(rr)/len(rows); l,d=v44_specialized_micro(model,tok,rr,device,args,parentlex,task,w)
        loss+=w*l; micros+=1
        for k,v in d.items(): detail[k]=detail.get(k,0.)+(v if k.startswith('logit_grad_') else w*v)
    detail['specialized_microbatches']=micros
    return loss,detail


def v44_select(report,dev):
    _,vals=v43_select(report,dev); gen=report['V43-general']
    vals['nli_win']=gen.get('p12_nli_triplet_win',gen['p12_paws_auc']); vals['filtered_hard_win']=gen['filtered_hard_win']
    score=.25*vals['sts_weighted']+.15*vals['word_weighted']+.20*vals['nq_pooled_mrr10']+.15*vals.get('quora_dev_ndcg10',vals['nq_pooled_mrr10'])+.10*(vals['filtered_hard_mrr']+vals['filtered_hard_win'])/2+.10*dev+.05*(vals['paws_auc']+vals['nli_win'])/2
    if not all(math.isfinite(v) for v in vals.values()): raise RuntimeError('Nonfinite validation metric')
    return float(score),vals


@torch.inference_mode()
def v44_sweep_set(model,tok,device,args,ds):
    name,split,ids,docs,qlist,rel=ds; backend,faiss=search_backend(args)
    d=encode_packed_batched(model,tok,docs,device,args.passage_len,args.microbatch); q=encode_packed_batched(model,tok,[t for _,t in qlist],device,args.query_len,args.microbatch)
    first=NativeFlat(d[:,:128],backend,faiss); second=NativeFlat(d[:,128:256],backend,faiss); exact=NativeFlat(v43_weighted_codes(d),backend,faiss); qw=v43_weighted_codes(q)
    sizes=sorted(set(args.sweep_candidates)); stats={f'{mode}_{n}':[] for n in sizes for mode in ('p1','union')}; stats['exhaustive']=[]
    def rank(qcode,cand):
        d1=packed_distance(qcode[:128],d[cand,:128],backend); d2=packed_distance(qcode[128:256],d[cand,128:256],backend)
        return cand[np.lexsort((cand,d1+2*d2))[:10]]
    # Warm the native indexes. Times exclude encoding, index build and metrics.
    if len(q):
        first.search(q[0,:128],min(len(d),max(sizes))); second.search(q[0,128:256],min(len(d),max(sizes))); exact.search(qw[0],min(10,len(d)))
    for i,((qid,_),code) in enumerate(zip(qlist,q)):
        t=time.perf_counter_ns(); ref,_=exact.search(qw[i],min(10,len(d))); ms=(time.perf_counter_ns()-t)/1e6
        stats['exhaustive'].append((rank_metrics(ids[ref],rel[qid])['ndcg@10'],1.,ms,len(d)))
        for n in sizes:
            for mode in ('p1','union'):
                t=time.perf_counter_ns()
                if mode=='p1': cand,_=first.search(code[:128],min(len(d),n))
                else:
                    a,_=first.search(code[:128],min(len(d),(n+1)//2)); b,_=second.search(code[128:256],min(len(d),n//2)); cand=np.union1d(a,b)
                rr=rank(code,cand); ms=(time.perf_counter_ns()-t)/1e6
                stats[f'{mode}_{n}'].append((rank_metrics(ids[rr],rel[qid])['ndcg@10'],float(np.isin(ref,cand).mean()),ms,len(cand)))
    result={}
    for key,rows in stats.items():
        a=np.asarray(rows); result[key]={'ndcg@10':float(a[:,0].mean()),'weighted_top10_candidate_recall':float(a[:,1].mean()),'search_p50_ms':float(np.median(a[:,2])),'search_p95_ms':float(np.percentile(a[:,2],95)),'mean_candidates':float(a[:,3].mean())}
    return dict(split=split,documents=len(d),queries=len(q),backend=backend,profiles=result,note='Union splits candidate budget across planes; exact reference repeats P2 in a temporary 384-byte code. Search-only latency on development corpus, not million-document extrapolation.')


def v44_candidate_sweep(args):
    torch.set_num_threads(args.cpu_threads); device=device_for(args.device)
    if args.diagnostic_checkpoint=='parent':
        model,tok,meta=sft_parent(args); args.query_len=meta['query_len']; args.passage_len=meta['passage_len']; step=meta['parent_step']
    else:
        model,tok,state=load_encoder(args.output,device,args.diagnostic_checkpoint=='latest'); args.query_len=state['query_len']; args.passage_len=state['passage_len']; step=state.get('step')
    model.to(device).eval(); args.ann=False; sets=load_development(Path(args.cache),args); report={'checkpoint':args.diagnostic_checkpoint,'step':step,'datasets':{}}
    for ds in sets:
        v=v44_sweep_set(model,tok,device,args,ds); report['datasets'][ds[0]]=v; say(json.dumps({ds[0]:v},indent=2))
    root=Path(args.output); root.mkdir(parents=True,exist_ok=True); write_json(root/f'candidate_sweep_{args.diagnostic_checkpoint}.json',report)
    return report



def v44_self_test():
    v43_self_test()
    from types import SimpleNamespace
    torch.manual_seed(123); torch.set_num_threads(1)
    args=sft_parser().parse_args([]); args._probe_grad=True
    # Approximate real prepared domain counts, plus dedicated STS source.
    counts={'finance':333818,'science':1295142,'medical':502925,'general':885676,'context':299261,'lexical':71048}
    srcs=[dict(source=d,domain=d,task='retrieval' if d not in ('context','lexical') else ('nli' if d=='context' else 'lexical'),retained=n) for d,n in counts.items()]
    manifest={'sources':srcs}; plan=v44_plan(manifest,args); manifest['exposure_plan']=plan
    a=v44_epoch_plan(manifest,args,0); b=v44_epoch_plan(manifest,args,1)
    assert len(a)==sum(plan['domain_steps'].values())==len(b)
    assert sum(r[3] for r in a)==plan['epoch_exposures']<=4000000
    for group,w in [('retrieval',.75),('lexical',.15),('context',.10)]: assert abs(plan['optimizer_step_shares'][group]-w)<4/len(a)
    for src in srcs: assert plan['source_exposures'][src['source']]<=src['retained']*args.max_repeat_per_epoch
    assert a==v44_epoch_plan(manifest,args,0) and a!=b
    # A small scarce domain must shrink rather than replace its updates.
    scarce={'sources':[dict(r,retained=8) if r['domain']=='finance' else r for r in srcs]}; short=v44_plan(scarce,args)
    assert short['epoch_exposures']<plan['epoch_exposures'] and short['source_exposures']['finance']<=48
    cfg=ModelConfig(vocab_size=40,width=32,context_width=16,bottleneck=16,context_layers=0,pad_id=0,unk_id=1,architecture='hdc_native')
    model=MPHDC(cfg); parent=V44Parent(model); device=torch.device('cpu')
    class Tok:
        def no_padding(self): pass
        def enable_truncation(self,max_length): self.length=max_length
        def token_to_id(self,x): return 0 if x=='[PAD]' else 1
        def encode_batch(self,texts,add_special_tokens=False): return [SimpleNamespace(ids=[2+ord(c)%38 for c in t[:self.length]]) for t in texts]
    tok=Tok(); args.query_len=args.passage_len=32; args.batch_size=2; args.microbatch=2; args.retrieval_batch=4; args.objective='scaled'; args._judgments=None
    ids=tokenize(tok,['dog','wolf','car'],32,device)
    with torch.no_grad(): assert torch.equal(model(ids)[:,:2],parent(ids)); assert np.array_equal(pack_bits(model(ids)),pack_bits(IntegerHDCEncoder(model)(ids)))
    # Candidate teacher is detached; gradients flow through P1 only.
    x=torch.randn(5,5,32,requires_grad=True); bits=v43_scaled_bits(x,.2); one,w=v43_scores(bits,2); mask=torch.ones_like(one,dtype=torch.bool)
    loss=v44_kl(one,w,mask,.08); grad=torch.autograd.grad(loss,x)[0]
    assert grad[:,0].abs().sum()>0 and grad[:,1:].abs().sum()==0
    assert abs(float(v44_kl(one,one,mask,.08).detach()))<1e-6
    rows=[ScoredTriplet('dog query','dog answer','car answer',6.),ScoredTriplet('car query','car answer','dog answer',7.)]
    # No extra judgments on the scaled control; the same gradient-cached
    # path must update the trainable two planes and leave frozen rows alone.
    loss,detail=v44_retrieval_step(model,tok,rows,device,args,parent,'MSMARCO-graded-general',1)
    assert math.isfinite(loss) and 'logit_grad_candidate' in detail and detail['logit_grad_candidate']>0
    assert model.head.weight.grad[:1024].abs().sum()>0 and model.head.weight.grad[1024:].abs().sum()==0
    assert model.lex_head.weight.grad.abs().sum()>0 and all(p.grad is None for p in parent.parameters())
    # Accumulation is equivalent to independently weighted microbatch gradients.
    rr=[Pair('dog '+str(i),'wolf '+str(i),(.5,.8,NAN,NAN,NAN)) for i in range(4)]
    model.zero_grad(set_to_none=True); l,d=v44_specialized_step(model,tok,rr,device,args,parent,'lexical'); assert d['specialized_microbatches']==2
    gg=model.head.weight.grad.clone(); model.zero_grad(set_to_none=True)
    v44_specialized_micro(model,tok,rr[:2],device,args,parent,'lexical',.5); v44_specialized_micro(model,tok,rr[2:],device,args,parent,'lexical',.5)
    assert torch.allclose(gg,model.head.weight.grad) and model.head.weight.grad[1024:].abs().sum()==0
    args.backend='reference'; args.ann=False; args.sweep_candidates=[10,20]; args.candidates=10
    ds=('scifact','train',np.array(['1','2','3'],dtype=object),['dog','wolf','car'],[('q','dog')],{'q':{'1':1}})
    v=v44_sweep_set(model,tok,device,args,ds); assert v['profiles']['p1_10']['weighted_top10_candidate_recall']==1. and v['profiles']['p1_10']['ndcg@10']==v['profiles']['exhaustive']['ndcg@10']
    say('PASS V4.4: optimizer-aware 75/15/10 schedule, repeat cap, deterministic epoch and resume plan, frozen two-plane parent, detached combined-score candidate gradient, gradient probes, specialized accumulation, weighted candidate sweep, integer encoder parity.')


# ---------------- V4.5: native relational distillation ----------------
# No teacher model is constructed. The original V4.1 cache contains normalized
# FP16 teacher vectors for exact text, prompt and length tuples. Distill their
# relationships into the student's actual weighted HARD bipolar scores (STE).
V45_RECIPE='v45-native-relational-1'
V45_RESUME_KEYS=('teacher_cache_dir','broad_db','teacher_batch_size','teacher_holdout_rows',
                 'teacher_cache_capacity','teacher_temperature','teacher_student_temperature',
                 'teacher_neighborhood_weight','teacher_geometry_weight','supervised_weight',
                 'distill_stability_weight','microbatch')


def v45_loss_weights(args):
    w=dict(neighborhood=args.teacher_neighborhood_weight,geometry=args.teacher_geometry_weight,
           supervised=args.supervised_weight,parent=args.parent_weight,candidate=args.candidate_weight,
           stability=args.distill_stability_weight)
    if any(not math.isfinite(x) or x<0 for x in w.values()) or w['neighborhood']+w['geometry']<=0 or w['supervised']<=0:
        raise ValueError('Relational and supplementary supervised weights must be positive; all weights must be finite and nonnegative.')
    den=sum(w.values()); return {k:v/den for k,v in w.items()}


def v45_holdout(n,args):
    # Fixed final rows of each original prepared prefix; never feed these rows
    # through the V4.5 distillation update stream. The V4.1 parent may have seen
    # them, and the independent supervised collection can contain overlap.
    h=min(args.teacher_holdout_rows,n//10)
    return h if h>=2 and n-h>=2 else 0


def v45_cache_root(args,saved,plan_id):
    if not isinstance(plan_id,str) or re.fullmatch(r'[0-9a-f]{24}',plan_id) is None:
        raise RuntimeError('Invalid teacher plan identity in V4.1 parent.')
    def manifest(root): return root/'stella_offline_plans'/f'{plan_id}.json'
    if args.teacher_cache_dir:
        root=Path(args.teacher_cache_dir).expanduser().resolve()
        if not manifest(root).is_file(): raise FileNotFoundError(f'Exact parent teacher plan not found: {manifest(root)}')
        return root
    candidates=[Path(args.cache),Path(args.from_run).resolve().parent/'mp_hdc_cache']
    if saved.get('cache'):
        p=Path(saved['cache']); candidates += [p,Path(args.from_run).resolve().parent/p]
    matches=list(dict.fromkeys(p.expanduser().resolve() for p in candidates if manifest(p.expanduser().resolve()).is_file()))
    if not matches:
        raise FileNotFoundError(f'Cannot find V4.1 offline teacher plan {plan_id}. Pass --teacher-cache-dir with the original mp_hdc_cache directory. No live teacher or downloads will be started.')
    if len(matches)>1: raise RuntimeError(f'Multiple matching teacher caches: {matches}. Select --teacher-cache-dir explicitly.')
    return matches[0]


def v45_corpus_path(root,args,original):
    # The original broad-corpus manifest is a list. Its order, source revision,
    # cursor, retained count and quota must all agree with the parent checkpoint.
    if args.broad_db:
        candidates=[Path(args.broad_db).expanduser().resolve()]
    else:
        candidates=sorted(root.glob('v4_corpus/*/corpus.sqlite'))
    matches=[]
    for path in candidates:
        mf=path.parent/'manifest.json'
        if not path.is_file() or not mf.is_file(): continue
        if json.loads(mf.read_text(encoding='utf-8'))==original: matches.append(path.resolve())
    if len(matches)!=1:
        raise RuntimeError(f'Expected exactly one original V4.1 broad corpus matching the saved manifest; found {len(matches)}. Pass --broad-db with the matching corpus.sqlite. No corpus preparation will be run.')
    return matches[0]


def v45_open_teacher(args,stack):
    saved=args._v45_parent_saved
    old=saved.get('teacher_plan'); data=saved.get('data_manifest')
    if not isinstance(old,dict) or not isinstance(data,dict) or not isinstance(data.get('broad'),list) or not data['broad']:
        raise RuntimeError('Selected V4.1 parent has no offline Stella plan and original broad corpus manifest. V4.5 requires an actual cache-backed V4.1 checkpoint.')
    if saved.get('teacher')!='stella' or saved.get('live_teacher',False):
        raise RuntimeError('V4.5 expects the V4.1 offline Stella parent, not a live or alternative teacher run.')
    identity=argparse.Namespace(data_manifest=data,query_len=int(saved['query_len']),passage_len=int(saved['passage_len']),teacher_max_len=int(saved['teacher_max_len']))
    if old.get('id')!=teacher_plan_id(identity) or old.get('teacher_max_len')!=identity.teacher_max_len:
        raise RuntimeError('V4.1 saved teacher plan does not match its data and token budgets.')
    root=v45_cache_root(args,saved,old['id']); args.teacher_cache_dir=str(root)
    plan_path=root/'stella_offline_plans'/f'{old["id"]}.json'
    if plan_path.with_suffix('.repair.json').exists(): raise RuntimeError('Original Stella cache repair is incomplete. Finish it using V4.1 before distillation.')
    current=json.loads(plan_path.read_text(encoding='utf-8'))
    for k in ('id','namespace','teacher_max_len'):
        if current.get(k)!=old.get(k): raise RuntimeError(f'Stella cache {k} differs from the saved V4.1 parent plan.')
    if not isinstance(old.get('ready'),dict) or any(not isinstance(n,int) or n<0 or current.get('ready',{}).get(k,0)<n for k,n in old['ready'].items()):
        raise RuntimeError('Current Stella plan does not cover all rows frozen in the selected parent.')
    # A successfully repaired database can have a new filename. Use the current
    # plan's file, but the parent's exact namespace, prompts and frozen prefix.
    plan=dict(old,cache_file=current.get('cache_file',LEGACY_STELLA_CACHE))
    broad=v45_corpus_path(root,args,data['broad']); args.broad_db=str(broad)
    if int(args.query_len)!=identity.query_len or int(args.passage_len)!=identity.passage_len:
        raise RuntimeError('Student token budgets differ from the V4.1 cache plan.')
    db=stack.enter_context(contextlib.closing(sft_db(broad,True)))
    # A read transaction provides a stable snapshot; stop all original corpus
    # and teacher-cache writers before running V4.5.
    db.execute('BEGIN')
    progress={r[0]:r[1:] for r in db.execute('SELECT source,revision,scanned,retained,status FROM progress')}
    tasks={s[0]:s[4] for s in BROAD_SPECS}; tasks['PAQ']='retrieval'
    sources={}; rows=[]
    for rec in data['broad']:
        name=rec['name']; n=int(old['ready'].get(name,0)); available=int(rec['retained'])
        if n<2: continue
        if n>available or name not in tasks: raise RuntimeError(f'Invalid cached prefix for {name}: {n}/{available}')
        p=progress.get(name)
        if p is None or p[:3]!=(rec['revision'],rec['scanned'],rec['retained']) or (rec['status']!='partial_error' and p[3]!=rec['status']):
            raise RuntimeError(f'Original broad corpus cursor differs from saved manifest: {name}')
        hold=v45_holdout(n,args)
        sources[name]=Source(name,tasks[name],DiskRows(db,name,available))
        rows.append(dict(source=name,task=tasks[name],prepared=n,train=n-hold,holdout=hold,revision=rec['revision']))
    if not rows: raise RuntimeError('No usable broad-corpus rows have prepared Stella vectors. Original core-only rows are not reconstructed by this module.')
    reader=OfflineStella(root,plan,args.teacher_cache_capacity); stack.callback(reader.db.close)
    reader.verify_norm=True; reader.db.execute('BEGIN')
    if args.check_teacher_cache: check_teacher_db(reader.db,reader.db_path)
    # Check both ends of every selected prefix now, using exactly the original
    # prompt and length scheme. Every later lookup is strict and norm-checked.
    for r in rows:
        src=sources[r['source']]; n=r['prepared']; k=min(2,n)
        for offset in sorted({0,n-k}):
            sample=prefix_rows(src,offset,k)
            if len(sample)!=k: raise RuntimeError(f'Missing broad rows: {src.name}')
            t,l,f=stella_batch_specs(src,sample,args)
            reader.encode(t,l,f,torch.device('cpu'))
    info=dict(recipe=V45_RECIPE,plan_id=old['id'],namespace=old['namespace'],teacher_max_len=old['teacher_max_len'],
              query_len=identity.query_len,passage_len=identity.passage_len,corpus_manifest_sha256=sft_digest(broad.parent/'manifest.json'),
              sources=rows,prepared_rows=sum(r['prepared'] for r in rows),train_rows=sum(r['train'] for r in rows),
              holdout_rows=sum(r['holdout'] for r in rows),
              excluded_core_or_singleton_rows=sum(old['ready'].values())-sum(r['prepared'] for r in rows),
              parent_total_prepared_rows=sum(old['ready'].values()))
    say(f'Offline Stella cache: {reader.db_path} | plan {old["id"]}')
    say(f'Original corpus: {broad} | {info["prepared_rows"]:,} prepared broad rows across {len(rows)} sources; {info["train_rows"]:,} train; {info["holdout_rows"]:,} fixed fidelity-probe rows.')
    say(f'Excluded original in-memory core/singleton rows: {info["excluded_core_or_singleton_rows"]:,}; no core redownload or reconstruction.')
    for r in rows: say(f'  {r["source"]}: {r["train"]:,} distill + {r["holdout"]:,} probe rows ({r["task"]})')
    return reader,sources,info


def v45_teacher_epoch_plan(info,args,epoch):
    result=[]
    for r in info['sources']:
        n=r['train']; batch=min(args.teacher_batch_size,n)
        for start in range(0,n,batch):
            size=min(batch,n-start)
            if size==1 and result and result[-1][0]==r['source']:
                a,b,c,d=result[-1]; result[-1]=(a,b,c,d+1)
            else: result.append((r['source'],r['task'],start,size))
    if not result: raise RuntimeError('Empty distillation plan')
    random.Random(args.seed+7919+100003*epoch).shuffle(result)
    return result


def v45_epoch_plan(manifest,args,epoch):
    teacher=v45_teacher_epoch_plan(manifest['distillation'],args,epoch)
    # Traverse the same deterministic optimizer-aware supervised schedule across
    # successive teacher epochs, instead of restarting it on every teacher pass.
    base_count=sum(manifest['exposure_plan']['source_steps'].values())
    if base_count<1: raise RuntimeError('Empty supplementary supervised schedule')
    offset=epoch*len(teacher); remaining=len(teacher); sup=[]
    while remaining:
        e,i=divmod(offset,base_count); p=v44_epoch_plan(manifest,args,e)
        n=min(remaining,base_count-i); sup.extend(p[i:i+n]); offset+=n; remaining-=n
    return list(zip(teacher,sup))


def v45_text_groups(rows,task,args):
    # Deduplicate separately by role. A prompted query and unprompted document
    # with identical text have different teacher keys and cannot share a vector.
    def unique(texts):
        out={}
        for t in texts: out.setdefault(normalized(t),t)
        return list(out.values())
    qs=unique(r.a for r in rows); docs=unique(t for r in rows for t in (r.p,r.n) if t)
    qlen=args.query_len if task=='retrieval' else args.passage_len
    flag=True if task=='retrieval' else 's2s'
    return qs,docs,qlen,flag


def v45_encode_logits(model,tok,device,args,qs,docs,qlen,parent):
    chunks=[]; outputs=[]; targets=[]
    for texts,length in ((qs,qlen),(docs,args.passage_len)):
        for start in range(0,len(texts),args.microbatch):
            ids=tokenize(tok,texts[start:start+args.microbatch],length,device); chunks.append(ids)
            with torch.no_grad(): outputs.append(model(ids)); targets.append(parent(ids))
    return chunks,outputs,torch.cat(outputs),torch.cat(targets)


def v45_geometry(student,teacher,mask):
    # Relative angular geometry: center each neighborhood on its own mean.
    # Angular conversion is the expected bipolar correlation for random
    # hyperplanes, a useful reference rather than an enforced codebook mapping.
    # No absolute cross-encoder margin-to-distance calibration is assumed.
    denom=mask.sum(1,keepdim=True).clamp_min(1)
    s=student-(student*mask).sum(1,keepdim=True)/denom
    t=teacher-(teacher*mask).sum(1,keepdim=True)/denom
    err=F.smooth_l1_loss(s,t,reduction='none',beta=.20)/.20
    return ((err*mask).sum(1)/denom[:,0]).mean()


def v45_teacher_terms(logits,parent_logits,teacher,b,cross_mask,args,task):
    if len(teacher)!=len(logits) or teacher.ndim!=2 or teacher.shape[1]!=1024:
        raise RuntimeError('Mismatched cached Stella and student batch')
    if not torch.isfinite(teacher).all() or not bool((teacher.norm(dim=-1)>.9).all()):
        raise FloatingPointError('Invalid cached Stella vectors')
    scale=0. if args.objective=='aligned' else args.p2_gradient_scale
    bits=v43_scaled_bits(logits,scale); pb=binary_ste(parent_logits.detach())[:,0]
    weights=(.60,.10,.30) if task=='retrieval' else (.45,.15,.40)
    q=slice(0,b); d=slice(b,len(bits)); zero=logits.sum()*0.
    accum={k:zero for k in ('neighborhood','geometry','candidate','p1_parent')}; mass=0.; groups=0
    for (a,z,w,within) in ((q,d,weights[0],False),(q,q,weights[1],True),(d,d,weights[2],True)):
        n=len(bits[a]); m=len(bits[z]);
        if not n or m<2: continue
        mask=~torch.eye(n,m,dtype=torch.bool,device=logits.device) if within else cross_mask
        valid=mask.sum(1)>=2
        if not bool(valid.any()): continue
        mask=mask[valid]; one=(bits[a,0]@bits[z,0].T/bits.shape[-1])[valid]; two=(bits[a,1]@bits[z,1].T/bits.shape[-1])[valid]
        comb=(one+2*two)/3
        with torch.no_grad():
            cosine=(teacher[a]@teacher[z].T)[valid].clamp(-1.,1.)
            angular=1.-2.*torch.acos(cosine.clamp(-1+1e-6,1-1e-6))/math.pi
            par=(pb[a]@pb[z].T/pb.shape[-1])[valid]
            # Separate teacher and student temperatures avoid arbitrary
            # absolute cosine-to-binary score regression in the ranking term.
            tlog=F.log_softmax((cosine/args.teacher_temperature).masked_fill(~mask,-1e4),1)
            tprob=tlog.exp()
        slog=F.log_softmax((comb/args.teacher_student_temperature).masked_fill(~mask,-1e4),1)
        rank=(tprob*(tlog-slog)).sum(1).mean()/math.log1p(m)
        geom=v45_geometry(comb,angular,mask)
        # Document-document and query-query geometry also teach the standalone
        # semantic plane, under the same controlled P2 gradient scale.
        if within: geom=.8*geom+.2*v45_geometry(two,angular,mask)
        align=v44_kl(one,comb,mask,args.candidate_temperature)/math.log1p(m)
        p1=.5*v44_kl(one,par,mask,args.parent_temperature)/math.log1p(m)+.5*((one-par).square()*mask).sum()/mask.sum().clamp_min(1)/.25
        for k,v in [('neighborhood',rank),('geometry',geom),('candidate',align),('p1_parent',p1)]: accum[k]=accum[k]+w*v
        mass+=w; groups+=1
    if mass:
        accum={k:v/mass for k,v in accum.items()}
    p2=v43_parent_anchor(logits,parent_logits[:,1])/.25
    accum['parent']=.60*accum['p1_parent']+.40*p2
    accum['p2_parent']=p2; accum['stability']=v43_bit_penalty(logits)
    return accum,groups


def v45_distill_step(model,tok,rows,task,device,args,parent,reader,backward=True):
    qs,docs,qlen,flag=v45_text_groups(rows,task,args)
    texts=qs+docs; lengths=[qlen]*len(qs)+[args.passage_len]*len(docs); flags=[flag]*len(qs)+[False]*len(docs)
    teacher=reader.encode(texts,lengths,flags,device)
    chunks,outputs,raw,target=v45_encode_logits(model,tok,device,args,qs,docs,qlen,parent)
    qh=np.asarray([text_hash(a) for a in qs],dtype='V16'); dh=np.asarray([text_hash(p) for p in docs],dtype='V16')
    cross=torch.as_tensor(qh[:,None]!=dh[None,:],device=device,dtype=torch.bool)
    logits=raw.detach().requires_grad_(backward)
    terms,groups=v45_teacher_terms(logits,target,teacher,len(qs),cross,args,task)
    w=v45_loss_weights(args)
    weighted={k:w[k]*terms[k] for k in ('neighborhood','geometry','parent','candidate','stability')}
    loss=sum(weighted.values())
    if not torch.isfinite(loss): raise FloatingPointError('Nonfinite V4.5 distillation loss')
    probe=v44_probe(weighted,logits,args) if backward else {}
    if backward:
        grad=torch.autograd.grad(loss,logits)[0].detach(); offset=0
        for ids,old in zip(chunks,outputs):
            model(ids).backward(grad[offset:offset+len(old)]); offset+=len(old)
    detail={f'teacher_{k}':float(v.detach()) for k,v in terms.items()}
    detail.update(teacher_relation_groups=float(groups),teacher_encoded_texts=float(len(texts)),**probe)
    return float(loss.detach()),detail


def v45_supervised_step(model,tok,rows,device,args,parent,source,task,step):
    scale=v45_loss_weights(args)['supervised']
    if task!='retrieval':
        loss=0.; detail={}
        for start in range(0,len(rows),args.batch_size):
            rr=rows[start:start+args.batch_size]; frac=len(rr)/len(rows)
            val,d=v44_specialized_micro(model,tok,rr,device,args,parent,task,scale*frac,task_only=True)
            loss+=scale*frac*val
            for k,v in d.items(): detail['sup_'+k]=detail.get('sup_'+k,0.)+(v if k.startswith('logit_grad_') else frac*v)
        return loss,detail
    qs,docs,pos,allowed,judged,edges=v43_make_batch(rows,source,args,step)
    chunks,outputs,raw,target=v45_encode_logits(model,tok,device,args,qs,docs,args.query_len,parent)
    logits=raw.detach().requires_grad_(True)
    rank,grade,_,_,masked=v43_retrieval_objective(logits,target[:,1],pos,allowed,judged,edges,args)
    strength=.45 if 'Citations' in source else (.65 if ('-Preference-' in source or '-Stack-' in source) else (.8 if source=='Medical-MedMCQA' else 1.))
    weighted={'sup_ranking':scale*strength*.60*rank,'sup_ordering':scale*strength*.40*grade}
    loss=sum(weighted.values()); probe=v44_probe(weighted,logits,args)
    if not torch.isfinite(loss): raise FloatingPointError('Nonfinite V4.5 supervised relevance loss')
    grad=torch.autograd.grad(loss,logits)[0].detach(); offset=0
    for ids,old in zip(chunks,outputs):
        model(ids).backward(grad[offset:offset+len(old)]); offset+=len(old)
    return float(loss.detach()),dict(sup_ranking=float(rank.detach()),sup_ordering=float(grade.detach()),sup_ambiguous_masked=float(masked.detach()),sup_judged_edges=float(len(edges)),**probe)


@torch.no_grad()
def v45_fidelity_eval(model,tok,device,args,parent,reader,sources,info):
    # Diagnostic only, not used as a selection metric. Held out from this
    # teacher stream, not independent of V4.1 or possible supervised overlap.
    model.eval(); total=0; sums={}
    for r in info['sources']:
        if not r['holdout']: continue
        src=sources[r['source']]; start=r['train']; n=r['holdout']
        for off in range(0,n,args.teacher_batch_size):
            rr=prefix_rows(src,start+off,min(args.teacher_batch_size,n-off))
            _,d=v45_distill_step(model,tok,rr,src.task,device,args,parent,reader,backward=False)
            for k in ('teacher_neighborhood','teacher_geometry','teacher_candidate','teacher_p1_parent','teacher_p2_parent'):
                sums[k]=sums.get(k,0.)+len(rr)*d[k]
            total+=len(rr)
    result={k:v/total for k,v in sums.items()} if total else {}
    result['rows']=total; result['independent_of_parent']=False
    say('V4.5 cached-teacher fidelity (diagnostic, lower losses better): '+json.dumps(result))
    return result


def v45_distill_status(args):
    torch.set_num_threads(args.cpu_threads)
    _,_,parent=sft_parent(args); args.query_len=parent['query_len']; args.passage_len=parent['passage_len']
    with contextlib.ExitStack() as stack:
        _,_,info=v45_open_teacher(args,stack)
        say(json.dumps({**info,'teacher_steps_per_epoch':len(v45_teacher_epoch_plan(info,args,0)),'loss_coefficients':v45_loss_weights(args)},indent=2))
    return info


def v45_self_test():
    v44_self_test()
    args=sft_parser().parse_args([]); args._probe_grad=True
    args.teacher_batch_size=4; args.teacher_holdout_rows=2
    torch.manual_seed(91); torch.set_num_threads(1)
    # Exactly controlled P2 gradients in the teacher rank/geometry; no direct
    # gradient to P3-P5; P1 alignment never updates its combined-score target.
    x=torch.randn(8,5,32,requires_grad=True); parent=torch.randn(8,2,32)
    t=F.normalize(torch.randn(8,1024),dim=1); mask=torch.ones(3,5,dtype=torch.bool)
    args.p2_gradient_scale=1.; a,n=v45_teacher_terms(x,parent,t,3,mask,args,'retrieval')
    g=torch.autograd.grad(a['neighborhood']+a['geometry'],x,retain_graph=True)[0]
    args.p2_gradient_scale=.2; b,n2=v45_teacher_terms(x,parent,t,3,mask,args,'retrieval')
    h=torch.autograd.grad(b['neighborhood']+b['geometry'],x,retain_graph=True)[0]
    assert n==n2==3 and torch.allclose(g[:,0],h[:,0]) and torch.allclose(.2*g[:,1],h[:,1],atol=1e-7)
    assert g[:,1].abs().sum()>0 and h[:,2:].abs().sum()==0
    align=torch.autograd.grad(b['candidate'],x)[0]; assert align[:,0].abs().sum()>0 and align[:,1:].abs().sum()==0
    assert abs(sum(v45_loss_weights(args).values())-1.)<1e-12
    info={'sources':[dict(source='a',task='retrieval',train=9),dict(source='b',task='semantic',train=7)]}
    p=v45_teacher_epoch_plan(info,args,0); assert p==v45_teacher_epoch_plan(info,args,0)
    for r in info['sources']:
        assert sorted(i for name,_,start,count in p if name==r['source'] for i in range(start,start+count))==list(range(r['train']))
    assert all(n>=2 for _,_,_,n in p)
    say('PASS V4.5: hard-bit teacher relational gradients, exact P2 scaling, detached candidate alignment, unused-plane gradients zero, normalized coefficients and no teacher-prefix repetition within an epoch.')


if __name__=='__main__': sft_main()
