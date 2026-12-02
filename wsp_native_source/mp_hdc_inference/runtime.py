"""Native CPU inference for MP-HDC. NumPy + tokenizers; torch is conversion-only."""
from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
import tempfile
import threading
from numbers import Integral

import numpy as np

FORMAT = 'mp-hdc-native-v1'
DEFAULT_WEIGHTS = (1, 2, 0, 0, 0)
POPCOUNT = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)


@dataclass(frozen=True)
class NativeConfig:
    vocab_size: int
    width: int
    bottleneck: int
    cells: int = 1024
    planes: int = 5
    context_width: int = 0
    context_layers: int = 2
    anchor_mix: float = .15
    pad_id: int = 0
    unk_id: int = 100
    architecture: str = 'hdc_native'

    def __post_init__(self):
        if self.architecture != 'hdc_native': raise ValueError('Native inference requires hdc_native')
        if self.planes != 5 or self.cells <= 0 or self.cells % 8: raise ValueError('Expected five byte-aligned planes')
        if min(self.vocab_size,self.width,self.bottleneck) <= 0 or self.context_width < 0 or self.context_layers < 0: raise ValueError('Invalid model dimensions')
        if not (0 <= self.pad_id < self.vocab_size and 0 <= self.unk_id < self.vocab_size and self.pad_id != self.unk_id): raise ValueError('Invalid special token IDs')
        if not math.isfinite(self.anchor_mix): raise ValueError('Non-finite anchor_mix')

    @property
    def code_bytes(self): return self.planes*self.cells//8


def validate_weights(weights):
    w = tuple(weights)
    if len(w) != 5 or any(not isinstance(x, Integral) or not 0 <= x <= 8 for x in w) or not sum(w):
        raise ValueError('Expected five integer plane weights in [0, 8], at least one positive')
    return tuple(int(x) for x in w)


def require_codes(codes, cells, *, vector=False):
    a = np.asarray(codes)
    if a.dtype != np.uint8 or a.ndim != (1 if vector else 2) or a.shape[-1] != cells*5//8:
        raise ValueError(f'Expected uint8 {"vector" if vector else "matrix"} with {cells*5//8} packed bytes per embedding')
    return a


def weighted_float(codes, weights=DEFAULT_WEIGHTS, cells=1024):
    """Unit-length bipolar float vectors, cosine equivalent to weighted Hamming.

    Each active plane is repeated ``w`` times. Repetition is required for the
    dot product to equal integer weighted Hamming; merely rescaling one copy
    of a plane changes the geometry and is not equivalent.
    """
    codes=require_codes(codes,cells); weights=validate_weights(weights); width=cells//8
    pieces=[]
    for i,w in enumerate(weights):
        if w:
            b=np.unpackbits(codes[:,i*width:(i+1)*width],axis=1,bitorder='little').astype(np.float32)
            signed=(2*b-1)*np.float32(math.sqrt(1/(cells*sum(weights))))
            pieces.extend([signed]*w)
    return np.ascontiguousarray(np.concatenate(pieces,axis=1))


def weighted_packed(codes, weights=DEFAULT_WEIGHTS, cells=1024):
    """Repeat each active plane w times for exact ordinary Hamming in FAISS."""
    codes=require_codes(codes,cells); weights=validate_weights(weights); width=cells//8
    return np.ascontiguousarray(np.concatenate([codes[:,i*width:(i+1)*width]
        for i,w in enumerate(weights) for _ in range(w)],axis=1))


def packed_dist(q, docs, chunk=32768):
    q=np.asarray(q); docs=np.asarray(docs)
    if q.ndim!=1 or docs.ndim!=2 or q.dtype!=np.uint8 or docs.dtype!=np.uint8 or docs.shape[1]!=len(q) or chunk<1:
        raise ValueError('Invalid packed distance inputs')
    result=np.empty(len(docs),dtype=np.int32)
    for i in range(0,len(docs),chunk):
        x=np.bitwise_xor(q,docs[i:i+chunk])
        if hasattr(np,'bitwise_count') and x.shape[1]%8==0:
            result[i:i+len(x)]=np.bitwise_count(x.view(np.uint64)).sum(1,dtype=np.int32)
        else: result[i:i+len(x)]=POPCOUNT[x].sum(1,dtype=np.int32)
    return result


def weighted_distance(query, codes, weights=DEFAULT_WEIGHTS, cells=1024, chunk=32768):
    q=require_codes(query,cells,vector=True); codes=require_codes(codes,cells); w=validate_weights(weights); width=cells//8
    d=np.zeros(len(codes),np.int32)
    for i,v in enumerate(w):
        if v: d+=v*packed_dist(q[i*width:(i+1)*width],codes[:,i*width:(i+1)*width],chunk)
    return d


def cosine_from_distance(distance, weights=DEFAULT_WEIGHTS, cells=1024):
    return 1.0-2.0*np.asarray(distance,dtype=np.float64)/(cells*sum(validate_weights(weights)))


def atomic_npz(path, arrays, *, overwrite=False):
    path=Path(path)
    if path.suffix.lower()!='.npz': raise ValueError('Expected .npz output path')
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() and not overwrite: raise FileExistsError(path)
    fd,tmp=tempfile.mkstemp(prefix=f'.{path.name}.',suffix='.tmp',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:
            np.savez(f,**arrays)
            f.flush(); os.fsync(f.fileno())
        if path.exists() and not overwrite: raise FileExistsError(path)
        os.replace(tmp,path)
    finally:
        Path(tmp).unlink(missing_ok=True)
    return path


class NativeWeights:
    """Original integer lookup, role/pair binding and FP32 head math."""
    def __init__(self, cfg, arrays):
        self.cfg=cfg; cw=cfg.context_width or cfg.width; self.cw=cw
        specs={'lex_table':((cfg.vocab_size,cfg.width),np.int8),
               'ctx_table':((cfg.vocab_size,cw),np.int8),
               'roles':((8,cw),np.int32),
               'hw':((cfg.bottleneck,4*cfg.cells),np.float32),
               'hb':((4*cfg.cells,),np.float32),
               'lw':((cfg.width,cfg.cells),np.float32),
               'lb':((cfg.cells,),np.float32)}
        if 4*cw!=cfg.bottleneck: specs['compress']=((4*cw,cfg.bottleneck),np.float32)
        if set(arrays)!=set(specs): raise ValueError('Native weight array names do not match architecture')
        self._arrays={}
        for name,(shape,dtype) in specs.items():
            arr=np.asarray(arrays[name]);
            if arr.shape!=shape or arr.dtype!=dtype or not np.isfinite(arr).all(): raise ValueError(f'Invalid native array {name}: expected {shape}, {dtype}')
            arr=np.array(arr,copy=True,order='C'); arr.flags.writeable=False
            self._arrays[name]=arr; setattr(self,name,arr)
        if 'compress' not in self._arrays: self.compress=None
        if not np.isin(self.roles,[-1,1]).all(): raise ValueError('Role vectors must be bipolar')
        if np.any(self.lex_table[[cfg.pad_id,cfg.unk_id]]) or np.any(self.ctx_table[[cfg.pad_id,cfg.unk_id]]):
            raise ValueError('Special-token lookup rows must be zero')
        if np.any(self.lex_table==-128) or np.any(self.ctx_table==-128): raise ValueError('Lookup range must be [-127,127]')
        self.rot1=np.roll(np.arange(cw),1); self.rot17=np.roll(np.arange(cw),17)

    @classmethod
    def from_model(cls, model):
        import torch
        from torch import nn
        cfg=NativeConfig(**asdict(model.cfg))
        # Caller supplies CPU float32 model. Never mutate its weights.
        if next(model.parameters()).device.type!='cpu': raise ValueError('Convert the model on CPU')
        with torch.no_grad():
            emb=model.emb.weight.detach().float().clone()
            emb[cfg.pad_id].zero_(); emb[cfg.unk_id].zero_()
            ctx=model.input_mix(emb)
            if not torch.all((model.roles==1)|(model.roles==-1)).item():
                raise ValueError('Cannot convert modified non-bipolar role vectors without changing encoder math')
            arrays={'lex_table':(emb*64).round().clamp(-127,127).to(torch.int8).numpy(),
                    'ctx_table':(ctx*64).round().clamp(-127,127).to(torch.int8).numpy(),
                    'roles':model.roles.detach().numpy().astype(np.int32),
                    'hw':model.head.weight.detach().float().numpy().T.copy(),
                    'hb':model.head.bias.detach().float().numpy().copy(),
                    'lw':model.lex_head.weight.detach().float().numpy().T.copy(),
                    'lb':model.lex_head.bias.detach().float().numpy().copy()}
            if not isinstance(model.compress,nn.Identity): arrays['compress']=model.compress.weight.detach().float().numpy().T.copy()
        return cls(cfg,arrays)

    def features(self,ids):
        ids=np.asarray(ids,dtype=np.int64)
        if ids.ndim!=1 or len(ids)>1024 or np.any(ids<0) or np.any(ids>=self.cfg.vocab_size): raise ValueError('Invalid token IDs')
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
        if not len(rows): return np.empty((0,5,self.cfg.cells),np.float32)
        features=[self.features(r) for r in rows]
        l=np.stack([f[0] for f in features]); z=np.stack([f[1] for f in features])
        l=self.norm(l,self.cfg.width)@self.lw+self.lb
        if self.compress is not None: z=z@self.compress
        z=self.norm(z,self.cfg.bottleneck)
        raw=(z@self.hw+self.hb).reshape(-1,4,self.cfg.cells)
        if self.cfg.anchor_mix: raw[:,1:]+=np.float32(self.cfg.anchor_mix)*raw[:,:1]
        return np.concatenate((raw[:,:1],l[:,None],raw[:,1:]),axis=1)

    @property
    def storage_bytes(self): return sum(x.nbytes for x in self._arrays.values())+self.rot1.nbytes+self.rot17.nbytes


def text_list(items):
    if isinstance(items,(str,dict)): items=[items]
    out=[]
    for item in items:
        if isinstance(item,str): out.append(item)
        elif isinstance(item,dict):
            title=item.get('title') or ''; text=item.get('text') or ''
            if not isinstance(title,str) or not isinstance(text,str): raise TypeError('Document title/text must be strings')
            out.append((title+' '+text).strip())
        else: raise TypeError('Expected text string or document dict with title/text')
    return out


class HDCEncoder:
    """Text -> five-plane packed codes or cosine-equivalent dense vectors.

    Library does not alter global thread settings. Use threadpoolctl once at
    application startup if single-thread latency is desired. Tokenization is
    protected by a lock because token limits mutate the tokenizer instance.
    """
    def __init__(self,native,tokenizer_json,query_len,passage_len,*,weights=DEFAULT_WEIGHTS,metadata=None):
        from tokenizers import Tokenizer
        self.native=native; self.cfg=native.cfg; self.weights=validate_weights(weights)
        self.query_len=int(query_len); self.passage_len=int(passage_len)
        if not (1<=self.query_len<=1024 and 1<=self.passage_len<=1024): raise ValueError('Invalid token budgets')
        self._tokenizer_json=tokenizer_json
        self._tok=Tokenizer.from_str(tokenizer_json)
        if (self._tok.get_vocab_size()!=self.cfg.vocab_size or self._tok.token_to_id('[PAD]')!=self.cfg.pad_id or self._tok.token_to_id('[UNK]')!=self.cfg.unk_id): raise ValueError('Tokenizer/config mismatch')
        self._tok.no_padding(); self._tok.no_truncation(); self._lock=threading.RLock()
        self.metadata=dict(metadata or {})
        h=hashlib.sha256()
        header={'format':FORMAT,'config':asdict(self.cfg),'query_len':self.query_len,'passage_len':self.passage_len}
        h.update(json.dumps(header,sort_keys=True,separators=(',',':')).encode()); h.update(tokenizer_json.encode('utf-8'))
        for k,a in sorted(native._arrays.items()):
            h.update(k.encode()); h.update(memoryview(a).cast('B'))
        self.fingerprint=h.hexdigest()

    @classmethod
    def from_pt(cls,checkpoint,tokenizer=None,*,weights=DEFAULT_WEIGHTS):
        """Load trusted original weights. Requires torch only during this call."""
        import torch
        from mp_hdc_model import load_model, file_sha256, tokenize
        path=Path(checkpoint); token_path=Path(tokenizer) if tokenizer else path.parent/'tokenizer.json'
        if not token_path.is_file(): raise FileNotFoundError(f'Missing original tokenizer: {token_path}')
        model,info=load_model(path,hash_file=True)
        if info.tokenizer_sha256 and file_sha256(token_path)!=info.tokenizer_sha256: raise ValueError('Tokenizer hash mismatch')
        native=NativeWeights.from_model(model)
        enc=cls(native,token_path.read_text(encoding='utf-8'),info.query_len,info.passage_len,weights=weights,
                metadata={'source':str(path.resolve()),'checkpoint_sha256':info.checkpoint_sha256,
                          'tokenizer_sha256':file_sha256(token_path),'step':info.step,'training_version':info.training_version,
                          'parameters':sum(p.numel() for p in model.parameters())})
        probes=['','dog','wolf dog','dog wolf','How does monetary policy affect inflation?',
                'Does this treatment improve patient outcomes?','a longer paragraph about scientific evidence '*40]
        maxdiff=0.; maxerr=0.
        with torch.inference_mode():
            for length in sorted({enc.query_len,enc.passage_len}):
                ids=tokenize(enc._tok,probes,length,'cpu'); ref=model(ids).numpy(); alt=native.logits(ids.numpy())
                maxerr=max(maxerr,float(np.abs(ref-alt).max())); mismatch=float(np.mean((ref>=0)!=(alt>=0))); maxdiff=max(maxdiff,mismatch)
                if not np.allclose(ref,alt,atol=1e-3,rtol=2e-3) or mismatch>.001:
                    raise RuntimeError(f'Native/eager parity check failed: {mismatch:.4%} bit disagreement; max logit error {maxerr:.6g}')
        enc.metadata.update(native_probe_bit_disagreement=maxdiff,native_probe_max_logit_error=maxerr)
        return enc

    @classmethod
    def load(cls,model,tokenizer=None,*,weights=None):
        path=Path(model)
        if path.suffix.lower()=='.pt': return cls.from_pt(path,tokenizer,weights=DEFAULT_WEIGHTS if weights is None else weights)
        if path.suffix.lower()!='.npz': raise ValueError('Specify explicit .pt or converted .npz model path')
        if tokenizer is not None: raise ValueError('Converted artifact already includes its tokenizer')
        with np.load(path,allow_pickle=False) as data:
            meta=json.loads(str(data['metadata_json'].item())); token=str(data['tokenizer_json'].item())
            if meta.get('format')!=FORMAT: raise ValueError('Unsupported native model format')
            cfg=NativeConfig(**meta['config']); native=NativeWeights(cfg,{k:data[k] for k in data.files if k not in ('metadata_json','tokenizer_json')})
        enc=cls(native,token,meta['query_len'],meta['passage_len'],weights=meta['weights'] if weights is None else weights,metadata=meta.get('source_metadata'))
        if enc.fingerprint!=meta['fingerprint']: raise ValueError('Native model fingerprint mismatch')
        return enc

    def save_native(self,path,*,overwrite=False):
        meta={'format':FORMAT,'config':asdict(self.cfg),'query_len':self.query_len,'passage_len':self.passage_len,
              'weights':list(self.weights),'source_metadata':self.metadata,'fingerprint':self.fingerprint}
        return atomic_npz(path,{'metadata_json':np.array(json.dumps(meta,sort_keys=True)),
                                'tokenizer_json':np.array(self._tokenizer_json),**self.native._arrays},overwrite=overwrite)

    def _length(self,role):
        if role=='query': return self.query_len
        if role in ('document','general','passage'): return self.passage_len
        raise ValueError('role must be query, document, general or passage')

    def _rows(self,texts,length):
        with self._lock:
            self._tok.no_padding(); self._tok.enable_truncation(max_length=length)
            if len(texts)==1: enc=[self._tok.encode(texts[0][:16000],add_special_tokens=False)]
            else: enc=self._tok.encode_batch([t[:16000] for t in texts],add_special_tokens=False)
            return [[i for i in e.ids if i!=self.cfg.unk_id] or [self.cfg.pad_id] for e in enc]

    def encode_logits(self,texts,*,role='general',batch_size=128):
        texts=text_list(texts); length=self._length(role)
        if not isinstance(batch_size,Integral) or batch_size<1: raise ValueError('batch_size must be positive')
        result=np.empty((len(texts),5,self.cfg.cells),dtype=np.float32)
        for i in range(0,len(texts),batch_size):
            result[i:i+batch_size]=self.native.logits(self._rows(texts[i:i+batch_size],length))
        return result

    def encode_packed(self,texts,*,role='general',batch_size=128):
        texts=text_list(texts); length=self._length(role)
        if not isinstance(batch_size,Integral) or batch_size<1: raise ValueError('batch_size must be positive')
        result=np.empty((len(texts),self.cfg.code_bytes),np.uint8)
        for i in range(0,len(texts),batch_size):
            logits=self.native.logits(self._rows(texts[i:i+batch_size],length))
            result[i:i+len(logits)]=np.packbits((logits>=0).reshape(len(logits),-1),axis=1,bitorder='little')
        return result

    def encode(self,texts,*,role='general',batch_size=128,weights=None):
        w=self.weights if weights is None else validate_weights(weights)
        return weighted_float(self.encode_packed(texts,role=role,batch_size=batch_size),w,self.cfg.cells)

    def encode_queries(self,texts,**kwargs): return self.encode(texts,role='query',**kwargs)
    def encode_corpus(self,texts,**kwargs): return self.encode(texts,role='document',**kwargs)

    def compare(self,query,documents,*,weights=None):
        w=self.weights if weights is None else validate_weights(weights)
        q=self.encode_packed([query],role='query')[0]; d=self.encode_packed(documents,role='document')
        return cosine_from_distance(weighted_distance(q,d,w,self.cfg.cells),w,self.cfg.cells)

    def info(self):
        return {'config':asdict(self.cfg),'source_metadata':self.metadata.copy(),'fingerprint':self.fingerprint,
                'query_len':self.query_len,'passage_len':self.passage_len,'weights':list(self.weights),
                'packed_bytes':self.cfg.code_bytes,'active_bytes':self.cfg.cells//8*sum(w>0 for w in self.weights),
                'dense_dimensions':self.cfg.cells*sum(self.weights),'native_arrays_bytes':self.native.storage_bytes}

