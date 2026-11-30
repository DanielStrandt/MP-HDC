"""Packed binary index: exact weighted search or P1 candidate reranking."""
from __future__ import annotations

from dataclasses import dataclass
import json
from numbers import Integral
import threading
import numpy as np

from .runtime import (DEFAULT_WEIGHTS, atomic_npz, require_codes, validate_weights,
                      weighted_distance, weighted_packed, packed_dist, cosine_from_distance)

INDEX_FORMAT='mp-hdc-index-v1'


@dataclass(frozen=True)
class SearchHit:
    id: str
    row: int
    distance: int
    score: float


def _topk(d,k):
    k=min(int(k),len(d))
    if not k: return np.empty(0,np.int64)
    cut=np.partition(d,k-1)[k-1]
    low=np.flatnonzero(d<cut); ties=np.flatnonzero(d==cut)[:k-len(low)]
    ids=np.r_[low,ties]; return ids[np.lexsort((ids,d[ids]))]


class BinaryIndex:
    """Immutable document codes; build FAISS indexes lazily per search mode.

    Exact uses all active planes. Progressive uses P1 candidates, then exact
    weighted distances within the shortlist. Neither score is a probability.
    NumPy ties are resolved by corpus row; FAISS may choose different boundary
    ties. Saved indexes contain the full codes and IDs, not Python pickles or
    FAISS's platform-specific serialized index. On load, FAISS is rebuilt lazily.
    """
    def __init__(self,codes,ids=None,*,cells=1024,weights=DEFAULT_WEIGHTS,backend='auto',model_fingerprint=None,encoder=None,copy=True):
        self.cells=int(cells)
        if self.cells<1 or self.cells%8: raise ValueError('cells must be positive and byte-aligned')
        codes=require_codes(codes,self.cells)
        if not len(codes): raise ValueError('Cannot build an empty index')
        self.codes=np.array(codes,copy=True,order='C') if copy else np.ascontiguousarray(codes)
        self.codes.flags.writeable=False
        self.ids=tuple(str(x) for x in (range(len(codes)) if ids is None else ids))
        if len(self.ids)!=len(self.codes) or len(set(self.ids))!=len(self.ids): raise ValueError('Document IDs must be unique and match row count')
        self._id_to_row={x:i for i,x in enumerate(self.ids)}
        self.weights=validate_weights(weights); self.model_fingerprint=model_fingerprint
        if backend not in ('auto','numpy','faiss'): raise ValueError('backend must be auto, numpy or faiss')
        self._faiss=None
        if backend!='numpy':
            try: import faiss; self._faiss=faiss
            except ImportError:
                if backend=='faiss': raise ImportError('Install faiss-cpu or select backend=numpy')
        self.backend='faiss' if self._faiss is not None else 'numpy'
        self._exact=None; self._coarse=None; self._build_lock=threading.RLock()
        self.encoder=None
        if encoder is not None: self.bind(encoder)

    @classmethod
    def from_texts(cls,encoder,documents,ids=None,*,batch_size=128,weights=None,backend='auto'):
        codes=encoder.encode_packed(documents,role='document',batch_size=batch_size)
        return cls(codes,ids,cells=encoder.cfg.cells,weights=encoder.weights if weights is None else weights,
                   backend=backend,model_fingerprint=encoder.fingerprint,encoder=encoder,copy=False)

    def bind(self,encoder):
        if encoder.cfg.cells!=self.cells: raise ValueError('Encoder/index code width mismatch')
        if not self.model_fingerprint: raise ValueError('Index lacks a model fingerprint; use search_code or rebuild with from_texts')
        if self.model_fingerprint!=encoder.fingerprint: raise ValueError('Encoder/index fingerprint mismatch: re-encode documents after weight changes')
        self.encoder=encoder
        return self

    def _build(self,mode):
        if self._faiss is None: return None
        with self._build_lock:
            if mode=='exact':
                if self._exact is None:
                    obj=self._faiss.IndexBinaryFlat(self.cells*sum(self.weights))
                    for start in range(0,len(self.codes),8192): obj.add(weighted_packed(self.codes[start:start+8192],self.weights,self.cells))
                    self._exact=obj
                return self._exact
            if self._coarse is None:
                obj=self._faiss.IndexBinaryFlat(self.cells)
                for start in range(0,len(self.codes),8192): obj.add(np.ascontiguousarray(self.codes[start:start+8192,:self.cells//8]))
                self._coarse=obj
            return self._coarse

    def prepare(self,mode='exact'):
        """Build optional FAISS state before timing warm search calls."""
        if mode not in ('exact','progressive'): raise ValueError('Invalid search mode')
        self._build(mode)
        return self

    def search_code(self,query,k=10,*,mode='exact',candidates=1000,exclude_ids=()):
        q=require_codes(query,self.cells,vector=True)
        if not isinstance(k,Integral) or k<1 or not isinstance(candidates,Integral) or candidates<1: raise ValueError('k and candidates must be positive integers')
        if mode not in ('exact','progressive'): raise ValueError('mode must be exact or progressive')
        if isinstance(exclude_ids,str): exclude_ids=[exclude_ids]
        exclude={self._id_to_row[str(x)] for x in exclude_ids if str(x) in self._id_to_row}
        available=len(self.codes)-len(exclude); k=min(int(k),available)
        if not k: return []
        wanted=k if mode=='exact' else min(available,max(k,int(candidates)))
        # Fetch enough rows to remove all requested IDs without shortening top k.
        fetch=min(len(self.codes),wanted+len(exclude)); width=self.cells//8
        ix=self._build(mode)
        if ix is not None:
            query_code=weighted_packed(q[None,:],self.weights,self.cells) if mode=='exact' else np.ascontiguousarray(q[None,:width])
            dist,ids=ix.search(query_code,fetch); ids=ids[0]; ds=dist[0]
            valid=np.array([(int(i)>=0 and int(i) not in exclude) for i in ids],dtype=bool)
            ids=ids[valid][:wanted]; ds=ds[valid][:wanted]
        else:
            ds_all=weighted_distance(q,self.codes,self.weights,self.cells) if mode=='exact' else packed_dist(q[:width],self.codes[:,:width])
            if exclude: ds_all[list(exclude)]=np.iinfo(np.int32).max
            ids=_topk(ds_all,wanted); ds=ds_all[ids]
        if mode=='progressive':
            ds=weighted_distance(q,self.codes[ids],self.weights,self.cells)
        order=np.lexsort((ids,ds))[:k]
        ids=ids[order]; ds=ds[order]; scores=cosine_from_distance(ds,self.weights,self.cells)
        return [SearchHit(self.ids[int(i)],int(i),int(d),float(s)) for i,d,s in zip(ids,ds,scores)]

    def search(self,text,k=10,*,mode='exact',candidates=1000,exclude_ids=()):
        if self.encoder is None: raise RuntimeError('Bind the matching encoder or use search_code')
        q=self.encoder.encode_packed(text,role='query')
        if len(q)!=1: raise ValueError('search expects exactly one query')
        return self.search_code(q[0],k,mode=mode,candidates=candidates,exclude_ids=exclude_ids)

    def info(self):
        exact_bytes=len(self.codes)*self.cells//8*sum(self.weights) if self._exact is not None else 0
        coarse_bytes=len(self.codes)*self.cells//8 if self._coarse is not None else 0
        return {'documents':len(self.codes),'cells':self.cells,'weights':list(self.weights),'backend':self.backend,
                'raw_code_bytes':self.codes.nbytes,'estimated_faiss_code_bytes':exact_bytes+coarse_bytes,
                'model_fingerprint':self.model_fingerprint,'exact_prepared':self._exact is not None,'progressive_prepared':self._coarse is not None,
                'storage_note':'Excludes IDs, Python metadata and FAISS allocation overhead; full 5-plane codes retained.'}

    def save(self,path,*,overwrite=False):
        meta={'format':INDEX_FORMAT,'cells':self.cells,'weights':list(self.weights),'model_fingerprint':self.model_fingerprint}
        return atomic_npz(path,{'metadata_json':np.array(json.dumps(meta,sort_keys=True)),
                                'codes':self.codes,'ids':np.asarray(self.ids,dtype=np.str_)},overwrite=overwrite)

    @classmethod
    def load(cls,path,*,encoder=None,backend='auto'):
        with np.load(path,allow_pickle=False) as f:
            meta=json.loads(str(f['metadata_json'].item()))
            if meta.get('format')!=INDEX_FORMAT: raise ValueError('Unsupported index format')
            codes=f['codes']; ids=f['ids']
            if ids.ndim!=1 or ids.dtype.kind!='U': raise ValueError('Invalid saved document IDs')
        return cls(codes,ids,cells=meta['cells'],weights=meta['weights'],backend=backend,
                   model_fingerprint=meta.get('model_fingerprint'),encoder=encoder,copy=False)
