from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time
import numpy as np

from . import HDCEncoder, BinaryIndex, DEFAULT_WEIGHTS
from .runtime import validate_weights, atomic_npz


def print_json(x): print(json.dumps(x,indent=2,ensure_ascii=True))


def parse_weights(s):
    try: return validate_weights(tuple(map(int,s.split(','))))
    except ValueError as e: raise argparse.ArgumentTypeError(str(e)) from e


def main(argv=None):
    p=argparse.ArgumentParser(description='MP-HDC V4.1--V4.4 inference and deployment tools')
    p.add_argument('--threads',type=int,default=1,help='CLI CPU BLAS/FAISS/PyTorch thread count; default 1')
    sub=p.add_subparsers(dest='cmd',required=True)
    def model_args(a):
        a.add_argument('--model',required=True,help='Explicit original .pt or native .npz file')
        a.add_argument('--tokenizer',help='Original tokenizer.json (PT only; default next to checkpoint)')
        a.add_argument('--weights',type=parse_weights,help='Five comma-separated integer weights, default 1,2,0,0,0 or saved profile')
    def output_args(a):
        a.add_argument('--output',required=True); a.add_argument('--overwrite',action='store_true')
    def backend_args(a): a.add_argument('--backend',choices=['auto','numpy','faiss'],default='auto')
    a=sub.add_parser('inspect',help='Model metadata and storage'); model_args(a)
    a=sub.add_parser('convert',help='PT -> torch-free native NPZ'); model_args(a); output_args(a)
    a=sub.add_parser('encode',help='Encode texts; output NPZ with embeddings'); model_args(a); output_args(a)
    a.add_argument('--text',nargs='+',required=True); a.add_argument('--role',choices=['query','document','general'],default='general'); a.add_argument('--dense',action='store_true')
    a=sub.add_parser('compare',help='Compare one query to multiple texts'); model_args(a)
    a.add_argument('--query',required=True); a.add_argument('--text',nargs='+',required=True)
    a=sub.add_parser('index',help='Encode a UTF-8 JSONL corpus with id/text/optional title fields'); model_args(a); output_args(a); backend_args(a)
    a.add_argument('--documents',required=True); a.add_argument('--batch-size',type=int,default=128)
    a=sub.add_parser('search',help='Search a saved corpus index'); model_args(a); backend_args(a)
    a.add_argument('--index',required=True); a.add_argument('--query',required=True); a.add_argument('--k',type=int,default=10); a.add_argument('--mode',choices=['exact','progressive'],default='exact'); a.add_argument('--candidates',type=int,default=1000)
    a=sub.add_parser('latency',help='Warm single-text packed encoding latency (not a public benchmark)'); model_args(a)
    a.add_argument('--text',nargs='+',required=True); a.add_argument('--repeats',type=int,default=100); a.add_argument('--role',choices=['query','document','general'],default='query')
    args=p.parse_args(argv)
    if args.threads<1: p.error('--threads must be positive')
    if hasattr(args,'output') and Path(args.model).resolve()==Path(args.output).resolve():
        p.error('Refusing to overwrite input model')
    from threadpoolctl import threadpool_limits
    if Path(args.model).suffix.lower()=='.pt':
        import torch
        torch.set_num_threads(args.threads)
    if getattr(args,'backend',None)!='numpy':
        try: import faiss; faiss.omp_set_num_threads(args.threads)
        except ImportError: pass
    with threadpool_limits(limits=args.threads):
        encoder=HDCEncoder.load(args.model,args.tokenizer,weights=args.weights)
        if args.cmd=='inspect': print_json(encoder.info())
        elif args.cmd=='convert':
            if Path(args.model).resolve()==Path(args.output).resolve(): raise ValueError('Refusing to overwrite input model')
            print(encoder.save_native(args.output,overwrite=args.overwrite)); print_json(encoder.info())
        elif args.cmd=='encode':
            arr=encoder.encode(args.text,role=args.role) if args.dense else encoder.encode_packed(args.text,role=args.role)
            meta={'model_fingerprint':encoder.fingerprint,'role':args.role,'weights':list(encoder.weights),'format':'weighted_float32' if args.dense else 'plane-major-little-endian-uint8'}
            print(atomic_npz(args.output,{'embeddings':arr,'metadata_json':np.array(json.dumps(meta))},overwrite=args.overwrite)); print_json({'shape':list(arr.shape),'dtype':str(arr.dtype),'bytes':arr.nbytes})
        elif args.cmd=='compare':
            scores=encoder.compare(args.query,args.text)
            print_json([{'text':t,'cosine':float(s)} for t,s in sorted(zip(args.text,scores),key=lambda pair:-pair[1])])
        elif args.cmd=='index':
            ids=[]; docs=[]
            with open(args.documents,encoding='utf-8-sig') as f:
                for n,line in enumerate(f,1):
                    if not line.strip(): continue
                    row=json.loads(line)
                    if not isinstance(row,dict) or not isinstance(row.get('text'),str): raise ValueError(f'Expected text field at line {n}')
                    ids.append(str(row.get('id',n))); docs.append({'title':row.get('title',''),'text':row['text']})
            index=BinaryIndex.from_texts(encoder,docs,ids,batch_size=args.batch_size,backend=args.backend)
            print(index.save(args.output,overwrite=args.overwrite)); print_json(index.info())
        elif args.cmd=='search':
            index=BinaryIndex.load(args.index,encoder=encoder,backend=args.backend)
            if args.weights is not None and index.weights!=args.weights: raise ValueError('Index has different scoring weights; rebuild the index with desired weights')
            index.prepare(args.mode)
            print_json([asdict(h) for h in index.search(args.query,args.k,mode=args.mode,candidates=args.candidates)])
        elif args.cmd=='latency':
            if args.repeats<1: raise ValueError('repeats must be positive')
            for text in args.text: encoder.encode_packed(text,role=args.role)
            times=[]
            for i in range(args.repeats):
                t=time.perf_counter_ns(); encoder.encode_packed(args.text[i%len(args.text)],role=args.role); times.append((time.perf_counter_ns()-t)/1e6)
            print_json({'samples':len(times),'threads':args.threads,'role':args.role,'p50_ms':float(np.percentile(times,50)),'p95_ms':float(np.percentile(times,95)),'p99_ms':float(np.percentile(times,99)),'note':'Warm encoding only, not search or cold startup.'})


if __name__=='__main__': main()
