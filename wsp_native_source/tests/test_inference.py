"""Synthetic regression tests; no real checkpoint or network required."""
from __future__ import annotations
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from dataclasses import asdict
from mp_hdc_model import ModelConfig, MPHDC, load_model, save_encoder, tokenize, pack_bits, EncoderInfo
from mp_hdc_inference import HDCEncoder, NativeWeights, BinaryIndex, weighted_distance, weighted_float, weighted_packed, cosine_from_distance
from mp_hdc_inference.runtime import packed_dist

VOCAB={'[PAD]':0,'[UNK]':1,'dog':2,'wolf':3,'bank':4,'inflation':5,'rates':6,'science':7,'interest':8,'about':9,'a':10,'longer':11,'paragraph':12,'scientific':13,'evidence':14,'treatment':15}


class FixtureTokenizer:
    """Used ONLY when actual optional Rust tokenizer is absent from test host."""
    def __init__(self,vocab): self.vocab=vocab; self.limit=None
    @classmethod
    def from_str(cls,s): return cls(json.loads(s)['vocab'])
    @classmethod
    def from_file(cls,p): return cls.from_str(Path(p).read_text())
    def get_vocab_size(self): return len(self.vocab)
    def token_to_id(self,s): return self.vocab.get(s)
    def no_padding(self): pass
    def no_truncation(self): self.limit=None
    def enable_truncation(self,max_length): self.limit=max_length
    def encode(self,s,add_special_tokens=False): return SimpleNamespace(ids=[self.vocab.get(x,1) for x in s.lower().split()][:self.limit])
    def encode_batch(self,s,add_special_tokens=False): return [self.encode(x,add_special_tokens) for x in s]


class TestInference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.limits=threadpool_limits(limits=1); cls.limits.__enter__()
        cls.fake=importlib.util.find_spec('tokenizers') is None
        cls.patcher=None
        if cls.fake:
            m=ModuleType('tokenizers'); m.Tokenizer=FixtureTokenizer
            cls.patcher=patch.dict(sys.modules,{'tokenizers':m}); cls.patcher.start()
            cls.tokenizer_json=json.dumps({'vocab':VOCAB})
            print('TEST NOTE: using test-only tokenizer fixture; real Rust tokenizer not installed.')
        else:
            from tokenizers import Tokenizer, models, pre_tokenizers, normalizers
            tok=Tokenizer(models.WordLevel(VOCAB,unk_token='[UNK]'))
            tok.normalizer=normalizers.Lowercase(); tok.pre_tokenizer=pre_tokenizers.WhitespaceSplit()
            cls.tokenizer_json=tok.to_str()
        cls.tmp=tempfile.TemporaryDirectory(); cls.root=Path(cls.tmp.name)
        cls.token_path=cls.root/'tokenizer.json'; cls.token_path.write_text(cls.tokenizer_json,encoding='utf-8')
        torch.manual_seed(17)
        cls.cfg=ModelConfig(vocab_size=len(VOCAB),width=24,bottleneck=16,context_width=20,cells=32,pad_id=0,unk_id=1,architecture='hdc_native')
        cls.model=MPHDC(cls.cfg).eval()
        # Nonzero biases test folded anchor and empty-input behavior.
        with torch.no_grad(): cls.model.head.bias.normal_(std=.05); cls.model.lex_head.bias.normal_(std=.05)
        cls.pt=cls.root/'checkpoint.pt'
        torch.save({'config':asdict(cls.cfg),'model':cls.model.state_dict(),'args':{'query_len':4,'passage_len':9},'step':460000,'training_version':41,'optimizer':{'state':{},'param_groups':[]}},cls.pt)
        cls.encoder=HDCEncoder(
            NativeWeights.from_model(cls.model), cls.tokenizer_json, 4, 9
        )
        cls.texts=['dog wolf','wolf dog','bank inflation interest rates','science','', 'unseen','dog unseen wolf', 'dog wolf '*20]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()
        if cls.patcher: cls.patcher.stop()
        cls.limits.__exit__(None,None,None)

    def test_checkpoint_and_token_budgets(self):
        model,info=load_model(self.pt,hash_file=True)
        self.assertEqual(info.step,460000); self.assertEqual((info.query_len,info.passage_len),(4,9))
        self.assertEqual(model.cfg,self.cfg)
        for n,t in model.state_dict().items(): torch.testing.assert_close(t,self.model.state_dict()[n],rtol=0,atol=0)
        self.assertNotEqual(self.encoder._rows(['dog '*30],4),self.encoder._rows(['dog '*30],9))

    def test_native_parity(self):
        for role,length in [('query',4),('document',9)]:
            ids=tokenize(self.encoder._tok,self.texts,length)
            with torch.inference_mode(): expected=self.model(ids)
            actual=self.encoder.encode_logits(self.texts,role=role)
            np.testing.assert_allclose(actual,expected.numpy(),atol=1e-5,rtol=2e-5)
            np.testing.assert_array_equal(self.encoder.encode_packed(self.texts,role=role),pack_bits(expected))
            for text,code in zip(self.texts, self.encoder.encode_packed(self.texts,role=role)):
                np.testing.assert_array_equal(self.encoder.encode_packed(text,role=role)[0],code)
        self.assertEqual(self.encoder.encode_packed([]).shape,(0,20)); self.assertEqual(self.encoder.encode([]).shape,(0,96))
        self.assertEqual(self.encoder.encode_packed({'title':'dog','text':'wolf'}).shape,(1,20))
        np.testing.assert_array_equal(self.encoder.encode_packed('dog unseen wolf'),self.encoder.encode_packed('dog wolf'))

    def test_exports(self):
        model,info=load_model(self.pt)
        for fold in (False,True):
            out=self.root/f'export_{fold}'/'encoder.pt'
            save_encoder(model,out,info,self.token_path,fold=fold)
            exported_model, exported_info=load_model(out)
            restored=HDCEncoder(
                NativeWeights.from_model(exported_model), self.tokenizer_json,
                exported_info.query_len, exported_info.passage_len
            )
            np.testing.assert_array_equal(restored.encode_packed(self.texts),self.encoder.encode_packed(self.texts))
            self.assertEqual(restored.cfg.anchor_mix,0 if fold else self.cfg.anchor_mix)
            with self.assertRaises(FileExistsError): save_encoder(model,out,info,self.token_path,fold=fold)
        with self.assertRaises(ValueError): save_encoder(model,self.pt,info,self.token_path,overwrite=True)

    def test_native_roundtrip(self):
        path=self.root/'native.npz'; self.encoder.save_native(path)
        restored=HDCEncoder.load(path)
        self.assertEqual(restored.fingerprint,self.encoder.fingerprint)
        np.testing.assert_array_equal(restored.encode_packed(self.texts),self.encoder.encode_packed(self.texts))
        with np.load(path,allow_pickle=False) as f: self.assertIn('tokenizer_json',f.files)
        with self.assertRaises(FileExistsError): self.encoder.save_native(path)
        with np.load(path,allow_pickle=False) as f: arrays={k:f[k] for k in f.files}
        arrays['hb']=arrays['hb'].copy(); arrays['hb'][0]+=.5
        bad=self.root/'bad.npz'; np.savez(bad,**arrays)
        with self.assertRaisesRegex(ValueError,'fingerprint'): HDCEncoder.load(bad)

    def test_weighted_math(self):
        rng=np.random.default_rng(9); codes=rng.integers(0,256,(51,20),dtype=np.uint8); q=codes[0]
        for weights in [(1,2,0,0,0),(1,1,1,1,1),(0,0,3,0,2)]:
            d=weighted_distance(q,codes,weights,32)
            dense=weighted_float(codes,weights,32)
            dup=weighted_packed(codes,weights,32)
            np.testing.assert_array_equal(d,packed_dist(dup[0],dup))
            np.testing.assert_allclose(dense@dense[0],cosine_from_distance(d,weights,32),atol=2e-6)
        with self.assertRaises(ValueError): weighted_float(codes,[0]*5,32)

    def test_index_roundtrip(self):
        idx=BinaryIndex.from_texts(self.encoder,self.texts,ids=[f'doc-{i}' for i in range(len(self.texts))],backend='numpy')
        q=self.encoder.encode_packed('dog wolf',role='query')[0]; distances=weighted_distance(q,idx.codes,idx.weights,32)
        expected=np.lexsort((np.arange(len(distances)),distances))[:3].tolist()
        self.assertEqual([h.row for h in idx.search('dog wolf',3)],expected)
        self.assertEqual(idx.search('dog wolf',3,mode='progressive',candidates=len(self.texts)),idx.search('dog wolf',3))
        self.assertEqual(len(idx.search('dog wolf',100,exclude_ids=['doc-0'])),len(self.texts)-1)
        self.assertEqual(idx.search('dog wolf',3,exclude_ids=idx.ids),[])
        self.assertNotIn('doc-0',[h.id for h in idx.search('dog wolf',3,exclude_ids='doc-0')])
        path=self.root/'corpus.npz'; idx.save(path)
        restored=BinaryIndex.load(path,encoder=self.encoder,backend='numpy')
        self.assertEqual(restored.search('dog wolf',4),idx.search('dog wolf',4))
        native=NativeWeights.from_model(self.model)
        wrong=HDCEncoder(native,self.tokenizer_json,5,9)
        with self.assertRaisesRegex(ValueError,'fingerprint'): BinaryIndex.load(path,encoder=wrong,backend='numpy')
        with self.assertRaises(ValueError): BinaryIndex.from_texts(self.encoder,['dog','wolf'],ids=['x','x'])

    def test_bad_checkpoint(self):
        bad=self.root/'missing.pt'; torch.save({'config':asdict(self.cfg),'model':self.model.state_dict()},bad)
        with self.assertRaisesRegex(ValueError,'token budgets'): load_model(bad)

    @unittest.skipUnless(importlib.util.find_spec('faiss') is not None,'FAISS not installed')
    def test_faiss(self):
        import faiss
        faiss.omp_set_num_threads(1)
        rng=np.random.default_rng(8); codes=rng.integers(0,256,(123,20),dtype=np.uint8)
        np_index=BinaryIndex(codes,cells=32,backend='numpy'); fa_index=BinaryIndex(codes,cells=32,backend='faiss')
        for mode in ('exact','progressive'):
            h1=np_index.search_code(codes[0],10,mode=mode,candidates=len(codes)); h2=fa_index.search_code(codes[0],10,mode=mode,candidates=len(codes))
            self.assertEqual([x.distance for x in h1],[x.distance for x in h2])

    def test_full_size_architecture(self):
        cfg=ModelConfig(vocab_size=29528,width=448,bottleneck=256,context_width=192,cells=1024,architecture='hdc_native')
        torch.manual_seed(11); model=MPHDC(cfg).eval()
        self.assertEqual(sum(p.numel() for p in model.parameters()),15023616)
        native=NativeWeights.from_model(model)
        ids=torch.tensor([[1,2,3,4,0,0],[100,5,6,7,8,9],[0,0,0,0,0,0]],dtype=torch.long)
        with torch.inference_mode(): expected=model(ids).numpy()
        actual=native.logits(ids.numpy())
        np.testing.assert_allclose(actual,expected,atol=1e-3,rtol=2e-3)
        self.assertLessEqual(float(np.mean((actual>=0)!=(expected>=0))),.001)
        print(f'Full-size synthetic native arrays: {native.storage_bytes:,} bytes')

if __name__=='__main__': unittest.main()

