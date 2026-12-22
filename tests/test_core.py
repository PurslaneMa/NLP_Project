import os
import unittest
import json
from pathlib import Path
import torch
from tokenizers import Tokenizer
from prosody.data import check,records,validate,collate,Dataset
from prosody.phonetics import align,readings,stream,ids
from prosody.model import HierarchicalFusion,Pyramid,TokenEncoder
from prosody.robustness import pairs

SAMPLE = Path("examples/sample.jsonl")
torch.manual_seed(15)
torch.set_num_threads(2)


class Core(unittest.TestCase):
    def test_triplets(self):
        a,b = [list(map(ids,readings(s))) for s in ("研究","烟酒")]
        self.assertEqual([x[:2] for x in a],[x[:2] for x in b])
        self.assertNotEqual(a,b)
        self.assertEqual(readings("银行")[1],("h","ang",2))
        self.assertEqual(readings("行走")[0],("x","ing",2))
        self.assertEqual(readings("绿")[0],("l","ü",4))

    def test_benchmark(self):
        self.assertEqual(len(list(pairs())),12)

    def test_schema(self):
        self.assertEqual(check([SAMPLE]),1)
        row = next(records(SAMPLE))
        row["prosody"]["stress"][-1] = 1
        with self.assertRaises(ValueError):
            validate(row)
        with self.assertRaises(ValueError):
            check([SAMPLE,SAMPLE])

    def test_streaming(self):
        model = Pyramid(8,7)
        x = torch.randn(2,77,8)
        full = model(x)
        state = None
        for t in range(x.size(1)):
            step,state = model.step(x[:,t],state)
            for a,b in zip(step,full):
                torch.testing.assert_close(a,b[:,t],atol=2e-6,rtol=1e-5)

    def test_exact_window(self):
        m = Pyramid(1,7)
        for conv in m.filters:
            torch.nn.init.ones_(conv.weight)
            torch.nn.init.zeros_(conv.bias)
        x = torch.ones(1,80,1,requires_grad=True)
        for k,z in enumerate(m(x)):
            grad = torch.autograd.grad(z[0,70,0],x,retain_graph=True)[0]
            self.assertEqual(grad[0,:,0].nonzero().flatten().tolist(),list(range(71-2**k,71)))

    def test_no_future(self):
        m = HierarchicalFusion(16,dim=8,heads=2,counts=(4,2,1))
        x,h = torch.randn(2,12,8),torch.randn(2,12,16)
        valid = torch.ones(2,12,dtype=torch.bool)
        y,w = m(h,x,valid)
        self.assertTrue(torch.allclose(w.sum(-1),torch.ones(2,12)))
        for t in [1,5,9]:
            prefix,_ = m(h[:,:t],x[:,:t],valid[:,:t])
            torch.testing.assert_close(prefix,y[:,:t])
        m.gate.data.zero_()
        torch.testing.assert_close(m(h,x,valid)[0],h)

    def test_mask(self):
        enc = TokenEncoder(16,2,1)
        phon = torch.tensor([[[[2,3,1]],[[0,0,0]]]])
        known = torch.zeros(1,2,1,7,dtype=torch.bool)
        v = torch.randn(1,2,1,7)
        a = enc(phon,v,known)
        torch.testing.assert_close(a,enc(phon,v*5,known))
        self.assertEqual(a[0,1].abs().sum().item(),0)


@unittest.skipUnless(os.environ.get("QWEN_TOKENIZER"),"set QWEN_TOKENIZER")
class RealTokenizer(unittest.TestCase):
    def test_qwen(self):
        t = Tokenizer.from_file(os.environ["QWEN_TOKENIZER"])
        self.assertEqual(align(t,"我今天真的很开心！")[1],["我","今天","真的很","开心","！"])
        self.assertEqual(align(t,"龘")[1],["","龘"])
        self.assertEqual(list(stream(t,[99660,22243])),["银","行"])
        ds = Dataset(SAMPLE,t)
        _,_,ph,v,k = collate([ds[0]])
        self.assertEqual(tuple(ph.shape),(1,5,3,3))
        self.assertEqual(v[0,2,0,0],2)
        self.assertEqual(k[0,-1].sum(),0)
