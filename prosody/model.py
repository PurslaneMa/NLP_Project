"""Reference modules. All history tensors have batch first and time second."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .phonetics import I, F as FINALS


class TokenEncoder(nn.Module):
    def __init__(self, dim=128, heads=4, depth=2, max_chars=32):
        super().__init__()
        # The three tables are independent. Never use a whole-pinyin vocabulary.
        self.initial = nn.Embedding(len(I)+2,32,padding_idx=0)
        self.final = nn.Embedding(len(FINALS)+2,64,padding_idx=0)
        self.tone = nn.Embedding(6,16,padding_idx=0)
        self.cat = nn.ModuleList(nn.Embedding(n+1,8,padding_idx=0) for n in (3,4,5))
        self.linear = nn.Linear(112+24+8,dim)
        self.position = nn.Embedding(max_chars,dim)
        self.pool = nn.Parameter(torch.randn(1,1,dim)*0.02)
        layer = nn.TransformerEncoderLayer(dim,heads,dim*4,dropout=0,batch_first=True)
        self.enc = nn.TransformerEncoder(layer,depth,enable_nested_tensor=False)

    def positions(self, count, device):
        # Long runs of spaces / punctuation can occupy one Qwen token.
        # Saturate the positional index without dropping any character or resizing weights.
        return self.position(torch.arange(count,device=device).clamp_max(self.position.num_embeddings-1))

    def forward(self,phon,values,known):
        b,t,c,_ = phon.shape
        i,f,tone = phon.unbind(-1)
        pieces = [self.initial(i), self.final(f), self.tone(tone)]
        v = values.masked_fill(~known,0)
        for k,emb in enumerate(self.cat):
            pieces.append(emb((v[...,k].long()+1)*known[...,k]))
        cont = v[...,3:]
        # Signed log scaling preserves negative dB values. Missingness stays explicit.
        pieces.extend([cont.sign()*cont.abs().log1p(),known[...,3:].float()])
        x = self.linear(torch.cat(pieces,-1)).reshape(b*t,c,-1)
        x = x + self.positions(c,x.device)
        mask = ((tone==0) & ~known.any(-1)).reshape(b*t,c)
        x = torch.cat([self.pool.expand(b*t,-1,-1),x],1)
        y = self.enc(x,src_key_padding_mask=F.pad(mask,(1,0),value=False))[:,0]
        return y.masked_fill(mask.all(-1,keepdim=True),0).reshape(b,t,-1)


class Pyramid(nn.Module):
    """Width two, dilation 1,2,4,... . No time-wise normalization."""
    def __init__(self,dim,levels):
        super().__init__()
        self.filters = nn.ModuleList(nn.Conv1d(dim,dim,2,dilation=2**k)
                                     for k in range(levels-1))

    def forward(self,x):
        zs = [x]
        for conv in self.filters:
            inp = F.pad(x.transpose(1,2),(conv.dilation[0],0))
            x = F.gelu(conv(inp).transpose(1,2))
            zs.append(x)
        return zs

    def masked(self,x,valid):
        # CNN time counts active tokens only. Restore text alignment before Q pooling.
        order = (~valid).long().argsort(dim=1,stable=True)
        packed = x.gather(1,order[...,None].expand_as(x))
        back = order.argsort(1)[...,None].expand_as(x)
        return [z.gather(1,back).masked_fill(~valid[...,None],0) for z in self(packed)]

    def step(self,x,state=None):
        """Single [B, D] token, with a separate delay buffer per scale."""
        zs,cache = [x],[]
        for k,conv in enumerate(self.filters):
            n = conv.dilation[0]
            old = x.new_zeros(x.size(0),n,x.size(1)) if state is None else state[k]
            cache.append(torch.cat([old[:,1:],x[:,None]],1))
            x = F.gelu(F.linear(old[:,0],conv.weight[:,:,0])+
                       F.linear(x,conv.weight[:,:,1],conv.bias))
            zs.append(x)
        return zs,cache


class QueryBank(nn.Module):
    """Learned queries read each causal prefix without a T by T mask."""
    def __init__(self,dim,count):
        super().__init__()
        self.query = nn.Parameter(torch.randn(count,dim)/math.sqrt(dim))
        self.kv = nn.Linear(dim,2*dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self,x,valid):
        key,val = self.kv(x).chunk(2,-1)
        # Bounded logits permit associative cumulative sums in float32.
        score = 6*(F.normalize(key.float(),dim=-1) @
                   F.normalize(self.query.float(),dim=-1).T)
        w = score.exp()*valid.unsqueeze(-1)
        num = (w.unsqueeze(-1)*val.float().unsqueeze(-2)).cumsum(1)
        den = w.cumsum(1).unsqueeze(-1).clamp_min(1e-8)
        return self.norm((num/den).to(x.dtype)+self.query)


class HierarchicalFusion(nn.Module):
    """Insert after a causal text block. Hidden states must not see future text."""
    def __init__(self,hidden,dim=128,heads=4,counts=(16,8,4,2)):
        super().__init__()
        self.pyramid = Pyramid(dim,len(counts))
        self.banks = nn.ModuleList(QueryBank(dim,n) for n in counts)
        self.reader = nn.MultiheadAttention(dim,heads,batch_first=True)
        self.query = nn.Linear(hidden,dim)
        self.mix = nn.Linear(hidden,len(counts))
        self.project = nn.Linear(dim,hidden,bias=False)
        self.gate = nn.Parameter(torch.tensor(0.01))

    def forward(self,h,x,valid):
        b,t,d = x.shape
        query = self.query(h).reshape(b*t,1,d)
        outputs = []
        for bank,z in zip(self.banks,self.pyramid.masked(x,valid)):
            mem = bank(z,valid).reshape(b*t,-1,d)
            out,_ = self.reader(query,mem,mem,need_weights=False)
            outputs.append(out.reshape(b,t,d))
        weights = self.mix(h).softmax(-1)
        read = (torch.stack(outputs,2)*weights.unsqueeze(-1)).sum(2)
        return h+self.gate.tanh()*self.project(read)*valid.unsqueeze(-1), weights
