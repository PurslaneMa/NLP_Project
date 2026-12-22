import argparse,json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from tokenizers import Tokenizer
from .data import Dataset,collate
from .model import TokenEncoder,HierarchicalFusion


def main():
    p = argparse.ArgumentParser()
    p.add_argument("tokenizer")
    p.add_argument("--file",default="examples/sample.jsonl")
    p.add_argument("--config",default="configs/pilot.json")
    args = p.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    torch.manual_seed(42)
    torch.set_num_threads(2)
    ds = Dataset(args.file,Tokenizer.from_file(args.tokenizer))
    ids,valid,phon,v,m = next(iter(DataLoader(ds,batch_size=2,collate_fn=collate)))
    enc = TokenEncoder(cfg["dim"],cfg["heads"],cfg["encoder_depth"])
    block = HierarchicalFusion(64,cfg["dim"],cfg["heads"],cfg["query_counts"])
    head = torch.nn.Linear(64,3)
    opt = torch.optim.AdamW([*enc.parameters(),*block.parameters(),*head.parameters()])
    # Synthetic text states stand in for a frozen decoder. No current label leakage.
    h = torch.randn(*ids.shape,64)
    out,w = block(h,enc(phon,v,m),valid)
    target = v[:,1:,0,0].long()
    keep = m[:,1:,0,0] & valid[:,1:]
    if not keep.any():
        raise ValueError("need a next-token first-character stress label")
    loss = torch.nn.functional.cross_entropy(head(out[:,:-1])[keep],target[keep])
    loss.backward()
    for param in [enc.initial.weight,enc.final.weight,enc.tone.weight,block.gate]:
        assert param.grad is not None and torch.isfinite(param.grad).all() and param.grad.abs().sum()>0
    opt.step()
    print("CPU smoke OK", ids.tolist(), "scale weights",tuple(w.shape),"loss",loss.item())


if __name__ == "__main__":
    main()

