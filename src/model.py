"""边条件消息传递；之后的网络仅为输出读出。"""
import torch
from torch import nn
import torch.nn.functional as F

class SpectrumGNN(nn.Module):
    def __init__(self, bins, hidden=32, use_length=True, num_layers=1):
        super().__init__(); self.use_length=use_length
        if not isinstance(num_layers,int) or isinstance(num_layers,bool) or num_layers<1: raise ValueError('消息传递层数必须为正整数')
        self.num_layers=num_layers
        self.atom=nn.Embedding(10,hidden); self.bond=nn.Embedding(5,8)
        self.message=nn.Sequential(nn.Linear(hidden+8+int(use_length),hidden),nn.ReLU(),nn.Linear(hidden,hidden))
        self.update=nn.Linear(hidden*2,hidden)
        self.readout=nn.Sequential(nn.Linear(hidden,hidden),nn.ReLU(),nn.Linear(hidden,bins))
        self.extra_layers=nn.ModuleList([nn.ModuleDict({
            'message':nn.Sequential(nn.Linear(hidden+8+int(use_length),hidden),nn.ReLU(),nn.Linear(hidden,hidden)),
            'node_update':nn.Linear(hidden*2,hidden)}) for _ in range(num_layers-1)])
    def encode_nodes(self,graph):
        device=self.atom.weight.device
        z=torch.tensor(graph['atomic_numbers'],dtype=torch.long,device=device); h=self.atom(z)
        edges=graph['edges']
        if edges:
            src=[]; dst=[]; types=[]; lengths=[]; bond_types={'SINGLE':0,'DOUBLE':1,'TRIPLE':2,'AROMATIC':3}
            for i,j,t,l in edges:
                for a,b in ((i,j),(j,i)):
                    src.append(a); dst.append(b); types.append(bond_types.get(t,4)); lengths.append(l)
            bond=self.bond(torch.tensor(types,device=device))
            length=torch.tensor(lengths,dtype=h.dtype,device=device).unsqueeze(1)
            dst=torch.tensor(dst,device=device)
        layers=[(self.message,self.update)]+[(layer['message'],layer['node_update']) for layer in self.extra_layers]
        for message,update in layers:
            agg=torch.zeros_like(h)
            if edges:
                features=[h[src],bond]
                if self.use_length: features.append(length)
                msg=message(torch.cat(features,dim=1)); agg.index_add_(0,dst,msg)
            h=F.relu(update(torch.cat([h,agg],dim=1)))
        return h
    def encode(self,graph):
        return self.encode_nodes(graph).mean(dim=0)
    def forward(self,graph):
        return F.softplus(self.readout(self.encode(graph)))

class ModeSetGNN(SpectrumGNN):
    """GNN 输出无序模式集合；每个位置输出频率、强度及有效性。"""
    def __init__(self, slots, hidden=32, use_length=True, num_layers=1):
        super().__init__(1, hidden, use_length, num_layers)
        self.readout=nn.Sequential(nn.Linear(hidden,hidden),nn.ReLU(),nn.Linear(hidden,slots*3))
        self.slots=slots
    def forward(self, graph):
        out=self.readout(self.encode(graph)).reshape(self.slots,3)
        # 频率不加正值约束，保留虚频（负值）的表达能力。
        return out[:,0], F.softplus(out[:,1]), out[:,2]
