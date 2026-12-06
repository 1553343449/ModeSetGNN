import json
import numpy as np
import pytest
import torch
from src.mode_set import set_loss, train_modes, predict_modes
from src.chem import build_graph, generate_geometry
from src.cli import rank
from src.model import ModeSetGNN

def test_two_hops_change_node_only_after_second_layer():
    graph={'atomic_numbers':[6,6,6],'edges':[(0,1,'SINGLE',1.4),(1,2,'SINGLE',1.4)]}
    changed={'atomic_numbers':[6,6,7],'edges':graph['edges']}
    for layers in (1,2):
        model=ModeSetGNN(4,8,True,layers)
        with torch.no_grad():
            for param in model.parameters(): param.fill_(0.1)
            model.atom.weight[7].fill_(1.)
        a=model.encode_nodes(graph)[0]; b=model.encode_nodes(changed)[0]
        if layers==1: assert torch.allclose(a,b)
        else: assert not torch.allclose(a,b)

def test_legacy_one_layer_weights_load():
    legacy=ModeSetGNN(4,8,True)
    restored=ModeSetGNN(4,8,True,num_layers=1)
    restored.load_state_dict(legacy.state_dict(),strict=True)
    with pytest.raises(ValueError): ModeSetGNN(4,8,True,num_layers=0)

def test_assignment_is_permutation_invariant_and_preserves_zero_degeneracy():
    params={'frequency_scale':1000.,'intensity_scale':2.,'frequency_weight':1.,'intensity_weight':.1,'presence_weight':.2}
    f=torch.tensor([1.,1.,2.,3.],requires_grad=True); a=torch.tensor([0.01,.5,.2,.8],requires_grad=True); p=torch.tensor([2.,2.,2.,-2.],requires_grad=True)
    loss,parts=set_loss((f,a,p),[1000,1000,2000],[0.,np.expm1(1),np.expm1(.4)],params)
    other,_=set_loss((f,a,p),[2000,1000,1000],[np.expm1(.4),0.,np.expm1(1)],params)
    assert loss.item()==pytest.approx(other.item())
    assert parts['intensity_loss']>=0
    loss.backward(); assert torch.isfinite(f.grad).all() and torch.isfinite(a.grad).all()
    with pytest.raises(ValueError): set_loss((f,a,p),[1,2,3,4,5],[0]*5,params)

def test_zero_intensity_weight_removes_intensity_gradient():
    params={'frequency_scale':1000.,'intensity_scale':1.,'frequency_weight':1.,'intensity_weight':0.,'presence_weight':.2}
    f=torch.tensor([1.,2.],requires_grad=True); a=torch.tensor([.3,.4],requires_grad=True); p=torch.tensor([0.,0.],requires_grad=True)
    loss,_=set_loss((f,a,p),[1000.],[0.],params); loss.backward(); assert torch.equal(a.grad,torch.zeros_like(a))

def test_mode_training_and_rank(tmp_path):
    records=[]
    for n,s in enumerate(['C','N','O','CC']):
        z,x,_=generate_geometry(s); g=build_graph(s,z,x,list(range(len(z)))); g['row']=n+2
        records.append({'graph':g,'frequency':[500.,500.,800.], 'intensity':[0.,2.,10.]})
    cfg={'seed':42,'hidden':8,'learning_rate':.001,'epochs':1,'batch_size':2,'tolerance':30,'spectrum':{'min':400,'max':1000,'step':100,'width':20,'shape':'gaussian'},'measurement_range':[400,1000],'low_score_threshold':1.1,'mode_set':{'slots':4,'frequency_scale':1000.,'frequency_weight':1.,'intensity_weight':.1,'presence_weight':.2,'presence_threshold':0.,'minimum_predicted_intensity':0.}}
    cfg['mode_set']['num_layers']=2
    result=train_modes(records,cfg,tmp_path); assert len(result['length']['test'])==1
    (tmp_path/'c.csv').write_text('smiles\nC\n',encoding='utf-8'); (tmp_path/'e.csv').write_text('wavenumber\n500\n',encoding='utf-8')
    ranked=rank(tmp_path/'c.csv',tmp_path/'e.csv',tmp_path/'length.pt',cfg,tmp_path/'rank')
    assert len(ranked['results'][0]['predicted_modes'])==4 and ranked['warning']
    assert json.loads((tmp_path/'split.json').read_text(encoding='utf-8'))['seed']==42
    assert torch.load(tmp_path/'length.pt',weights_only=True)['num_layers']==2
