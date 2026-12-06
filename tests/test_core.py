import numpy as np
import pytest
import torch
from src.chem import build_graph, generate_geometry
from src.model import SpectrumGNN
from src.spectra import broaden, process_curve, match_peaks

def graph(s):
    z,x,_=generate_geometry(s); return build_graph(s,z,x,list(range(len(z))))

def test_methane_and_permutation():
    g=graph('C'); assert len(g['atomic_numbers'])==5 and len(g['edges'])==4
    for i,j,_,d in g['edges']: assert d==pytest.approx(np.linalg.norm(np.array(g['coordinates'][i])-g['coordinates'][j]))
    z,x,_=generate_geometry('CO'); order=list(reversed(range(len(z))))
    g=build_graph('CO',[z[i] for i in order],[x[i] for i in order]); assert g['mapping_type']=='geometry_graph'
    with pytest.raises(ValueError): build_graph('CO',z,[x[i] for i in order],list(range(len(z))))

def test_double_and_invalid():
    g=graph('C=C'); assert any(e[2]=='DOUBLE' for e in g['edges'])
    with pytest.raises(ValueError): build_graph('?',[],[])
    with pytest.raises(ValueError): build_graph('C',[6],[[0,0,0]])
    with pytest.raises(ValueError): build_graph('C',[6,1,1,1,1],[[float('nan'),0,0]]*5)
    with pytest.raises(ValueError): broaden([1,2],[1],{'min':0,'max':3,'step':1,'width':1,'shape':'gaussian'})

def test_model_reads_lengths():
    a=graph('C'); b=graph('CO'); torch.manual_seed(1)
    m=SpectrumGNN(20,16,True); out=m(a); assert out.shape==(20,) and m(b).shape==(20,)
    changed=dict(a,edges=[(i,j,t,d*1.2) for i,j,t,d in a['edges']]); assert not torch.allclose(out,m(changed))
    m=SpectrumGNN(20,16,False); assert torch.allclose(m(a),m(changed))

def test_spectra_and_matching():
    x=np.arange(400,1000,1); y=np.exp(-((x-700)/10)**2)
    _,_,p=process_curve(x,y,prominence=.1); assert p[0]['position']==700
    _,y2,_=process_curve([1,2,3],[100,10,100],kind='percent',prominence=.1); assert y2[1]==pytest.approx(1)
    with pytest.raises(ValueError): process_curve([1,2,3],[100,0,100],kind='percent')
    r=match_peaks([{'position':700},{'position':705},{'position':2000}],[{'position':702},{'position':900}],30,[400,1000]); assert len(r['matches'])==1 and len(r['unmatched_experimental'])==1 and len(r['unmatched_predicted'])==1

def test_end_to_end(tmp_path):
    from src.pipeline import train_compare
    from src.cli import rank
    records=[]
    for i,s in enumerate(['C','N','O','CC']):
        g=graph(s); g['row']=i+2
        records.append({'graph':g,'target':[0.,1.,0.,0.,.5,0.,0.]})
    cfg={'seed':42,'hidden':8,'learning_rate':.001,'epochs':1,'batch_size':2,'tolerance':30,'spectrum':{'min':400,'max':1000,'step':100,'width':20,'shape':'gaussian'},'predicted_prominence_fraction':.05,'measurement_range':[400,1000],'low_score_threshold':1.1}
    train_compare(records,cfg,tmp_path)
    (tmp_path/'c.csv').write_text('smiles\nC\nN\n',encoding='utf-8')
    (tmp_path/'e.csv').write_text('wavenumber\n500\n',encoding='utf-8')
    result=rank(tmp_path/'c.csv',tmp_path/'e.csv',tmp_path/'length.pt',cfg,tmp_path/'rank')
    assert len(result['results'])==2 and result['warning']=='当前候选可能均不匹配'
