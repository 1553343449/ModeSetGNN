import csv, json
import pytest
import torch
from src.chem import build_graph, generate_geometry
from src.cli import rank
from src.direct_mode_test import run
from src.direct_modes import infer_atom_centers
from src.model import ModeSetGNN
from src.pipeline import prepare
import pandas as pd

def test_infer_full_mode_count_requires_consistent_geometry():
    assert infer_atom_centers(18,'nonlinear')==[8]
    assert infer_atom_centers(4,'linear')==[3]
    assert infer_atom_centers(18,'unknown')==[8]
    with pytest.raises(ValueError): infer_atom_centers(18,'linear')
    with pytest.raises(ValueError): infer_atom_centers(2,'unknown')

def fixture_data(tmp_path):
    records=[]
    for row,smiles in enumerate(['C','N','O'],2):
        z,xyz,_=generate_geometry(smiles); graph=build_graph(smiles,z,xyz,list(range(len(z)))); graph['row']=row
        n=3*len(z)-6; f=[-50.,500.,500.,5000.,*range(600,600+max(n-4,0))][:n]; a=[0.]+[1.]*(n-1)
        records.append({'graph':graph,'frequency':f,'intensity':a})
    model=ModeSetGNN(12,8,True,1)
    cp={'model_type':'mode_set','state_dict':model.state_dict(),'slots':12,'hidden':8,'use_length':True,'num_layers':1,
        'params':{'frequency_scale':1000.,'intensity_scale':1.},'presence_threshold':0.,
        'spectrum':{'min':400,'max':1000,'step':20},'train_structures':[]}
    path=tmp_path/'model.pt'; torch.save(cp,path)
    manifest={'split':[{'row':r['graph']['row'],'canonical':r['graph']['canonical'],'split':'test'} for r in records]}
    return records,manifest,path

def test_direct_retrieval_preserves_raw_modes(tmp_path):
    records,manifest,path=fixture_data(tmp_path)
    report=run(records,manifest,path,tmp_path/'direct')
    assert report['test_size']==3 and report['results']['elements_n_pm1']['true_candidate_coverage']==1
    rows=list(csv.DictReader((tmp_path/'direct'/'example_query_modes.csv').open(encoding='utf-8-sig')))
    assert len(rows)==9 and float(rows[0]['wavenumber'])==-50 and float(rows[0]['intensity'])==0
    details=json.loads((tmp_path/'direct'/'details.json').read_text(encoding='utf-8'))
    assert details['elements_n_pm1'][0]['query_mode_count']==9 and details['elements_n_pm1'][0]['zero_intensity_modes']==1

def test_modes_only_preparation_does_not_broaden(tmp_path,monkeypatch):
    z,coords,_=generate_geometry('C')
    pd.DataFrame([{'smiles':'C','numbers':str(z),'coordinates':str(coords),'frequency':'[-50, 500, 500]', 'intensity':'[0, 1, 2]'}]).to_csv(tmp_path/'raw.csv',index=False)
    cfg={'columns':{'smiles':'smiles','numbers':'numbers','coordinates':'coordinates','frequency':'frequency','intensity':'intensity'}}
    def forbidden(*args,**kwargs): raise AssertionError('只处理模式时不能展宽')
    monkeypatch.setattr('src.pipeline.broaden',forbidden)
    records,stats=prepare(tmp_path/'raw.csv',cfg,tmp_path/'prepared',modes_only=True)
    assert stats['included']==1 and 'target' not in records[0]
    assert records[0]['frequency']==[-50.,500.,500.] and records[0]['intensity']==[0.,1.,2.]

def test_direct_rank_never_broadens_or_discards_out_of_range(tmp_path,monkeypatch):
    records,_,checkpoint=fixture_data(tmp_path); r=records[0]
    with (tmp_path/'q.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f); writer.writerow(['wavenumber','intensity']); writer.writerows(zip(r['frequency'],r['intensity']))
    (tmp_path/'c.csv').write_text('smiles\nC\nN\nO\n',encoding='utf-8')
    def forbidden(*args,**kwargs): raise AssertionError('直接模式路径不能展宽或提峰')
    monkeypatch.setattr('src.cli.broaden',forbidden); monkeypatch.setattr('src.cli.process_curve',forbidden)
    cfg={'direct_modes':True,'infer_atoms_from_complete_modes':True,'complete_mode_geometry':'nonlinear','atom_tolerance':1,
         'measurement_range':[400,1000],'intensity_weight':.15,'seed':42,'tolerance':30}
    result=rank(tmp_path/'c.csv',tmp_path/'q.csv',checkpoint,cfg,tmp_path/'rank')
    assert {r['canonical'] for r in result['results']}=={'C','N'}
    output=json.loads((tmp_path/'rank'/'ranking.json').read_text(encoding='utf-8'))
    assert output['atom_count_range_including_hydrogen']==[4,6] and output['complete_mode_count_estimate']['mode_count']==9
    for entry in result['results']:
        assert len(entry['matches'])+len(entry['unmatched_experimental'])==9
