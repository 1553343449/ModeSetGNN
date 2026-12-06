import json
import pytest
import torch
from src.chem import generate_geometry, build_graph
from src.model import SpectrumGNN
from src.retrieval_test import evaluate_retrieval
from src.spectra import broaden, match_peaks
from src.cli import rank

def test_relative_intensity_affects_score_but_not_position_matching():
    query=[{'position':500,'height':10},{'position':700,'height':1}]
    same=[{'position':500,'height':20},{'position':700,'height':2}]
    reversed_strength=[{'position':500,'height':2},{'position':700,'height':20}]
    assert match_peaks(query,same,30,intensity_weight=.15)['score']>match_peaks(query,reversed_strength,30,intensity_weight=.15)['score']
    assert match_peaks(query,same,30)['score']==match_peaks(query,reversed_strength,30)['score']

def test_retrieval_uses_test_graphs_and_rejects_train_overlap(tmp_path):
    cfg={'min':400,'max':1000,'step':20,'shape':'gaussian','width':20,'scale':1.}
    records=[]
    for row,smiles in enumerate(['C','N','O'],start=2):
        z,x,_=generate_geometry(smiles); g=build_graph(smiles,z,x,list(range(len(z)))); g['row']=row
        _,target=broaden([600,800],[10,3],cfg); records.append({'graph':g,'target':target.tolist()})
    manifest={'seed':42,'split':[{'row':r['graph']['row'],'canonical':r['graph']['canonical'],'split':'test'} for r in records], 'prominence_fraction':.05,'tolerance':30,'config':{'spectrum':cfg}}
    net=SpectrumGNN(len(records[0]['target']),8,True,1)
    cp={'state_dict':net.state_dict(),'model_type':'spectrum','bins':len(records[0]['target']),'hidden':8,'use_length':True,'num_layers':1,'scale':1.,'spectrum':cfg,'train_structures':[]}
    path=tmp_path/'model.pt'; torch.save(cp,path)
    report=evaluate_retrieval(records,manifest,path,tmp_path/'run')
    assert report['results']['position_and_intensity']['queries_evaluated']==3
    assert report['results']['position_and_intensity']['candidate_count']==3
    assert (tmp_path/'run'/'example_query_peaks.csv').exists()
    assert (tmp_path/'run'/'example_candidates.csv').exists()
    assert len(json.loads((tmp_path/'run'/'retrieval_details.json').read_text(encoding='utf-8'))['position_only'])==3
    exact=evaluate_retrieval(records,manifest,path,tmp_path/'exact',element_filter='exact')
    assert exact['results']['position_only']['mean_eligible_candidates']==1
    assert exact['results']['position_only']['top1_worst_tie']==1
    counted=evaluate_retrieval(records,manifest,path,tmp_path/'counted',atom_count_filter=True)
    assert counted['results']['position_only']['mean_eligible_candidates']==1
    assert 'NOT inferred' in counted['known_atom_count_source']
    naive=evaluate_retrieval(records,manifest,path,tmp_path/'naive',atom_count_filter=True,atom_count_source='peaks_nonlinear')
    assert naive['results']['position_only']['true_candidate_coverage']==pytest.approx(1/3)
    assert naive['results']['position_only']['top10_worst_tie']<=1/3+1e-12
    cp['train_structures']=['C']; torch.save(cp,path)
    with pytest.raises(ValueError,match='重叠'): evaluate_retrieval(records,manifest,path,tmp_path/'bad')

def test_rank_requires_intensity_for_weighted_input(tmp_path):
    model=SpectrumGNN(5,8,True)
    cp={'state_dict':model.state_dict(),'bins':5,'hidden':8,'use_length':True,'scale':1.,'spectrum':{'min':400,'max':800,'step':100},'train_structures':[]}
    path=tmp_path/'m.pt'; torch.save(cp,path)
    (tmp_path/'peaks.csv').write_text('wavenumber\n500\n',encoding='utf-8')
    (tmp_path/'candidates.csv').write_text('smiles\nC\n',encoding='utf-8')
    with pytest.raises(ValueError,match='非负强度'):
        rank(tmp_path/'candidates.csv',tmp_path/'peaks.csv',path,{'intensity_weight':.15},tmp_path/'out')

def test_rank_exact_and_allowed_heavy_elements(tmp_path):
    model=SpectrumGNN(5,8,True)
    cp={'state_dict':model.state_dict(),'bins':5,'hidden':8,'use_length':True,'scale':1.,'spectrum':{'min':400,'max':800,'step':100},'train_structures':[]}
    path=tmp_path/'m.pt'; torch.save(cp,path)
    (tmp_path/'peaks.csv').write_text('wavenumber\n500\n',encoding='utf-8')
    (tmp_path/'candidates.csv').write_text('smiles\nC\nN\nCO\n',encoding='utf-8')
    cfg={'known_heavy_elements':[6,8],'element_filter':'exact','seed':42,'predicted_prominence_fraction':.05,'tolerance':30}
    result=rank(tmp_path/'candidates.csv',tmp_path/'peaks.csv',path,cfg,tmp_path/'exact')
    assert [r['canonical'] for r in result['results']]==['CO']
    cfg['element_filter']='allowed'
    result=rank(tmp_path/'candidates.csv',tmp_path/'peaks.csv',path,cfg,tmp_path/'allowed')
    assert {r['canonical'] for r in result['results']}=={'C','CO'}
    cfg['element_filter']='contains'; cfg['known_heavy_elements']=[6]
    result=rank(tmp_path/'candidates.csv',tmp_path/'peaks.csv',path,cfg,tmp_path/'contains')
    assert {r['canonical'] for r in result['results']}=={'C','CO'}
    cfg['atom_count']=5
    result=rank(tmp_path/'candidates.csv',tmp_path/'peaks.csv',path,cfg,tmp_path/'atom_count')
    assert [r['canonical'] for r in result['results']]==['C']
    saved=json.loads((tmp_path/'atom_count'/'ranking.json').read_text(encoding='utf-8'))
    assert saved['atom_count_including_hydrogen']==5
    cfg['atom_tolerance']=1
    result=rank(tmp_path/'candidates.csv',tmp_path/'peaks.csv',path,cfg,tmp_path/'atom_range')
    assert {r['canonical'] for r in result['results']}=={'C','CO'}
    saved=json.loads((tmp_path/'atom_range'/'ranking.json').read_text(encoding='utf-8'))
    assert saved['atom_count_range_including_hydrogen']==[4,6]
    assert (tmp_path/'atom_range'/'personalized_candidates.csv').exists()
    cfg.pop('atom_tolerance')
    cfg['atom_count']=0
    with pytest.raises(ValueError,match='总原子数'):
        rank(tmp_path/'candidates.csv',tmp_path/'peaks.csv',path,cfg,tmp_path/'invalid_count')
    cfg.pop('atom_count'); cfg['estimate_atoms_from_peaks']=True; cfg['assumed_geometry']='nonlinear'; cfg['atom_tolerance']=2
    result=rank(tmp_path/'candidates.csv',tmp_path/'peaks.csv',path,cfg,tmp_path/'peak_estimate')
    assert not result['results'] and '可能排除真实结构' in result['warning']
    saved=json.loads((tmp_path/'peak_estimate'/'ranking.json').read_text(encoding='utf-8'))
    assert saved['peak_count_heuristic']['observed_peak_count']==1 and saved['atom_count_range_including_hydrogen']==[1,4]
