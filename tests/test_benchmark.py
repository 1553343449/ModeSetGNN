import numpy as np
import pytest
from src.benchmark import common_metrics
from src.model import SpectrumGNN
from src.spectra import broaden
from src.chem import generate_geometry
from src.pipeline import prepare
import pandas as pd

def test_common_metrics_on_identical_spectrum_and_missing_peak():
    config={'min':400,'max':1000,'step':5,'width':12,'shape':'gaussian'}
    grid,truth=broaden([600,800],[1,1],config)
    _,pred=broaden([600],[1],config)
    equal=common_metrics(truth,truth,grid,.05,30)
    assert equal['true_peaks']==2 and equal['matched']==2 and equal['cosine']==pytest.approx(1.)
    missed=common_metrics(truth,pred,grid,.05,30)
    assert missed['matched']==1 and missed['missed']==1 and missed['extra']==0

def test_multilayer_spectrum_checkpoint_roundtrip():
    graph={'atomic_numbers':[6,6,8],'edges':[(0,1,'SINGLE',1.5),(1,2,'SINGLE',1.4)]}
    for layers in (1,2,3):
        model=SpectrumGNN(20,8,True,layers)
        restored=SpectrumGNN(20,8,True,layers)
        restored.load_state_dict(model.state_dict())
        assert model(graph).shape==(20,)

def test_preparation_keeps_original_excel_row(tmp_path):
    z,coords,_=generate_geometry('C')
    pd.DataFrame([{'source_excel_row':1033,'smiles':'C','numbers':str(z),'coordinates':str(coords),'frequency':'[1000]', 'intensity':'[1]'}]).to_csv(tmp_path/'sample.csv',index=False)
    cfg={'columns':{'smiles':'smiles','numbers':'numbers','coordinates':'coordinates','frequency':'frequency','intensity':'intensity'},'spectrum':{'min':400,'max':1200,'step':20,'shape':'gaussian','width':20}}
    records,stats=prepare(tmp_path/'sample.csv',cfg,tmp_path/'prepared')
    assert stats['included']==1 and records[0]['graph']['row']==1033
