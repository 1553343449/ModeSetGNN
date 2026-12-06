import torch
from src.chem import build_graph, generate_geometry
from src.tune_modes import train_trial

def test_trial_trains_only_train_split_and_saves_configuration(tmp_path):
    records=[]
    for row,smiles in enumerate(['C','N','O'],start=2):
        z,coords,_=generate_geometry(smiles); graph=build_graph(smiles,z,coords,list(range(len(z)))); graph['row']=row
        records.append({'graph':graph,'frequency':[500.,800.],'intensity':[0.,2.]})
    # 测试标签故意无效，训练与验证不能读取它。
    records[2]['frequency']=[1.]*20
    config={'seed':42,'learning_rate':.001,'batch_size':2,'spectrum':{'min':400,'max':1000,'step':100,'width':20,'shape':'gaussian'},'mode_set':{'presence_threshold':.5}}
    manifest={'seed':42,'slots':4,'config':config,'mode_params':{'frequency_scale':1000.,'intensity_scale':2.,'frequency_weight':1.,'intensity_weight':.1,'presence_weight':.2},
              'split':[{'row':r['graph']['row'],'canonical':r['graph']['canonical'],'split':s} for r,s in zip(records,['train','validation','test'])]}
    stats=train_trial(records,manifest,8,2,tmp_path,epochs=1,patience=1)
    cp=torch.load(tmp_path/'model.pt',weights_only=True)
    assert stats['epochs_run']==1 and cp['num_layers']==2 and cp['hidden']==8
    assert cp['train_structures']==['C']
