"""使用新保留分子比较固定基线和所选模型的正向谱峰性能。"""
import argparse, json
from pathlib import Path
import numpy as np
import torch
from .model import ModeSetGNN
from .mode_set import predict_modes
from .spectra import broaden
from .benchmark import common_metrics

def evaluate(records,manifest,checkpoint):
    cp=torch.load(checkpoint,map_location='cpu',weights_only=True)
    model=ModeSetGNN(cp['slots'],cp['hidden'],cp['use_length'],cp.get('num_layers',1)); model.load_state_dict(cp['state_dict']); model.eval()
    lookup={(r['graph']['row'],r['graph']['canonical']):r for r in records}
    test=[lookup[(e['row'],e['canonical'])] for e in manifest['split'] if e['split']=='test']
    if set(cp['train_structures']) & {r['graph']['canonical'] for r in test}: raise ValueError('测试结构和训练结构重叠')
    sc=cp['spectrum']; grid=np.arange(sc['min'],sc['max']+sc['step']/2,sc['step']); details=[]
    for r in test:
        modes=predict_modes(model,r['graph'],cp['params'],cp['presence_threshold'])
        _,curve=broaden([m['position'] for m in modes],[m['height'] for m in modes],sc)
        metric=common_metrics(r['target'],curve,grid,manifest['prominence_fraction'],manifest['tolerance']); metric['row']=r['graph']['row']; details.append(metric)
    tp=sum(d['matched'] for d in details); actual=sum(d['true_peaks'] for d in details); predicted=sum(d['pred_peaks'] for d in details)
    precision=tp/predicted if predicted else 0.; recall=tp/actual if actual else 0.; cosines=[d['cosine'] for d in details if d['cosine'] is not None]
    return {'n':len(details),'reference_peaks':actual,'matched_peaks':tp,'missed_peaks':actual-tp,'extra_peaks':predicted-tp,
            'precision':precision,'recall':recall,'f1':2*precision*recall/(precision+recall) if precision+recall else 0.,
            'mean_cosine':float(np.mean(cosines)) if cosines else None}

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--records',required=True); p.add_argument('--manifest',required=True); p.add_argument('--baseline',required=True); p.add_argument('--selected',required=True); p.add_argument('--out',required=True); a=p.parse_args()
    load=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
    records=load(a.records); manifest=load(a.manifest); torch.set_num_threads(1)
    result={'baseline':evaluate(records,manifest,a.baseline),'selected':evaluate(records,manifest,a.selected),
            'note':'使用同一理论参考网格、相对峰突出度、30 cm⁻¹ 一对一匹配；微平均峰指标与逐分子平均余弦。'}
    Path(a.out).write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(result,ensure_ascii=False,indent=2))
