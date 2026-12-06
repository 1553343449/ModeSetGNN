"""不展宽、不提峰：完整原始谐振模式 → 个性化候选 SMILES。"""
import argparse, csv, json, time
from pathlib import Path
import numpy as np
import torch
from .direct_modes import infer_atom_centers
from .model import ModeSetGNN
from .mode_set import predict_modes
from .spectra import match_peaks

def run(records,manifest,checkpoint,out,geometry='nonlinear',intensity_weight=.15,tolerance=30):
    """候选仅使用模型直接预测的模式；查询完整保留原始模式。"""
    if not 0<=intensity_weight<=1 or tolerance<=0: raise ValueError('匹配参数无效')
    out=Path(out); out.mkdir(parents=True,exist_ok=True); torch.set_num_threads(1); start=time.perf_counter()
    lookup={(r['graph']['row'],r['graph']['canonical']):r for r in records}
    keys=[(e['row'],e['canonical']) for e in manifest['split'] if e['split']=='test']
    if len(lookup)!=len(records) or len(keys)!=len(set(keys)): raise ValueError('结构记录重复')
    test=[lookup[k] for k in keys]
    if len({r['graph']['canonical'] for r in test})!=len(test): raise ValueError('候选存在重复结构')
    cp=torch.load(checkpoint,map_location='cpu',weights_only=True)
    if cp.get('model_type')!='mode_set': raise ValueError('直接模式测试需要模式集合模型')
    if set(cp['train_structures']) & {r['graph']['canonical'] for r in test}: raise ValueError('训练结构与测试重叠')
    model=ModeSetGNN(cp['slots'],cp['hidden'],cp['use_length'],cp.get('num_layers',1)); model.load_state_dict(cp['state_dict']); model.eval()
    candidates=[]; queries=[]; incompatible=[]
    for r in test:
        f=np.asarray(r['frequency'],dtype=float); a=np.asarray(r['intensity'],dtype=float)
        if f.ndim!=1 or f.shape!=a.shape or not len(f) or not np.isfinite(f).all() or not np.isfinite(a).all() or (a<0).any(): raise ValueError('原始模式列表无效')
        query=[{'position':float(x),'height':float(y)} for x,y in zip(f,a)]
        try: centers=infer_atom_centers(len(query),geometry)
        except ValueError: centers=[]; incompatible.append(r['graph']['row'])
        g=r['graph']; queries.append({'peaks':query,'centers':centers})
        candidates.append({'row':g['row'],'smiles':g['canonical'],'formula':g['formula'],'elements':set(g['atomic_numbers'])-{1},'atom_count':len(g['atomic_numbers']),'modes':predict_modes(model,g,cp['params'],cp['presence_threshold'])})
    with (out/'test_candidates.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['source_excel_row','smiles','atomic_numbers','coordinates','mapping']); writer.writeheader()
        for r in test:
            g=r['graph']; writer.writerow({'source_excel_row':g['row'],'smiles':g['smiles'],'atomic_numbers':json.dumps(g['input_atomic_numbers']),'coordinates':json.dumps(g['input_coordinates']),'mapping':json.dumps(g['mapping'])})
    with (out/'test_candidates.csv').open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f); fields=reader.fieldnames; example=[]
        for row in reader:
            example.append(row)
            if len(example)==4: break
    with (out/'example_candidates.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader(); writer.writerows(example)
    with (out/'example_query_modes.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f); writer.writerow(['wavenumber','intensity']); writer.writerows((p['position'],p['height']) for p in queries[0]['peaks'])
    output={name:[] for name in ('elements_only','elements_n_pm1','elements_n_pm2')}
    for idx,(r,q) in enumerate(zip(test,queries)):
        known=candidates[idx]['elements']; query=q['peaks']
        # 全零强度无相对强度信息，保留模式并仅按位置计分。
        weight=intensity_weight if any(p['height']>0 for p in query) else 0.
        element_ids=[j for j,c in enumerate(candidates) if c['elements']==known]
        scores={j:match_peaks(query,candidates[j]['modes'],tolerance,None,weight)['score'] for j in element_ids}
        for name,width in (('elements_only',None),('elements_n_pm1',1),('elements_n_pm2',2)):
            ids=[j for j in element_ids if width is None or any(abs(candidates[j]['atom_count']-n)<=width for n in q['centers'])]
            contained=idx in ids; correct=scores[idx] if contained else None
            greater=sum(scores[j]>correct+1e-12 for j in ids) if contained else None
            tied=sum(abs(scores[j]-correct)<=1e-12 for j in ids) if contained else 0
            best=greater+1 if contained else None; worst=greater+tied if contained else None
            order=sorted(ids,key=lambda j:(-scores[j],candidates[j]['smiles']))
            output[name].append({'source_excel_row':r['graph']['row'],'true_smiles':r['graph']['canonical'],'query_mode_count':len(query),
                                 'zero_intensity_modes':sum(p['height']==0 for p in query),'atom_centers_from_complete_mode_count':q['centers'],
                                 'true_atom_count_for_audit':candidates[idx]['atom_count'],'candidate_count':len(ids),'true_in_candidates':contained,
                                 'rank_best_tie':best,'rank_worst_tie':worst,'correct_score':correct,
                                 'top5':[{'smiles':candidates[j]['smiles'],'score':scores[j]} for j in order[:5]]})
        if (idx+1)%50==0: print(f'直接模式查询 {idx+1}/{len(test)}',flush=True)
    summary={}
    for name,details in output.items():
        n=len(details); present=sum(d['true_in_candidates'] for d in details)
        summary[name]={'queries':n,'mean_candidate_count':float(np.mean([d['candidate_count'] for d in details])),
                       'true_candidate_coverage':present/n,'true_candidate_excluded':n-present,
                       **{f'top{k}':sum(d['rank_worst_tie'] is not None and d['rank_worst_tie']<=k for d in details)/n for k in (1,5,10)},
                       'mrr':float(np.mean([1/d['rank_worst_tie'] if d['rank_worst_tie'] else 0 for d in details]))}
    report={'query':'raw complete harmonic frequency/intensity list, including zero intensity, duplicates and all frequencies',
            'candidate':'predicted harmonic modes directly, no broadening, no peak extraction',
            'element_info':'oracle exact heavy-element set from true held-out structure, hydrogen excluded',
            'atom_count':'inferred from user-declared complete mode count and assumed geometry; total atoms include hydrogen',
            'geometry_assumption':geometry,'incompatible_mode_counts':incompatible,'tolerance_cm1':tolerance,'intensity_weight':intensity_weight,
            'checkpoint':str(checkpoint),'test_size':len(test),'results':summary,'seconds':time.perf_counter()-start,
            'limitation':'closed candidate pool always initially contains true structure; reference geometries supplied; prior test set previously inspected; theoretical query not experimental'}
    (out/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'details.json').write_text(json.dumps(output,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True); return report

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--records',required=True); p.add_argument('--manifest',required=True); p.add_argument('--checkpoint',required=True); p.add_argument('--out',required=True); p.add_argument('--geometry',choices=['nonlinear','linear','unknown'],default='nonlinear'); p.add_argument('--intensity-weight',type=float,default=.15); p.add_argument('--tolerance',type=float,default=30.); a=p.parse_args()
    load=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
    run(load(a.records),load(a.manifest),a.checkpoint,a.out,a.geometry,a.intensity_weight,a.tolerance)
