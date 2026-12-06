"""用未见分子的模拟峰表检验：峰位和强度 → 候选 SMILES 排序。

候选集合仅包含测试结构和其参考坐标，候选特征由训练好的正向模型生成。
每个查询的参考模式只能用于构造该查询，不能用于生成候选预测谱。
"""
import argparse, csv, json, time
from pathlib import Path
import numpy as np
import torch
from .model import SpectrumGNN, ModeSetGNN
from .mode_set import predict_modes
from .spectra import broaden, process_curve, match_peaks

def get_peaks(grid,curve,prominence_fraction):
    """统一由展宽后的曲线提峰，强度为峰高。"""
    _,_,peaks=process_curve(grid,curve,prominence=max(float(np.max(curve))*prominence_fraction,1e-12))
    return [{'position':p['position'],'height':p['height']} for p in peaks]

def evaluate_retrieval(records,manifest,checkpoint,out,intensity_weight=.15,element_filter='none',split_name='test',atom_count_filter=False,atom_count_tolerance=0,atom_count_source='oracle'):
    """以全部测试结构作封闭候选集，比较仅峰位及峰位加相对强度。"""
    if not 0<=intensity_weight<=1: raise ValueError('强度权重必须在 0 到 1 之间')
    if element_filter not in ('none','allowed','exact','contains'): raise ValueError('未知元素筛选方式')
    if split_name not in ('validation','test'): raise ValueError('仅支持验证集或测试集')
    if not isinstance(atom_count_tolerance,int) or isinstance(atom_count_tolerance,bool) or atom_count_tolerance<0: raise ValueError('原子数容差必须是非负整数')
    if atom_count_source not in ('oracle','peaks_nonlinear'): raise ValueError('未知原子数估计方法')
    out=Path(out); out.mkdir(parents=True,exist_ok=True); started=time.perf_counter(); torch.set_num_threads(1)
    index={(r['graph']['row'],r['graph']['canonical']):r for r in records}
    test_keys=[(e['row'],e['canonical']) for e in manifest['split'] if e['split']==split_name]
    if len(index)!=len(records) or len(set(test_keys))!=len(test_keys): raise ValueError('数据或划分包含重复的行与结构标识')
    test=[index[key] for key in test_keys]
    if len({r['graph']['canonical'] for r in test})!=len(test): raise ValueError('测试集中存在重复结构，需先按结构聚合')
    cp=torch.load(checkpoint,map_location='cpu',weights_only=True)
    if set(cp['train_structures']) & {r['graph']['canonical'] for r in test}: raise ValueError('候选测试结构与模型训练结构重叠')
    is_mode=cp.get('model_type')=='mode_set'
    model=ModeSetGNN(cp['slots'],cp['hidden'],cp['use_length'],cp.get('num_layers',1)) if is_mode else SpectrumGNN(cp['bins'],cp['hidden'],cp['use_length'],cp.get('num_layers',1))
    model.load_state_dict(cp['state_dict']); model.eval()
    sc=cp['spectrum']; grid=np.arange(sc['min'],sc['max']+sc['step']/2,sc['step']); prominence=manifest['prominence_fraction']; tolerance=manifest['tolerance']
    if manifest['config']['spectrum']!=sc: raise ValueError('检查点与参考谱的预处理网格不一致')
    candidates=[]; queries=[]
    for r in test:
        g=r['graph']
        with torch.no_grad():
            if is_mode:
                modes=predict_modes(model,g,cp['params'],cp['presence_threshold'])
                _,curve=broaden([p['position'] for p in modes],[p['height'] for p in modes],sc)
            else: curve=model(g).numpy()*cp['scale']
        candidates.append({'row':g['row'],'smiles':g['smiles'],'canonical':g['canonical'],'formula':g['formula'],'elements':sorted(set(g['atomic_numbers'])-{1}),'atom_count':len(g['atomic_numbers']),'peaks':get_peaks(grid,curve,prominence)})
        queries.append(get_peaks(grid,np.asarray(r['target']),prominence))
    candidate_path=out/f'{split_name}_candidates.csv'
    with candidate_path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['source_excel_row','smiles','atomic_numbers','coordinates','mapping']); writer.writeheader()
        for r in test:
            g=r['graph']; writer.writerow({'source_excel_row':g['row'],'smiles':g['smiles'],'atomic_numbers':json.dumps(g['input_atomic_numbers']),'coordinates':json.dumps(g['input_coordinates']),'mapping':json.dumps(g['mapping'])})
    with candidate_path.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f); fieldnames=reader.fieldnames; example_rows=[]
        for row in reader:
            example_rows.append(row)
            if len(example_rows)==4: break
    with (out/'example_candidates.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fieldnames); writer.writeheader(); writer.writerows(example_rows)
    if test:
        with (out/'example_query_peaks.csv').open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.writer(f); writer.writerow(['wavenumber','intensity']); writer.writerows((p['position'],p['height']) for p in queries[0])
    conditions=[('position_only',0.),('position_and_intensity',intensity_weight)]; summaries={}; all_results={}
    for name,weight in conditions:
        results=[]; skipped=[]
        for idx,(r,query) in enumerate(zip(test,queries)):
            if not query or not any(p['height']>0 for p in query): skipped.append(r['graph']['row']); continue
            known=set(r['graph']['atomic_numbers'])-{1}
            true_count=len(r['graph']['atomic_numbers'])
            # 将提取到的可见峰数当作完整模式数是刻意设置的反例，而非可靠的化学推断。
            count=true_count if atom_count_source=='oracle' else max(1,int(np.floor((len(query)+6)/3+.5)))
            eligible=[]
            for j,candidate in enumerate(candidates):
                present=set(candidate['elements'])
                if element_filter=='exact' and present!=known: continue
                if element_filter=='allowed' and not present.issubset(known): continue
                if element_filter=='contains' and not known.issubset(present): continue
                if atom_count_filter and abs(candidate['atom_count']-count)>atom_count_tolerance: continue
                eligible.append(j)
            true_in_candidates=idx in eligible
            scores=[]
            for j in eligible:
                candidate=candidates[j]
                match=match_peaks(query,candidate['peaks'],tolerance,[sc['min'],sc['max']],weight)
                scores.append(match['score'])
            correct=scores[eligible.index(idx)] if true_in_candidates else None
            greater=sum(score>correct+1e-12 for score in scores) if true_in_candidates else None
            equal=sum(abs(score-correct)<=1e-12 for score in scores) if true_in_candidates else 0
            best_rank=greater+1 if true_in_candidates else None; worst_rank=greater+equal if true_in_candidates else None
            order=sorted(range(len(scores)),key=lambda j:(-scores[j],candidates[eligible[j]]['canonical']))
            results.append({'query_source_row':r['graph']['row'],'true_smiles':r['graph']['canonical'],'known_heavy_elements':sorted(known),'atom_count_center':count if atom_count_filter else None,'true_atom_count':true_count,'true_candidate_in_filtered_library':true_in_candidates,'candidate_count':len(eligible),'query_peak_count':len(query),'correct_score':correct,'rank_best_tie':best_rank,'rank_worst_tie':worst_rank,'tied_count':equal,
                            'top5':[{'smiles':candidates[eligible[j]]['canonical'],'score':scores[j]} for j in order[:5]]})
            if (idx+1)%50==0: print(f'{name}: {idx+1}/{len(test)} 个查询',flush=True)
        n=len(results)
        if not n: raise ValueError('没有可评估的非空查询')
        ranks=[q['rank_worst_tie'] for q in results if q['rank_worst_tie'] is not None]
        summaries[name]={'queries_evaluated':n,'queries_skipped':len(skipped),'skipped_rows':skipped,'candidate_count':len(candidates),'mean_eligible_candidates':float(np.mean([q['candidate_count'] for q in results])),'median_eligible_candidates':float(np.median([q['candidate_count'] for q in results])),
                         'true_candidate_coverage':len(ranks)/n,'true_candidate_excluded':n-len(ranks),
                         **{f'top{k}_worst_tie':sum(q['rank_worst_tie'] is not None and q['rank_worst_tie']<=k for q in results)/n for k in (1,5,10)},
                         **{f'top{k}_best_tie':sum(q['rank_best_tie'] is not None and q['rank_best_tie']<=k for q in results)/n for k in (1,5,10)},
                         'mrr_worst_tie':float(np.mean([1/q['rank_worst_tie'] if q['rank_worst_tie'] is not None else 0 for q in results])),
                         'median_worst_rank':float(np.median(ranks)) if ranks else None}
        all_results[name]=results
    report={'description':'模拟谐振谱峰查询；候选库是同一分区分子的结构及参考坐标，正确候选保证存在；不等于真实实验谱或开放式生成。',
            'checkpoint':str(checkpoint),'model_type':cp.get('model_type','spectrum'),'layers':cp.get('num_layers',1),'candidate_coordinate_source':'dataset reference geometry','seed':manifest['seed'],'peak_prominence_fraction':prominence,'tolerance_cm1':tolerance,'intensity_weight':intensity_weight,
            'query_source':'held-out harmonic reference spectrum; intensity is peak height','candidate_source':'forward model predictions only; no candidate reference spectra used',
            'split':split_name,'element_filter':element_filter,'known_elements_source':'oracle heavy-element set from true graph; hydrogen excluded; no formula or counts supplied',
            'atom_count_filter':atom_count_filter,'atom_count_tolerance':atom_count_tolerance if atom_count_filter else None,'atom_count_source':atom_count_source if atom_count_filter else None,
            'known_atom_count_source':('oracle total atom count, including hydrogen, from true held-out graph; NOT inferred from observed peaks' if atom_count_source=='oracle' else 'naive counterexample: visible peak count treated as complete nonlinear normal-mode count; may exclude the true structure') if atom_count_filter else None,
            'example_query_source_row':test[0]['graph']['row'] if test else None,'results':summaries,'seconds':time.perf_counter()-started}
    (out/'retrieval_summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'retrieval_details.json').write_text(json.dumps(all_results,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True); return report

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--records',required=True); p.add_argument('--manifest',required=True); p.add_argument('--checkpoint',required=True); p.add_argument('--out',required=True); p.add_argument('--intensity-weight',type=float,default=.15); p.add_argument('--element-filter',choices=['none','allowed','exact','contains'],default='none'); p.add_argument('--split',choices=['validation','test'],default='test'); p.add_argument('--atom-count-filter',action='store_true',help='启用总原子数范围筛选'); p.add_argument('--atom-count-tolerance',type=int,default=0,help='估计中心值左右的原子数容差'); p.add_argument('--atom-count-source',choices=['oracle','peaks_nonlinear'],default='oracle',help='oracle 模拟外部已知真实原子数；peaks_nonlinear 仅作将可见峰数误当模式数的风险对照'); a=p.parse_args()
    records=json.loads(Path(a.records).read_text(encoding='utf-8')); manifest=json.loads(Path(a.manifest).read_text(encoding='utf-8'))
    evaluate_retrieval(records,manifest,a.checkpoint,a.out,a.intensity_weight,a.element_filter,a.split,a.atom_count_filter,a.atom_count_tolerance,a.atom_count_source)
