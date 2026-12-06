"""命令行入口：prepare、train 和 rank。"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .chem import build_graph, generate_geometry, smiles_mol
from .pipeline import prepare, train_compare, read_table
from .model import SpectrumGNN, ModeSetGNN
from .mode_set import train_modes, predict_modes
from .spectra import process_curve, match_peaks, broaden
from .direct_modes import infer_atom_centers

def rank(candidates,experiment,checkpoint,cfg,out,curve=False,kind='absorbance',xcol='wavenumber',ycol='intensity',resolved_modes=False):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    cp=torch.load(checkpoint,map_location='cpu',weights_only=True)
    is_mode=cp.get('model_type')=='mode_set'
    direct=cfg.get('direct_modes',False)
    if direct and (not is_mode or curve or resolved_modes): raise ValueError('直接模式匹配要求集合模型和模式表，不允许曲线输入或展宽')
    model=ModeSetGNN(cp['slots'],cp['hidden'],cp['use_length'],cp.get('num_layers',1)) if is_mode else SpectrumGNN(cp['bins'],cp['hidden'],cp['use_length'],cp.get('num_layers',1))
    model.load_state_dict(cp['state_dict']); model.eval()
    e=read_table(experiment)
    if curve:
        x,y,ep=process_curve(e[xcol].to_numpy(),e[ycol].to_numpy(),kind=kind,baseline=cfg.get('baseline',False),smooth=cfg.get('smooth',0),prominence=cfg['experimental_prominence'])
        pd.DataFrame({'wavenumber':x,'absorbance':y}).to_csv(out/'processed_curve.csv',index=False)
        plt.figure(); plt.plot(x,y); plt.scatter([p['position'] for p in ep],[p['height'] for p in ep]); plt.savefig(out/'experimental_peaks.png'); plt.close()
    else:
        positions=pd.to_numeric(e[xcol],errors='raise').to_numpy(dtype=float)
        if not np.all(np.isfinite(positions)): raise ValueError('峰位包含非有限数值')
        ep=[{'position':float(v)} for v in positions]
        if ycol in e.columns:
            heights=pd.to_numeric(e[ycol],errors='raise').to_numpy(dtype=float)
            if not np.all(np.isfinite(heights)): raise ValueError('峰强包含非有限数值')
            for p,h in zip(ep,heights): p['height']=float(h)
    pd.DataFrame(ep).to_csv(out/'experimental_peaks.csv',index=False)
    if not ep: raise ValueError('输入中没有可用谱峰')
    if direct and not all('height' in p and np.isfinite(p['height']) and p['height']>=0 for p in ep):
        raise ValueError('直接模式匹配需要所有模式提供非负强度')
    if cfg.get('intensity_weight',0):
        if not all('height' in p and np.isfinite(p['height']) and p['height']>=0 for p in ep) or not any(p['height']>0 for p in ep):
            raise ValueError('启用强度匹配需要每个峰均有非负强度，且至少一个强度大于零')
    heuristic=cfg.get('estimate_atoms_from_peaks',False)
    complete=cfg.get('infer_atoms_from_complete_modes',False)
    if complete and (not direct or heuristic): raise ValueError('完整模式数推断必须使用直接模式匹配，不能与可见峰启发式同时使用')
    if (heuristic or complete) and any(cfg.get(k) is not None for k in ('atom_count','atom_min','atom_max')): raise ValueError('模式数估计不可与手动原子数或范围同时使用')
    if cfg.get('atom_count') is not None and (isinstance(cfg['atom_count'],bool) or not isinstance(cfg['atom_count'],int) or cfg['atom_count']<1):
        raise ValueError('总原子数必须是正整数，包括显式氢')
    tolerance=cfg.get('atom_tolerance',0)
    if not isinstance(tolerance,int) or isinstance(tolerance,bool) or tolerance<0: raise ValueError('原子数容差必须是非负整数')
    if cfg.get('atom_count') is not None and (cfg.get('atom_min') is not None or cfg.get('atom_max') is not None): raise ValueError('不能同时指定原子数中心和上下限')
    if cfg.get('atom_count') is None and tolerance and not heuristic and not complete: raise ValueError('指定原子数容差需要提供中心值')
    atom_min=max(1,cfg['atom_count']-tolerance) if cfg.get('atom_count') is not None else cfg.get('atom_min')
    atom_max=cfg['atom_count']+tolerance if cfg.get('atom_count') is not None else cfg.get('atom_max')
    peak_estimate=None
    mode_estimate=None
    if complete:
        shape=cfg.get('complete_mode_geometry','unknown')
        centers=infer_atom_centers(len(ep),shape)
        atom_min=max(1,min(centers)-tolerance); atom_max=max(centers)+tolerance
        mode_estimate={'mode_count':len(ep),'assumed_geometry':shape,'estimated_centers':centers,'tolerance':tolerance,'warning':'仅当列表完整保留所有理论模式、简并及零强度时适用。'}
    if heuristic:
        measurement=cfg.get('measurement_range')
        peak_count=sum(measurement is None or measurement[0]<=p['position']<=measurement[1] for p in ep)
        if not peak_count: raise ValueError('有效测量范围内没有谱峰，无法进行峰数估计')
        shape=cfg.get('assumed_geometry','unknown')
        if shape not in ('linear','nonlinear','unknown'): raise ValueError('未知几何假设')
        offsets=([5] if shape=='linear' else [6] if shape=='nonlinear' else [5,6])
        centers=[max(1,int(np.floor((peak_count+offset)/3+.5))) for offset in offsets]
        atom_min=max(1,min(centers)-tolerance); atom_max=max(centers)+tolerance
        peak_estimate={'observed_peak_count':peak_count,'assumed_geometry':shape,'estimated_centers':centers,'tolerance':tolerance,'warning':'可见峰不等于完整振动模式；此启发式范围可能排除真实结构。'}
    if any(v is not None and (isinstance(v,bool) or not isinstance(v,int) or v<1) for v in (atom_min,atom_max)) or (atom_min is not None and atom_max is not None and atom_min>atom_max):
        raise ValueError('原子数范围无效，必须为正整数且下限不大于上限')
    cs=read_table(candidates); sc=cp['spectrum']; grid=np.arange(sc['min'],sc['max']+sc['step']/2,sc['step']); results=[]; accepted_indices=[]
    for i,row in cs.iterrows():
        entry={'row':int(i)+2,'smiles':str(row['smiles'])}
        try:
            if cfg.get('known_heavy_elements') or atom_min is not None or atom_max is not None:
                mol=smiles_mol(row['smiles'])
                present={a.GetAtomicNum() for a in mol.GetAtoms()}-{1}
                if cfg.get('known_heavy_elements'):
                    known=set(cfg['known_heavy_elements']); mode=cfg.get('element_filter','exact')
                    if mode=='exact' and present!=known: continue
                    if mode=='allowed' and not present.issubset(known): continue
                    if mode=='contains' and not known.issubset(present): continue
                if atom_min is not None and mol.GetNumAtoms()<atom_min: continue
                if atom_max is not None and mol.GetNumAtoms()>atom_max: continue
            if 'coordinates' in cs and pd.notna(row.get('coordinates')) and 'atomic_numbers' in cs and pd.notna(row.get('atomic_numbers')):
                nums=row['atomic_numbers']; xyz=row['coordinates']; source='provided'; mapping=None
                if 'mapping' in cs and pd.notna(row.get('mapping')):
                    from .chem import parse_array
                    raw=parse_array(row['mapping'],'映射')
                    if raw.ndim!=1 or any(v!=int(v) for v in raw): raise ValueError('映射索引必须是整数列表')
                    mapping=[int(v) for v in raw]
            else:
                nums,xyz,method=generate_geometry(row['smiles'],cfg['seed']); source='ETKDG+'+method; mapping=list(range(len(nums)))
            g=build_graph(row['smiles'],nums,xyz,mapping)
            if cfg.get('formula') and g['formula']!=cfg['formula']: continue
            if cfg.get('max_atoms') and len(nums)>cfg['max_atoms']: continue
            if cfg.get('elements') and not set(g['atomic_numbers']).issubset(set(cfg['elements'])): continue
            if is_mode:
                modes=predict_modes(model,g,cp['params'],cp['presence_threshold'])
                min_intensity=cfg.get('mode_set',{}).get('minimum_predicted_intensity',0.0)
                pp=[p for p in modes if p['height']>=min_intensity]
                if resolved_modes:
                    _,pred=broaden([p['position'] for p in pp],[p['height'] for p in pp],sc)
                    _,_,pp=process_curve(grid,pred,prominence=max(float(pred.max())*cfg['predicted_prominence_fraction'],1e-12))
            else:
                with torch.no_grad(): pred=model(g).numpy()*cp['scale']
                _,_,pp=process_curve(grid,pred,prominence=max(float(pred.max())*cfg['predicted_prominence_fraction'],1e-12))
            match=match_peaks(ep,pp,cfg['tolerance'],None if direct else cfg.get('measurement_range'),cfg.get('intensity_weight',0))
            entry.update(formula=g['formula'],canonical=g['canonical'],coordinate_source=source,seen_in_training=g['canonical'] in cp['train_structures'],mapping=g['mapping'],**match)
            if is_mode: entry['predicted_modes']=modes; entry['matching_basis']='peaks extracted after broadening predicted harmonic modes' if resolved_modes else 'direct harmonic modes; not resolved experimental peaks'
            plt.figure()
            if is_mode and not resolved_modes: plt.vlines([p['position'] for p in pp],0,[p['height'] for p in pp],label='predicted harmonic modes')
            else: plt.plot(grid,pred,label='predicted harmonic spectrum')
            for p in ep: plt.axvline(p['position'],color='red',alpha=.3)
            plt.xlabel('Wavenumber (cm-1)'); plt.legend(); plt.savefig(out/f'candidate_{i+2}.png',dpi=110); plt.close()
            accepted_indices.append(i)
        except Exception as exc: entry['error']=str(exc)
        results.append(entry)
    results.sort(key=lambda z:z.get('score',-1),reverse=True)
    valid=[r for r in results if 'score' in r]; threshold=cfg.get('low_score_threshold')
    warning='当前候选可能均不匹配' if valid and threshold is not None and all(r['score']<threshold for r in valid) else ('无有效候选' if not valid else '')
    if heuristic: warning='；'.join(filter(None,[warning,peak_estimate['warning']]))
    (out/'ranking.json').write_text(json.dumps({'warning':warning,'matching_type':'direct_theoretical_modes_all_frequencies' if direct else 'existing','element_filter':cfg.get('element_filter') if cfg.get('known_heavy_elements') else None,'known_heavy_elements':cfg.get('known_heavy_elements'),'atom_count_including_hydrogen':cfg.get('atom_count'),'atom_count_range_including_hydrogen':[atom_min,atom_max],'peak_count_heuristic':peak_estimate,'complete_mode_count_estimate':mode_estimate,'results':results},ensure_ascii=False,indent=2),encoding='utf-8')
    pd.DataFrame([{k:v for k,v in r.items() if k not in ('matches','unmatched_experimental','unmatched_predicted','mapping','predicted_modes')} for r in results]).to_csv(out/'ranking.csv',index=False,encoding='utf-8-sig')
    cs.loc[accepted_indices].to_csv(out/'personalized_candidates.csv',index=False,encoding='utf-8-sig')
    return {'warning':warning,'results':results}

def main():
    p=argparse.ArgumentParser(); p.add_argument('--config',default='configs/default.yaml'); sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('prepare'); a.add_argument('--data',default='SQuIRL_date.xlsx'); a.add_argument('--out',default='outputs/demo'); a.add_argument('--modes-only',action='store_true',help='只保留原始频率和强度，不展宽生成光谱目标')
    a=sub.add_parser('train'); a.add_argument('--records',default='outputs/demo/records.json'); a.add_argument('--out',default='outputs/demo')
    a=sub.add_parser('train-modes'); a.add_argument('--records',default='outputs/demo/records.json'); a.add_argument('--out',default='outputs/modes'); a.add_argument('--layers',type=int,help='覆盖集合模型消息传递层数')
    a=sub.add_parser('rank'); a.add_argument('--candidates',required=True); a.add_argument('--experiment',required=True); a.add_argument('--checkpoint',default='outputs/demo/length.pt'); a.add_argument('--out',default='outputs/rank'); a.add_argument('--curve',action='store_true'); a.add_argument('--kind',choices=['absorbance','transmittance','percent'],default='absorbance'); a.add_argument('--xcol',default='wavenumber'); a.add_argument('--ycol',default='intensity'); a.add_argument('--intensity-weight',type=float,help='实验和预测相对强度的匹配权重；仅适用于可比强度'); a.add_argument('--resolved-modes',action='store_true',help='集合模型先展宽，再提取可分辨的预测峰'); a.add_argument('--elements',help='已知重元素，逗号分隔，例如 C,N,O；H 不参与筛选'); a.add_argument('--element-filter',choices=['exact','allowed','contains'],default='exact',help='exact 元素完全相同；allowed 只禁止其他元素；contains 要求包含所列元素且可包含其他元素'); a.add_argument('--atom-count',type=int,help='总原子数中心（包括氢）'); a.add_argument('--atom-tolerance',type=int,help='总原子数中心左右容差；峰数启发式必须明确提供'); a.add_argument('--min-atoms',type=int,help='总原子数下限（含氢）'); a.add_argument('--max-atoms',type=int,help='总原子数上限（含氢）'); a.add_argument('--estimate-atoms-from-peaks',action='store_true',help='实验性启发式：将可见峰数近似当作模式数，可能排除真实结构'); a.add_argument('--assumed-geometry',choices=['nonlinear','linear','unknown'],default='unknown',help='峰数启发式的分子几何假设；unknown 覆盖两种中心')
    a.add_argument('--direct-modes',action='store_true',help='直接匹配原始频率和强度，全部波数，不展宽或提峰')
    a.add_argument('--infer-atoms-from-complete-modes',action='store_true',help='仅当输入为完整理论模式列表时按模式数推算原子数范围')
    a.add_argument('--mode-geometry',choices=['linear','nonlinear','unknown'],default='unknown',help='完整模式列表的几何假设')
    args=p.parse_args(); cfg=yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))
    if args.command=='prepare': result=prepare(args.data,cfg,args.out,args.modes_only)[1]
    elif args.command=='train': result=train_compare(json.loads(Path(args.records).read_text(encoding='utf-8')),cfg,args.out)
    elif args.command=='train-modes':
        if args.layers is not None: cfg['mode_set']['num_layers']=args.layers
        result=train_modes(json.loads(Path(args.records).read_text(encoding='utf-8')),cfg,args.out)
    else:
        if args.intensity_weight is not None: cfg['intensity_weight']=args.intensity_weight
        if args.direct_modes: cfg['direct_modes']=True
        if args.infer_atoms_from_complete_modes and (not args.direct_modes or args.curve or args.resolved_modes): p.error('完整模式数推断需要 --direct-modes，不能使用曲线或展宽')
        if args.atom_count is not None:
            if args.atom_count<1: p.error('--atom-count 必须是正整数，且包含氢原子')
            if args.min_atoms is not None or args.max_atoms is not None or args.estimate_atoms_from_peaks or args.infer_atoms_from_complete_modes: p.error('不能同时指定原子数中心、手动范围和模式数估计')
            cfg['atom_count']=args.atom_count; cfg['atom_tolerance']=args.atom_tolerance or 0
        elif args.infer_atoms_from_complete_modes:
            if args.min_atoms is not None or args.max_atoms is not None or args.estimate_atoms_from_peaks: p.error('完整模式数推断不能与手动范围或可见峰启发式同时使用')
            if args.atom_tolerance is None: p.error('请用 --atom-tolerance 明确指定原子数容差')
            cfg['infer_atoms_from_complete_modes']=True; cfg['complete_mode_geometry']=args.mode_geometry; cfg['atom_tolerance']=args.atom_tolerance
        elif args.estimate_atoms_from_peaks:
            if args.min_atoms is not None or args.max_atoms is not None: p.error('峰数估计不能与手动范围同时使用')
            if args.atom_tolerance is None: p.error('峰数启发式必须用 --atom-tolerance 明确指定范围')
            cfg['estimate_atoms_from_peaks']=True; cfg['assumed_geometry']=args.assumed_geometry; cfg['atom_tolerance']=args.atom_tolerance
        elif args.atom_tolerance is not None: p.error('--atom-tolerance 需要 --atom-count 或 --estimate-atoms-from-peaks')
        if args.min_atoms is not None: cfg['atom_min']=args.min_atoms
        if args.max_atoms is not None: cfg['atom_max']=args.max_atoms
        if args.elements is not None:
            symbols=[s.strip().upper() for s in args.elements.split(',') if s.strip()]
            supported={'H':1,'C':6,'N':7,'O':8,'F':9}
            if not symbols or any(s not in supported for s in symbols): p.error('元素必须是逗号分隔的 C、N、O、F（H 可省略）')
            known=sorted({supported[s] for s in symbols}-{1})
            if not known: p.error('至少需要一个 C、N、O、F 重元素')
            cfg['known_heavy_elements']=known; cfg['element_filter']=args.element_filter
        result=rank(args.candidates,args.experiment,args.checkpoint,cfg,args.out,args.curve,args.kind,args.xcol,args.ycol,args.resolved_modes)
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
