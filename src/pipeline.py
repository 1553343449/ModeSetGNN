"""表格质量报告、分组划分、训练与评估。"""
import json, random, time
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .chem import build_graph, parse_array
from .spectra import broaden, process_curve, match_peaks
from .model import SpectrumGNN

def read_table(path, sheet=0):
    path=Path(path)
    if path.suffix.lower() in ('.xlsx','.xls'): return pd.read_excel(path,sheet_name=sheet)
    if path.suffix.lower()=='.csv': return pd.read_csv(path)
    return pd.read_csv(path,sep=None,engine='python')

def prepare(path, cfg, out, modes_only=False):
    """逐行处理，不覆盖原文件，保留失败及原始模式。"""
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    (out/'prepare_config.json').write_text(json.dumps({**cfg,'_modes_only':modes_only},ensure_ascii=False,indent=2),encoding='utf-8')
    df=read_table(path,cfg.get('sheet',0)); c=cfg['columns']; records=[]; report=[]
    for index,row in df.iterrows():
        sample_row=int(index)+2; source_row=int(row['source_excel_row']) if 'source_excel_row' in df.columns else sample_row
        item={'row':source_row,'sample_row':sample_row,'id':str(row.get(c.get('id',''),source_row)), 'parse_success':False,'composition_match':None,'mapped':False,'included':False,'warnings':str(row.get(c.get('warnings',''),''))}
        try:
            f=parse_array(row[c['frequency']],'频率'); a=parse_array(row[c['intensity']],'强度')
            if f.ndim!=1 or a.ndim!=1 or len(f)!=len(a): raise ValueError('频率与强度长度不一致')
            if (a<0).any(): raise ValueError('强度为负')
            y=None
            if not modes_only: _,y=broaden(f,a,cfg['spectrum'])
            item.update(parse_success=True,negative_frequencies=int((f<0).sum()),zero_intensities=int((a==0).sum()))
            mapping=None
            if c.get('mapping') and pd.notna(row.get(c['mapping'])):
                raw=parse_array(row[c['mapping']],'映射')
                if raw.ndim!=1 or any(i!=int(i) for i in raw): raise ValueError('映射索引必须是整数列表')
                mapping=[int(i) for i in raw]
            g=build_graph(row[c['smiles']],row[c['numbers']],row[c['coordinates']],mapping)
            item.update(composition_match=True,mapped=True,included=True,mapping_type=g['mapping_type'],ambiguity=g['ambiguity'],mapping=g['mapping'],geometry_conflict=False,abnormal_bonds=[])
            g.update(source=str(path),row=item['row'],id=item['id'],warnings=item['warnings'])
            record={'graph':g,'frequency':f.tolist(),'intensity':a.tolist()}
            if y is not None: record['target']=y.tolist()
            records.append(record)
        except Exception as e:
            item.update(reason=str(e),recommendation='检查元素顺序、坐标及结构；必要时提供映射',geometry_conflict='几何' in str(e))
        report.append(item)
    (out/'quality_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    pd.DataFrame(report).to_csv(out/'quality_report.csv',index=False,encoding='utf-8-sig')
    (out/'records.json').write_text(json.dumps(records,ensure_ascii=False),encoding='utf-8')
    counts=Counter('included' if r['included'] else r.get('reason','unknown') for r in report)
    stats={'rows':len(report),'included':len(records),'reasons':dict(counts), 'formal_charges':dict(Counter(str(x) for r in records for x in r['graph']['formal_charges'])), 'radicals':dict(Counter(str(x) for r in records for x in r['graph']['radicals']))}
    (out/'quality_summary.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf-8')
    return records,stats

def split(records,seed):
    """规范化异构 SMILES 分组，所有重复构象放在同一分区。"""
    groups=sorted(set(r['graph']['canonical'] for r in records)); random.Random(seed).shuffle(groups)
    if len(groups)<3: raise ValueError('少于三个独立结构，无法划分训练/验证/测试')
    ntest=max(1,round(len(groups)*.15)); nval=max(1,round(len(groups)*.15))
    assignments={g:('test' if i<ntest else 'validation' if i<ntest+nval else 'train') for i,g in enumerate(groups)}
    return [assignments[r['graph']['canonical']] for r in records]

def train_compare(records,cfg,out):
    out=Path(out); out.mkdir(parents=True,exist_ok=True); seed=cfg['seed']; assignments=split(records,seed)
    (out/'train_config.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'split.json').write_text(json.dumps({'seed':seed,'entries':[{'row':r['graph']['row'],'canonical':r['graph']['canonical'],'split':s} for r,s in zip(records,assignments)]},ensure_ascii=False,indent=2),encoding='utf-8')
    train=[r for r,s in zip(records,assignments) if s=='train']; val=[r for r,s in zip(records,assignments) if s=='validation']; test=[r for r,s in zip(records,assignments) if s=='test']
    scale=max(float(np.max(r['target'])) for r in train) or 1.; bins=len(train[0]['target']); summaries={}
    for use_length in (False,True):
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        model=SpectrumGNN(bins,cfg['hidden'],use_length); opt=torch.optim.Adam(model.parameters(),lr=cfg['learning_rate']); start=time.perf_counter(); best=float('inf'); best_state=None
        for epoch in range(cfg['epochs']):
            model.train(); order=list(range(len(train))); random.shuffle(order)
            for k in range(0,len(order),cfg['batch_size']):
                opt.zero_grad(); losses=[]
                for idx in order[k:k+cfg['batch_size']]:
                    r=train[idx]; target=torch.tensor(r['target'],dtype=torch.float32)/scale
                    losses.append(torch.mean((model(r['graph'])-target)**2))
                torch.stack(losses).mean().backward(); opt.step()
            model.eval()
            with torch.no_grad(): loss=np.mean([torch.mean((model(r['graph'])-torch.tensor(r['target'],dtype=torch.float32)/scale)**2).item() for r in val])
            if loss<best: best=loss; best_state={k:v.detach().clone() for k,v in model.state_dict().items()}
        model.load_state_dict(best_state); name='length' if use_length else 'baseline'; elapsed=time.perf_counter()-start
        checkpoint={'state_dict':model.state_dict(),'bins':bins,'hidden':cfg['hidden'],'use_length':use_length,'scale':scale,'spectrum':cfg['spectrum'],'train_structures':sorted({r['graph']['canonical'] for r in train})}
        torch.save(checkpoint,out/f'{name}.pt')
        metrics=[]
        with torch.no_grad():
            for r in test:
                pred=model(r['graph']).numpy()*scale; truth=np.array(r['target']); x=np.arange(cfg['spectrum']['min'],cfg['spectrum']['max']+cfg['spectrum']['step']/2,cfg['spectrum']['step'])
                prom=max(float(max(truth.max(),pred.max()))*.05,1e-9)
                _,_,ep=process_curve(x,truth,prominence=prom); _,_,pp=process_curve(x,pred,prominence=prom)
                match=match_peaks(ep,pp,cfg['tolerance']); metrics.append({'row':r['graph']['row'],'mse':float(np.mean((truth-pred)**2)), 'cosine':float(np.dot(truth,pred)/(np.linalg.norm(truth)*np.linalg.norm(pred)+1e-12)), 'peak_coverage':match['coverage'],'matches':len(match['matches']),'missed':len(match['unmatched_experimental']),'extra':len(match['unmatched_predicted'])})
            r=test[0]; pred=model(r['graph']).numpy()*scale
            plt.figure(); plt.plot(x,r['target'],label='harmonic target'); plt.plot(x,pred,label='prediction'); plt.legend(); plt.xlabel('Wavenumber (cm-1)'); plt.savefig(out/f'{name}_example.png',dpi=130); plt.close()
        summaries[name]={'seconds':elapsed,'best_validation_mse_scaled':float(best),'test':metrics}
    (out/'evaluation.json').write_text(json.dumps(summaries,ensure_ascii=False,indent=2),encoding='utf-8')
    return summaries
