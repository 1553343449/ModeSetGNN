"""同一结构划分下比较谱网格/模式集合与消息传递层数。"""
import argparse, csv, json, random, time, platform
from pathlib import Path
import numpy as np
import torch
import yaml
import rdkit, scipy, pandas
from .model import SpectrumGNN, ModeSetGNN
from .mode_set import set_loss, predict_modes
from .pipeline import split
from .spectra import broaden, process_curve, match_peaks

def common_metrics(truth,predicted,grid,prominence_fraction,tolerance):
    """两种输出先变为同一网格谱，再用同一相对突出度规则提峰。"""
    truth=np.asarray(truth,dtype=float); predicted=np.asarray(predicted,dtype=float)
    if truth.shape!=predicted.shape or not np.isfinite(predicted).all() or (predicted<0).any(): raise ValueError('评估光谱格式无效')
    _,_,a=process_curve(grid,truth,prominence=max(float(truth.max())*prominence_fraction,1e-12))
    _,_,b=process_curve(grid,predicted,prominence=max(float(predicted.max())*prominence_fraction,1e-12))
    m=match_peaks(a,b,tolerance)
    denominator=np.linalg.norm(truth)*np.linalg.norm(predicted)
    return {'true_peaks':len(a),'pred_peaks':len(b),'matched':len(m['matches']),
            'missed':len(m['unmatched_experimental']),'extra':len(m['unmatched_predicted']),
            'abs_errors':[abs(p['delta']) for p in m['matches']],
            'cosine':float(np.dot(truth,predicted)/denominator) if denominator else None}

def run_benchmark(records,cfg,out,epochs=15,slots=128):
    """六模型使用同一固定结构分组；验证集选轮次，测试集只用于最终报告。"""
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    if epochs<1 or slots<1: raise ValueError('epochs 和 slots 必须为正')
    if any(len(r['frequency'])>slots for r in records): raise ValueError('模式数超过预设 slots')
    seed=cfg['seed']; assignments=split(records,seed)
    buckets={name:[r for r,s in zip(records,assignments) if s==name] for name in ('train','validation','test')}
    if any(not v for v in buckets.values()): raise ValueError('划分为空')
    torch.set_num_threads(1)
    train=buckets['train']; validation=buckets['validation']; test=buckets['test']
    grid=np.arange(cfg['spectrum']['min'],cfg['spectrum']['max']+cfg['spectrum']['step']/2,cfg['spectrum']['step'])
    if any(len(r['target'])!=len(grid) for r in records): raise ValueError('目标网格与配置不一致')
    spectrum_scale=max(float(np.max(r['target'])) for r in train) or 1.
    ms=cfg['mode_set']; params={k:ms[k] for k in ('frequency_scale','frequency_weight','intensity_weight','presence_weight')}
    params['intensity_scale']=float(np.log1p(max(max(r['intensity'],default=0) for r in train))) or 1.
    manifest={'seed':seed,'epochs':epochs,'slots':slots,'use_length':True,'prominence_fraction':.05,'tolerance':cfg['tolerance'],
              'selection':'minimum validation loss for each model; no test-set tuning','config':cfg,
              'environment':{'platform':platform.platform(),'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,'scipy':scipy.__version__,'pandas':pandas.__version__,'rdkit':rdkit.__version__},
              'counts':{k:len(v) for k,v in buckets.items()},'train_spectrum_scale':spectrum_scale,'mode_params':params,
              'split':[{'row':r['graph']['row'],'canonical':r['graph']['canonical'],'split':s} for r,s in zip(records,assignments)]}
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    summary=[]; all_details=[]
    for representation in ('spectrum','mode_set'):
      for layers in (1,2,3):
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        if representation=='spectrum': model=SpectrumGNN(len(grid),cfg['hidden'],True,layers)
        else:
            model=ModeSetGNN(slots,cfg['hidden'],True,layers)
            with torch.no_grad(): model.readout[-1].bias.reshape(slots,3)[:,0].copy_(torch.linspace(0,4000/params['frequency_scale'],slots))
        opt=torch.optim.Adam(model.parameters(),lr=cfg['learning_rate']); best=float('inf'); state=None; best_epoch=None; started=time.perf_counter(); history=[]
        def loss(r):
            result=model(r['graph'])
            if representation=='mode_set': return set_loss(result,r['frequency'],r['intensity'],params)[0]
            target=torch.tensor(r['target'],dtype=torch.float32)/spectrum_scale
            return torch.mean((result-target)**2)
        for epoch in range(epochs):
            model.train(); order=list(range(len(train))); random.shuffle(order); train_loss=[]
            for k in range(0,len(order),cfg['batch_size']):
                opt.zero_grad(); losses=[loss(train[j]) for j in order[k:k+cfg['batch_size']]]; batch=torch.stack(losses).mean(); batch.backward(); opt.step(); train_loss.append(batch.item())
            model.eval()
            with torch.no_grad(): vl=float(np.mean([loss(r).item() for r in validation]))
            history.append({'epoch':epoch+1,'train_loss':float(np.mean(train_loss)),'validation_loss':vl})
            if vl<best: best=vl; best_epoch=epoch+1; state={k:v.detach().clone() for k,v in model.state_dict().items()}
            print(f'{representation} {layers} 层 epoch {epoch+1}/{epochs} 验证损失 {vl:.6f}',flush=True)
        if state is None: raise ValueError('没有有限的验证损失')
        elapsed=time.perf_counter()-started; model.load_state_dict(state); model.eval()
        cp={'model_type':representation,'state_dict':state,'hidden':cfg['hidden'],'use_length':True,'num_layers':layers,'spectrum':cfg['spectrum'],'train_structures':sorted({r['graph']['canonical'] for r in train})}
        if representation=='spectrum': cp.update(bins=len(grid),scale=spectrum_scale)
        else: cp.update(slots=slots,params=params,presence_threshold=ms['presence_threshold'])
        label=f'{representation}_{layers}'; torch.save(cp,out/f'{label}.pt')
        (out/f'{label}_history.json').write_text(json.dumps(history,indent=2),encoding='utf-8')
        details=[]
        for r in test:
            with torch.no_grad():
                if representation=='spectrum': curve=model(r['graph']).numpy()*spectrum_scale
                else:
                    modes=predict_modes(model,r['graph'],params,ms['presence_threshold'])
                    # 使用共同的线形，恢复到与标签同一谱网格；无模式得到零谱。
                    _,curve=broaden([m['position'] for m in modes],[m['height'] for m in modes],cfg['spectrum'])
            met=common_metrics(r['target'],curve,grid,.05,cfg['tolerance'])
            met.update(row=r['graph']['row'],canonical=r['graph']['canonical'],model=label); details.append(met)
        matched=sum(m['matched'] for m in details); true=sum(m['true_peaks'] for m in details); pred=sum(m['pred_peaks'] for m in details); errors=[e for m in details for e in m['abs_errors']]
        precision=matched/pred if pred else 0.; recall=matched/true if true else 0.
        result={'representation':representation,'layers':layers,'parameters':sum(p.numel() for p in model.parameters()),'train_seconds':elapsed,'best_epoch':best_epoch,'best_validation_loss':best,
                'test_molecules':len(test),'reference_peaks':true,'predicted_peaks':pred,'matched_peaks':matched,'missed_peaks':true-matched,'extra_peaks':pred-matched,
                'micro_recall':recall,'micro_precision':precision,'micro_f1':2*precision*recall/(precision+recall) if precision+recall else 0.,
                'matched_peak_mae_cm1':float(np.mean(errors)) if errors else None,
                'mean_cosine':float(np.mean([m['cosine'] for m in details if m['cosine'] is not None])) if any(m['cosine'] is not None for m in details) else None}
        summary.append(result); all_details.extend(details)
        (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
        (out/f'{label}_details.json').write_text(json.dumps(details,ensure_ascii=False,indent=2),encoding='utf-8')
        print('完成 '+json.dumps(result,ensure_ascii=False),flush=True)
    with (out/'summary.csv').open('w',encoding='utf-8-sig',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=summary[0].keys()); writer.writeheader(); writer.writerows(summary)
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--records',required=True); p.add_argument('--out',required=True); p.add_argument('--config',default='configs/default.yaml'); p.add_argument('--epochs',type=int,default=15); p.add_argument('--slots',type=int,default=128); a=p.parse_args()
    cfg=yaml.safe_load(Path(a.config).read_text(encoding='utf-8')); records=json.loads(Path(a.records).read_text(encoding='utf-8'))
    run_benchmark(records,cfg,a.out,a.epochs,a.slots)
