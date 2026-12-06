"""无序谐振模式集合预测、匈牙利匹配及训练。"""
import json, random, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from .model import ModeSetGNN
from .pipeline import split
from .spectra import match_peaks

def set_loss(outputs, frequency, intensity, params):
    """无序一对一分配；频率、log 强度和有效性分别加权。"""
    freq, strength, logits=outputs
    target_f=torch.as_tensor(frequency,dtype=freq.dtype,device=freq.device)/params['frequency_scale']
    target_i=torch.log1p(torch.as_tensor(intensity,dtype=freq.dtype,device=freq.device))/params['intensity_scale']
    if len(target_f)!=len(target_i): raise ValueError('频率和强度长度不一致')
    if len(target_f)>len(freq): raise ValueError('真实模式数量超出输出上限')
    if not torch.isfinite(target_f).all() or not torch.isfinite(target_i).all(): raise ValueError('目标含无效数值')
    if len(target_f):
        with torch.no_grad():
            # 有效性正负代价之差，保证一对一分配也考虑是否为真实模式。
            cost=(params['frequency_weight']*torch.abs(freq[:,None]-target_f[None,:])
                  +params['intensity_weight']*torch.abs(strength[:,None]-target_i[None,:])
                  -params['presence_weight']*logits[:,None])
            rows,cols=linear_sum_assignment(cost.cpu().numpy())
        rows=torch.as_tensor(rows,device=freq.device); cols=torch.as_tensor(cols,device=freq.device)
        lf=F.smooth_l1_loss(freq[rows],target_f[cols],beta=.1)
        li=F.smooth_l1_loss(strength[rows],target_i[cols],beta=.1)
    else:
        rows=torch.empty(0,dtype=torch.long,device=freq.device); lf=freq.sum()*0; li=strength.sum()*0
    present=torch.zeros_like(logits); present[rows]=1
    # 分别平均正负样本，避免空位置过多把模型推向全无模式。
    pos=F.binary_cross_entropy_with_logits(logits[rows],present[rows]) if len(rows) else logits.sum()*0
    missing=present==0
    neg=F.binary_cross_entropy_with_logits(logits[missing],present[missing]) if missing.any() else logits.sum()*0
    lp=(pos+neg)/2 if len(rows) and missing.any() else pos+neg
    loss=params['frequency_weight']*lf+params['intensity_weight']*li+params['presence_weight']*lp
    return loss, {'frequency_loss':float(lf.detach()),'intensity_loss':float(li.detach()),'presence_loss':float(lp.detach())}

def predict_modes(model,graph,params,threshold):
    """输出有效模式，强度反变换为原始理论单位。"""
    with torch.no_grad():
        f,i,l=model(graph); prob=torch.sigmoid(l)
        f=f.cpu().numpy()*params['frequency_scale']; i=np.expm1(np.clip(i.cpu().numpy()*params['intensity_scale'],0,30)); prob=prob.cpu().numpy()
    return sorted([{'position':float(x),'height':float(y),'presence_score':float(p)} for x,y,p in zip(f,i,prob) if p>=threshold],key=lambda x:x['position'])

def train_modes(records,cfg,out):
    """按已有结构分组规则训练两种模型，仅以训练集计算强度缩放。"""
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    settings=cfg['mode_set']; seed=cfg['seed']; slots=int(settings['slots']); num_layers=settings.get('num_layers',1)
    if slots<=0 or any(len(r['frequency'])>slots for r in records): raise ValueError('模式数超过 slots，请调整配置后重新训练')
    for r in records:
        f=np.asarray(r['frequency'],dtype=float); a=np.asarray(r['intensity'],dtype=float)
        if f.ndim!=1 or a.shape!=f.shape or not np.isfinite(f).all() or not np.isfinite(a).all() or (a<0).any(): raise ValueError('模式标签无效')
    if settings['frequency_scale']<=0 or any(settings[k]<0 for k in ('frequency_weight','intensity_weight','presence_weight')): raise ValueError('模式尺度或损失权重无效')
    if not 0<=settings['presence_threshold']<=1: raise ValueError('有效性阈值必须在 0 到 1 之间')
    assignments=split(records,seed); train=[r for r,s in zip(records,assignments) if s=='train']; val=[r for r,s in zip(records,assignments) if s=='validation']; test=[r for r,s in zip(records,assignments) if s=='test']
    max_intensity=max((max(r['intensity'],default=0) for r in train),default=0)
    params={k:settings[k] for k in ('frequency_scale','frequency_weight','intensity_weight','presence_weight')}; params['intensity_scale']=float(np.log1p(max_intensity)) or 1.
    (out/'split.json').write_text(json.dumps({'seed':seed,'entries':[{'row':r['graph']['row'],'canonical':r['graph']['canonical'],'split':s} for r,s in zip(records,assignments)]},ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'config.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding='utf-8')
    summary={}
    for use_length in (False,True):
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        model=ModeSetGNN(slots,cfg['hidden'],use_length,num_layers)
        # 给不同输出位置不同的初始频率，范围仅用于初始化，不限制最终输出。
        with torch.no_grad(): model.readout[-1].bias.reshape(slots,3)[:,0].copy_(torch.linspace(0,4000/settings['frequency_scale'],slots))
        opt=torch.optim.Adam(model.parameters(),lr=cfg['learning_rate']); best=float('inf'); state=None; started=time.perf_counter(); best_epoch=0
        for epoch in range(cfg['epochs']):
            model.train(); order=list(range(len(train))); random.shuffle(order)
            for start in range(0,len(order),cfg['batch_size']):
                opt.zero_grad(); losses=[]
                for idx in order[start:start+cfg['batch_size']]:
                    r=train[idx]; losses.append(set_loss(model(r['graph']),r['frequency'],r['intensity'],params)[0])
                torch.stack(losses).mean().backward(); opt.step()
            model.eval()
            with torch.no_grad(): vl=float(np.mean([set_loss(model(r['graph']),r['frequency'],r['intensity'],params)[0].item() for r in val]))
            if vl<best: best=vl; best_epoch=epoch+1; state={k:v.detach().clone() for k,v in model.state_dict().items()}
        if state is None: raise ValueError('训练轮数必须为正且验证损失必须有限')
        model.load_state_dict(state); model.eval(); name='length' if use_length else 'baseline'; seconds=time.perf_counter()-started
        cp={'model_type':'mode_set','state_dict':state,'slots':slots,'hidden':cfg['hidden'],'use_length':use_length,'num_layers':num_layers,'params':params,'presence_threshold':settings['presence_threshold'],'spectrum':cfg['spectrum'],'train_structures':sorted({r['graph']['canonical'] for r in train})}
        torch.save(cp,out/f'{name}.pt'); metrics=[]
        for r in test:
            predicted=predict_modes(model,r['graph'],params,settings['presence_threshold'])
            truth=[{'position':float(f),'height':float(i)} for f,i in zip(r['frequency'],r['intensity'])]
            m=match_peaks(truth,predicted,cfg['tolerance'])
            metrics.append({'row':r['graph']['row'],'target_count':len(truth),'predicted_count':len(predicted),'matched':len(m['matches']),'missed':len(m['unmatched_experimental']),'extra':len(m['unmatched_predicted']),'coverage':m['coverage'],'precision':m['precision'],'mean_abs_frequency_error':float(np.mean([abs(p['delta']) for p in m['matches']])) if m['matches'] else None,'mean_abs_intensity_error':float(np.mean([abs(p['predicted_height']-p['experimental_height']) for p in m['matches']])) if m['matches'] else None})
        summary[name]={'seconds':seconds,'best_epoch':best_epoch,'validation_loss':best,'test':metrics}
    (out/'evaluation.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8'); return summary
