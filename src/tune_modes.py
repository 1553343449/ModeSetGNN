"""基于验证集的受控结构参数试验，测试集只评估选中的配置及固定基线。"""
import argparse, json, random, time
from pathlib import Path
import numpy as np
import torch
from .model import ModeSetGNN
from .mode_set import set_loss
from .retrieval_test import evaluate_retrieval

def train_trial(records,manifest,hidden,layers,out,epochs=25,patience=8):
    """仅使用训练集反向传播，根据验证损失选择轮次。"""
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    lookup={(r['graph']['row'],r['graph']['canonical']):r for r in records}
    if len(lookup)!=len(records): raise ValueError('输入记录标识重复')
    buckets={s:[lookup[(e['row'],e['canonical'])] for e in manifest['split'] if e['split']==s] for s in ('train','validation')}
    if any(not rows for rows in buckets.values()): raise ValueError('训练或验证集合为空')
    cfg=manifest['config']; seed=manifest['seed']; slots=manifest['slots']; params=manifest['mode_params']
    if any(len(r['frequency'])>slots for rows in buckets.values() for r in rows): raise ValueError('模式数量超出输出上限')
    if epochs<1 or patience<1: raise ValueError('训练轮次与耐心值必须为正')
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.set_num_threads(1)
    model=ModeSetGNN(slots,hidden,True,layers)
    with torch.no_grad(): model.readout[-1].bias.reshape(slots,3)[:,0].copy_(torch.linspace(0,4000/params['frequency_scale'],slots))
    opt=torch.optim.Adam(model.parameters(),lr=cfg['learning_rate']); train=buckets['train']; validation=buckets['validation']
    best=float('inf'); state=None; best_epoch=0; history=[]; started=time.perf_counter()
    for epoch in range(epochs):
        model.train(); order=list(range(len(train))); random.shuffle(order); losses_epoch=[]
        for k in range(0,len(order),cfg['batch_size']):
            opt.zero_grad(); losses=[]
            for index in order[k:k+cfg['batch_size']]:
                r=train[index]; losses.append(set_loss(model(r['graph']),r['frequency'],r['intensity'],params)[0])
            loss=torch.stack(losses).mean(); loss.backward(); opt.step(); losses_epoch.append(loss.item())
        model.eval()
        with torch.no_grad(): val=float(np.mean([set_loss(model(r['graph']),r['frequency'],r['intensity'],params)[0].item() for r in validation]))
        history.append({'epoch':epoch+1,'train_loss':float(np.mean(losses_epoch)),'validation_loss':val})
        if val<best:
            best=val; best_epoch=epoch+1; state={k:v.detach().clone() for k,v in model.state_dict().items()}
        print(f'hidden={hidden} layers={layers} epoch={epoch+1}/{epochs} val_loss={val:.6f} best_epoch={best_epoch}',flush=True)
        if epoch+1-best_epoch>=patience:
            print(f'验证损失连续 {patience} 轮未改善，提前停止',flush=True); break
    if state is None: raise ValueError('验证损失无有效值')
    checkpoint={'model_type':'mode_set','state_dict':state,'slots':slots,'hidden':hidden,'num_layers':layers,'use_length':True,'params':params,
                'presence_threshold':cfg['mode_set']['presence_threshold'],'spectrum':cfg['spectrum'],
                'train_structures':sorted({r['graph']['canonical'] for r in train})}
    torch.save(checkpoint,out/'model.pt')
    stats={'hidden':hidden,'layers':layers,'parameters':sum(p.numel() for p in model.parameters()),'best_epoch':best_epoch,
           'epochs_run':len(history),'best_validation_loss':best,'train_seconds':time.perf_counter()-started,'seed':seed}
    (out/'training.json').write_text(json.dumps({'summary':stats,'history':history},ensure_ascii=False,indent=2),encoding='utf-8')
    return stats

def run(records,manifest,out,baseline,epochs=25,patience=8):
    """固定种子，结构/轮数由验证集选取，最后才评估测试集。"""
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    trials=[{'name':'original_h32_l1_15epochs','checkpoint':str(baseline),'hidden':32,'layers':1,'baseline':True}]
    for hidden,layers in [(32,1),(64,1),(64,2)]:
        name=f'h{hidden}_l{layers}_long'; folder=out/name
        train_stats=train_trial(records,manifest,hidden,layers,folder,epochs,patience)
        trials.append({'name':name,'checkpoint':str(folder/'model.pt'),**train_stats,'baseline':False})
        (out/'training_trials.json').write_text(json.dumps(trials,ensure_ascii=False,indent=2),encoding='utf-8')
    for t in trials:
        print('验证集检索：'+t['name'],flush=True)
        report=evaluate_retrieval(records,manifest,t['checkpoint'],out/'validation'/t['name'],.15,'exact','validation')
        t['validation_exact']=report['results']['position_and_intensity']
    selected=max(trials,key=lambda t:(t['validation_exact']['top10_worst_tie'],t['validation_exact']['mrr_worst_tie']))
    decision={'criterion':'验证集 exact 重元素条件，峰位+相对强度 0.15，保守 Top-10 优先，再比较 MRR；各试验先用验证损失选轮次',
              'selected':selected['name'],'selected_checkpoint':selected['checkpoint'],'trials':trials,
              'warning':'测试集曾在此前对话的模型比较中报告；本次选择不使用测试指标，但不能视为完全未被审视的新独立测试集。'}
    (out/'selection.json').write_text(json.dumps(decision,ensure_ascii=False,indent=2),encoding='utf-8')
    print('验证集选择：'+selected['name'],flush=True)
    comparison={}
    for label,trial in [('baseline',trials[0]),('selected',selected)]:
        for element in ('none','exact'):
            print('测试集评估：'+label+' '+element,flush=True)
            result=evaluate_retrieval(records,manifest,trial['checkpoint'],out/'test'/label/element,.15,element,'test')
            comparison[f'{label}_{element}']=result['results']['position_and_intensity']
    (out/'test_comparison.json').write_text(json.dumps(comparison,ensure_ascii=False,indent=2),encoding='utf-8')
    return decision,comparison

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--records',required=True); p.add_argument('--manifest',required=True); p.add_argument('--out',required=True); p.add_argument('--baseline',required=True); p.add_argument('--epochs',type=int,default=25); p.add_argument('--patience',type=int,default=8); a=p.parse_args()
    records=json.loads(Path(a.records).read_text(encoding='utf-8')); manifest=json.loads(Path(a.manifest).read_text(encoding='utf-8'))
    run(records,manifest,a.out,a.baseline,a.epochs,a.patience)
