"""更宽、更深的 GNN 对照；先选验证模型，再在未见结构测试。"""
import argparse, json
from copy import deepcopy
from pathlib import Path
import torch
from .tune_modes import train_trial
from .retrieval_test import evaluate_retrieval

def train_and_select(records,manifest,baseline,out,epochs=25,patience=8):
    """固定早期已见训练/验证划分，不读取新的保留测试数据。"""
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    cp=torch.load(baseline,map_location='cpu',weights_only=True)
    if cp['hidden']!=64 or cp.get('num_layers',1)!=2 or not cp['use_length']: raise ValueError('基线必须是含键长的 64 维两层模型')
    trials=[{'name':'baseline_h64_l2','checkpoint':str(baseline),'hidden':64,'layers':2}]
    for hidden,layers in ((96,2),(128,2),(96,3),(128,3)):
        name=f'h{hidden}_l{layers}'; folder=out/name
        stats=train_trial(records,manifest,hidden,layers,folder,epochs,patience)
        trials.append({'name':name,'checkpoint':str(folder/'model.pt'),**stats})
        (out/'training_trials.json').write_text(json.dumps(trials,ensure_ascii=False,indent=2),encoding='utf-8')
    for trial in trials:
        print('验证集检索：'+trial['name'],flush=True)
        v=evaluate_retrieval(records,manifest,trial['checkpoint'],out/'validation'/trial['name'],.15,'exact','validation')
        trial['validation_exact']=v['results']['position_and_intensity']
    chosen=max(trials,key=lambda t:(t['validation_exact']['top10_worst_tie'],t['validation_exact']['mrr_worst_tie']))
    decision={'criterion':'原验证集，准确重元素种类，峰位加相对强度0.15，保守Top-10优先、MRR次之；每个检查点选最小验证损失',
              'trials':trials,'selected':chosen['name'],'selected_checkpoint':chosen['checkpoint'],
              'warning':'该验证集此前已多次用于模型选择，结果可能偏乐观；新测试集不得用于选择。'}
    (out/'selection.json').write_text(json.dumps(decision,ensure_ascii=False,indent=2),encoding='utf-8')
    print('选中：'+chosen['name'],flush=True); return decision

def prepare_fresh_holdout(original,old_manifest,new_records,new_meta,old_meta,out):
    """移除与所有旧实验重合的结构，并验证数据来源与原始行不重合。"""
    if new_meta['sha256']!=old_meta['sha256'] or new_meta['sheet']!=old_meta['sheet']:
        raise ValueError('新旧抽样并非来自同一文件及工作表')
    old_rows={e['row'] for e in old_manifest['split']}
    old_structures={e['canonical'] for e in old_manifest['split']}
    if any(r['graph']['row'] in old_rows for r in new_records): raise ValueError('新旧样本行号重合')
    if len({r['graph']['canonical'] for r in original})!=len(original):
        raise ValueError('原始实验含重复结构，需先进行分组检查')
    accepted=[]; removed=[]; seen=set()
    for r in new_records:
        key=r['graph']['canonical']
        if key in old_structures: removed.append({'row':r['graph']['row'],'reason':'与先前实验结构重复'}); continue
        if key in seen: removed.append({'row':r['graph']['row'],'reason':'新测试集内结构重复'}); continue
        seen.add(key); accepted.append(r)
    if len(accepted)<2: raise ValueError('独立测试结构不足')
    manifest=deepcopy(old_manifest)
    manifest['split']=[{'row':r['graph']['row'],'canonical':r['graph']['canonical'],'split':'test'} for r in accepted]
    manifest['counts']={'test':len(accepted)}
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    audit={'new_valid_input':len(new_records),'new_test_count':len(accepted),'removed_structures':removed,'source_file_sha256':new_meta['sha256'],
           'freshness':'抽样行号排除先前样本；规范化异构SMILES排除先前全部实验结构和新测试内重复；不保证不同互变异构形式、近同分子或类似骨架无关'}
    (out/'fresh_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'fresh_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    return accepted,manifest

def fresh_compare(original,old_manifest,new_records,new_meta,old_meta,decision,out):
    """预先选择后才在新测试集测基线与选中模型。"""
    out=Path(out); test,manifest=prepare_fresh_holdout(original,old_manifest,new_records,new_meta,old_meta,out)
    comparison={}
    baseline=decision['trials'][0]['checkpoint']; selected=decision['selected_checkpoint']
    for name,checkpoint in (('baseline',baseline),('selected',selected)):
        for mode in ('none','exact'):
            print(f'新测试集: {name} {mode}',flush=True)
            report=evaluate_retrieval(test,manifest,checkpoint,out/name/mode,.15,mode,'test')
            comparison[f'{name}_{mode}']=report['results']['position_and_intensity']
    (out/'fresh_comparison.json').write_text(json.dumps(comparison,ensure_ascii=False,indent=2),encoding='utf-8')
    return comparison

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('stage',choices=['select','fresh-test']); p.add_argument('--records',required=True); p.add_argument('--manifest',required=True); p.add_argument('--out',required=True); p.add_argument('--baseline'); p.add_argument('--epochs',type=int,default=25); p.add_argument('--patience',type=int,default=8); p.add_argument('--fresh-records'); p.add_argument('--fresh-meta'); p.add_argument('--old-meta'); p.add_argument('--decision'); a=p.parse_args()
    load=lambda path:json.loads(Path(path).read_text(encoding='utf-8'))
    records=load(a.records); manifest=load(a.manifest)
    if a.stage=='select':
        if not a.baseline: p.error('select 需要 --baseline')
        train_and_select(records,manifest,a.baseline,a.out,a.epochs,a.patience)
    else:
        if not all((a.fresh_records,a.fresh_meta,a.old_meta,a.decision)): p.error('fresh-test 需要 fresh-records、fresh-meta、old-meta 和 decision')
        fresh_compare(records,manifest,load(a.fresh_records),load(a.fresh_meta),load(a.old_meta),load(a.decision),a.out)
