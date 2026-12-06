"""在相同数据与初始化下测试 64 维两层模型延长训练。"""
import argparse, json
from pathlib import Path
from .tune_modes import train_trial
from .retrieval_test import evaluate_retrieval
from .scale_forward import evaluate as evaluate_forward

def run(records,manifest,fresh_records,fresh_manifest,baseline,out,epochs=80,patience=12):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    # 基线未保存优化器状态；同种子从头训练，避免错误地将 Adam 重置后称作续训。
    stats=train_trial(records,manifest,64,2,out/'long',epochs,patience)
    checkpoint=out/'long'/'model.pt'
    print('评估验证集与保留测试集',flush=True)
    results={}
    for label,rows,split_manifest,split in [('validation',records,manifest,'validation'),('fresh',fresh_records,fresh_manifest,'test')]:
        for mode in ('none','exact'):
            report=evaluate_retrieval(rows,split_manifest,checkpoint,out/label/mode,.15,mode,split)
            results[f'{label}_{mode}']=report['results']['position_and_intensity']
    results['forward']={'baseline':evaluate_forward(fresh_records,fresh_manifest,baseline),'long':evaluate_forward(fresh_records,fresh_manifest,checkpoint)}
    results['training']=stats
    results['note']='单随机种子从头重训；按验证损失选最佳轮次；测试集在此前实验中已查看，非全新独立测试。'
    (out/'summary.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
    return results

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--records',required=True); p.add_argument('--manifest',required=True); p.add_argument('--fresh-records',required=True); p.add_argument('--fresh-manifest',required=True); p.add_argument('--baseline',required=True); p.add_argument('--out',required=True); p.add_argument('--epochs',type=int,default=80); p.add_argument('--patience',type=int,default=12); a=p.parse_args()
    load=lambda path:json.loads(Path(path).read_text(encoding='utf-8'))
    run(load(a.records),load(a.manifest),load(a.fresh_records),load(a.fresh_manifest),a.baseline,a.out,a.epochs,a.patience)
