"""在同一测试查询上估计两个固定模型 Top-k 差值的配对 bootstrap 区间。"""
import argparse, json
from pathlib import Path
import numpy as np

def paired_difference(baseline,selected,k=10,draws=5000,seed=2026):
    if k<1 or draws<1: raise ValueError('k 和抽样次数必须为正')
    def index(rows):
        result={r['query_source_row']:r for r in rows}
        if len(result)!=len(rows): raise ValueError('查询行号重复')
        return result
    a=index(baseline); b=index(selected)
    if not a or a.keys()!=b.keys(): raise ValueError('两组查询必须相同且非空')
    keys=sorted(a)
    if any(a[i]['true_smiles']!=b[i]['true_smiles'] for i in keys): raise ValueError('同一查询真实结构不一致')
    def hit(row):
        rank=row['rank_worst_tie']
        return int(rank is not None and rank<=k)
    difference=np.array([hit(b[i])-hit(a[i]) for i in keys],dtype=float)
    rng=np.random.default_rng(seed); estimates=np.array([rng.choice(difference,size=len(difference),replace=True).mean() for _ in range(draws)])
    return {'k':k,'queries':len(keys),'difference_selected_minus_baseline':float(difference.mean()),'bootstrap_95_percent_interval':[float(v) for v in np.quantile(estimates,[.025,.975])],
            'draws':draws,'seed':seed,'note':'配对查询重采样；仅反映固定模型在该查询集上的抽样波动，不反映训练随机性或模型选择不确定性。'}

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--baseline',required=True); p.add_argument('--selected',required=True); p.add_argument('--out',required=True); p.add_argument('--k',type=int,default=10); a=p.parse_args()
    load=lambda path:json.loads(Path(path).read_text(encoding='utf-8'))['position_and_intensity']
    result=paired_difference(load(a.baseline),load(a.selected),a.k)
    Path(a.out).write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(result,ensure_ascii=False,indent=2))
