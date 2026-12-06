"""生成六模型评估柱状图和同一测试分子的光谱对照图。"""
import argparse, json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from .model import SpectrumGNN, ModeSetGNN
from .mode_set import predict_modes
from .spectra import broaden

def plot_results(records_path,out_path):
    out=Path(out_path); summary=json.loads((out/'summary.json').read_text(encoding='utf-8')); manifest=json.loads((out/'manifest.json').read_text(encoding='utf-8'))
    labels=[('Spectrum' if x['representation']=='spectrum' else 'Mode set')+' / '+str(x['layers'])+'L' for x in summary]
    fig,ax=plt.subplots(figsize=(10,4.8)); pos=np.arange(len(labels)); width=.24
    for offset,key,name in [(-width,'micro_precision','Precision'),(0,'micro_recall','Recall'),(width,'micro_f1','F1')]:
        ax.bar(pos+offset,[r[key] for r in summary],width,label=name)
    ax.set_xticks(pos,labels,rotation=20,ha='right'); ax.set_ylim(0,1); ax.set_ylabel('Peak matching (micro)'); ax.legend(); fig.tight_layout(); fig.savefig(out/'comparison.png',dpi=160); plt.close(fig)
    rows=json.loads(Path(records_path).read_text(encoding='utf-8')); test_rows={s['row'] for s in manifest['split'] if s['split']=='test'}
    sample=next(r for r in rows if r['graph']['row'] in test_rows and max(r['target'])>0)
    spectrum=manifest['config']['spectrum']; grid=np.arange(spectrum['min'],spectrum['max']+spectrum['step']/2,spectrum['step']); truth=np.asarray(sample['target'])
    fig,axes=plt.subplots(3,2,figsize=(13,9),sharex=True,sharey=True)
    for ax,result in zip(axes.flat,summary):
        key=f"{result['representation']}_{result['layers']}"; cp=torch.load(out/f'{key}.pt',map_location='cpu',weights_only=True)
        if cp['model_type']=='spectrum':
            model=SpectrumGNN(cp['bins'],cp['hidden'],True,cp['num_layers']); model.load_state_dict(cp['state_dict']); model.eval()
            with torch.no_grad(): curve=model(sample['graph']).numpy()*cp['scale']
        else:
            model=ModeSetGNN(cp['slots'],cp['hidden'],True,cp['num_layers']); model.load_state_dict(cp['state_dict']); model.eval()
            modes=predict_modes(model,sample['graph'],cp['params'],cp['presence_threshold'])
            _,curve=broaden([m['position'] for m in modes],[m['height'] for m in modes],spectrum)
        ax.plot(grid,truth/max(truth),label='Reference',linewidth=1.2)
        ax.plot(grid,curve/max(curve) if max(curve)>0 else curve,label='Prediction',linewidth=1.0,alpha=.8)
        ax.set_title(key); ax.set_ylim(bottom=0); ax.grid(alpha=.15)
    axes.flat[0].legend(); fig.supxlabel('Wavenumber (cm$^{-1}$)'); fig.supylabel('Intensity / individual maximum')
    fig.suptitle(f"Example: source Excel row {sample['graph']['row']}; {sample['graph']['canonical']}")
    fig.tight_layout(); fig.savefig(out/'example_spectra.png',dpi=140); plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--records',required=True); p.add_argument('--out',required=True); a=p.parse_args(); plot_results(a.records,a.out)
