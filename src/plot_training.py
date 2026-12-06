"""绘制已有训练与验证损失，不触发训练。"""
import argparse, json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def plot_history(path,out):
    data=json.loads(Path(path).read_text(encoding='utf-8')); history=data['history']; best=data['summary']['best_epoch']
    fig,ax=plt.subplots(figsize=(8,4.5)); x=[r['epoch'] for r in history]
    ax.plot(x,[r['train_loss'] for r in history],label='Training loss')
    ax.plot(x,[r['validation_loss'] for r in history],label='Validation loss')
    ax.axvline(best,linestyle='--',color='grey',label=f'Best validation: epoch {best}')
    ax.set_xlabel('Epoch'); ax.set_ylabel('Weighted set loss'); ax.grid(alpha=.2); ax.legend(); fig.tight_layout(); fig.savefig(out,dpi=150); plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--history',required=True); p.add_argument('--out',required=True); a=p.parse_args(); plot_history(a.history,a.out)
