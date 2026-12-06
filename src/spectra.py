"""谐振线展宽、曲线预处理及可解释的一对一峰匹配。"""
import numpy as np
from scipy.signal import find_peaks, savgol_filter, peak_widths
from scipy.optimize import linear_sum_assignment
from scipy.integrate import trapezoid
from .chem import parse_array

def broaden(freq, intensity, config):
    f=parse_array(freq,'频率'); a=parse_array(intensity,'强度')
    if f.ndim != 1 or a.ndim != 1 or len(f)!=len(a): raise ValueError('频率与强度长度不一致')
    if np.any(a<0): raise ValueError('强度为负')
    x=np.arange(config['min'],config['max']+config['step']/2,config['step'])
    d=x[:,None]-f[None,:]*config.get('scale',1.0); w=config['width']
    if w<=0: raise ValueError('线宽必须为正')
    if config['shape']=='gaussian': kernel=np.exp(-.5*(d/w)**2)
    elif config['shape']=='lorentzian': kernel=1/(1+(d/w)**2)
    else: raise ValueError('未知线形')
    return x,kernel@a

def process_curve(x,y,kind='absorbance',baseline=False,smooth=0,prominence=.05):
    """最低值基线；Savitzky-Golay 平滑；面积是峰宽内梯形积分估计。"""
    x=parse_array(x,'波数'); y=parse_array(y,'光谱')
    if x.ndim!=1 or y.shape!=x.shape or len(x)<3 or len(np.unique(x))!=len(x): raise ValueError('曲线长度不符、太短或波数重复')
    ix=np.argsort(x); x=x[ix]; y=y[ix]
    if kind in ('transmittance','percent'):
        if kind=='percent': y=y/100
        if np.any((y<=0)|(y>1)): raise ValueError('透过率必须在 (0,1]')
        y=-np.log10(y)
    elif kind!='absorbance': raise ValueError('未知光谱类型')
    if baseline: y=y-np.min(y)
    if smooth:
        if smooth<3 or smooth%2==0 or smooth>len(y): raise ValueError('平滑窗口需为不超过曲线长度的奇数')
        y=savgol_filter(y,smooth,2)
    ids,_=find_peaks(y,prominence=prominence)
    widths=peak_widths(y,ids,rel_height=.5) if len(ids) else [[],[],[],[]]
    peaks=[]
    for k,i in enumerate(ids):
        lo=max(0,int(widths[2][k])); hi=min(len(x)-1,int(np.ceil(widths[3][k])))
        peaks.append({'position':float(x[i]),'height':float(y[i]),'area_estimate':float(trapezoid(y[lo:hi+1],x[lo:hi+1]))})
    return x,y,peaks

def match_peaks(experimental,predicted,tolerance=30,measurement_range=None,intensity_weight=0):
    """最大化容差内匹配数量，再最小化位置偏差；强度比较为可选相对值。"""
    if tolerance<=0 or not 0<=intensity_weight<=1: raise ValueError('匹配参数无效')
    e=[p for p in experimental if measurement_range is None or measurement_range[0]<=p['position']<=measurement_range[1]]
    p=[q for q in predicted if measurement_range is None or measurement_range[0]<=q['position']<=measurement_range[1]]
    pairs=[]
    if e and p:
        d=np.abs(np.array([z['position'] for z in e])[:,None]-np.array([z['position'] for z in p])[None,:])
        # dummy 列惩罚大于所有合格边之和，优先最大匹配数。
        penalty=(min(len(e),len(p))+1)*2
        cost=np.concatenate([np.where(d<=tolerance,d/tolerance,penalty*2),np.full((len(e),len(e)),penalty)],axis=1)
        rows,cols=linear_sum_assignment(cost)
        pairs=[(i,j) for i,j in zip(rows,cols) if j<len(p) and d[i,j]<=tolerance]
    ei={i for i,j in pairs}; pj={j for i,j in pairs}
    coverage=len(pairs)/len(e) if e else 0.; precision=len(pairs)/len(p) if p else 0.
    position=np.mean([1-abs(e[i]['position']-p[j]['position'])/tolerance for i,j in pairs]) if pairs else 0.
    score=.4*coverage+.3*precision+.3*position
    if intensity_weight:
        if not all('height' in z for z in e+p): raise ValueError('强度匹配需要所有峰提供 height')
        em=max([abs(z['height']) for z in e] or [0]); pm=max([abs(z['height']) for z in p] or [0])
        ins=np.mean([1-abs(e[i]['height']/em-p[j]['height']/pm) for i,j in pairs]) if pairs and em and pm else 0
        score=(1-intensity_weight)*score+intensity_weight*ins
    return {'score':float(score),'coverage':coverage,'precision':precision,'position_score':float(position),
            'matches':[{'experimental':e[i]['position'],'predicted':p[j]['position'],'delta':p[j]['position']-e[i]['position'], **({'experimental_height':e[i]['height'],'predicted_height':p[j]['height']} if 'height' in e[i] and 'height' in p[j] else {})} for i,j in pairs],
            'unmatched_experimental':[v for i,v in enumerate(e) if i not in ei], 'unmatched_predicted':[v for j,v in enumerate(p) if j not in pj]}
