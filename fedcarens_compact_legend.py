#!/usr/bin/env python3
"""FedCareNS learned reliability-gated evidence pipeline, v3.0.

NO results are hardcoded. Parameter selection uses validation data only.
The held-out test set is used solely to report results, never to choose models.
Supports MedMNIST NPZ files already stored in --data-dir.
"""
from __future__ import annotations
import argparse, copy, hashlib, json, math, random, time
from dataclasses import asdict, dataclass
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from scipy.special import expit, logit
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from scipy.ndimage import gaussian_filter
from scipy.stats import wilcoxon
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (roc_auc_score, average_precision_score, f1_score,
    accuracy_score, balanced_accuracy_score, log_loss)
from sklearn.model_selection import train_test_split
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

DATASETS = ('pathmnist','octmnist','tissuemnist','bloodmnist','organamnist')
BASELINES = ('FedProx-NS','FedAdam-NS','FedVSA-NS','Tuned-Fixed-NS','Entropy-NS','Validation-Agg-NS')
MAIN = BASELINES + ('FedCareNS',)
ABLATIONS = ('Neural-only','Symbolic-only','Fixed-NS','AF-only','RAA-only','KD-only',
             'RAA+KD','AF+RAA','AF+KD','FedCareNS','No-Reliability-KD','ValAgg-only')
METRICS = ('AUROC','AUPRC','MacroF1','Accuracy','BalancedAccuracy','Brier','ECE','KC',
           'CorrectedErrors','IntroducedErrors','CorrectionNet')

@dataclass
class Config:
    data_dir: str = 'data'
    out_dir: str = 'results_v2'
    datasets: tuple = DATASETS
    seeds: tuple = (11,22,33,44,55)
    clients: int = 5
    rounds: int = 20
    local_epochs: int = 1
    batch_size: int = 256
    lr: float = 0.001
    alpha: float = 0.5
    kd_weight: float = 0.10
    gate_epochs: int = 100
    gate_patience: int = 12
    gate_lr: float = 0.008
    prox_mu: float = 0.01
    conditions: tuple = ((1.0,0.0),(0.5,0.0),(0.25,0.0),(0.1,0.0),
                         (1.0,0.1),(1.0,0.2),(1.0,0.4),
                         (0.25,0.2),(0.1,0.2),(0.1,0.4))
    degradation: str = 'occlusion'
    heterogeneous: bool = False
    max_train: int = 0
    max_val: int = 0
    max_test: int = 0
    num_workers: int = 0
    device: str = 'auto'
    round_checkpoints: tuple = (5,10,15,20,30,40,50)
    individual_plots: bool = False
    round_eval_step: int = 1  # 1 = record genuinely evaluated values at every round


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    try: torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception: pass


def get_device(name):
    if name != 'auto': return torch.device(name)
    if torch.cuda.is_available(): return torch.device('cuda')
    if hasattr(torch.backends,'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def to_chw(x):
    x=np.asarray(x)
    if x.ndim==3: x=x[...,None]
    if x.ndim!=4: raise ValueError(f'Images must be N,H,W[,C], got {x.shape}')
    if x.shape[-1] not in (1,3) and x.shape[1] in (1,3): return x.astype('float32') / (255 if x.max()>1 else 1)
    if x.shape[-1] not in (1,3): raise ValueError(f'Unexpected channels {x.shape}')
    x=x.astype('float32'); x/=255 if x.max()>1 else 1
    return x.transpose(0,3,1,2)


def subset(x,y,limit,seed):
    if limit<=0 or len(y)<=limit: return x,y
    # Reproducible proportional split; if rare classes prohibit stratification, fallback.
    try:
        idx, _=train_test_split(np.arange(len(y)),train_size=limit,
                                random_state=seed,stratify=y)
    except ValueError:
        idx=np.random.default_rng(seed).choice(len(y),limit,replace=False)
    return x[idx],y[idx]


def load_npz(data_dir,dataset,cfg):
    path=Path(data_dir)/f'{dataset}.npz'
    if not path.exists():
        raise FileNotFoundError(f'{path} not found. Put the MedMNIST .npz files in --data-dir.')
    d=np.load(path,allow_pickle=False)
    result={}
    for j,(key,cap) in enumerate((('train',cfg.max_train),('val',cfg.max_val),('test',cfg.max_test))):
        x=to_chw(d[f'{key}_images']); y=d[f'{key}_labels'].reshape(-1).astype(int)
        x,y=subset(x,y,cap,100+j)
        result[key]=(x,y)
    result['classes']=int(max(np.max(result[k][1]) for k in ('train','val','test'))+1)
    result['channels']=result['train'][0].shape[1]
    return result


def client_proportions(y,clients,alpha,seed):
    rng=np.random.default_rng(seed)
    return {int(c):rng.dirichlet([alpha]*clients) for c in np.unique(y)}


def split_by_client(y,proportions,seed):
    rng=np.random.default_rng(seed)
    parts=[[] for _ in range(len(next(iter(proportions.values()))))]
    for c in np.unique(y):
        ix=np.flatnonzero(y==c); rng.shuffle(ix)
        p=proportions.get(int(c))
        if p is None: p=np.full(len(parts),1/len(parts))
        pieces=np.split(ix,(np.cumsum(p)[:-1]*len(ix)).astype(int))
        for i,piece in enumerate(pieces): parts[i].extend(piece.tolist())
    return [np.array(v,dtype=int) for v in parts]


def sample_scarce(indices,y,rho,seed):
    if rho>=1: return indices
    rng=np.random.default_rng(seed); selected=[]
    for c in np.unique(y[indices]):
        ix=indices[y[indices]==c]
        n=max(1,int(round(len(ix)*rho)))
        selected.extend(rng.choice(ix,min(n,len(ix)),replace=False).tolist())
    return np.array(selected,dtype=int)


def degrade(x,level,style,seed):
    if level<=0: return x.copy()
    rng=np.random.default_rng(seed); out=x.copy()
    if style=='occlusion':
        _,_,h,w=x.shape
        side=min(h,w,max(1,int(round(math.sqrt(level)*min(h,w)))))
        for i in range(len(out)):
            top=int(rng.integers(0,h-side+1)); left=int(rng.integers(0,w-side+1))
            out[i,:,top:top+side,left:left+side]=0
    elif style=='noise':
        out=np.clip(out+rng.normal(0,level*0.7,size=out.shape).astype('float32'),0,1)
    elif style=='blur':
        sigma=level*4
        out=gaussian_filter(out,sigma=(0,0,sigma,sigma)).astype('float32')
    else: raise ValueError(style)
    return out


def descriptors(x):
    g=x.mean(axis=1); n=len(g); h,w=g.shape[1:]
    ys=slice(h//4,3*h//4); xs=slice(w//4,3*w//4)
    parts=[g.mean((1,2)),g.std((1,2))]
    for q in (0.1,0.5,0.9): parts.append(np.quantile(g,q,axis=(1,2)))
    parts += [np.abs(np.diff(g,axis=1)).mean((1,2)),
              np.abs(np.diff(g,axis=2)).mean((1,2)),
              g[:,ys,xs].mean((1,2)),g[:,ys,xs].std((1,2))]
    for t in (0.25,0.5,0.75): parts.append((g>t).mean((1,2)))
    for channel in range(x.shape[1]):
        parts += [x[:,channel].mean((1,2)),x[:,channel].std((1,2))]
    return np.stack(parts,axis=1).astype('float32')


def tree_probs(tree,x,c):
    p=np.full((len(x),c),1e-6,dtype='float64')
    if len(x): p[:,tree.classes_.astype(int)] = tree.predict_proba(descriptors(x))
    return p/p.sum(axis=1,keepdims=True)



def image_quality_features(x):
    """Observed image statistics (not the known corruption parameter or test label)."""
    g=x.mean(axis=1)
    horiz=np.abs(np.diff(g,axis=2)).mean(axis=(1,2))
    vert=np.abs(np.diff(g,axis=1)).mean(axis=(1,2))
    spread=g.std(axis=(1,2))
    zeros=(g < 0.015).mean(axis=(1,2))
    sat=(g > 0.985).mean(axis=(1,2))
    return np.stack([spread,horiz,vert,zeros,sat],axis=1).astype(np.float32)


def symbolic_features(symbolic, x, rho, client_id, client_count):
    eps=1e-8
    conf=np.max(symbolic,axis=1)
    margin=np.sort(symbolic,axis=1)[:,-1]-np.sort(symbolic,axis=1)[:,-2]
    entropy=-(symbolic*np.log(np.clip(symbolic,eps,1))).sum(1)/np.log(symbolic.shape[1])
    q=image_quality_features(x)
    return np.column_stack([conf, margin, entropy, q,
                            np.full(len(x),rho),
                            np.full(len(x),client_id/max(1,client_count-1))]).astype(np.float32)


def fit_symbolic_reliability(clients):
    """Pooled calibration from val_agg only, with shrunk constant fallback."""
    xs=[]; ys=[]
    for c in clients:
        b=c['val_agg']
        if len(b['y'])==0: continue
        xs.append(symbolic_features(b['sym'],b['x'],c['rho'],c['id'],len(clients)))
        ys.append((b['sym'].argmax(1)==b['y']).astype(int))
    xx=np.concatenate(xs); yy=np.concatenate(ys)
    if len(np.unique(yy))<2 or min(np.bincount(yy))<3:
        return None,float((yy.sum()+2*yy.mean())/(len(yy)+2))
    model=LogisticRegression(C=0.15,max_iter=300,class_weight=None,random_state=42)
    model.fit(xx,yy)
    return model,float(yy.mean())


def predict_symbolic_reliability(model,fallback,sym,x,rho,cid,k):
    if len(sym)==0: return np.zeros(0,dtype=np.float32)
    if model is None: return np.full(len(sym),fallback,dtype=np.float32)
    z=symbolic_features(sym,x,rho,cid,k)
    return np.clip(model.predict_proba(z)[:,1],0.03,0.97).astype(np.float32)

def prepare(data,cfg,rho,delta,seed):
    props=client_proportions(data['train'][1],cfg.clients,cfg.alpha,seed)
    partitions={split:split_by_client(data[split][1],props,seed+100*j)
                for j,split in enumerate(('train','val','test'))}
    clients=[]
    for cid in range(cfg.clients):
        ci={'id':cid}
        local_delta=float(np.clip(delta*(0.6+0.2*cid) if cfg.heterogeneous else delta,0,0.9))
        ci['delta']=local_delta; ci['rho']=rho
        for j,split in enumerate(('train','val','test')):
            x,y=data[split]
            ix=partitions[split][cid]
            if split=='train': ix=sample_scarce(ix,y,rho,seed+cid*777)
            ci[split]={'x':degrade(x[ix],local_delta,cfg.degradation,seed+cid*1009+j),
                       'y':y[ix]}
        # Divide local validation into separate aggregator/reliability and fusion-tuning sets.
        ny=len(ci['val']['y']); ix=np.random.default_rng(seed+cid+9021).permutation(ny)
        half=ny//2
        ci['val_agg']={k:v[ix[:half]] for k,v in ci['val'].items()}
        ci['val_fuse']={k:v[ix[half:]] for k,v in ci['val'].items()}
        if len(ci['train']['y'])<2: raise RuntimeError('Client received too few samples. Increase data or alpha.')
        tree=DecisionTreeClassifier(max_depth=5,min_samples_leaf=20,
                                    class_weight='balanced',random_state=seed+cid)
        tree.fit(descriptors(ci['train']['x']),ci['train']['y'])
        ci['tree']=tree
        for split in ('train','val_agg','val_fuse','test'):
            ci[split]['sym']=tree_probs(tree,ci[split]['x'],data['classes'])
        # Shrunk client-level symbolic validation correctness, NOT a test statistic.
        vy=ci['val_agg']['y']; sp=ci['val_agg']['sym']
        correct=(sp.argmax(1)==vy).sum()
        ci['sym_rel']=float((correct+2/data['classes'])/(len(vy)+2))
        clients.append(ci)
    rel_model, rel_prior=fit_symbolic_reliability(clients)
    for ci in clients:
        for split in ('train','val_agg','val_fuse','test'):
            b=ci[split]
            b['sym_weight']=predict_symbolic_reliability(rel_model,rel_prior,
                b['sym'],b['x'],ci['rho'],ci['id'],len(clients))
    return clients


class CNN(nn.Module):
    def __init__(self,channels,classes):
        super().__init__()
        self.features=nn.Sequential(
            nn.Conv2d(channels,32,3,padding=1),nn.BatchNorm2d(32),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,padding=1),nn.BatchNorm2d(64),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(64,96,3,padding=1),nn.BatchNorm2d(96),nn.ReLU(),nn.AdaptiveAvgPool2d(1))
        self.head=nn.Linear(96,classes)
    def forward(self,x): return self.head(self.features(x).flatten(1))


def aggregate(states,weights):
    out={}
    for k in states[0]:
        if states[0][k].is_floating_point():
            out[k]=sum(float(w)*state[k] for w,state in zip(weights,states))
        else: out[k]=states[0][k].clone()
    return out


@torch.no_grad()
def predict(net,x,device,batch=1024):
    net.eval(); outputs=[]
    for start in range(0,len(x),batch):
        z=net(torch.from_numpy(x[start:start+batch]).to(device))
        outputs.append(torch.softmax(z,dim=1).cpu().numpy())
    return np.concatenate(outputs) if outputs else np.empty((0,net.head.out_features))


def fit_local(global_model,client,device,cfg,algorithm,kd):
    net=copy.deepcopy(global_model); net.train()
    reference={n:p.detach().clone() for n,p in net.named_parameters()}
    b=client['train']; x=torch.from_numpy(b['x']); y=torch.from_numpy(b['y']).long()
    sym=torch.from_numpy(b['sym'].astype('float32'))
    reliability=torch.from_numpy(b['sym_weight'].astype('float32'))
    loader=DataLoader(TensorDataset(x,y,sym,reliability),batch_size=cfg.batch_size,shuffle=True,
                      num_workers=cfg.num_workers)
    optim=torch.optim.Adam(net.parameters(),lr=cfg.lr)
    for _ in range(cfg.local_epochs):
        for bx,by,bs,br in loader:
            bx=bx.to(device); by=by.to(device); bs=bs.to(device); br=br.to(device)
            optim.zero_grad(set_to_none=True)
            logits=net(bx); loss=nn.functional.cross_entropy(logits,by)
            if kd:
                kl=nn.functional.kl_div(nn.functional.log_softmax(logits,dim=1),
                    bs,reduction='none').sum(dim=1)
                teacher_weight=br.detach() if kd=='weighted' else torch.ones_like(br)
                loss=loss+cfg.kd_weight*(kl*teacher_weight).mean()
            if algorithm=='FedProx':
                loss=loss+0.5*cfg.prox_mu*sum((p-reference[n]).square().sum()
                                            for n,p in net.named_parameters())
            loss.backward(); optim.step()
    return net


def concat_clients(clients,split):
    x=np.concatenate([c[split]['x'] for c in clients])
    y=np.concatenate([c[split]['y'] for c in clients])
    sym=np.concatenate([c[split]['sym'] for c in clients])
    owner=np.concatenate([np.full(len(c[split]['y']),i,dtype=int)
                          for i,c in enumerate(clients)])
    return x,y,sym,owner


def quality_weights(models,clients,device,mode):
    sizes=np.array([len(c['train']['y']) for c in clients],float)
    if mode=='FedAvg' or mode=='FedProx' or mode=='FedAdam': return sizes/sizes.sum()
    val_acc=[]; agreement=[]; val_loss=[]
    for model,c in zip(models,clients):
        b=c['val_agg']; p=predict(model,b['x'],device)
        if len(b['y']):
            val_acc.append(accuracy_score(b['y'],p.argmax(1)))
            agreement.append(np.mean(p.argmax(1)==b['sym'].argmax(1)))
            val_loss.append(log_loss(b['y'],p,labels=np.arange(p.shape[1])))
        else:
            val_acc.append(0); agreement.append(0); val_loss.append(10)
    if mode=='FedVSA':
        q=-np.array(val_loss); q=np.exp((q-q.max())/0.5); return q/q.sum()
    if mode=='VAL':
        q=np.asarray(val_acc);q=np.exp((q-q.max())/0.35);return q/q.sum()
    # Resource-aware: reliability from held-out validation + observed image quality.
    availability=np.sqrt(sizes/max(sizes.max(),1))
    symbolic_quality=np.array([c['sym_rel'] for c in clients])
    # measured image contrast/edge strength, independent of known delta
    quality=np.array([image_quality_features(c['val_agg']['x'])[:,0:3].mean()
                      if len(c['val_agg']['y']) else 0.0 for c in clients])
    quality=quality/(quality.max()+1e-8)
    # Neural predictive quality is weighted more than agreement with a potentially wrong tree.
    q=0.15*availability+0.50*np.array(val_acc)+0.20*symbolic_quality+0.15*quality
    q=np.exp((q-q.max())/0.40)
    q=np.clip(q/q.sum(),0.04,0.65)
    return q/q.sum()


def adam_server(current,states,weights,memory,lr=0.001):
    delta={k:sum(float(w)*(s[k]-current[k]) for w,s in zip(weights,states))
           for k in current if current[k].is_floating_point()}
    if memory is None:
        memory={'m':{k:torch.zeros_like(v) for k,v in delta.items()},
                'v':{k:torch.zeros_like(v) for k,v in delta.items()},'t':0}
    memory['t']+=1; t=memory['t']
    for k,v in delta.items():
        memory['m'][k]=.9*memory['m'][k]+.1*v
        memory['v'][k]=.99*memory['v'][k]+.01*v.square()
        current[k]=current[k]+lr*(memory['m'][k]/(1-.9**t))/(memory['v'][k]/(1-.99**t)).sqrt().add(1e-3)
    return current,memory


def metrics(y,p,sym=None,ref=None):
    nclass=p.shape[1]; yy=(y[:,None]==np.arange(nclass)[None,:]).astype(int)
    try: auc=float(roc_auc_score(yy,p,average='macro'))
    except ValueError: auc=np.nan
    try: ap=float(average_precision_score(yy,p,average='macro'))
    except ValueError: ap=np.nan
    pred=p.argmax(1); brier=np.mean((yy-p)**2)
    conf=p.max(axis=1); bins=np.linspace(0,1,16); ece=0.
    for lo,hi in zip(bins[:-1],bins[1:]):
        mask=(conf>lo)&(conf<=hi)
        if mask.any(): ece+=mask.mean()*abs((pred[mask]==y[mask]).mean()-conf[mask].mean())
    result={'AUROC':auc,'AUPRC':ap,'MacroF1':float(f1_score(y,pred,average='macro',zero_division=0)),
            'Accuracy':float(accuracy_score(y,pred)),
            'BalancedAccuracy':float(balanced_accuracy_score(y,pred)),
            'Brier':float(brier),'ECE':float(ece),
            'KC':float(np.mean(pred==sym.argmax(1))) if sym is not None else np.nan,
            'CorrectedErrors':np.nan,'IntroducedErrors':np.nan,'CorrectionNet':np.nan}
    if ref is not None:
        old=ref.argmax(1); improved=np.mean((old!=y)&(pred==y))
        harmed=np.mean((old==y)&(pred!=y))
        result.update(CorrectedErrors=float(improved),IntroducedErrors=float(harmed),
                      CorrectionNet=float(improved-harmed))
    return result



def temperature_fit(neural_prob,y):
    """Choose temperature by val_agg negative log likelihood, never test."""
    if len(y)<8: return 1.0
    def nll(t):
        v=temperature_apply(neural_prob,t)
        return log_loss(y,v,labels=np.arange(v.shape[1]))
    res=minimize_scalar(nll,bounds=(0.55,4.5),method='bounded',options={'xatol':0.05})
    return float(res.x) if res.success else 1.0


def temperature_apply(p,temp):
    z=np.log(np.clip(p,1e-7,1))/max(temp,0.05)
    z-=z.max(axis=1,keepdims=True)
    v=np.exp(z)
    return (v/v.sum(axis=1,keepdims=True)).astype(np.float32)


def gate_features(neural,sym,clients,owner,split):
    n=len(neural);eps=1e-7
    def entropy(p):
        return -(p*np.log(np.clip(p,eps,1))).sum(1)/np.log(p.shape[1])
    nsort=np.sort(neural,axis=1);ssort=np.sort(sym,axis=1)
    nconf=nsort[:,-1];sconf=ssort[:,-1]
    nmargin=nsort[:,-1]-nsort[:,-2];smargin=ssort[:,-1]-ssort[:,-2]
    sr=np.concatenate([c[split]['sym_weight'] for c in clients])
    nr=np.zeros(n,dtype=np.float32)
    quality=np.concatenate([image_quality_features(c[split]['x']) for c in clients])
    for i,c in enumerate(clients):
        nr[owner==i]=c.get('neural_rel',0.5)
    rho=np.array([clients[int(i)]['rho'] for i in owner])
    agreement=(neural.argmax(1)==sym.argmax(1)).astype(float)
    # No test labels or injected degradation parameter used as gate inputs.
    return np.column_stack([nconf,sconf,nmargin,smargin,entropy(neural),entropy(sym),
                            sr,nr,quality,1-rho,agreement]).astype(np.float32)


class ReliabilityGate(nn.Module):
    def __init__(self,in_features):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(in_features,16),nn.ReLU(),
                               nn.Linear(16,8),nn.ReLU(),nn.Linear(8,1))
    def forward(self,x):
        return torch.sigmoid(self.net(x)).reshape(-1)


def fit_gate(y,neural,sym,features,seed,cfg):
    """Fit on val_fuse; internal holdout is used only for early stopping."""
    if len(y)<24: return None,None,None
    set_seed(seed+817)
    rng=np.random.default_rng(seed+817)
    order=rng.permutation(len(y));cut=max(12,int(len(order)*0.8))
    tr,es=order[:cut],order[cut:]
    if len(es)<5: return None,None,None
    center=features[tr].mean(0);scale=features[tr].std(0).clip(min=0.05)
    xx=torch.tensor(np.clip((features-center)/scale,-8,8),dtype=torch.float32)
    nn_p=torch.tensor(neural,dtype=torch.float32)
    ss_p=torch.tensor(sym,dtype=torch.float32)
    yy=torch.tensor(y,dtype=torch.long)
    model=ReliabilityGate(features.shape[1]).to('cpu')
    opt=torch.optim.AdamW(model.parameters(),lr=cfg.gate_lr,weight_decay=0.03)
    best_loss=float('inf');best=None;stale=0
    for epoch in range(cfg.gate_epochs):
        model.train();opt.zero_grad()
        lam=model(xx[tr]).clamp(0.01,0.99)
        fused=(1-lam[:,None])*nn_p[tr]+lam[:,None]*ss_p[tr]
        ce=-torch.log(fused[torch.arange(len(tr)),yy[tr]].clip(min=1e-7)).mean()
        # discourages overconfident gate and unnecessary deviation from 0.5
        loss=ce+0.003*((lam-0.5)**2).mean()
        loss.backward();opt.step()
        model.eval()
        with torch.no_grad():
            lam2=model(xx[es]).clamp(0.01,0.99)
            p=(1-lam2[:,None])*nn_p[es]+lam2[:,None]*ss_p[es]
            metric=float(-torch.log(p[torch.arange(len(es)),yy[es]].clip(min=1e-7)).mean())
        if metric<best_loss-1e-5:
            best_loss=metric;best=copy.deepcopy(model.state_dict());stale=0
        else:
            stale+=1
            if stale>=cfg.gate_patience: break
    if best is None: return None,None,None
    model.load_state_dict(best);model.eval()
    return model,center,scale


def apply_gate(model,center,scale,features,neural,sym):
    if model is None: return neural.copy(),np.zeros(len(neural),dtype=np.float32)
    x=torch.tensor(np.clip((features-center)/scale,-8,8),dtype=torch.float32)
    with torch.no_grad(): weight=model(x).numpy().clip(0.01,0.99)
    return (1-weight[:,None])*neural+weight[:,None]*sym,weight

def relmeta(clients,owner,neural,split,device,models=None):
    sr=np.array([clients[i]['sym_rel'] for i in owner]); dr=np.array([clients[i]['delta'] for i in owner])
    rho=np.array([clients[i]['rho'] for i in owner])
    # Neural reliability must come from held-out val_agg, never test labels.
    nr=np.zeros(len(owner))
    for i,c in enumerate(clients):
        if models is not None:
            m=models[i]; b=c['val_agg']; v=predict(m,b['x'],device)
        else:
            b=c['val_agg']; v=predict(neural,b['x'],device)
        acc=((v.argmax(1)==b['y']).sum()+2/neural.head.out_features)/(len(b['y'])+2)
        nr[owner==i]=float(acc)
    return sr,nr,dr,rho


def fusion(neural,symbolic,sr,nr,delta,rho,parameters):
    """Reliability gate: relative client validation reliability + per-image entropy/confidence.
    Reliability terms learned only from validation aggregation halves.
    """
    bias,temp,uncertainty_weight,symbol_conf_weight,scarcity_weight,degradation_weight=parameters
    eps=1e-4
    ent=-(neural*np.log(np.clip(neural,eps,1))).sum(axis=1)/np.log(neural.shape[1])
    nconf=neural.max(1); sconf=symbolic.max(1)
    gate=(bias+(logit(np.clip(sr,eps,1-eps))-logit(np.clip(nr,eps,1-eps)))/temp
          +uncertainty_weight*ent+symbol_conf_weight*(sconf-nconf)
          +scarcity_weight*(1-rho)+degradation_weight*delta)
    lam=np.clip(expit(gate),0.01,0.95)
    p=(1-lam[:,None])*neural+lam[:,None]*symbolic
    return p,lam


def pick_on_validation(neural,sym,y,sr,nr,delta,rho,kind):
    """Declared tuning objective: AUROC + AUPRC + F1, with fixed weights.
    Always include neural-only as a candidate, so experiments can reveal fusion failure.
    """
    options=[]
    if kind=='reliability':
        for temp in (0.5,1.,2.):
            for bias in (-2.,-1.,0.,1.):
                for ent in (0.,0.5):
                    options.append((bias,temp,ent,1.,0.,0.))
    elif kind=='entropy':
        for bias in (-2.,-1.,0.,1.):
            for ent in (0.,0.5,1.,2.):
                options.append((bias,1e6,ent,0.,0.,0.))
    elif kind=='fixed':
        return max((0.,0.25,0.5,0.75,1.),
                   key=lambda w:score(metrics(y,(1-w)*neural+w*sym))),None
    else: raise ValueError(kind)
    best=(-np.inf,None)
    for params in options:
        p,_=fusion(neural,sym,sr,nr,delta,rho,params)
        val=score(metrics(y,p))
        if val>best[0]: best=(val,params)
    baseline=score(metrics(y,neural))
    if baseline>=best[0]: return None,'neural_only'
    return best[1],'fusion'


def score(m):
    # Prespecified validation objective. Do not tune on held-out test.
    values=(m['AUROC'],m['AUPRC'],m['MacroF1'])
    if any(not np.isfinite(x) for x in values): return -np.inf
    return float(0.5*values[0]+0.25*values[1]+0.25*values[2])


def infer(model,clients,split,device):
    x,y,sym,owner=concat_clients(clients,split)
    return x,y,sym,owner,predict(model,x,device)


def chosen_checkpoints(rounds, specified):
    # Plot only requested checkpoints; always include the final round.
    selected={int(r) for r in specified if 1 <= int(r) <= rounds}
    selected.add(int(rounds))
    return tuple(sorted(selected))


def checkpoint_validation(model, clients, cfg, name, device, seed):
    """Round-wise *diagnostic* metrics, never test-set metrics.

    Gate fitting/tuning uses val_fuse; curves are evaluated on val_agg.
    val_agg is also used for client-quality weighting and temperature fitting,
    so these curves are descriptive validation diagnostics, not independent
    generalization estimates. Held-out test reporting remains final-round only.
    """
    ax, ay, asym, ao = concat_clients(clients, 'val_agg')
    fx, fy, fsym, fo = concat_clients(clients, 'val_fuse')
    if not len(ay) or not len(fy):
        return []
    ap_raw = predict(model, ax, device)
    fp_raw = predict(model, fx, device)
    temp = temperature_fit(ap_raw, ay)
    ap = temperature_apply(ap_raw, temp)
    fp = temperature_apply(fp_raw, temp)
    neural_rel = {}
    for cid, c in enumerate(clients):
        block = c['val_agg']
        loc = temperature_apply(predict(model, block['x'], device), temp)
        correct = (loc.argmax(1) == block['y']).sum()
        neural_rel[cid] = (correct + 2 / ap.shape[1]) / (len(block['y']) + 2)
    for cid, c in enumerate(clients):
        c['neural_rel'] = float(neural_rel[cid])
    rows=[]
    def add(method, pp):
        m=metrics(ay, pp, asym)
        rows.append({'Method':method, **{k:m[k] for k in
                     ('AUROC','AUPRC','MacroF1','Accuracy','BalancedAccuracy','Brier','ECE','KC')}})
    if name=='AVG':
        add('Neural-only',ap)
        add('Fixed-NS',.5*(ap+asym))
        sr=np.array([clients[i]['sym_rel'] for i in fo]); nr=np.array([neural_rel[int(i)] for i in fo]);
        dr=np.array([clients[i]['delta'] for i in fo]);rho=np.array([clients[i]['rho'] for i in fo])
        fixedw,_=pick_on_validation(fp,fsym,fy,sr,nr,dr,rho,'fixed')
        add('Tuned-Fixed-NS',(1-fixedw)*ap+fixedw*asym)
        pars,_=pick_on_validation(fp,fsym,fy,sr,nr,dr,rho,'entropy')
        if pars is None: add('Entropy-NS',ap)
        else:
            sr2=np.array([clients[i]['sym_rel'] for i in ao]);nr2=np.array([neural_rel[int(i)] for i in ao]);
            dr2=np.array([clients[i]['delta'] for i in ao]);rho2=np.array([clients[i]['rho'] for i in ao]);
            ep,_=fusion(ap,asym,sr2,nr2,dr2,rho2,pars)
            add('Entropy-NS',ep)
    mapping={'RAA':['RAA-only'], 'KD':['KD-only'], 'UNWEIGHTED':['No-Reliability-KD'],
             'FULL':['RAA+KD'], 'Prox':['FedProx-NS'],
             'Adam':['FedAdam-NS'], 'VSA':['FedVSA-NS'], 'VAL':['Validation-Agg-NS','ValAgg-only']}
    for label in mapping.get(name,[]):add(label,.5*(ap+asym))
    if name in ('AVG','RAA','KD','FULL'):
        ffeat=gate_features(fp,fsym,clients,fo,'val_fuse')
        afeat=gate_features(ap,asym,clients,ao,'val_agg')
        # Gate trained on val_fuse; val_agg is its plotted validation split.
        gate,center,scale=fit_gate(fy,fp,fsym,ffeat,seed+31,cfg)
        fused,_=apply_gate(gate,center,scale,afeat,ap,asym)
        label={'AVG':'AF-only','RAA':'AF+RAA','KD':'AF+KD','FULL':'FedCareNS'}[name]
        add(label,fused)
    if name=='FULL':
        add('Symbolic-only',asym)
    return rows


def train_one(clients,cfg,algorithm,kd,seed,device,name):
    set_seed(seed)
    channels=clients[0]['train']['x'].shape[1]
    classes=clients[0]['train']['sym'].shape[1]
    global_model=CNN(channels,classes).to(device); memory=None
    history=[];round_metrics=[]
    checkpoints=set(chosen_checkpoints(cfg.rounds,cfg.round_checkpoints))
    # Evaluate intermediate rounds too; do not interpolate sparse observations.
    # The checkpoint rounds remain the only major x-axis labels.
    evaluation_rounds=set(range(1,cfg.rounds+1,max(1,cfg.round_eval_step))) | checkpoints
    for rnd in range(1,cfg.rounds+1):
        local_models=[fit_local(global_model,c,device,cfg,algorithm,kd) for c in clients]
        w=quality_weights(local_models,clients,device,algorithm)
        states=[m.state_dict() for m in local_models]
        if algorithm=='FedAdam':
            state,memory=adam_server(copy.deepcopy(global_model.state_dict()),states,w,memory)
        else: state=aggregate(states,w)
        global_model.load_state_dict(state)
        # This original series is the raw neural validation metric.
        _,vy,vs,_,vp=infer(global_model,clients,'val_fuse',device)
        row={'Round':rnd,'Method':name,'ValAUROC':metrics(vy,vp,vs)['AUROC'],
             'ValMacroF1':metrics(vy,vp,vs)['MacroF1']}
        row.update({f'ClientWeight_{i+1}':float(v) for i,v in enumerate(w)})
        history.append(row)
        if rnd in evaluation_rounds:
            for item in checkpoint_validation(global_model,clients,cfg,name,device,seed+rnd*1009):
                round_metrics.append({'Round':rnd,**item})
    return global_model,pd.DataFrame(history),pd.DataFrame(round_metrics)

def evaluate(cfg,data,dataset,rho,delta,seed,device):
    clients=prepare(data,cfg,rho,delta,seed)
    specs=[('FedAvg',False,'AVG'),('RAA',False,'RAA'),('FedAvg','weighted','KD'),
           ('RAA','weighted','FULL'),('RAA','standard','UNWEIGHTED'),('FedProx',False,'Prox'),
           ('FedAdam',False,'Adam'),('FedVSA',False,'VSA'),('VAL',False,'VAL')]
    trained={};histories=[];round_histories=[]
    for algorithm,kd,name in specs:
        print(f'  {dataset} rho={rho:.2f} delta={delta:.2f} seed={seed} training {name}',flush=True)
        trained[name],hist,round_metric=train_one(clients,cfg,algorithm,kd,seed,device,name)
        if not round_metric.empty:
            for k,v in (('Dataset',dataset),('Rho',rho),('Delta',delta),('Seed',seed)):
                round_metric[k]=v
            round_histories.append(round_metric)
        hist['Dataset']=dataset;hist['Rho']=rho;hist['Delta']=delta;hist['Seed']=seed
        histories.append(hist)
    vx,yv,sv,ov=concat_clients(clients,'val_fuse')
    tx,yt,st,ot=concat_clients(clients,'test')
    valp={};testp={};all_features={};temperature={}
    ax,ay,_,_=concat_clients(clients,'val_agg')
    for name,model in trained.items():
        ap=predict(model,ax,device)
        temperature[name]=temperature_fit(ap,ay)
        # Client neural reliability comes solely from val_agg; avoid test labels.
        for ci,c in enumerate(clients):
            block=c['val_agg']; local=predict(model,block['x'],device)
            local=temperature_apply(local,temperature[name])
            correct=(local.argmax(1)==block['y']).sum()
            c['neural_rel']=float((correct+2/data['classes'])/(len(block['y'])+2))
        valp[name]=temperature_apply(predict(model,vx,device),temperature[name])
        testp[name]=temperature_apply(predict(model,tx,device),temperature[name])
        all_features[name]=(gate_features(valp[name],sv,clients,ov,'val_fuse'),
                            gate_features(testp[name],st,clients,ot,'test'))
    candidates={};params={};fusion_weights={}
    def put(name,p,param=None,w=None):
        candidates[name]=p;params[name]=param
        fusion_weights[name]=float(np.mean(w)) if w is not None else np.nan
    def fixed(name,modelkey,weight):
        put(name,(1-weight)*testp[modelkey]+weight*st,weight)
    def pick_gate(name,modelkey):
        vfeat,tfeat=all_features[modelkey]
        gate,center,scale=fit_gate(yv,valp[modelkey],sv,vfeat,seed,cfg)
        if gate is None:
            put(name,testp[modelkey],{'fallback':'neural'})
        else:
            p,w=apply_gate(gate,center,scale,tfeat,testp[modelkey],st)
            put(name,p,{'type':'learned_reliability_gate','temp':temperature[modelkey]},w)
    put('Neural-only',testp['AVG']);put('Symbolic-only',st)
    fixed('Fixed-NS','AVG',.5)
    fixed('RAA-only','RAA',.5)
    fixed('KD-only','KD',.5)
    fixed('RAA+KD','FULL',.5)
    pick_gate('AF-only','AVG')
    pick_gate('AF+RAA','RAA')
    pick_gate('AF+KD','KD')
    pick_gate('FedCareNS','FULL')
    fixed('FedProx-NS','Prox',.5)
    fixed('FedAdam-NS','Adam',.5)
    fixed('FedVSA-NS','VSA',.5)
    fixed('Validation-Agg-NS','VAL',.5)
    weight,_=pick_on_validation(valp['AVG'],sv,yv,*relmeta(clients,ov,trained['AVG'],'val_agg',device),'fixed')
    fixed('Tuned-Fixed-NS','AVG',weight)
    parameters,mode=pick_on_validation(valp['AVG'],sv,yv,
                     *relmeta(clients,ov,trained['AVG'],'val_agg',device),'entropy')
    if parameters is None:put('Entropy-NS',testp['AVG'],{'mode':'neural'})
    else:
        meta=relmeta(clients,ot,trained['AVG'],'val_agg',device)
        ep,ew=fusion(testp['AVG'],st,*meta,parameters)
        put('Entropy-NS',ep,{'parameters':parameters},ew)
    # Distinct backbone with unweighted (standard) symbolic KL distillation.
    pick_gate('No-Reliability-KD','UNWEIGHTED')
    put('ValAgg-only',candidates['Validation-Agg-NS'],{'same_as':'Validation-Agg-NS'})
    rows=[]
    for method,p in candidates.items():
        m=metrics(yt,p,st,ref=testp['FULL'])
        rows.append({'Dataset':dataset,'Seed':seed,'Rho':rho,'Delta':delta,
                     'Method':method,'Samples':len(yt),
                     'FusionParameters':json.dumps(params[method]),
                     'MeanSymbolicWeight':fusion_weights[method],**m})
    return pd.DataFrame(rows),pd.concat(histories,ignore_index=True),pd.concat(round_histories,ignore_index=True) if round_histories else pd.DataFrame()

def ci95(values,seed=2026):
    a=np.asarray(values,dtype=float);a=a[np.isfinite(a)]
    if not len(a): return (np.nan,np.nan)
    draws=np.random.default_rng(seed).choice(a,size=(2000,len(a)),replace=True).mean(axis=1)
    return tuple(np.quantile(draws,[.025,.975]))


def summarize(results,out):
    results.to_csv(out/'all_results.csv',index=False)
    summary=results.groupby(['Dataset','Rho','Delta','Method'])[list(METRICS)].agg(['mean','std','count'])
    summary.to_csv(out/'full_summary.csv')
    comparisons=[]
    keys=['Dataset','Rho','Delta','Seed']
    proposed=results[results.Method=='FedCareNS'].set_index(keys)
    for baseline in BASELINES:
        base=results[results.Method==baseline].set_index(keys)
        common=proposed.index.intersection(base.index)
        for (dataset,rho,delta),group in proposed.loc[common].reset_index().groupby(['Dataset','Rho','Delta']):
            for metric in ('AUROC','AUPRC','MacroF1','Accuracy','Brier','ECE','KC'):
                p=group.set_index('Seed')[metric]; b=base.loc[common].reset_index()
                b=b[(b.Dataset==dataset)&(b.Rho==rho)&(b.Delta==delta)].set_index('Seed')[metric]
                aligned=p.index.intersection(b.index)
                dif=(p.loc[aligned]-b.loc[aligned]).dropna().values
                if not len(dif): continue
                lo,hi=ci95(dif)
                try: wp=wilcoxon(dif).pvalue if len(dif)>1 else np.nan
                except ValueError: wp=np.nan
                comparisons.append(dict(Dataset=dataset,Rho=rho,Delta=delta,Metric=metric,
                                        Baseline=baseline,NSeeds=len(dif),MeanDifference=np.mean(dif),
                                        CI95Low=lo,CI95High=hi,WilcoxonP=wp))
    pd.DataFrame(comparisons).to_csv(out/'paired_comparisons.csv',index=False)
    # Overall effects: aggregate within seed first, rather than treating many plots as independent replicates.
    overview=results.groupby(['Seed','Method'])[list(METRICS)].mean().reset_index()
    overview.groupby('Method')[list(METRICS)].agg(['mean','std']).to_csv(out/'overall_seed_level.csv')
    ablation=results[results.Method.isin(ABLATIONS)]
    ablation.groupby(['Dataset','Rho','Delta','Method'])[list(METRICS)].mean().to_csv(out/'ablation_summary.csv')
    return overview


# Publication figure design: large readable fonts, above-panel legends, consistent axes.
STYLES={'FedCareNS':('black','o','-'), 'FedProx-NS':('#0072B2','s','--'),
        'FedAdam-NS':('#D55E00','^','-.'),'FedVSA-NS':('#009E73','D',':'),
        'Tuned-Fixed-NS':('#CC79A7','v','--'),'Entropy-NS':('#E69F00','P','--'),
        'Validation-Agg-NS':('#882255','h',':'),
        'No-Reliability-KD':('#117733','*','-.'),
        'Neural-only':('#666666','x','--'),'Fixed-NS':('#0072B2','s','--'),
        'AF-only':('#E69F00','^','--'),'RAA-only':('#009E73','D',':'),
        'KD-only':('#CC79A7','v','-.'),'RAA+KD':('#56B4E9','p','-.'),
        'AF+RAA':('#AA4499','X','--'),'AF+KD':('#882255','h',':'),
        'Symbolic-only':('#777777','x',':')}

# Separate figures for each dataset; large font and four-up readability.
# Figures have a single metric, a top legend, and no four-panel composites.
ROUND_MAIN=('FedCareNS','FedProx-NS','FedAdam-NS','FedVSA-NS',
            'Tuned-Fixed-NS','Entropy-NS','Validation-Agg-NS')
ROUND_ABLATION=('FedCareNS','Neural-only','Fixed-NS','AF-only',
                'RAA-only','KD-only','No-Reliability-KD')
ROUND_DISPLAY=(('AUROC','AUROC'),('AUPRC','AUPRC'),
               ('MacroF1','Macro-F1'),('Accuracy','Accuracy'),
               ('KC','Knowledge consistency'))
ROUND_TICKS=(5,10,15,20,30,40,50)
SHORT_DATASET={'pathmnist':'Path','octmnist':'OCT','tissuemnist':'Tissue',
               'bloodmnist':'Blood','organamnist':'OrganA'}


def configure_plot():
    plt.rcParams.update({
       'font.family':'DejaVu Sans', 'font.size':32,
       'axes.labelsize':40, 'axes.titlesize':40,
       'xtick.labelsize':29, 'ytick.labelsize':29,
       'legend.fontsize':23, 'axes.linewidth':1.6,
       'xtick.major.pad':9, 'ytick.major.pad':9,
       'savefig.dpi':300, 'pdf.fonttype':42, 'ps.fonttype':42,
    })


def save(fig,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(str(path)+'.png',dpi=300,bbox_inches='tight',pad_inches=.14)
    fig.savefig(str(path)+'.pdf',bbox_inches='tight',pad_inches=.14)
    plt.close(fig)


def individual_plot(frame,x,metric,ylabel,methods,path,xlabel,categorical=False,
                    checkpoints=None):
    if frame.empty: return
    methods=[method for method in methods if method in set(frame.Method)]
    if not methods:return
    fig,ax=plt.subplots(figsize=(9.2,8.4))
    for method in methods:
        f=frame[frame.Method==method]
        if f.empty:continue
        mean=f.groupby(x)[metric].mean()
        if categorical:
            present=[name for name in DATASETS if name in mean.index]
            xx=np.arange(len(present)); yy=[float(mean.loc[name]) for name in present]
        else:
            mean=mean.sort_index()
            xx=np.asarray(mean.index,dtype=float);yy=mean.to_numpy(dtype=float)
        color,marker,linestyle=STYLES.get(method,(None,'o','-'))
        # Plot measured values only. Mark a limited number of actual observations
        # to avoid the cluttered dotted appearance in a 4-up paper layout.
        markers = None
        if x == 'Round' and len(xx) > 8:
            markers = [j for j,rv in enumerate(xx) if int(rv) in ROUND_TICKS]
        ax.plot(xx,yy,color=color,marker=marker,linestyle=linestyle,
                markevery=markers, linewidth=3.6 if method=='FedCareNS' else 2.25,
                markersize=8,label=method,solid_joinstyle='round',
                solid_capstyle='round')
    if categorical:
        present=[name for name in DATASETS if name in frame[x].unique()]
        ax.set_xticks(np.arange(len(present)),[SHORT_DATASET[d] for d in present])
        ax.tick_params(axis='x',labelsize=27,rotation=0)
    elif x=='Round':
        available=sorted(set(int(v) for v in frame[x].dropna()))
        fixed=[n for n in ROUND_TICKS if n <= max(available)]
        # The axis is compact: only important rounds are labeled. The curves
        # include intermediate *measured* rounds when round_eval_step=1.
        ax.set_xticks(fixed if fixed else available)
        ax.set_xlim(min(available),max(available))
        ax.tick_params(axis='x',labelsize=29)
        ax.margins(x=.035)
    else:
        ticks=sorted(set(float(v) for v in frame[x].dropna()))
        ax.set_xticks(ticks)
        ax.tick_params(axis='x',labelsize=29)
    ax.set_xlabel(xlabel,labelpad=14)
    ax.set_ylabel(ylabel,labelpad=13)
    ax.grid(True,alpha=.22,linewidth=1)
    ax.tick_params(axis='y',labelsize=29)
    ax.margins(y=.13)
    # Reserve dedicated top space for the legend; never place text over data.
    # Slightly smaller legend labels are necessary to fit seven method names
    # inside a compact-width figure while keeping 40-pt axis labels.
    legend_cols=2 if len(methods)>4 else len(methods)
    # Compact legend: anchor its BOTTOM immediately above the axes instead of
    # anchoring its top to the figure. This removes the large empty band.
    # Keep a shared, non-overlapping legend and leave room for 40-pt labels.
    top = .735 if len(methods)>4 else .805
    fig.subplots_adjust(left=.23,right=.97,bottom=.18,top=top)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center',
               bbox_to_anchor=(.5, top + .012), ncol=legend_cols,
               fontsize=22 if len(methods)>4 else 24, frameon=False,
               columnspacing=.8, handlelength=1.8,
               labelspacing=.22, borderaxespad=0, handletextpad=.42)
    save(fig,path)


def render_curves(results,out,history):
    """Plot each dataset independently; never merge different datasets in a plot."""
    configure_plot()
    display=(('AUROC','AUROC'),('AUPRC','AUPRC'),('MacroF1','Macro-F1'),
             ('Accuracy','Accuracy'),('KC','Knowledge consistency'))
    for dataset,frame in results.groupby('Dataset'):
        root=out/'figures'/dataset/'conditions'
        for condition,x,xlabel,subset in (
            ('scarcity','Rho','Training-data ratio',frame[np.isclose(frame.Delta,0)]),
            ('degradation','Delta','Image degradation',frame[np.isclose(frame.Rho,1)])):
            for group,methods in (('main',ROUND_MAIN),('ablation',ROUND_ABLATION)):
                selected=subset[subset.Method.isin(methods)]
                for metric,label in display:
                    individual_plot(selected,x,metric,label,methods,
                        root/condition/group/f'{dataset}_{condition}_{group}_{metric}',xlabel)


def render_roundwise_comparisons(round_results,out,cfg):
    """One dataset + one metric + one condition per figure.

    Never mix different datasets on the same axes. Data for the existing
    checkpoints are plotted as recorded; missing rounds are never imputed.
    """
    if round_results.empty:return
    configure_plot()
    for dataset,ds in round_results.groupby('Dataset'):
        root=out/'figures'/dataset/'roundwise'
        for (rho,delta),condition in ds.groupby(['Rho','Delta']):
            loc=root/f'rho_{rho:.2f}_delta_{delta:.2f}'
            for group,methods in (('main',ROUND_MAIN),('ablation',ROUND_ABLATION)):
                sub=condition[condition.Method.isin(methods)]
                for metric,label in ROUND_DISPLAY:
                    individual_plot(sub,'Round',metric,label,methods,
                        loc/group/f'{dataset}_{group}_{metric}_roundwise',
                        'Communication round')
    round_results.groupby(['Dataset','Rho','Delta','Round','Method'])[
       [m for m,_ in ROUND_DISPLAY]].agg(['mean','std','count']).to_csv(
       out/'roundwise_method_summary.csv')


def write_interpretation(results,out):
    f=results.groupby('Method')[['AUROC','AUPRC','MacroF1','KC','CorrectionNet']].mean()
    lines=['# Automatically computed reporting checks','',
     'These are descriptive summaries only. Do not state significance without checking paired_comparisons.csv.',
     'The test set was not used to train fusion gates or tune hyperparameters.',
     'CorrectedErrors/IntroducedErrors use the FedCareNS neural backbone as reference.',
     'Knowledge consistency is agreement with a learned tree, NOT clinical correctness.','']
    if 'FedCareNS' in f.index:
        for baseline in BASELINES:
            if baseline not in f.index: continue
            dif=f.loc['FedCareNS']-f.loc[baseline]
            lines.append(f'- FedCareNS vs {baseline}: '+', '.join(
                f'{m} difference {dif[m]:+.4f}' for m in ('AUROC','AUPRC','MacroF1','KC')))
    lines.extend(['', 'Do not claim FedCareNS outperforms every baseline unless actual held-out',
                  'paired differences support that statement across the declared conditions.'])
    (out/'CLAIMS_CHECK.md').write_text('\n'.join(lines)+'\n')


def args():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-dir',default='data');ap.add_argument('--out-dir',default='results_v3')
    ap.add_argument('--datasets',nargs='+',choices=DATASETS,default=list(DATASETS))
    ap.add_argument('--seeds',nargs='+',type=int,default=[11,22,33,44,55])
    ap.add_argument('--rounds',type=int,default=20)
    ap.add_argument('--clients',type=int,default=5)
    ap.add_argument('--alpha',type=float,default=0.5)
    ap.add_argument('--kd-weight',type=float,default=0.10)
    ap.add_argument('--mode',choices=['pilot','main','full'],default='full')
    ap.add_argument('--gate-epochs',type=int,default=100)
    ap.add_argument('--degradation',choices=['occlusion','noise','blur'],default='occlusion')
    ap.add_argument('--heterogeneous',action='store_true')
    ap.add_argument('--max-train',type=int,default=0)
    ap.add_argument('--max-val',type=int,default=0)
    ap.add_argument('--max-test',type=int,default=0)
    ap.add_argument('--round-eval-step',type=int,default=1,
                    help='Evaluate round-wise metrics every N rounds (default: every round; slower but avoids sparse straight lines)')
    ap.add_argument('--round-checkpoints',nargs='+',type=int,default=[5,10,15,20,30,40,50],
                    help='Communication-round checkpoints to report (final round always included)')
    ap.add_argument('--individual-plots',action='store_true',help='Compatibility option: individual metric plots are now the default')
    ap.add_argument('--plots-only',action='store_true',help='Recreate figures from existing result CSVs without retraining')
    ap.add_argument('--device',default='auto');return ap.parse_args()


def main():
    a=args(); c=Config(data_dir=a.data_dir,out_dir=a.out_dir,datasets=tuple(a.datasets),
                       seeds=tuple(a.seeds),rounds=a.rounds,clients=a.clients,alpha=a.alpha,
                       kd_weight=a.kd_weight,degradation=a.degradation,
                       heterogeneous=a.heterogeneous,max_train=a.max_train,
                       max_val=a.max_val,max_test=a.max_test,device=a.device,gate_epochs=a.gate_epochs,
                       round_checkpoints=tuple(a.round_checkpoints),individual_plots=a.individual_plots,
                       round_eval_step=max(1,a.round_eval_step))
    if a.mode=='pilot':
        c.datasets=tuple(c.datasets[:1]);c.seeds=tuple(c.seeds[:1]);c.rounds=min(2,c.rounds)
        c.conditions=((1.,0.),)
        c.max_train=c.max_train or 200;c.max_val=c.max_val or 100;c.max_test=c.max_test or 100
    if a.mode=='main': c.conditions=((1.,0.),(.25,0.),(1.,.2),(.25,.2))
    out=Path(c.out_dir);out.mkdir(parents=True,exist_ok=True)
    if a.plots_only:
        required=[out/'all_results.csv',out/'roundwise_method_metrics.csv']
        missing=[str(path) for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError('Plot-only needs existing CSV files: '+', '.join(missing))
        result=pd.read_csv(required[0]); round_result=pd.read_csv(required[1])
        render_curves(result,out,pd.DataFrame())
        render_roundwise_comparisons(round_result,out,c)
        print('Figures created from existing CSV data:',(out/'figures').resolve(),flush=True)
        return
    device=get_device(c.device)
    metadata={'config':asdict(c),'device':str(device),'pytorch':torch.__version__}
    old_config=out/'config.json'
    if old_config.exists():
        previous=json.loads(old_config.read_text())
        if previous['config']!=json.loads(json.dumps(metadata['config'],default=list)):
            raise RuntimeError('Output folder contains checkpoints with different settings. '
                               'Choose a new --out-dir; do not mix configurations.')
    old_config.write_text(json.dumps(metadata,indent=2,default=list))
    all_results=[];all_history=[];all_rounds=[]
    for dataset in c.datasets:
        data=load_npz(c.data_dir,dataset,c)
        for rho,delta in c.conditions:
            for seed in c.seeds:
                # Per-configuration checkpoints make continuation safe and version separated.
                key=f'{dataset}_r{rho:.2f}_d{delta:.2f}_s{seed}'
                resultfile=out/'checkpoints'/f'{key}_results.csv'
                histfile=out/'checkpoints'/f'{key}_history.csv'
                roundfile=out/'checkpoints'/f'{key}_round_metrics.csv'
                resultfile.parent.mkdir(exist_ok=True)
                if resultfile.exists() and histfile.exists() and roundfile.exists():
                    print('Reusing checkpoint:',key,flush=True)
                    result=pd.read_csv(resultfile);hist=pd.read_csv(histfile);round_metric=pd.read_csv(roundfile)
                else:
                    result,hist,round_metric=evaluate(c,data,dataset,rho,delta,seed,device)
                    result.to_csv(resultfile,index=False);hist.to_csv(histfile,index=False)
                    round_metric.to_csv(roundfile,index=False)
                all_results.append(result);all_history.append(hist);all_rounds.append(round_metric)
    result=pd.concat(all_results,ignore_index=True)
    history=pd.concat(all_history,ignore_index=True)
    history.to_csv(out/'roundwise_validation.csv',index=False)
    summarize(result,out)
    round_result=pd.concat(all_rounds,ignore_index=True)
    round_result.to_csv(out/'roundwise_method_metrics.csv',index=False)
    render_curves(result,out,history)
    render_roundwise_comparisons(round_result,out,c)
    write_interpretation(result,out)
    print('DONE. Numerical results and high-resolution figures:',out.resolve(),flush=True)

if __name__=='__main__': main()
