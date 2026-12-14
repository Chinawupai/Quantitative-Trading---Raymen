"""One local experiment. The worker needs only PyTorch and NumPy."""
import argparse, hashlib, itertools, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
H=20

def write(path,obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")
    tmp.replace(path)

def prepare(refresh=False):
    from market import CACHE,update
    from model import panel,design,PANEL
    from build_panel import build
    if refresh or not CACHE.exists(): update()
    if not PANEL.exists(): build()
    p=panel()
    if refresh: p.to_csv(PANEL,index_label="date")
    _,x,y=design(p)
    signature=hashlib.sha256(p.to_csv().encode()+Path(__file__).read_bytes()+ (ROOT/"model.py").read_bytes()).hexdigest()[:12]
    folder=ROOT/"runs"/signature
    folder.mkdir(parents=True,exist_ok=True)
    if not (folder/"data.npz").exists():
        np.savez(folder/"new.npz",x=x.astype("f"),y=y.astype("f"),dates=p.index.strftime("%Y-%m-%d").to_numpy(str),codes=np.array(p.columns.tolist()),prices=p.values)
        (folder/"new.npz").replace(folder/"data.npz")
    print("Data",p.shape,p.index[-1].date(),folder.name,flush=True)
    return folder

def train(folder,quick,hours):
    import torch
    from torch import nn
    data=np.load(folder/"data.npz")
    x,y,dates=data["x"],data["y"],data["dates"]
    out=folder/("smoke" if quick else "full")
    out.mkdir(exist_ok=True)
    device="cuda" if torch.cuda.is_available() else "cpu"
    print("Worker:",torch.cuda.get_device_name() if device=="cuda" else device,flush=True)
    start=time.monotonic()
    seeds=range(1 if quick else 3)
    configs=list(itertools.product(["GRU","LSTM"],[20,40,60],[16,32]))
    if quick: configs=configs[::6]
    split=dates.searchsorted("2025")
    valid=np.arange(dates.searchsorted("2024"),split-H-1,H)
    test=np.arange(split,len(x)-H-1,H)
    if len(valid)<8 or not len(test): raise ValueError("Insufficient price history")
    folds=[valid[i:i+4] for i in range(0,len(valid),4)]
    total=(len(configs)*len(folds)+(len(test)+2)//3+1)*len(seeds)
    done=0

    def fit(cfg,ids,seed):
        nonlocal done
        kind,length,width=cfg
        first=int(ids[0])
        name=f"{kind}-{length}-{width}-{first}-{seed}"
        file=out/(name+".json")
        if not file.exists():
            if time.monotonic()-start>=hours*3600:
                print("Time budget reached. Run again to resume.")
                sys.exit(2)
            torch.manual_seed(seed+17)
            # All labels end by the first signal. Fit scaling on the training slice only.
            limit=first-H
            history=x[120:limit]
            mu=history.mean((0,1))
            sd=history.std((0,1)).clip(1e-6)
            z=torch.as_tensor((x-mu)/sd,device=device)
            seq=z.unfold(0,length,1).permute(0,1,3,2)
            a=seq[120:limit-length+1].flatten(0,1).contiguous()
            b=torch.as_tensor(y[119+length:limit].reshape(-1)*10,device=device)
            query=seq[torch.as_tensor(ids-length+1,device=device)].flatten(0,1).contiguous()
            if len(a)!=len(b) or not torch.isfinite(b).all(): raise ValueError("Bad label range")
            net=nn.Sequential(getattr(nn,kind)(x.shape[-1],width,batch_first=True),nn.Linear(width,1)).to(device)
            def predict(v):return net[1](net[0](v)[0][:,-1]).flatten()
            opt=torch.optim.AdamW(net.parameters(),lr=.002)
            for epoch in range(2 if quick else 30):
                for idx in torch.randperm(len(b),device=device).split(256):
                    loss=nn.functional.smooth_l1_loss(predict(a[idx]),b[idx])
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(),1.)
                    opt.step()
            net.eval()
            with torch.no_grad():
                pred=predict(query).view(len(ids),-1).cpu().numpy()/10
            if first==len(x)-1:
                torch.save(dict(weights=net.state_dict(),config=cfg,mean=mu.tolist(),std=sd.tolist()),out/(name+".pt"))
            write(file,pred.tolist())
        done+=1
        write(out/"progress.json",dict(completed=done,total=total,step=name,device=device,date=str(dates[-1])))
        print(f"{done}/{total} {name}",flush=True)
        return np.array(json.loads(file.read_text()))

    def ensemble(cfg,ids):
        return np.mean([fit(cfg,ids,s) for s in seeds],axis=0)
    scores=[]
    for cfg in configs:
        v=np.vstack([ensemble(cfg,ids) for ids in folds])
        scores.append(float(np.abs(v-y[valid]).mean()))
        write(out/"validation.json",list(zip(configs,scores)))
    best=configs[int(np.argmin(scores))]
    pred=np.vstack([ensemble(best,test[i:i+3]) for i in range(0,len(test),3)])
    latest=ensemble(best,np.array([len(x)-1]))[0]
    write(out/"result.json",dict(config=best,indices=test.tolist(),pred=pred.tolist(),latest=latest.tolist()))

def evaluate(folder,quick):
    import pandas as pd
    from model import trade,summary,target,rank_ic,account
    z=np.load(folder/"data.npz")
    out=folder/("smoke" if quick else "full")
    result=json.loads((out/"result.json").read_text())
    ids=result["indices"]
    pred=np.array(result["pred"])
    actual=z["y"][ids]
    x=z["x"]
    p=pd.DataFrame(z["prices"],columns=z["codes"],index=pd.to_datetime(z["dates"]))
    plans={name:{i:target(v,x[i,:,4]) for i,v in zip(ids,rows)}
           for name,rows in [("sequence",pred),("momentum",x[ids,:,1])]}
    plans["benchmark"]={ids[0]:(p.columns=="510300").astype(float)}
    capital=account().get("capital",10000)
    books={k:summary(trade(p.iloc[:ids[-1]+H+2],w,ids[0],capital)) for k,w in plans.items()}
    table=pd.DataFrame(books,index=["return","drawdown","fees","trade_days"]).T
    table.to_csv(out/"backtest.csv")
    forecast=pd.DataFrame({"code":p.columns,"estimate":result["latest"],"MAE":abs(pred-actual).mean(0)})
    forecast.sort_values("estimate",ascending=False).to_csv(out/"forecast.csv",index=False)
    stats=dict(date=str(p.index[-1].date()),model=result["config"],periods=len(ids),MAE=float(abs(pred-actual).mean()),
               zero_MAE=float(abs(actual).mean()),rank_IC=float(np.mean([rank_ic(a,b) for a,b in zip(pred,actual)])))
    write(out/"summary.json",stats)
    print(stats,table,sep="\n")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--refresh",action="store_true")
    parser.add_argument("--prepare",action="store_true")
    parser.add_argument("--worker",type=Path)
    parser.add_argument("--hours",type=float,default=8)
    args=parser.parse_args()
    if args.worker:
        if sys.platform=="win32":
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        train(args.worker,args.smoke,args.hours)
    else:
        folder=prepare(args.refresh)
        if args.prepare:sys.exit()
        gpu=Path(sys.prefix)/"envs"/"pytorch"/"python.exe"
        exe=Path(os.getenv("ETF_TORCH_PYTHON",str(gpu if gpu.exists() else sys.executable)))
        env=os.environ.copy()
        env["PATH"]=str(exe.parent/"Library"/"bin")+os.pathsep+env["PATH"]
        if not args.smoke:write(ROOT/"runs"/"current.json",folder.name)
        cmd=[str(exe),"-u",__file__,"--worker",str(folder),"--hours",str(args.hours)]
        rc=subprocess.call(cmd+(["--smoke"] if args.smoke else []),env=env)
        if rc:sys.exit(rc)
        evaluate(folder,args.smoke)
