"""Multifidelity Monte Carlo (MFMC): active learning of the 10 m and residual surrogates.

The 5 m map is predicted as P(10 m map) + residual. Both components are
POD-Kriging surrogates. Training sets are grown to a fixed observation range
and the POD convergence curves of the 10 m and residual sequences are written,
from which the training-set sizes are chosen (see config.py).
"""
from dataclasses import dataclass
import os,pickle
import numpy as np
import pandas as pd
from scipy.linalg import svd, qr
from .pod import gram_pod, gram_matrix_raw, prefix_curves, select_stable_n, plot_pod_convergence, prefix_sizes
from .kriging import fit_uk
from .grid_io import find_grid,read_grid,mark_bad,upsample
from .sampling import make_rng, stratified_ids, candidate_subset, diverse, TUNE_MIN_N

@dataclass
class Config:
    name: str; dim: int; input_csv: str; hf_root: str; lf_root: str; out_base: str
    modes_lf: int = 10; modes_res: int = 10
    lf_init: int = 40; hf_init: int = 20; lf_max: int = 400; hf_max: int = 200
    lf_add_per_round: int = 10; hf_add_per_round: int = 5
    top_m: int = 200; max_candidates: int = 500
    poly_degree: int = 1; folds: int = 5
    eval_step_lf: int = 20; eval_step_hf: int = 10; tail_frac: float = 0.25; stable_checks: int = 2
    n_select_lf: int | None = None; n_select_hf: int | None = None
    pod_chunk: int = 16_384; pixel_chunk: int = 1000


def centered_pod(S,k):
    """Mean-centred POD by the method of snapshots (no SVD of the full pixel matrix)."""
    S=np.asarray(S) if not isinstance(S,np.memmap) else S
    if S.ndim != 2 or S.shape[0] < 2 or S.shape[1] == 0:
        raise RuntimeError(f"POD needs a non-empty 2D snapshot matrix with >=2 samples; got shape={S.shape}")
    U,Y,mean,ce,_=gram_pod(S,k,center=True,chunk=16_384)
    return U,Y,mean,ce


def train_component(X,S,k,c,best=None):
    U,Y,mean,energy=centered_pod(S,k)
    kg=fit_uk(X,Y,c.dim,c.poly_degree,best=best,n_folds=c.folds)
    return {"U":U,"Y":Y,"mean":mean,"energy":energy,"kg":kg}

def variance_scores(pack,X,c):
    xs=X; K=pack["U"].shape[1]; mv=np.empty((K,len(X)))
    for m,kg in enumerate(pack["kg"]["models"]): mv[m]=kg(xs.T,return_var=True)[1]*pack["kg"]["sd"][m]**2
    ans=np.full(len(X),-np.inf); U=pack["U"]
    for s in range(0,len(U),c.pixel_chunk):
        U2=U[s:s+c.pixel_chunk].astype(float)
        np.square(U2,out=U2)
        ans=np.maximum(ans,(U2@mv).max(0))
    return ans


def subspace(U,V,k):
    k=min(k,U.shape[1],V.shape[1])
    if k < 1: return float("inf")
    q1=qr(U[:,:k],mode="economic")[0]; q2=qr(V[:,:k],mode="economic")[0]
    s=svd(q1.T@q2,compute_uv=False); return float(np.sqrt(max(0,1-float(s.min())**2)))


class SnapshotStore:
    """Training snapshots (10 m maps on the 5 m grid, and residuals) kept on disk;
    each map is read once."""
    def __init__(self,c,X,hf_shape):
        self.c=c; self.X=X; self.shape=tuple(hf_shape); P=int(np.prod(self.shape))
        self.lf_path=os.path.join(c.out_base,"model","_store_lf.dat")
        self.res_path=os.path.join(c.out_base,"model","_store_res.dat")
        self.lf_cap=c.lf_max+c.lf_add_per_round+c.hf_add_per_round
        self.res_cap=c.hf_max+c.hf_add_per_round
        self.lf=np.memmap(self.lf_path,mode="w+",shape=(self.lf_cap,P),dtype=np.float32)
        self.res=np.memmap(self.res_path,mode="w+",shape=(self.res_cap,P),dtype=np.float32)
        self.lf_ids=[]; self.res_ids=[]; self.lf_pos={}; self.res_pos={}; self.bad_lf=set(); self.bad_hf=set()

    def sync(self,lf_order,hf_order):
        """Read samples not yet stored and return the usable orders."""
        new_lf=new_hf=0
        for sid in lf_order:
            sid=int(sid)
            if sid in self.lf_pos or sid in self.bad_lf: continue
            a,_=read_grid(find_grid(self.c.lf_root,sid+1))
            if a is None: self.bad_lf.add(sid); continue
            if len(self.lf_ids)>=self.lf_cap: raise RuntimeError("LF snapshot store full")
            self.lf[len(self.lf_ids)].reshape(self.shape)[:]=upsample(a,self.shape)
            self.lf_pos[sid]=len(self.lf_ids); self.lf_ids.append(sid); new_lf+=1
            del a
        for sid in hf_order:
            sid=int(sid)
            if sid in self.res_pos or sid in self.bad_hf: continue
            if sid not in self.lf_pos: self.bad_hf.add(sid); continue
            path=find_grid(self.c.hf_root,sid+1)
            h,_=read_grid(path)
            if h is None: self.bad_hf.add(sid); continue
            if h.shape!=self.shape:
                mark_bad(path,"HF grid shape differs from reference"); self.bad_hf.add(sid); continue
            if len(self.res_ids)>=self.res_cap: raise RuntimeError("Residual snapshot store full")
            # residual = 5 m map - P(10 m map)
            np.subtract(h,self.lf[self.lf_pos[sid]].reshape(self.shape),out=self.res[len(self.res_ids)].reshape(self.shape))
            self.res_pos[sid]=len(self.res_ids); self.res_ids.append(sid); new_hf+=1
            del h
        self.lf.flush(); self.res.flush()
        lf_ok=[int(s) for s in lf_order if int(s) in self.lf_pos]
        hf_ok=[int(s) for s in hf_order if int(s) in self.res_pos]
        if lf_ok!=self.lf_ids[:len(lf_ok)] or hf_ok!=self.res_ids[:len(hf_ok)] or len(lf_ok)!=len(self.lf_ids) or len(hf_ok)!=len(self.res_ids):
            raise RuntimeError("Snapshot store order differs from sample order")
        if not lf_ok or not hf_ok: raise RuntimeError("No usable LF or paired HF grids")
        print(f"read: new LF maps={new_lf}, new HF maps={new_hf} (stored LF={len(lf_ok)}, HF={len(hf_ok)})",flush=True)
        return lf_ok,hf_ok

    def views(self,lf_order,hf_order):
        return (self.X[np.asarray(lf_order,int)],self.lf[:len(lf_order)],
                self.X[np.asarray(hf_order,int)],self.res[:len(hf_order)])

    def close(self):
        for mm,path in ((self.lf,self.lf_path),(self.res,self.res_path)):
            try: mm.flush(); mm._mmap.close()
            except Exception: pass
            try: os.remove(path)
            except OSError as exc: print(f"could not remove {path}: {exc}",flush=True)


def first_hf_shape(c,hf_ids):
    for sid in hf_ids:
        a,_=read_grid(find_grid(c.hf_root,int(sid)+1))
        if a is not None:
            shape=a.shape; del a; return shape
    raise RuntimeError("No readable HF grid")


def top_up_initial(c,Xu,rng,store,lf_order,hf_order,lf_valid,hf_valid):
    """Replace unreadable warm-up maps by further stratified picks."""
    hf_ok_set=set(int(i) for i in hf_valid)
    tried_lf=set(lf_order); tried_hf=set(hf_order)
    lf_order,hf_order=store.sync(lf_order,hf_order)
    for _ in range(50):
        need_lf=c.lf_init-len(lf_order); need_hf=c.hf_init-len(hf_order)
        if need_lf<=0 and need_hf<=0: break
        try:
            if need_lf>0:
                add=[int(i) for i in stratified_ids(lf_valid,Xu,need_lf,rng,exclude=tried_lf)]
                lf_order=lf_order+add; tried_lf|=set(add)
                print(f"warm-up: replaced {need_lf} unreadable initial LF maps",flush=True)
            elif need_hf>0:
                pool=np.asarray([i for i in lf_order if i in hf_ok_set and i not in tried_hf],int)
                if len(pool)>=need_hf:
                    add=[int(i) for i in stratified_ids(pool,Xu,need_hf,rng)]
                else:
                    add=[int(i) for i in pool]+[int(i) for i in stratified_ids(hf_valid,Xu,need_hf-len(pool),rng,exclude=tried_hf|tried_lf)]
                hf_order=hf_order+add; tried_hf|=set(add)
                new_lf=[a for a in add if a not in set(lf_order)]
                lf_order=lf_order+new_lf; tried_lf|=set(new_lf)
                print(f"warm-up: replaced {need_hf} unreadable initial HF maps",flush=True)
        except RuntimeError as exc:
            raise RuntimeError(f"Not enough valid maps for the initial design: {exc}")
        lf_order,hf_order=store.sync(lf_order,hf_order)
    if len(lf_order)<c.lf_init or len(hf_order)<c.hf_init:
        raise RuntimeError(f"Initial design incomplete: LF={len(lf_order)}, HF={len(hf_order)}")
    return lf_order,hf_order


def active_train(c,X,d):
    """Active learning up to c.lf_max 10 m and c.hf_max 5 m samples, then POD convergence curves."""
    n=len(X); lo=X.min(0); hi=X.max(0); rg=hi-lo; rg[rg==0]=1; Xu=(X-lo)/rg; rng=make_rng()
    lf_valid=np.asarray([i for i in range(n) if find_grid(c.lf_root,i+1)],int)
    hf_valid=np.asarray([i for i in lf_valid if find_grid(c.hf_root,i+1)],int)
    print(f"MFMC valid LF maps={len(lf_valid)}, valid paired HF maps={len(hf_valid)}",flush=True)
    if len(lf_valid)<c.lf_init or len(hf_valid)<c.hf_init: raise RuntimeError("Too few valid LF/HF training maps")
    state_path=os.path.join(d["model"],"active_learning_state.pkl")
    signature=("mfmc",c.modes_lf,c.modes_res,c.poly_degree,c.folds,c.top_m,c.name,c.dim,c.lf_root,c.hf_root,c.lf_init,c.hf_init,c.lf_add_per_round,
               c.hf_add_per_round,c.max_candidates,c.lf_max,c.hf_max)
    rnd=0; bestlf=bestres=None; done=False; counts=[]; ids_by_round=[]; tuned_n={"lf":0,"res":0}
    try:
        with open(state_path,"rb") as f: state=pickle.load(f)
        if state.get("signature")!=signature: raise ValueError("configuration/data paths changed")
        lf_order=list(state["lf_order"]); hf_order=list(state["hf_order"]); n_lf0=state["n_lf0"]; n_hf0=state["n_hf0"]
        counts=list(state.get("counts",[]));ids_by_round=list(state.get("ids_by_round",[]))
        bestlf=state.get("bestlf"); bestres=state.get("bestres"); rnd=int(state["next_round"]); done=bool(state["done"])
        tuned_n=dict(state.get("tuned_n",{"lf":0,"res":0}))
        if state.get("rng_state") is not None: rng.bit_generator.state=state["rng_state"]
        print(f"resuming: round={rnd} LF={len(lf_order)} HF={len(hf_order)} done={done}",flush=True)
    except Exception as e:
        if not isinstance(e,FileNotFoundError): print(f"checkpoint not used: {e}. Starting fresh.")
        # warm-up design: 40 samples at 10 m, of which 20 are also run at 5 m
        lf0=[int(i) for i in stratified_ids(lf_valid,Xu,c.lf_init,rng)]
        hf_set0=set(int(i) for i in hf_valid)
        pool=np.asarray([i for i in lf0 if i in hf_set0],int)
        if len(pool)>=c.hf_init:
            hf0=[int(i) for i in stratified_ids(pool,Xu,c.hf_init,rng)]
        else:
            extra=stratified_ids(hf_valid,Xu,c.hf_init-len(pool),rng,exclude=lf0)
            hf0=[int(i) for i in pool]+[int(i) for i in extra]
            print(f"warm-up: only {len(pool)} of the {c.lf_init} initial LF have HF maps; added {len(extra)} paired points",flush=True)
        hf_order=list(dict.fromkeys(hf0)); lf_order=list(dict.fromkeys(lf0+hf0))
        n_lf0=len(lf_order); n_hf0=len(hf_order)
    def save_state():
        state={"signature":signature,"lf_order":lf_order,"hf_order":hf_order,"n_lf0":n_lf0,"n_hf0":n_hf0,
               "bestlf":bestlf,"bestres":bestres,"next_round":rnd,"done":done,"rng_state":rng.bit_generator.state,"counts":counts,"ids_by_round":ids_by_round,"tuned_n":tuned_n}
        tmp=state_path+".tmp"
        with open(tmp,"wb") as f:
            pickle.dump(state,f,pickle.HIGHEST_PROTOCOL); f.flush(); os.fsync(f.fileno())
        os.replace(tmp,state_path)
    store=SnapshotStore(c,Xu,first_hf_shape(c,hf_order))
    if rnd==0 and not done:
        lf_order,hf_order=top_up_initial(c,Xu,rng,store,lf_order,hf_order,lf_valid,hf_valid)
    try:
      while not done:
        lf_order,hf_order=store.sync(lf_order,hf_order)
        if rnd==0:
            n_lf0=len(lf_order); n_hf0=len(hf_order)
        xl,sl,xr,sr=store.views(lf_order,hf_order)
        # covariance parameters: tuned at the warm-up (residual provisionally on 20
        # samples and again at TUNE_MIN_N), then kept fixed
        if bestlf is not None and tuned_n["lf"]<TUNE_MIN_N<=len(lf_order):
            print(f"re-tuning 10 m covariance parameters at {len(lf_order)} samples",flush=True); bestlf=None
        if bestres is not None and tuned_n["res"]<TUNE_MIN_N<=len(hf_order):
            print(f"re-tuning residual covariance parameters at {len(hf_order)} samples",flush=True); bestres=None
        lf_new=bestlf is None; res_new=bestres is None
        lf=train_component(xl,sl,c.modes_lf,c,bestlf)
        res=train_component(xr,sr,c.modes_res,c,bestres)
        del sl,sr
        if lf_new:
            bestlf=lf["kg"]["params"]; tuned_n["lf"]=len(lf_order)
            pd.DataFrame(bestlf).to_csv(os.path.join(d["model"],f"fixed_params_lf_tuned_n{len(lf_order)}.csv"),index=False)
            pd.DataFrame(bestlf).to_csv(os.path.join(d["model"],"fixed_params_lf.csv"),index=False)
        if res_new:
            bestres=res["kg"]["params"]; tuned_n["res"]=len(hf_order)
            pd.DataFrame(bestres).to_csv(os.path.join(d["model"],f"fixed_params_res_tuned_n{len(hf_order)}.csv"),index=False)
            pd.DataFrame(bestres).to_csv(os.path.join(d["model"],"fixed_params_res.csv"),index=False)
        counts.append(dict(round=rnd,lf_n=len(lf_order),hf_n=len(hf_order),lf_retained_energy=float(lf["energy"][c.modes_lf-1]),res_retained_energy=float(res["energy"][c.modes_res-1])))
        ids_by_round.append(dict(round=rnd,lf_ids_1based=[x+1 for x in lf_order],hf_ids_1based=[x+1 for x in hf_order]))
        p=os.path.join(d["model"],"active_sample_counts.csv")
        pd.DataFrame(counts).to_csv(p+".tmp",index=False);os.replace(p+".tmp",p)
        p=os.path.join(d["model"],"sample_ids_by_round.json")
        import json
        with open(p+".tmp","w",encoding="utf-8") as z:json.dump(ids_by_round,z)
        os.replace(p+".tmp",p)
        print(f"MFMC round={rnd} LF={len(lf_order)}/{c.lf_max} HF={len(hf_order)}/{c.hf_max}",flush=True)
        lf_full=len(lf_order)>=c.lf_max; hf_full=len(hf_order)>=c.hf_max
        if lf_full and hf_full:
            done=True; save_state(); break
        lf_set=set(lf_order); hf_set=set(hf_order)
        if not hf_full:
            cand=np.asarray([i for i in hf_valid if i not in hf_set and find_grid(c.hf_root,i+1) and find_grid(c.lf_root,i+1)],int)
            k=min(c.hf_add_per_round,c.hf_max-len(hf_order))
            free=c.lf_max-len(lf_order)
            if free<k:
                paired=np.asarray([i for i in cand if int(i) in lf_set],int)
                if len(paired):cand=paired;k=min(k,len(paired))
                else:k=min(k,max(0,free))
            if len(cand) and k>0:
                cand=candidate_subset(cand,c.max_candidates,rng)
                score=variance_scores(lf,Xu[cand],c)+variance_scores(res,Xu[cand],c)
                for a in diverse(cand,score,Xu,k,c.top_m):
                    a=int(a); hf_order.append(a)
                    if a not in lf_set: lf_order.append(a); lf_set.add(a)
            else: hf_full=True
        if len(lf_order)<c.lf_max:
            cand=np.asarray([i for i in lf_valid if i not in lf_set and find_grid(c.lf_root,i+1)],int)
            if len(cand):
                cand=candidate_subset(cand,c.max_candidates,rng)
                score=variance_scores(lf,Xu[cand],c)
                for a in diverse(cand,score,Xu,min(c.lf_add_per_round,c.lf_max-len(lf_order)),c.top_m):
                    lf_order.append(int(a))
        if len(lf_order)==counts[-1]["lf_n"] and len(hf_order)==counts[-1]["hf_n"]:
            print("no valid new candidates; stopping",flush=True)
            done=True;save_state();break
        rnd+=1; save_state()
        del lf,res

      # POD convergence curves of the full sequences
      lf=res=None
      lf_order,hf_order=store.sync(lf_order,hf_order)
      xl,sl,xr,sr=store.views(lf_order,hf_order)
      print(f"Gram matrices: LF {len(lf_order)}, residual {len(hf_order)} snapshots (no re-reading)",flush=True)
      G_lf=gram_matrix_raw(sl,chunk=c.pod_chunk)
      G_res=gram_matrix_raw(sr,chunk=c.pod_chunk)
      del sl,sr
    finally:
      store.close()
    np.save(os.path.join(d["model"],"gram_raw_LF_all.npy"),G_lf); np.save(os.path.join(d["model"],"gram_raw_residual_all.npy"),G_res)
    np.savetxt(os.path.join(d["model"],"train_ids_10m_all_ordered_1based.txt"),np.asarray(lf_order)+1,fmt="%d")
    np.savetxt(os.path.join(d["model"],"train_ids_5m_all_ordered_1based.txt"),np.asarray(hf_order)+1,fmt="%d")
    for label,G,k,column in [("LF",G_lf,c.modes_lf,"lf_n"),("residual",G_res,c.modes_res,"hf_n")]:
        ns=sorted(set([int(row[column]) for row in counts if 0<int(row[column])<=len(G)] + [len(G)]))
        ns=[n for n in ns if n>k]
        curve=prefix_curves(G,ns,k,True)
        curve.to_csv(os.path.join(d["model"],f"pod_round_convergence_{label}.csv"),index=False)
    cv_lf=prefix_curves(G_lf,prefix_sizes(min(n_lf0,len(lf_order)),len(lf_order),c.eval_step_lf),c.modes_lf,True)
    cv_res=prefix_curves(G_res,prefix_sizes(min(n_hf0,len(hf_order)),len(hf_order),c.eval_step_hf),c.modes_res,True)
    n_lf,info_lf=select_stable_n(cv_lf,c.tail_frac,c.stable_checks,c.n_select_lf)
    n_hf,info_hf=select_stable_n(cv_res,c.tail_frac,c.stable_checks,c.n_select_hf)
    cv_lf.to_csv(os.path.join(d["model"],"pod_prefix_convergence_LF.csv"),index=False)
    cv_res.to_csv(os.path.join(d["model"],"pod_prefix_convergence_residual.csv"),index=False)
    plot_pod_convergence(cv_lf,n_lf,G_lf,c.modes_lf,True,os.path.join(d["model"],"pod_convergence_LF.png"),f"{c.name} MFMC 10 m: plateau at n = {n_lf} of {len(lf_order)}")
    plot_pod_convergence(cv_res,n_hf,G_res,c.modes_res,True,os.path.join(d["model"],"pod_convergence_residual.png"),f"{c.name} MFMC residual: plateau at n = {n_hf} of {len(hf_order)}")
    sel_hf=hf_order[:n_hf]; sel_lf=list(dict.fromkeys(lf_order[:n_lf]+sel_hf))
    pd.DataFrame([{"component":"LF",**info_lf,"n_selected":n_lf,"n_used_incl_HF_points":len(sel_lf),"n_total":len(lf_order)},
                  {"component":"residual_HF",**info_hf,"n_selected":n_hf,"n_used_incl_HF_points":len(sel_hf),"n_total":len(hf_order)}]
                 ).to_csv(os.path.join(d["model"],"selected_sample_size.csv"),index=False)
    print(f"POD plateau 10 m: n={n_lf} ({info_lf['rule']}), used {len(sel_lf)} incl. HF points | HF: n={n_hf} ({info_hf['rule']})",flush=True)
    print(f"MFMC active learning finished: 10 m={len(lf_order)}, 5 m={len(hf_order)}",flush=True)
    return cv_lf,cv_res



def run(case,X,max_lf,max_hf,out):
    c=Config(name=case.label,dim=case.dim,input_csv=case.input_csv,hf_root=case.hf_root,lf_root=case.lf_root,
             out_base=str(out),modes_lf=case.modes,modes_res=case.modes,poly_degree=case.degree,folds=5,
             lf_init=40,hf_init=20,lf_add_per_round=10,hf_add_per_round=5,lf_max=max_lf,hf_max=max_hf)
    if c.lf_max<c.lf_init or c.hf_max<c.hf_init or c.lf_max<c.hf_max or c.hf_init>c.lf_init:
        raise ValueError("observation range must hold the warm-up design (10 m >= 40, 5 m >= 20, 10 m >= 5 m)")
    d={"model":os.path.join(c.out_base,"model")}
    os.makedirs(d["model"],exist_ok=True)
    return active_train(c,X,d)
