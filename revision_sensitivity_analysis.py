
"""Sensitivity analyses added in revision (Sections 3.8, 4.2, 4.5 and 4.7 of the manuscript).

Usage: python revision_sensitivity_analysis.py Sepsis_BioMarker.csv [--shap]
Record numbers in the manuscript count from 1; the DataFrame index below counts from 0 (index 160 = record 161).
Needs: torch, scikit-learn, xgboost, pandas, scipy (and shap for --shap). Runs in about 5 minutes on a CPU.
"""
import sys, copy, json, warnings, numpy as np, pandas as pd, torch, torch.nn as nn
from scipy import stats
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, RepeatedStratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier
warnings.filterwarnings("ignore"); torch.set_num_threads(2)
F = ["angiopoetin2","eselectin","pselectin","icam1","vcam1","sofa_res","lactate","pct"]
M = F[:5]
raw = pd.read_csv(sys.argv[1])
lab = np.where(raw.res_infection==1, 1, np.where((raw.gu_infection==1)|(raw.abdominal_infection==1), 0, -1))
df = raw.assign(y=lab)[lab!=-1]
out = {}

class Net(nn.Module):
    def __init__(s, d, p=0.3):
        super().__init__()
        s.net = nn.Sequential(nn.Linear(d,64),nn.BatchNorm1d(64),nn.ReLU(),nn.Dropout(p),nn.Linear(64,32),nn.BatchNorm1d(32),nn.ReLU(),
                              nn.Linear(32,16),nn.ReLU(),nn.Linear(16,1),nn.Sigmoid())
    def forward(s,x): return s.net(x)

def fit(Xt,yt,Xv,yv,seed,patience=5,max_epochs=100):
    """Same protocol as the notebook. Returns weights at the stopping epoch (as reported) and at the best validation epoch."""
    torch.manual_seed(seed); T=lambda a: torch.tensor(a,dtype=torch.float32)
    dl=torch.utils.data.DataLoader(torch.utils.data.TensorDataset(T(Xt),T(yt)[:,None]),batch_size=64,shuffle=True)
    net=Net(Xt.shape[1]); opt=torch.optim.Adam(net.parameters(),lr=1e-3); L=nn.BCELoss(); best=np.inf; bad=0; bs=None
    for ep in range(1,max_epochs+1):
        net.train()
        for a,b in dl:
            if len(a)<2: continue
            opt.zero_grad(); L(net(a),b).backward(); opt.step()
        net.eval()
        with torch.no_grad(): v=L(net(T(Xv)),T(yv)[:,None]).item()
        if v<best: best,bad,bs=v,0,copy.deepcopy(net.state_dict())
        else:
            bad+=1
            if bad>=patience: break
    bn=Net(Xt.shape[1]); bn.load_state_dict(bs); bn.eval()
    return net,bn,ep
def pr(net,X):
    with torch.no_grad(): return net(torch.tensor(X,dtype=torch.float32)).numpy().ravel()
def prep(tr,*o):
    im=SimpleImputer(strategy="median").fit(tr); sc=StandardScaler().fit(im.transform(tr))
    return [sc.transform(im.transform(z)) for z in (tr,)+o]

# 1. fixed split, 50 seeds
def split(X,y,seed=42):
    a,te=train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=seed)
    tr,va=train_test_split(a,test_size=.125,stratify=y[a],random_state=seed); return tr,va,te
X,y=df[F].values.astype(float),df.y.values; tr,va,te=split(X,y); A,Vv,Te=prep(X[tr],X[va],X[te])
rows=[]
for s in range(50):
    n,b,ep=fit(A,y[tr],Vv,y[va],s); rows.append((ep,roc_auc_score(y[te],pr(n,Te)),roc_auc_score(y[te],pr(b,Te))))
R=np.array(rows); out["seeds"]=dict(epoch_median=float(np.median(R[:,0])),epoch_range=[int(R[:,0].min()),int(R[:,0].max())],
    epoch_iqr=np.percentile(R[:,0],[25,75]).tolist(), auc_stop_mean=R[:,1].mean(),auc_stop_sd=R[:,1].std(ddof=1),auc_range=[R[:,1].min(),R[:,1].max()],auc_best_mean=R[:,2].mean())

# 2. repeated 5x10 stratified CV, full cohort and records 160+
def cv(d,name,feats=F,late=None):
    X,y=d[feats].values.astype(float),d.y.values; order=d.index.values; res=[]; oof=[]
    for k,(a,te) in enumerate(RepeatedStratifiedKFold(n_splits=5,n_repeats=10,random_state=42).split(X,y)):
        tr,va=train_test_split(a,test_size=.125,stratify=y[a],random_state=k); A,V_,T_=prep(X[tr],X[va],X[te]); P={}
        P["EndoNet"]=pr(fit(A,y[tr],V_,y[va],k)[0],T_)
        P["LR"]=LogisticRegression(max_iter=1000).fit(A,y[tr]).predict_proba(T_)[:,1]
        P["RF"]=RandomForestClassifier(500,random_state=42,n_jobs=2).fit(A,y[tr]).predict_proba(T_)[:,1]
        P["XGB"]=XGBClassifier(n_estimators=300,max_depth=4,learning_rate=.05,eval_metric="logloss",random_state=42,n_jobs=2).fit(A,y[tr]).predict_proba(T_)[:,1]
        P["Order"]=-order[te].astype(float); r={m:roc_auc_score(y[te],p) for m,p in P.items()}
        l=order[te]>=160
        for m in ("EndoNet","LR","RF","XGB"): r[m+"_late"]=roc_auc_score(y[te][l],P[m][l])
        res.append(r)
    r=pd.DataFrame(res); o={m:[r[m].mean(),r[m].std(ddof=1)] for m in r}
    for m in ("LR","RF","XGB"):
        dd=r.EndoNet-r[m]; se=np.sqrt((1/len(dd)+.25)*dd.var(ddof=1)); t=stats.t.ppf(.975,len(dd)-1)
        o["EndoNet-"+m]=[dd.mean(),dd.mean()-t*se,dd.mean()+t*se]
    out[name]=o
cv(df,"cv_full"); late=df[df.index>=160]; cv(late,"cv_late")
h=df.copy(); seg=(h.index>=270)&(h.index<=344); h.loc[seg,"angiopoetin2"]/=1000; cv(h[h.index>=160],"cv_late_ang2_rescaled")

# 3. group comparison by record block
def cmp(d):
    a,c=d[d.y==1],d[d.y==0]; o=dict(n=[len(a),len(c)])
    for m in M+["sofa_res"]:
        U,p=stats.mannwhitneyu(a[m],c[m]); o[m]=[a[m].median(),c[m].median(),1-2*U/len(a)/len(c),p]
    return o
out["early"]=cmp(df[df.index<160]); out["late"]=cmp(late); out["late_rescaled"]=cmp(h[h.index>=160]); out["full_rescaled"]=cmp(h)
pure=df[~((df.y==1)&((df.gu_infection==1)|(df.abdominal_infection==1)))]; out["pure"]=cmp(pure); out["pure_late"]=cmp(pure[pure.index>=160])
# van Elteren-type stratified permutation is approximated by the stratified rank-sum normal test
def vanelt(d,m,st):
    num=0;var=0
    for _,g in d.groupby(st):
        n1=(g.y==1).sum();n0=(g.y==0).sum();N=n1+n0
        if min(n1,n0)==0: continue
        r=g[m].rank(); w=1/(N+1); W=r[g.y==1].sum(); num+=w*(W-n1*(N+1)/2); var+=w*w*n1*n0/(N*(N-1))*((r-(N+1)/2)**2).sum()
    z=num/np.sqrt(var); return [z,2*stats.norm.sf(abs(z))]
blk=pd.cut(df.index,[-1,159,269,344,10**6],labels=["1-160","161-270","271-345","346-555"])
out["vanElteren"]={m:vanelt(df,m,np.asarray(blk)) for m in M+["sofa_res"]}
out["block_n"]=pd.crosstab(blk,df.y).to_dict("index")
out["spearman_ang2_sofa"]=[*stats.spearmanr(df.angiopoetin2,df.sofa_res)]; out["kw_ang2_sofa"]=[*stats.kruskal(*[g.angiopoetin2 for _,g in df.groupby("sofa_res")])]
out["spearman_rescaled"]=[*stats.spearmanr(h.angiopoetin2,h.sofa_res)]; out["kw_rescaled"]=[*stats.kruskal(*[g.angiopoetin2 for _,g in h.groupby("sofa_res")])]
out["order_auc"]=roc_auc_score(df.y,-df.index.values); out["order_auc_test"]=roc_auc_score(y[te],-df.index.values[te])
if "--shap" in sys.argv:
    import shap
    rk=[]; 
    for s in range(10):
        n,_,_=fit(A,y[tr],Vv,y[va],s); e=shap.KernelExplainer(lambda z:pr(n,z),shap.kmeans(A,25)); v=e.shap_values(Te[:50],nsamples=300,silent=True); rk.append(np.abs(v).mean(0))
    rk=np.array(rk); out["shap_mean_abs"]=dict(zip(F,rk.mean(0).round(4).tolist())); out["shap_rank_range"]={f:[int(a),int(b)] for f,a,b in zip(F,(-rk).argsort(1).argsort(1).min(0)+1,(-rk).argsort(1).argsort(1).max(0)+1)}
print(json.dumps(out,indent=1,default=float))
