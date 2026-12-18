"""Normal-only WSN anomaly detector with separate calibration and test evaluation."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from scipy.spatial.distance import cdist
from scipy.optimize import minimize_scalar
from sklearn.covariance import LedoitWolf
from sklearn.svm import OneClassSVM
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import MinMaxScaler

METHOD = "dfn"

def calibration_limit(scores, alpha):
    scores=np.sort(np.asarray(scores,dtype=float))
    if scores.ndim!=1 or not np.isfinite(scores).all() or not 0<alpha<1: raise ValueError("Invalid calibration scores or alpha")
    k=int(np.ceil((len(scores)+1)*(1-alpha)))
    if k>len(scores): raise ValueError("Calibration set is too small for requested alpha")
    return float(scores[k-1])

def dfn_gamma(z):
    """Minimize the near/far Gaussian-kernel contrast over log bandwidth.

    Squared distances give a dimensionally consistent RBF; the old MATLAB
    objective used ordinary distances. Search is bounded and deterministic,
    not a claim of globally optimal bandwidth.
    """
    u=np.unique(z,axis=0)
    if len(u)<3: raise ValueError("At least three distinct fit observations required")
    d=cdist(u,u,"sqeuclidean")
    far=d.max(axis=1);np.fill_diagonal(d,np.inf);near=d.min(axis=1)
    scale=np.sqrt(np.median(far[far>0]))
    def objective(t):
        sigma2=np.exp(2*t);return float(np.mean(2*(np.exp(-far/(2*sigma2))-np.exp(-near/(2*sigma2)))))
    grid=np.linspace(np.log(scale)-8,np.log(scale)+3,101)
    j=int(np.argmin([objective(t) for t in grid]))
    fit=minimize_scalar(objective,bounds=(grid[max(0,j-1)],grid[min(len(grid)-1,j+1)]),method="bounded")
    return float(.5*np.exp(-2*fit.x))

class Detector:
    def __init__(self, alpha=.01, nu=.05):
        if not 0<alpha<1 or not 0<nu<1: raise ValueError("alpha and nu must be in (0,1)")
        self.alpha=alpha;self.nu=nu
    def transform(self,x):
        z=self.scaler.transform(x)
        if METHOD=="svdd": z=(z-self.center)@self.whitener
        return z
    def fit(self, X, calibration):
        X=np.asarray(X,dtype=float); calibration=np.asarray(calibration,dtype=float)
        if X.ndim!=2 or len(X)<3 or not np.isfinite(X).all():raise ValueError("Invalid normal training matrix")
        self.scaler=MinMaxScaler().fit(X)
        z=self.scaler.transform(X)
        if METHOD=="svdd":
            cov=LedoitWolf().fit(z)
            eig,vec=np.linalg.eigh(cov.covariance_);eig=np.maximum(eig,1e-10)
            self.center=cov.location_;self.whitener=(vec/np.sqrt(eig))@vec.T
            z=(z-self.center)@self.whitener
            dd=cdist(z[:min(1200,len(z))],z[:min(1200,len(z))],"sqeuclidean")
            med=np.median(dd[dd>0]);self.gamma=float(1/max(med,1e-12))
        else:
            self.gamma=dfn_gamma(z[:min(2000,len(z))])
        self.model=OneClassSVM(kernel="rbf",gamma=self.gamma,nu=self.nu,tol=1e-6).fit(z)
        if METHOD=="svdd":
            # For K(x,x)=1, the SVDD and OCSVM dual optima coincide after
            # normalizing LIBSVM's dual weights to sum to one.
            self.sv=self.model.support_vectors_
            self.weights=self.model.dual_coef_.ravel().copy();self.weights/=self.weights.sum()
            K=np.exp(-self.gamma*cdist(self.sv,self.sv,"sqeuclidean"))
            self.norm2=float(self.weights@K@self.weights)
        self.threshold=calibration_limit(self.score(calibration),self.alpha)
        return self
    def score(self,X):
        z=self.transform(np.asarray(X,dtype=float))
        if METHOD!="svdd": return -self.model.decision_function(z).ravel()
        return np.concatenate([np.maximum(0,1-2*(np.exp(-self.gamma*cdist(z[i:i+1024],self.sv,"sqeuclidean"))@self.weights)+self.norm2) for i in range(0,len(z),1024)])
    def predict(self,X):return self.score(X)>self.threshold

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output",type=Path,default=Path("python/results"))
    parser.add_argument("--max-fit",type=int,default=3000);parser.add_argument("--alpha",type=float,default=.01);parser.add_argument("--seed",type=int,default=42)
    args=parser.parse_args()
    raw=loadmat(args.data/"train_data.mat",simplify_cells=True)["trainData"]
    test=loadmat(args.data/"test_data.mat",simplify_cells=True)
    if raw.ndim!=2 or raw.shape[1]!=3 or args.max_fit<10:raise ValueError("Invalid archive or fit cap")
    normal=[];cal=[]
    for mote in np.unique(raw[:,0]):
        g=raw[raw[:,0]==mote,1:];g=g[np.isfinite(g).all(axis=1)]
        cut=int(.8*len(g));normal.append(g[:cut]);cal.append(g[cut:])
    X=np.vstack(normal);C=np.vstack(cal);rng=np.random.default_rng(args.seed)
    X=X[rng.choice(len(X),min(args.max_fit,len(X)),replace=False)]
    p,n=test["positiveData"],test["negativeData"];T=np.vstack((p,n));y=np.arange(len(T))>=len(p)
    model=Detector(args.alpha).fit(X,C);scores=model.score(T);a=scores>model.threshold
    tp=int(np.sum(y&a));tn=int(np.sum(~y&~a));fp=int(np.sum(~y&a));fn=int(np.sum(y&~a))
    result=dict(method=METHOD,seed=args.seed,train_rows=len(X),calibration_rows=len(C),test_rows=len(T),alpha=args.alpha,nu=model.nu,gamma=model.gamma,threshold=model.threshold,tp=tp,tn=tn,fp=fp,fn=fn,recall=tp/(tp+fn),fpr=fp/(fp+tn),precision=tp/max(tp+fp,1),f1=2*tp/max(2*tp+fp+fn,1),roc_auc=float(roc_auc_score(y,scores)),average_precision=float(average_precision_score(y,scores)),scope="Archived labelled test set; training archive treated as normal; no test-label tuning.")
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve,precision_recall_curve
    fig,ax=plt.subplots(1,2,figsize=(11,4.7),layout="constrained")
    fpr,tpr,_=roc_curve(y,scores);precision,recall,_=precision_recall_curve(y,scores)
    ax[0].plot(fpr,tpr,color="#087d79",lw=2,label=f"AUC {result['roc_auc']:.3f}");ax[0].plot([0,1],[0,1],":",color="#879ca8");ax[0].scatter(result["fpr"],result["recall"],c="#cf824b",label="Calibrated threshold");ax[0].set(xlabel="False-positive rate",ylabel="Recall",title="ROC curve");ax[0].legend(frameon=False)
    ax[1].plot(recall,precision,color="#287b92",lw=2,label=f"AP {result['average_precision']:.3f}");ax[1].scatter(result["recall"],result["precision"],c="#cf824b",label="Calibrated threshold");ax[1].set(xlabel="Recall",ylabel="Precision",title="Precision–recall curve");ax[1].legend(frameon=False)
    for v in ax:v.set(xlim=(0,1.02),ylim=(0,1.02));v.spines[["top","right"]].set_visible(False);v.grid(alpha=.15)
    fig.suptitle("Python "+("Mahalanobis SVDD" if METHOD=="svdd" else "DFN–OCSVM")+" · archived test evaluation",fontsize=17,fontweight="bold")
    fig.get_layout_engine().set(rect=(0,.06,1,.94));fig.text(.5,.015,f"{len(T):,} labelled test rows · target calibration alpha {args.alpha:.1%} · recall {result['recall']:.2%} · FPR {result['fpr']:.2%}",ha="center",fontsize=10)
    fig.savefig(args.output/"benchmark.png",dpi=150)
    print(json.dumps(result,indent=2))
if __name__=="__main__":main()
