"""Replay the saved LIBSVM one-class RBF decision function on archived labels."""
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from scipy.spatial.distance import cdist
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
def main():
    d=loadmat(ROOT/"test_data.mat",simplify_cells=True)
    m=loadmat(ROOT/"ocsvm_model.mat",simplify_cells=True)
    model=m["ocsvmModel"]; norm=m["normParam"]
    assert model["Parameters"][0]==2 and model["Parameters"][1]==2, "Expected one-class RBF LIBSVM model"
    sv=model["SVs"].toarray(); coef=np.asarray(model["sv_coef"])
    gamma=float(model["Parameters"][3]); rho=float(model["rho"])-0.03
    positive,negative=d["positiveData"],d["negativeData"]
    x=np.vstack((positive,negative))
    truth=np.arange(len(x))>=len(positive)
    def score(data):
        z=(data-norm["min"])/(norm["max"]-norm["min"])
        return np.exp(-gamma*cdist(z,sv,"sqeuclidean"))@coef-rho
    valid=np.isfinite(x).all(axis=1)
    if not valid.all(): raise ValueError("Non-finite test data")
    alarm=score(x)<=0
    cm=np.array([[np.sum(~truth&~alarm),np.sum(~truth&alarm)],[np.sum(truth&~alarm),np.sum(truth&alarm)]])
    recall=cm[1,1]/cm[1].sum();fpr=cm[0,1]/cm[0].sum()
    print("confusion",cm.tolist(),"recall",recall,"false positive rate",fpr)
    plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False})
    fig,ax=plt.subplots(1,3,figsize=(14,5.6),gridspec_kw={"width_ratios":[1,1,1]},layout="constrained")
    for a in ax[:2]:
        a.scatter(positive[:,0],positive[:,1],s=7,c="#247d91",alpha=.32,label="Labelled normal")
        a.scatter(negative[:,0],negative[:,1],s=7,c="#cf7840",alpha=.34,label="Labelled anomaly")
        a.set(xlabel="Temperature",ylabel="Humidity")
    ax[0].set_title("Full archived test range")
    ax[0].legend(loc="best",frameon=False)
    a=ax[1]
    lo=norm["min"]-.15*(norm["max"]-norm["min"])
    hi=norm["max"]+.15*(norm["max"]-norm["min"])
    xx,yy=np.meshgrid(np.linspace(lo[0],hi[0],320),np.linspace(lo[1],hi[1],320))
    zz=score(np.c_[xx.ravel(),yy.ravel()]).reshape(xx.shape)
    a.contour(xx,yy,zz,levels=[0],colors=["#142d42"],linewidths=2)
    a.set(xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]),title="Adjusted boundary · training range")
    b=ax[2];b.imshow(cm,cmap="Blues",vmin=0,vmax=cm.max())
    for i in range(2):
        for j in range(2):
            b.text(j,i,f"{cm[i,j]:,}",ha="center",va="center",fontsize=20,color="white" if cm[i,j]>.55*cm.max() else "#142d42")
    b.set(xticks=[0,1],yticks=[0,1],xticklabels=["Normal","Alarm"],yticklabels=["Normal","Anomaly"],xlabel="Model decision",ylabel="Archived label",title=f"Detection rate {recall:.1%} · FPR {fpr:.1%}")
    fig.suptitle("Wireless sensor anomaly detection · DFN–OCSVM",fontsize=19,fontweight="bold",color="#142d42")
    fig.get_layout_engine().set(rect=(0,.06,1,.94))
    fig.text(.5,.018,"Saved RBF model · script.m adjustment: rho − 0.03 · no refitting; labels from test_data.mat",ha="center",fontsize=9,color="#566979")
    out=ROOT/"docs/images/saved-model-replay.png";out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(out,dpi=150,bbox_inches="tight")
if __name__=="__main__":main()
