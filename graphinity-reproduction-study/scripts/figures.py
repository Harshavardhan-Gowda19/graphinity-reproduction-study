"""Draw vector figures for the manuscript from the verified CSV tables."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
import numpy as np
from common import ROOT, RESULT, CUTS, PREDS, read

OUT = ROOT/"manuscript/figures"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.size":8,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.labelsize":8,"axes.titlesize":9,"legend.fontsize":7,
                     "pdf.fonttype":42, "axes.axisbelow":True})
blue, rust, teal, gray = "#25527a","#a14426","#13806e","#5e6265"


def save(fig,name):
    fig.savefig(OUT / (name+".pdf"),bbox_inches="tight",pad_inches=.04)
    plt.close(fig)


def experiment():
    rows = [r for f in sorted((PREDS / "w_rev_muts_w_non_binders").glob("*random-fold*.csv")) for r in read(f)]
    y,p = [np.array([float(r[k]) for r in rows]) for k in ("true_label","pred_score")]
    fig, ax = plt.subplots(figsize=(3.22,2.4),layout="constrained")
    lim=(-10.5,3.2)
    ax.plot(lim,lim,color=gray,ls="--",lw=.8,label="Identity")
    s = y == -8
    ax.scatter(y[~s],p[~s],s=7,c=blue,alpha=.45,lw=0,label="Measured")
    ax.scatter(y[s],p[s],s=10,c=rust,alpha=.65,lw=0,label="Non-binder")
    ax.set(xlim=lim,ylim=lim,xlabel="Reference ΔΔG (kcal/mol)",ylabel="Predicted ΔΔG (kcal/mol)")
    ax.legend(frameon=False,loc="upper left")
    save(fig,"random_predictions")
    fig, ax=plt.subplots(figsize=(3.3,2.63),layout="constrained")
    summary=read(RESULT/"experimental_metrics.csv")
    for a,b,c,m in [(0,0,teal,"o"),(0,1,teal,"s"),(1,0,rust,"o"),(1,1,rust,"s")]:
        data=[r for r in summary if int(r["reverse"])==a and int(r["nonbind"])==b]
        ax.plot(range(4),[float(r["r"]) for r in data],c=c,ls="--" if b else "-",marker=m,ms=4,
                label=f"{'With' if a else 'No'} reverse, {'with' if b else 'no'} NB")
    ax.set(xticks=range(4),xticklabels=["Random","100%","90%","70%"],ylabel="Pooled test Pearson r",
           xlabel="Length-matched CDR identity cutoff",ylim=(-.09,1))
    ax.axhline(0,c=gray,lw=.5);ax.grid(axis="y",alpha=.2)
    ax.legend(loc="upper right",frameon=False)
    save(fig,"cutoffs")


def synthetic():
    rows=read(RESULT/"synthetic_metrics.csv")
    fig,axes=plt.subplots(2,2,figsize=(6.9,3.8),layout="constrained")
    for ax,panel,read_x,lab,title in [
        (axes[0,0],"Figure3a",lambda s:int(s.split("_")[-1]),"Training + validation observations","A   Sample size"),
        (axes[0,1],"Figure4b",lambda s:int(s[:-3]),"Shuffled training + validation labels (%)","B   Shuffling"),
        (axes[1,0],"Figure4c",float,"Gaussian noise scale (kcal/mol)","C   Independent label noise")]:
        arr=sorted((read_x(r["setting"]),float(r["r"]),float(r["sd_ratio"])) for r in rows if r["panel"]==panel)
        x,y,s=zip(*arr)
        ax.plot(x,y,'o-',c=blue,ms=3,label="Pearson r")
        ax.plot(x,s,'s--',c=rust,ms=3,label="SD ratio")
        ax.set(xlabel=lab,ylim=(-.1,1.05));ax.set_title(title,loc="left",weight="bold")
        if panel=="Figure3a":
            ax.set_xscale("log");ax.legend(frameon=False)
        ax.grid(axis="y",alpha=.2)
    ax=axes[1,1]
    d={r["setting"]:float(r["sd_ratio"]) for r in rows if r["panel"]=="Figure3b"}
    for i,(k,n) in enumerate([("sequence","Sequence"),("substitution_type","Substitution"),("mutation_distribution","Position")]):
        x=[d[f"{z}_{k}_diversity"] for z in ("min","max")]
        ax.plot(x,[i,i],c=gray,lw=1);ax.scatter(x,[i,i],c=[rust,teal],s=22,zorder=3)
    ax.set(yticks=range(3),yticklabels=["Sequence","Substitution","Position"],xlim=(0,1.02),ylim=(-.45,2.55),xlabel="SD ratio")
    ax.legend(handles=[Line2D([],[],ls="",marker="o",color=c,ms=4,label=l) for c,l in [(rust,"Minimized"),(teal,"Maximized")]],loc="upper left",frameon=False,fontsize=6)
    ax.set_title("D   Diversity of training data",loc="left",weight="bold");ax.grid(axis="x",alpha=.2)
    save(fig,"synthetic")
    fig,ax=plt.subplots(figsize=(3.25,1.62),layout="constrained")
    h=read(RESULT/"synthetic_histogram.csv")
    edges=[float(r["left"]) for r in h]+[float(h[-1]["right"])]
    for k,c,l in [("true_count",gray,"FoldX"),("pred_count",blue,"Graphinity")]:
        ax.stairs([int(r[k])/1000 for r in h],edges,color=c,label=l,lw=1.45)
    ax.set(xlabel="ΔΔG (kcal/mol)",ylabel="Count (thousands)");ax.legend(frameon=False)
    save(fig,"histogram")
    with np.load(RESULT/"synthetic_density.npz") as bins:
        fig,ax=plt.subplots(figsize=(3.25,2.15),layout="constrained")
        count = np.ma.masked_less(bins["count"].T,1)
        mesh=ax.pcolormesh(bins["x"],bins["y"],count,norm=LogNorm(),cmap="viridis")
        lower=max(bins["x"][0],bins["y"][0]); upper=min(bins["x"][-1],bins["y"][-1])
        ax.plot([lower,upper],[lower,upper],ls="--",c="#606060",lw=.7)
        ax.set(xlabel="FoldX ΔΔG (kcal/mol)",ylabel="Predicted ΔΔG (kcal/mol)")
        fig.colorbar(mesh,ax=ax,label="Count per bin")
        save(fig,"synthetic_density")


def pilot():
    rows=read(RESULT/"v100/metrics.csv")
    contact=read(RESULT/"contact_metrics.csv")
    fig,ax=plt.subplots(figsize=(3.25,2),layout="constrained")
    for j,cut in enumerate(("random","100")):
        x0=j-.16
        model=[float(r["mae"]) for r in rows if r["cut"]==cut and r["model"]=="Small EGNN"]
        ax.scatter(x0+np.linspace(-.045,.045,len(model)),model,c=blue,s=24,marker="o",label="Small EGNN" if j==0 else None)
        base=[("Training median",gray,"s"),("Released Graphinity",rust,"D"),("Contact count",teal,"^")]
        for i,(key,c,m) in enumerate(base):
            d=contact if i==2 else [r for r in rows if r["model"]==key]
            ax.scatter(x0+.11*(i+1),float(next(r for r in d if r["cut"]==cut)["mae"]),marker=m,c=c,s=25,label=key if j==0 else None)
    ax.set(xlim=(-.52,1.52),xticks=[0,1],xticklabels=["Random","100% CDR"],ylabel="MAE (kcal/mol)",ylim=(1.25,2.25))
    ax.grid(axis="y",alpha=.2);ax.legend(ncol=2,frameon=False,loc="lower center",bbox_to_anchor=(.5,1.0))
    save(fig,"pilot")


def architecture():
    table=read(RESULT/"graph_example.csv")
    fig,axes=plt.subplots(1,2,figsize=(3.35,1.5),layout="constrained")
    for ax,state in zip(axes,("WT","Alanine model")):
        rows=[r for r in table if r["state"]==state]
        for cross,c in [("0","#a7afb5"),("1",rust)]:
            segments=[[(float(r["x"]),float(r["z"])),(float(r["u"]),float(r["w"]))] for r in rows if r["cross"]==cross]
            ax.add_collection(LineCollection(segments,colors=c,linewidths=.35,alpha=.52))
        nodes={r["i"]:(float(r["x"]),float(r["z"])) for r in rows}
        nodes.update({r["j"]:(float(r["u"]),float(r["w"])) for r in rows})
        ax.scatter(*zip(*nodes.values()),c=blue,s=2,lw=0)
        ax.set_aspect("equal");ax.set(xlim=(-10,10),ylim=(-9,9))
        ax.axis("off");ax.set_title(state+" ("+str(len(nodes))+" atoms)",fontsize=8)
    save(fig,"graph_pair")


if __name__=="__main__":
    architecture()
    experiment()
    synthetic()
    pilot()
