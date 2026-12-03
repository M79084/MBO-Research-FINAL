import csv, sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from benchmarks import BENCHMARKS
from mbo_continuous import ContinuousMBO
def main():
    table=ROOT/"results/tables/continuous_results.csv"
    plots=ROOT/"results/plots"; plots.mkdir(parents=True,exist_ok=True)
    runs,dim,budget=30,30,10000
    rows=[]
    for name,(fn,lo,hi,opt) in BENCHMARKS.items():
        vals=[]; curves=[]
        for r in range(runs):
            result=ContinuousMBO(fn,lo,hi,dimension=dim,birds=21,neighbors=3,shared=1,
                tours=10,max_evaluations=budget,perturbation=.01,seed=20261127+r).run()
            vals.append(result["best_fitness"]); curves.append(np.asarray(result["history"]))
        vals=np.asarray(vals); length=min(map(len,curves))
        avgcurve=np.mean(np.vstack([c[:length] for c in curves]),axis=0)
        rows.append({"function":name,"dimension":dim,"runs":runs,"mean":vals.mean(),
            "std":vals.std(ddof=1),"best":vals.min(),"worst":vals.max(),
            "known_optimum":opt,"evaluation_budget":budget})
        plt.figure(figsize=(8,5)); plt.plot(avgcurve)
        plt.yscale("log"); plt.xlabel("Tour step"); plt.ylabel("Best-so-far objective")
        plt.title("Continuous MBO convergence — "+name); plt.grid(True,alpha=.3)
        plt.tight_layout(); plt.savefig(plots/(name.lower()+"_convergence.png"),dpi=150); plt.close()
    with table.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("Saved",table)
    for row in rows: print(row)
if __name__=="__main__": main()
