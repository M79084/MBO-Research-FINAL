"""Continuous adaptation; not the original QAP formulation."""
import numpy as np
class ContinuousMBO:
    def __init__(self, objective, lower, upper, dimension=30, birds=21, neighbors=3,
                 shared=1, tours=10, max_evaluations=30000, perturbation=.10, seed=None):
        if birds<3 or birds%2==0: raise ValueError("birds must be odd and >= 3")
        if neighbors<1 or not 0<=shared<neighbors: raise ValueError("require neighbors >= 1 and 0 <= shared < neighbors")
        self.f=objective; self.lo=np.broadcast_to(np.asarray(lower,float),(dimension,))
        self.hi=np.broadcast_to(np.asarray(upper,float),(dimension,)); self.d=dimension
        self.n=birds; self.k=neighbors; self.x=shared; self.m=tours
        self.budget=max_evaluations; self.perturbation=perturbation
        self.rng=np.random.default_rng(seed)
    def evaluate(self,x): return float(self.f(x))
    def neighbor(self,x):
        return np.clip(x+self.rng.uniform(-self.perturbation,self.perturbation,self.d)*(self.hi-self.lo),self.lo,self.hi)
    def run(self):
        flock=[self.rng.uniform(self.lo,self.hi) for _ in range(self.n)]
        scores=[self.evaluate(v) for v in flock]; evals=self.n
        bi=int(np.argmin(scores)); best=flock[bi].copy(); bestval=scores[bi]; history=[bestval]
        while evals<self.budget:
            for _ in range(self.m):
                if evals>=self.budget: break
                # Leader: generate k neighbors; pass its best unused neighbor(s).
                cand=[self.neighbor(flock[0]) for _ in range(self.k)]
                vals=[self.evaluate(v) for v in cand]; evals+=len(cand)
                order=np.argsort(vals); used=set()
                if vals[int(order[0])]<scores[0]:
                    j=int(order[0]); flock[0],scores[0]=cand[j],vals[j]; used.add(j)
                shared_pool=[(cand[int(j)].copy(),vals[int(j)]) for j in order if int(j) not in used][:self.x]
                for b in range(1,self.n):
                    if evals>=self.budget: break
                    # The follower evaluates k-x of its own neighbors and receives x from its predecessor.
                    own=[self.neighbor(flock[b]) for _ in range(self.k-self.x)]
                    ownvals=[self.evaluate(v) for v in own]; evals+=len(own)
                    incoming=shared_pool
                    pool=own+[v for v,_ in incoming]; pv=ownvals+[v for _,v in incoming]
                    used_own=set()
                    if pool and min(pv)<scores[b]:
                        j=int(np.argmin(pv)); flock[b],scores[b]=pool[j].copy(),pv[j]
                        if j<len(own): used_own.add(j)
                        else: incoming.pop(j-len(own))
                    # Pass this bird's best own neighbors not used to replace it.
                    shared_pool=[(own[j].copy(),ownvals[j]) for j in np.argsort(ownvals)
                                 if int(j) not in used_own][:self.x]
                j=int(np.argmin(scores))
                if scores[j]<bestval: best,bestval=flock[j].copy(),scores[j]
                history.append(bestval)
            if evals<self.budget:
                flock=flock[1:]+flock[:1]; scores=scores[1:]+scores[:1]
        return {"best_x":best,"best_fitness":float(bestval),"evaluations":evals,"history":history}
