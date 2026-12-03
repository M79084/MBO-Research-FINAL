"""Permutation/QAP MBO with pairwise-exchange neighborhoods."""
import numpy as np
def qap_cost(p,flow,distance):
    p=np.asarray(p,dtype=int); return float(np.sum(flow*distance[np.ix_(p,p)]))
def swap_neighbor(p,rng):
    q=p.copy(); i,j=rng.choice(len(q),2,replace=False); q[i],q[j]=q[j],q[i]; return q
class QAPMBO:
    def __init__(self,flow,distance,birds=51,neighbors=3,shared=1,tours=10,max_evaluations=100000,seed=None):
        self.flow=np.asarray(flow,float); self.distance=np.asarray(distance,float)
        if self.flow.shape!=self.distance.shape or self.flow.ndim!=2 or self.flow.shape[0]!=self.flow.shape[1]:
            raise ValueError("flow and distance must be equal-size square matrices")
        if birds<3 or birds%2==0 or neighbors<1 or not 0<=shared<neighbors:
            raise ValueError("invalid MBO parameters")
        self.n=self.flow.shape[0]; self.birds=birds; self.k=neighbors; self.x=shared
        self.m=tours; self.budget=max_evaluations; self.rng=np.random.default_rng(seed)
    def run(self):
        flock=[self.rng.permutation(self.n) for _ in range(self.birds)]
        scores=[qap_cost(p,self.flow,self.distance) for p in flock]; evals=self.birds
        j=int(np.argmin(scores)); best=flock[j].copy(); bestval=scores[j]; history=[bestval]
        while evals<self.budget:
            for _ in range(self.m):
                if evals>=self.budget: break
                cand=[swap_neighbor(flock[0],self.rng) for _ in range(self.k)]
                vals=[qap_cost(p,self.flow,self.distance) for p in cand]; evals+=len(cand)
                order=np.argsort(vals); used=set()
                if vals[int(order[0])]<scores[0]:
                    j=int(order[0]); flock[0],scores[0]=cand[j],vals[j]; used.add(j)
                shared_pool=[(cand[int(j)].copy(),vals[int(j)]) for j in order if int(j) not in used][:self.x]
                for b in range(1,self.birds):
                    if evals>=self.budget: break
                    own=[swap_neighbor(flock[b],self.rng) for _ in range(self.k-self.x)]
                    ov=[qap_cost(p,self.flow,self.distance) for p in own]; evals+=len(own)
                    incoming=shared_pool
                    pool=own+[p for p,_ in incoming]; pv=ov+[v for _,v in incoming]
                    used_own=set()
                    if pool and min(pv)<scores[b]:
                        j=int(np.argmin(pv)); flock[b],scores[b]=pool[j].copy(),pv[j]
                        if j<len(own): used_own.add(j)
                        else: incoming.pop(j-len(own))
                    shared_pool=[(own[j].copy(),ov[j]) for j in np.argsort(ov)
                                 if int(j) not in used_own][:self.x]
                j=int(np.argmin(scores))
                if scores[j]<bestval: best,bestval=flock[j].copy(),scores[j]
                history.append(bestval)
            if evals<self.budget:
                flock=flock[1:]+flock[:1]; scores=scores[1:]+scores[:1]
        return {"best_x":best,"best_fitness":float(bestval),"evaluations":evals,"history":history}
