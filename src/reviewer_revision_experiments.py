from __future__ import annotations
import sys, time, json
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent/'MBO-Research'))
from src.mbo import MBO
from src.benchmarks import BENCHMARK_BY_NAME

ROOT=Path(__file__).resolve().parent/'MBO-Research'
OUT=ROOT/'results'/'reviewer_revision'
OUT.mkdir(parents=True,exist_ok=True)
D=30; POP=50; FE=10000; SEEDS=range(10)
FUNCTIONS=['Sphere','Rastrigin','Ackley','Rosenbrock','Griewank']

class ConfigAH(MBO):
    def __init__(self,*args,c_adaptive=True,eta_adaptive=True,eta_max=.20,step_decay=.95,**kwargs):
        super().__init__(*args,**kwargs)
        self.c_adaptive=c_adaptive; self.eta_adaptive=eta_adaptive
        self.eta_max=eta_max; self.step_decay=step_decay
    def _generate_neighbor(self,i):
        x=self.population[i]; p=self.pbest_positions[i]; g=self.best_position
        t=min(1.,self.evaluations/self.max_evaluations)
        if self.c_adaptive: c1,c2=2.-.5*t,.5+1.5*t
        else: c1=c2=1.5
        eta=.02+(self.eta_max-.02)*(1.-t) if self.eta_adaptive else .11
        r1=self.rng.uniform(0,1,self.dimensions); r2=self.rng.uniform(0,1,self.dimensions)
        z=self.rng.normal(0,1,self.dimensions)
        return np.clip(x+c1*r1*(p-x)+c2*r2*(g-x)+eta*self.step_size*z,self.lower_bound,self.upper_bound)
    def solve(self):
        self._initialize_population(); tours=0
        while self.evaluations<self.max_evaluations:
            incoming=[]
            for i in range(self.population_size):
                if self.evaluations>=self.max_evaluations: break
                incoming=self._process_bird(i,incoming)
            tours+=1; self.history.append(self.best_fitness)
            if tours>=self.tours:
                self._rotate_flock(); tours=0; self.step_size*=self.step_decay
        return {'best_position':self.best_position.copy(),'best_fitness':self.best_fitness,'evaluations':self.evaluations,'history':self.history.copy()}

class DiversityAH(ConfigAH):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs); self.div=[]; self.targets=[50,2500,5000,7500,10000]
    def _diversity(self):
        p=np.asarray(self.population); span=np.maximum(self.upper_bound-self.lower_bound,1e-12)
        return float(np.mean(np.std(p,axis=0)/span))
    def _process_bird(self,i,incoming):
        out=super()._process_bird(i,incoming)
        while self.targets and self.evaluations>=self.targets[0]:
            self.div.append((self.targets.pop(0),self._diversity()))
        return out
    def solve(self):
        result=super().solve()
        return result

class DiversityHybrid(MBO):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs); self.div=[]; self.targets=[50,2500,5000,7500,10000]
    def _diversity(self):
        p=np.asarray(self.population); span=np.maximum(self.upper_bound-self.lower_bound,1e-12)
        return float(np.mean(np.std(p,axis=0)/span))
    def _process_bird(self,i,incoming):
        out=super()._process_bird(i,incoming)
        while self.targets and self.evaluations>=self.targets[0]:
            self.div.append((self.targets.pop(0),self._diversity()))
        return out
    def solve(self):
        result=super().solve()
        return result

common_params=dict(dimensions=D,population_size=POP,neighbors_count=3,shared_neighbors=1,tours=10,max_evaluations=FE)
ablation=[
 ('AH-MBO adaptive',True,True),('Fixed c1/c2',False,True),('Fixed eta',True,False),('All fixed',False,False)]
sensitivity=[
 ('eta_max=0.10',.10,.95),('eta_max=0.20',.20,.95),('eta_max=0.30',.30,.95),
 ('step_decay=0.90',.20,.90),('step_decay=0.95',.20,.95),('step_decay=0.99',.20,.99)]
rows_a=[]; rows_s=[]; rows_d=[]
t0=time.time()
for fn in FUNCTIONS:
    b=BENCHMARK_BY_NAME[fn]; bounds=b.bounds(D)
    for seed in SEEDS:
        for label,ca,ea in ablation:
            opt=ConfigAH(objective=b.function,bounds=bounds,seed=seed,**common_params,c_adaptive=ca,eta_adaptive=ea)
            r=opt.solve(); rows_a.append({'function':fn,'seed':seed,'variant':label,'best_fitness':r['best_fitness']})
        for label,emax,decay in sensitivity:
            opt=ConfigAH(objective=b.function,bounds=bounds,seed=seed,**common_params,eta_max=emax,step_decay=decay)
            r=opt.solve(); rows_s.append({'function':fn,'seed':seed,'setting':label,'best_fitness':r['best_fitness']})
        ah=DiversityAH(objective=b.function,bounds=bounds,seed=seed,**common_params)
        ah.solve()
        hy=DiversityHybrid(objective=b.function,bounds=bounds,seed=seed,**common_params)
        hy.solve()
        for alg,obj in [('AH-MBO',ah),('Hybrid MBO-PSO',hy)]:
            vals={fe:dv for fe,dv in obj.div}
            d0=vals.get(50)
            for fe in [2500,5000,7500,10000]:
                dv=vals.get(fe)
                rows_d.append({'function':fn,'seed':seed,'algorithm':alg,'FE':fe,'normalized_diversity':dv,
                               'relative_reduction':(1-dv/d0) if d0 and dv is not None else np.nan})
    print(f'completed {fn}; elapsed={time.time()-t0:.1f}s',flush=True)

for rows, fname in [(rows_a,'ablation_raw.csv'),(rows_s,'sensitivity_raw.csv'),(rows_d,'diversity_raw.csv')]:
    p=OUT/fname; new=pd.DataFrame(rows)
    if p.exists(): new=pd.concat([pd.read_csv(p),new],ignore_index=True)
    new.to_csv(p,index=False)
# compact summaries
for name,df,key in [('ablation',pd.DataFrame(rows_a),'variant'),('sensitivity',pd.DataFrame(rows_s),'setting')]:
    sm=df.groupby(['function',key]).best_fitness.agg(['mean','std','median','min','max']).reset_index()
    sm.to_csv(OUT/f'{name}_summary.csv',index=False)
df=pd.DataFrame(rows_d)
dsm=df.groupby(['function','algorithm','FE']).agg(mean_diversity=('normalized_diversity','mean'),mean_relative_reduction=('relative_reduction','mean'),sd_relative_reduction=('relative_reduction','std')).reset_index()
dsm.to_csv(OUT/'diversity_summary.csv',index=False)
print('TOTAL',len(rows_a),len(rows_s),len(rows_d),'seconds',time.time()-t0)
