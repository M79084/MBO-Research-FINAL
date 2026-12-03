import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from benchmarks import BENCHMARKS
def test_global_optima():
    z=np.zeros(30)
    for name in ("Sphere","Rastrigin","Ackley","Griewank"):
        assert abs(BENCHMARKS[name][0](z))<1e-10
    assert abs(BENCHMARKS["Rosenbrock"][0](np.ones(30)))<1e-10

def test_qap_solver_returns_permutation():
    from qap_mbo import QAPMBO, qap_cost
    flow=np.array([[0,2,1],[2,0,3],[1,3,0]],dtype=float)
    dist=np.array([[0,4,2],[4,0,5],[2,5,0]],dtype=float)
    result=QAPMBO(flow,dist,birds=5,neighbors=3,shared=1,tours=2,
                  max_evaluations=100,seed=7).run()
    assert sorted(result["best_x"].tolist())==[0,1,2]
    assert result["best_fitness"]==qap_cost(result["best_x"],flow,dist)
