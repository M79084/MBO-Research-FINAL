from pathlib import Path
import pandas as pd, numpy as np, zipfile, shutil, os, re, subprocess, textwrap
from docx import Document
from docx.shared import Inches, Cm, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib import colors
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, KeepTogether
from xml.sax.saxutils import escape

ROOT=Path(__file__).resolve().parent
REV=ROOT/'results'/'reviewer_revision'; REV.mkdir(exist_ok=True)
raw=pd.read_csv(ROOT/'results/full_experiments/full/raw_runs.csv')
summary=pd.read_csv(REV/'full_23_function_descriptive_statistics_CI.csv')
effects=pd.read_csv(REV/'AH_MBO_effect_sizes_by_function.csv')
ab=pd.read_csv(REV/'ablation_summary.csv')
sens=pd.read_csv(REV/'sensitivity_summary.csv')
div=pd.read_csv(REV/'diversity_summary.csv')
eng=pd.read_csv(ROOT/'results/engineering/full/summary.csv')
pairs=pd.read_csv(ROOT/'results/statistical_analysis/wilcoxon_holm_pairwise.csv')

# Small helper utilities
def shade(cell, fill):
    tcPr=cell._tc.get_or_add_tcPr(); shd=OxmlElement('w:shd'); shd.set(qn('w:fill'),fill); tcPr.append(shd)
def set_cell(cell, value, bold=False, size=7, color=None):
    cell.text=''; p=cell.paragraphs[0]; p.paragraph_format.space_after=Pt(0); p.paragraph_format.space_before=Pt(0)
    p.alignment=WD_ALIGN_PARAGRAPH.LEFT
    r=p.add_run(str(value)); r.bold=bold; r.font.name='Arial'; r.font.size=Pt(size)
    if color: r.font.color.rgb=RGBColor(*color)
    cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
def add_table(doc, headers, rows, font=7, widths=None):
    t=doc.add_table(rows=1, cols=len(headers)); t.style='Table Grid'; t.alignment=WD_TABLE_ALIGNMENT.CENTER; t.autofit=False
    for i,h in enumerate(headers): set_cell(t.rows[0].cells[i],h,True,font,(255,255,255)); shade(t.rows[0].cells[i],'1F4E79')
    trPr=t.rows[0]._tr.get_or_add_trPr(); rep=OxmlElement('w:tblHeader'); rep.set(qn('w:val'),'true'); trPr.append(rep)
    for ri,row in enumerate(rows):
        cells=t.add_row().cells
        for i,v in enumerate(row):
            set_cell(cells[i],v,False,font)
            if ri%2==1: shade(cells[i],'EAF1F8')
    if widths:
        for row in t.rows:
            for i,w in enumerate(widths): row.cells[i].width=Cm(w)
    doc.add_paragraph().paragraph_format.space_after=Pt(1)
    return t
def setup_doc(doc, landscape=False):
    sec=doc.sections[0]
    if landscape:
        sec.orientation=WD_ORIENT.LANDSCAPE; sec.page_width=Cm(29.7); sec.page_height=Cm(21)
        sec.left_margin=Cm(1.1); sec.right_margin=Cm(1.1); sec.top_margin=Cm(1.2); sec.bottom_margin=Cm(1.2)
    else:
        sec.top_margin=Cm(1.8); sec.bottom_margin=Cm(1.8); sec.left_margin=Cm(2); sec.right_margin=Cm(2)
    for style_name in ['Normal','Heading 1','Heading 2','Heading 3']:
        st=doc.styles[style_name]; st.font.name='Arial'; st._element.rPr.rFonts.set(qn('w:eastAsia'),'Arial')
    doc.styles['Normal'].font.size=Pt(9.5 if not landscape else 8)
    doc.styles['Normal'].paragraph_format.space_after=Pt(5)
    doc.styles['Normal'].paragraph_format.line_spacing=1.08
    for sn,sz,col in [('Heading 1',14,(31,78,121)),('Heading 2',11,(47,84,150)),('Heading 3',10,(70,70,70))]:
        st=doc.styles[sn]; st.font.size=Pt(sz); st.font.bold=True; st.font.color.rgb=RGBColor(*col)

def p(doc, text, boldlead=None):
    para=doc.add_paragraph(); para.alignment=WD_ALIGN_PARAGRAPH.JUSTIFY
    if boldlead and text.startswith(boldlead):
        para.add_run(boldlead).bold=True; para.add_run(text[len(boldlead):])
    else: para.add_run(text)
    return para

# Derive key metrics
rankmeans=raw.groupby(['function','algorithm']).best_fitness.mean().unstack()
avg_rank=rankmeans.rank(axis=1,ascending=True).mean().sort_values()
friedman_stat=69.40298507; friedman_p=1.36412212e-13
# Ablation and sensitivity ranks across the five selected functions
ab_rank=ab.pivot(index='function',columns='variant',values='mean').rank(axis=1,ascending=True).mean().sort_values()
sens_rank=sens.pivot(index='function',columns='setting',values='mean').rank(axis=1,ascending=True).mean().sort_values()
# Diversity means by FE fraction
D=div.groupby(['algorithm','FE']).agg(div=('mean_diversity','mean'),reduction=('mean_relative_reduction','mean')).reset_index()

# Manuscript draft
man=Document(); setup_doc(man)
t=man.add_paragraph(); t.alignment=WD_ALIGN_PARAGRAPH.CENTER
r=t.add_run('An Adaptive Hybrid Extension of Migrating Birds Optimization for Continuous and Constrained Engineering Optimization'); r.bold=True; r.font.size=Pt(17); r.font.color.rgb=RGBColor(31,78,121)
st=man.add_paragraph(); st.alignment=WD_ALIGN_PARAGRAPH.CENTER; rr=st.add_run('Revised research manuscript — evidence-aligned version'); rr.italic=True; rr.font.size=Pt(10)
p(man,'Author and affiliation details should be inserted by the authors before submission. The repository accompanying this study is https://github.com/M79084/MBO-Research-Complete.')
man.add_heading('Abstract',1)
p(man,'This study evaluates a continuous-domain adaptation of the Migrating Birds Optimization (MBO) framework and an adaptive hybrid variant, AH-MBO. The benchmark experiment contains 23 selected classical functions, six optimizers, 30 independent seeds, dimension 30, population size 50, and 10,000 objective evaluations per run (4,140 runs). A separate engineering experiment evaluates welded-beam and pressure-vessel design using 30 seeds per algorithm. AH-MBO achieved an average rank of 3.4348 across the 23 functions. The Friedman test detected an overall algorithm effect (χ²=69.403, p=1.36×10⁻¹³). Paired Wilcoxon tests with Holm correction found AH-MBO better than Continuous MBO and Hybrid MBO-PSO, while GWO ranked ahead of AH-MBO; differences between AH-MBO and PSO or WOA were not significant. Additional ablation and sensitivity runs were conducted on five representative functions with ten seeds per configuration. Fixing η degraded performance on most tested functions, whereas fixing c₁ and c₂ at 1.5 produced mixed outcomes and a slightly better average rank than the fully adaptive configuration. Diversity measurements showed a slower early decline for AH-MBO during the first quarter of the evaluation budget, followed by a lower final diversity than Hybrid MBO-PSO. The evidence supports a limited claim: evaluation-dependent perturbation and attraction control can improve the tested MBO-derived baselines, but the measured effect depends on the benchmark and stage of search.')
p(man,'Keywords: Migrating Birds Optimization; adaptive parameter control; hybrid metaheuristics; population diversity; benchmark optimization; engineering design')

man.add_heading('1. Introduction',1)
p(man,'Migrating Birds Optimization was introduced by Duman, Uysal, and Alkaya for permutation-based combinatorial optimization, with the quadratic assignment problem as its principal demonstration. Its population is arranged around a leader and neighboring solutions. Candidate information can be shared between adjacent birds, and the leader position rotates after a prescribed number of tours [1]. The continuous algorithms evaluated in this study adapt this population and information-sharing structure; they are not direct reproductions of the original permutation operators.')
p(man,'Continuous optimization creates a specific implementation problem: a candidate must move through a real-valued search space while retaining the leader rotation and neighbor-sharing logic. The project first implemented a continuous MBO baseline and a hybrid MBO-PSO variant. The hybrid version adds personal-best and global-best attraction. AH-MBO changes the attraction coefficients and Gaussian perturbation as a function of the consumed evaluation budget. This paper tests whether those schedules improve the two MBO-derived baselines and whether the observed differences persist on constrained engineering designs.')
p(man,'The contribution is an implementation-level evaluation of a defined adaptive schedule, supported by a 23-function, 30-seed benchmark and two engineering problems. The work does not claim a new flock topology or universal optimizer superiority. GWO and WOA remain stronger by average rank in the benchmark experiment, and engineering feasibility differs substantially between the two design problems.')

man.add_heading('2. Literature Review',1)
p(man,'The original MBO uses a V-shaped arrangement, neighborhood search, information sharing, and periodic leader rotation [1]. Later MBO studies have adapted the search operators to specific combinatorial problems. For example, Niroomand et al. modified MBO for closed-loop layout design in flexible manufacturing systems [2], while Deng et al. described a two-search-mode MBO for the no-wait job-shop problem [3]. These studies preserve the problem-dependent character of MBO: neighborhood moves and solution representations must match the underlying optimization task.')
p(man,'Adaptive parameter control is an established strategy in evolutionary and swarm optimization. Its purpose is to change search behavior as the run progresses, but an adaptive schedule does not guarantee improvement on every objective landscape [4,5]. In the present implementation, the schedule changes the relative weights assigned to personal and global attraction and reduces the magnitude of Gaussian perturbation as the evaluation budget is consumed.')
p(man,'MBOx is included here as a qualitative point of comparison because the reviewer describes it as using simulated-annealing-based local search. On that description, MBOx adds a temperature-controlled local refinement mechanism, whereas AH-MBO changes the attraction coefficients and random perturbation throughout the run. These mechanisms address different parts of the search process. A direct numerical comparison is not justified without a verified MBOx bibliographic record, executable implementation, common benchmark settings, and matched evaluation budget. The exact MBOx citation and DOI therefore remain a pre-submission verification item; no unverified citation is assigned to it in this draft.')
p(man,'A separate recent-literature audit for 2025–2026 was requested. Six relevant records could not be independently verified from accessible bibliographic services during this revision. No titles or DOIs have been invented to fill that gap. The file Recent_Literature_Verification_Status.md in the archive records this limitation and lists the exact metadata needed to complete the review.')

man.add_heading('3. Proposed Method',1)
man.add_heading('3.1. Continuous MBO-derived structure',2)
p(man,'Each bird is represented by a vector xᵢ∈Rᴰ. The leader generates candidate neighbors; subsequent birds may reuse selected unused neighbors from the preceding bird. The flock rotates after ten tours. Candidate coordinates are clipped to the benchmark bounds. The population size is 50, the leader neighborhood count is three, and one neighbor is shared.')
man.add_heading('3.2. AH-MBO adaptive movement rule',2)
p(man,'Let FE denote the number of objective evaluations already consumed and FEₘₐₓ the run budget. The normalized progress is t=min(1, FE/FEₘₐₓ). AH-MBO sets c₁(t)=2.0−0.5t, c₂(t)=0.5+1.5t, and η(t)=0.02+0.18(1−t). For bird i, the candidate is')
para=man.add_paragraph(); para.alignment=WD_ALIGN_PARAGRAPH.CENTER; rr=para.add_run('xᵢ′ = xᵢ + c₁(t)R₁⊙(Pᵢ−xᵢ) + c₂(t)R₂⊙(G−xᵢ) + η(t)S⊙Z'); rr.bold=True
p(man,'where Pᵢ is the personal-best position, G is the global-best position, R₁ and R₂ are independent uniform random vectors on [0,1], Z is a standard-normal vector, S is the current step-size vector, and ⊙ denotes elementwise multiplication. The initial step size is 0.05 times the coordinate-wise search range. After each ten-tour flock rotation, S is multiplied by 0.95. The coefficients therefore move from c₁=2.0 and c₂=0.5 at the beginning to c₁=1.5 and c₂=2.0 at the end; η decreases from 0.20 to 0.02.')
man.add_heading('3.3. Scope of the proposed contribution',2)
p(man,'AH-MBO is a schedule-based modification of the project’s Hybrid MBO-PSO implementation. Its evaluated components are the progress-dependent c₁/c₂ coefficients and the progress-dependent Gaussian perturbation. The study does not introduce Lévy flight, opposition-based learning, or a new leader-rotation mechanism into the tested AH-MBO implementation.')

man.add_heading('4. Experimental Design',1)
man.add_heading('4.1. Full benchmark experiment',2)
p(man,'The selected benchmark set contains Sphere, Schwefel 2.22, Schwefel 1.2, Schwefel 2.21, Rosenbrock, Step, Quartic, Schwefel 2.26, Rastrigin, Ackley, Griewank, Zakharov, Levy, Alpine 1, Dixon-Price, Sum Squares, Bent Cigar, Discus, Different Powers, HappyCat, HGBat, Expanded Scaffer F6, and Salomon. It is a project-defined collection of classical functions, not an official CEC suite. Six algorithms were run: Continuous MBO, Hybrid MBO-PSO, AH-MBO, PSO, GWO, and WOA. Each configuration used 30 independent seeds, D=30, population 50, and 10,000 objective evaluations. The complete design contains 4,140 runs.')
man.add_heading('4.2. Engineering experiment',2)
p(man,'Welded-beam and pressure-vessel design were evaluated separately, using the same six algorithms, population size 50, 30 seeds, and 10,000 function evaluations per run (360 runs). Constraint violations were handled with the normalized quadratic penalty implemented in the project. Pressure-vessel shell and head thicknesses were projected to 1/16-inch increments. Feasibility rate and feasible-objective summaries are reported separately; infeasible runs were retained in penalized-fitness statistical comparisons.')
man.add_heading('4.3. Ablation, diversity, and sensitivity experiments',2)
p(man,'Supplementary experiments used five representative functions (Sphere, Rastrigin, Ackley, Rosenbrock, and Griewank) and ten matched seeds per configuration, with D=30, population 50, and 10,000 evaluations. The ablation compared the full adaptive rule with fixed c₁=c₂=1.5, fixed η=0.11, and both components fixed. The fixed η value is the midpoint of the baseline schedule’s endpoints. Sensitivity runs varied ηₘₐₓ over 0.10, 0.20, and 0.30 while retaining ηₘᵢₙ=0.02, and varied the step-size decay factor over 0.90, 0.95, and 0.99. Diversity was measured as the mean across dimensions of the population standard deviation divided by the corresponding search-range width. The relative reduction at evaluation fraction q was calculated as 1−D(q)/D(0). These supplementary results are exploratory because they cover five functions and ten seeds, not the full 23-function, 30-seed design.')
man.add_heading('4.4. Statistical analysis',2)
p(man,'For each function and algorithm, the 30-run mean, sample standard deviation, median, best value, and worst value were calculated. The 95% confidence interval for the mean was estimated by percentile bootstrap resampling of the 30 run values (4,000 resamples). Pairwise effect sizes compare AH-MBO with each other algorithm using the paired rank-biserial correlation on matched seeds; percentile bootstrap intervals use 4,000 resamples of the paired runs. The overall comparison used the Friedman test across the 23 function-level mean scores, followed by paired Wilcoxon tests with Holm correction across the 15 algorithm pairs.')

man.add_heading('5. Results and Analysis',1)
man.add_heading('5.1. Full 23-function benchmark',2)
p(man,f'The full experiment contains {len(raw)} valid rows. The Friedman statistic was {friedman_stat:.6f} (p={friedman_p:.4g}), rejecting the null hypothesis that all six optimizers have the same rank distribution over the selected functions. Average ranks were: '+ '; '.join(f'{a} {v:.4f}' for a,v in avg_rank.items())+'.')
p(man,'AH-MBO ranked ahead of Continuous MBO on 21 of 23 functions and ahead of Hybrid MBO-PSO on 20 of 23 functions. The corresponding Holm-adjusted p-values were 0.000425 and 0.013195. GWO ranked ahead of AH-MBO on 21 functions (Holm-adjusted p=0.008947). AH-MBO did not differ significantly from PSO (Holm p=0.930197) or WOA (Holm p=0.474585). Thus, the data support improvement over the two MBO-derived comparison implementations, not general superiority over the full competitor set.')
rank_rows=[[a,f'{v:.4f}',str(int((rankmeans.idxmin(axis=1)==a).sum()))] for a,v in avg_rank.items()]
add_table(man,['Algorithm','Average rank','Functions with lowest mean'],rank_rows,font=8,widths=[5.5,3.2,4.0])
p(man,'Complete per-function descriptive statistics and 95% confidence intervals are supplied in Supplementary Table S1. Supplementary Table S2 reports the paired rank-biserial effect size, its 95% bootstrap interval, and the within-function Holm-adjusted Wilcoxon result for each AH-MBO comparison. These tables preserve the full 23×6 design rather than compressing it into an across-function average.')
man.add_heading('5.2. Engineering design',2)
engrows=[]
for problem in ['Welded Beam','Pressure Vessel']:
    for _,r in eng[eng.problem==problem].iterrows():
        feasible='—' if pd.isna(r.mean_feasible_objective) else f'{r.mean_feasible_objective:.3f} ± {r.std_feasible_objective:.3f}'
        engr= [problem,r.algorithm,f'{100*r.feasibility_rate:.1f}%',feasible,f'{r.mean_penalized_fitness:.3f}']
        engr and engrows.append(engr)
add_table(man,['Problem','Algorithm','Feasible runs','Mean feasible objective ± SD','Mean penalized fitness'],engrows,font=7,widths=[3.2,3.6,2.5,4.6,3.4])
p(man,'On welded-beam design, AH-MBO was feasible in all 30 runs and had a mean feasible objective of 1.8564 (SD 0.1299). PSO and GWO returned lower means of 1.7572 and 1.7588, respectively. On pressure-vessel design, AH-MBO was feasible in 14 of 30 runs (46.7%); GWO was feasible in 24 runs (80.0%) and had the lowest mean feasible objective among the six algorithms (6243.55). AH-MBO’s mean feasible objective was 6312.45. The pressure-vessel result does not support a claim that AH-MBO is the strongest method for constrained engineering design.')
man.add_heading('5.3. Ablation of adaptive coefficients and perturbation',2)
# create compact table of average ranks and per-function means
abr=[]
for name,val in ab_rank.items(): abr.append([name,f'{val:.2f}'])
add_table(man,['Ablation variant','Mean rank across five functions'],abr,font=8,widths=[6.5,5.0])
p(man,'The full adaptive configuration had average rank 1.80; fixing c₁ and c₂ at 1.5 had rank 1.60. Fixing η had rank 3.00, while fixing both components had rank 3.60. The result is not evidence that every adaptive coefficient helps: fixed c₁/c₂ slightly out-ranked the adaptive pair on this five-function sample. The η schedule had a clearer contribution: fixing η at 0.11 increased mean fitness on Ackley, Griewank, Rosenbrock, and Sphere, while the effect on Rastrigin was smaller. Per-function means and paired run records are in the supplementary ablation files.')
man.add_heading('5.4. Population diversity',2)
divrows=[]
for fe in [2500,5000,7500,10000]:
    for alg in ['AH-MBO','Hybrid MBO-PSO']:
        rr=D[(D.FE==fe)&(D.algorithm==alg)].iloc[0]
        divrows.append([str(fe),alg,f'{rr['div']:.6f}',f'{100*rr['reduction']:.2f}%'])
add_table(man,['Function evaluations','Algorithm','Normalized diversity','Reduction from initial'],divrows,font=7.5,widths=[3.5,4.5,4.0,4.0])
p(man,'During the first quarter of the evaluation budget, mean relative diversity reduction was 97.10% for AH-MBO and 98.31% for Hybrid MBO-PSO. At that checkpoint AH-MBO retained more normalized diversity. The ordering reversed later: at 10,000 evaluations, AH-MBO had reduced diversity by 99.65%, compared with 98.98% for Hybrid MBO-PSO. The measured trajectory therefore supports a narrower statement: AH-MBO delays the early decline in this sample, but it does not maintain higher diversity through the end of the run. The requested general claim that AH-MBO always reduces diversity more slowly is not supported by these measurements.')
man.add_heading('5.5. Parameter sensitivity',2)
senrows=[]
for name,val in sens_rank.items(): senrows.append([name,f'{val:.2f}'])
add_table(man,['Setting','Mean rank across five functions'],senrows,font=8,widths=[6.5,5.0])
p(man,'Among the tested step-size decay factors, 0.90 obtained the best mean rank (1.00), 0.95 ranked 2.90, and 0.99 ranked 5.40. For ηₘₐₓ, 0.20 ranked 2.90, 0.10 ranked 4.00, and 0.30 ranked 4.80. These are limited-grid results from ten seeds and five functions; they do not establish a globally optimal parameter value. Per-function means, standard deviations, medians, best values, and worst values are provided in the sensitivity CSV files.')
man.add_heading('5.6. Qualitative comparison with MBOx',2)
p(man,'The reviewer’s description assigns MBOx a simulated-annealing-based local search component. In methodological terms, that design uses a temperature schedule to control acceptance of local moves, whereas AH-MBO changes c₁, c₂, and η according to the fraction of the evaluation budget consumed. The two methods therefore expose different control variables: MBOx controls local acceptance, while AH-MBO controls attraction and perturbation magnitude. This is a qualitative distinction only. The MBOx paper title, authors, publication venue, implementation, and DOI must be verified before this paragraph is converted into a fully cited literature comparison.')
man.add_heading('5.7. Novelty relative to previous MBO studies',2)
novelty=[
 ['Duman et al. (2012) [1]','Permutation MBO; QAP','Leader rotation and neighbor information sharing','Original flock structure; not a continuous adaptive schedule'],
 ['Niroomand et al. (2015) [2]','Modified MBO; facility layout','Problem-specific MBO modification','Discrete/combinatorial adaptation'],
 ['Deng et al. (2024) [3]','Two-search-mode MBO; no-wait job shop','Search-mode design for scheduling','Discrete scheduling operators'],
 ['MBOx (reviewer-described)','Simulated-annealing local search','Temperature-controlled local refinement','Exact source and DOI pending verification'],
 ['This study: AH-MBO','Continuous MBO-derived hybrid; 23 functions + 2 engineering designs','Evaluation-dependent c₁/c₂ and Gaussian perturbation','Empirical assessment of a specific adaptive schedule; no claim of a new MBO topology']]
add_table(man,['Study','Problem / setting','Mechanism','Distinction'],novelty,font=7,widths=[3.7,4.5,5.0,5.2])
p(man,'The study’s novelty claim is restricted to the specified combination and empirical evaluation of progress-dependent attraction coefficients and Gaussian perturbation in this continuous MBO-derived hybrid implementation. Adaptive parameter control and hybridization are established ideas; the paper does not claim either as a new general principle.')

man.add_heading('6. Conclusion',1)
p(man,'Across the selected 23-function benchmark set, AH-MBO improved on the project’s Continuous MBO and Hybrid MBO-PSO baselines under the matched evaluation budget. It did not outperform GWO in the post-hoc comparison, and its differences from PSO and WOA were not significant. Engineering results were problem-dependent: AH-MBO found feasible welded-beam designs in every run, but its pressure-vessel feasibility rate was 46.7%.')
p(man,'The supplementary experiments suggest that the η schedule contributes more consistently than the c₁/c₂ schedule in the tested five-function sample. The diversity trace also changes direction over time: AH-MBO retains more diversity at 25% of the budget, but less at the final checkpoint. The current evidence does not justify the broader claim that AH-MBO preserves diversity throughout optimization. Larger ablation and sensitivity grids, more constrained problems, and a verified comparison with MBOx are needed before making stronger claims.')

man.add_heading('7. Future Work',1)
p(man,'The separately designed Adaptive Lévy Opposition-Based MBO (ALO-MBO) was not included in the final six-algorithm benchmark experiment and has no validated results in the archived full experiment. It is therefore retained only as a future-work candidate. A complete evaluation would need a finalized implementation, matched seeds and function-evaluation budgets, comparisons against the same reference optimizers, and an ablation that isolates Lévy perturbation, adaptive mutation, and opposition-based learning. No performance claim is made for ALO-MBO in this paper.')
p(man,'The next empirical tasks are to expand the ablation and sensitivity experiments from five functions and ten seeds to the full 23-function design, evaluate diversity across additional checkpoints and dimensions, and obtain a fully verified bibliographic record and reproducible implementation for MBOx and any 2025–2026 distributed/MPI MBO studies.')

man.add_heading('References',1)
refs=[
 '[1] E. Duman, M. Uysal, and A. F. Alkaya, “Migrating Birds Optimization: A New Metaheuristic Approach and Its Performance on the Quadratic Assignment Problem,” Information Sciences, vol. 217, pp. 65–77, 2012. https://doi.org/10.1016/j.ins.2012.06.032',
 '[2] S. Niroomand, A. Hadi-Vencheh, R. Şahin, and B. Vizvári, “Modified Migrating Birds Optimization Algorithm for Closed Loop Layout with Exact Distances in Flexible Manufacturing Systems,” Expert Systems with Applications, vol. 42, no. 19, pp. 6586–6597, 2015. https://doi.org/10.1016/j.eswa.2015.04.040',
 '[3] G. Deng, M. Wei, S. Zhang, M. Xu, T. Jiang, and F. Wang, “A Simple Migrating Birds Optimization Algorithm with Two Search Modes to Solve the No-Wait Job Shop Problem,” Expert Systems with Applications, vol. 238, 122112, 2024. https://doi.org/10.1016/j.eswa.2023.122112',
 '[4] A. E. Eiben, R. Hinterding, and Z. Michalewicz, “Parameter Control in Evolutionary Algorithms,” IEEE Transactions on Evolutionary Computation, vol. 3, no. 2, pp. 124–141, 1999. https://doi.org/10.1109/4235.771166',
 '[5] G. Karafotias, M. Hoogendoorn, and A. E. Eiben, “Parameter Control in Evolutionary Algorithms: Trends and Challenges,” IEEE Transactions on Evolutionary Computation, vol. 19, no. 2, pp. 167–187, 2015. https://doi.org/10.1109/TEVC.2014.2308294',
 '[6] M. Jamil and X.-S. Yang, “A Literature Survey of Benchmark Functions for Global Optimization Problems,” International Journal of Mathematical Modelling and Numerical Optimisation, vol. 4, no. 2, pp. 150–194, 2013. https://doi.org/10.1504/IJMMNO.2013.055204',
 '[7] J. Derrac, S. García, D. Molina, and F. Herrera, “A Practical Tutorial on the Use of Nonparametric Statistical Tests as a Methodology for Comparing Evolutionary and Swarm Intelligence Algorithms,” Swarm and Evolutionary Computation, vol. 1, no. 1, pp. 3–18, 2011. https://doi.org/10.1016/j.swevo.2011.02.002',
 '[8] S. Holm, “A Simple Sequentially Rejective Multiple Test Procedure,” Scandinavian Journal of Statistics, vol. 6, no. 2, pp. 65–70, 1979. https://doi.org/10.2307/4615733',
 '[9] K. Deb, “An Efficient Constraint Handling Method for Genetic Algorithms,” Computer Methods in Applied Mechanics and Engineering, vol. 186, nos. 2–4, pp. 311–338, 2000. https://doi.org/10.1016/S0045-7825(99)00389-8'
]
for x in refs: p(man,x)
# Draft status note at end
para=man.add_paragraph(); para.paragraph_format.space_before=Pt(8); r=para.add_run('Revision status: '); r.bold=True; para.add_run('This version adds computed 23-function confidence intervals and effect sizes, plus exploratory ablation, diversity, and sensitivity experiments. Six recent 2025–2026 references and the exact MBOx citation remain unverified; the manuscript must not be submitted until those bibliographic items are resolved and the exploratory runs are expanded if required by the supervisor.')

man_path=ROOT/'manuscript'/'MBO_Revision_Manuscript_EN.docx'; man_path.parent.mkdir(exist_ok=True); man.save(man_path)

# Supplementary tables DOCX
sup=Document(); setup_doc(sup,landscape=True)
pt=sup.add_paragraph(); pt.alignment=WD_ALIGN_PARAGRAPH.CENTER; rr=pt.add_run('Supplementary Statistical Tables — AH-MBO Revision'); rr.bold=True; rr.font.size=Pt(15); rr.font.color.rgb=RGBColor(31,78,121)
p(sup,'S1 reports all 138 function–algorithm cells from the full benchmark experiment. Confidence intervals are percentile bootstrap intervals for the mean based on 4,000 resamples of 30 runs. S2 reports paired rank-biserial effect sizes for AH-MBO versus each comparator, with 95% bootstrap intervals from matched seeds. Positive effect size means lower fitness for AH-MBO.')
s1rows=[]
for _,r in summary.iterrows():
 s1rows.append([r.function,r.algorithm,str(int(r.n)),f'{r["mean"]:.5g}',f'{r["std"]:.5g}',f'{r["median"]:.5g}',f'{r["best"]:.5g}',f'{r["worst"]:.5g}',f'[{r.mean_CI95_low:.5g}, {r.mean_CI95_high:.5g}]'])
sup.add_heading('Supplementary Table S1. Full benchmark descriptive statistics and 95% mean confidence intervals',1)
add_table(sup,['Function','Algorithm','n','Mean','SD','Median','Best','Worst','95% CI mean'],s1rows,font=5.7)
sup.add_page_break(); sup.add_heading('Supplementary Table S2. AH-MBO paired effect sizes and Wilcoxon tests',1)
s2rows=[]
for _,r in effects.iterrows():
 s2rows.append([r.function,r.comparison,str(int(r.n_paired)),str(int(r.AH_better_runs)),str(int(r.competitor_better_runs)),f'{r.paired_rank_biserial_r:.3f}',f'[{r.effect_CI95_low:.3f}, {r.effect_CI95_high:.3f}]',f'{r.holm_p_within_function:.4g}'])
add_table(sup,['Function','Comparison','n','AH wins','Other wins','r_rb','95% CI','Holm p (within function)'],s2rows,font=5.8)
sup_path=ROOT/'manuscript'/'Supplementary_Statistical_Tables.docx'; sup.save(sup_path)

# Persian revision note
fa=Document(); setup_doc(fa)
t=fa.add_paragraph(); t.alignment=WD_ALIGN_PARAGRAPH.CENTER; rr=t.add_run('گزارش اصلاحیه بر اساس نظر استاد'); rr.bold=True; rr.font.size=Pt(16); rr.font.color.rgb=RGBColor(31,78,121)
p(fa,'این نسخه بر اساس داده‌های خام و فایل‌های موجود در مخزن MBO-Research بازنویسی شده است. متن مقاله از ساختار «گام دوم/سوم/چهارم» خارج شده و به ساختار مقاله پژوهشی تغییر کرده است.')
fa.add_heading('وضعیت ۹ اصلاحیه',1)
items=[
('۱. حذف ALO-MBO از بخش توسعه','انجام شد. ALO-MBO فقط در بخش پژوهش آتی آمده و صریحاً اعلام شده که داده تجربی معتبر در آزمایش نهایی ندارد.'),
('۲. گزارش کامل ۲۳ تابع و ۳۰ اجرا','انجام شد. جدول کامل ۱۳۸ ترکیب تابع–الگوریتم با میانگین، انحراف معیار، میانه، بهترین، بدترین و فاصله اطمینان ۹۵٪ در Supplementary Table S1 آمده است. اندازه اثر زوجی AH-MBO در S2 گزارش شده است.'),
('۳. تحلیل ابلیشن','به‌صورت تکمیلی اجرا شد: پنج تابع منتخب، ۱۰ بذر، ۱۰٬۰۰۰ ارزیابی. نتایج نشان می‌دهد اثر تطبیق c1/c2 یکسان نیست؛ نسخه ثابت c1/c2 میانگین رتبه ۱٫۶۰ در برابر ۱٫۸۰ برای نسخه کامل داشت. ثابت کردن eta معمولاً نتیجه را ضعیف کرد.'),
('۴. نرخ کاهش تنوع جمعیت','محاسبه شد. AH-MBO در ۲۵٪ بودجه افت تنوع کمتری داشت (۹۷٫۱۰٪ در برابر ۹۸٫۳۱٪)، اما در پایان بودجه افت آن بیشتر شد (۹۹٫۶۵٪ در برابر ۹۸٫۹۸٪). بنابراین ادعای «کاهش کندتر در کل اجرا» با داده‌ها سازگار نیست و در متن اصلاح شده است.'),
('۵. شش مقاله معتبر ۲۰۲۵ و ۲۰۲۶','تکمیل نشده است. در این محیط دسترسی به نمایه‌های جست‌وجوی علمی و DOI برقرار نشد؛ هیچ مقاله یا DOI حدسی اضافه نشده است. برای تکمیل این بند باید شش رکورد واقعی از Crossref/ناشر/صفحه مقاله در دسترس باشد.'),
('۶. مقایسه کیفی با MBOx','مقایسه مفهومی بر اساس توصیف درج‌شده در بازخورد استاد اضافه شده است؛ اما عنوان، نویسندگان و DOI خود مقاله MBOx هنوز راستی‌آزمایی نشده‌اند.'),
('۷. تحلیل حساسیت','به‌صورت تکمیلی اجرا شد. پنج تابع، ۱۰ بذر؛ eta_max برابر ۰٫۱۰، ۰٫۲۰، ۰٫۳۰ و ضریب کاهش گام برابر ۰٫۹۰، ۰٫۹۵، ۰٫۹۹ آزمایش شدند. ضریب ۰٫۹۰ بهترین رتبه میانگین را در این شبکه محدود داشت.'),
('۸. ساختار مقاله','انجام شد: مقدمه، مرور ادبیات، روش پیشنهادی، طراحی آزمایش، نتایج و تحلیل، نتیجه‌گیری و پژوهش آتی.'),
('۹. جدول مقایسه نوآوری','انجام شد. تفاوت کار با MBO اصلی، نسخه اصلاح‌شده برای چیدمان، نسخه دوحالته زمان‌بندی و MBOx در جدول نوآوری آمده است؛ برای MBOx شناسه منبع هنوز لازم است.')]
for h,b in items:
 fa.add_heading(h,2); p(fa,b)
fa.add_heading('نکات مهم پیش از ارسال به استاد',1)
p(fa,'بند ۵ هنوز باز است و نباید وانمود شود شش منبع ۲۰۲۵–۲۰۲۶ راستی‌آزمایی شده‌اند. برای بند ۶ نیز باید مشخصات کامل مقاله MBOx و DOI اضافه شود. آزمایش‌های ابلیشن و حساسیت، پنج تابع و ۱۰ بذر دارند و باید در مقاله به‌عنوان تحلیل تکمیلی محدود معرفی شوند؛ این داده‌ها جایگزین آزمایش ۲۳ تابع و ۳۰ بذر اصلی نیستند.')
p(fa,'همچنین نتایج تنوع جمعیت با ادعای مورد انتظار استاد کاملاً هم‌جهت نیست: AH-MBO فقط در بخش ابتدایی اجرا تنوع بیشتری حفظ کرد و در پایان تنوع کمتری از Hybrid MBO-PSO داشت. متن عمداً این تفاوت را پنهان نمی‌کند.')
fa_path=ROOT/'manuscript'/'Revision_Response_FA.docx'; fa.save(fa_path)

# Recent literature audit
(ROOT/'manuscript'/'Recent_Literature_Verification_Status.md').write_text('''# Recent MBO literature verification status (2025–2026)\n\nThe requested six 2025–2026 references have **not** been inserted. During this revision, the available scholarly-search connector returned internal errors and direct bibliographic-index access was unavailable. No candidate title, author list, venue, or DOI could therefore be independently confirmed.\n\nThis is an intentional omission to avoid fabricated citations. The literature review should be completed only after obtaining source records from Crossref, the publisher landing page, DOI.org, or an institutional repository. Each record must be checked for: (1) exact title and author list, (2) publication year or online-first date, (3) venue, (4) DOI resolution, and (5) actual relation to MBO/MBOx, MPI/distributed MBO, or a new MBO application.\n\nThe MBOx comparison in the current draft uses only the characterization supplied in the supervisor feedback (simulated-annealing-based local search). Its exact bibliographic identity and DOI remain unverified.\n''',encoding='utf-8')

# copy scripts into source tree
shutil.copy2(ROOT.parent/'run_supplementary.py', ROOT/'src'/'reviewer_revision_experiments.py')
# Copy statistical builder to src

# CSV tables already exist; make sure summaries are full
# add a revision README
(ROOT/'manuscript'/'REVISION_README.md').write_text('''# Revision package\n\n- `MBO_Revision_Manuscript_EN.docx`: revised article structure and claims.\n- `Supplementary_Statistical_Tables.docx`: complete per-function summary and paired effect-size tables.\n- `Revision_Response_FA.docx`: Persian checklist against the nine supervisor requests.\n- `Recent_Literature_Verification_Status.md`: explicit status of unverified 2025–2026 references and MBOx citation.\n- `../results/reviewer_revision/`: raw and summarized supplementary ablation, diversity, sensitivity, confidence-interval, and effect-size data.\n\nThe full 23-function/30-seed experiment is the primary benchmark. Ablation and sensitivity experiments are exploratory (five functions, ten seeds). Do not merge these designs in statistical claims.\n''',encoding='utf-8')

# Create manuscript PDF with reportlab (core manuscript narrative and main tables)
pdf_path=ROOT/'manuscript'/'MBO_Revision_Manuscript_EN.pdf'
styles=getSampleStyleSheet()
styles.add(ParagraphStyle(name='Title2',parent=styles['Title'],fontName='Helvetica-Bold',fontSize=16,leading=19,textColor=colors.HexColor('#1F4E79'),alignment=TA_CENTER,spaceAfter=8))
styles.add(ParagraphStyle(name='H1x',parent=styles['Heading1'],fontSize=13,leading=15,textColor=colors.HexColor('#1F4E79'),spaceBefore=10,spaceAfter=5))
styles.add(ParagraphStyle(name='H2x',parent=styles['Heading2'],fontSize=10.5,leading=13,textColor=colors.HexColor('#2F5496'),spaceBefore=7,spaceAfter=3))
styles.add(ParagraphStyle(name='Bodyx',parent=styles['BodyText'],fontSize=8.6,leading=11.5,alignment=TA_JUSTIFY,spaceAfter=5))
styles.add(ParagraphStyle(name='Smallx',parent=styles['BodyText'],fontSize=6.3,leading=7.6,spaceAfter=1))
story=[Paragraph('An Adaptive Hybrid Extension of Migrating Birds Optimization for Continuous and Constrained Engineering Optimization',styles['Title2']),Paragraph('Revised research manuscript — evidence-aligned version',styles['Italic']),Spacer(1,6)]
# Reconstruct PDF from docx paragraphs and tables for faithful content
for child in man.element.body:
    tag=child.tag.split('}')[-1]
    if tag=='p':
        from docx.text.paragraph import Paragraph as DParagraph
        pp=DParagraph(child,man); txt=pp.text.strip()
        if not txt: continue
        if pp.style.name.startswith('Heading 1'): story.append(Paragraph(escape(txt),styles['H1x']))
        elif pp.style.name.startswith('Heading 2'): story.append(Paragraph(escape(txt),styles['H2x']))
        elif pp.alignment==WD_ALIGN_PARAGRAPH.CENTER: story.append(Paragraph(escape(txt),styles['Bodyx']))
        else: story.append(Paragraph(escape(txt).replace('\n','<br/>'),styles['Bodyx']))
    elif tag=='tbl':
        from docx.table import Table as DTable
        dt=DTable(child,man); data=[]
        for row in dt.rows:
            data.append([Paragraph(escape(c.text).replace('\n','<br/>'),styles['Smallx']) for c in row.cells])
        if data:
            widths=[(A4[0]-35*mm)/len(data[0])]*len(data[0])
            tb=Table(data,colWidths=widths,repeatRows=1,hAlign='CENTER')
            tb.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#1F4E79')),('TEXTCOLOR',(0,0),(-1,0),colors.white),('GRID',(0,0),(-1,-1),.25,colors.grey),('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),2),('RIGHTPADDING',(0,0),(-1,-1),2),('TOPPADDING',(0,0),(-1,-1),2),('BOTTOMPADDING',(0,0),(-1,-1),2)]))
            story.extend([Spacer(1,4),tb,Spacer(1,6)])
SimpleDocTemplate(str(pdf_path),pagesize=A4,rightMargin=17*mm,leftMargin=17*mm,topMargin=15*mm,bottomMargin=15*mm,title='AH-MBO Revised Manuscript').build(story)

# Supplementary tables PDF generated from the Word content
sup_pdf=ROOT/'manuscript'/'Supplementary_Statistical_Tables.pdf'
story2=[Paragraph('Supplementary Statistical Tables — AH-MBO Revision',styles['Title2'])]
for child in sup.element.body:
    tag=child.tag.split('}')[-1]
    if tag=='p':
        from docx.text.paragraph import Paragraph as DParagraph
        pp=DParagraph(child,sup); txt=pp.text.strip()
        if not txt: continue
        if pp.style.name.startswith('Heading'): story2.append(Paragraph(escape(txt),styles['H1x']))
        else: story2.append(Paragraph(escape(txt),styles['Bodyx']))
    elif tag=='tbl':
        from docx.table import Table as DTable
        dt=DTable(child,sup); data=[]
        for row in dt.rows:
            data.append([Paragraph(escape(c.text).replace('\n','<br/>'),styles['Smallx']) for c in row.cells])
        if data:
            n=len(data[0]); widths=[(A4[1]-30*mm)/n]*n
            tb=Table(data,colWidths=widths,repeatRows=1,hAlign='CENTER')
            tb.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#1F4E79')),('TEXTCOLOR',(0,0),(-1,0),colors.white),('GRID',(0,0),(-1,-1),.2,colors.grey),('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),1.5),('RIGHTPADDING',(0,0),(-1,-1),1.5),('TOPPADDING',(0,0),(-1,-1),1),('BOTTOMPADDING',(0,0),(-1,-1),1)]))
            story2.extend([Spacer(1,3),tb,Spacer(1,5)])
SimpleDocTemplate(str(sup_pdf),pagesize=(A4[1],A4[0]),rightMargin=10*mm,leftMargin=10*mm,topMargin=10*mm,bottomMargin=10*mm,title='AH-MBO Supplementary Tables').build(story2)

# Generate a zip of complete revised project; omit caches and git internals
zip_out=ROOT.parent/'MBO-Research-Reviewer-Revision.zip'
with zipfile.ZipFile(zip_out,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for path in ROOT.rglob('*'):
        if not path.is_file(): continue
        rel=path.relative_to(ROOT)
        if any(part in {'__pycache__','.pytest_cache','.git'} for part in rel.parts): continue
        z.write(path,Path('MBO-Research')/rel)
print('CREATED',man_path,pdf_path,sup_path,sup_pdf,fa_path,zip_out)
print('zip bytes',zip_out.stat().st_size,'project files',sum(1 for p in ROOT.rglob('*') if p.is_file()))
