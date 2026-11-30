"""Table 2 (Section 6.2) from results.json.

Usage: python table2.py  ->  table2.tex
"""
import json

CS = (-1, -0.5, 0, 0.5, 1)
with open("results.json") as f:
    R = json.load(f)
ROWS = (("Variance bounds", (("young", "Young's inequality"), ("psd_bound", "Optimized PSD bound"),
                             ("spectral", "Spectral norm"), ("cauchy_schwarz", "Cauchy--Schwarz"))),
        ("Dependency graph HAC", (("hac", "Without PSD correction"), ("hac_psd", "With PSD correction"))),
        ("Neyman Jackknife", (("nj", "Without covariates"), ("nj_cov", "With covariates"))))
cells = lambda k: " & ".join(f"{R[f'c={c:g}'][k]['ratio']:.2f} & {R[f'c={c:g}'][k]['coverage']:.3f}" for c in CS)

tex = [r"\begin{tabular}{l*{%d}{c}}" % (2 * len(CS)), r"\toprule",
       " & " + " & ".join(r"\multicolumn{2}{c}{$c = %g$}" % c for c in CS) + r" \\",
       "".join(r"\cmidrule(lr){%d-%d}" % (2 * i + 2, 2 * i + 3) for i in range(len(CS))),
       " & " + " & ".join("Ratio & Cov." for _ in CS) + r" \\", r"\midrule"]
for i, (group, rows) in enumerate(ROWS):
    tex.append((r"\addlinespace[3pt]" if i else "") + r"\multicolumn{%d}{l}{%s} \\" % (2 * len(CS) + 1, group))
    tex += [r"\quad " + label + " & " + cells(k) + r" \\" for k, label in rows]
sd = " & ".join(r"\multicolumn{2}{c}{%.3f}" % R[f"c={c:g}"]["var_tau_hat"] ** 0.5 for c in CS)
tex += [r"\addlinespace[3pt]", r"$\mathrm{sd}(\hat\tau)$ & " + sd + r" \\", r"\bottomrule", r"\end{tabular}", ""]
with open("table2.tex", "w") as f:
    f.write("\n".join(tex))
