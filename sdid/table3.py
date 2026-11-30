"""Table 3 (Section 6.3) from results.json.

Usage: python table3.py  ->  table3.tex, and table3.pdf (the table alone on a cropped page) when pdflatex
is on the PATH
"""
import json
import os
import shutil
import subprocess
import tempfile

GS = (0, 0.25, 0.5, 0.75, 1)
with open("results.json") as f:
    R = json.load(f)
ROWS = (("SDID", (("jackknife", "jackknife"), ("bootstrap", "bootstrap"))),
        ("Neyman Jackknife", (("nj_s0=1", "$s_0 = 1$"), ("nj_s0=2", "$s_0 = 2$"))))
cells = lambda k: " & ".join(f"{R[f'gamma={g:g}'][k]['ratio']:.2f} & {R[f'gamma={g:g}'][k]['coverage']:.3f}"
                             for g in GS)

tex = [r"\begin{tabular}{l*{%d}{c}}" % (2 * len(GS)), r"\toprule",
       " & " + " & ".join(r"\multicolumn{2}{c}{$\gamma = %g$}" % g for g in GS) + r" \\",
       "".join(r"\cmidrule(lr){%d-%d}" % (2 * i + 2, 2 * i + 3) for i in range(len(GS))),
       " & " + " & ".join("Ratio & Cov." for _ in GS) + r" \\", r"\midrule"]
for i, (group, rows) in enumerate(ROWS):
    tex.append((r"\addlinespace[3pt]" if i else "") + group + " &" * (2 * len(GS)) + r" \\")
    tex += [r"\quad " + label + " & " + cells(k) + r" \\" for k, label in rows]
sd = " & ".join(r"\multicolumn{2}{c}{%.3f}" % R[f"gamma={g:g}"]["var_tau_hat"] ** 0.5 for g in GS)
tex += [r"\addlinespace[3pt]", r"$\mathrm{sd}(\hat\tau)$ & " + sd + r" \\", r"\bottomrule", r"\end{tabular}", ""]
with open("table3.tex", "w") as f:
    f.write("\n".join(tex))

if shutil.which("pdflatex"):
    # the table alone on a page cropped to it with a 4pt border, without a timestamp
    page = ("\\pdfinfoomitdate=1 \\pdftrailerid{}\n\\documentclass{article}\n\\usepackage{booktabs}\n"
            "\\newsavebox\\tb\n\\begin{document}\n\\sbox\\tb{" + "\n".join(tex) + "}\n"
            "\\hoffset=-1in \\voffset=-1in\n"
            "\\pdfpagewidth=\\dimexpr\\wd\\tb+8pt\\relax \\pdfpageheight=\\dimexpr\\ht\\tb+\\dp\\tb+8pt\\relax\n"
            "\\shipout\\vbox{\\kern4pt\\hbox{\\kern4pt\\usebox\\tb\\kern4pt}\\kern4pt}\n\\end{document}\n")
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, "t.tex"), "w") as f:
            f.write(page)
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "t.tex"], cwd=tmp, check=True,
                       stdout=subprocess.DEVNULL)
        shutil.copy(os.path.join(tmp, "t.pdf"), "table3.pdf")
