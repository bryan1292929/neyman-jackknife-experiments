# Neyman Jackknife: code for the numerical experiments

This repository reproduces the numerical experiments (Section 6 and Section S4) of

> Bryan Park and Stefan Wager. *Neyman Jackknife: Design-Based Variance Estimation for Causal Inference
> under Interference.* arXiv:2604.24017, 2026.

| Folder | Paper | Simulation | Outputs |
|---|---|---|---|
| `switchback/` | Section 6.1, S4.1 | `switchback.py` (20 s) | `table1.py` → Table 1, `figure2.py` → Figure 2 |
| `spatial/` | Section 6.2, S4.2 | `spatial.py` (10 min) | `table2.py` → Table 2, `figure3.py` → Figure 3 |
| `sdid/` | Section 6.3, S4.3 | `sdid.py` (75 min with 4 worker processes, set by `WORKERS`) | `table3.py` → Table 3, `figure4.py` → Figure 4 |

Each simulation writes `results.json` in its folder. The table scripts read it, and the figure scripts
need only the simulation module. Figure 1 is drawn in LaTeX and has no code. The docstring at the top of
each simulation states its design, estimator and variance estimators. Variable names follow the paper.
Run times are for an Apple M2 laptop.

## Setup

Python 3.12 and

```bash
pip install -r requirements.txt
```

`table3.py` also writes `table3.pdf` when `pdflatex` is available.

## Reproducing the tables and figures

From the stored results (a few seconds):

```bash
./reproduce.sh
```

Rerunning the simulations first (about an hour and a half):

```bash
./reproduce.sh --full
```

A single script runs from inside its folder, for example `cd spatial && python spatial.py`.
`python sdid.py 0.5 1` reruns only those values of γ. All randomness is seeded. With the package versions
in `requirements.txt`, the simulations reproduce the stored results exactly on the same platform; other
platforms or BLAS libraries may change the last digits.

## Citation

```bibtex
@article{park2026neyman,
  title   = {Neyman Jackknife: Design-Based Variance Estimation for Causal Inference under Interference},
  author  = {Park, Bryan and Wager, Stefan},
  journal = {arXiv preprint arXiv:2604.24017},
  year    = {2026}
}
```

## License

MIT (see `LICENSE`).
