---
name: quantitative-analysis
description: Perform reproducible statistical checks, effect-size calculations, meta-analytic pooling, unit conversions, and matplotlib visual plots inside the isolated python_repl sandbox.
---

# Quantitative Analysis & Plotting

Activate this skill when the user asks for calculations, statistical comparisons, effect sizes (Cohen's d, odds ratios, confidence intervals), sensitivity checks, or charts/plots derived from paper numbers.

## Workflow
1. Extract exact baseline, treatment, sample size ($N$), mean, SD/SE, and p-values from papers using `read_paper`.
2. Use `python_repl` (isolated sandbox) to compute every derived statistic reproducibly — never perform non-trivial arithmetic mentally.
3. When a visual comparison or forest plot helps the user understand the findings, save a clean, labeled PNG chart (e.g. `plt.savefig("chart.png", dpi=150, bbox_inches="tight")`) so it can be returned directly in the answer visuals.
4. Report exact inputs, formulas/assumptions, computed outputs, and statistical caveats clearly.
