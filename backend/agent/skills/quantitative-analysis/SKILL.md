---
name: quantitative-analysis
description: Run reproducible statistical checks, effect-size calculations, meta-analytic pooling, unit conversions, and labeled charts in python_repl.
---

# Quantitative Analysis & Plotting

Activate this skill when the user asks for calculations, statistical comparisons, effect sizes (Cohen's d, odds ratios, confidence intervals), sensitivity checks, unit conversions, or charts/plots derived from paper numbers.

## Workflow
1. **Verify exact source numbers**: Extract exact baseline, treatment, sample size ($N$), mean, SD/SE, confidence intervals, and p-values from papers via `read_paper` before calculating.
2. **Compute reproducibly in `python_repl`**: Run every non-trivial calculation in the isolated `python_repl` sandbox—never do multi-step arithmetic mentally. Keep code focused on research math/plotting (no shell `!` commands or OS/env probing; keep saved files <= 50 MB).
3. **Create clear, readable charts when helpful**: Save clean, self-explanatory PNG plots (`plt.savefig("chart.png", dpi=150, bbox_inches="tight")`) with a descriptive title, labeled axes with units, sample sizes or legends, and legible fonts so they can be attached directly as answer visuals.
4. **Translate numbers into plain English**:
   - State exact inputs, formulas/assumptions, and computed outputs.
   - Immediately explain **what the result means practically in everyday English** (e.g., whether an effect size is small, moderate, or large, what a confidence interval says about uncertainty, and any statistical caveats like small $N$ or heterogeneity).
