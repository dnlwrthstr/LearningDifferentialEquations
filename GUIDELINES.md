# GUIDELINES.md

The specification every notebook in this repository follows. Read it before creating or editing a notebook.

The repository teaches differential equations in one folder, `notebooks/`: eight numbered notebooks, from a single rate of change to stochastic differential equations and the heat equation, built in numpy (with sympy for symbolic checks).

It is the fifth repository of a series. It builds on `../LearningLinearAlgebra`, `../LearningCalculus` and `../LearningProbability`, and its results are applied in `../LearningNeuralNetworks/04_dynamics/`.

---

## Golden Rule

Every notebook should help the learner **understand**, **see** and **apply** the concept — and nothing in it should be hidden. Every solver is written by hand in numpy before any library routine is used, and a library routine (`sympy.dsolve`, `scipy.integrate.solve_ivp` where available) only ever appears as a check.

---

## Teaching Style

### Tone

- Clear, structured, precise.
- Beginner-friendly but not simplistic.
- Practical: every idea is computed, plotted or checked, not only stated.

### Explain concepts in layers

For each topic:

1. Intuition
2. Formal definition
3. Worked examples, by hand
4. Python implementation
5. Visual explanation
6. Exercises with solutions
7. Summary

### Build on what came before

Refer to earlier material explicitly and specifically: "notebook 03's Euler solver", "the phase portraits of notebook 05, section 2.4". A reader should always be able to follow a reference to the exact place.

---

## Notebook Structure

Every notebook has these sections, in this order, with these numbered headings.

### Title cell

`# Title`, a paragraph describing what the notebook builds and why, and the closing sentence "This is notebook N of 8 in the **Differential Equations** series."

### 1. Introduction

- **Why this matters** — why the topic matters, where it shows up in science and in AI (with a pointer to the `04_dynamics/` notebook of LearningNeuralNetworks that applies it, once that exists).
- **What you will be able to do** — concrete skills.
- **Prerequisites** — a list of links: the earlier notebooks of this series, and the specific notebooks in the sibling repositories the topic relies on, as relative links (`../../LearningCalculus/hypersklill/04_integrals/`). Link a specific folder or notebook, never a whole course.

### 2. Theory

Markdown with LaTeX, in numbered subsections (2.1, 2.2, …).

### 3. Worked Examples

Small numerical examples computed step by step, by hand, with every number shown. Section 4 reproduces them in code where possible.

### 4. Python Examples

Numbered subsections (4.1, 4.2, …), each a short markdown cell saying what the code does and why, followed by the code. Imports and setup come first.

### 5. Visualizations

Numbered subsections, each with a markdown cell that says what the plot shows and what to look for.

### The whole story on one page

A cell before the exercises that embeds the notebook's concept sheet, `<folder>/img/NN_*.png` (see *Concept sheets* below):

```markdown
### The whole story on one page

Everything above in a single sheet: …

<img src="img/NN_name.png" alt="Concept sheet for this notebook" width="900">
```

### 6. Exercises

Six exercises in three levels, two each:

- **Basic** — direct application.
- **Intermediate** — multi-step reasoning.
- **Advanced** — interpretation, proof, or building something new.

### 7. Solutions

A full solution for every exercise: an explanation in markdown — the reasoning and what the result shows — followed by the code that confirms it. Never a heading followed only by code.

### 8. Conclusion

- **Recap** — the key results as a short bullet list.
- **Next** — a closing paragraph hinting at the following notebook's topic. The last notebook of a series points to the next series.

---

## Libraries

```python
import numpy as np
import pandas as pd            # tables of results, when useful
import matplotlib.pyplot as plt
import sympy as sp             # symbolic solutions and checks
```

Solvers (Euler, RK4, Euler–Maruyama, finite differences) are written by hand in numpy. `sympy.dsolve` may confirm a hand-derived closed form. No scipy is required; if a notebook uses `scipy.integrate.solve_ivp` as a reference solver, guard the import so the notebook still runs without it.

---

## Checking the Mathematics

A notebook does not only state a result; it checks it.

- **Closed forms**: every solution derived by hand is substituted back into the equation (symbolically with sympy, or numerically with finite differences) and compared with a numerical solver.
- **Solvers**: every hand-written solver is checked against a known exact solution, and its order of accuracy is measured (halve the step, watch the error drop by the predicted factor).
- **Stability claims**: a predicted stability limit (a largest stable step size, a sign of an eigenvalue) is checked by running the solver on both sides of it.
- **Stochastic results**: a predicted mean, variance or stationary distribution is compared against many seeded sample paths, with the sampling error stated.
- **Worked examples**: the numbers in section 3 are reproduced by code in section 4 where possible.

---

## Markdown Rules

- Use headings generously, numbered as above.
- Use bullet lists for clarity; keep paragraphs short.
- Use LaTeX for formulas: inline `$ax^2+bx+c$`, display

```markdown
$$
x = \frac{-b \pm \sqrt{b^2-4ac}}{2a}
$$
```

- Use code spans for code, shapes and file names: `nn.Linear`, `(N, C, H, W)`, `data/`.

**Currency dollar signs**: never write a literal `$` (or `\$`, or `&#36;`) in markdown prose — PyCharm's renderer pairs it with the next math `$` and swallows the text between as LaTeX. Write amounts as code spans (`` `$1` ``, `` `$22,000` ``), and keep the `$` symbol out of LaTeX formulas entirely (write `= 5`, not `= \$5`; the surrounding prose carries the currency).

---

## Prose That Matches the Outputs

Every number and every claim in the prose must agree with what the code prints and plots.

- After changing code, re-execute and reread every sentence that describes its output.
- Quote exact numbers only where the notebook prints them deterministically (closed forms, fixed seeds); describe simulated quantities with their sampling error or as ranges.
- Check the direction of every comparison against the plot.
- When a solution claims to confirm something, make sure the code actually exercises it (a stability check that only runs below the limit confirms nothing).

---

## Code Rules

- Every code cell should run independently where practical, given the imports cell and the data cell.
- Prefer readable variable names; use comments sparingly but clearly.
- Avoid unnecessary abstraction and dense one-liners.
- Seed every random generator (`np.random.default_rng(42)`) so results are reproducible.

Good:

```python
x = np.linspace(-5, 5, 400)
y = x**2
```

Avoid:

```python
a=np.linspace(-5,5,400);b=a**2
```

### numpy 1.x and 2.x

The notebooks are executed under numpy 1.x (Anaconda) and run interactively under numpy 2.x (the PyCharm virtualenv). Write code that works in both:

- keep the shim in the imports cell:

  ```python
  # numpy < 2 fallback: np.trapezoid was called np.trapz
  if not hasattr(np, "trapezoid"):
      np.trapezoid = np.trapz
  ```

- avoid APIs removed in numpy 2.0: `np.trapz`, `np.in1d`, `np.row_stack`.

---

## Visualization Rules

Use matplotlib.

- A readable figure size
- A title and axis labels
- A grid where it helps reading values
- A legend whenever there is more than one series
- If an axis does not start at zero, say so in the title or the text, and make sure every bar is still visible

Template:

```python
plt.figure(figsize=(8, 5))
plt.plot(x, y, label="f(x)")
plt.title("Function Plot")
plt.xlabel("x")
plt.ylabel("y")
plt.grid(True, alpha=0.3)
plt.legend()
plt.show()
```

---

## Concept Sheets

Every notebook embeds a one-page concept sheet, `notebooks/img/NN_*.png`, generated by a script in `scripts/` that recomputes every number on the sheet from the notebook's equations and seeds and checks it against the values the notebook prints. Committed notebooks carry no outputs, so those values are copied into the script as constants and asserts. After changing a number or a phrase that a sheet shows, update those values in the script and rerun it.

---

## Quality Checklist

Before finishing:

- The notebook JSON is valid (`nbformat.validate`).
- The notebook executes end to end without errors.
- All cells render; math formatting is correct; there are no literal `$` amounts in prose.
- Every number and claim in the prose matches the outputs (see *Prose That Matches the Outputs*).
- Every closed form, solver and stability claim is checked as described in *Checking the Mathematics*.
- Every internal reference ("section 4.3", "Exercise 5", "notebook 07, section 2.4") points to the right place.
- Every link resolves.
- The title sentence, the Prerequisites list and the Next paragraph follow the conventions above.
- Every solution has explanatory prose.
- The concept sheet is up to date.
- Outputs are not committed (an nbstripout filter strips them; see `README.md`).
