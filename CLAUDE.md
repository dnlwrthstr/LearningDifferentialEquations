# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this project is

A personal learning project on differential equations, the fifth in a series of repositories alongside `../LearningLinearAlgebra`, `../LearningCalculus`, `../LearningProbability` and `../LearningNeuralNetworks`. The deliverables are educational Jupyter notebooks. There is no application code, build system, or test suite.

The math lives here; the neural-network applications (gradient flow, momentum as a heavy ball, ResNets and neural ODEs, diffusion models) live in `../LearningNeuralNetworks/04_dynamics/` and link back to these notebooks.

## Structure

- `notebooks/`: eight numbered notebooks (see the table in `README.md`), numpy and sympy only, written in order. 01–06 are complete; 07–08 are planned (create them complete, never as outlines).
- `notebooks/img/`: the concept sheets embedded in the notebooks.
- `scripts/`: generators for the concept sheets, `make_NN_concept_images.py` per notebook, sharing `viz_style.py` (copied from LearningNeuralNetworks). Each recomputes the sheet's numbers and asserts them against the values the notebook prints, copied into the script as constants; rerun it after changing those numbers: `/opt/anaconda3/bin/python scripts/make_01_concept_images.py`.
- `GUIDELINES.md`: the authoritative spec for how every notebook must be written. Read it before creating or editing a notebook.

## Creating notebooks

Follow GUIDELINES.md. The essentials:

- Standard section order: Introduction → Theory (markdown + LaTeX) → Worked Examples → Python Examples → Visualizations → Exercises (basic/intermediate/advanced) → Solutions → Conclusion.
- Explain each topic in layers: intuition first, then formal definition, worked examples, visuals, code, exercises.
- Write every solver by hand in numpy; use sympy (and optionally a guarded scipy import) only to check. scipy is in Anaconda but not in the PyCharm venv, so any scipy use must be optional (notebook 03, section 4.7 shows the pattern).
- Title cells end with "This is notebook N of 8 in the **Differential Equations** series."
- The Introduction has a **Prerequisites** list linking specific notebooks in the sibling repositories (relative links like `../../LearningCalculus/hypersklill/04_integrals/`).
- The Conclusion ends with a **Next** paragraph hinting at the following notebook's topic; notebook 08 points to `../LearningNeuralNetworks/04_dynamics/`.
- Write prose that stays true from run to run: exact numbers only where printed deterministically (closed forms, fixed seeds).
- Currency dollar signs: never write a literal `$` in prose (PyCharm pairs it with the next math `$`); write amounts as code spans.
- Before finishing: verify the notebook JSON is valid, all cells render, and code runs.

## Environment

Python 3 with Jupyter. Run notebooks with `jupyter notebook`.

Two Python environments touch the notebooks: Anaconda (numpy 1.x, `/opt/anaconda3/bin/python`) executes them during authoring, and the user's PyCharm virtualenv (numpy 2.x) runs them interactively. Write numpy code that works in both: keep the `np.trapezoid` shim (`if not hasattr(np, "trapezoid"): np.trapezoid = np.trapz`) in the imports cell, and avoid APIs removed in numpy 2.0 (`np.trapz`, `np.in1d`, `np.row_stack`).

To check a notebook's prose against real outputs without touching the working copy's outputs, execute it into a scratch directory:

```bash
/opt/anaconda3/bin/jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=1800 --output-dir <scratch-dir> notebooks/<notebook>.ipynb
```

## Git

Notebook outputs are stripped on commit via an nbstripout git filter (`.gitattributes` + local git config). In a fresh clone the filter must be re-registered once with `nbstripout --install --attributes .gitattributes`. Never commit notebooks with outputs; local working copies may keep them.
