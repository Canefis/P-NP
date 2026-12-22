# P-NP: 3-SAT в зацепленных вихревых нитях

* `VORTEX_MODEL.md` — модель кодирования 3-SAT в зацепление (спиральность = форма Изинга с целыми `Lk`).
* `RESULTS.md` — журнал и результаты экспериментов (честные границы выводов).
* `experiments/vortex_sat.py` — `verify | relax | link | dynamics | plot | fit | all`; результаты в `experiments/results/`.
* `Proofs/VortexComplexity.lean` — Lean 4 + Mathlib: группа кос, инварианты, теорема кодирования, оценка длины спуска (без `sorry`).

Запуск: `pip install numpy scipy matplotlib`, `python3 experiments/vortex_sat.py all`;
Lean: `lake exe cache get && lake build` (или `lake env lean Proofs/VortexComplexity.lean`).
