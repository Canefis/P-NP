# P-NP: 3-SAT в зацепленных вихревых нитях

* `VORTEX_MODEL.md` — модель кодирования 3-SAT в зацепление (спиральность = форма Изинга с целыми `Lk`).
* `RESULTS.md` — журнал и результаты экспериментов (честные границы выводов).
* `experiments/vortex_sat.py` — `verify | relax | link | dynamics | plot | fit | all`; результаты в `experiments/results/`.
* `VORTEX_RECONNECTION.md`, `experiments/reconnection_solver.py`, `Proofs/VortexReconnection.lean` — три модели кластерного перезамыкания, их сравнение и Lean-леммы (`ΔQ`, условия выхода из 1-оптимума).
* `experiments/rg_reconnection.py`, `Proofs/VortexRG.lean` — иерархическое (RG) перезамыкание и инвариантность `ΔQ` при огрублении (`RESULTS.md` §9).
* `experiments/chain_reconnection.py`, `Proofs/VortexChain.lean` — цепочечное перезамыкание (M1_Chain, M1_Wolff), граничный вид `ΔQ` и телескопирование (`RESULTS.md` §10, итог серии — §11).
* `experiments/neural_chain.py` — GNN-штурман для цепочек (датасет, обучение, M1_NeuralChain, `RESULTS.md` §12).
* `experiments/fractal_vortex.py`, `Proofs/VortexFractal.lean` — фрактальное (рекурсивное) разбиение графа зацеплений, `M1_Fractal`, бенчмарк до `N = 100` (генератор SAT на CDCL, `python-sat`) и рекурсивное разложение `ΔQ` (`RESULTS.md` §13).
* `experiments/euler_vortex.py`, `Proofs/VortexEuler.lean` — уравнения Эйлера идеальной жидкости: сеть триплетов Валлефа по клаузам (`Euler_Triad`), поток Брокетта (`Euler_DoubleBracket`), проверка законов сохранения `E`, `H`, бенчмарк до `N = 100`; Lean: сохранение энергии, спиральности, объёма, `xᵀLx`, инварианты Брокетта (`RESULTS.md` §14).
* `experiments/hybrid_vortex_solver.py`, `Proofs/VortexPipeline.lean` — итоговый гибрид (спектральный/`polw`-старт + M1 + цепи + GNN), бенчмарк `N = 20…100`, формальная спецификация конвейера: корректность, `≤ 10 m` шагов (`RESULTS.md` §15).
* `experiments/tensor_vortex.py`, `Proofs/VortexTensor.lean` — тензорные сети: статсумма `Z = Σ exp(−βQ)` как произведение клауз-факторов, MPS со усечённым SVD (`χ = 8…64`), энтропия запутанности, точное исключение переменных (ширина дерева), декодирование выборкой + `M1 + chain_LN`; Lean: исключение переменной коммутирует, сохраняет сумму, факторизация на дизъюнктных подсетях (`RESULTS.md` §16).
* `experiments/ctc_vortex.py`, `Proofs/VortexCTC.lean` — самосогласованная телепортация (CTC, Дойч — Новиков): оператор парадокса `T` с неподвижными точками = решения, дискретный поиск (прыжки ∝ нарушению + память о циклах), непрерывный Дойч — Пикар с ускорением Андерсона; Lean: `fixed_point_iff_sat`, `paradox_cycle_of_unsat` (`RESULTS.md` §17).
* `experiments/evolve_walk.py`, `Proofs/VortexWalk.lean` — эволюционный отбор правил сфокусированного поиска (`walk`): инкрементальный движок по счётчикам клауз, турнир `Walk_Tabu` / `Walk_Chain` / `Walk_GNN_Hybrid`, бенчмарк `N = 30…200`, сравнение с WalkSAT (рестарты `W*`, Luby); Lean: `unsat_count_eq_energy_gap` (`Q + 4m = 8u`), инкрементальное обновление `walkStep`, `walk_hybrid_sound` (`RESULTS.md` §18).
* `Proofs/VortexComplexity.lean` — Lean 4 + Mathlib: группа кос, инварианты, теорема кодирования, оценка длины спуска (без `sorry`).

Запуск: `pip install numpy scipy matplotlib`, `python3 experiments/vortex_sat.py all`;
Lean: `lake exe cache get && lake build` (или `lake env lean Proofs/VortexComplexity.lean`).
