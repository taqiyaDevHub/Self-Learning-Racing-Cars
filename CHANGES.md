# Changes compared to the original project

Original project: **NeuralNetworkRacing** by Tomáš Březina, licensed CC BY-NC 4.0
(see `LICENSE`). This is a modified version. All changes are listed here.

## 1. Non-linear hidden layers + biases (`neural_network.py`)

* **Before:** `output = sigmoid(x · W1 · W2 · W3)`. There was no activation between layers, so
  the three weight matrices collapse into one matrix - the 6-4-3-2 network was effectively a single
  linear layer + sigmoid. There were no biases.
* **Now:** hidden layers compute `a = activation(a_prev · W + b)` and the output layer
  `y = sigmoid(a_last · W + b)`.
  * Hidden activation is selectable in `default_nn_config.json`: `"tanh"` (default), `"relu"`, `"linear"`.
  * Every layer has a bias vector. Mutation changes weights by up to ±`mutation_rate/2` and biases by
    `bias_mutation_scale` times that (default 0.3).
* `get_deep_copy()` is now a real copy (it used to share the weight arrays).
* Sigmoid is clipped so it cannot overflow.
* **Old saves still work:** a save file without `biases` / `activation` is loaded in `"linear"` mode with zero
  biases, so the old `saves/*.json` drive exactly as before. New saves store `biases` and `activation`.

## 2. Crossover and (optional) elitism (`evolution.py`, `neural_network.py`)

New generation = `elite_count` unchanged copies of the best cars + children. A child is made by
picking two parents from the best `parents_count` cars (better rank = more likely), **crossover** with
probability `crossover_rate` (each neuron - its incoming weights and bias - comes whole from parent A or B),
then **mutation**. All settings are in `config.json`:

| key | default | meaning |
|---|---|---|
| `elite_count` | 0 | best N cars copied unchanged (0 = elitism off) |
| `parents_count` | 3 | size of the parent pool (best N cars) |
| `crossover_rate` | 0.5 | probability that a child is a cross of two parents |
| `bias_mutation_scale` | 0.3 | bias mutation step relative to weight mutation step |

### Why elitism is OFF by default (measured, not assumed)
Headless runs of the real game (same track per seed, population 40, mutation 0.6).
Metric: generations until the best car passes 30 checkpoints (cap 60, `>60` = not reached, `-` = not run):

| variant | seed 1 | seed 2 | seed 3 | seed 4 |
|---|---|---|---|---|
| original project | 6 | 7 | 14 | 8 |
| **new default** (tanh+bias, elite 0, crossover 0.5, 3 parents) | 18 | 10 | 17 | 27 |
| tanh+bias, original-style selection (no crossover) | 9 | 17 | 12 | 41 |
| elite 1, no crossover | 9 | 51 | >60 | - |
| elite 1, crossover 0.3 | 8 | 39 | >60 | - |
| elite 2, crossover 0.7, 5 parents | 26 | 43 | 30 | >60 |

Reading: elitism consistently stalled early learning (cars sat on a plateau for dozens of generations).
The default non-linear network learns somewhat slower at the start than the original linear one
(it has more to tune) but learns reliably. Caveats: only 3-4 seeds, one track per seed, and only the
*early* phase was measured - elitism may still help later or with other settings. This is a good
experiment to repeat and discuss in your report (`elite_count` is one number in `config.json`).

## 3. Score logging and plot (`training_log.py`, `plot_scores.py`, `app.py`, `graphics.py`)

* Every finished generation appends one row to `logs/run_<time>.csv`:
  `generation, best_score, avg_score, min_score, all_time_best, track_id`
  (score = checkpoints passed). The file is written immediately, so a crash loses nothing.
* **[G]** in the game saves the learning-curve PNG next to the CSV; closing the window saves it too.
  Or run `python plot_scores.py` (newest log) / `python plot_scores.py logs/run_X.csv [--show]`.
* Pressing **[T]** (new track) is marked as a dotted vertical line; the interrupted generation is not logged.
* HUD shows the generation's average score ("Avg") and the new `[G] Plot score` hint.
* `example_logs/` holds a real example (default settings, 25 generations, run headless).

## 4. Human control (teacher feedback): drive a car yourself + pick the parents yourself

Two optional modes. With both off, the program behaves exactly as before (cars drive themselves,
the top cars become parents).

**A. Drive any car yourself** (`app.py`, `core.py`)
* Select a car (click it, or **Left / Right**), press **[M]**: that car is now yours. A green ring marks it.
  **Up** = gas, **Left / Right** = steer (the arrow keys stop switching the camera while you drive).
  Press **[M]** again to give the car back to the neural network.
* Your car uses the same sensors, crash rule and checkpoints as the AI cars, so you can race against them.
* A human-driven car is **not** used for evolution: its network did not drive, so its score is ignored
  (`Simulation.get_nns_results()` skips manual cars). Training mode **[N]** is switched off while you drive.

**B. Choose which cars go to the next generation** (`app.py`, `evolution.py`)
* **[K]** switches the parent selection between *AUTO (top 3)* and *YOU*.
* In *YOU* mode: select a car, press **[Space]** to mark / unmark it (gold ring). Mark as many as you like.
* **[Enter]** ends the generation now. The marked cars go ahead **unchanged**, and the rest of the population
  are their children (crossover or clone, then mutation) - `Evolution.get_new_generation_from_chosen()`.
* If a generation ends by itself (everyone crashed / time up) and nothing is marked, the cars **stop and wait**:
  browse them (also crashed ones) with Left / Right or the mouse, mark parents with **[Space]**, then **[Enter]**.
  If you press **[Enter]** with nothing marked, the usual top-3 rule is used.
* Also fixed: Left / Right used to hang forever when every car had crashed.

| key | action |
|---|---|
| **M** | drive the selected car yourself / give it back to the AI |
| **Up, Left, Right** | gas and steering (only while you drive) |
| **K** | parent selection: AUTO (top 3) <-> YOU |
| **Space** | mark / unmark the selected car as a parent (YOU mode) |
| **Enter** | end this generation and breed the next one from the marked cars |

## Other
* `requirements.txt`: added `matplotlib`.
* The bundled `venv/` folder of the original zip was left out - create your own: `pip install -r requirements.txt`.
