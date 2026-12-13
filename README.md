# Self-Learning Racing Cars 🏎️

A neural network learns to drive a racing car around a randomly generated track using an **evolutionary algorithm**.
Built as an ANN & Deep Learning course project in Python with **pyglet** (graphics) and **numpy** (neural network).

![Track generation](tiles/track-generation.gif)

## Credits and license

This project is a **modified version** of [NeuralNetworkRacing](https://github.com/TomasBrezina/NeuralNetworkRacing) by **Tomáš Březina**, licensed under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). It is shared here for **non-commercial, educational use only**.
Every change compared to the original is listed in [CHANGES.md](CHANGES.md).

Modified by:
- Fiza Zahid
- Syeda Taqiya Noman
- Jawerya Shafi
- Mehwish Nawaz
- Muskan Maheshwari Rai

## Features

Original project:
- 2D racing simulation with distance sensors, checkpoints and random track generation from tiles
- Small neural network (6-4-3-2) trained by selecting and mutating the best cars each generation

Added in this version:
- Non-linear hidden layers (`tanh` / `relu` / `linear`) and bias vectors
- Crossover between parents and optional elitism
- Per-generation score logging (CSV) and a learning-curve plot
- Drive a car yourself with the keyboard and race against the AI
- Choose the parents of the next generation yourself
- Start menu to pick a car and a mode (manual driving or self-driving AI)

## How it works

**Neural network.** Each car has 5 distance sensors plus its speed, so the network has 6 inputs.
The 2 outputs are acceleration and steering. The default shape is `[6, 4, 3, 2]`.

**Evolution.** Every car's score is the number of checkpoints it passes. When a generation ends,
the best cars become parents. Children are made by crossover of two parents (optional) and then
mutated. Over the generations the cars drive further.

**Example run** (default settings, 25 generations): the best car went from 4 checkpoints in generation 1
to 91 in generation 25.

![Learning curve](example_logs/example_run_default_settings.png)

## Getting started

### Requirements
- Python 3.8 or newer (tested with Python 3.12)
- `tkinter` (included with the Windows and macOS installers; on Ubuntu/Debian run `sudo apt install python3-tk`)

### Installation

```bash
git clone https://github.com/taqiyaDevHub/Self-Learning-Racing-Cars.git
cd Self-Learning-Racing-Cars

# create and activate a virtual environment (recommended)
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
```

### Run

Run it from inside the project folder (the program reads `config.json`, `saves/` and `tiles/` by relative path):

```bash
python __main__.py
```

1. A popup asks **"Load saved NN?"**. Choose *Yes* to load a ready-made car from `saves/` (for example `x1.json`), or *No* to start with a random network.
2. In the start menu pick a car, then choose **[1] Manual Driving** or **[2] Self-Driving AI**.
3. Watch the generations improve. Press **G** to save the learning-curve plot.

To plot a finished run later:

```bash
python plot_scores.py                      # newest log in logs/
python plot_scores.py logs/run_XXXX.csv    # a specific run
python plot_scores.py logs/run_XXXX.csv --show
```

## Controls

| Key | Action |
|---|---|
| Left / Right | switch the selected car (camera) |
| Up / Down | jump to the leading car |
| **M** | drive the selected car yourself / give it back to the AI |
| Up, Left, Right | gas and steering (only while you drive) |
| **K** | parent selection: AUTO (top 3) or YOU |
| **Space** | mark / unmark the selected car as a parent (YOU mode) |
| **Enter** | end the generation and breed the next one from the marked cars |
| **T** | generate a new track |
| **S** | save the current neural network to `saves/` |
| **G** | save the learning-curve plot |
| **P** | pause |
| **N** | training mode (no drawing, faster) |
| **D** | debug mode |
| **L** | car labels on / off |
| **C** | free camera (drag with the mouse) |
| **+ / -** (numpad) | zoom in / out |
| **F** | fullscreen |
| **Delete** | end the simulation |

## Configuration

**`config.json`** - simulation and evolution settings:

```json
{
    "width": 1280,
    "height": 720,
    "friction": 0.1,
    "render_timestep": 0.025,
    "timeout_seconds": 30,
    "population": 40,
    "mutation_rate": 0.6,
    "elite_count": 0,
    "parents_count": 3,
    "crossover_rate": 0.5,
    "bias_mutation_scale": 0.3,
    "log_folder": "logs"
}
```

| Key | Meaning |
|---|---|
| `width`, `height` | window size in pixels |
| `render_timestep` | seconds between frames (0.025 = 40 FPS) |
| `timeout_seconds` | maximum time of one generation |
| `population` | number of cars |
| `mutation_rate` | how strongly weights are mutated after each generation |
| `elite_count` | best N cars copied unchanged (0 = elitism off) |
| `parents_count` | size of the parent pool (best N cars) |
| `crossover_rate` | probability that a child is a crossover of two parents |
| `bias_mutation_scale` | bias mutation step relative to the weight mutation step |
| `log_folder` | where training logs are written |

**`default_nn_config.json`** - settings for a new car:

```json
{
    "name": "test",
    "acceleration": 1,
    "friction": 0.95,
    "max_speed": 30,
    "rotation_speed": 4,
    "shape": [6, 4, 3, 2],
    "activation": "tanh",
    "max_score": 0,
    "gen_count": 0
}
```

`shape` is the number of neurons per layer. Do not change the first (6) and last (2) values; the hidden layers are free to change.
`activation` can be `tanh`, `relu` or `linear`.

## Project structure

```
__main__.py        entry point
app.py             window, start menu, keyboard/mouse input, generation flow
core.py            simulation: cars, sensors, checkpoints, tracks
neural_network.py  neural network, mutation and crossover
evolution.py       selection of parents and creation of the next generation
graphics.py        drawing, HUD and camera
tiles.py           random track generation from the tiles in tiles/
training_log.py    per-generation CSV log and learning-curve plot
plot_scores.py     plot a log from the command line
messages.py        small Tk dialogs (load / save / messages)
config.json        simulation settings
default_nn_config.json   settings for new cars
saves/             saved neural networks (.json)
logs/              training logs of your own runs (created automatically)
example_logs/      one example training run (CSV + plot)
tiles/, graphics/  track tiles, fonts, car images
```

## Troubleshooting

- **`ModuleNotFoundError: pyglet`** - activate the virtual environment and run `pip install -r requirements.txt`.
- **Files not found at start** - make sure the terminal is inside the project folder before running `python __main__.py`.
- **`No module named tkinter`** (Linux) - `sudo apt install python3-tk`.

## License

Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0). See [LICENSE](LICENSE).
Original work by Tomáš Březina; modifications are listed in [CHANGES.md](CHANGES.md).
