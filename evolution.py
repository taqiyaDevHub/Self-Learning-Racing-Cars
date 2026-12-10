# MODIFIED VERSION (see CHANGES.md): activation + biases in save files, elitism + crossover.
import numpy as np
from neural_network import NeuralNetwork, DEFAULT_ACTIVATION
from core import index_loop
from os import listdir
import json
from objects import Result


class Entity:
    """
    Neural network entity with name, settings, neural network, ...
    Savable and loadable.
    """

    def __init__(self):
        # parameters
        self.name = ""
        self.acceleration = 0
        self.max_speed = 0
        self.rotation_speed = 0
        self.friction = 0

        self.shape = []
        self.activation = DEFAULT_ACTIVATION  # hidden layer activation function

        # info
        self.gen_count = 0
        self.max_score = 0

        # result with nn to save
        self.nn = None

    # Add 1 to gen count
    def increment_gen_count(self):
        self.gen_count += 1

    # Get nn from Result object
    def get_nn(self):
        return self.nn

    # Get nn with random weights with this shape
    def get_random_nn(self):
        nn = NeuralNetwork(self.shape, self.activation)
        nn.set_random_weights()
        return nn

    # set new result and max score
    def set_nn_from_result(self, result: Result):
        self.nn = result.nn
        self.max_score = result.score

    def get_car_parameters(self):
        return {
            "acceleration": self.acceleration,
            "max_speed": self.max_speed,
            "rotation_speed": self.rotation_speed,
            "friction": self.friction
        }

    def get_save_parameters(self):
        return {
            "name" : self.name,
            "acceleration": self.acceleration,
            "max_speed": self.max_speed,
            "rotation_speed": self.rotation_speed,
            "shape": self.shape,
            "activation": self.activation,
            "max_score": self.max_score,
            "gen_count": self.gen_count,
            "friction": self.friction
        }

    def set_parameters_from_dict(self, par: dict):
        # get from dict, if not in set default
        self.name = par.get("name", self.name)

        self.acceleration = par.get("acceleration", self.acceleration)
        self.max_speed = par.get("max_speed", self.max_speed)
        self.rotation_speed = par.get("rotation_speed", self.rotation_speed)
        self.shape = par.get("shape", self.shape)
        self.activation = par.get("activation", self.activation)
        self.friction = par.get("friction", self.friction)

        self.gen_count = par.get("gen_count", self.gen_count)
        self.max_score = par.get("max_score", self.max_score)

    def save_file(self, save_name="", folder="saves"):
        # if dir already contains that name
        """
        files = listdir(folder)
        name_count = 0
        while save_name + ".json" in files:
            name_count += 1
            save_name = "%s(%s)" % (self.name, name_count)"""
        if not save_name.endswith(".json"):
            save_name += ".json"
        save_file = {
            "settings": self.get_save_parameters(),
            "weights": [np_arr.tolist() for np_arr in self.nn.weights],
            "biases": [np_arr.tolist() for np_arr in self.nn.biases]
        }
        with open(folder + "/" + save_name, "w") as json_file:
            json.dump(save_file, json_file)
        print("Saved ", save_name)

    def load_file(self, path):
        #try:
        with open(path) as json_file:
            file_raw = json.load(json_file)

        file_parameters = file_raw["settings"]
        file_weights = file_raw["weights"]
        # Old saves (original project) have no biases and were trained with LINEAR hidden
        # layers, so they are loaded in "linear" mode to keep driving exactly as before.
        file_biases = file_raw.get("biases", None)
        file_parameters.setdefault("activation", "linear")

        self.nn = NeuralNetwork(file_parameters["shape"], file_parameters["activation"])
        self.nn.set_weights(file_weights, file_biases)
        self.set_parameters_from_dict(file_parameters)

        print(f"Loaded {path}")
        """except:
            print(f"Failed to load: {path}")
            return False"""

"""
Class containing info about NNs and its parameters & generates new generations.

Each new generation is made of
  1. ELITES     - the best `elite_count` networks, copied unchanged (the best result can never get lost).
                  Default 0 = off: in our tests elitism slowed down the first generations (see CHANGES.md).
  2. CHILDREN   - everything else: two parents are picked from the best `parents_count` cars
                  (better rank = more likely), crossed with probability `crossover_rate`
                  (otherwise one parent is cloned), and then the child is mutated.
"""
class Evolution:
    def __init__(self, elite_count=0, parents_count=3, crossover_rate=0.5, bias_mutation_scale=0.3):
        self.best_result = Result(None, -1, 0)
        self.mutation_rate = 0
        self.elite_count = elite_count
        self.parents_count = parents_count
        self.crossover_rate = crossover_rate
        self.bias_mutation_scale = bias_mutation_scale

    def load_generation(self, nn: NeuralNetwork, nn_stg: dict, population: int):
        return self.get_new_generation([nn], population)

    # first generation (from a random or loaded network): one unchanged copy + mutated copies
    def get_new_generation(self, nns: [NeuralNetwork], population: int):
        gen = [nns[0].get_deep_copy()]
        gen += [nns[index_loop(i, len(nns))].reproduce(self.mutation_rate, self.bias_mutation_scale) for i in range(1, population)]
        return gen

    def _pick_parents(self, parents: [NeuralNetwork]):
        # parents are sorted best -> worst; rank weights k, k-1, ..., 1
        k = len(parents)
        if k == 1:
            return parents[0], parents[0]
        weights = np.arange(k, 0, -1, dtype=float)
        i, j = np.random.choice(k, size=2, replace=False, p=weights / weights.sum())
        return parents[i], parents[j]

    def get_new_generation_from_results(self, results: [Result], population: int, to_add_count=None):
        # order by score - if equal then by dist_to_next_cp
        sorted_results = sorted(results, reverse=True)
        k = to_add_count if to_add_count is not None else self.parents_count
        parents = [r.nn for r in sorted_results[:max(1, k)]]

        # 1. elitism: best networks survive unchanged
        n_elite = min(self.elite_count, len(sorted_results), population)
        new_gen = [sorted_results[i].nn.get_deep_copy() for i in range(n_elite)]

        # 2. children: selection -> crossover -> mutation
        while len(new_gen) < population:
            a, b = self._pick_parents(parents)
            if a is not b and np.random.rand() < self.crossover_rate:
                child = NeuralNetwork.crossover(a, b).reproduce(self.mutation_rate, self.bias_mutation_scale)
            else:
                child = a.reproduce(self.mutation_rate, self.bias_mutation_scale)
            new_gen.append(child)
        return new_gen

    # NEW: the USER picked the parents (instead of "top N by score").
    # The chosen cars go ahead unchanged, the rest of the population are their children
    # (two chosen parents with the same probability -> crossover or clone -> mutation).
    def get_new_generation_from_chosen(self, chosen_nns: [NeuralNetwork], population: int):
        new_gen = [nn.get_deep_copy() for nn in chosen_nns[:population]]
        while len(new_gen) < population:
            if len(chosen_nns) == 1:
                a = b = chosen_nns[0]
            else:
                i, j = np.random.choice(len(chosen_nns), size=2, replace=False)
                a, b = chosen_nns[i], chosen_nns[j]
            if a is not b and np.random.rand() < self.crossover_rate:
                child = NeuralNetwork.crossover(a, b).reproduce(self.mutation_rate, self.bias_mutation_scale)
            else:
                child = a.reproduce(self.mutation_rate, self.bias_mutation_scale)
            new_gen.append(child)
        return new_gen

    def find_best_result(self, results: [Result]):
        # best cp_score - if equal than better dist_to_next_cp
        current_best_result = max(results)
        self.best_result = current_best_result if current_best_result > self.best_result else self.best_result
        return self.best_result

        """nn, score, dist_to_next_cp = max(results, key=lambda x: (x[1], -x[2]))
        if (score > self.max_score) or (score == self.max_score and dist_to_next_cp < 1) :
            self.max_score = score
            self.best_nn = dist_to_next_cp"""

class CustomEvolution(Evolution):
    pass

