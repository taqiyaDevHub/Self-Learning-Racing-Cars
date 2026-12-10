# -*- coding: utf-8 -*-

import pyglet
from pyglet.gl import *
from pyglet.window import key

from numpy import loadtxt, empty
from os import listdir
import json

from graphics import Graphics
from core import Simulation, index_loop
from neural_network import NeuralNetwork

from evolution import Evolution, Entity
from core import Track

from menu import SettingsMenu
from messages import *
from tiles import TileManager
from training_log import TrainingLogger  # NEW: per-generation score log + plot

# load .json file
def load_json(directory):
    try:
        with open(directory) as json_file:
            file = json.load(json_file)
        return file
    except:
        print("Failed to load: %s" % directory)
        return False

# save .json file
def save_json(directory,data):
    with open(directory, "w") as json_file:
        json.dump(data, json_file)

# save nn as a .json file
def save_neural_network(name, weights, settings, folder="saves"):
    # get name
    savefiles = listdir(folder)
    savename = name
    name_count = 0
    while savename + ".json" in savefiles:
        name_count += 1
        savename = "%s(%s)" % (name, name_count)
    savefile = {
        "settings": settings,
        "weights": [np_arr.tolist() for np_arr in weights]
    }
    with open(folder+"/"+savename+".json", "w") as json_file:
        json.dump(savefile, json_file)
    print("Saved ", savename)

"""
Window management.
"""

class App:
    def __init__(self, settings):
        ### NAME OF SAVE ###
        self.settings = settings

        ### INIT WINDOW ###
        self.window = pyglet.window.Window(fullscreen=False, resizable=True)
        self.window.set_caption("NEURAL NETWORK RACING by Tomas Brezina")
        if not self.window.fullscreen: self.window.set_size(settings["width"], settings["height"])
        self.window.set_minimum_size(400, 200)
        self.init_gl()

        ### LOAD ICON ###
        try:
            icon = pyglet.image.load("graphics/icon.ico")
            self.window.set_icon(icon)
        except:
            print("Error >>> Loading icon")

        ### MODULES ###
        self.entity = None

        self.simulation = Simulation()
        # NEW: elitism / crossover settings (optional keys in config.json, sensible defaults)
        self.evolution = Evolution(
            elite_count=self.settings.get("elite_count", 0),
            parents_count=self.settings.get("parents_count", 3),
            crossover_rate=self.settings.get("crossover_rate", 0.5),
            bias_mutation_scale=self.settings.get("bias_mutation_scale", 0.3)
        )
        self.evolution.mutation_rate = self.settings["mutation_rate"]

        ### TRAINING LOG (NEW) ###
        self.logger = TrainingLogger(folder=self.settings.get("log_folder", "logs"))
        self.track_id = 0  # increases every time the track is changed - marked in the plot
        self.last_avg_score = 0.0
        self.graphics = Graphics(self.window.width, self.window.height)

        ### TRACK MANAGER ###
        self.tile_manager = TileManager()
        self.tile_manager.load_tiles(root_dir="tiles")

        ### LABELS ###
        self.graphics.hud.labels["name"].text = ""

        ### USER GUI ###
        self.camera_free = False
        self.camera_selected_car = None

        ### NEW: human driving + human parent selection ###
        self.keys = key.KeyStateHandler()          # which keys are held down right now
        # (it is pushed AFTER the window.event(...) bindings below - pushed before them, our on_key_press
        #  replaced its on_key_press, so keys[...] was never True and the human car could not be driven)
        self.manual_selection = False              # False = automatic top-N parents, True = user picks the parents
        self.waiting_for_choice = False            # generation is over, waiting for the user to pick parents

        ### VARIABLES ###
        self.debugging_mode = False  # show track, cps, etc.
        self.label_show_mode = False
        self.training_mode = False

        self.pause = False  # pause the simulation
        self.timer = 0  # number of ticks
        self.timer_limit = self.settings["timeout_seconds"] // self.settings["render_timestep"]  # max ticks

        ### CONSTANTS ###
        self.CAR_SELECTION_RADIUS = 100  # max dist between car and click

        ### NEW: start menu (1. choose your car -> 2. popup: manual driving / self-driving AI) ###
        self.menu_state = None           # None = game is running, "car" = choosing a car, "mode" = driving-mode popup
        self.menu_index = 0              # highlighted car in the menu
        self.selected_car_name = None    # name of the car the user chose (key of racers_info in graphics.py)
        self.menu_widgets = None         # sprites + labels of the menu (created in open_car_menu)

        ### BIND EVENTS ###
        self.window.event(self.on_key_press)
        self.window.event(self.on_close)
        self.window.event(self.on_resize)
        self.window.event(self.on_draw)
        self.window.event(self.on_mouse_drag)
        self.window.event(self.on_mouse_scroll)
        self.window.event(self.on_mouse_press)
        self.window.push_handlers(self.keys)

    def init_gl(self):
        glViewport(0, 0, self.window.width, self.window.height)
        glEnable(pyglet.gl.GL_BLEND)
        glBlendFunc(pyglet.gl.GL_SRC_ALPHA, pyglet.gl.GL_ONE_MINUS_SRC_ALPHA)
        glLineWidth(5)
        glEnable(GL_PROGRAM_POINT_SIZE_EXT)

    def on_mouse_press(self, x, y, button, modifiers):
        # NEW: clicks belong to the start menu while it is open
        if self.menu_state:
            self.menu_mouse_press(x, y)
            return
        if not self.camera_free:
            car, dist = self.simulation.get_closest_car_to(
                *self.graphics.camera.translate_onscreen_point(x, y)
            )
            if dist < self.CAR_SELECTION_RADIUS:
                self.camera_selected_car = car

    # when key is released
    def on_key_press(self,symbol, modifiers):
        # NEW: keys belong to the start menu while it is open
        if self.menu_state:
            self.menu_key_press(symbol)
            return
        # NEW: while a human drives, the arrow keys are the steering wheel (not the camera)
        if symbol in (key.LEFT, key.RIGHT, key.UP, key.DOWN) and self.human_is_driving():
            return
        # NEW: [M] drive the selected car yourself / give it back to the neural network
        if symbol == key.M:
            self.toggle_manual_drive()
            return
        # NEW: [K] who picks the parents - the computer (top 3) or you
        if symbol == key.K:
            self.toggle_selection_mode()
            return
        # NEW: [Space] mark / unmark the selected car as a parent
        if symbol == key.SPACE:
            self.toggle_chosen_parent()
            return
        # NEW: [Enter] finish this generation now and breed the next one
        if symbol in (key.RETURN, key.ENTER):
            if self.manual_selection:
                self.end_generation(force=True)
            return
        # save the nn
        if symbol == key.S:
            self.window.set_fullscreen(False)
            if self.evolution.best_result.nn:
                directory = "saves"
                filename = ask_save_nn_as()
                if filename:
                    filename = filename.split("/")[-1]  # filename and ext
                    self.entity.save_file(save_name=filename, folder=directory)
                    show_message(f"Succesfully saved {filename} to /{directory}")
            else:
                show_error("No neural network to save yet.")
                print(f"Cannot save.")
        # TODO: load file
        if symbol == key.T:
            self.change_track(
                track=self.tile_manager.generate_track(shape=(5, 3))
            )

        elif symbol == key.DELETE:
            self.end_simulation()
        # fullscreen on/off
        elif symbol == key.F:
            #self.window.maximize()
            self.window.set_fullscreen(not self.window.fullscreen)
            if not self.window.fullscreen: self.window.set_size(self.settings["width"], self.settings["height"])
        # pause on/off
        elif symbol == key.P:
            self.pause = not self.pause
        # show on/off
        elif symbol == key.D:
            self.debugging_mode = not self.debugging_mode
        elif symbol == key.L:
            self.label_show_mode = not self.label_show_mode
        elif symbol == key.N:
            if self.manual_selection or self.human_is_driving():
                self.set_status("[N] is not available while you drive or pick parents")
            else:
                self.training_mode = not self.training_mode
        # NEW: save learning-curve plot
        elif symbol == key.G:
            self.save_plot()
        # control camera
        elif symbol == key.C:
            self.camera_free = not self.camera_free
        elif symbol == key.LEFT:
            self.camera_switch_cars(-1)
        elif symbol == key.RIGHT:
            self.camera_switch_cars(1)
        elif symbol == key.UP:
            self.camera_selected_car = self.simulation.get_leader()
        elif symbol == key.DOWN:
            self.camera_selected_car = self.simulation.get_leader()
        elif symbol == key.NUM_ADD:
            self.graphics.camera.set_target_zoom_center(1.4)
        elif symbol == key.NUM_SUBTRACT:
            self.graphics.camera.set_target_zoom_center(0.6)

    def on_mouse_drag(self, x, y, dx, dy, buttons, modif):
        if self.camera_free:
            # left
            if (buttons == 1):
                self.graphics.camera.drag(-dx, -dy)

    def on_mouse_scroll(self, x, y, scroll_x, scroll_y):
        if scroll_y > 0:
            self.graphics.camera.set_target_zoom(x, y, 1.4)
        else:
            self.graphics.camera.set_target_zoom(x, y, 0.6)

    # switch cars
    def camera_switch_cars(self, step):
        if self.camera_selected_car:
            new_ind = self.simulation.cars.index(self.camera_selected_car)
            # NEW: bounded loop (it used to hang when every car had crashed);
            # while waiting for the user's choice crashed cars can be browsed too
            for _ in range(len(self.simulation.cars)):
                new_ind -= step
                self.camera_selected_car = self.simulation.cars[index_loop(new_ind, len(self.simulation.cars))]
                if self.camera_selected_car.active or self.waiting_for_choice: break

    # when closed (unnecessary)
    def on_close(self):
        pyglet.clock.unschedule(self.update)
        self.save_plot(announce=False)  # NEW: always leave a plot of the run behind

    # when resized
    def on_resize(self, width, height):
        self.graphics.on_resize(width, height)

    # every frame
    def on_draw(self):


        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()

        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()
        glPushMatrix()
        self.graphics.clear()

        # NEW: start menu (car selection + driving-mode popup) instead of the game
        if self.menu_state:
            glPopMatrix()
            self.draw_menu()
            return

        if self.training_mode:
            glPopMatrix()
            self.graphics.draw_hud()
            return

        self.graphics.set_camera_view()

        self.simulation.track.bg.blit(0, 0)



        # NEW: ring under chosen parents (gold) and under the car you drive (green)
        for car in self.simulation.cars:
            if car.chosen or car.manual:
                color = (80, 220, 90) if car.manual else (255, 200, 0)
                ring = pyglet.shapes.Circle(car.xpos, car.ypos, 34, color=color)
                ring.opacity = 170
                ring.draw()

        #draw cars
        self.graphics.car_batch.draw()

        # CAR LABELS - F1
        if self.label_show_mode:
            count = 1
            for car in self.simulation.get_cars_sorted():
                car.label.labels["order"].text = str(count)
                count += 1
            self.graphics.draw_car_labels(self.simulation.cars)


        # draw hidden details
        if self.debugging_mode:
            self.graphics.draw_grid()
            # draw edge of the track
            for vl in self.simulation.track.vertex_lists:
                self.graphics.draw_vertex_list(vl)
            self.graphics.draw_cps(self.simulation.track.cps_arr)

            # selected car
            self.camera_selected_car.update_info()
            self.graphics.highligh_car(self.camera_selected_car)


            self.graphics.draw_car_info(self.camera_selected_car)
            self.graphics.draw_car_sensors(self.camera_selected_car)
            # draw checked lines
            lines_arr = self.simulation.get_car_cp_lines(self.camera_selected_car)
            for i in lines_arr:
                for j in i:
                    self.graphics.draw_line(j, (0.5, 1, 1, 1))


        glPopMatrix()


        self.graphics.draw_hud()

    # NEW: write the learning-curve PNG of the current run
    def save_plot(self, announce=True):
        try:
            path = self.logger.save_plot()
        except ImportError:
            path = None
            print("Cannot plot: matplotlib is not installed (pip install matplotlib).")
        except Exception as e:
            path = None
            print("Cannot plot:", e)
        if path:
            print("Saved plot", path)
            if announce:
                self.graphics.hud.labels["plot"].text = "[G] Plot saved"
        elif announce:
            self.graphics.hud.labels["plot"].text = "[G] No data yet"

    # create new generation from best nns
    def new_generation(self, log=True):
        self.graphics.clear_batch()
        # NEW: remember if the user drives their own car (slot 0), the cars are re-created below
        user_drives = bool(self.simulation.cars and self.simulation.cars[0].manual)

        results = self.simulation.get_nns_results()   # NEW: cars driven by a human are not included
        if not results:                               # (only a human car was alive - nothing to rank)
            results = self.simulation.get_nns_results(include_manual=True)
        best_result = self.evolution.find_best_result(results)

        # NEW: parents chosen by the user (only used in manual-selection mode)
        chosen_nns = [c.nn for c in self.simulation.cars if c.chosen and not c.manual]
        self.waiting_for_choice = False

        # NEW: log how this generation did (skipped when it was cut short by a track change)
        scores = [r.score for r in results]
        self.last_avg_score = sum(scores) / len(scores)
        if log:
            self.logger.log(scores, best_result.score, self.track_id)

        if self.manual_selection and chosen_nns:
            new_nns = self.evolution.get_new_generation_from_chosen(chosen_nns, self.settings["population"])
            self.set_status("Next generation bred from your %d chosen parent(s)" % len(chosen_nns))
        else:
            new_nns = self.evolution.get_new_generation_from_results(results, self.settings["population"])
            if self.manual_selection:
                self.set_status("No parent chosen - the top %d cars were used" % self.evolution.parents_count)
        self.simulation.generate_cars_from_nns(
            nns=new_nns,
            parameters=self.entity.get_car_parameters(),
            images=self.get_car_images(),   # NEW: slot 0 = the car the user selected
            batch=self.graphics.car_batch,
            labels_batch=self.graphics.car_labels_batch
        )
        self.entity.set_nn_from_result(best_result)
        self.entity.increment_gen_count()

        self.update_labels(self.entity)
        self.camera_selected_car = self.simulation.cars[0]
        if user_drives:
            self.set_user_car_manual()   # NEW: the user keeps driving their car in the next generation
        self.graphics.update_sprites(self.simulation.cars)
        self.refresh_mode_labels()

    # NEW ---------------------------------------------------------------------------------
    # human driving + human parent selection
    def human_is_driving(self):
        return bool(self.camera_selected_car and self.camera_selected_car.manual)

    def set_status(self, text):
        self.graphics.hud.labels["status"].text = text

    def refresh_mode_labels(self):
        labels = self.graphics.hud.labels
        if self.manual_selection:
            n = sum(1 for c in self.simulation.cars if c.chosen)
            labels["selmode"].text = "[K] Parents: YOU (%d chosen)" % n
        else:
            labels["selmode"].text = "[K] Parents: AUTO (top %d)" % self.evolution.parents_count
        if self.human_is_driving():
            labels["drive"].text = "[M] DRIVING: Up = gas, Left/Right = steer (M = give back)"
        else:
            labels["drive"].text = "[M] Drive selected car"

    # [M]
    def toggle_manual_drive(self):
        car = self.camera_selected_car
        if not car or not car.active:
            self.set_status("Select a running car first (click it or use Left/Right)")
            return
        car.manual = not car.manual
        if car.manual:
            car.chosen = False
            car.manual_input = (0.0, 0.0)
            self.training_mode = False
            self.camera_free = False
            self.set_status("You are driving: Up = gas, Left / Right = steer")
        else:
            self.set_status("The neural network drives this car again")
        self.refresh_mode_labels()

    # [K]
    def toggle_selection_mode(self):
        self.manual_selection = not self.manual_selection
        if self.manual_selection:
            self.training_mode = False
            self.set_status("YOU pick the parents: select a car, [Space] to mark, [Enter] to breed")
        else:
            for c in self.simulation.cars:
                c.chosen = False
            self.set_status("Parents are chosen automatically again")
            if self.waiting_for_choice:
                self.end_generation(force=True)
        self.refresh_mode_labels()

    # [Space]
    def toggle_chosen_parent(self):
        if not self.manual_selection:
            self.set_status("Press [K] first to pick the parents yourself")
            return
        car = self.camera_selected_car
        if not car or car.manual:
            return
        car.chosen = not car.chosen
        self.refresh_mode_labels()

    # NEW ---------------------------------------------------------------------------------
    # start menu: 1) choose one of the cars  2) popup: Manual Driving / Self-Driving AI

    # cars of one generation: slot 0 = the car the user selected, the other slots use the remaining cars
    def get_car_images(self):
        images = self.graphics.car_images
        chosen = [ci for ci in images if ci[0] == self.selected_car_name]
        if not chosen:
            return images
        others = [ci for ci in images if ci[0] != self.selected_car_name]
        return chosen + [others[i % len(others)] for i in range(self.settings["population"] - 1)]

    # the selected car (slot 0) is driven with the keyboard - same code as the [M] key
    def set_user_car_manual(self):
        car = self.simulation.cars[0]
        car.manual = True
        car.chosen = False
        car.manual_input = (0.0, 0.0)
        self.training_mode = False
        self.camera_free = False

    def open_car_menu(self):
        font = "Comfortaa"
        def label(text, size, bold=False, color=(255, 255, 255, 255)):
            return pyglet.text.Label(text, font_name=font, bold=bold, font_size=size, color=color,
                                     anchor_x="center", anchor_y="center")
        self.menu_state = "car"
        self.menu_index = 0
        self.menu_widgets = {
            "sprites": [pyglet.sprite.Sprite(image) for name, image in self.graphics.car_images],
            "names": [label(name.capitalize(), 13) for name, image in self.graphics.car_images],
            "title": label("SELECT YOUR CAR", 26, True),
            "hint": label("Click a car  (or Left / Right / Up / Down and Enter)", 13, False, (255, 255, 255, 180)),
            "popup_title": label("How do you want to play?", 20, True),
            "popup_car": label("", 14, False, (255, 215, 0, 255)),
            "btn_manual": label("[1]  Manual Driving", 15, True),
            "btn_ai": label("[2]  Self-Driving AI", 15, True),
        }

    # screen rectangles (x, y, w, h) of the car cells
    def menu_car_cells(self):
        w, h = self.window.width, self.window.height
        n, cols = len(self.graphics.car_images), 5
        rows = (n + cols - 1) // cols
        cell_w = w / cols
        cell_h = min((h - 160) / rows, 280)
        cells = []
        for i in range(n):
            r, c = divmod(i, cols)
            cells.append((c * cell_w + 6, h - 110 - (r + 1) * cell_h + 6, cell_w - 12, cell_h - 12))
        return cells

    # screen rectangles (x, y, w, h) of the popup panel and its two buttons
    def menu_popup_rects(self):
        w, h = self.window.width, self.window.height
        pw, ph = 560, 250
        px, py = (w - pw) / 2, (h - ph) / 2
        btn_manual = (px + 30, py + 35, 235, 80)
        btn_ai = (px + pw - 30 - 235, py + 35, 235, 80)
        return (px, py, pw, ph), btn_manual, btn_ai

    @staticmethod
    def _inside(x, y, rect):
        return rect[0] <= x <= rect[0] + rect[2] and rect[1] <= y <= rect[1] + rect[3]

    def menu_mouse_press(self, x, y):
        if self.menu_state == "car":
            for i, cell in enumerate(self.menu_car_cells()):
                if self._inside(x, y, cell):
                    self.menu_index = i
                    self.menu_choose_car()
                    return
        elif self.menu_state == "mode":
            _, btn_manual, btn_ai = self.menu_popup_rects()
            if self._inside(x, y, btn_manual):
                self.menu_start_game(manual=True)
            elif self._inside(x, y, btn_ai):
                self.menu_start_game(manual=False)

    def menu_key_press(self, symbol):
        n = len(self.graphics.car_images)
        if self.menu_state == "car":
            if symbol == key.LEFT: self.menu_index = (self.menu_index - 1) % n
            elif symbol == key.RIGHT: self.menu_index = (self.menu_index + 1) % n
            elif symbol == key.UP: self.menu_index = (self.menu_index - 5) % n
            elif symbol == key.DOWN: self.menu_index = (self.menu_index + 5) % n
            elif symbol in (key.RETURN, key.ENTER): self.menu_choose_car()
        elif self.menu_state == "mode":
            if symbol in (key._1, key.NUM_1): self.menu_start_game(manual=True)
            elif symbol in (key._2, key.NUM_2): self.menu_start_game(manual=False)

    # a car was selected -> show the driving-mode popup
    def menu_choose_car(self):
        self.selected_car_name = self.graphics.car_images[self.menu_index][0]
        self.menu_widgets["popup_car"].text = "Selected car: " + self.selected_car_name.capitalize()
        self.menu_state = "mode"

    # a driving mode was selected -> the race starts
    def menu_start_game(self, manual):
        self.menu_state = None
        self.menu_widgets = None
        # the cars already exist (first generation) - give slot 0 the selected look, the others the remaining cars
        for car, (name, image) in zip(self.simulation.cars, self.get_car_images()):
            car.sprite.image = image
        self.camera_selected_car = self.simulation.cars[0]
        if manual:
            self.set_user_car_manual()
            self.set_status("You are driving: Up = gas, Left / Right = steer")
        else:
            self.set_status("Self-driving AI: all cars drive on their own")
        self.graphics.update_sprites(self.simulation.cars)
        self.refresh_mode_labels()

    def draw_menu(self):
        w, h = self.window.width, self.window.height
        wd = self.menu_widgets
        glLoadIdentity()
        glPushMatrix()
        glOrtho(0, w, 0, h, 1, -1)

        # car selection
        wd["title"].x, wd["title"].y = w / 2, h - 45
        wd["title"].draw()
        wd["hint"].x, wd["hint"].y = w / 2, h - 80
        wd["hint"].draw()
        for i, (x, y, cw, ch) in enumerate(self.menu_car_cells()):
            picked = (i == self.menu_index)
            pyglet.shapes.Rectangle(x, y, cw, ch, color=(255, 200, 0) if picked else (60, 70, 90)).draw()
            pyglet.shapes.Rectangle(x + 3, y + 3, cw - 6, ch - 6, color=(30, 34, 46)).draw()
            sprite = wd["sprites"][i]
            sprite.update(x=x + cw / 2, y=y + ch / 2 + 12, scale=(ch * 0.62) / sprite.image.height)
            sprite.draw()
            wd["names"][i].x, wd["names"][i].y = x + cw / 2, y + 14
            wd["names"][i].draw()

        # driving-mode popup
        if self.menu_state == "mode":
            dim = pyglet.shapes.Rectangle(0, 0, w, h, color=(0, 0, 0))
            dim.opacity = 170
            dim.draw()
            (px, py, pw, ph), btn_manual, btn_ai = self.menu_popup_rects()
            pyglet.shapes.Rectangle(px - 3, py - 3, pw + 6, ph + 6, color=(255, 200, 0)).draw()
            pyglet.shapes.Rectangle(px, py, pw, ph, color=(30, 34, 46)).draw()
            wd["popup_title"].x, wd["popup_title"].y = px + pw / 2, py + ph - 45
            wd["popup_title"].draw()
            wd["popup_car"].x, wd["popup_car"].y = px + pw / 2, py + ph - 80
            wd["popup_car"].draw()
            for rect, color, text in ((btn_manual, (0, 153, 51), "btn_manual"), (btn_ai, (51, 102, 204), "btn_ai")):
                pyglet.shapes.Rectangle(*rect, color=color).draw()
                wd[text].x, wd[text].y = rect[0] + rect[2] / 2, rect[1] + rect[3] / 2
                wd[text].draw()

        glPopMatrix()

    # a generation is over (all crashed / time up / [Enter])
    def end_generation(self, force=False):
        self.timer = 0
        has_choice = any(c.chosen for c in self.simulation.cars)
        if self.manual_selection and not has_choice and not force:
            # nobody chosen yet: stop and let the user look at the cars and pick
            self.waiting_for_choice = True
            self.set_status("Generation over: click / Left-Right to browse, [Space] mark parents, [Enter] breed")
            return
        self.new_generation()

    # every frame
    def update(self,dt):
        if self.menu_state:   # NEW: the race does not start before the user has chosen car and mode
            return
        if not self.pause:
            # NEW: keyboard -> human-driven cars
            for car in self.simulation.cars:
                if car.manual:
                    gas = 1.0 if self.keys[key.UP] else 0.0
                    steer = (1.0 if self.keys[key.LEFT] else 0.0) - (1.0 if self.keys[key.RIGHT] else 0.0)
                    car.manual_input = (gas, steer)

            # NEW: while waiting for the user's choice the cars stand still
            if not self.waiting_for_choice:
                # car behaviour
                active = self.simulation.behave(dt)
                if not active:
                    self.end_generation()
                self.simulation.update(dt)

            # CAMERA
            if not self.camera_free:
                if self.camera_selected_car:
                    if not self.camera_selected_car.active and not self.waiting_for_choice:
                        self.camera_selected_car = self.simulation.get_leader()
                    self.graphics.camera.set_target(self.camera_selected_car.xpos, self.camera_selected_car.ypos)

            self.graphics.camera.update_movement()
            self.graphics.camera.update_zoom()

            # update sprites position and rotation
            self.graphics.update_sprites(self.simulation.cars)
            if not self.waiting_for_choice:
                self.update_timelimit()

    # each tick
    def update_timelimit(self):
        self.timer += 1
        if self.timer >= self.timer_limit:
            self.end_generation()
        seconds = int(self.timer * self.settings["render_timestep"])
        self.graphics.hud.labels["time"].text = "Time: " + str(seconds) + " / " + str(self.settings["timeout_seconds"])

    # update labels from self entity
    def update_labels(self, entity: Entity):
        self.graphics.hud.labels["name"].text = self.entity.name[:10]  # first 10 characters to fit screen
        self.graphics.hud.labels["gen"].text = "Generation: " + str(int(self.entity.gen_count))
        self.graphics.hud.labels["max"].text = "Best score: " + str(self.entity.max_score)
        self.graphics.hud.labels["avg"].text = "Avg: " + str(round(self.last_avg_score, 1))

    def change_track(self, track):
        self.timer = 0
        self.track_id += 1
        self.simulation.track = track
        self.new_generation(log=False)  # the interrupted generation is not logged

    # start of simulation
    def start_simulation(self, entity: Entity, track: Track=None):

        # entity
        self.entity = entity
        self.entity.increment_gen_count()

        # set track or generate random
        self.simulation.track = track if track is not None else self.tile_manager.generate_track(shape=(5, 3))

        # set labels
        self.update_labels(self.entity)

        self.simulation.generate_cars_from_nns(
            nns=self.evolution.get_new_generation(
                [self.entity.get_nn()],
                self.settings["population"]
            ),
            parameters=self.entity.get_car_parameters(),
            images=self.graphics.car_images,
            batch=self.graphics.car_batch,
            labels_batch=self.graphics.car_labels_batch
        )

        self.camera_selected_car = self.simulation.get_leader()
        self.graphics.update_sprites(self.simulation.cars)

        self.on_resize(self.window.width, self.window.height)

        self.open_car_menu()   # NEW: choose car + driving mode first

        pyglet.clock.schedule_interval(self.update, self.settings["render_timestep"])
        pyglet.app.run()

    def end_simulation(self):
        pyglet.clock.unschedule(self.update)
        self.simulation = False

    # end
    def exit(self):
        pyglet.app.exit()
