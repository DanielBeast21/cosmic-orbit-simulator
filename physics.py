"""Physics engine:  CelestialBody class definition and orbit calculations"""

import math
import pygame
import numpy as np

# Gravitational Constant
G = 6.6743e-11

# 4 hour jump per frame
BASE_TIMESTEP = 3600 * 4

# Ship fuel stuff
SHIP_DRY_MASS = 700.0   # kg
SHIP_FUEL_MASS_FULL = 300.0
SHIP_ENGINE_FORCE = 50.0    # N
SHIP_FULL_TANK_BURN_SECONDS = 20 * 3600 * 100
SHIP_FUEL_FLOW_RATE = SHIP_FUEL_MASS_FULL / SHIP_FULL_TANK_BURN_SECONDS # kg/s at full throttle

class CelestialBody:
    """
    John 1:1-3
    In the beginning was the Word, and the Word
    was with God and the Word was God.  He was
    with God in the beginning.  Through Him all
    things were made; without Him nothing was
    made that has been made.
    """

    def __init__(self, name, mass, x, y, vx, vy, radius_pixels, physical_radius):
            self.name = name
            self.mass = mass
            self.x = x
            self.y = y
            self.vx = vx
            self.vy = vy
            self.radius_pixels = radius_pixels
            self.physical_radius = physical_radius
    
            self.ax_last = 0.0
            self.ay_last = 0.0
    
            # for trail drawing
            self.history = []
    
            self.fuel = 100.0

    def log_history_frame(self):
        """saves current coordinates for trail"""
        self.history.append((self.x, self.y))
        if len(self.history) > 150:
            self.history.pop(0)

    @property
    def color(self):
        colors = {
            "Sun": (255, 140, 0), "Mercury": (169, 169, 169), "Venus": (238, 232, 170),
            "Earth": (30, 144, 255), "Mars": (220, 20, 60), "Sat. A": (255, 0, 255)
        }
        return colors.get(self.name, (255, 255, 255))

    @property
    def color_dim(self):
        dims = {
            "Sun": (100, 50, 0), "Mercury": (80, 80, 80), "Venus": (100, 100, 70),
            "Earth": (10, 50, 100), "Mars": (100, 10, 30), "Sat. A": (100, 0, 100)
        }
        return dims.get(self.name, (50, 50, 50))


def calculate_predicted_orbit(actual_universe, sim_speed, projection_steps=200):
    """
    Shows projcted path of the satellite as adjustments are made
    """
    ship_idx = next((i for i, body in enumerate(actual_universe) if body.name == "Sat. A"), None)
    if ship_idx is None:
        return []

    # 1. extract numpy arrays once
    pos = np.array([[b.x, b.y] for b in actual_universe])
    vel = np.array([[b.vx, b.vy] for b in actual_universe])
    masses = np.array([[b.mass] for b in actual_universe])

    predicted_points = []
    acc = calculate_accelerations(pos, masses)
    predict_timestep = BASE_TIMESTEP * sim_speed * 1.5

    # 2. project forces to future timelines
    for _ in range(projection_steps):
        vel_half = vel + 0.5 * acc * predict_timestep
        pos = pos + vel_half * predict_timestep
        acc = calculate_accelerations(pos, masses)
        vel = vel_half + 0.5 * acc * predict_timestep
        
        predicted_points.append((pos[ship_idx, 0], pos[ship_idx, 1]))

    return predicted_points

def calculate_accelerations(pos: list, other_bodies: list[CelestialBody]) -> list:
    """Vectorized acceleration calculations"""
    
    # matrix of paiwise distance vectors
    # ex. diff[i, j] is vector pointing from body i to body j
    diff = pos[np.newaxis, :, :] - pos[:, np.newaxis, :]

    # magnitude
    r = np.linalg.norm(diff, axis=-1)

    # ignore div/0 warnings for body against itself
    with np.errstate(divide="ignore", invalid="ignore"):
        acc_mag = G * other_bodies.reshape(1, -1) / (r ** 2)
        acc_vec = acc_mag[..., np.newaxis] * (diff / r[..., np.newaxis])

    mask = r >= 100000
    acc_vec = np.where(mask[..., np.newaxis], acc_vec, 0.0)

    return np.sum(acc_vec, axis=1)

def step_universe(universe, dt, thrust_inputs=None):
    """Executes one synchronized Velocity Verlet integration step using numpy"""
    if not universe: return

    # extract current state
    pos = np.array([[b.x, b.y] for b in universe])
    vel = np.array([[b.vx, b.vy] for b in universe])
    other_bodies = np.array([[b.mass] for b in universe])

    # initial acceleration
    acc = calculate_accelerations(pos, other_bodies)

    # Velocity Verlet half-step 1
    vel_half = vel + 0.5 * acc * dt
    
    # update positions
    pos_new = pos + vel_half * dt

    # new accelerations
    acc_new = calculate_accelerations(pos_new, other_bodies)

    # Velocity verlet half-step 2
    vel_new = vel_half + 0.5 * acc_new * dt

    # thrust
    if thrust_inputs and isinstance(thrust_inputs, dict):
        for i, body in enumerate(universe):
            command = thrust_inputs.get(body.name)
            if command is None or body.fuel <= 0.0:
                continue

            tx, ty = command
            throttle = math.hypot(tx, ty)
            if throttle > 1.0:
                tx, ty = tx / throttle, ty / throttle
                throttle = 1.0

            if throttle > 0.0:
                dir_x, dir_y = tx / throttle, ty / throttle
                accel = throttle * SHIP_ENGINE_FORCE / body.mass
                vel_new[i, 0] += accel * dir_x * dt
                vel_new[i, 1] += accel * dir_y * dt

                fuel_mass_before = SHIP_FUEL_MASS_FULL * (body.fuel / 100.0)
                fuel_mass_burned = min(SHIP_FUEL_FLOW_RATE * throttle * dt, fuel_mass_before)
                fuel_mass_after = fuel_mass_before - fuel_mass_burned

                body.fuel = (fuel_mass_after / SHIP_FUEL_MASS_FULL) * 100.0
                body.mass = SHIP_DRY_MASS + fuel_mass_after

    for i, body in enumerate(universe):
        body.x = pos_new[i, 0]
        body.y = pos_new[i, 1]
        body.vx = vel_new[i, 0]
        body.vy = vel_new[i, 1]
        body.ax_last = acc_new[i, 0]
        body.ay_last = acc_new[i, 1]

def find_collisions(universe: list[CelestialBody]) ->list[CelestialBody]:
    """
    Scans every pair of bodies for physical overlap and returns 
    the list of bodies that should be destroyed in this frame.
    The less massive body in a collision is the one destroyed.
    """
    destroyed = []
    for i in range(len(universe)):
        for j in range(i + 1, len(universe)):
            b1, b2 = universe[i], universe[j]
            dist = math.hypot(b1.x - b2.x, b1.y - b2.y)
            if dist < (b1.physical_radius + b2.physical_radius):
                victim = b1 if b1.mass < b2.mass else b2
                if victim not in destroyed:
                    destroyed.append(victim)

    return destroyed