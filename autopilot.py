"""
Autopilot mechanic for the spacecraft using a Genetic-Algorithm

Evolves a 3-burn plan (to model how real world spacecraft 
flights are planned), each burn having 4 key parameters:
    - timing
    - direction
    - magnitude
    - duration
with the goal of flying the sihp into a stable orbit around a 
target Celestial Body.

Code is highly optimized by computing in "batched" format using 
numpy.

General GA:  A search and optimization method based on fitness
evaluations and natural selection.  Main concepts:
    - Population/group --> candidate solutions
    - Chromosome --> a single solution
    - Fitness function --> solution evaluating metric

Process:
    1. Initialize starting population
    2. Fitness function on each chromosome
    3. Extract the best x% solutions
    4. Mix parent traits to make new offspring <-- CROSSOVER STEP
    5. Add noise/random changes to increase diversity and avoid local maxima <-- MUTATION STEP

--------------------------------------------------------------------

GA for Autopilot:
    - Population: P = 120 distinct candidate flight plans
    - Fitness function: numerical score based on if it enters orbit, crashes, leaves orbit, etc.
    - Selection: random pairs and highest scoring genomes to become parents
    - Crossover: combining genes to create unique child solution
    - Mutation:  randomly alter genes (gaussian noise) to introduce new ideas
    - Elitism: select the best solutions and repeat
"""

import math
import numpy as np
 
from physics import (
    G, 
    BASE_TIMESTEP,
    SHIP_DRY_MASS,
    SHIP_ENGINE_FORCE,
    SHIP_FUEL_FLOW_RATE,
    SHIP_FUEL_MASS_FULL
)
 
NUM_BURNS = 3
GENOME_COLS = 4
 
MIN_BURN_DURATION = BASE_TIMESTEP
 
# A single fixed EVAL_DT can't serve both "coast across the solar system"
# and "capture into a close orbit" well at once -- tested: a flat 32-hour
# step gives under 1 sample per local orbit around a nearby body, which is
# numerically meaningless (Velocity Verlet can't represent an orbit smaller
# than its own timestep). Instead, dt is derived per-target from how "local"
# its dynamics actually are (see estimate_eval_dt), bounded so it's never
# slower than the old deep-space default or faster than needed.
MAX_EVAL_DT = BASE_TIMESTEP * 8   # ceiling: the fast default for deep-space coasting
MIN_EVAL_DT = BASE_TIMESTEP / 4   # floor: avoid pathologically slow evaluation
LOCAL_ORBIT_STEPS_PER_PERIOD = 20  # timesteps allocated per local orbital period near the target
 
# "Capture zone" scale -- how close counts as "near the target" for both
# sizing the evaluation timestep AND the capture_bonus SOI threshold below.
# Shared between the two so they can't drift out of sync with each other.
CAPTURE_ZONE_MULTIPLIER = 15   # multiple of the target's own physical radius
MIN_CAPTURE_ZONE_RADIUS = 5e5  # floor (m) so tiny targets don't force absurdly fine steps
 
ECCENTRICITY_WEIGHT = 10.0
DELTA_V_WEIGHT = 0.0005
BOUND_ORBIT_BONUS = 5.0
ENERGY_SHAPING_WEIGHT = 1.0
COLLISION_PENALTY = 20.0
 
TRAIL_FRACTION = 0.3
 
 
def capture_zone_radius(target_radius):
    """Shared 'close to the target' scale, used both to size the evaluation
    timestep and the capture_bonus SOI threshold in evaluate_population."""
    return max(target_radius * CAPTURE_ZONE_MULTIPLIER, MIN_CAPTURE_ZONE_RADIUS)
 
 
def estimate_eval_dt(target):
    """
    Picks a rollout timestep fine enough to resolve local orbital motion near
    the target, but no finer than necessary. Estimates a local circular
    orbital period at the capture-zone radius and allocates
    LOCAL_ORBIT_STEPS_PER_PERIOD steps per that period, clamped to
    [MIN_EVAL_DT, MAX_EVAL_DT].
    """
    radius = capture_zone_radius(target.physical_radius)
    local_period = 2 * math.pi * math.sqrt(radius ** 3 / (G * target.mass))
    dt = local_period / LOCAL_ORBIT_STEPS_PER_PERIOD
    return float(np.clip(dt, MIN_EVAL_DT, MAX_EVAL_DT))
 
 
def batch_calculate_accelerations(pos, masses):
    diff = pos[:, np.newaxis, :, :] - pos[:, :, np.newaxis, :]
    r = np.linalg.norm(diff, axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        acc_mag = G * masses.reshape(1, 1, -1) / (r ** 2)
        acc_vec = acc_mag[..., np.newaxis] * (diff / r[..., np.newaxis])
    mask = r >= 100000
    acc_vec = np.where(mask[..., np.newaxis], acc_vec, 0.0)
    return np.sum(acc_vec, axis=2)
 
def batch_step(pos, vel, masses, dt):
    acc = batch_calculate_accelerations(pos, masses)
    vel_half = vel + 0.5 * acc * dt
    pos_new = pos + vel_half * dt
    acc_new = batch_calculate_accelerations(pos_new, masses)
    vel_new = vel_half + 0.5 * acc_new * dt
    return pos_new, vel_new, acc_new
 
def _genome_bounds(eval_seconds):
    max_duration = max(MIN_BURN_DURATION * 1.01, eval_seconds * 0.15)
    duration_bounds = [MIN_BURN_DURATION, max_duration]
    angle_bounds = [0.0, 2 * math.pi]
    throttle_bounds = [0.0, 1.0]
    time_windows = [
        [0.0, eval_seconds * 0.10],
        [eval_seconds * 0.10, eval_seconds * 0.90],
        [eval_seconds * 0.75, eval_seconds * 1.00]
    ]
    return np.array([
        [time_windows[k], angle_bounds, throttle_bounds, duration_bounds]
        for k in range(NUM_BURNS)
    ])
 
def random_population(population_size, eval_seconds, rng):
    bounds = _genome_bounds(eval_seconds)
    low, high = bounds[:, :, 0], bounds[:, :, 1]
    shape = (population_size, NUM_BURNS, GENOME_COLS)
    return rng.uniform(low, high, size=shape)
 
def _clip_to_bounds(genomes, bounds):
    return np.clip(genomes, bounds[:, :, 0], bounds[:, :, 1])
 
def evaluate_population(genomes, pos0, vel0, masses, ship_idx, target_idx, ship_start_mass, ship_start_fuel_pct, target_radius, eval_seconds, dt=MAX_EVAL_DT, ship_radius=0):
    pop_size = genomes.shape[0]
    pos = np.tile(pos0, (pop_size, 1, 1))
    vel = np.tile(vel0, (pop_size, 1, 1))
    ship_mass = np.full(pop_size, ship_start_mass)
    ship_fuel_mass = np.full(pop_size, SHIP_FUEL_MASS_FULL * (ship_start_fuel_pct / 100.0))
    delta_v_used = np.zeros(pop_size)
    steps = max(1, int(eval_seconds / dt))
    trail_start = int(steps * (1.0 - TRAIL_FRACTION))
    trail_dists = []
    collided = np.zeros(pop_size, dtype=bool)
    collision_dist = ship_radius + target_radius
    time_offsets = genomes[:, :, 0]
    angles = genomes[:, :, 1]
    magnitudes = genomes[:, :, 2]
    durations = genomes[:, :, 3]
    min_rel_dist = np.full(pop_size, np.inf)
    min_rel_speed = np.full(pop_size, np.inf)
 
    t = 0.0
    for step in range(steps):
        active = (t >= time_offsets) & (t < time_offsets + durations)
        tx = np.sum(np.where(active, magnitudes * np.cos(angles), 0.0), axis=1)
        ty = np.sum(np.where(active, magnitudes * np.sin(angles), 0.0), axis=1)
        combined_throttle = np.hypot(tx, ty)
        over_budget = combined_throttle > 1.0
        scale = np.where(over_budget, 1.0 / np.maximum(combined_throttle, 1e-12), 1.0)
        tx, ty = tx * scale, ty * scale
        combined_throttle = np.minimum(combined_throttle, 1.0)
        pos, vel, _ = batch_step(pos, vel, masses, dt)
        firing = (combined_throttle > 0.0) & (ship_fuel_mass > 0.0)
        combined_throttle = np.where(firing, combined_throttle, 0.0)
        accel = np.where(firing, combined_throttle * SHIP_ENGINE_FORCE / np.maximum(ship_mass, 1e-9), 0.0)
        dir_x = np.where(combined_throttle > 0.0, tx / np.maximum(combined_throttle, 1e-12), 0.0)
        dir_y = np.where(combined_throttle > 0.0, ty / np.maximum(combined_throttle, 1e-12), 0.0)
        vel[:, ship_idx, 0] += accel * dir_x * dt
        vel[:, ship_idx, 1] += accel * dir_y * dt
        delta_v_used += accel * dt
        fuel_burned = np.minimum(SHIP_FUEL_FLOW_RATE * combined_throttle * dt, ship_fuel_mass)
        ship_fuel_mass = ship_fuel_mass - fuel_burned
        ship_mass = SHIP_DRY_MASS + ship_fuel_mass
        rel_pos = pos[:, ship_idx, :] - pos[:, target_idx, :]
        rel_vel = vel[:, ship_idx, :] - vel[:, target_idx, :]
        rel_dist = np.linalg.norm(rel_pos, axis=1)
        rel_speed = np.linalg.norm(rel_vel, axis=1)
        is_new_min = rel_dist < min_rel_dist
        min_rel_dist = np.where(is_new_min, rel_dist, min_rel_dist)
        min_rel_speed = np.where(is_new_min, rel_speed, min_rel_speed)
        collided |= rel_dist < collision_dist
        if step >= trail_start:
            trail_dists.append(rel_dist)
        t += dt
 
    trail_dists = np.array(trail_dists)
    mean_dist = trail_dists.mean(axis=0)
    var_dist = trail_dists.var(axis=0)
    eccentricity_proxy = var_dist / (mean_dist ** 2 + 1e-9)
    rel_pos_final = pos[:, ship_idx, :] - pos[:, target_idx, :]
    rel_vel_final = vel[:, ship_idx, :] - vel[:, target_idx, :]
    r_final = np.linalg.norm(rel_pos_final, axis=1)
    v_final = np.linalg.norm(rel_vel_final, axis=1)
    specific_energy = 0.5 * v_final ** 2 - G * masses[target_idx] / np.maximum(r_final, 1.0)
    fitness = -ECCENTRICITY_WEIGHT * eccentricity_proxy - DELTA_V_WEIGHT * delta_v_used
    bound = specific_energy < 0.0
    energy_shaping = -ENERGY_SHAPING_WEIGHT * np.log1p(np.maximum(specific_energy, 0.0))
    fitness = np.where(bound, fitness + BOUND_ORBIT_BONUS, fitness + energy_shaping)
    proximity_score = - (min_rel_dist / 1e6) * 0.1
    in_soi = min_rel_dist < capture_zone_radius(target_radius)
    is_slow_enough = min_rel_speed < 5000.0
    capture_bonus = np.where(in_soi & is_slow_enough & bound, 2000.0 + (5000.0 - min_rel_speed) * 0.5, 0.0)
    fitness += proximity_score + capture_bonus
    fitness = np.where(collided, fitness - COLLISION_PENALTY, fitness)
    return fitness
 
def _tournament_select(genomes, fitness, tournament_size, rng):
    contenders = rng.integers(0, genomes.shape[0], size=tournament_size)
    winner = contenders[np.argmax(fitness[contenders])]
    return genomes[winner]
 
def _crossover(parent_a, parent_b, rng):
    alpha = rng.uniform(0.0, 1.0, size=parent_a.shape)
    return alpha * parent_a + (1 - alpha) * parent_b
 
def _mutate(genome, bounds, mutation_rate, rng):
    noise_scale = (bounds[:, :, 1] - bounds[:, :, 0]) * 0.1
    mutation_mask = rng.uniform(0.0, 1.0, size=genome.shape) < mutation_rate
    noise = rng.normal(0.0, 1.0, size=genome.shape) * noise_scale
    mutated = np.where(mutation_mask, genome + noise, genome)
    return np.clip(mutated, bounds[:, :, 0], bounds[:, :, 1])
 
def next_generation(genomes, fitness, bounds, rng, elite_count=2, tournament_size=4, mutation_rate=0.15):
    pop_size = genomes.shape[0]
    order = np.argsort(-fitness)
    new_genomes = np.empty_like(genomes)
    new_genomes[:elite_count] = genomes[order[:elite_count]]
    for i in range(elite_count, pop_size):
        parent_a = _tournament_select(genomes, fitness, tournament_size, rng)
        parent_b = _tournament_select(genomes, fitness, tournament_size, rng)
        child = _crossover(parent_a, parent_b, rng)
        child = _mutate(child, bounds, mutation_rate, rng)
        new_genomes[i] = child
    return _clip_to_bounds(new_genomes, bounds)
 
def estimate_transfer_time(universe, ship, target):
    """
    Estimates how far forward (in seconds) the GA needs to simulate -- this
    sizes the whole evaluation window, and therefore the burn-timing search
    space.
 
    Two very different regimes here. If ship and target are already close to
    each other (a local rendezvous -- flying to a nearby moon or station),
    the right timescale is set by their CURRENT relative distance/velocity,
    not by a full heliocentric transfer. Tested: using the interplanetary
    Hohmann formula for a target 20,000 km away gave a ~237-day window --
    about 80x too large -- which scatters the GA's burn search space across
    a timescale that has nothing to do with the actual rendezvous, even once
    the per-step dt itself is correctly resolved (see estimate_eval_dt).
    Forcing a properly-scaled ~3-day window on that same scenario took the
    GA from stuck at -11 fitness to over half the population reaching a
    genuine captured orbit by generation 20.
    """
    sun = next((b for b in universe if b.name == "Sun"), None)
 
    rel_dist = math.hypot(ship.x - target.x, ship.y - target.y)
    rel_speed = math.hypot(ship.vx - target.vx, ship.vy - target.vy)
 
    a_transfer = None
    if sun is not None:
        r1 = math.hypot(ship.x - sun.x, ship.y - sun.y)
        r2 = math.hypot(target.x - sun.x, target.y - sun.y)
        a_transfer = max((r1 + r2) / 2.0, 1e9)
 
    # "Local" if the ship is already much closer to the target than a
    # typical interplanetary hop would require to cover.
    is_local = a_transfer is None or rel_dist < a_transfer * 0.05
 
    if is_local:
        closing_time = rel_dist / max(rel_speed, 1.0)
        local_orbit_period = 2 * math.pi * math.sqrt(max(rel_dist, 1e6) ** 3 / (G * target.mass))
        # buffer beyond the raw closing/orbit timescale, to leave room for
        # an actual maneuver plan rather than just a straight-line pass
        local_time = max(closing_time, local_orbit_period) * 3.0
        return max(local_time, 6 * 3600.0)  # floor: at least 6 hours to allow a real burn plan
 
    period = 2 * math.pi * math.sqrt(a_transfer ** 3 / (G * sun.mass))
    half_period_with_buffer = period / 2.0 * 1.3
    return max(half_period_with_buffer, 5 * 24 * 3600.0)
 
def evolve_autopilot(universe, target_name, pop_size=120, generations=40, dt=None, seed=None):
    ship = next((b for b in universe if b.name == "Sat. A"), None)
    target = next((b for b in universe if b.name == target_name), None)
    if ship is None or target is None:
        raise ValueError("evolve_autopilot requires both a ship and a valid target body")
    if ship.fuel <= 0.0:
        raise ValueError("Ship is out of fuel; cannot plan a burn.  Good luck astronaut")
    rng = np.random.default_rng(seed)
    eval_seconds = estimate_transfer_time(universe, ship, target)
    if dt is None:
        dt = estimate_eval_dt(target)
    pos0 = np.array([[b.x, b.y] for b in universe])
    vel0 = np.array([[b.vx, b.vy] for b in universe])
    masses = np.array([[b.mass] for b in universe])
    ship_idx = universe.index(ship)
    target_idx = universe.index(target)
    genomes = random_population(pop_size, eval_seconds, rng)
    bounds = _genome_bounds(eval_seconds)
    best_genome, best_fitness = None, -np.inf
    for _ in range(generations):
        fitness = evaluate_population(
            genomes, pos0, vel0, masses, ship_idx, target_idx, 
            ship.mass, ship.fuel, target.physical_radius, eval_seconds, dt
        )
        gen_best_idx = np.argmax(fitness)
        if fitness[gen_best_idx] > best_fitness:
            best_fitness = fitness[gen_best_idx]
            best_genome = genomes[gen_best_idx].copy()
        genomes = next_generation(genomes, fitness, bounds, rng)
    burns = []
    for burn_row in best_genome:
        time_offset, angle, magnitude, duration = burn_row
        burns.append({
            "time_offset": float(time_offset), 
            "angle": float(angle), 
            "magnitude": float(magnitude), 
            "duration": float(duration)
        })
    burns.sort(key=lambda b: b["time_offset"])
    return burns, float(best_fitness)
 