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
GENOME_COLS = 4 # params: time_offset, angle, magnitude, duration

MIN_BURN_DURATION = BASE_TIMESTEP
EVAL_DT = BASE_TIMESTEP * 8

# Fitness weights
ECCENTRICITY_WEIGHT = 10.0
DELTA_V_WEIGHT = 0.0005
BOUND_ORBIT_BONUS = 5.0
ENERGY_SHAPING_WEIGHT = 1.0 # continuous penalty on how unbound the final orbit is
COLLISION_PENALTY = 20.0

TRAIL_FRACTION = 0.3    # last 30% of the evaluation window is used to judge orbit stability


# -------------------------------------------------
# Batched physics (population-vectorized)
# -------------------------------------------------

def batch_calculate_accelerations(pos, masses):
    """
    Same broadcasting trick used in calculate_accelerations in the physics module.
    This time with an extra leading population axis.

    pos: (P, N 2) positions for P independent candidate universes
    masses: (N,) masses, shared across whole population

    return -> (P, N, 2) accelerations
    """
    diff = pos[:, np.newaxis, :, :] - pos[:, :, np.newaxis, :]  # np.newaxis literally just adds a new axis to a matrix in whichever spot you want with length 1
    r = np.linalg.norm(diff, axis=-1)   # (P, N, N)

    with np.errstate(divide="ignore", invalid="ignore"):
        acc_mag = G * masses.reshape(1, 1, -1) / (r ** 2)
        acc_vec = acc_mag[..., np.newaxis] * (diff / r[..., np.newaxis])

    mask = r >= 100000
    acc_vec = np.where(mask[..., np.newaxis], acc_vec, 0.0)

    return np.sum(acc_vec, axis=2)  # sum over j ("other body" axis)

def batch_step(pos, vel, masses, dt):
    """Velocity Verlet, batched across population"""
    acc = batch_calculate_accelerations(pos, masses)
    vel_half = vel + 0.5 * acc * dt
    pos_new = pos + vel_half * dt
    acc_new = batch_calculate_accelerations(pos_new, masses)
    vel_new = vel_half + 0.5 * acc_new * dt

    return pos_new, vel_new, acc_new


# -------------------------------------------------
# Genome utilities
# -------------------------------------------------

def _genome_bounds(eval_seconds):
    """
    per column bounds for a single burn's genes
    ---------------------------------
    UPDATE: instead of letting all 3 burns range freely over the entire transfer,
    each burn gets a window:
        1. departure (from another orbit or deep space)
        2. course correction
        3. entering new orbit/near estimated arrival time

    Previous vers. was tested and produced no bound orbits in 300 random genomes,
    hence the change.  The search space was too unstructuered to GA to stumble
    into anything close to working insertion.  This update shrinks the space.
    """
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

def _clip_to_bounds(genomes, eval_seconds):
    bounds = _genome_bounds(eval_seconds)
    return np.clip(genomes, bounds[:, :, 0], bounds[:, :, 1])


# -------------------------------------------------
# Fitness evals
# -------------------------------------------------

def evaluate_population(genomes, pos0, vel0, masses, ship_idx, target_idx, ship_start_mass, ship_start_fuel_pct, target_radius, eval_seconds, dt=EVAL_DT, ship_radius=0):
    """
    The fitness function --> simulates the population forward and scores each genome's burn plan on 3 factors:
        - ending in a bound orbit around the target
        - low eccentricity (steady distance to target)
        - no collisions
        - delta-v usage
    """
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

    # trackers to evaluate if a solution matches target speed, and distance from it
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
        
        firing = (combined_throttle > 0.0) & (ship_fuel_mass >  0.0)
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

        # Update closest approach distance and the relative speed at that instant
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

    # Orbit capture scoring
    bound = specific_energy < 0.0
    energy_shaping = -ENERGY_SHAPING_WEIGHT * np.log1p(np.maximum(specific_energy, 0.0))
    fitness = np.where(bound, fitness + BOUND_ORBIT_BONUS, fitness + energy_shaping)

    # Closest approach penalty & Velocity matching reward
    proximity_score = - (min_rel_dist / 1e6) * 0.1
    in_soi = min_rel_dist < 20e6  # Within 20,000 km
    is_slow_enough = min_rel_speed < 5000.0
    capture_bonus = np.where(in_soi & is_slow_enough, 2000.0 + (5000.0 - min_rel_speed) * 0.5, 0.0)

    fitness += proximity_score + capture_bonus
    fitness = np.where(collided, fitness - COLLISION_PENALTY, fitness)

    return fitness


# -------------------------------------------------
# GA operators
# -------------------------------------------------

def _tournament_select(genomes, fitness, tournament_size, rng):
    contenders = rng.integers(0, genomes.shape[0], size=tournament_size)
    winner = contenders[np.argmax(fitness[contenders])]
    return genomes[winner]

def _crossover(parent_a, parent_b, rng):
    alpha = rng.uniform(0.0, 1.0, size=parent_a.shape)
    return alpha * parent_a + (1 - alpha) * parent_b

def _mutate(genome, eval_seconds, mutation_rate, rng):
    bounds = _genome_bounds(eval_seconds)
    noise_scale = (bounds[:, :, 1] - bounds[:, :, 0]) * 0.1
    mutation_mask = rng.uniform(0.0, 1.0, size=genome.shape) < mutation_rate
    noise = rng.normal(0.0, 1.0, size=genome.shape) * noise_scale
    mutated = np.where(mutation_mask, genome + noise, genome)
    return np.clip(mutated, bounds[:, :, 0], bounds[:, :, 1])

def next_generation(genomes, fitness, eval_seconds, rng, elite_count=2, tournament_size=4, mutation_rate=0.15):
    pop_size = genomes.shape[0]
    order = np.argsort(-fitness)
    new_genomes = np.empty_like(genomes)

    new_genomes[:elite_count] = genomes[order[:elite_count]]

    for i in range(elite_count, pop_size):
        parent_a = _tournament_select(genomes, fitness, tournament_size, rng)
        parent_b = _tournament_select(genomes, fitness, tournament_size, rng)
        child = _crossover(parent_a, parent_b, rng)
        child = _mutate(child, eval_seconds, mutation_rate, rng)
        new_genomes[i] = child

    return _clip_to_bounds(new_genomes, eval_seconds)


# -------------------------------------------------------------
# Transfer time estimate (used to size the evaluation window)
# -------------------------------------------------------------

def estimate_transfer_time(universe, ship, target):
    """
    Rough estimate for a half-period Hohmann transfer, used to 
    size how far forward the GA needs to simulate.

    Hohmann transfer is a fuel-efficient technique to move a 
    spacefact into an orbit, using a 2-burn process (eliptical
    orbit first, then smooths it)
    """
    sun = next((b for b in universe if b.name == "Sun"), None)
    if sun is None:
        return 60 * 24 * 3600.0 # 60 day fallback if no sun

    r1 = math.hypot(ship.x - sun.x, ship.y - sun.y)
    r2 = math.hypot(target.x - sun.x, target.y - sun.y)
    a_transfer = max((r1 + r2) / 2.0, 1e9)

    period = 2 * math.pi * math.sqrt(a_transfer ** 3 / (G * sun.mass))
    half_period_with_buffer = period / 2.0 * 1.3
    return max(half_period_with_buffer, 5 * 24 * 3600.0)


# -------------------------------------------------------------
# Main entry point
# -------------------------------------------------------------

def evolve_autopilot(universe, target_name, pop_size=120, generations=40, dt=EVAL_DT, seed=None):
    """
    Evolves a burn plan flying Sat. A into a bound orbit around the named target body.
    Returns a list of NUM_BURNS dicts: 
        {"time_offset": seconds, "angle": radians, "magnitude": m/s^2, "duration": seconds}
    """
    ship = next((b for b in universe if b.name == "Sat. A"), None)
    target = next((b for b in universe if b.name == target_name), None)
    if ship is None or target is None:
        raise ValueError("evolve_autopilot requires both a ship and a valid target body")
    if ship.fuel <= 0.0:
        raise ValueError("Ship is out of fuel; cannot plan a burn.  Good luck astronaut")

    rng = np.random.default_rng(seed)

    eval_seconds = estimate_transfer_time(universe, ship, target)

    pos0 = np.array([[b.x, b.y] for b in universe])
    vel0 = np.array([[b.vx, b.vy] for b in universe])
    masses = np.array([[b.mass] for b in universe])
    ship_idx = universe.index(ship)
    target_idx = universe.index(target)

    genomes = random_population(pop_size, eval_seconds, rng)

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

        genomes = next_generation(genomes, fitness, eval_seconds, rng)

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