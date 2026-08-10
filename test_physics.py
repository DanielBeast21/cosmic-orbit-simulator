import pytest
import math
import numpy as np

from physics import (
    CelestialBody, 
    G, 
    calculate_accelerations, 
    calculate_predicted_orbit, 
    find_collisions, 
    step_universe
)

def test_kinematics_no_gravity():
    """Test that position updates correctly via velocity when gravity is negligible"""
    b1 = CelestialBody("Test1", mass=1.0, x=0.0, y=0.0, vx=10.0, vy=5.0, radius_pixels=1, physical_radius=1)
    b2 = CelestialBody("Test2", mass=1.0, x=1e15, y=1e15, vx=0.0, vy=0.0, radius_pixels=1, physical_radius=1)

    universe = [b1, b2]

    step_universe(universe, dt=10.0, keys_pressed=None)

    # velocity should remain unchanged because gravity is negligible
    assert b1.vx == pytest.approx(10.0)
    assert b1.vy == pytest.approx(5.0)

    # position should update from current velocity * time
    assert b1.x == pytest.approx(100.0)
    assert b1.y == pytest.approx(50.0)

def test_gravitational_acceleration():
    """Test the exact math of gravitational pull between two masses"""
    m1, m2 = 1e24, 1e24
    dist = 1e8

    b1 = CelestialBody("B1", mass=m1, x=0.0, y=0.0, vx=0.0, vy=0.0, radius_pixels=1, physical_radius=1)
    b2 = CelestialBody("B2", mass=m2, x=dist, y=0.0, vx=0.0, vy=0.0, radius_pixels=1, physical_radius=1)

    universe = [b1, b2]
    dt = 1.0

    step_universe(universe, dt, keys_pressed=None)

    expected_accel_b1 = (G * m2) / (dist ** 2)
    expected_accel_b2 = -(G * m1) / (dist ** 2)

    assert b1.ax_last == pytest.approx(expected_accel_b1)
    assert b2.ax_last == pytest.approx(expected_accel_b2)

    assert b1.vx == pytest.approx(expected_accel_b1 * dt)
    assert b2.vx == pytest.approx(expected_accel_b2 * dt)

def test_gravity_softening_cutoff():
    """Test that gravity calculation is skipped when bodies are too close"""
    b1 = CelestialBody("B1", mass=1e24, x=0.0, y=0.0, vx=0.0, vy=0.0, radius_pixels=1, physical_radius=1)
    b2 = CelestialBody("B2", mass=1e24, x=99999.0, y=0.0, vx=0.0, vy=0.0, radius_pixels=1, physical_radius=1)
    
    universe = [b1, b2]
    
    step_universe(universe, dt=1.0, keys_pressed=None)
    
    assert b1.ax_last == 0.0
    assert b1.ay_last == 0.0

def _naive_acceleratins(pos, other_bodies):
    """to cross-check vectorized math version.  not used in sim anywhere, used in function below"""
    n = len(pos)
    acc = np.zeros((n, 2))
    for i in range(n):
        ax, ay = 0.0, 0.0
        for j in range(n):
            if i == j:
                continue
            dx, dy = pos[j, 0] - pos[i, 0], pos[j, 1] - pos[i, 1]
            r = math.sqrt(dx ** 2 + dy ** 2)
            if r < 100000:
                continue
            f = G * other_bodies[j, 0] / (r ** 2)
            ax += f * (dx / r)
            ay += f * (dy / r)
        acc[i] = [ax, ay]
    return acc

def test_vectorized_matches_naive_for_multiple_bodies():
    """
    Cross-checks calculate_accelerations against _naive_accelerations
    to expose any broatcasting mistakes in numpy rewrite
    """
    rng = np.random.default_rng(42)
    pos = rng.uniform(-2e11, 2e11, size=(4, 2))
    other_bodies = rng.uniform(1e23, 2e30, size=(4, 1))

    vectorized = calculate_accelerations(pos, other_bodies)
    naive = _naive_acceleratins(pos, other_bodies)

    assert np.allclose(vectorized, naive)

# -----------------------------------------------------------------------------------------------------------------
# Conservation laws---the reason for switching to Velocity Verlet integration
def test_momentum_is_conserved():
    """Total momentum should be conserved exactly"""
    sun = CelestialBody("Sun", 1.989e30, 0.0, 0.0, 0.0, 0.0, 16, 696340000)
    earth = CelestialBody("Earth", 5.972e24, 1.496e11, 0.0, 0.0, 29780.0, 7, 6371000)
    universe = [sun, earth]

    def total_momentum():
        return (
            sun.mass * sun.vx + earth.mass * earth.vx,
            sun.mass * sun.vy + earth.mass * earth.vy
        )

    px0, py0 = total_momentum()

    dt = 3600.0
    for _ in range(2000):
        step_universe(universe, dt)

    px1, py1 = total_momentum()

    scale = earth.mass * 29780.0

    assert abs(px1 - px0) / scale < 1e-9
    assert abs(py1 - py0) / scale < 1e-9

def test_energy_conserved_over_long_run():
    """
    Entire reason for switching from semi-implcit euler to Velocity Verlet.
    Energy should stay essentially the same over the long run and not drift
    """
    sun = CelestialBody("Sun", 1.989e30, 0.0, 0.0, 0.0, 0.0, 16, 696340000)
    earth = CelestialBody("Earth", 5.972e24, 1.496e11, 0.0, 0.0, 29780.0, 7, 6371000)
    universe = [sun, earth]
 
    def total_energy():
        r = math.hypot(earth.x - sun.x, earth.y - sun.y)
        kinetic = 0.5 * earth.mass * (earth.vx ** 2 + earth.vy ** 2) + 0.5 * sun.mass * (sun.vx ** 2 + sun.vy ** 2)
        potential = -G * sun.mass * earth.mass / r
        return kinetic + potential
 
    e0 = total_energy()
 
    dt = 3600.0
    for _ in range(24 * 365 * 2):  # ~2 years
        step_universe(universe, dt)
 
    e1 = total_energy()
    assert abs(e1 - e0) / abs(e0) < 1e-6  # measured drift in practice is ~1e-14; this leaves generous headroom

def test_step_universe_handles_empty_universe():
    """Shouldn't raise a defensive/edge-case check."""
    step_universe([], dt=1.0)  # no assertion needed; test passes if this doesn't throw

# -----------------------------------------------------------------------------------------------------------------
# collision detection
def test_collision_destroys_the_lighter_body():
    heavy = CelestialBody("Heavy", mass=1e30, x=0.0, y=0.0, vx=0.0, vy=0.0, radius_pixels=10, physical_radius=1000.0)
    light = CelestialBody("Light", mass=1e10, x=500.0, y=0.0, vx=0.0, vy=0.0, radius_pixels=2, physical_radius=1000.0)
 
    victims = find_collisions([heavy, light])
 
    assert victims == [light]
 
def test_collision_result_independent_of_body_order():
    """The old bug made the outcome depend on which body was passed first --
    this should give the same answer either way."""
    heavy = CelestialBody("Heavy", mass=1e30, x=0.0, y=0.0, vx=0.0, vy=0.0, radius_pixels=10, physical_radius=1000.0)
    light = CelestialBody("Light", mass=1e10, x=500.0, y=0.0, vx=0.0, vy=0.0, radius_pixels=2, physical_radius=1000.0)
 
    assert find_collisions([heavy, light]) == [light]
    assert find_collisions([light, heavy]) == [light]
 
 
def test_no_collision_when_bodies_are_far_apart():
    a = CelestialBody("A", mass=1e24, x=0.0, y=0.0, vx=0.0, vy=0.0, radius_pixels=5, physical_radius=1000.0)
    b = CelestialBody("B", mass=1e24, x=1.0e9, y=0.0, vx=0.0, vy=0.0, radius_pixels=5, physical_radius=1000.0)
 
    assert find_collisions([a, b]) == []
 
 
def test_predicted_orbit_is_empty_without_a_ship():
    universe = [CelestialBody("Sun", 1.989e30, 0.0, 0.0, 0.0, 0.0, 16, 696340000)]
    assert calculate_predicted_orbit(universe, sim_speed=1.0) == []
 
 
def test_predicted_orbit_returns_requested_number_of_points():
    sun = CelestialBody("Sun", 1.989e30, 0.0, 0.0, 0.0, 0.0, 16, 696340000)
    ship = CelestialBody("Sat. A", 1000.0, 1.0e9, 0.0, 0.0, 1000.0, 4, 0)
    universe = [sun, ship]
 
    points = calculate_predicted_orbit(universe, sim_speed=1.0, projection_steps=50)
 
    assert len(points) == 50
    assert all(isinstance(p, tuple) and len(p) == 2 for p in points)
 
 
def test_predicted_orbit_does_not_mutate_the_real_universe():
    """calculate_predicted_orbit works on a clone -- the real ship's state
    should be untouched after calling it."""
    sun = CelestialBody("Sun", 1.989e30, 0.0, 0.0, 0.0, 0.0, 16, 696340000)
    ship = CelestialBody("Sat. A", 1000.0, 1.0e9, 0.0, 0.0, 1000.0, 4, 0)
    universe = [sun, ship]
 
    original_state = (ship.x, ship.y, ship.vx, ship.vy)
    calculate_predicted_orbit(universe, sim_speed=1.0, projection_steps=20)
 
    assert (ship.x, ship.y, ship.vx, ship.vy) == original_state
 
 
def test_predicted_orbit_matches_manual_step_universe_calls():
    """The whole point of this rewrite: the preview line should be
    IDENTICAL to what you'd get by manually stepping the real integrator,
    not just 'close'. This directly guards against the predictor ever
    drifting back out of sync with the real simulation."""
    sun = CelestialBody("Sun", 1.989e30, 0.0, 0.0, 0.0, 0.0, 16, 696340000)
    ship = CelestialBody("Sat. A", 1000.0, 1.0e9, 0.0, 0.0, 1000.0, 4, 0)
    universe = [sun, ship]
    sim_speed = 2.0
    projection_steps = 10
 
    predicted_points = calculate_predicted_orbit(universe, sim_speed, projection_steps)
 
    # Reference: manually clone and step the same way step_universe does,
    # using the same timestep formula the real function uses internally.
    from physics import BASE_TIMESTEP
    ref_sun = CelestialBody("Sun", 1.989e30, 0.0, 0.0, 0.0, 0.0, 16, 696340000)
    ref_ship = CelestialBody("Sat. A", 1000.0, 1.0e9, 0.0, 0.0, 1000.0, 4, 0)
    ref_universe = [ref_sun, ref_ship]
    dt = BASE_TIMESTEP * sim_speed * 1.5
 
    expected_points = []
    for _ in range(projection_steps):
        step_universe(ref_universe, dt, keys_pressed=None)
        expected_points.append((ref_ship.x, ref_ship.y))
 
    assert predicted_points == expected_points
 
 
def test_multiple_simultaneous_collisions():
    """Three mutually overlapping bodies -- each pairwise collision should
    resolve independently, and a body shouldn't be added twice as a victim."""
    a = CelestialBody("A", mass=3e24, x=0.0, y=0.0, vx=0.0, vy=0.0, radius_pixels=5, physical_radius=1000.0)
    b = CelestialBody("B", mass=2e24, x=100.0, y=0.0, vx=0.0, vy=0.0, radius_pixels=5, physical_radius=1000.0)
    c = CelestialBody("C", mass=1e24, x=200.0, y=0.0, vx=0.0, vy=0.0, radius_pixels=5, physical_radius=1000.0)
 
    victims = find_collisions([a, b, c])
 
    # b loses to a, c loses to both a and b -- c should appear exactly once
    assert victims.count(c) == 1
    assert b in victims
    assert a not in victims