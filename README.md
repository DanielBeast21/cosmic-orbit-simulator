# cosmic-orbit-simulator

Real-time, 2D (one day 3D) N-body simulator.

## Key Features
* **N-body Physics Engine:** Calculates gravitational pull on all Celestial bodies in the sim
* **Pygame Simulation:** Sim built on pygame-ce, graphics and physics calculated on a frame-by-frame basis
* **Real-time NASA JPL Itegration:** Fetches current celestial body positions and state vectors for NASA Horizons
* **Vectorized Integrator:** Velocity Verlet for stable orbital conservation across large timesteps
* **Interactive Flight Mechanics:** A spacecraft part of the sim can be manually controlled via it's thrusters
* **Spacecraft Predicted Path:** A look-ahead feature for the spacecraft, showing the projected orbit/path
* **Genetic Algorithm Autopilot (WIP):** Evaluated candidate mulit-burn orbital transfer plans in batch parallel matricies, scoring them on orbital binding, target proximity, etc.
* **Dynamic Camera and HUD:** Zoom/camera pan and a system state tracker via a HUD showing sim datetime, camera lock, autopilot status, fuel available, spacecraft speed, distance from the sun

## Files
main.py<br>
physics.py<br>
renderer.py<br>
inputs.py<br>
nasa_api.py<br>
autopilot.py<br>

## If you are interested in running the sim
* Python 3.10+
* pygame-ce
* numpy

Clone the repo and run main.py

## Sim controls
* **Arrow keys:**  Spacecraft thrust vectors
* **0-4:**  Sim time warp (0.1x, 1x, 5x, 25x, 50x)
* **E, J, M, F, ESC:**  Camera lock (Earth, Sun, Mars, Spacecraft, Free Roam)
* **A:**  Autopilot
* **C:**  Cancel Autopilot
* **H:**  Toggle HUD
* **Scroll/Drag/Zoom:**  Camera pan/zoom
