# Celestial Body Simulaiton because im bored and the cosmos are lit

import math
import sys
import pygame
import datetime

from nasa_api import get_nasa_telemetry, BODIES_TO_FETCH
from physics import BASE_TIMESTEP, CelestialBody, calculate_predicted_orbit, step_universe, find_collisions
from renderer import Renderer
from autopilot import evolve_autopilot

def build_universe():
    """Grab live NASA vectors for each body; default to hardcoded data on api connection failure."""

    print("Connecting to NASA deep space network...")
    epoch = datetime.datetime.now(datetime.UTC)
    universe = []
    for b in BODIES_TO_FETCH:
        vectors = get_nasa_telemetry(b["id"])
        if vectors:
            x, y, vx, vy = vectors
            universe.append(CelestialBody(b["name"], b["mass"], x, y, vx, vy, b["radius"], b["phys_r"]))
        else:
            # connection/fetching error; fallback
            universe = [
                CelestialBody("Sun", 1.989e30, 0.0, 0.0, 0.0, 0.0, 16, 696340000),
                CelestialBody("Mercury", 3.285e23, 5.791e10, 0.0, 0.0, 47400.0, 4, 2439700),
                CelestialBody("Venus", 4.867e24, 1.082e11, 0.0, 0.0, 35020.0, 6, 6051800),
                CelestialBody("Earth", 5.972e24, 1.496e11, 0.0, 0.0, 29780.0, 7, 6371000),
                CelestialBody("Moon", 7.342e22, 1.496e11 + 384400000, 0.0, 0.0, 29780.0 + 1023.0, 2, 1737400),
                CelestialBody("Mars", 6.390e23, 2.279e11, 0.0, 0.0, 24070.0, 5, 3389500),
                CelestialBody("Jupiter", 1.898e27, 7.783e11, 0.0, 0.0, 13070.0, 12, 69911000),
                CelestialBody("Saturn", 5.683e26, 1.427e12, 0.0, 0.0, 9690.0, 10, 58232000)
            ]
            print("fallback models successfully engaged")
            break

    earth = next((b for b in universe if b.name == "Earth"), None)
    if earth:
        universe.append(CelestialBody("Sat. A", 1000, earth.x + 900000000, earth.y, earth.vx, earth.vy + 3000.0, 4, 0))

    return universe, epoch

def main():
    # Initializing pygame framework
    pygame.init()
    pygame.font.init()

    # Initalizing renderer
    width, height = 1000, 1000
    camera = Renderer(width, height)
    pygame.display.set_caption("2D Celestial Sandbox Sim")
    clock = pygame.time.Clock()

    sim_speed = 1.0
    is_dragging = False
    last_mouse_pos = (0, 0)

    universe, sim_epoch = build_universe()
    elapsed_sim_seconds = 0.0

    # Autopilot state trackers
    autopilot_active = False
    autopilot_burns = []
    autopilot_start_time = 0.0
    autopilot_target_name = "Mars"
    ap_status = "INACTIVE"

    # Main graphics loop
    running = True
    while running:
        clock.tick(60)  # 60 fps

        # ----- inputs -----
        # this line listens to the OS event queue.
        # every keypress or mouse move or etc. is an event object
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.VIDEORESIZE:
                camera.handle_resize(event.w, event.h)
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1:   # left click drag map
                    is_dragging = True
                    last_mouse_pos = event.pos
                elif event.button == 4: # scroll up, zoom in
                    camera.zoom_scale *= 1.25
                elif event.button == 5: # scroll down, zoom out
                    camera.zoom_scale /= 1.25
            elif event.type == pygame.MOUSEBUTTONUP:
                if event.button == 1:
                    is_dragging = False
            elif event.type == pygame.MOUSEMOTION:
                if is_dragging:
                    mx, my = event.pos
                    camera.camera_offset_x += mx - last_mouse_pos[0]
                    camera.camera_offset_y += my - last_mouse_pos[1]
                    last_mouse_pos = event.pos
            elif event.type == pygame.KEYDOWN:
                # sim speed
                if event.key == pygame.K_0: sim_speed = 0.1
                if event.key == pygame.K_1: sim_speed = 1.0
                if event.key == pygame.K_2: sim_speed = 5.0
                if event.key == pygame.K_3: sim_speed = 25.0
                if event.key == pygame.K_4: sim_speed = 100.0

                # camera targeting
                elif event.key == pygame.K_f:
                    camera.camera_target = next((b for b in universe if b.name == "Sat. A"), None)
                    print("Camera focus lock: tracking spacecraft")
                elif event.key == pygame.K_e:
                    camera.camera_target = next((b for b in universe if b.name == "Earth"), None)
                    print("Camera focus lock: tracking Earth")
                elif event.key == pygame.K_j:
                    camera.camera_target = next((b for b in universe if b.name == "Sun"), None)
                    print("Camera focus lock: tracking Sun")
                elif event.key == pygame.K_h:
                    camera.hud_mode = not camera.hud_mode
                elif event.key == pygame.K_ESCAPE:
                    camera.camera_target = None
                elif event.key == pygame.K_m:
                    camera.camera_target = next((b for b in universe if b.name == "Mars"), None)
                    print("Camera focus lock: tracking Mars")

                # Jarvis Initiative
                elif event.key == pygame.K_a:
                    target_body = camera.camera_target if camera.camera_target and camera.camera_target.name != "Sat. A" else next((b for b in universe if b.name == "Mars"), None)
                    if target_body:
                        autopilot_target_name = target_body.name
                        print(f"Calculating genetic burn plan for target: {autopilot_target_name}...")
                        ap_status = f"CALCULATING ({autopilot_target_name})"
                        camera.render_frame(universe, [], next((b for b in universe if b.name == "Sat. A"), None), sim_speed, 10, sim_epoch + datetime.timedelta(seconds=elapsed_sim_seconds), ap_status)

                        try:
                            burns, score = evolve_autopilot(universe, autopilot_target_name, pop_size=120, generations=10)
                            autopilot_burns = burns
                            autopilot_start_time = elapsed_sim_seconds
                            autopilot_active = True
                            print(f"Autopilot solution acquired (Score: {score:.2f}). Executing plan.")
                        except Exception as err:
                            print(f"Autopilot failed: {err}")
                            autopilot_active = False
                            ap_status = "FAILED"
                
                elif event.key == pygame.K_c:
                    autopilot_active = False
                    autopilot_burns = []
                    ap_status = "CANCELLED"

        keys = pygame.key.get_pressed()
        ship = next((b for b in universe if b.name == "Sat. A"), None)
        total_frame_time = BASE_TIMESTEP * sim_speed
        sub_steps = max(10, int(10 * sim_speed))
        small_timestep = total_frame_time / sub_steps

        # sub step simulation loop
        for step_idx in range(sub_steps):
            current_sim_time = elapsed_sim_seconds + (step_idx * small_timestep)
            thrust_inputs = {}

            # 1. manual thrust input mapping
            tx_manual = (1 if keys[pygame.K_RIGHT] else 0) - (1 if keys[pygame.K_LEFT] else 0)
            ty_manual = (1 if keys[pygame.K_DOWN] else 0) - (1 if keys[pygame.K_UP] else 0)

            if tx_manual != 0 or ty_manual != 0:
                thrust_inputs["Sat. A"] = (float(tx_manual), float(ty_manual))
                if autopilot_active:
                    autopilot_active = False
                    ap_status = "OVERRIDDEN"

            # 2. autopilot execution mapping
            elif autopilot_active and ship:
                t_rel = current_sim_time - autopilot_start_time
                active_burn_idx = None

                for b_idx, burn in enumerate(autopilot_burns):
                    t_start = burn["time_offset"]
                    t_end = t_start + burn["duration"]
                    if t_start <= t_rel < t_end:
                        active_burn_idx = b_idx
                        mag = burn["magnitude"]
                        ang = burn["angle"]
                        thrust_inputs["Sat. A"] = (mag * math.cos(ang), mag * math.sin(ang))
                    
                if active_burn_idx is not None:
                    ap_status = f"ACTIVE (BURN {active_burn_idx + 1}/3)"
                elif t_rel > autopilot_burns[-1]["time_offset"] + autopilot_burns[-1]["duration"]:
                    ap_status = "COMPLETED"
                    autopilot_active = False
                else:
                    ap_status = f"COASTING ({autopilot_target_name})"

            elif not autopilot_active and ap_status not in ["CANCELLED", "OVERRIDDEN", "FAILED"]:
                ap_status = "INACTIVE"

            step_universe(universe, small_timestep, thrust_inputs=thrust_inputs)

        elapsed_sim_seconds += total_frame_time
        current_sim_datetime = sim_epoch + datetime.timedelta(seconds=elapsed_sim_seconds)

        for body in universe:
            body.log_history_frame()

        future_orbit_points = calculate_predicted_orbit(universe, sim_speed, projection_steps=80)

        # collisions
        for victim in find_collisions(universe):
            if victim in universe:
                print(f"Collision: {victim.name} has impact-vaporized")
                universe.remove(victim)
                if camera.camera_target == victim:
                    camera.camera_target = None


        # render graphics
        camera.update_camera()
        camera.render_frame(universe, future_orbit_points, ship, sim_speed, sub_steps, current_sim_datetime, ap_status)

    pygame.quit()
    sys.exit()

if __name__ == "__main__":
    main()