import math
import pygame

class Renderer:
    """Haldnles all pygame visual stuff (camera, hud)"""

    def __init__(self, width, height):
        self.width = width
        self.height = height

        # Creates main window surface
        self.screen = pygame.display.set_mode((width, height), pygame.RESIZABLE)

        self.font = pygame.font.SysFont("Courier", 14)

        self.zoom_scale = 3.5e-9
        self.camera_offset_x = width // 2
        self.camera_offset_y = height // 2
        self.camera_target = None
        self.hud_mode = True

    def handle_resize(self, width, height):
        self.width, self.height = width, height
        self.screen = pygame.display.set_mode((width, height), pygame.RESIZABLE)

    def update_camera(self):
        """Snaps camera to target if a lock is engaged"""
        if self.camera_target:
            self.camera_offset_x = self.width // 2 - int(self.camera_target.x * self.zoom_scale)
            self.camera_offset_y = self.height // 2 - int(self.camera_target.y * self.zoom_scale)

    def draw_body(self, body):
        """rendering celestial bodies"""
        # trails
        if len(body.history) > 1:
            pixel_trail = []
            for hx, hy in body.history:
                px = int(hx * self.zoom_scale + self.camera_offset_x)
                py = int(hy * self.zoom_scale + self.camera_offset_y)
                pixel_trail.append((px, py))
            if len(pixel_trail) > 1:
                pygame.draw.lines(self.screen, body.color_dim, False, pixel_trail, 1)

        # body core
        screen_x = int(body.x * self.zoom_scale + self.camera_offset_x)
        screen_y = int(body.y * self.zoom_scale + self.camera_offset_y)
        pygame.draw.circle(self.screen, body.color, (screen_x, screen_y), body.radius_pixels)

        # text labels
        if body.name != "Sat. A":
            label_surface = self.font.render(body.name, True, (180, 180, 180))
            self.screen.blit(label_surface, (screen_x + body.radius_pixels + 4, screen_y - 7))

        # vector lines
        if body.name == "Sat. A":
            v_mag = math.sqrt(body.vx ** 2 + body.vy ** 2)
            if v_mag > 0:
                # velocity
                v_scale = 40
                end_vx = int(screen_x + (body.vx / v_mag) * v_scale)
                end_vy = int(screen_y + (body.vy / v_mag) * v_scale)
                pygame.draw.line(self.screen, (0, 255, 0), (screen_x, screen_y), (end_vx, end_vy), 2)

            a_mag = math.sqrt(body.ax_last ** 2 + body.ay_last ** 2)
            if a_mag > 0:
                # gravity
                a_scale = 30
                end_ax = int(screen_x + (body.ax_last / a_mag) * a_scale)
                end_ay = int(screen_y + (body.ay_last / a_mag) * a_scale)
                pygame.draw.line(self.screen, (255, 0, 0), (screen_x, screen_y), (end_ax, end_ay), 2)

    def draw_hud(self, ship, sim_speed, sub_steps, sim_datetime, ap_status="INACTIVE"):
        hud_bg = pygame.Surface((280, 160), pygame.SRCALPHA)
        hud_bg.fill((20, 20, 35, 180))

        # "blit" --> "block transfer", copies pixels from temp surface onto main screen surface
        self.screen.blit(hud_bg, (15, 15))
        pygame.draw.rect(self.screen, (70, 70, 100), (15, 15, 310, 210), 1)

        if ship:
            speed_kms = math.sqrt(ship.vx ** 2 + ship.vy ** 2) / 1000.0
            sun_dist_au = math.sqrt(ship.x ** 2 + ship.y ** 2) / 1.496e11
            fuel_text = f"FUEL RESERVES: {max(0.0, ship.fuel):.1f}%"
            speed_text = f"ORBITAL SPEED: {speed_kms:.2f} km/s"
            dist_text = f"SUN DISTANCE: {sun_dist_au:.2f} AU"
        else:
            fuel_text, speed_text, dist_text = "VESSEL OFFLINE", "N/A", "N/A"

        date_text = f"SIM DATE: {sim_datetime.strftime('%Y-%m-%d')} UTC"
        cam_text = f"CAM LOCK STG: {self.camera_target.name if self.camera_target else 'FREE ROAM'}"
        warp_text = f"TIME WARP SCALE: {sim_speed:.0f}x ENGINE"
        steps_text = f"ADAPTIVE STEPS: {sub_steps} cycles/f"
        ap_text = f"AUTOPILOT: {ap_status}"

        self.screen.blit(self.font.render("--- FLIGHT TELEMETRY HUD ---", True, (0, 255, 255)), (25, 25))
        self.screen.blit(self.font.render(date_text, True, (200, 200, 255)), (25, 45))
        self.screen.blit(self.font.render(speed_text, True, (255, 255, 255)), (25, 65))
        self.screen.blit(self.font.render(dist_text, True, (255, 255, 255)), (25, 85))
        self.screen.blit(self.font.render(fuel_text, True, (255, 100, 255) if ship and ship.fuel > 20 else (255, 0, 0)), (25, 105))
        self.screen.blit(self.font.render(cam_text, True, (100, 255, 100)), (25, 130))
        self.screen.blit(self.font.render(warp_text, True, (255, 255, 0)), (25, 150))
        self.screen.blit(self.font.render(steps_text, True, (150, 150, 150)), (25, 170))
        self.screen.blit(self.font.render(ap_text, True, (0, 255, 128) if "ACTIVE" in ap_text else (255, 165, 0)) , (25, 190))

    def render_frame(self, universe, future_orbit_points, ship, sim_speed, sub_steps, sim_datetime, ap_status="INACTIVE"):
        """Assembles and displays frame"""
        self.screen.fill((5, 5, 12))

        # predicted path
        if len(future_orbit_points) > 1:
                    pixel_prediction = []
                    for fx, fy in future_orbit_points:
                        px = int(fx * self.zoom_scale + self.camera_offset_x)
                        py = int(fy * self.zoom_scale + self.camera_offset_y)
                        pixel_prediction.append((px, py))
                    if len(pixel_prediction) > 1:

                        pygame.draw.lines(self.screen, (255, 255, 0), False, pixel_prediction, 1)

        for body in universe:
            self.draw_body(body)

        if self.hud_mode:
            self.draw_hud(ship, sim_speed, sub_steps, sim_datetime, ap_status)

        # pygame uses "double buffering", which draws to a hidden, background canvas initially
        # this line "flips" that to the display
        pygame.display.flip()