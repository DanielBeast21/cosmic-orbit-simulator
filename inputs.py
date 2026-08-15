"""
Centralizes all pygame input handling to remove the bulky logic from main.py.

Functions:
    - process_events(): main.py calls it once per frame and recieved what it needs to
    - get_manual_thrust(): same idea
"""

import pygame

SIM_SPEED_KEYS = {
    pygame.K_0: 0.1,
    pygame.K_1: 1.0,
    pygame.K_2: 5.0,
    pygame.K_3: 25.0,
    pygame.K_4: 50.0
}

CAMERA_TARGET_KEYS = {
    pygame.K_f: "Sat. A",
    pygame.K_e: "Earth",
    pygame.K_j: "Sun",
    pygame.K_m: "Mars"
}

class FrameInput:
    """Snapshot of everything that happened this frame."""
    
    def __init__(self):
        self.quit = False
        self.resize = None
        self.zoom_multiplier = None
        self.zoom_mouse_pos = None
        self.drag_delta = None
        self.sim_speed = None
        self.camera_target_name = None
        self.clear_camera_target = False
        self.toggle_hud = False
        self.autopilot_trigger = False
        self.autopilot_cancel = False

class InputManager:
    """Input states that presist across frames (currently just mouse-dragging)"""

    def __init__(self):
        self._is_dragging = False
        self._last_mouse_pos = (0, 0)
        self.sim_speed = 1.0

    def process_events(self, events):
        """Call once per frame"""

        frame = FrameInput()

        for event in events:
            if event.type == pygame.QUIT:
                frame.quit = True

            elif event.type == pygame.VIDEORESIZE:
                frame.resize = (event.w, event.h)

            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1:   # left click drag
                    self._is_dragging = True
                    self._last_mouse_pos = event.pos
                elif event.button == 4: # scroll up
                    frame.zoom_multiplier = 1.25
                    frame.zoom_mouse_pos = event.pos
                elif event.button == 5: # scroll down
                    frame.zoom_multiplier = 1 / 1.25
                    frame.zoom_mouse_pos = event.pos
                
            elif event.type == pygame.MOUSEBUTTONUP:
                if event.button == 1:
                    self._is_dragging = False
            
            elif event.type == pygame.MOUSEMOTION:
                if self._is_dragging:
                    mx, my = event.pos
                    frame.drag_delta = (mx - self._last_mouse_pos[0], my - self._last_mouse_pos[1])
                    self._last_mouse_pos = event.pos

            elif event.type == pygame.KEYDOWN:
                if event.key in SIM_SPEED_KEYS:
                    frame.sim_speed = SIM_SPEED_KEYS[event.key]
                elif event.key in CAMERA_TARGET_KEYS:
                    frame.camera_target_name = CAMERA_TARGET_KEYS[event.key]
                
                elif event.key == pygame.K_h:
                    frame.toggle_hud = True
                elif event.key == pygame.K_ESCAPE:
                    frame.clear_camera_target = True
                elif event.key == pygame.K_a:
                    frame.autopilot_trigger = True
                elif event.key == pygame.K_c:
                    frame.autopilot_cancel = True
                
        return frame

    def parse_inputs(self, events, camera):
        """Process all input for current frame and update frame"""

        frame = self.process_events(events)

        if frame.resize:
            camera.handle_resize(*frame.resize)

        if frame.drag_delta:
            dx, dy = frame.drag_delta
            camera.camera_offset_x += dx
            camera.camera_offset_y += dy

        if frame.sim_speed is not None:
            self.sim_speed = frame.sim_speed

        if frame.clear_camera_target:
            camera.camera_target = None

        if frame.toggle_hud:
            camera.hud_mode = not camera.hud_mode

        if frame.zoom_multiplier is not None:

            if frame.zoom_mouse_pos is not None and camera.camera_target is None:
                mx, my = frame.zoom_mouse_pos
                k = frame.zoom_multiplier
                camera.camera_offset_x = mx - (mx - camera.camera_offset_x) * k
                camera.camera_offset_y = my - (my- camera.camera_offset_y) * k

            camera.zoom_scale *= frame.zoom_multiplier

        return frame

    @staticmethod
    def get_manual_thrust():
        """reads continuous key state for arrow key thrust controls,
        returns (tx, ty) vector for shuttle."""
        keys = pygame.key.get_pressed()
        tx = (1 if keys[pygame.K_RIGHT] else 0) - (1 if keys[pygame.K_LEFT] else 0)
        ty = (1 if keys[pygame.K_DOWN] else 0) - (1 if keys[pygame.K_UP] else 0)
        return float(tx), float(ty)