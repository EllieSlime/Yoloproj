from ultralytics import YOLO
import cv2
import numpy as np
import time
import math
from collections import deque

# ============================================================
# ВВОД КЛАВИШ
# ============================================================
try:
    import pydirectinput

    pydirectinput.FAILSAFE = False
    pydirectinput.PAUSE = 0
    USE_PYDIRECTINPUT = True
except ImportError:
    from pynput.keyboard import Controller as KeyboardController, Key

    keyboard_controller = KeyboardController()
    USE_PYDIRECTINPUT = False


# ============================================================
# МОДЕЛЬ И ВИДЕО
# ============================================================
model = YOLO("yolo11n-pose.pt")

CONFIDENCE_THRESHOLD = 0.35
CAMERA_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

FLIP_FRAME_HORIZONTALLY = True

# Если наклон корпуса работает наоборот, поменяй на False/True.
INVERT_LEAN_DIRECTION = False

# ============================================================
# ДВА ИГРОКА / ДВЕ ПОЛОВИНЫ ЭКРАНА
# ============================================================
# False:
#   левая половина кадра  -> Player 1
#   правая половина кадра -> Player 2
#
# True:
#   левая половина кадра  -> Player 2
#   правая половина кадра -> Player 1
REVERSE_PLAYER_SIDES = False

# Мёртвая зона около центра кадра.
# Помогает не дёргать назначение, если человек стоит ровно на границе.
CENTER_DEAD_ZONE_PX = 40

# Если в одной половине несколько людей, берём самого крупного.
MAX_PLAYERS = 2


# ============================================================
# НАСТРОЙКИ КЛАВИШ
# ============================================================
# Player 1 — твоя текущая раскладка Kega Fusion:
# Up    -> w
# Down  -> s
# Left  -> a
# Right -> d
# A     -> j
# B     -> k
# C     -> l
# X     -> u
# Y     -> i
# Z     -> o
# Start -> Enter

P1_KEYS = {
    "up": "w",
    "down": "s",
    "left": "a",
    "right": "d",
    "a": "j",
    "b": "k",
    "c": "l",
    "x": "u",
    "y": "i",
    "z": "o",
    "start": "enter",
}

# Player 2 — пример.
# Эти клавиши нужно отдельно назначить во втором контроллере Kega Fusion.
#
# В Kega Fusion:
# Options -> Controllers -> Port 2 / Player 2
#
# Пример:
# Up    -> Arrow Up
# Down  -> Arrow Down
# Left  -> Arrow Left
# Right -> Arrow Right
# A     -> num1
# B     -> num2
# C     -> num3
# X     -> num4
# Y     -> num5
# Z     -> num6
# Start -> num0

P2_KEYS = {
    # Направления
    "up": "1",
    "down": "2",
    "left": "3",
    "right": "4",

    # Кнопки Mega Drive / Genesis
    "a": "5",
    "b": "6",
    "c": "7",
    "x": "8",
    "y": "9",
    "z": "0",

    # Start
    "start": "=",
}

# Действия
PUNCH_BUTTON = "a"
KICK_BUTTON = "x"
JUMP_BUTTON = "up"
CROUCH_BUTTON = "down"

# Длительности коротких нажатий
PUNCH_TAP_DURATION = 0.08
KICK_TAP_DURATION = 0.08
JUMP_TAP_DURATION = 0.07

# Кулдаун коротких действий: удар рукой, удар ногой, прыжок
ACTION_LOCK_TIME = 0.10


# ============================================================
# ПАРАМЕТРЫ ЖЕСТОВ
# ============================================================
# Удар рукой
PUNCH_FORWARD_THRESHOLD = 65
PUNCH_BACK_THRESHOLD = 35
PUNCH_RETURN_LIMIT = 35
PUNCH_MAX_TIME = 1.4
PUNCH_START_DELTA = 10
PUNCH_CONFIRM_FRAMES = 2

# Удар ногой
KICK_FORWARD_THRESHOLD = 70
KICK_BACK_THRESHOLD = 45
KICK_RETURN_LIMIT = 28
KICK_MAX_TIME = 1.2
KICK_START_DELTA = 10
KICK_CONFIRM_FRAMES = 2

# Прыжок
JUMP_FORWARD_THRESHOLD = 35
JUMP_BACK_THRESHOLD = 20
JUMP_RETURN_LIMIT = 20
JUMP_MAX_TIME = 1.0
JUMP_START_DELTA = 8
JUMP_CONFIRM_FRAMES = 2


# ============================================================
# НАКЛОН КОРПУСА ДЛЯ ДВИЖЕНИЯ
# ============================================================
LEAN_START_ANGLE_DEG = 10.0
LEAN_STOP_ANGLE_DEG = 5.0
LEAN_CONFIRM_FRAMES = 3
LEAN_SMOOTHING_FRAMES = 5

TORSO_POINT_CONFIDENCE = 0.35


# ============================================================
# ПРИСЕДАНИЕ ПО ВЫСОТЕ ГОЛОВЫ
# ============================================================
HEAD_POINT_CONFIDENCE = 0.35
HEAD_SMOOTHING_FRAMES = 5

CROUCH_CALIBRATION_TIME = 1.5
CROUCH_START_OFFSET_PX = 75
CROUCH_STOP_OFFSET_PX = 40
CROUCH_CONFIRM_FRAMES = 3
CROUCH_BASELINE_UPDATE_SPEED = 0.01


# ============================================================
# КЛЮЧЕВЫЕ ТОЧКИ COCO
# ============================================================
NOSE = 0
LEFT_EYE = 1
RIGHT_EYE = 2
LEFT_EAR = 3
RIGHT_EAR = 4
LEFT_SHOULDER = 5
RIGHT_SHOULDER = 6
LEFT_ELBOW = 7
RIGHT_ELBOW = 8
LEFT_WRIST = 9
RIGHT_WRIST = 10
LEFT_HIP = 11
RIGHT_HIP = 12
LEFT_KNEE = 13
RIGHT_KNEE = 14
LEFT_ANKLE = 15
RIGHT_ANKLE = 16


# ============================================================
# УПРАВЛЕНИЕ КЛАВИШАМИ
# ============================================================
class InputController:
    def __init__(self):
        self.held_keys = set()

    def _normalize_key_for_pynput(self, key):
        if USE_PYDIRECTINPUT:
            return key

        special_keys = {
            "enter": Key.enter,
            "up": Key.up,
            "down": Key.down,
            "left": Key.left,
            "right": Key.right,
            "space": Key.space,
            "shift": Key.shift,
            "ctrl": Key.ctrl,
            "alt": Key.alt,
            "esc": Key.esc,
        }

        if key in special_keys:
            return special_keys[key]

        # Для pynput num1/num2 могут не сработать как numpad.
        # Если используешь fallback на pynput, лучше назначить обычные буквы.
        return key

    def key_down(self, key: str):
        if key in self.held_keys:
            return

        if USE_PYDIRECTINPUT:
            pydirectinput.keyDown(key)
        else:
            keyboard_controller.press(self._normalize_key_for_pynput(key))

        self.held_keys.add(key)

    def key_up(self, key: str):
        if key not in self.held_keys:
            return

        if USE_PYDIRECTINPUT:
            pydirectinput.keyUp(key)
        else:
            keyboard_controller.release(self._normalize_key_for_pynput(key))

        self.held_keys.discard(key)

    def tap(self, key: str, duration: float = 0.05):
        was_held = key in self.held_keys

        if not was_held:
            self.key_down(key)

        time.sleep(duration)

        if not was_held:
            self.key_up(key)

    def release_all(self):
        for key in list(self.held_keys):
            self.key_up(key)


input_controller = InputController()


# ============================================================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# ============================================================
def mean_or_none(values):
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    return float(np.mean(vals))


def get_point(person_xy, conf, idx, thr=0.4):
    if idx >= len(person_xy):
        return None

    if conf[idx] > thr:
        return float(person_xy[idx][0]), float(person_xy[idx][1])

    return None


def get_person_points(person_xy, conf):
    return {
        "nose": get_point(person_xy, conf, NOSE, HEAD_POINT_CONFIDENCE),
        "leye": get_point(person_xy, conf, LEFT_EYE, HEAD_POINT_CONFIDENCE),
        "reye": get_point(person_xy, conf, RIGHT_EYE, HEAD_POINT_CONFIDENCE),
        "lear": get_point(person_xy, conf, LEFT_EAR, HEAD_POINT_CONFIDENCE),
        "rear": get_point(person_xy, conf, RIGHT_EAR, HEAD_POINT_CONFIDENCE),

        "rw": get_point(person_xy, conf, RIGHT_WRIST, 0.5),
        "lw": get_point(person_xy, conf, LEFT_WRIST, 0.5),

        "ra": get_point(person_xy, conf, RIGHT_ANKLE, 0.35),
        "la": get_point(person_xy, conf, LEFT_ANKLE, 0.35),

        "rs": get_point(person_xy, conf, RIGHT_SHOULDER, TORSO_POINT_CONFIDENCE),
        "ls": get_point(person_xy, conf, LEFT_SHOULDER, TORSO_POINT_CONFIDENCE),
        "rh": get_point(person_xy, conf, RIGHT_HIP, TORSO_POINT_CONFIDENCE),
        "lh": get_point(person_xy, conf, LEFT_HIP, TORSO_POINT_CONFIDENCE),
    }


def midpoint(p1, p2):
    if p1 is None or p2 is None:
        return None

    return (
        float((p1[0] + p2[0]) / 2.0),
        float((p1[1] + p2[1]) / 2.0),
    )


def average_points(points_list):
    xs = []
    ys = []

    for p in points_list:
        if p is not None:
            xs.append(p[0])
            ys.append(p[1])

    if not xs:
        return None

    return float(np.mean(xs)), float(np.mean(ys))


def torso_center(points):
    """
    Центр корпуса по плечам и бёдрам.
    Именно он используется для определения половины экрана.
    """
    return average_points([
        points.get("ls"),
        points.get("rs"),
        points.get("lh"),
        points.get("rh"),
    ])


def head_center(points):
    return average_points([
        points.get("nose"),
        points.get("leye"),
        points.get("reye"),
        points.get("lear"),
        points.get("rear"),
    ])


def calculate_torso_lean_angle(points):
    shoulder_mid = midpoint(points.get("ls"), points.get("rs"))
    hip_mid = midpoint(points.get("lh"), points.get("rh"))

    if shoulder_mid is None or hip_mid is None:
        return None

    dx = shoulder_mid[0] - hip_mid[0]
    dy = hip_mid[1] - shoulder_mid[1]

    if abs(dy) < 1:
        return None

    angle_rad = math.atan2(dx, dy)
    angle_deg = math.degrees(angle_rad)

    if INVERT_LEAN_DIRECTION:
        angle_deg *= -1

    return angle_deg


def calculate_box_area(box):
    x1, y1, x2, y2 = box
    return max(0, x2 - x1) * max(0, y2 - y1)


def detect_side_by_torso_x(torso_x, frame_width):
    """
    Возвращает:
    - "left_half"
    - "right_half"
    - None, если человек в мёртвой зоне около центра.
    """
    if torso_x is None:
        return None

    center_x = frame_width / 2.0
    half_dead_zone = CENTER_DEAD_ZONE_PX / 2.0

    if torso_x < center_x - half_dead_zone:
        return "left_half"

    if torso_x > center_x + half_dead_zone:
        return "right_half"

    return None


def slot_for_side(side):
    """
    Назначает половину экрана на игрока.
    """
    if not REVERSE_PLAYER_SIDES:
        if side == "left_half":
            return "P1"
        if side == "right_half":
            return "P2"
    else:
        if side == "left_half":
            return "P2"
        if side == "right_half":
            return "P1"

    return None


def draw_split_screen(frame):
    h, w = frame.shape[:2]
    center_x = w // 2

    cv2.line(frame, (center_x, 0), (center_x, h), (255, 255, 255), 2)

    dz = CENTER_DEAD_ZONE_PX // 2
    cv2.line(frame, (center_x - dz, 0), (center_x - dz, h), (100, 100, 100), 1)
    cv2.line(frame, (center_x + dz, 0), (center_x + dz, h), (100, 100, 100), 1)

    if not REVERSE_PLAYER_SIDES:
        left_label = "LEFT HALF -> P1"
        right_label = "RIGHT HALF -> P2"
    else:
        left_label = "LEFT HALF -> P2"
        right_label = "RIGHT HALF -> P1"

    cv2.putText(
        frame,
        left_label,
        (20, h - 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
    )

    cv2.putText(
        frame,
        right_label,
        (center_x + 20, h - 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
    )


def draw_person_assignment(frame, person_data):
    torso = person_data.get("torso")
    slot = person_data.get("slot")
    side = person_data.get("side")

    if torso is None:
        return

    x, y = map(int, torso)

    if slot == "P1":
        color = (0, 255, 255)
    elif slot == "P2":
        color = (255, 200, 0)
    else:
        color = (180, 180, 180)

    cv2.circle(frame, (x, y), 9, color, -1)

    text = f"{slot or 'NONE'} / {side or 'CENTER'}"
    cv2.putText(
        frame,
        text,
        (x + 10, y - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        color,
        2,
    )


def draw_torso_debug(frame, points, lean_angle, origin_x, origin_y, label, color):
    shoulder_mid = midpoint(points.get("ls"), points.get("rs"))
    hip_mid = midpoint(points.get("lh"), points.get("rh"))

    if shoulder_mid is not None and hip_mid is not None:
        sx, sy = map(int, shoulder_mid)
        hx, hy = map(int, hip_mid)

        cv2.line(frame, (hx, hy), (sx, sy), color, 3)
        cv2.circle(frame, (sx, sy), 6, color, -1)
        cv2.circle(frame, (hx, hy), 6, color, -1)

    if lean_angle is not None:
        cv2.putText(
            frame,
            f"{label} LEAN: {lean_angle:+.1f} deg",
            (origin_x, origin_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            color,
            2,
        )


def draw_crouch_debug(frame, head, head_y, baseline_y, crouch_offset, origin_x, origin_y, label, color):
    if head is not None:
        hx, hy = map(int, head)
        cv2.circle(frame, (hx, hy), 7, color, -1)

    if head_y is not None:
        cv2.putText(
            frame,
            f"{label} HEAD Y: {head_y:.1f}",
            (origin_x, origin_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
        )

    if baseline_y is not None:
        cv2.putText(
            frame,
            f"{label} STAND Y: {baseline_y:.1f}",
            (origin_x, origin_y + 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
        )

    if crouch_offset is not None:
        cv2.putText(
            frame,
            f"{label} CROUCH OFFSET: {crouch_offset:+.1f}px",
            (origin_x, origin_y + 56),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
        )


# ============================================================
# ДЕТЕКТОР СВАЙП-ЖЕСТОВ
# ============================================================
class SwipeGestureDetector:
    def __init__(
        self,
        name,
        forward_threshold,
        back_threshold,
        return_limit,
        max_time,
        start_delta,
        confirm_frames,
    ):
        self.name = name
        self.forward_threshold = forward_threshold
        self.back_threshold = back_threshold
        self.return_limit = return_limit
        self.max_time = max_time
        self.start_delta = start_delta
        self.confirm_frames = confirm_frames
        self.reset()

    def reset(self):
        self.state = "IDLE"
        self.start_time = 0.0
        self.start_value = None
        self.peak_progress = 0.0
        self.direction = 0
        self.same_dir_count = 0
        self.prev_value = None

    def update(self, value, now):
        if value is None:
            return False, None

        if self.prev_value is None:
            self.prev_value = value
            return False, None

        dx = value - self.prev_value

        if abs(dx) > self.start_delta:
            current_dir = 1 if dx > 0 else -1

            if self.direction == 0:
                self.direction = current_dir
                self.same_dir_count = 1
            elif current_dir == self.direction:
                self.same_dir_count += 1
            else:
                self.direction = current_dir
                self.same_dir_count = 1
        else:
            self.same_dir_count = 0

        triggered = False
        trigger_dir = None

        if self.state == "IDLE":
            if self.same_dir_count >= self.confirm_frames:
                self.state = "FORWARD"
                self.start_time = now
                self.start_value = value
                self.peak_progress = 0.0

        elif self.state == "FORWARD":
            progress = self.direction * (value - self.start_value)

            if progress > self.peak_progress:
                self.peak_progress = progress

            if self.peak_progress >= self.forward_threshold:
                self.state = "BACK"

            if now - self.start_time > self.max_time:
                self.reset()

        elif self.state == "BACK":
            progress = self.direction * (value - self.start_value)

            if (
                self.peak_progress >= self.forward_threshold
                and (self.peak_progress - progress) >= self.back_threshold
                and abs(value - self.start_value) <= self.return_limit
            ):
                triggered = True
                trigger_dir = self.direction
                self.reset()

            elif now - self.start_time > self.max_time:
                self.reset()

        self.prev_value = value
        return triggered, trigger_dir


# ============================================================
# ДЕТЕКТОР НАКЛОНА КОРПУСА
# ============================================================
class TorsoLeanMovementDetector:
    def __init__(
        self,
        start_angle_deg=10.0,
        stop_angle_deg=5.0,
        confirm_frames=3,
    ):
        self.start_angle_deg = start_angle_deg
        self.stop_angle_deg = stop_angle_deg
        self.confirm_frames = confirm_frames

        self.current_direction = None
        self.candidate_direction = None
        self.candidate_count = 0

    def reset(self):
        self.current_direction = None
        self.candidate_direction = None
        self.candidate_count = 0

    def update(self, angle_deg):
        if angle_deg is None:
            self.reset()
            return None

        abs_angle = abs(angle_deg)

        if self.current_direction is not None:
            if abs_angle < self.stop_angle_deg:
                self.reset()
                return None

            new_direction = "right" if angle_deg > 0 else "left"

            if new_direction != self.current_direction and abs_angle >= self.start_angle_deg:
                self.current_direction = new_direction

            return self.current_direction

        if abs_angle >= self.start_angle_deg:
            new_direction = "right" if angle_deg > 0 else "left"

            if self.candidate_direction == new_direction:
                self.candidate_count += 1
            else:
                self.candidate_direction = new_direction
                self.candidate_count = 1

            if self.candidate_count >= self.confirm_frames:
                self.current_direction = new_direction
                return self.current_direction

        else:
            self.candidate_direction = None
            self.candidate_count = 0

        return None


# ============================================================
# ДЕТЕКТОР ПРИСЕДАНИЯ
# ============================================================
class HeadHeightCrouchDetector:
    def __init__(
        self,
        calibration_time=1.5,
        start_offset_px=75,
        stop_offset_px=40,
        confirm_frames=3,
        baseline_update_speed=0.01,
    ):
        self.calibration_time = calibration_time
        self.start_offset_px = start_offset_px
        self.stop_offset_px = stop_offset_px
        self.confirm_frames = confirm_frames
        self.baseline_update_speed = baseline_update_speed

        self.program_start_time = time.time()
        self.baseline_head_y = None

        self.is_crouching = False
        self.candidate_count = 0
        self.last_offset = None

    def reset_state_only(self):
        self.is_crouching = False
        self.candidate_count = 0
        self.last_offset = None

    def update(self, head_y, now):
        if head_y is None:
            self.reset_state_only()
            return False

        if self.baseline_head_y is None:
            self.baseline_head_y = head_y
            self.last_offset = 0.0
            return False

        if now - self.program_start_time <= self.calibration_time:
            self.baseline_head_y = 0.9 * self.baseline_head_y + 0.1 * head_y
            self.last_offset = head_y - self.baseline_head_y
            return False

        offset = head_y - self.baseline_head_y
        self.last_offset = offset

        if self.is_crouching:
            if offset <= self.stop_offset_px:
                self.is_crouching = False
                self.candidate_count = 0

            return self.is_crouching

        if offset >= self.start_offset_px:
            self.candidate_count += 1

            if self.candidate_count >= self.confirm_frames:
                self.is_crouching = True
                return True
        else:
            self.candidate_count = 0

            self.baseline_head_y = (
                (1.0 - self.baseline_update_speed) * self.baseline_head_y
                + self.baseline_update_speed * head_y
            )

        return self.is_crouching


# ============================================================
# СОСТОЯНИЕ ОДНОГО ИГРОКА
# ============================================================
class PlayerState:
    def __init__(self, name, keymap, color):
        self.name = name
        self.keymap = keymap
        self.color = color

        self.right_wrist_history = deque(maxlen=3)
        self.left_wrist_history = deque(maxlen=3)
        self.ankle_history = deque(maxlen=3)
        self.torso_y_history = deque(maxlen=3)
        self.lean_angle_history = deque(maxlen=LEAN_SMOOTHING_FRAMES)
        self.head_y_history = deque(maxlen=HEAD_SMOOTHING_FRAMES)

        self.punch_detector_right = SwipeGestureDetector(
            f"{name}_punch_right",
            PUNCH_FORWARD_THRESHOLD,
            PUNCH_BACK_THRESHOLD,
            PUNCH_RETURN_LIMIT,
            PUNCH_MAX_TIME,
            PUNCH_START_DELTA,
            PUNCH_CONFIRM_FRAMES,
        )

        self.punch_detector_left = SwipeGestureDetector(
            f"{name}_punch_left",
            PUNCH_FORWARD_THRESHOLD,
            PUNCH_BACK_THRESHOLD,
            PUNCH_RETURN_LIMIT,
            PUNCH_MAX_TIME,
            PUNCH_START_DELTA,
            PUNCH_CONFIRM_FRAMES,
        )

        self.kick_detector = SwipeGestureDetector(
            f"{name}_kick",
            KICK_FORWARD_THRESHOLD,
            KICK_BACK_THRESHOLD,
            KICK_RETURN_LIMIT,
            KICK_MAX_TIME,
            KICK_START_DELTA,
            KICK_CONFIRM_FRAMES,
        )

        self.jump_detector = SwipeGestureDetector(
            f"{name}_jump",
            JUMP_FORWARD_THRESHOLD,
            JUMP_BACK_THRESHOLD,
            JUMP_RETURN_LIMIT,
            JUMP_MAX_TIME,
            JUMP_START_DELTA,
            JUMP_CONFIRM_FRAMES,
        )

        self.lean_movement_detector = TorsoLeanMovementDetector(
            start_angle_deg=LEAN_START_ANGLE_DEG,
            stop_angle_deg=LEAN_STOP_ANGLE_DEG,
            confirm_frames=LEAN_CONFIRM_FRAMES,
        )

        self.crouch_detector = HeadHeightCrouchDetector(
            calibration_time=CROUCH_CALIBRATION_TIME,
            start_offset_px=CROUCH_START_OFFSET_PX,
            stop_offset_px=CROUCH_STOP_OFFSET_PX,
            confirm_frames=CROUCH_CONFIRM_FRAMES,
            baseline_update_speed=CROUCH_BASELINE_UPDATE_SPEED,
        )

        self.action_lock_until = 0.0
        self.last_action_name = "-"
        self.current_move_direction = None
        self.current_crouch_state = False
        self.present_this_frame = False

    def key(self, action_name):
        return self.keymap[action_name]

    def release_continuous_actions(self):
        input_controller.key_up(self.key("left"))
        input_controller.key_up(self.key("right"))
        input_controller.key_up(self.key(CROUCH_BUTTON))

        self.current_move_direction = None
        self.current_crouch_state = False

    def reset_when_absent(self):
        self.release_continuous_actions()
        self.lean_movement_detector.reset()
        self.crouch_detector.reset_state_only()

    def process(self, points, now):
        self.present_this_frame = True

        action_detected = False
        lean_angle_smoothed = None
        desired_move_direction = None
        desired_crouch_state = False

        # ====================================================
        # СИГНАЛЫ ДЛЯ УДАРОВ
        # ====================================================
        if points["rw"] is not None:
            self.right_wrist_history.append(points["rw"][0])

        if points["lw"] is not None:
            self.left_wrist_history.append(points["lw"][0])

        foot_x_candidates = []

        if points["ra"] is not None:
            foot_x_candidates.append(points["ra"][0])

        if points["la"] is not None:
            foot_x_candidates.append(points["la"][0])

        if foot_x_candidates:
            self.ankle_history.append(float(np.mean(foot_x_candidates)))

        _, ty = torso_center(points)

        if ty is not None:
            self.torso_y_history.append(ty)

        right_wrist_x = mean_or_none(self.right_wrist_history)
        left_wrist_x = mean_or_none(self.left_wrist_history)
        ankle_x = mean_or_none(self.ankle_history)
        torso_y = mean_or_none(self.torso_y_history)

        jump_signal = -torso_y if torso_y is not None else None

        # ====================================================
        # НАКЛОН КОРПУСА ДЛЯ ДВИЖЕНИЯ
        # ====================================================
        raw_lean_angle = calculate_torso_lean_angle(points)

        if raw_lean_angle is not None:
            self.lean_angle_history.append(raw_lean_angle)

        lean_angle_smoothed = mean_or_none(self.lean_angle_history)
        desired_move_direction = self.lean_movement_detector.update(lean_angle_smoothed)

        # ====================================================
        # ПРИСЕДАНИЕ
        # ====================================================
        head = head_center(points)

        if head is not None:
            self.head_y_history.append(head[1])

        head_y_smoothed = mean_or_none(self.head_y_history)

        desired_crouch_state = self.crouch_detector.update(
            head_y_smoothed,
            now,
        )

        # ====================================================
        # ОБНОВЛЯЕМ ДЕТЕКТОРЫ ЖЕСТОВ
        # ====================================================
        punch_hit_right, _ = self.punch_detector_right.update(
            right_wrist_x,
            now,
        )

        punch_hit_left, _ = self.punch_detector_left.update(
            left_wrist_x,
            now,
        )

        kick_hit, _ = self.kick_detector.update(
            ankle_x,
            now,
        )

        jump_hit, _ = self.jump_detector.update(
            jump_signal,
            now,
        )

        punch_hit = punch_hit_right or punch_hit_left

        # ====================================================
        # ДВИЖЕНИЕ ПО НАКЛОНУ КОРПУСА
        # ====================================================
        if desired_move_direction != self.current_move_direction:
            if self.current_move_direction == "left":
                input_controller.key_up(self.key("left"))

            elif self.current_move_direction == "right":
                input_controller.key_up(self.key("right"))

            self.current_move_direction = desired_move_direction

            if self.current_move_direction == "left":
                input_controller.key_down(self.key("left"))
                self.last_action_name = "move left"

            elif self.current_move_direction == "right":
                input_controller.key_down(self.key("right"))
                self.last_action_name = "move right"

            else:
                self.last_action_name = "stop"

        # ====================================================
        # ПРИСЕДАНИЕ: УДЕРЖАНИЕ КЛАВИШИ ВНИЗ
        # ====================================================
        if desired_crouch_state != self.current_crouch_state:
            self.current_crouch_state = desired_crouch_state

            if self.current_crouch_state:
                input_controller.key_down(self.key(CROUCH_BUTTON))
                self.last_action_name = "crouch"
                print(f"{self.name}: ПРИСЕД! ({time.strftime('%H:%M:%S')})")
            else:
                input_controller.key_up(self.key(CROUCH_BUTTON))
                self.last_action_name = "stand"
                print(f"{self.name}: ВСТАЛ! ({time.strftime('%H:%M:%S')})")

        # ====================================================
        # КОРОТКИЕ ДЕЙСТВИЯ
        # ====================================================
        if now >= self.action_lock_until:
            if punch_hit:
                print(f"{self.name}: УДАР РУКОЙ! ({time.strftime('%H:%M:%S')})")
                input_controller.tap(self.key(PUNCH_BUTTON), PUNCH_TAP_DURATION)
                self.last_action_name = "punch"
                action_detected = True
                self.action_lock_until = now + ACTION_LOCK_TIME

            elif kick_hit:
                print(f"{self.name}: УДАР НОГОЙ! ({time.strftime('%H:%M:%S')})")
                input_controller.tap(self.key(KICK_BUTTON), KICK_TAP_DURATION)
                self.last_action_name = "kick"
                action_detected = True
                self.action_lock_until = now + ACTION_LOCK_TIME

            elif jump_hit:
                print(f"{self.name}: ПРЫЖОК! ({time.strftime('%H:%M:%S')})")
                input_controller.tap(self.key(JUMP_BUTTON), JUMP_TAP_DURATION)
                self.last_action_name = "jump"
                action_detected = True
                self.action_lock_until = now + ACTION_LOCK_TIME

        return {
            "action_detected": action_detected,
            "lean_angle": lean_angle_smoothed,
            "head": head,
            "head_y": head_y_smoothed,
            "baseline_head_y": self.crouch_detector.baseline_head_y,
            "crouch_offset": self.crouch_detector.last_offset,
            "move": self.current_move_direction,
            "crouch": self.current_crouch_state,
            "last": self.last_action_name,
        }


# ============================================================
# ИГРОКИ
# ============================================================
players = {
    "P1": PlayerState("P1", P1_KEYS, (0, 255, 255)),
    "P2": PlayerState("P2", P2_KEYS, (255, 200, 0)),
}


# ============================================================
# КАМЕРА
# ============================================================
cap = cv2.VideoCapture(CAMERA_INDEX)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

prev_frame_time = time.time()
actual_fps = 0.0

print("✅ Камера запущена.")
print()
print("Режим двух игроков:")
print("  левая/правая половина кадра назначается на P1/P2")
print("  половина определяется по центру туловища: плечи + бёдра")
print("  человек может перейти в другую половину и управлять другим персонажем")
print()
print("Назначение сторон:")
if not REVERSE_PLAYER_SIDES:
    print("  левая половина  -> P1")
    print("  правая половина -> P2")
else:
    print("  левая половина  -> P2")
    print("  правая половина -> P1")
print()
print("Жесты для каждого игрока:")
print("  любая рука вперед-назад  -> удар рукой")
print("  нога вперед-назад        -> удар ногой")
print("  корпус вверх-вниз        -> прыжок")
print("  наклон корпуса           -> движение влево/вправо")
print("  голова ниже обычного     -> присед")
print()
print(f"Калибровка приседа: первые {CROUCH_CALIBRATION_TIME} сек. стой прямо.")
print("Нажмите 'q' для выхода.\n")


try:
    while True:
        ret, frame = cap.read()

        if not ret:
            print("Не удалось получить кадр с камеры.")
            break

        if FLIP_FRAME_HORIZONTALLY:
            frame = cv2.flip(frame, 1)

        current_time = time.time()
        dt = current_time - prev_frame_time
        prev_frame_time = current_time

        if dt > 0:
            actual_fps = 1.0 / dt

        results = model(frame, conf=CONFIDENCE_THRESHOLD, verbose=False)
        result = results[0]
        annotated_frame = result.plot()

        frame_h, frame_w = frame.shape[:2]

        draw_split_screen(annotated_frame)

        # В начале каждого кадра считаем, что игроков не видно.
        for player in players.values():
            player.present_this_frame = False

        # ============================================================
        # СОБИРАЕМ ВСЕХ ЛЮДЕЙ И РАСКЛАДЫВАЕМ ПО ПОЛОВИНАМ
        # ============================================================
        candidates_by_slot = {
            "P1": [],
            "P2": [],
        }

        if result.keypoints is not None:
            xy_all = result.keypoints.xy.cpu().numpy()

            if result.keypoints.conf is not None:
                conf_all = result.keypoints.conf.cpu().numpy()
            else:
                conf_all = np.ones((len(xy_all), 17))

            boxes = None
            if result.boxes is not None and result.boxes.xyxy is not None:
                boxes = result.boxes.xyxy.cpu().numpy()

            for person_index in range(len(xy_all)):
                person_xy = xy_all[person_index]
                conf = conf_all[person_index]

                points = get_person_points(person_xy, conf)
                torso = torso_center(points)

                if torso is None:
                    continue

                torso_x, torso_y = torso

                side = detect_side_by_torso_x(torso_x, frame_w)
                slot = slot_for_side(side)

                area = 0.0
                if boxes is not None and person_index < len(boxes):
                    area = calculate_box_area(boxes[person_index])

                person_data = {
                    "index": person_index,
                    "points": points,
                    "torso": torso,
                    "side": side,
                    "slot": slot,
                    "area": area,
                }

                draw_person_assignment(annotated_frame, person_data)

                if slot in candidates_by_slot:
                    candidates_by_slot[slot].append(person_data)

        # ============================================================
        # В КАЖДОЙ ПОЛОВИНЕ БЕРЁМ САМОГО КРУПНОГО ЧЕЛОВЕКА
        # ============================================================
        selected_for_slot = {}

        for slot, candidates in candidates_by_slot.items():
            if not candidates:
                selected_for_slot[slot] = None
                continue

            candidates_sorted = sorted(
                candidates,
                key=lambda item: item["area"],
                reverse=True,
            )

            selected_for_slot[slot] = candidates_sorted[0]

        # ============================================================
        # ОБРАБАТЫВАЕМ КАЖДОГО ИГРОКА
        # ============================================================
        debug_results = {}

        for slot, player in players.items():
            selected = selected_for_slot.get(slot)

            if selected is None:
                player.reset_when_absent()
                debug_results[slot] = None
                continue

            points = selected["points"]
            debug = player.process(points, current_time)
            debug_results[slot] = {
                **debug,
                "points": points,
            }

        # ============================================================
        # ОТРИСОВКА DEBUG ПО ИГРОКАМ
        # ============================================================
        p1_debug = debug_results.get("P1")
        p2_debug = debug_results.get("P2")

        if p1_debug is not None:
            draw_torso_debug(
                annotated_frame,
                p1_debug["points"],
                p1_debug["lean_angle"],
                20,
                130,
                "P1",
                players["P1"].color,
            )

            draw_crouch_debug(
                annotated_frame,
                p1_debug["head"],
                p1_debug["head_y"],
                p1_debug["baseline_head_y"],
                p1_debug["crouch_offset"],
                20,
                215,
                "P1",
                players["P1"].color,
            )

        if p2_debug is not None:
            draw_torso_debug(
                annotated_frame,
                p2_debug["points"],
                p2_debug["lean_angle"],
                frame_w // 2 + 20,
                130,
                "P2",
                players["P2"].color,
            )

            draw_crouch_debug(
                annotated_frame,
                p2_debug["head"],
                p2_debug["head_y"],
                p2_debug["baseline_head_y"],
                p2_debug["crouch_offset"],
                frame_w // 2 + 20,
                215,
                "P2",
                players["P2"].color,
            )

        # ============================================================
        # ОБЩИЙ СТАТУС
        # ============================================================
        cv2.putText(
            annotated_frame,
            f"FPS: {actual_fps:.1f}",
            (20, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2,
        )

        p1_move = players["P1"].current_move_direction or "none"
        p2_move = players["P2"].current_move_direction or "none"

        p1_crouch = "yes" if players["P1"].current_crouch_state else "no"
        p2_crouch = "yes" if players["P2"].current_crouch_state else "no"

        cv2.putText(
            annotated_frame,
            f"P1 LAST: {players['P1'].last_action_name} | MOVE: {p1_move} | CROUCH: {p1_crouch}",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            players["P1"].color,
            2,
        )

        cv2.putText(
            annotated_frame,
            f"P2 LAST: {players['P2'].last_action_name} | MOVE: {p2_move} | CROUCH: {p2_crouch}",
            (frame_w // 2 + 20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            players["P2"].color,
            2,
        )

        if p1_debug is not None and p1_debug["action_detected"]:
            cv2.putText(
                annotated_frame,
                "P1 ACTION!",
                (20, 360),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.5,
                players["P1"].color,
                4,
            )

        if p2_debug is not None and p2_debug["action_detected"]:
            cv2.putText(
                annotated_frame,
                "P2 ACTION!",
                (frame_w // 2 + 20, 360),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.5,
                players["P2"].color,
                4,
            )

        cv2.imshow(
            "YOLO Pose — Kega Fusion Two Player Gesture Controller",
            annotated_frame,
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    input_controller.release_all()
    cap.release()
    cv2.destroyAllWindows()
    print("\nПрограмма завершена. Все клавиши отпущены.")
