from ultralytics import YOLO
import cv2
import numpy as np
import time
import math
from collections import deque

# ============================================================
# ВВОД КЛАВИШ
# ============================================================
# Для Kega Fusion лучше pydirectinput.
# Если его нет — fallback на pynput.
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

# Если хочешь видеть себя как в зеркале, поставь True.
# Важно: детекция тоже будет идти по отражённому кадру.
FLIP_FRAME_HORIZONTALLY = False

# Если направление наклона окажется обратным,
# просто поменяй это значение на True.
INVERT_LEAN_DIRECTION = True


# ============================================================
# НАСТРОЙКИ ПЕРСОНАЖА / ЭМУЛЯТОРА
# ============================================================
# Kega Fusion:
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

KEY_UP = "w"
KEY_DOWN = "s"
KEY_LEFT = "a"
KEY_RIGHT = "d"
KEY_A = "j"
KEY_B = "k"
KEY_C = "l"
KEY_X = "u"
KEY_Y = "i"
KEY_Z = "o"
KEY_START = "enter"

# Назначение действий
PUNCH_KEY = KEY_A
KICK_KEY = KEY_X
JUMP_KEY = KEY_UP
CROUCH_KEY = KEY_DOWN

# Длительности коротких нажатий
PUNCH_TAP_DURATION = 0.08
KICK_TAP_DURATION = 0.08
JUMP_TAP_DURATION = 0.07

# Защита от слишком частых повторов ударов/прыжков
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
# Логика:
# - в начале программа запоминает обычную высоту головы стоя;
# - если голова опустилась ниже на CROUCH_START_OFFSET_PX пикселей,
#   зажимается клавиша вниз;
# - если голова поднялась обратно, клавиша вниз отпускается.

HEAD_POINT_CONFIDENCE = 0.35

HEAD_SMOOTHING_FRAMES = 5

CROUCH_CALIBRATION_TIME = 1.5
# Первые 1.5 секунды желательно стоять прямо.

CROUCH_START_OFFSET_PX = 75
# Насколько голова должна опуститься вниз, чтобы начался присед.
# Если присед срабатывает слишком легко — увеличь до 90-110.
# Если срабатывает слишком поздно — уменьши до 50-65.

CROUCH_STOP_OFFSET_PX = 40
# При каком возврате вверх присед отпускается.
# Значение должно быть меньше CROUCH_START_OFFSET_PX.

CROUCH_CONFIRM_FRAMES = 3
# Сколько кадров подряд нужно видеть присед,
# чтобы нажать вниз.

CROUCH_BASELINE_UPDATE_SPEED = 0.01
# Медленное обновление базовой высоты головы, пока человек не приседает.
# Если камера стоит стабильно, можно оставить как есть.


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

    def _normalize_key(self, key):
        if not USE_PYDIRECTINPUT and key == "enter":
            from pynput.keyboard import Key
            return Key.enter
        return key

    def key_down(self, key: str):
        if key in self.held_keys:
            return

        if USE_PYDIRECTINPUT:
            pydirectinput.keyDown(key)
        else:
            keyboard_controller.press(self._normalize_key(key))

        self.held_keys.add(key)

    def key_up(self, key: str):
        if key not in self.held_keys:
            return

        if USE_PYDIRECTINPUT:
            pydirectinput.keyUp(key)
        else:
            keyboard_controller.release(self._normalize_key(key))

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
    """
    Собирает основные точки, если они достаточно уверенные.
    """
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


def torso_center(points):
    """
    Центр корпуса по плечам и бёдрам.
    """
    xs = []
    ys = []

    for name in ["ls", "rs", "lh", "rh"]:
        p = points.get(name)
        if p is not None:
            xs.append(p[0])
            ys.append(p[1])

    if not xs:
        return None, None

    return float(np.mean(xs)), float(np.mean(ys))


def head_center(points):
    """
    Центр головы по носу, глазам и ушам.
    Для приседа нам важна в первую очередь координата Y.
    В OpenCV Y растёт вниз, поэтому:
    - голова ниже -> Y больше;
    - голова выше -> Y меньше.
    """
    xs = []
    ys = []

    for name in ["nose", "leye", "reye", "lear", "rear"]:
        p = points.get(name)
        if p is not None:
            xs.append(p[0])
            ys.append(p[1])

    if not xs:
        return None

    return float(np.mean(xs)), float(np.mean(ys))


def calculate_torso_lean_angle(points):
    """
    Возвращает угол наклона корпуса в градусах.

    angle > 0  -> корпус наклонён вправо
    angle < 0  -> корпус наклонён влево

    Используется линия от середины бёдер к середине плеч.
    """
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


def select_main_person_index(results_item):
    """
    Выбирает основного человека.
    Лучше брать не первого попавшегося, а самого крупного в кадре.
    """
    if results_item.keypoints is None:
        return None

    xy = results_item.keypoints.xy.cpu().numpy()

    if len(xy) == 0:
        return None

    if results_item.boxes is not None and results_item.boxes.xyxy is not None:
        boxes = results_item.boxes.xyxy.cpu().numpy()

        if len(boxes) == len(xy):
            areas = []

            for box in boxes:
                x1, y1, x2, y2 = box
                areas.append(max(0, x2 - x1) * max(0, y2 - y1))

            return int(np.argmax(areas))

    return 0


def draw_torso_debug(frame, points, lean_angle):
    """
    Рисует линию корпуса и угол наклона.
    """
    shoulder_mid = midpoint(points.get("ls"), points.get("rs"))
    hip_mid = midpoint(points.get("lh"), points.get("rh"))

    if shoulder_mid is not None and hip_mid is not None:
        sx, sy = map(int, shoulder_mid)
        hx, hy = map(int, hip_mid)

        cv2.line(frame, (hx, hy), (sx, sy), (255, 0, 255), 3)
        cv2.circle(frame, (sx, sy), 6, (255, 0, 255), -1)
        cv2.circle(frame, (hx, hy), 6, (255, 0, 255), -1)

    if lean_angle is not None:
        cv2.putText(
            frame,
            f"TORSO LEAN: {lean_angle:+.1f} deg",
            (20, 130),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 0, 255),
            2,
        )


def draw_crouch_debug(frame, head, head_y, baseline_y, crouch_offset):
    """
    Рисует точку головы и информацию о приседе.
    """
    if head is not None:
        hx, hy = map(int, head)
        cv2.circle(frame, (hx, hy), 8, (0, 165, 255), -1)

    if head_y is not None:
        cv2.putText(
            frame,
            f"HEAD Y: {head_y:.1f}",
            (20, 210),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 165, 255),
            2,
        )

    if baseline_y is not None:
        cv2.putText(
            frame,
            f"STAND HEAD Y: {baseline_y:.1f}",
            (20, 240),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 165, 255),
            2,
        )

    if crouch_offset is not None:
        cv2.putText(
            frame,
            f"CROUCH OFFSET: {crouch_offset:+.1f}px",
            (20, 270),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 165, 255),
            2,
        )


def release_continuous_actions():
    """
    Отпускает непрерывные действия: движение и присед.
    """
    input_controller.key_up(KEY_LEFT)
    input_controller.key_up(KEY_RIGHT)
    input_controller.key_up(CROUCH_KEY)


# ============================================================
# ДЕТЕКТОР СВАЙП-ЖЕСТОВ
# ============================================================
class SwipeGestureDetector:
    """
    Простая FSM:
    IDLE -> FORWARD -> BACK -> TRIGGER

    value: 1D сигнал.
    Например:
    - x кисти;
    - x стопы;
    - -y корпуса для прыжка.
    """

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
        """
        Возвращает:
        triggered: bool
        direction: +1 или -1
        """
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
    """
    Детектор движения по наклону корпуса.

    Возвращает:
    - "left"
    - "right"
    - None
    """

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
    """
    Детектор приседа по высоте головы.

    В OpenCV координата Y растёт вниз.
    Поэтому если человек приседает, голова опускается,
    а значение head_y становится больше.
    """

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
        """
        Сбрасывает текущее состояние, но не удаляет базовую высоту.
        """
        self.is_crouching = False
        self.candidate_count = 0
        self.last_offset = None

    def update(self, head_y, now):
        """
        Возвращает True, если человек в приседе.
        """
        if head_y is None:
            self.reset_state_only()
            return False

        # Первичная калибровка.
        if self.baseline_head_y is None:
            self.baseline_head_y = head_y
            self.last_offset = 0.0
            return False

        # В первые секунды аккуратно собираем базовую высоту стоя.
        if now - self.program_start_time <= self.calibration_time:
            self.baseline_head_y = 0.9 * self.baseline_head_y + 0.1 * head_y
            self.last_offset = head_y - self.baseline_head_y
            return False

        offset = head_y - self.baseline_head_y
        self.last_offset = offset

        if self.is_crouching:
            # Выходим из приседа, когда голова поднялась обратно.
            if offset <= self.stop_offset_px:
                self.is_crouching = False
                self.candidate_count = 0

            return self.is_crouching

        # Если не приседаем, проверяем уверенное опускание головы.
        if offset >= self.start_offset_px:
            self.candidate_count += 1

            if self.candidate_count >= self.confirm_frames:
                self.is_crouching = True
                return True
        else:
            self.candidate_count = 0

            # Если человек стоит, медленно подстраиваем базовую высоту.
            # Это помогает, если он чуть сдвинулся в кадре.
            self.baseline_head_y = (
                (1.0 - self.baseline_update_speed) * self.baseline_head_y
                + self.baseline_update_speed * head_y
            )

        return self.is_crouching


# ============================================================
# ДЕТЕКТОРЫ ЖЕСТОВ
# ============================================================
punch_detector_right = SwipeGestureDetector(
    "punch_right",
    PUNCH_FORWARD_THRESHOLD,
    PUNCH_BACK_THRESHOLD,
    PUNCH_RETURN_LIMIT,
    PUNCH_MAX_TIME,
    PUNCH_START_DELTA,
    PUNCH_CONFIRM_FRAMES,
)

punch_detector_left = SwipeGestureDetector(
    "punch_left",
    PUNCH_FORWARD_THRESHOLD,
    PUNCH_BACK_THRESHOLD,
    PUNCH_RETURN_LIMIT,
    PUNCH_MAX_TIME,
    PUNCH_START_DELTA,
    PUNCH_CONFIRM_FRAMES,
)

kick_detector = SwipeGestureDetector(
    "kick",
    KICK_FORWARD_THRESHOLD,
    KICK_BACK_THRESHOLD,
    KICK_RETURN_LIMIT,
    KICK_MAX_TIME,
    KICK_START_DELTA,
    KICK_CONFIRM_FRAMES,
)

jump_detector = SwipeGestureDetector(
    "jump",
    JUMP_FORWARD_THRESHOLD,
    JUMP_BACK_THRESHOLD,
    JUMP_RETURN_LIMIT,
    JUMP_MAX_TIME,
    JUMP_START_DELTA,
    JUMP_CONFIRM_FRAMES,
)

lean_movement_detector = TorsoLeanMovementDetector(
    start_angle_deg=LEAN_START_ANGLE_DEG,
    stop_angle_deg=LEAN_STOP_ANGLE_DEG,
    confirm_frames=LEAN_CONFIRM_FRAMES,
)

crouch_detector = HeadHeightCrouchDetector(
    calibration_time=CROUCH_CALIBRATION_TIME,
    start_offset_px=CROUCH_START_OFFSET_PX,
    stop_offset_px=CROUCH_STOP_OFFSET_PX,
    confirm_frames=CROUCH_CONFIRM_FRAMES,
    baseline_update_speed=CROUCH_BASELINE_UPDATE_SPEED,
)


# ============================================================
# КАМЕРА
# ============================================================
cap = cv2.VideoCapture(CAMERA_INDEX)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

# Сглаживание
right_wrist_history = deque(maxlen=3)
left_wrist_history = deque(maxlen=3)
ankle_history = deque(maxlen=3)
torso_y_history = deque(maxlen=3)
lean_angle_history = deque(maxlen=LEAN_SMOOTHING_FRAMES)
head_y_history = deque(maxlen=HEAD_SMOOTHING_FRAMES)

action_lock_until = 0.0
last_action_name = "-"
current_move_direction = None
current_crouch_state = False

prev_frame_time = time.time()
actual_fps = 0.0

print("✅ Камера запущена.")
print("Жесты:")
print("  любая рука вперед-назад  -> удар рукой")
print("  нога вперед-назад        -> удар ногой")
print("  корпус вверх-вниз        -> прыжок")
print("  наклон корпуса влево     -> движение влево")
print("  наклон корпуса вправо    -> движение вправо")
print("  голова ниже обычного     -> присед / клавиша вниз")
print("  корпус ровно             -> остановка движения")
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

        action_detected = False
        lean_angle_smoothed = None
        desired_move_direction = None
        desired_crouch_state = False
        person_detected = False

        if result.keypoints is not None:
            xy = result.keypoints.xy.cpu().numpy()

            if len(xy) > 0:
                person_index = select_main_person_index(result)

                if person_index is not None:
                    person_detected = True
                    person_xy = xy[person_index]

                    if result.keypoints.conf is not None:
                        conf = result.keypoints.conf.cpu().numpy()[person_index]
                    else:
                        conf = np.ones(17)

                    pts = get_person_points(person_xy, conf)

                    # ====================================================
                    # СИГНАЛЫ ДЛЯ УДАРОВ
                    # ====================================================
                    if pts["rw"] is not None:
                        right_wrist_history.append(pts["rw"][0])

                    if pts["lw"] is not None:
                        left_wrist_history.append(pts["lw"][0])

                    foot_x_candidates = []

                    if pts["ra"] is not None:
                        foot_x_candidates.append(pts["ra"][0])

                    if pts["la"] is not None:
                        foot_x_candidates.append(pts["la"][0])

                    if foot_x_candidates:
                        ankle_history.append(float(np.mean(foot_x_candidates)))

                    tx, ty = torso_center(pts)

                    if ty is not None:
                        torso_y_history.append(ty)

                    right_wrist_x = mean_or_none(right_wrist_history)
                    left_wrist_x = mean_or_none(left_wrist_history)
                    ankle_x = mean_or_none(ankle_history)
                    torso_y = mean_or_none(torso_y_history)

                    jump_signal = -torso_y if torso_y is not None else None

                    # ====================================================
                    # НАКЛОН КОРПУСА ДЛЯ ДВИЖЕНИЯ
                    # ====================================================
                    raw_lean_angle = calculate_torso_lean_angle(pts)

                    if raw_lean_angle is not None:
                        lean_angle_history.append(raw_lean_angle)

                    lean_angle_smoothed = mean_or_none(lean_angle_history)
                    desired_move_direction = lean_movement_detector.update(lean_angle_smoothed)

                    draw_torso_debug(annotated_frame, pts, lean_angle_smoothed)

                    # ====================================================
                    # ПРИСЕДАНИЕ ПО ВЫСОТЕ ГОЛОВЫ
                    # ====================================================
                    head = head_center(pts)

                    if head is not None:
                        head_y_history.append(head[1])

                    head_y_smoothed = mean_or_none(head_y_history)

                    desired_crouch_state = crouch_detector.update(
                        head_y_smoothed,
                        current_time,
                    )

                    draw_crouch_debug(
                        annotated_frame,
                        head,
                        head_y_smoothed,
                        crouch_detector.baseline_head_y,
                        crouch_detector.last_offset,
                    )

                    # ====================================================
                    # ОБНОВЛЯЕМ ДЕТЕКТОРЫ ЖЕСТОВ
                    # ====================================================
                    punch_hit_right, _ = punch_detector_right.update(
                        right_wrist_x,
                        current_time,
                    )

                    punch_hit_left, _ = punch_detector_left.update(
                        left_wrist_x,
                        current_time,
                    )

                    kick_hit, _ = kick_detector.update(
                        ankle_x,
                        current_time,
                    )

                    jump_hit, _ = jump_detector.update(
                        jump_signal,
                        current_time,
                    )

                    punch_hit = punch_hit_right or punch_hit_left

                    # ====================================================
                    # ДВИЖЕНИЕ ПО НАКЛОНУ КОРПУСА
                    # ====================================================
                    if desired_move_direction != current_move_direction:
                        if current_move_direction == "left":
                            input_controller.key_up(KEY_LEFT)

                        elif current_move_direction == "right":
                            input_controller.key_up(KEY_RIGHT)

                        current_move_direction = desired_move_direction

                        if current_move_direction == "left":
                            input_controller.key_down(KEY_LEFT)
                            last_action_name = "move left"

                        elif current_move_direction == "right":
                            input_controller.key_down(KEY_RIGHT)
                            last_action_name = "move right"

                        else:
                            last_action_name = "stop"

                    # ====================================================
                    # ПРИСЕДАНИЕ: УДЕРЖАНИЕ КЛАВИШИ ВНИЗ
                    # ====================================================
                    if desired_crouch_state != current_crouch_state:
                        current_crouch_state = desired_crouch_state

                        if current_crouch_state:
                            input_controller.key_down(CROUCH_KEY)
                            last_action_name = "crouch"
                            print(f"ПРИСЕД! ({time.strftime('%H:%M:%S')})")
                        else:
                            input_controller.key_up(CROUCH_KEY)
                            last_action_name = "stand"
                            print(f"ВСТАЛ! ({time.strftime('%H:%M:%S')})")

                    # ====================================================
                    # КОРОТКИЕ ДЕЙСТВИЯ: УДАРЫ И ПРЫЖОК
                    # ====================================================
                    if current_time >= action_lock_until:
                        if punch_hit:
                            print(f"УДАР РУКОЙ! ({time.strftime('%H:%M:%S')})")
                            input_controller.tap(PUNCH_KEY, PUNCH_TAP_DURATION)
                            last_action_name = "punch"
                            action_detected = True
                            action_lock_until = current_time + ACTION_LOCK_TIME

                        elif kick_hit:
                            print(f"УДАР НОГОЙ! ({time.strftime('%H:%M:%S')})")
                            input_controller.tap(KICK_KEY, KICK_TAP_DURATION)
                            last_action_name = "kick"
                            action_detected = True
                            action_lock_until = current_time + ACTION_LOCK_TIME

                        elif jump_hit:
                            print(f"ПРЫЖОК! ({time.strftime('%H:%M:%S')})")
                            input_controller.tap(JUMP_KEY, JUMP_TAP_DURATION)
                            last_action_name = "jump"
                            action_detected = True
                            action_lock_until = current_time + ACTION_LOCK_TIME

        # Если человек пропал из кадра — отпускаем непрерывные клавиши.
        if not person_detected:
            release_continuous_actions()
            current_move_direction = None
            current_crouch_state = False
            lean_movement_detector.reset()
            crouch_detector.reset_state_only()

        # ============================================================
        # ОТРИСОВКА СТАТУСА
        # ============================================================
        if action_detected:
            cv2.putText(
                annotated_frame,
                "ACTION!",
                (50, 330),
                cv2.FONT_HERSHEY_SIMPLEX,
                2.0,
                (0, 0, 255),
                5,
            )

        move_text = current_move_direction if current_move_direction is not None else "none"
        crouch_text = "yes" if current_crouch_state else "no"

        cv2.putText(
            annotated_frame,
            f"FPS: {actual_fps:.1f}",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
        )

        cv2.putText(
            annotated_frame,
            f"LAST: {last_action_name}",
            (20, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 0),
            2,
        )

        cv2.putText(
            annotated_frame,
            f"MOVE: {move_text}",
            (20, 170),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 200, 255),
            2,
        )

        cv2.putText(
            annotated_frame,
            f"CROUCH: {crouch_text}",
            (20, 300),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 165, 255),
            2,
        )

        cv2.imshow(
            "YOLO Pose — Kega Fusion Gesture Controller",
            annotated_frame,
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    input_controller.release_all()
    cap.release()
    cv2.destroyAllWindows()
    print("\nПрограмма завершена. Все клавиши отпущены.")
