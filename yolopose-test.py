from ultralytics import YOLO
import cv2
import numpy as np
import time
from collections import deque
from pynput.keyboard import Controller as KeyboardController

# =========================
# МОДЕЛЬ И ВИДЕО
# =========================
model = YOLO("yolo11n-pose.pt")

CONFIDENCE_THRESHOLD = 0.35
CAMERA_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

# =========================
# ПАРАМЕТРЫ ЖЕСТА
# =========================
FORWARD_THRESHOLD = 80      # px — насколько кисть должна уйти вперёд
BACK_THRESHOLD = 50         # px — насколько кисть должна вернуться назад от пика
RETURN_LIMIT = 25           # px — насколько близко к старту нужно вернуться
MAX_GESTURE_TIME = 1.2      # сек
COOLDOWN_TIME = 0.8

# Минимальная защита от шума
START_DELTA_THRESHOLD = 12   # px — маленькое движение не считаем стартом
CONFIRM_FRAMES = 2           # сколько кадров подряд движение должно сохраняться

# =========================
# НАСТРОЙКА КЛАВИШ ДЛЯ KEGA FUSION
# =========================
# Должны совпадать с тем, что ты назначишь в эмуляторе.
# По твоей заглушке:
#   KEY_A = low kick
#   KEY_B = high punch
#   KEY_C = block
#   KEY_X = high kick
#   KEY_Y = strong punch
#   KEY_Z = run/special
KEY_UP = 'w'
KEY_DOWN = 's'
KEY_LEFT = 'a'
KEY_RIGHT = 'd'
KEY_A = 'j'
KEY_B = 'k'
KEY_C = 'l'
KEY_X = 'u'
KEY_Y = 'i'
KEY_Z = 'o'
KEY_START = '\n'   # Enter

# Клавиша, которая будет нажиматься при распознанном ударе
ATTACK_KEY = KEY_Y

keyboard_controller = KeyboardController()

def tap(key, duration=0.03):
    """Короткое нажатие клавиши."""
    keyboard_controller.press(key)
    time.sleep(duration)
    keyboard_controller.release(key)

def trigger_attack():
    """Отправляет команду удара в эмулятор."""
    tap(ATTACK_KEY)

# =========================
# КЛЮЧЕВЫЕ ТОЧКИ
# =========================
RIGHT_WRIST = 10
RIGHT_ELBOW = 8
RIGHT_SHOULDER = 6

# =========================
# КАМЕРА
# =========================
cap = cv2.VideoCapture(CAMERA_INDEX)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

prev_wrist_x = None
last_hit_time = 0

# --- состояние жеста ---
state = "IDLE"
gesture_start_time = 0
start_x = None
peak_x = None

# Сглаживание по нескольким кадрам
wrist_history = deque(maxlen=3)
prev_smooth_x = None

# Подтверждение движения
same_dir_count = 0
gesture_direction = 0  # +1 вправо, -1 влево, 0 нет направления

print("✅ Камера запущена.")
print("Сделайте удар: рука вперед → затем назад.")
print("При срабатывании будет нажиматься клавиша удара в Kega Fusion.")
print("Нажмите 'q' для выхода.\n")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Не удалось получить кадр с камеры.")
        break

    results = model(frame, conf=CONFIDENCE_THRESHOLD, verbose=False)
    annotated_frame = results[0].plot()

    current_time = time.time()
    hit_detected = False

    for result in results:
        if result.keypoints is None or len(result.keypoints) == 0:
            continue

        kpts = result.keypoints
        xy = kpts.xy.cpu().numpy()

        if len(xy) == 0:
            continue

        person_xy = xy[0]
        conf = kpts.conf.cpu().numpy()[0] if kpts.conf is not None else np.ones(17)

        if (conf[RIGHT_WRIST] > 0.5 and
            conf[RIGHT_ELBOW] > 0.4 and
            conf[RIGHT_SHOULDER] > 0.4):

            wrist_x = float(person_xy[RIGHT_WRIST][0])

            # Сглаживание координаты кисти
            wrist_history.append(wrist_x)
            smooth_x = float(np.mean(wrist_history))

            if prev_smooth_x is not None:
                dx = smooth_x - prev_smooth_x

                # Подтверждаем направление движения по нескольким кадрам
                if abs(dx) > START_DELTA_THRESHOLD:
                    current_dir = 1 if dx > 0 else -1

                    if gesture_direction == 0:
                        gesture_direction = current_dir
                        same_dir_count = 1
                    elif current_dir == gesture_direction:
                        same_dir_count += 1
                    else:
                        gesture_direction = current_dir
                        same_dir_count = 1
                else:
                    same_dir_count = 0

                # --------- FSM ---------

                # 1. ОЖИДАНИЕ
                if state == "IDLE":
                    if same_dir_count >= CONFIRM_FRAMES:
                        state = "FORWARD"
                        gesture_start_time = current_time
                        start_x = smooth_x
                        peak_x = smooth_x

                # 2. ДВИЖЕНИЕ ВПЕРЁД
                elif state == "FORWARD":
                    if smooth_x > peak_x:
                        peak_x = smooth_x

                    if peak_x - start_x > FORWARD_THRESHOLD:
                        state = "BACK"

                    if current_time - gesture_start_time > MAX_GESTURE_TIME:
                        state = "IDLE"
                        same_dir_count = 0
                        gesture_direction = 0

                # 3. ВОЗВРАТ → УДАР
                elif state == "BACK":
                    if (peak_x - smooth_x > BACK_THRESHOLD and
                        abs(smooth_x - start_x) <= RETURN_LIMIT):

                        if (current_time - last_hit_time) > COOLDOWN_TIME:
                            print(f"УДАР! ({time.strftime('%H:%M:%S')})")
                            trigger_attack()
                            last_hit_time = current_time
                            hit_detected = True

                        state = "IDLE"
                        same_dir_count = 0
                        gesture_direction = 0

                    if current_time - gesture_start_time > MAX_GESTURE_TIME:
                        state = "IDLE"
                        same_dir_count = 0
                        gesture_direction = 0

            prev_smooth_x = smooth_x
            prev_wrist_x = wrist_x

    if hit_detected:
        cv2.putText(annotated_frame, "УДАР!", (50, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 2.5, (0, 0, 255), 5)

    cv2.putText(annotated_frame, f"STATE: {state}", (20, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

    fps_text = f"FPS: {int(cap.get(cv2.CAP_PROP_FPS)) if cap.get(cv2.CAP_PROP_FPS) > 0 else '—'}"
    cv2.putText(annotated_frame, fps_text, (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("YOLO Pose — Детектор удара + Kega Fusion input", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("\nПрограмма завершена.")
