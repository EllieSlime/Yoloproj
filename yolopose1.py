from ultralytics import YOLO
import cv2
import numpy as np
import time

# ========================= НАСТРОЙКИ =========================
model = YOLO("yolo11n-pose.pt")   # или "yolo11s-pose.pt" для лучшей точности

CONFIDENCE_THRESHOLD = 0.4
CAMERA_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

# Параметры удара (настрой под себя)
SPEED_THRESHOLD = 70          # минимальная скорость движения запястья (пикселей за кадр)
FORWARD_THRESHOLD = 35        # насколько сильно запястье приближается по "глубине"
COOLDOWN_TIME = 0.6           # секунд между ударами
MIN_ELBOW_ANGLE = 150         # минимальный угол в локте (почти прямая рука)

# Индексы ключевых точек
RIGHT_SHOULDER = 6
RIGHT_ELBOW = 8
RIGHT_WRIST = 10
# ============================================================

cap = cv2.VideoCapture(CAMERA_INDEX)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

prev_wrist = None          # будем хранить (x, y) предыдущего запястья
last_hit_time = 0

print("✅ Камера запущена.")
print("Делайте резкий **удар правой рукой вперёд** (к камере).")
print("Нажмите 'q' для выхода.\n")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Не удалось получить кадр.")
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

        # Проверяем уверенность в точках правой руки
        if (conf[RIGHT_WRIST] > 0.55 and 
            conf[RIGHT_ELBOW] > 0.45 and 
            conf[RIGHT_SHOULDER] > 0.45):

            wrist = person_xy[RIGHT_WRIST]      # [x, y]
            elbow = person_xy[RIGHT_ELBOW]
            shoulder = person_xy[RIGHT_SHOULDER]

            # === 1. Угол в локте (рука должна быть относительно прямой) ===
            def angle_between(p1, p2, p3):
                a = np.array(p1) - np.array(p2)
                b = np.array(p3) - np.array(p2)
                cos = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6)
                return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))

            elbow_angle = angle_between(shoulder, elbow, wrist)

            if prev_wrist is not None and elbow_angle > MIN_ELBOW_ANGLE:
                delta = wrist - prev_wrist          # [dx, dy]
                distance = np.linalg.norm(delta)    # скорость движения

                # "Глубина" удара: запястье приближается к центру кадра (примерно вперёд)
                # Можно улучшить, если добавить реальную глубину, но для начала используем это
                center_x = frame.shape[1] / 2
                forward_movement = abs(wrist[0] - center_x) < abs(prev_wrist[0] - center_x) + FORWARD_THRESHOLD

                if (distance > SPEED_THRESHOLD and 
                    forward_movement and 
                    (current_time - last_hit_time) > COOLDOWN_TIME):

                    print(f"УДАР! ({time.strftime('%H:%M:%S')})  Скорость: {distance:.1f}px  Угол: {elbow_angle:.0f}°")
                    last_hit_time = current_time
                    hit_detected = True

            prev_wrist = wrist.copy()

    # Визуализация
    if hit_detected:
        cv2.putText(annotated_frame, "УДАР!", (80, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 3.0, (0, 0, 255), 6)

    fps = cap.get(cv2.CAP_PROP_FPS)
    cv2.putText(annotated_frame, f"FPS: {int(fps) if fps > 0 else '—'}", (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("YOLO Pose — Улучшенное распознавание удара", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("\nПрограмма завершена.")