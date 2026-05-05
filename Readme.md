````markdown
# YOLO Pose Controller для Kega Fusion

Проект позволяет управлять персонажем в игре через движения тела с помощью камеры, YOLO Pose и эмуляции нажатий клавиш.

В репозитории уже находятся:

- `.exe` файл эмулятора **Kega Fusion**;
- образ игры;
- Python-скрипты для захвата движений:
  - `yolopose_1p.py` — режим одного игрока;
  - `yolopose_2p.py` — режим двух игроков.

---

## 1. Требования

Рекомендуемая система:

- Windows 10 / Windows 11;
- Python 3.10 или 3.11;
- веб-камера;
- установленный `pip`;
- желательно запускать через виртуальное окружение.

---

## 2. Создание виртуального окружения

Откройте терминал в папке проекта.

Пример, если проект лежит на рабочем столе:

```bash
cd desktop\yoloproj
````

Создайте виртуальное окружение:

```bash
python -m venv yolovenv
```

Активируйте окружение:

```bash
yolovenv\Scripts\activate
```

После активации в начале строки терминала должно появиться что-то вроде:

```bash
(yolovenv)
```

---

## 3. Установка зависимостей

Установите PyTorch CPU-версии:

```bash
pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cpu
```

Установите библиотеки для управления клавишами:

```bash
pip install pynput
pip install pydirectinput
```

Установите YOLO и OpenCV:

```bash
pip install ultralytics
pip install opencv-python
```

Итоговый список команд:

```bash
pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cpu
pip install pynput
pip install pydirectinput
pip install ultralytics
pip install opencv-python
```

---

## 4. Настройка Kega Fusion

Запустите `Kega Fusion` из `.exe` файла, который уже лежит в репозитории.

Затем откройте настройки контроллеров:

```text
Options -> Controllers
```

---

## 5. Настройка клавиш для Player 1

Для первого игрока назначьте следующие клавиши:

```text
Up    -> w
Down  -> s
Left  -> a
Right -> d
A     -> j
B     -> k
C     -> l
X     -> u
Y     -> i
Z     -> o
Start -> Enter
```

Эти клавиши соответствуют настройкам в коде:

```python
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
```

---

## 6. Настройка клавиш для Player 2

Для второго игрока используются клавиши верхнего цифрового ряда клавиатуры.

Назначьте в Kega Fusion для второго контроллера:

```text
Up    -> 1
Down  -> 2
Left  -> 3
Right -> 4
A     -> 5
B     -> 6
C     -> 7
X     -> 8
Y     -> 9
Z     -> 0
Start -> =
```

Эти клавиши соответствуют настройкам в коде:

```python
P2_KEYS = {
    "up": "1",
    "down": "2",
    "left": "3",
    "right": "4",

    "a": "5",
    "b": "6",
    "c": "7",
    "x": "8",
    "y": "9",
    "z": "0",

    "start": "=",
}
```

Если клавиша `=` плохо определяется в эмуляторе, можно заменить её в коде и настройках Kega Fusion на `-`.

Например:

```python
"start": "-"
```

---

## 7. Запуск игры

Откройте Kega Fusion и загрузите образ игры из репозитория.

Обычно это делается через меню:

```text
File -> Load Genesis / 32X ROM
```

Затем выберите файл образа игры.

---

## 8. Запуск программы захвата движений

Перед запуском убедитесь, что виртуальное окружение активировано:

```bash
cd desktop\yoloproj
yolovenv\Scripts\activate
```

---

### Режим одного игрока

```bash
python yolopose_1p.py
```

Или одной командой:

```bash
cd desktop\yoloproj && yolovenv\Scripts\activate && python yolopose_1p.py
```

---

### Режим двух игроков

```bash
python yolopose_2p.py
```

Или одной командой:

```bash
cd desktop\yoloproj && yolovenv\Scripts\activate && python yolopose_2p.py
```

---

## 9. Управление движениями

Программа использует камеру и определяет положение тела игрока.

Основные действия:

```text
Наклон корпуса влево/вправо -> движение персонажа
Опускание головы вниз       -> присед
Движение руки вперёд-назад  -> удар рукой
Движение ноги вперёд-назад  -> удар ногой
Движение корпуса вверх      -> прыжок
```

В режиме двух игроков экран камеры делится на две половины:

```text
Левая половина  -> Player 1
Правая половина -> Player 2
```

Если в коде включён реверс сторон, назначение будет обратным:

```python
REVERSE_PLAYER_SIDES = True
```

---

## 10. Зеркальное изображение камеры

Чтобы игрокам было удобнее ориентироваться, можно включить зеркальное отображение камеры.

В коде найдите параметр:

```python
FLIP_FRAME_HORIZONTALLY = False
```

И замените на:

```python
FLIP_FRAME_HORIZONTALLY = True
```

После этого изображение с камеры будет отображаться зеркально, и все вычисления тоже будут выполняться по зеркальному кадру.

---

## 11. Реверс направления наклонов

Если персонаж идёт не в ту сторону при наклоне корпуса, поменяйте параметр:

```python
INVERT_LEAN_DIRECTION = False
```

на:

```python
INVERT_LEAN_DIRECTION = True
```

Или наоборот.

---

## 12. Завершение программы

Чтобы закрыть окно захвата движений, нажмите:

```text
q
```

После выхода программа автоматически отпустит все зажатые клавиши.

---

## 13. Возможные проблемы

### Камера не запускается

Проверьте параметр:

```python
CAMERA_INDEX = 0
```

Если камера не определяется, попробуйте заменить на:

```python
CAMERA_INDEX = 1
```

или:

```python
CAMERA_INDEX = 2
```

---

### Kega Fusion не реагирует на клавиши

Проверьте:

1. Окно Kega Fusion должно быть активным.
2. Клавиши в Kega Fusion должны совпадать с клавишами в коде.
3. Лучше использовать `pydirectinput`, он уже устанавливается командой:

```bash
pip install pydirectinput
```

---

### Второй игрок не управляется

Проверьте, что в Kega Fusion настроен именно второй контроллер:

```text
Options -> Controllers -> Player 2 / Port 2
```

И что клавиши назначены так:

```text
Up    -> 1
Down  -> 2
Left  -> 3
Right -> 4
A     -> 5
B     -> 6
C     -> 7
X     -> 8
Y     -> 9
Z     -> 0
Start -> =
```

---

## 14. Быстрый старт

Полный пример запуска режима двух игроков:

```bash
cd desktop\yoloproj
yolovenv\Scripts\activate
python yolopose_2p.py
```

Или одной строкой:

```bash
cd desktop\yoloproj && yolovenv\Scripts\activate && python yolopose_2p.py
```

```
```
