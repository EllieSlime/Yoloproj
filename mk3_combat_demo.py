import time
import sys
from pynput import keyboard
from pynput.keyboard import Key, Controller as KeyboardController

# --------------------------------------------------------------
# Инициализация контроллера клавиатуры для симуляции нажатий
# --------------------------------------------------------------
keyboard_controller = KeyboardController()

# --------------------------------------------------------------
# НАСТРОЙКА: Клавиши, назначенные в эмуляторе (должны совпадать с вашими)
# --------------------------------------------------------------
KEY_UP = 'w'
KEY_DOWN = 's'
KEY_LEFT = 'a'
KEY_RIGHT = 'd'
KEY_A = 'j'      # Low Kick
KEY_B = 'k'      # High Punch
KEY_C = 'l'      # Block
KEY_X = 'u'      # High Kick
KEY_Y = 'i'      # Upper Punch / Strong Punch
KEY_Z = 'o'      # Run / Special
KEY_START = 'Enter'

# --------------------------------------------------------------
# Базовые функции нажатия
# --------------------------------------------------------------
def press(key):
    """Короткое нажатие (тап)"""
    keyboard_controller.press(key)
    time.sleep(0.03)
    keyboard_controller.release(key)

def hold(key, duration=0.1):
    """Зажатие клавиши"""
    keyboard_controller.press(key)
    time.sleep(duration)
    keyboard_controller.release(key)

# --------------------------------------------------------------
# Функции для отдельных действий (для удобства)
# --------------------------------------------------------------
def move_forward(): press(KEY_RIGHT)
def move_back(): press(KEY_LEFT)
def crouch(): press(KEY_DOWN)
def jump(): press(KEY_UP)

def high_punch(): press(KEY_Y)   # сильный удар рукой
def low_punch(): press(KEY_B)    # быстрый удар рукой
def high_kick(): press(KEY_X)    # сильный удар ногой
def low_kick(): press(KEY_A)     # быстрый удар ногой
def block(): press(KEY_C)
def run(): press(KEY_Z)

# --------------------------------------------------------------
# ДЕМО-КОМБО (последовательности)
# --------------------------------------------------------------
def combo_scorpion_spear():
    """Скорпион: вперед, вперед, сильный удар рукой (Y)"""
    print("🔥 Выполняется комбо: Spear (Скорпион)")
    move_forward()
    time.sleep(0.1)
    move_forward()
    time.sleep(0.1)
    high_punch()

def combo_uppercut():
    """Апперкот: вниз + сильный удар рукой (Y)"""
    print("💥 Апперкот!")
    hold(KEY_DOWN, 0.05)
    high_punch()

def combo_roundhouse():
    """Круговой удар ногой: назад + сильный удар ногой (X)"""
    print("🦵 Круговой удар!")
    hold(KEY_LEFT, 0.05)  # или KEY_RIGHT, в зависимости от стороны
    high_kick()

def combo_fast_attack():
    """Быстрая серия: low kick → high punch → block"""
    print("⚡ Быстрая атака (низкий удар, сильный удар, блок)")
    low_kick()
    time.sleep(0.2)
    high_punch()
    time.sleep(0.2)
    block()

def combo_run_and_uppercut():
    """Рывок + апперкот"""
    print("🏃 Рывок + апперкот")
    run()
    time.sleep(0.3)
    combo_uppercut()

def combo_spinning_attack():
    """Спецприём Sub-Zero: вниз-вперед-сильный удар рукой (пример)"""
    print("❄️ Ледяной шар (Sub-Zero) – вниз, вперёд, сильный удар рукой")
    hold(KEY_DOWN, 0.05)
    time.sleep(0.05)
    move_forward()
    time.sleep(0.05)
    high_punch()

def combo_jump_kick():
    """Прыжок + удар ногой"""
    print("🦶 Прыжок с ударом ногой")
    jump()
    time.sleep(0.2)
    high_kick()

# --------------------------------------------------------------
# СВЯЗКА: цифровые клавиши → комбо
# --------------------------------------------------------------
combos = {
    '1': combo_scorpion_spear,
    '2': combo_uppercut,
    '3': combo_roundhouse,
    '4': combo_fast_attack,
    '5': combo_run_and_uppercut,
    '6': combo_spinning_attack,
    '7': combo_jump_kick,
    # Можно добавить свои
}

# --------------------------------------------------------------
# СЛУШАТЕЛЬ КЛАВИАТУРЫ
# --------------------------------------------------------------
def on_press(key):
    try:
        # Проверяем, является ли нажатая клавиша цифрой
        if hasattr(key, 'char') and key.char in combos:
            combos[key.char]()  # вызываем нужное комбо
    except AttributeError:
        # Если нажата специальная клавиша (например, Escape)
        if key == Key.esc:
            print("\n🛑 Программа остановлена пользователем.")
            return False  # остановка слушателя

def start_listener():
    print("🎮 Демо-бот для Mortal Kombat 3 Ultimate запущен!")
    print("Нажмите цифры 1-7 для выполнения комбо:")
    print("  1 – Скорпион: Spear")
    print("  2 – Апперкот")
    print("  3 – Круговой удар ногой")
    print("  4 – Быстрая серия")
    print("  5 – Рывок + апперкот")
    print("  6 – Ледяной шар (пример Sub-Zero)")
    print("  7 – Прыжок + удар")
    print("Нажмите ESC для выхода.")
    print("---------------------------------------------------")

    # Запускаем слушатель в фоне
    with keyboard.Listener(on_press=on_press) as listener:
        listener.join()

# --------------------------------------------------------------
# ТОЧКА ВХОДА
# --------------------------------------------------------------
if __name__ == "__main__":
    try:
        start_listener()
    except KeyboardInterrupt:
        print("\n👋 Выход по Ctrl+C")
        sys.exit(0)
