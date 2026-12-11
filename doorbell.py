# Main doorbell program
# Normal use:   python3 doorbell.py
# Testing:      python3 doorbell.py kumail     (the person at the door is kumail)
#               python3 doorbell.py stranger   (the person at the door is not enrolled)
# The name you give is saved as the "truth" in results.csv so results.py can work out accuracy.
#
# Buttons:
#   Doorbell button (GPIO17) or SPACE  -> recognize who is at the door
#   Register button (GPIO23) or E      -> add a new face (yellow LED blinks while capturing)
import os
import sys
import csv
import time
from datetime import datetime
import cv2
import numpy as np
from common import load_models, Camera, find_face, get_embedding, load_known, match, THRESHOLD, FACES_DIR

LOG_FILE = "results.csv"
SHOW_SECONDS = 3
COOLDOWN = 2.0        # seconds; ignore extra presses so one press = one ring
REG_PHOTOS = 10       # photos taken when registering a new face
REG_TIMEOUT = 20      # give up registering after this many seconds

truth = ""
if len(sys.argv) > 1:
    truth = sys.argv[1].lower()

# ---------- GPIO setup (buttons, LEDs, buzzer) ----------
pressed = False
reg_pressed = False


def on_press():
    global pressed
    pressed = True


def on_reg_press():
    global reg_pressed
    reg_pressed = True


class ToneBuzzer:
    # passive buzzer: needs a PWM tone, plain on/off only gives a weak click
    def __init__(self, pin):
        from gpiozero import PWMOutputDevice
        self.pwm = PWMOutputDevice(pin, frequency=2000)

    def play(self, notes):
        # notes = list of (frequency_hz, on_seconds, off_seconds); plays in the background
        def run():
            for freq, on_t, off_t in notes:
                self.pwm.frequency = freq
                self.pwm.value = 0.5
                time.sleep(on_t)
                self.pwm.value = 0
                time.sleep(off_t)
        import threading
        threading.Thread(target=run, daemon=True).start()


has_gpio = False
try:
    from gpiozero import Button, LED
    button = Button(17)          # doorbell button: GPIO17, pin 11
    reg_button = Button(23)      # register button: GPIO23, pin 16
    green = LED(27)              # GPIO27, pin 13
    red = LED(22)                # GPIO22, pin 15
    yellow = LED(24)             # GPIO24, pin 18
    buzzer = ToneBuzzer(18)      # passive buzzer: GPIO18, pin 12
    button.when_pressed = on_press
    reg_button.when_pressed = on_reg_press
    has_gpio = True
    print("Buttons and LEDs ready")
except Exception:
    print("No GPIO found, use SPACE to ring and E to register")


def alert_known():
    if has_gpio:
        green.blink(on_time=SHOW_SECONDS, off_time=0, n=1)
        buzzer.play([(1568, 0.35, 0.05), (1245, 0.5, 0)])          # "ding-dong"


def alert_stranger():
    if has_gpio:
        red.blink(on_time=0.3, off_time=0.2, n=6)
        buzzer.play([(2800, 0.2, 0.1)] * 3)                         # 3 sharp alert beeps


def alert_no_face():
    if has_gpio:
        red.blink(on_time=0.1, off_time=0.1, n=3)


def start_register_lights():
    if has_gpio:
        green.off()
        red.off()
        yellow.blink(on_time=0.3, off_time=0.3)   # keeps blinking until we stop it


def register_done_lights():
    if has_gpio:
        yellow.off()
        green.blink(on_time=0.2, off_time=0.2, n=4)
        buzzer.play([(2093, 0.1, 0.05), (2637, 0.15, 0)])          # rising "saved" chirp


def register_failed_lights():
    if has_gpio:
        yellow.off()
        red.blink(on_time=0.2, off_time=0.2, n=4)


def next_name(known):
    # new faces get saved as person1, person2, ... (rename the file later if you want)
    i = 1
    while "person" + str(i) in known:
        i += 1
    return "person" + str(i)


# ---------- load everything ----------
detector, recognizer = load_models()
known = load_known()
if len(known) == 0:
    print("Nobody is registered yet. Press the register button (or E) to add a face.")
else:
    print("Known people:", ", ".join(known.keys()))

cam = Camera()
os.makedirs("snapshots", exist_ok=True)
os.makedirs(FACES_DIR, exist_ok=True)

if not os.path.exists(LOG_FILE):
    with open(LOG_FILE, "w", newline="") as f:
        csv.writer(f).writerow(["time", "truth", "prediction", "closest", "score",
                                "detect_ms", "recog_ms", "total_ms"])

print("Doorbell running. Ring = button/SPACE, Register = button/E, Quit = q")

mode = "doorbell"       # or "register"
message = ""
color = (255, 255, 255)
box = None
show_until = 0
last_ring = 0
ring_count = 0
reg_embs = []
reg_start = 0
reg_last = 0

# ---------- main loop ----------
while True:
    frame = cam.read()
    if frame is None:
        continue

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if key == ord(" "):
        pressed = True
    if key == ord("e"):
        reg_pressed = True

    # ---------- start registering ----------
    if reg_pressed and mode == "doorbell":
        mode = "register"
        reg_embs = []
        reg_start = time.time()
        reg_last = 0
        start_register_lights()
        print("Registering a new face... look at the camera")
    reg_pressed = False

    # ---------- registering mode ----------
    if mode == "register":
        pressed = False   # ignore the doorbell while registering
        face = find_face(detector, frame)
        box = None
        if face is not None:
            box = face[:4].astype(int)
            if time.time() - reg_last > 0.5:
                reg_embs.append(get_embedding(recognizer, frame, face))
                reg_last = time.time()

        if len(reg_embs) >= REG_PHOTOS:
            avg = np.mean(reg_embs, axis=0)
            avg = avg / np.linalg.norm(avg)
            closest, score = match(avg, known)
            if score >= THRESHOLD:
                # this face is already saved, don't make a duplicate
                message = "Already registered: " + closest
                print(message, "score:", round(score, 3))
            else:
                name = next_name(known)
                np.save(os.path.join(FACES_DIR, name + ".npy"), avg)
                known[name] = avg
                message = "Registered: " + name
                print(message)
            color = (0, 255, 0)
            register_done_lights()
            mode = "doorbell"
            last_ring = time.time()
            show_until = time.time() + SHOW_SECONDS
        elif time.time() - reg_start > REG_TIMEOUT:
            message = "No face found, try again"
            color = (0, 0, 255)
            print(message)
            register_failed_lights()
            mode = "doorbell"
            box = None
            show_until = time.time() + SHOW_SECONDS

    # ---------- doorbell mode ----------
    if pressed and time.time() - last_ring < COOLDOWN:
        pressed = False   # too soon after the last ring, ignore it

    if pressed:
        pressed = False
        last_ring = time.time()
        ring_count += 1
        t0 = time.time()
        face = find_face(detector, frame)
        t1 = time.time()

        if face is None:
            prediction = "no_face"
            closest = ""
            score = 0.0
            recog_ms = 0.0
            box = None
            message = "No face found"
            color = (0, 255, 255)
            alert_no_face()
        else:
            emb = get_embedding(recognizer, frame, face)
            closest, score = match(emb, known)
            recog_ms = (time.time() - t1) * 1000
            box = face[:4].astype(int)
            if score >= THRESHOLD:
                prediction = closest
                message = "Known: " + closest
                color = (0, 255, 0)
                alert_known()
            else:
                prediction = "stranger"
                message = "Stranger!"
                color = (0, 0, 255)
                alert_stranger()

        detect_ms = (t1 - t0) * 1000
        total_ms = (time.time() - t0) * 1000

        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")[:-3]
        cv2.imwrite("snapshots/" + stamp + "_" + prediction + ".jpg", frame)
        with open(LOG_FILE, "a", newline="") as f:
            csv.writer(f).writerow([stamp, truth, prediction, closest, round(score, 3),
                                    round(detect_ms, 1), round(recog_ms, 1), round(total_ms, 1)])

        print("Ring", ring_count, ":", prediction, "score:", round(score, 3), "time:", round(total_ms), "ms")
        show_until = time.time() + SHOW_SECONDS

    # ---------- draw the screen ----------
    display = frame.copy()
    if mode == "register":
        if box is not None:
            x, y, w, h = box
            cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 255), 3)
        text = "Registering... " + str(len(reg_embs)) + "/" + str(REG_PHOTOS)
        cv2.putText(display, text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 3)
    elif time.time() < show_until:
        if box is not None:
            x, y, w, h = box
            cv2.rectangle(display, (x, y), (x + w, y + h), color, 3)
        cv2.putText(display, message, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)
    else:
        cv2.putText(display, "Ring the doorbell", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    cv2.putText(display, "OFFLINE", (display.shape[1] - 140, display.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.imshow("Smart Doorbell", display)

cam.close()
cv2.destroyAllWindows()
