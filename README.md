# Offline Smart Doorbell

**ECE 535/635 Networked Embedded Systems Design, Fall 2026, UMass Amherst**
**Kumail Naqee (solo project)**

A face-recognition doorbell that runs completely offline on a Raspberry Pi 5. When someone presses the doorbell button, the Pi captures a photo, finds the face, and decides whether it is a known household member or a stranger, with no cloud and no internet connection. Results are shown with LEDs and a buzzer and logged locally.

![Prototype](docs/prototype.jpg)

---

## 1. Motivation

Most smart doorbells upload video of everyone who comes to the door to a cloud server for face recognition. That raises privacy concerns, needs a working internet connection, and adds delay. Edge devices like the Raspberry Pi are now powerful enough to run small neural networks locally. This project explores whether a low-cost doorbell can recognize visitors **entirely on the device**, keeping face images inside the home.

## 2. Design goals

- **Fully offline:** all detection, recognition, storage and alerts happen on the Pi; no network calls.
- **Real time:** a ring should be answered in well under a second.
- **Lightweight models:** small enough to run on a Raspberry Pi CPU (no GPU).
- **Simple enrollment:** add a new household member with a button, without a keyboard or app.
- **Clear feedback without a screen:** distinct LED colours and buzzer tones for known, stranger and no-face results.
- **Honest evaluation:** measure accuracy and speed, and find where the system fails.

## 3. Deliverables

- [x] Lightweight face detection and recognition model deployed on a Raspberry Pi 5
- [x] System that captures an image when someone rings and runs inference on the device
- [x] Alert mechanism: LEDs + buzzer, and every ring logged to a local file (`results.csv`) with a snapshot photo
- [x] Offline registration of new faces with a dedicated button (yellow LED while learning)
- [x] Evaluation: on-device timing plus a simulated image study (22,804 trials)
- [x] Code and live demonstration running inference on the Pi
- [ ] Optional "fun feature" (delivery-person detection): not built, listed as future work

## 4. System blocks

```
 [Doorbell button]      [Register button]
        |                      |
        v                      v
 +------------------------------------------------------------------+
 |                         Raspberry Pi 5                           |
 |                                                                  |
 |  Pi camera  -->  YuNet face     -->  Align face   -->  SFace     |
 |  640x480         detector            to 112x112        face code |
 |  frame           (box + 5                              (128      |
 |                  landmarks)                            numbers)  |
 |                                                           |      |
 |                                                           v      |
 |  Saved face codes  <-- register mode --  Cosine similarity match |
 |  (known_faces/)                          (threshold 0.363)       |
 |                                                           |      |
 |  Local log: results.csv + snapshots/  <-------------------+      |
 +------------------------------------------------------------------+
        |                    |                     |
        v                    v                     v
   Green LED +          Red LED +             Yellow LED
   "ding-dong"          3 beeps               (registering)
   (known)              (stranger)
```

**Pipeline for one ring:**
1. Button press triggers a capture from the Pi camera (640x480).
2. **YuNet** finds the face and 5 landmarks (both eyes, nose tip, mouth corners).
3. The face is rotated and cropped to 112x112 using the landmarks.
4. **SFace** turns the aligned face into a 128-number face code (embedding).
5. The code is compared with every saved face using cosine similarity. A score of 0.363 or higher means a known person.
6. LEDs and buzzer give the result; the ring is logged to `results.csv` with a snapshot.

## 5. Hardware requirements

| Part | Notes |
|---|---|
| Raspberry Pi 5 (4 GB) with active cooler and 27 W USB-C power supply | runs everything |
| microSD card, 32 GB+ | Raspberry Pi OS (64-bit) with desktop |
| Camera: OV5647 5MP Pi camera | connected to CAM/DISP 0 with a Pi 5 (22-pin to 15-pin) ribbon cable |
| 2 push buttons | doorbell (GPIO17, pin 11) and register (GPIO23, pin 16) |
| Green, red and yellow LEDs + three 220 ohm resistors | GPIO27 (pin 13), GPIO22 (pin 15), GPIO24 (pin 18) |
| Passive buzzer | GPIO18 (pin 12), driven with PWM tones |
| Breadboard and jumper wires | all components share the Pi's ground (pin 9 / 14) |

## 6. Software requirements

- Raspberry Pi OS (64-bit), Python 3
- OpenCV 4.10 (`opencv-python`), NumPy, picamera2, gpiozero, matplotlib
- Pretrained models from OpenCV Zoo (downloaded by `setup.sh`):
  - `face_detection_yunet_2023mar.onnx` (YuNet, ~0.23 MB)
  - `face_recognition_sface_2021dec.onnx` (SFace, ~38.7 MB)

### How to run

```bash
bash setup.sh                     # install packages and download models (once)
source venv/bin/activate          # every new terminal
python3 enroll.py kumail          # optional: register a person by name
python3 doorbell.py               # run the doorbell
python3 doorbell.py kumail        # test mode: log who is really at the door
python3 results.py                # accuracy and timing charts from results.csv
```

Keyboard fallbacks: SPACE = ring, E = register, Q = quit.

### Files

| File | Purpose |
|---|---|
| `common.py` | loads YuNet + SFace, camera wrapper, face detection, embedding and matching helpers |
| `enroll.py` | registers a named person from 10 photos |
| `doorbell.py` | main loop: buttons, register mode, LEDs, PWM buzzer, CSV log |
| `results.py` | turns the log into accuracy and timing numbers and charts |
| `setup.sh` | installs dependencies and downloads the models |
| `simulation/` | scripts for the simulated image study |
| `docs/` | demo-day slides and charts |

Face codes (`known_faces/`), snapshots and logs are personal data and are kept out of the repository (`.gitignore`).

## 7. Team members and responsibilities

This is a **solo project**, so every lead role is held by Kumail Naqee.

| Lead role | Member | Responsibilities |
|---|---|---|
| Setup | Kumail Naqee | Pi OS, camera, wiring buttons/LEDs/buzzer, environment |
| Software | Kumail Naqee | doorbell, enrollment and logging code |
| Networking | Kumail Naqee | deliberately offline design; local-only storage, no network calls |
| Algorithm design | Kumail Naqee | detection/recognition pipeline, matching threshold, register mode |
| Research | Kumail Naqee | model selection, evaluation, published model limits |
| Writing | Kumail Naqee | README, slides, demo presentation |

## 8. Project timeline

| When | Milestone |
|---|---|
| Early Oct | Choose project, research edge face recognition (MobileNet, YuNet, SFace) |
| Late Oct | Confirm hardware plan with TA, finalize parts list |
| Nov | Order hardware; write and test pipeline on a laptop webcam |
| Dec 8 | Pi setup, camera working, buttons/LEDs/buzzer wired and tested |
| Dec 8 to 9 | Register button + yellow LED, PWM buzzer tones, logging; evaluation and simulation study |
| Dec 10 | In-class demo and presentation |

## 9. Results

**Measured on the Raspberry Pi 5:** 70 to 136 ms from detection to alert per ring, fully offline.

**Simulated image tests (labelled as simulated; approved by the instructor).** The real YuNet + SFace models were run on 35 public face photos (11 people with 2 to 8 photos, 6 single-photo strangers) with simulated light, distance, blur, tilt, focus, hair and face coverings.

| Test | Result |
|---|---|
| Recognition vs. bad conditions at once (16,000 trials) | none 92%, one 49%, two 14%, three 3% |
| Wrong name given to a known visitor | 3 of 8,004 rings (0.04%) |
| Precision | 95.9% on clean images; 98.7% across the 16,000 harsh trials |
| Low light + blur | at 6% brightness: 92% when sharp, 33% with 4 px blur |
| Matching threshold | stranger false matches 2.3% at 0.363, 0.7% at 0.40 |
| Look-alikes | 29 of 30 stranger false matches were between similar-looking women |
| Eyes covered | face code changed 37% (mouth 6%, chin 2%) |
| Hair | fringe over the eyes: ~54% recognized; hair colour or outline change: no effect |

![Which parts of the face the model relies on](docs/eye_heatmap.png)

## 10. Limitations and future work

- Combined problems (low light, blur, distance, head tilt) sharply reduce recognition.
- Look-alike faces cause most false matches; a 0.40 threshold would reduce them.
- Strong reliance on the eyes: sunglasses or a fringe over the eyes hurt most.
- No liveness check yet, so a printed photo could probably fool it.
- I noticed missed eye landmarks in poor light, including on darker-skinned faces; this needs a larger, balanced dataset to test properly.
- Evaluation used a small public photo set, not real doorstep footage.
- Future work: IR lighting / NoIR camera, liveness detection with a second camera, INT8 quantized models, delivery-person detection, Pi Zero 2 W port.

## 11. References

1. A. G. Howard et al., "MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications," arXiv:1704.04861, 2017. https://arxiv.org/abs/1704.04861
2. W. Wu, H. Peng, S. Yu, "YuNet: A Tiny Millisecond-level Face Detector," Machine Intelligence Research, 2023. https://link.springer.com/10.1007/s11633-023-1423-y
3. Y. Zhong et al., "SFace: Sigmoid-Constrained Hypersphere Loss for Robust Face Recognition," IEEE Transactions on Image Processing, 2021.
4. OpenCV Zoo, YuNet and SFace model cards. https://github.com/opencv/opencv_zoo
5. P. Grother, M. Ngan, K. Hanaoka, "Face Recognition Vendor Test Part 3: Demographic Effects," NIST IR 8280, 2019. https://nvlpubs.nist.gov/nistpubs/ir/2019/NIST.IR.8280.pdf
6. M. Ngan, P. Grother, K. Hanaoka, "Ongoing FRVT Part 6A: Face recognition accuracy with masks using pre-COVID-19 algorithms," NIST IR 8311, 2020.

**Credits:** YuNet and SFace models from OpenCV Zoo (Apache 2.0). Test photos for the simulation from public test sets in the deepface, facenet-pytorch and OpenFace repositories.
