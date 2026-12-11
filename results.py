# Reads results.csv and makes the numbers + charts for the poster
# Usage: python3 results.py
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import THRESHOLD

rows = []
no_face = 0
with open("results.csv") as f:
    for r in csv.DictReader(f):
        if r["truth"] == "":
            continue
        if r["prediction"] == "no_face":
            no_face += 1
            continue
        rows.append(r)

if len(rows) == 0:
    print("No test trials found. Run doorbell.py with a name, e.g. python3 doorbell.py kumail")
    exit()

known_rows = [r for r in rows if r["truth"] != "stranger"]
stranger_rows = [r for r in rows if r["truth"] == "stranger"]


def accuracy(trials, thresh):
    if len(trials) == 0:
        return 0.0
    correct = 0
    for r in trials:
        if float(r["score"]) >= thresh:
            pred = r["closest"]
        else:
            pred = "stranger"
        if pred == r["truth"]:
            correct += 1
    return 100.0 * correct / len(trials)


known_acc = accuracy(known_rows, THRESHOLD)
stranger_acc = accuracy(stranger_rows, THRESHOLD)
overall_acc = accuracy(rows, THRESHOLD)

detect = np.mean([float(r["detect_ms"]) for r in rows])
recog = np.mean([float(r["recog_ms"]) for r in rows])
total = np.mean([float(r["total_ms"]) for r in rows])

print("Trials:", len(rows), "(known:", len(known_rows), ", strangers:", len(stranger_rows), ")")
print("Presses with no face found:", no_face)
print("Known people recognized correctly:", round(known_acc, 1), "%")
print("Strangers flagged correctly:", round(stranger_acc, 1), "%")
print("Overall accuracy:", round(overall_acc, 1), "%")
print("Average time: detect", round(detect), "ms + recognize", round(recog), "ms = total", round(total), "ms")

# Chart 1: accuracy summary
plt.figure(figsize=(6, 4))
labels = ["Known people", "Strangers", "Overall"]
values = [known_acc, stranger_acc, overall_acc]
bars = plt.bar(labels, values, color=["#2e7d32", "#c62828", "#1565c0"])
for b, v in zip(bars, values):
    plt.text(b.get_x() + b.get_width() / 2, v + 1, str(round(v)) + "%", ha="center")
plt.ylim(0, 110)
plt.ylabel("Accuracy (%)")
plt.title("Offline recognition on Raspberry Pi (avg " + str(round(total)) + " ms per ring)")
plt.tight_layout()
plt.savefig("result_accuracy.png", dpi=200)

# Chart 2: what happens if we change the threshold
thresholds = np.arange(0.0, 0.81, 0.02)
plt.figure(figsize=(6, 4))
plt.plot(thresholds, [accuracy(known_rows, t) for t in thresholds], label="Known recognized", color="#2e7d32")
plt.plot(thresholds, [accuracy(stranger_rows, t) for t in thresholds], label="Strangers flagged", color="#c62828")
plt.axvline(THRESHOLD, color="gray", linestyle="--", label="Chosen threshold")
plt.xlabel("Similarity threshold")
plt.ylabel("Accuracy (%)")
plt.title("Threshold tradeoff")
plt.legend()
plt.tight_layout()
plt.savefig("result_threshold.png", dpi=200)

print("Saved result_accuracy.png and result_threshold.png")
