"""Draw followups.png and null_calibration.png from the files in results/ (needs matplotlib)."""
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
blue, orange, ink, soft = "#257de0", "#f47230", "#191919", "#666666"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.edgecolor": soft, "xtick.color": soft})


def followups():
    data = json.loads((ROOT / "results" / "followups.json").read_text())
    shared, effort = data["math_shared"], data["math_effort"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.3))
    fig.suptitle("Both follow-up tests fail: the intervals include zero", x=0.02, ha="left", fontsize=15,
                 fontweight="bold", color=ink)
    panels = [(axes[0], shared, "Do other models' drops beat text length?",
               f"gain in AUC, {shared['n']} problems", 2),
              (axes[1], effort, "Is high effort more robust than medium?",
               f"smaller drop at high effort, {effort['n']} problems", 3)]
    for axis, test, title, label, digits in panels:
        low, high = test["ci"]
        axis.axvline(0, color=ink, linewidth=1, linestyle="--")
        axis.text(0, 0.62, " no difference", color=soft, fontsize=10)
        axis.plot([low, high], [0, 0], color=blue, linewidth=2, solid_capstyle="round")
        axis.plot(test["delta"], 0, "o", color=blue, markersize=11, markeredgecolor="white", markeredgewidth=2)
        axis.text(test["delta"], -0.5, f"{test['delta']:+.{digits}f}  [{low:+.{digits}f}, {high:+.{digits}f}]", ha="center", color=ink)
        axis.set(ylim=(-1, 1), yticks=[], xlabel=f"{label} (line: {test['level']}% interval)")
        axis.set_title(title, loc="left", fontsize=12, color=ink)
    fig.tight_layout(rect=(0, 0, 1, 0.97), w_pad=4)
    fig.savefig(ROOT / "docs" / "figures" / "followups.png", dpi=130, facecolor="white")
    plt.close(fig)


def calibration():
    data = json.loads((ROOT / "results" / "null_calibration.json").read_text())
    fig, axis = plt.subplots(figsize=(9, 3))
    fig.suptitle("Shuffling rows raises twice as many false alarms", x=0.02, ha="left", fontsize=15,
                 fontweight="bold", color=ink)
    axis.axvline(5, color=ink, linewidth=1, linestyle="--")
    axis.text(5, 1.5, " correct: 5%", color=soft, fontsize=10)
    for y, key, colour in ((1, "shuffle_rows", orange), (0, "shuffle_problems", blue)):
        low, high = (100 * v for v in data[key]["ci95"])
        rate = 100 * data[key]["false_alarm_rate"]
        axis.plot([low, high], [y, y], color=colour, linewidth=2, solid_capstyle="round")
        axis.plot(rate, y, "o", color=colour, markersize=11, markeredgecolor="white", markeredgewidth=2)
        axis.text(high + 0.3, y, f"{rate:.1f}%", va="center", color=ink)
    axis.set(xlim=(0, 16), ylim=(-0.6, 1.9), xlabel=f"false alarms in {data['studies']} made-up noise studies, % "
             "(line: 95% interval)")
    axis.set_yticks([1, 0], ["shuffle rows", "shuffle whole\nproblems"])
    axis.tick_params(left=False)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(ROOT / "docs" / "figures" / "null_calibration.png", dpi=130, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    followups()
    calibration()
