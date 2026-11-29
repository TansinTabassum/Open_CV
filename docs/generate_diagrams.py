"""Generate the workflow and illustrative pipeline figures with Matplotlib."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon


DOCS_DIRECTORY = Path(__file__).resolve().parent


def generate_workflow_diagram() -> None:
    """Draw and save the application workflow including the quit decision."""
    figure, axis = plt.subplots(figsize=(13, 5.4))
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.axis("off")
    labels = (
        "Start", "Open\nWebcam", "Capture\nFrame", "Detect\nHand",
        "Detect Raised\nFingers", "Count\nFingers", "Display\nCount",
    )
    centers = [0.06 + index * 0.115 for index in range(len(labels))]
    box_width, box_height = 0.095, 0.17
    colors = ("#DCECE8", "#DCECE8", "#E7EDF5", "#E7EDF5", "#F6E8D8", "#F6E8D8", "#E3EAD7")

    for center, label, color in zip(centers, labels, colors):
        axis.add_patch(
            FancyBboxPatch(
                (center - box_width / 2, 0.61),
                box_width,
                box_height,
                boxstyle="round,pad=0.012,rounding_size=0.018",
                facecolor=color,
                edgecolor="#33434B",
                linewidth=1.2,
            )
        )
        axis.text(center, 0.695, label, ha="center", va="center", fontsize=8.5)

    for start, end in zip(centers, centers[1:]):
        axis.add_patch(
            FancyArrowPatch(
                (start + box_width / 2 + 0.003, 0.695),
                (end - box_width / 2 - 0.003, 0.695),
                arrowstyle="-|>",
                mutation_scale=10,
                color="#33434B",
                linewidth=1.1,
            )
        )

    decision_x = 0.88
    diamond = Polygon(
        ((decision_x, 0.82), (decision_x + 0.055, 0.695), (decision_x, 0.57), (decision_x - 0.055, 0.695)),
        closed=True,
        facecolor="#F5E9CE",
        edgecolor="#33434B",
        linewidth=1.2,
    )
    axis.add_patch(diamond)
    axis.text(decision_x, 0.695, "Press\nQ?", ha="center", va="center", fontsize=8)
    axis.add_patch(
        FancyArrowPatch(
            (centers[-1] + box_width / 2, 0.695),
            (decision_x - 0.056, 0.695),
            arrowstyle="-|>",
            mutation_scale=10,
            color="#33434B",
            linewidth=1.1,
        )
    )

    axis.add_patch(
        FancyBboxPatch(
            (0.79, 0.14),
            0.18,
            0.13,
            boxstyle="round,pad=0.012,rounding_size=0.018",
            facecolor="#DCECE8",
            edgecolor="#33434B",
            linewidth=1.2,
        )
    )
    axis.text(0.88, 0.205, "Exit and close webcam", ha="center", va="center", fontsize=8.5)
    axis.add_patch(
        FancyArrowPatch(
            (decision_x, 0.57),
            (0.88, 0.28),
            arrowstyle="-|>",
            mutation_scale=10,
            color="#33434B",
            linewidth=1.1,
        )
    )
    axis.text(0.95, 0.43, "Yes", fontsize=8.5, ha="left")
    axis.plot(
        (decision_x - 0.055, decision_x - 0.055, centers[2]),
        (0.695, 0.46, 0.46),
        color="#527A69",
        linewidth=1.2,
    )
    axis.add_patch(
        FancyArrowPatch(
            (centers[2], 0.46),
            (centers[2], 0.60),
            arrowstyle="-|>",
            mutation_scale=10,
            color="#527A69",
            linewidth=1.2,
        )
    )
    axis.text(0.59, 0.48, "No: next frame", fontsize=8.5, color="#527A69")
    axis.set_title("Real-Time Finger Counter: System Workflow", fontsize=15, pad=15)
    figure.tight_layout()
    figure.savefig(DOCS_DIRECTORY / "workflow_diagram.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


def _draw_hand(axis, color: str, alpha: float = 1.0) -> None:
    """Draw a simplified upright three-finger hand for an explanatory panel."""
    axis.add_patch(Ellipse((0.5, 0.34), 0.38, 0.37, color=color, alpha=alpha))
    for x, height in ((0.37, 0.42), (0.50, 0.53), (0.63, 0.46)):
        axis.add_patch(FancyBboxPatch(
            (x - 0.045, 0.45),
            0.09,
            height,
            boxstyle="round,pad=0.01,rounding_size=0.045",
            facecolor=color,
            edgecolor="none",
            alpha=alpha,
        ))
    axis.add_patch(Ellipse((0.70, 0.32), 0.22, 0.10, angle=35, color=color, alpha=alpha))


def _format_panel(axis, title: str) -> None:
    """Apply a consistent neutral backdrop and title to one stage panel."""
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.set_aspect("equal")
    axis.set_facecolor("#EEF1F2")
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_title(title, fontsize=9, pad=5)
    for spine in axis.spines.values():
        spine.set_color("#AAB5B7")


def generate_pipeline_stages() -> None:
    """Draw six synthetic MediaPipe overlay stages, not live camera output."""
    figure, axes = plt.subplots(2, 3, figsize=(10, 8))
    titles = (
        "1. Hand in ROI (synthetic)",
        "2. 21 MediaPipe landmarks",
        "3. Connected hand skeleton",
        "4. Raised-finger rays",
        "5. Colored fingertip markers",
        "6. Count and FPS HUD",
    )
    skin = "#C88B68"

    for axis, title in zip(axes.flat, titles):
        _format_panel(axis, title)

    landmark_points = {
        0: (0.50, 0.14), 1: (0.39, 0.48), 2: (0.34, 0.60), 3: (0.30, 0.70), 4: (0.26, 0.79),
        5: (0.43, 0.58), 6: (0.41, 0.74), 7: (0.40, 0.85), 8: (0.39, 0.94),
        9: (0.50, 0.59), 10: (0.50, 0.78), 11: (0.50, 0.89), 12: (0.50, 0.98),
        13: (0.57, 0.58), 14: (0.59, 0.75), 15: (0.60, 0.86), 16: (0.61, 0.94),
        17: (0.65, 0.53), 18: (0.68, 0.67), 19: (0.70, 0.77), 20: (0.72, 0.85),
    }
    connections = (
        (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
        (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
        (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (5, 9), (9, 13),
        (13, 17), (0, 17),
    )
    tips = (4, 8, 12, 16, 20)
    bases = (2, 5, 9, 13, 17)
    colors = ("#E64B4B", "#36B96B", "#F2C744", "#43C7D5", "#D45BB8")

    for stage, axis in enumerate(axes.flat):
        axis.set_facecolor("#667A7C")
        _draw_hand(axis, skin)
        if stage >= 1:
            for first, second in connections:
                axis.plot(
                    (landmark_points[first][0], landmark_points[second][0]),
                    (landmark_points[first][1], landmark_points[second][1]),
                    color="#F6F7F2",
                    linewidth=1.2,
                    zorder=4,
                )
            xs, ys = zip(*(landmark_points[index] for index in range(21)))
            axis.scatter(xs, ys, s=12, color="#F7D7A5", zorder=5)
        if stage >= 3:
            for finger_index, (base, tip) in enumerate(zip(bases, tips)):
                axis.plot(
                    (landmark_points[base][0], landmark_points[tip][0]),
                    (landmark_points[base][1], landmark_points[tip][1]),
                    color=colors[finger_index],
                    linewidth=2.6,
                    zorder=6,
                )
        if stage >= 4:
            for finger_index, tip in enumerate(tips):
                axis.scatter(*landmark_points[tip], s=95, color=colors[finger_index],
                             edgecolors="white", linewidths=1.2, zorder=7)
        if stage == 5:
            axis.add_patch(FancyBboxPatch(
                (0.05, 0.06), 0.48, 0.22,
                boxstyle="round,pad=0.015,rounding_size=0.025",
                facecolor="#19252D", edgecolor="white", linewidth=0.8, alpha=0.95,
                zorder=8,
            ))
            axis.text(0.09, 0.21, "FINGERS COUNTED: 5", color="white", fontsize=8,
                      weight="bold", zorder=9)
            axis.text(0.09, 0.11, "FPS: 29.4", color="#BFD0D5", fontsize=7, zorder=9)

    figure.suptitle("MediaPipe Hands UI Stages (Synthetic Illustration)", fontsize=13)
    figure.subplots_adjust(hspace=0.38, wspace=0.12, top=0.90)
    figure.savefig(DOCS_DIRECTORY / "pipeline_stages.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    """Generate both figures in this script's documentation directory."""
    generate_workflow_diagram()
    generate_pipeline_stages()
    print(f"Generated documentation figures in {DOCS_DIRECTORY}")


if __name__ == "__main__":
    main()