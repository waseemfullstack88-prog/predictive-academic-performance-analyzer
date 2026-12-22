"""
Visualization Dashboard for Predictive Academic Performance Analyzer
Theme-aware charts (light / dark) — clean, dashboard-grade aesthetic.
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.ticker import MaxNLocator
import numpy as np
from typing import Dict, List, Any, Optional

# ── Theme palettes ──────────────────────────────────────────────────────────
LIGHT_PALETTE = {
    "surface":       "#FFFFFF",
    "surface_alt":   "#F8FAFC",
    "ink":           "#111827",
    "muted":         "#374151",
    "muted_alt":     "#4B5563",
    "line":          "#E5E7EB",
    "grid":          "#F3F4F6",
    "primary":       "#2563EB",
    "primary_soft":  "#EFF6FF",
    "accent":        "#7C3AED",
    "success":       "#16A34A",
    "success_soft":  "#F0FDF4",
    "warning":       "#D97706",
    "warning_soft":  "#FFFBEB",
    "danger":        "#DC2626",
    "danger_soft":   "#FEF2F2",
    "critical":      "#991B1B",
    "track":         "#F3F4F6",
    "edge":          "#FFFFFF",
}

DARK_PALETTE = {
    "surface":       "#1E293B",
    "surface_alt":   "#0F172A",
    "ink":           "#F1F5F9",
    "muted":         "#CBD5E1",
    "muted_alt":     "#A3B2C7",
    "line":          "#334155",
    "grid":          "#2A3648",
    "primary":       "#3B82F6",
    "primary_soft":  "#1E3A5F",
    "accent":        "#A78BFA",
    "success":       "#22C55E",
    "success_soft":  "#14321F",
    "warning":       "#F59E0B",
    "warning_soft":  "#3A2E12",
    "danger":        "#EF4444",
    "danger_soft":   "#3A1A1A",
    "critical":      "#F87171",
    "track":         "#334155",
    "edge":          "#1E293B",
}

# Live palette (mutated in place by apply_chart_theme so chart code reads current values).
PALETTE = dict(LIGHT_PALETTE)
CHART_SERIES = []
RISK_COLORS = []


def apply_chart_theme(theme: str = "light"):
    """Switch all matplotlib charts to the light or dark palette."""
    global CHART_SERIES, RISK_COLORS
    src = DARK_PALETTE if theme == "dark" else LIGHT_PALETTE
    PALETTE.update(src)

    plt.rcParams.update({
        "font.family":          "Segoe UI",
        "font.size":            10,
        "figure.facecolor":     PALETTE["surface"],
        "axes.facecolor":       PALETTE["surface"],
        "savefig.facecolor":    PALETTE["surface"],
        "text.color":           PALETTE["ink"],
        "axes.labelcolor":      PALETTE["muted"],
        "xtick.color":          PALETTE["muted_alt"],
        "ytick.color":          PALETTE["muted_alt"],
        "grid.color":           PALETTE["grid"],
        "grid.linewidth":       1.0,
        "axes.edgecolor":       PALETTE["line"],
        "axes.linewidth":       1.0,
        "axes.spines.top":      False,
        "axes.spines.right":    False,
        "axes.titlesize":       12,
        "axes.titleweight":     "bold",
        "axes.titlecolor":      PALETTE["ink"],
        "axes.titlepad":        12,
        "axes.labelsize":       9.5,
        "xtick.labelsize":      9,
        "ytick.labelsize":      9,
        "legend.fontsize":      8.5,
        "legend.frameon":       False,
        "legend.labelcolor":    PALETTE["muted"],
        "figure.dpi":           100,
    })

    CHART_SERIES = [
        PALETTE["primary"], PALETTE["success"], PALETTE["warning"],
        PALETTE["danger"], PALETTE["accent"], PALETTE["muted"],
    ]
    RISK_COLORS = [PALETTE["success"], PALETTE["warning"], PALETTE["danger"], PALETTE["critical"]]
    sns.set_palette(CHART_SERIES)


# Initialize with the light theme.
apply_chart_theme("light")


def _clean_axes(ax, grid_axis: str = "y"):
    """Apply consistent clean axis styling."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(PALETTE["line"])
    ax.spines["bottom"].set_color(PALETTE["line"])
    ax.tick_params(axis="both", length=0, labelcolor=PALETTE["muted_alt"])
    ax.grid(True, axis=grid_axis, color=PALETTE["grid"], linewidth=1.0, alpha=1.0)
    ax.set_axisbelow(True)


def _annotate_bar(ax, bar, value, fmt="{:.1f}", color=None, offset_y=3):
    """Annotate a bar with its value."""
    ax.annotate(
        fmt.format(value),
        xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
        xytext=(0, offset_y),
        textcoords="offset points",
        ha="center", va="bottom",
        fontsize=8.5, fontweight="600",
        color=color or PALETTE["muted"],
    )


def _risk_signal_lines(ax, prediction_result: Dict, name_fontsize=11, value_fontsize=11):
    """Draw the three risk signals as separate horizontal lines (lanes), sized by % value.

    Each signal sits in its own well-spaced lane so names, lines, and % labels can
    never overlap, regardless of how close the underlying probabilities are.
    """
    series = [
        ("Improvement", prediction_result.get("improvement_probability", 0), PALETTE["success"]),
        ("Decline", prediction_result.get("decline_probability", 0), PALETTE["warning"]),
        ("Failure", prediction_result.get("failure_probability", 0), PALETTE["danger"]),
    ]
    # Generous, evenly spaced lanes (top → bottom).
    positions = [2.0, 1.0, 0.0]

    for (label, value, color), y in zip(series, positions):
        # Faint full-width track for context
        ax.plot([0, 100], [y, y], color=PALETTE["track"], linewidth=3.0,
                solid_capstyle="round", zorder=1)
        # Value line from 0 → value%
        ax.plot([0, value], [y, y], color=color, linewidth=3.4,
                solid_capstyle="round", zorder=3)
        # End marker
        ax.scatter([value], [y], s=90, color=color, edgecolors=PALETTE["edge"],
                   linewidths=1.6, zorder=4)
        # % value to the right of the marker
        ax.annotate(f"{value:.1f}%", xy=(value, y), xytext=(12, 0),
                    textcoords="offset points", va="center", ha="left",
                    fontsize=value_fontsize, fontweight="700", color=color)

    ax.set_yticks(positions)
    ax.set_yticklabels([s[0] for s in series], fontsize=name_fontsize,
                       fontweight="700", color=PALETTE["ink"])
    ax.set_ylim(-0.7, 2.7)
    ax.set_xlim(0, 116)
    ax.set_xlabel("Probability (%)", fontsize=9, labelpad=8)
    ax.axvline(50, color=PALETTE["line"], linestyle="--", linewidth=1.2, alpha=0.8)

    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(PALETTE["line"])
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", length=0, labelcolor=PALETTE["muted_alt"])
    ax.grid(True, axis="x", color=PALETTE["grid"], linewidth=1.0, alpha=1.0)
    ax.set_axisbelow(True)


class VisualizationDashboard:
    """Creates light-theme visualization charts for academic performance analysis."""

    @staticmethod
    def _canvas(fig: plt.Figure, parent_widget=None) -> FigureCanvas:
        fig.patch.set_facecolor(PALETTE["surface"])
        canvas = FigureCanvas(fig)
        if parent_widget is not None:
            canvas.setParent(parent_widget)
        canvas.draw()
        return canvas

    @staticmethod
    def create_gpa_progression_chart(student_data: Dict, prediction_result: Dict,
                                     parent_widget=None) -> FigureCanvas:
        """GPA path: Previous GPA → Current CGPA → Predicted GPA → Predicted CGPA."""
        fig, ax = plt.subplots(figsize=(8, 4), dpi=100)
        ax.set_facecolor(PALETTE["surface"])

        labels = ["Previous\nGPA", "Current\nCGPA", "Predicted\nGPA", "Predicted\nCGPA"]
        values = [
            student_data.get("previous_gpa", 0),
            student_data.get("current_cgpa", 0),
            prediction_result.get("predicted_gpa", 0),
            prediction_result.get("predicted_cgpa", prediction_result.get("predicted_gpa", 0)),
        ]
        point_colors = [PALETTE["muted_alt"], PALETTE["primary"], PALETTE["success"], PALETTE["accent"]]

        # Gradient fill under the line
        x = np.arange(len(values))
        ax.fill_between(x, values, alpha=0.08, color=PALETTE["primary"], zorder=1)

        # Line
        ax.plot(x, values, marker="o", linewidth=2.5, markersize=0,
                color=PALETTE["primary"], zorder=2, solid_capstyle="round")

        # Colored dots
        for i, (val, color) in enumerate(zip(values, point_colors)):
            ax.scatter(i, val, s=110, color=color, edgecolors=PALETTE["edge"],
                       linewidths=2.5, zorder=5)

        # Value labels — always placed well above the point so they never overlap the line
        for i, val in enumerate(values):
            ax.annotate(
                f"{val:.2f}",
                xy=(i, val), xytext=(0, 16),
                textcoords="offset points",
                ha="center", va="bottom", fontsize=10, fontweight="700",
                color=point_colors[i],
            )

        # Reference lines
        ax.axhline(y=3.5, color=PALETTE["success"], linestyle="--", linewidth=1.2,
                   alpha=0.6, label="Excellent (3.5+)")
        ax.axhline(y=2.5, color=PALETTE["warning"], linestyle="--", linewidth=1.2,
                   alpha=0.6, label="Warning (2.5)")
        ax.axhline(y=2.0, color=PALETTE["danger"], linestyle="--", linewidth=1.2,
                   alpha=0.6, label="At Risk (2.0)")

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylabel("GPA / CGPA", fontsize=9, labelpad=8)
        ax.set_title("GPA Progression", fontsize=12, fontweight="bold", color=PALETTE["ink"])
        ax.set_ylim(0, 4.8)
        ax.legend(loc="lower right", fontsize=8)
        _clean_axes(ax)

        fig.subplots_adjust(left=0.10, right=0.95, top=0.88, bottom=0.16)
        return VisualizationDashboard._canvas(fig, parent_widget)

    @staticmethod
    def create_gpa_trend_chart(history_data: List[Dict], parent_widget=None) -> FigureCanvas:
        """GPA trend over time from prediction history."""
        fig, ax = plt.subplots(figsize=(8, 4), dpi=100)
        ax.set_facecolor(PALETTE["surface"])

        if not history_data:
            ax.text(0.5, 0.5, "No prediction history available",
                    ha="center", va="center", fontsize=12,
                    color=PALETTE["muted"], transform=ax.transAxes)
        else:
            timestamps = [p["timestamp"][:10] for p in reversed(history_data)]
            predicted_gpas = [p["predicted_gpa"] for p in reversed(history_data)]

            x = np.arange(len(timestamps))
            ax.fill_between(x, predicted_gpas, alpha=0.10, color=PALETTE["primary"])
            ax.plot(x, predicted_gpas, marker="o", linewidth=2.5, markersize=7,
                    color=PALETTE["primary"], markerfacecolor=PALETTE["surface"],
                    markeredgecolor=PALETTE["primary"], markeredgewidth=2)

            ax.set_xticks(x)
            ax.set_xticklabels(timestamps, rotation=40, ha="right", fontsize=8.5)
            ax.set_ylabel("Predicted GPA", fontsize=9)
            ax.set_title("GPA Trend Over Time", fontsize=12, fontweight="bold", color=PALETTE["ink"])
            ax.set_ylim(0, 4.5)
            ax.axhline(y=3.5, color=PALETTE["success"], linestyle="--", linewidth=1.2,
                       alpha=0.6, label="Excellent")
            ax.axhline(y=2.5, color=PALETTE["warning"], linestyle="--", linewidth=1.2,
                       alpha=0.6, label="Warning")
            ax.axhline(y=2.0, color=PALETTE["danger"], linestyle="--", linewidth=1.2,
                       alpha=0.6, label="At Risk")
            ax.legend(loc="upper right", fontsize=8)
            _clean_axes(ax)

        fig.subplots_adjust(left=0.10, right=0.95, top=0.88, bottom=0.24)
        return VisualizationDashboard._canvas(fig, parent_widget)

    @staticmethod
    def create_risk_probability_chart(prediction_result: Dict, parent_widget=None) -> FigureCanvas:
        """Line graph for risk signals — each signal is its own line (lane), sized by its %."""
        fig, ax = plt.subplots(figsize=(8, 5), dpi=100)
        ax.set_facecolor(PALETTE["surface"])
        _risk_signal_lines(ax, prediction_result, name_fontsize=11, value_fontsize=11.5)
        ax.set_title("Risk Probability Signals", fontsize=12, fontweight="bold", color=PALETTE["ink"])
        fig.subplots_adjust(left=0.20, right=0.92, top=0.86, bottom=0.16)
        return VisualizationDashboard._canvas(fig, parent_widget)

    @staticmethod
    def create_performance_comparison_chart(student_data: Dict,
                                            prediction_result: Dict,
                                            parent_widget=None) -> FigureCanvas:
        """Performance metrics comparison bar chart."""
        fig, ax = plt.subplots(figsize=(8, 4), dpi=100)
        ax.set_facecolor(PALETTE["surface"])

        metrics = ["Current\nCGPA", "Previous\nGPA", "Predicted\nGPA", "Predicted\nCGPA",
                   "Attendance\n(%)", "Study\nHrs×2"]
        values = [
            student_data.get("current_cgpa", 0) * 25,
            student_data.get("previous_gpa", 0) * 25,
            prediction_result.get("predicted_gpa", 0) * 25,
            prediction_result.get("predicted_cgpa", prediction_result.get("predicted_gpa", 0)) * 25,
            student_data.get("attendance", 0),
            min(student_data.get("study_hours_week", 0) * 2, 100),
        ]
        bar_colors = [
            PALETTE["primary"], PALETTE["muted_alt"], PALETTE["success"],
            PALETTE["accent"], PALETTE["danger"], PALETTE["warning"],
        ]

        x = np.arange(len(metrics))
        bars = ax.bar(x, values, color=bar_colors, width=0.55, alpha=0.88,
                      edgecolor=PALETTE["edge"], linewidth=1.5)

        for bar, val in zip(bars, values):
            _annotate_bar(ax, bar, val, "{:.1f}", PALETTE["muted"])

        ax.set_xticks(x)
        ax.set_xticklabels(metrics, fontsize=8.5)
        ax.set_ylabel("Score / %", fontsize=9, labelpad=8)
        ax.set_title("Performance Metrics Overview", fontsize=12, fontweight="bold", color=PALETTE["ink"])
        ax.set_ylim(0, 115)
        ax.axhline(y=62.5, color=PALETTE["warning"], linestyle="--", linewidth=1.2,
                   alpha=0.6, label="GPA 2.5")
        ax.axhline(y=87.5, color=PALETTE["success"], linestyle="--", linewidth=1.2,
                   alpha=0.6, label="GPA 3.5")
        ax.legend(loc="upper right", fontsize=8)
        _clean_axes(ax)

        fig.subplots_adjust(left=0.12, right=0.96, top=0.88, bottom=0.20)
        return VisualizationDashboard._canvas(fig, parent_widget)

    @staticmethod
    def create_attendance_correlation_chart(student_data: Dict, parent_widget=None) -> FigureCanvas:
        """Attendance vs performance scatter with trend line."""
        fig, ax = plt.subplots(figsize=(6, 4), dpi=100)
        ax.set_facecolor(PALETTE["surface"])

        attendance_levels = [30, 45, 60, 75, 85, 95]
        typical_gpas = [1.2, 1.8, 2.3, 2.8, 3.3, 3.7]

        ax.scatter(attendance_levels, typical_gpas, s=90, alpha=0.65,
                   color=PALETTE["primary"], edgecolors=PALETTE["edge"], linewidths=1.5,
                   zorder=3, label="Typical Pattern")

        current_attendance = student_data.get("attendance", 0)
        current_cgpa = student_data.get("current_cgpa", 0)
        ax.scatter([current_attendance], [current_cgpa], s=220,
                   color=PALETTE["danger"], marker="*", zorder=5, label="This Student")

        z = np.polyfit(attendance_levels, typical_gpas, 1)
        p = np.poly1d(z)
        x_smooth = np.linspace(25, 100, 200)
        ax.plot(x_smooth, p(x_smooth), color=PALETTE["warning"], linestyle="--",
                linewidth=1.5, alpha=0.7, label="Trend")

        ax.set_xlabel("Attendance (%)", fontsize=9)
        ax.set_ylabel("CGPA", fontsize=9)
        ax.set_title("Attendance vs Performance", fontsize=12, fontweight="bold", color=PALETTE["ink"])
        ax.set_xlim(20, 105)
        ax.set_ylim(0, 4.1)
        ax.set_yticks(np.arange(0, 4.1, 0.5))
        ax.legend(loc="lower right", fontsize=8)
        _clean_axes(ax, grid_axis="both")

        fig.subplots_adjust(left=0.13, right=0.95, top=0.88, bottom=0.18)
        return VisualizationDashboard._canvas(fig, parent_widget)

    @staticmethod
    def create_model_comparison_chart(ml_results: Dict, parent_widget=None) -> FigureCanvas:
        """Model performance comparison — R² and RMSE side by side."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4), dpi=100)
        for ax in [ax1, ax2]:
            ax.set_facecolor(PALETTE["surface"])

        all_results = ml_results.get("all_results", {})
        best_model = ml_results.get("best_model", "")

        if not all_results:
            ax1.text(0.5, 0.5, "No model data available",
                     ha="center", va="center", fontsize=11, color=PALETTE["muted"])
        else:
            model_names, r2_scores, rmse_values = [], [], []
            for name, result in all_results.items():
                if "error" not in result:
                    model_names.append(name)
                    r2_scores.append(result.get("r2_score", 0) * 100)
                    rmse_values.append(result.get("rmse", 0))

            colors_r2 = [PALETTE["primary"] if n == best_model else PALETTE["muted_alt"]
                         for n in model_names]
            x = np.arange(len(model_names))

            bars1 = ax1.bar(x, r2_scores, color=colors_r2, width=0.5, alpha=0.85,
                            edgecolor=PALETTE["edge"], linewidth=1.5)
            ax1.set_xticks(x)
            ax1.set_xticklabels(model_names, fontsize=9)
            ax1.set_ylabel("R² Score (%)", fontsize=9)
            ax1.set_title("R² Score Comparison\n(Higher is Better)", fontsize=11, fontweight="bold",
                          color=PALETTE["ink"])
            ax1.set_ylim(0, 105)
            ax1.axhline(y=80, color=PALETTE["success"], linestyle="--", linewidth=1.2,
                        alpha=0.6, label="80% threshold")
            ax1.legend(fontsize=8)
            for bar, val in zip(bars1, r2_scores):
                _annotate_bar(ax1, bar, val, "{:.1f}%")
            _clean_axes(ax1)

            colors_rmse = [PALETTE["danger"] if n == best_model else PALETTE["muted_alt"]
                           for n in model_names]
            bars2 = ax2.bar(x, rmse_values, color=colors_rmse, width=0.5, alpha=0.85,
                            edgecolor=PALETTE["edge"], linewidth=1.5)
            ax2.set_xticks(x)
            ax2.set_xticklabels(model_names, fontsize=9)
            ax2.set_ylabel("RMSE", fontsize=9)
            ax2.set_title("RMSE Comparison\n(Lower is Better)", fontsize=11, fontweight="bold",
                          color=PALETTE["ink"])
            for bar, val in zip(bars2, rmse_values):
                _annotate_bar(ax2, bar, val, "{:.3f}")
            _clean_axes(ax2)

        fig.subplots_adjust(left=0.08, right=0.96, top=0.85, bottom=0.15, wspace=0.30)
        return VisualizationDashboard._canvas(fig, parent_widget)

    @staticmethod
    def create_dashboard_summary(predictions: List[Dict], parent_widget=None) -> FigureCanvas:
        """Summary dashboard: risk distribution + GPA histogram + average metrics."""
        fig = plt.figure(figsize=(10, 6), dpi=100)
        fig.patch.set_facecolor(PALETTE["surface"])
        gs = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.35)

        if not predictions:
            ax = fig.add_subplot(111)
            ax.set_facecolor(PALETTE["surface"])
            ax.text(0.5, 0.5, "No prediction data available",
                    ha="center", va="center", fontsize=12, color=PALETTE["muted"])
        else:
            # Risk distribution pie
            ax1 = fig.add_subplot(gs[0, 0])
            ax1.set_facecolor(PALETTE["surface"])
            risk_counts = {"Low Risk": 0, "Medium Risk": 0, "High Risk": 0, "Critical Risk": 0}
            for p in predictions:
                risk = p.get("risk_level", "Unknown")
                risk_counts[risk] = risk_counts.get(risk, 0) + 1

            non_zero = {k: v for k, v in risk_counts.items() if v > 0}
            pie_colors = [PALETTE["success"], PALETTE["warning"], PALETTE["danger"], PALETTE["critical"]]
            active_colors = [c for k, c in zip(risk_counts.keys(), pie_colors) if risk_counts[k] > 0]
            wedges, _, autotexts = ax1.pie(
                non_zero.values(),
                colors=active_colors,
                autopct="%1.0f%%",
                pctdistance=0.72,
                startangle=90,
                wedgeprops={"linewidth": 2, "edgecolor": PALETTE["edge"]},
                textprops={"fontsize": 8, "fontweight": "700", "color": "white"},
            )
            ax1.legend(wedges, non_zero.keys(), loc="center left",
                       bbox_to_anchor=(1.0, 0.5), fontsize=8)
            ax1.set_title("Risk Distribution", fontsize=11, fontweight="bold", color=PALETTE["ink"])
            ax1.axis("equal")

            # GPA histogram
            ax2 = fig.add_subplot(gs[0, 1])
            ax2.set_facecolor(PALETTE["surface"])
            gpas = [p.get("predicted_gpa", 0) for p in predictions]
            ax2.hist(gpas, bins=10, color=PALETTE["primary"], alpha=0.75,
                     edgecolor=PALETTE["edge"], linewidth=1.5)
            ax2.axvline(x=3.5, color=PALETTE["success"], linestyle="--", linewidth=1.2,
                        alpha=0.7, label="Excellent")
            ax2.axvline(x=2.5, color=PALETTE["warning"], linestyle="--", linewidth=1.2,
                        alpha=0.7, label="Warning")
            ax2.axvline(x=2.0, color=PALETTE["danger"], linestyle="--", linewidth=1.2,
                        alpha=0.7, label="At Risk")
            ax2.set_xlabel("Predicted GPA", fontsize=9)
            ax2.set_ylabel("Count", fontsize=9)
            ax2.set_title("GPA Distribution", fontsize=11, fontweight="bold", color=PALETTE["ink"])
            ax2.legend(fontsize=8)
            _clean_axes(ax2)

            # Average metrics bar chart
            ax3 = fig.add_subplot(gs[1, :])
            ax3.set_facecolor(PALETTE["surface"])
            avg_gpa = np.mean(gpas)
            avg_failure = np.mean([p.get("failure_probability", 0) for p in predictions])
            avg_decline = np.mean([p.get("decline_probability", 0) for p in predictions])
            avg_improvement = np.mean([p.get("improvement_probability", 0) for p in predictions])

            metrics = ["Avg GPA\n(×10)", "Failure\nRisk %", "Decline\nRisk %", "Improvement\nPotential %"]
            values = [avg_gpa * 10, avg_failure, avg_decline, avg_improvement]
            bar_colors = [PALETTE["primary"], PALETTE["danger"], PALETTE["warning"], PALETTE["success"]]

            x = np.arange(len(metrics))
            bars = ax3.bar(x, values, color=bar_colors, width=0.45, alpha=0.85,
                           edgecolor=PALETTE["edge"], linewidth=1.5)
            for bar, val in zip(bars, values):
                _annotate_bar(ax3, bar, val, "{:.1f}")
            ax3.set_xticks(x)
            ax3.set_xticklabels(metrics, fontsize=9)
            ax3.set_ylabel("Value", fontsize=9)
            ax3.set_title("Overall Performance Averages", fontsize=11, fontweight="bold",
                          color=PALETTE["ink"])
            ax3.set_ylim(0, max(values) * 1.25 if values else 100)
            _clean_axes(ax3)

        return VisualizationDashboard._canvas(fig, parent_widget)


def create_prediction_dashboard_figure(student_data: Dict, prediction_result: Dict, dpi: int = 220) -> plt.Figure:
    """High-resolution export figure — 4-panel dashboard summary."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=dpi)
    fig.patch.set_facecolor(PALETTE["surface"])
    ax1, ax2, ax3, ax4 = axes.flatten()
    for ax in [ax1, ax2, ax3, ax4]:
        ax.set_facecolor(PALETTE["surface"])

    # ── Panel 1: Performance Metrics Bar ──────────────────────────────────
    metrics = ["Current\nCGPA", "Previous\nGPA", "Predicted\nGPA", "Predicted\nCGPA",
               "Attendance\n(%)", "Study\nHrs×2"]
    values = [
        student_data.get("current_cgpa", 0) * 25,
        student_data.get("previous_gpa", 0) * 25,
        prediction_result.get("predicted_gpa", 0) * 25,
        prediction_result.get("predicted_cgpa", prediction_result.get("predicted_gpa", 0)) * 25,
        student_data.get("attendance", 0),
        min(student_data.get("study_hours_week", 0) * 2, 100),
    ]
    bar_colors = [PALETTE["primary"], PALETTE["muted_alt"], PALETTE["success"],
                  PALETTE["accent"], PALETTE["danger"], PALETTE["warning"]]
    x = np.arange(len(metrics))
    bars = ax1.bar(x, values, color=bar_colors, width=0.55, alpha=0.88,
                   edgecolor=PALETTE["edge"], linewidth=1.5)
    for bar, val in zip(bars, values):
        _annotate_bar(ax1, bar, val, "{:.1f}")
    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics, fontsize=8)
    ax1.set_ylabel("Score / %", fontsize=9, labelpad=8)
    ax1.set_title("Performance Metrics Overview", fontsize=12, fontweight="bold")
    ax1.set_ylim(0, 115)
    ax1.axhline(y=62.5, color=PALETTE["warning"], linestyle="--", linewidth=1.2,
                alpha=0.6, label="GPA 2.5")
    ax1.axhline(y=87.5, color=PALETTE["success"], linestyle="--", linewidth=1.2,
                alpha=0.6, label="GPA 3.5")
    ax1.legend(loc="upper right", fontsize=8)
    _clean_axes(ax1)

    # ── Panel 2: Probability Signals (line graph, matches the dashboard) ───
    _risk_signal_lines(ax2, prediction_result, name_fontsize=10, value_fontsize=10.5)
    ax2.set_title("Risk Probability Signals", fontsize=12, fontweight="bold")

    # ── Panel 3: Attendance Correlation ───────────────────────────────────
    attendance_levels = [30, 45, 60, 75, 85, 95]
    typical_gpas = [1.2, 1.8, 2.3, 2.8, 3.3, 3.7]
    ax3.scatter(attendance_levels, typical_gpas, s=90, alpha=0.65,
                color=PALETTE["primary"], edgecolors=PALETTE["edge"], linewidths=1.5,
                zorder=3, label="Typical")
    ax3.scatter([student_data.get("attendance", 0)], [student_data.get("current_cgpa", 0)],
                s=220, color=PALETTE["danger"], marker="*", zorder=5, label="This Student")
    z = np.polyfit(attendance_levels, typical_gpas, 1)
    p = np.poly1d(z)
    x_smooth = np.linspace(25, 100, 200)
    ax3.plot(x_smooth, p(x_smooth), color=PALETTE["warning"], linestyle="--",
             linewidth=1.5, alpha=0.7, label="Trend")
    ax3.set_xlabel("Attendance (%)", fontsize=9)
    ax3.set_ylabel("CGPA", fontsize=9)
    ax3.set_title("Attendance vs Performance", fontsize=12, fontweight="bold")
    ax3.set_xlim(20, 105)
    ax3.set_ylim(0, 4.1)
    ax3.legend(loc="lower right", fontsize=8)
    _clean_axes(ax3, grid_axis="both")

    # ── Panel 4: GPA Progression ──────────────────────────────────────────
    path_labels = ["Previous\nGPA", "Current\nCGPA", "Predicted\nGPA", "Predicted\nCGPA"]
    path_values = [
        student_data.get("previous_gpa", 0),
        student_data.get("current_cgpa", 0),
        prediction_result.get("predicted_gpa", 0),
        prediction_result.get("predicted_cgpa", prediction_result.get("predicted_gpa", 0)),
    ]
    point_colors = [PALETTE["muted_alt"], PALETTE["primary"], PALETTE["success"], PALETTE["accent"]]
    px = np.arange(len(path_values))
    ax4.fill_between(px, path_values, alpha=0.08, color=PALETTE["primary"])
    ax4.plot(px, path_values, marker="o", linewidth=2.5, markersize=0, color=PALETTE["primary"])
    for i, (val, color) in enumerate(zip(path_values, point_colors)):
        ax4.scatter(i, val, s=110, color=color, edgecolors=PALETTE["edge"], linewidths=2.5, zorder=5)
        ax4.annotate(f"{val:.2f}", xy=(i, val), xytext=(0, 10),
                     textcoords="offset points", ha="center",
                     fontsize=9, fontweight="700", color=color)
    ax4.set_xticks(px)
    ax4.set_xticklabels(path_labels, fontsize=8.5)
    ax4.set_ylabel("GPA / CGPA", fontsize=9)
    ax4.set_title("GPA Progression", fontsize=12, fontweight="bold")
    ax4.set_ylim(0, 4.4)
    ax4.axhline(y=3.5, color=PALETTE["success"], linestyle="--", linewidth=1.2, alpha=0.6)
    ax4.axhline(y=2.5, color=PALETTE["warning"], linestyle="--", linewidth=1.2, alpha=0.6)
    ax4.axhline(y=2.0, color=PALETTE["danger"], linestyle="--", linewidth=1.2, alpha=0.6)
    _clean_axes(ax4)

    fig.suptitle("Prediction Dashboard Summary", fontsize=16, fontweight="bold",
                 color=PALETTE["ink"], y=0.98)
    fig.subplots_adjust(left=0.08, right=0.95, top=0.92, bottom=0.08, hspace=0.30, wspace=0.26)
    return fig


def create_prediction_summary_figure(prediction_result: Dict) -> plt.Figure:
    """Standalone summary figure for export."""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 8))
    fig.patch.set_facecolor(PALETTE["surface"])
    for ax in [ax1, ax2, ax3, ax4]:
        ax.set_facecolor(PALETTE["surface"])

    # GPA gauge (donut)
    ax1.axis("equal")
    predicted_gpa = prediction_result.get("predicted_gpa", 0)
    wedge_colors = [PALETTE["primary"], PALETTE["track"]]
    ax1.pie(
        [predicted_gpa, max(4 - predicted_gpa, 0)],
        colors=wedge_colors,
        startangle=90, counterclock=False,
        wedgeprops={"linewidth": 3, "edgecolor": PALETTE["edge"]},
    )
    # Center hole
    centre = plt.Circle((0, 0), 0.65, fc=PALETTE["surface"])
    ax1.add_patch(centre)
    ax1.text(0, 0.08, f"{predicted_gpa:.2f}", ha="center", va="center",
             fontsize=24, fontweight="800", color=PALETTE["ink"])
    ax1.text(0, -0.22, "Predicted GPA", ha="center", va="center",
             fontsize=10, color=PALETTE["muted"])
    ax1.set_title("GPA Forecast", fontsize=14, fontweight="bold", color=PALETTE["ink"])

    # Risk probabilities
    ax2.axis("off")
    risks = {
        "Failure Probability": prediction_result.get("failure_probability", 0),
        "Decline Probability": prediction_result.get("decline_probability", 0),
        "Improvement Probability": prediction_result.get("improvement_probability", 0),
    }
    y_pos = 0.82
    for risk_name, risk_val in risks.items():
        color = (PALETTE["danger"] if risk_val > 50
                 else PALETTE["warning"] if risk_val > 30
                 else PALETTE["success"])
        ax2.barh(y_pos, 100, color=PALETTE["track"], height=0.13, zorder=1)
        ax2.barh(y_pos, risk_val, color=color, alpha=0.85, height=0.13, zorder=2)
        ax2.text(risk_val + 2.5, y_pos, f"{risk_val:.1f}%",
                 va="center", fontsize=10, fontweight="700", color=color)
        ax2.text(0, y_pos - 0.09, risk_name, va="top", fontsize=9.5, color=PALETTE["muted"])
        y_pos -= 0.26
    ax2.set_xlim(0, 110)
    ax2.set_ylim(0, 1)
    ax2.set_title("Probability Signals", fontsize=14, fontweight="bold", color=PALETTE["ink"])

    # Model metrics
    ax3.axis("off")
    metrics = prediction_result.get("metrics", {}) or {}
    model_info = [
        ("Model Used", prediction_result.get("model_used", "N/A")),
        ("R² Score", f"{metrics.get('r2_score', 0):.4f}"),
        ("RMSE", f"{metrics.get('rmse', 0):.4f}"),
        ("MAE", f"{metrics.get('mae', 0):.4f}"),
        ("Risk Level", prediction_result.get("risk_level", "N/A")),
    ]
    y = 0.88
    for key, val in model_info:
        ax3.text(0.05, y, key + ":", fontsize=10, color=PALETTE["muted"],
                 transform=ax3.transAxes)
        ax3.text(0.45, y, val, fontsize=10, fontweight="700", color=PALETTE["ink"],
                 transform=ax3.transAxes)
        y -= 0.16
    ax3.set_title("Model Performance", fontsize=14, fontweight="bold", color=PALETTE["ink"])

    # Status card
    ax4.axis("off")
    risk_level = prediction_result.get("risk_level", "Unknown")
    risk_color = {
        "Low Risk": PALETTE["success"],
        "Medium Risk": PALETTE["warning"],
        "High Risk": PALETTE["danger"],
        "Critical Risk": PALETTE["critical"],
    }.get(risk_level, PALETTE["muted"])
    ax4.text(0.5, 0.65, risk_level.upper(), ha="center", va="center",
             fontsize=18, fontweight="800", color=risk_color,
             transform=ax4.transAxes)
    ax4.text(0.5, 0.40, "Review recommendations\nto improve outcomes.",
             ha="center", va="center", fontsize=10, color=PALETTE["muted"],
             transform=ax4.transAxes)
    ax4.set_title("Risk Assessment", fontsize=14, fontweight="bold", color=PALETTE["ink"])

    fig.suptitle("Prediction Summary Report", fontsize=16, fontweight="bold",
                 color=PALETTE["ink"], y=0.99)
    fig.subplots_adjust(left=0.06, right=0.96, top=0.92, bottom=0.06, hspace=0.30, wspace=0.26)
    return fig
