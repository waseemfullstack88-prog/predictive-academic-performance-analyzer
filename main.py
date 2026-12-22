# -*- coding: utf-8 -*-
"""
Predictive Academic Performance Analyzer - PyQt6 Application
Modern desktop GUI for student academic performance prediction.
"""

import os
import subprocess
import sys

from PyQt6.QtCore import (
    QDate,
    QEasingCurve,
    QEvent,
    QObject,
    QPropertyAnimation,
    QSize,
    Qt,
    QThread,
    QTimer,
    pyqtSignal,
)
from PyQt6.QtGui import QAction, QBrush, QColor, QCursor, QDoubleValidator, QFont, QIcon, QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QApplication,
    QBoxLayout,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDateEdit,
    QDialog,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGraphicsDropShadowEffect,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpacerItem,
    QStackedWidget,
    QStyle,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from database import DatabaseManager
from data_generator import get_sample_student_profiles
from ml_engine import MLPredictionEngine, RecommendationEngine, RiskAssessmentModule
from visualization import VisualizationDashboard, apply_chart_theme, create_prediction_dashboard_figure


DEPARTMENTS = [
    "Computer Science",
    "Information Technology",
    "Software Engineering",
    "Electrical Engineering",
    "Mechanical Engineering",
    "Business Administration",
    "Mathematics",
    "Physics",
    "Chemistry",
    "Other",
]


class TrainingWorker(QThread):
    finished_ok = pyqtSignal(dict, bool)
    failed = pyqtSignal(str)

    def __init__(self, ml_engine: MLPredictionEngine, csv_path: str, model_cache_path: str):
        super().__init__()
        self.ml_engine = ml_engine
        self.csv_path = csv_path
        self.model_cache_path = model_cache_path

    def run(self):
        try:
            training_data = self.ml_engine.load_csv_training_data(self.csv_path)
            results = self.ml_engine.train_models(training_data)
            results["csv_path"] = self.csv_path
            self.ml_engine.training_csv_path = self.csv_path
            try:
                self.ml_engine.save_trained_model(self.model_cache_path, self.csv_path)
            except Exception as save_error:
                results["save_warning"] = str(save_error)
            self.finished_ok.emit(results, False)
        except Exception as error:
            self.failed.emit(str(error))


class PredictionWorker(QThread):
    """Runs ML prediction off the main thread to keep the UI responsive."""
    finished_ok = pyqtSignal(dict)
    failed = pyqtSignal(str)

    def __init__(self, ml_engine: MLPredictionEngine, student_data: dict):
        super().__init__()
        self.ml_engine = ml_engine
        self.student_data = student_data

    def run(self):
        try:
            result = self.ml_engine.predict(self.student_data)
            self.finished_ok.emit(result)
        except Exception as error:
            self.failed.emit(str(error))


class DashboardScrollArea(QScrollArea):
    """Scroll area that keeps mouse-wheel scrolling active over embedded charts."""

    def register_scroll_child(self, widget):
        widget.installEventFilter(self)

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.Wheel:
            delta = event.angleDelta().y()
            if delta:
                scrollbar = self.verticalScrollBar()
                scrollbar.setValue(scrollbar.value() - delta)
                event.accept()
                return True
        return super().eventFilter(watched, event)


class CardHoverAnimator(QObject):
    """Animates a card's drop-shadow on hover to give a smooth, subtle 'lift' effect.

    Only the shadow is animated (never the geometry), so the embedded chart canvas
    is not resized/redrawn during the animation — keeping it smooth and jitter-free.
    """

    def __init__(self, card, shadow, base_blur=18, base_y=2, hover_blur=44, hover_y=16):
        super().__init__(card)
        self._card = card
        self._shadow = shadow
        self._base_blur = base_blur
        self._base_y = base_y
        self._hover_blur = hover_blur
        self._hover_y = hover_y
        self._base_color = QColor(0, 0, 0, int(255 * 0.08))
        self._hover_color = QColor(0, 0, 0, int(255 * 0.28))
        self._hovering = False

        duration = 220
        self._blur_anim = QPropertyAnimation(shadow, b"blurRadius", self)
        self._blur_anim.setDuration(duration)
        self._blur_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._y_anim = QPropertyAnimation(shadow, b"yOffset", self)
        self._y_anim.setDuration(duration)
        self._y_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._color_anim = QPropertyAnimation(shadow, b"color", self)
        self._color_anim.setDuration(duration)
        self._color_anim.setEasingCurve(QEasingCurve.Type.OutCubic)

    def attach(self, widget):
        widget.installEventFilter(self)

    def _animate_shadow(self, blur, y_offset, color):
        for anim, end in (
            (self._blur_anim, blur),
            (self._y_anim, y_offset),
            (self._color_anim, color),
        ):
            anim.stop()
            anim.setEndValue(end)
            anim.start()

    def _maybe_leave(self):
        # Moving onto a child widget fires Leave on the card; only collapse if the
        # cursor has truly left the card's bounds.
        pos = self._card.mapFromGlobal(QCursor.pos())
        if self._card.rect().contains(pos):
            return
        self._hovering = False
        self._animate_shadow(self._base_blur, self._base_y, self._base_color)

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.Enter:
            if not self._hovering:
                self._hovering = True
                self._animate_shadow(self._hover_blur, self._hover_y, self._hover_color)
        elif event.type() == QEvent.Type.Leave:
            QTimer.singleShot(10, self._maybe_leave)
        return False


class AcademicPerformanceAnalyzerApp(QMainWindow):
    """Main PyQt6 application window."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Academic Analyzer")
        self.resize(1360, 860)
        # Lower minimum size so the window stays usable on small screens.
        self.setMinimumSize(720, 560)
        self.theme = "light"
        self._model_state = "none"
        self._prob_bar_meta = {}

        app_dir = os.path.dirname(sys.executable) if getattr(sys, "frozen", False) else os.path.dirname(__file__)
        self.model_cache_path = os.path.join(app_dir, "trained_model.joblib")

        self.db = DatabaseManager()
        self.ml_engine = MLPredictionEngine()
        self.viz_dashboard = VisualizationDashboard()

        self.current_student_id = None
        self.current_prediction = None
        self.current_student_data = None
        self.training_complete = False
        self.training_csv_path = None
        self.training_worker = None
        self.prediction_worker = None
        self.all_predictions = []
        self.checkmark_asset = os.path.join(os.path.dirname(__file__), "assets", "checkmark.svg").replace("\\", "/")
        self._dot_pulse_state = False
        self._dot_pulse_timer = QTimer(self)
        self._dot_pulse_timer.timeout.connect(self._pulse_status_dot)

        self.setup_style()
        self.create_actions()
        self.create_layout()
        self.setup_shortcuts()
        self.refresh_history()
        QTimer.singleShot(300, self.show_startup_training_options)

    def _palette(self, theme: str) -> dict:
        """Return the full color palette for the requested theme ('light' or 'dark')."""
        if theme == "dark":
            return {
                # Dark theme colors — premium SaaS aesthetic
                "bg_main": "#0F172A",
                "bg_sidebar": "#1E293B",
                "bg_card": "#1E293B",
                "bg_widget": "#0F172A",
                "bg_elevated": "#1E293B",
                "bg_hover": "#1E3A5F",
                "accent": "#3B82F6",
                "accent_press": "#2563EB",
                "accent_blue": "#60A5FA",
                "accent_purple": "#A78BFA",
                "risk_high": "#EF4444",
                "risk_medium": "#F59E0B",
                "risk_low": "#22C55E",
                "risk_info": "#3B82F6",
                "text_primary": "#F1F5F9",
                "text_secondary": "#94A3B8",
                "text_muted": "#64748B",
                "border": "#334155",
                "border_focus": "#3B82F6",

                # Legacy compatibility mappings
                "page": "#0F172A",
                "surface": "#1E293B",
                "surface_alt": "#0F172A",
                "ink": "#F1F5F9",
                "muted": "#94A3B8",
                "line": "#334155",
                "primary": "#3B82F6",
                "primary_dark": "#2563EB",
                "primary_soft": "#1E3A5F",
                "primary_border": "#1E40AF",
                "primary_rgb": "59, 130, 246",
                "success": "#22C55E",
                "success_soft": "#14321F",
                "success_rgb": "34, 197, 94",
                "warning": "#F59E0B",
                "warning_soft": "#3A2E12",
                "warning_rgb": "245, 158, 11",
                "danger": "#EF4444",
                "danger_soft": "#3A1A1A",
                "danger_rgb": "239, 68, 68",
                "critical": "#DC2626",
                "critical_soft": "#3A1A1A",
                "sidebar": "#1E293B",
                "sidebar_text": "#F1F5F9",
                "sidebar_muted": "#94A3B8",
                "control_border": "#334155",
                "disabled_bg": "#172033",
                "disabled_text": "#64748B",
                "button_hover": "#1E3A5F",
                "scroll_track": "#334155",
                "table_grid": "#334155",
                "table_alt": "#172033",
                "selection": "#1E3A5F",
                "radio_text": "#94A3B8",
                "danger_border": "#7F1D1D",
                "danger_hover": "#4C1D1D",
                "success_border": "#14532D",
                "warning_border": "#3F3415",
            }
        return {
            # Light theme colors — premium SaaS aesthetic
            "bg_main": "#F8FAFC",
            "bg_sidebar": "#FFFFFF",
            "bg_card": "#FFFFFF",
            "bg_widget": "#F9FAFB",
            "bg_elevated": "#FFFFFF",
            "bg_hover": "#EFF6FF",
            "accent": "#2563EB",
            "accent_press": "#1D4ED8",
            "accent_blue": "#3B82F6",
            "accent_purple": "#7C3AED",
            "risk_high": "#DC2626",
            "risk_medium": "#D97706",
            "risk_low": "#16A34A",
            "risk_info": "#2563EB",
            "text_primary": "#111827",
            "text_secondary": "#6B7280",
            "text_muted": "#9CA3AF",
            "border": "#E5E7EB",
            "border_focus": "#2563EB",

            # Legacy compatibility mappings
            "page": "#F8FAFC",
            "surface": "#FFFFFF",
            "surface_alt": "#F9FAFB",
            "ink": "#111827",
            "muted": "#6B7280",
            "line": "#E5E7EB",
            "primary": "#2563EB",
            "primary_dark": "#1D4ED8",
            "primary_soft": "#EFF6FF",
            "primary_border": "#BFDBFE",
            "primary_rgb": "37, 99, 235",
            "success": "#16A34A",
            "success_soft": "#F0FDF4",
            "success_rgb": "22, 163, 74",
            "warning": "#D97706",
            "warning_soft": "#FFFBEB",
            "warning_rgb": "217, 119, 6",
            "danger": "#DC2626",
            "danger_soft": "#FEF2F2",
            "danger_rgb": "220, 38, 38",
            "critical": "#991B1B",
            "critical_soft": "#FEF2F2",
            "sidebar": "#FFFFFF",
            "sidebar_text": "#111827",
            "sidebar_muted": "#6B7280",
            "control_border": "#E5E7EB",
            "disabled_bg": "#F9FAFB",
            "disabled_text": "#9CA3AF",
            "button_hover": "#EFF6FF",
            "scroll_track": "#F3F4F6",
            "table_grid": "#F3F4F6",
            "table_alt": "#F9FAFB",
            "selection": "#EFF6FF",
            "radio_text": "#6B7280",
            "danger_border": "#FECACA",
            "danger_hover": "#FEE2E2",
            "success_border": "#BBF7D0",
            "warning_border": "#FDE68A",
        }

    def setup_style(self):
        self.colors = self._palette(self.theme)
        chevron_name = "chevron-down-dark.svg" if self.theme == "dark" else "chevron-down-light.svg"
        self.chevron_asset = os.path.join(
            os.path.dirname(__file__), "assets", chevron_name
        ).replace("\\", "/")
        self.setStyleSheet(
            f"""
            QMainWindow, QWidget {{
                background: {self.colors["bg_main"]};
                color: {self.colors["text_primary"]};
                font-family: 'Segoe UI', system-ui, sans-serif;
                font-size: 11pt;
            }}
            QMenuBar {{
                background: {self.colors["bg_sidebar"]};
                color: {self.colors["text_primary"]};
                border-bottom: 1px solid {self.colors["border"]};
                padding: 2px 4px;
                font-size: 10pt;
            }}
            QMenuBar::item {{
                padding: 6px 12px;
                border-radius: 6px;
                background: transparent;
            }}
            QMenuBar::item:selected, QMenuBar::item:pressed {{
                background: {self.colors["bg_hover"]};
                color: {self.colors["accent"]};
            }}
            QMenu {{
                background: {self.colors["bg_sidebar"]};
                color: {self.colors["text_primary"]};
                border: 1px solid {self.colors["border"]};
                border-radius: 10px;
                padding: 6px;
            }}
            QMenu::item {{
                padding: 8px 14px;
                border-radius: 6px;
            }}
            QMenu::item:selected {{
                background: {self.colors["bg_hover"]};
                color: {self.colors["accent"]};
            }}
            QMenu::separator {{
                height: 1px;
                background: {self.colors["border"]};
                margin: 4px 8px;
            }}
            QLabel#StatusLabel {{
                color: {self.colors["accent"]};
                background: transparent;
                font-weight: 700;
                padding: 0 0 4px 0;
            }}
            QFrame#Sidebar {{
                background: {self.colors["bg_sidebar"]};
                border: 1px solid {self.colors["border"]};
                border-radius: 14px;
            }}
            QLabel#AppName {{
                color: {self.colors["accent"]};
                font-size: 13.5pt;
                font-weight: 800;
                background: transparent;
                letter-spacing: -0.3px;
            }}
            QLabel#SidebarCaption {{
                color: {self.colors["text_muted"]};
                background: transparent;
                font-size: 8.5pt;
            }}
            QPushButton#NavButton {{
                background: transparent;
                color: {self.colors["text_secondary"]};
                border-radius: 8px;
                padding: 10px 14px;
                text-align: left;
                font-weight: 600;
                font-size: 10pt;
                border: none;
            }}
            QPushButton#NavButton:hover {{
                background: {self.colors["bg_hover"]};
                color: {self.colors["accent"]};
            }}
            QPushButton#NavButton[active="true"] {{
                background: {self.colors["bg_hover"]};
                color: {self.colors["accent"]};
                font-weight: 700;
            }}
            QFrame#ModelMini {{
                background: {self.colors["bg_main"]};
                border: 1px solid {self.colors["border"]};
                border-radius: 10px;
            }}
            QLabel#ModelMiniTitle {{
                color: {self.colors["text_primary"]};
                background: transparent;
                font-weight: 700;
                font-size: 9.5pt;
            }}
            QLabel#ModelMiniText {{
                color: {self.colors["text_secondary"]};
                background: transparent;
                font-size: 8.5pt;
            }}
            QFrame#InputPanel, QFrame#ResultPanel {{
                background: transparent;
                border: 0;
            }}
            QFrame#WorkflowHint {{
                background: {self.colors["primary_soft"]};
                border: 1px solid {self.colors["primary_border"]};
                border-radius: 8px;
            }}
            QLabel#WorkflowStep {{
                color: {self.colors["accent"]};
                background: transparent;
                font-size: 9.5pt;
                font-weight: 700;
            }}
            QFrame#ActionBar {{
                background: {self.colors["bg_card"]};
                border: 1px solid {self.colors["border"]};
                border-radius: 12px;
            }}
            QLabel#PageTitle {{
                color: {self.colors["text_primary"]};
                background: transparent;
                font-size: 17pt;
                font-weight: 800;
                letter-spacing: -0.5px;
            }}
            QLabel#SectionTitle {{
                color: {self.colors["text_primary"]};
                background: transparent;
                font-size: 17pt;
                font-weight: 800;
            }}
            QLabel#SectionSubtitle, QLabel#FieldHelp {{
                color: {self.colors["text_secondary"]};
                background: transparent;
                font-weight: 400;
                font-size: 10pt;
            }}
            QLabel#FieldGroupTitle {{
                color: {self.colors["text_secondary"]};
                background: transparent;
                font-size: 8.5pt;
                font-weight: 700;
                padding-top: 6px;
                letter-spacing: 0.5px;
            }}
            QFrame#MetricCard {{
                background: {self.colors["bg_card"]};
                border: 1px solid {self.colors["border"]};
                border-radius: 12px;
            }}
            QFrame#HeroMetricCard {{
                background: {self.colors["bg_card"]};
                border: 1.5px solid {self.colors["primary_border"]};
                border-radius: 12px;
            }}
            QLabel#MetricLabel {{
                color: {self.colors["text_secondary"]};
                background: transparent;
                font-size: 8.5pt;
                font-weight: 600;
                letter-spacing: 0.3px;
            }}
            QLabel#MetricValue {{
                color: {self.colors["text_primary"]};
                background: transparent;
                font-size: 22pt;
                font-weight: 800;
            }}
            QLabel#MetricHint {{
                color: {self.colors["text_muted"]};
                background: transparent;
                font-size: 8.5pt;
            }}
            QLabel#RiskBadge {{
                border-radius: 10px;
                padding: 14px 16px;
                color: white;
                font-weight: 800;
                font-size: 13pt;
                letter-spacing: 0.3px;
            }}
            QLabel#EstimateBadge {{
                border-radius: 6px;
                padding: 4px 8px;
                font-size: 7.5pt;
                font-weight: 700;
                color: {self.colors["accent"]};
                background: {self.colors["primary_soft"]};
            }}
            QFrame#Toolbar {{
                background: {self.colors["bg_card"]};
                border: 1px solid {self.colors["border"]};
                border-radius: 10px;
            }}
            QProgressBar {{
                background: {self.colors["border"]};
                border: 0;
                border-radius: 4px;
                height: 8px;
                text-align: center;
            }}
            QProgressBar::chunk {{
                background: {self.colors["accent"]};
                border-radius: 4px;
            }}
            QGroupBox {{
                background: {self.colors["bg_card"]};
                border: 1px solid {self.colors["border"]};
                border-radius: 12px;
                margin-top: 14px;
                padding: 20px 16px 16px 16px;
                font-weight: 700;
                font-size: 9.5pt;
                color: {self.colors["text_primary"]};
            }}
            QGroupBox::title {{
                subcontrol-origin: margin;
                left: 16px;
                padding: 0 8px;
                color: {self.colors["text_secondary"]};
                font-size: 8.5pt;
                font-weight: 700;
                letter-spacing: 0.5px;
            }}
            QGroupBox#ChartCard:hover {{
                border: 1px solid {self.colors["primary_border"]};
            }}
            QLineEdit, QComboBox, QDateEdit, QTextEdit {{
                background: {self.colors["bg_widget"]};
                border: 1.5px solid {self.colors["border"]};
                border-radius: 8px;
                padding: 9px 12px;
                color: {self.colors["text_primary"]};
                selection-background-color: {self.colors["accent"]};
                selection-color: white;
                font-size: 10.5pt;
            }}
            QLineEdit:focus, QComboBox:focus, QDateEdit:focus, QTextEdit:focus {{
                border: 2px solid {self.colors["accent"]};
                background: {self.colors["bg_card"]};
            }}
            QLineEdit[invalid="true"] {{
                border: 2px solid {self.colors["risk_high"]};
                background: {self.colors["danger_soft"]};
            }}
            QComboBox {{
                padding-right: 28px;
                font-weight: 500;
            }}
            QComboBox[placeholder_active="true"] {{
                color: {self.colors["text_muted"]};
                font-weight: normal;
            }}
            QComboBox::drop-down {{
                border: none;
                width: 28px;
                subcontrol-origin: padding;
                subcontrol-position: center right;
            }}
            QComboBox::down-arrow {{
                image: url("{self.chevron_asset}");
                width: 12px;
                height: 12px;
            }}
            QComboBox QAbstractItemView {{
                background: {self.colors["bg_card"]};
                border: 1px solid {self.colors["border"]};
                border-radius: 8px;
                selection-background-color: {self.colors["bg_hover"]};
                selection-color: {self.colors["accent"]};
                padding: 4px;
                outline: 0;
            }}
            QRadioButton, QCheckBox {{
                spacing: 8px;
                font-weight: 500;
                color: {self.colors["text_secondary"]};
                font-size: 10pt;
            }}
            QRadioButton::indicator, QCheckBox::indicator {{
                width: 18px;
                height: 18px;
                border: 2px solid {self.colors["border"]};
                background: {self.colors["bg_widget"]};
            }}
            QRadioButton::indicator {{
                border-radius: 9px;
            }}
            QCheckBox::indicator {{
                border-radius: 5px;
            }}
            QCheckBox::indicator:hover, QRadioButton::indicator:hover {{
                border: 2px solid {self.colors["accent"]};
            }}
            QRadioButton::indicator:checked {{
                border: 2px solid {self.colors["accent"]};
                background: {self.colors["accent"]};
            }}
            QCheckBox::indicator:checked {{
                border: 2px solid {self.colors["accent"]};
                background: {self.colors["accent"]};
                image: url("{self.checkmark_asset}");
            }}
            QRadioButton:checked, QCheckBox:checked {{
                color: {self.colors["text_primary"]};
                font-weight: 600;
            }}
            QPushButton {{
                border: 1px solid {self.colors["border"]};
                border-radius: 8px;
                padding: 10px 16px;
                font-weight: 600;
                background: {self.colors["bg_card"]};
                color: {self.colors["text_primary"]};
                font-size: 10pt;
            }}
            QPushButton:hover {{
                background: {self.colors["bg_hover"]};
                border-color: {self.colors["primary_border"]};
                color: {self.colors["accent"]};
            }}
            QPushButton#PrimaryButton {{
                background: {self.colors["accent"]};
                color: white;
                border: none;
                padding: 12px 22px;
                font-size: 10.5pt;
                font-weight: 700;
                border-radius: 9px;
            }}
            QPushButton#PrimaryButton:hover {{
                background: {self.colors["accent_press"]};
            }}
            QPushButton#PrimaryButton:disabled {{
                background: {self.colors["border"]};
                color: {self.colors["text_muted"]};
            }}
            QPushButton#GhostButton {{
                background: transparent;
                color: {self.colors["text_secondary"]};
                border: 1.5px solid {self.colors["border"]};
                border-radius: 8px;
                padding: 10px 16px;
                font-weight: 600;
            }}
            QPushButton#GhostButton:hover {{
                border-color: {self.colors["accent"]};
                color: {self.colors["accent"]};
                background: {self.colors["bg_hover"]};
            }}
            QPushButton#AccentButton {{
                background: {self.colors["accent_blue"]};
                color: white;
                font-weight: 700;
                border: none;
                border-radius: 8px;
            }}
            QPushButton#AccentButton:hover {{
                background: {self.colors["accent"]};
            }}
            QPushButton#DangerButton {{
                background: {self.colors["danger_soft"]};
                color: {self.colors["risk_high"]};
                font-weight: 700;
                border: 1px solid {self.colors["danger_border"]};
            }}
            QPushButton#DangerButton:hover {{
                background: {self.colors["danger_hover"]};
                border-color: {self.colors["risk_high"]};
            }}
            QPushButton#SmallButton {{
                background: transparent;
                color: {self.colors["text_secondary"]};
                border: 1px solid {self.colors["border"]};
                border-radius: 6px;
                padding: 4px 10px;
                font-size: 8.5pt;
                font-weight: 600;
            }}
            QPushButton#SmallButton:hover {{
                color: {self.colors["accent"]};
                border-color: {self.colors["accent"]};
                background: {self.colors["bg_hover"]};
            }}
            QLabel#ValidationBanner {{
                background: {self.colors["danger_soft"]};
                color: {self.colors["risk_high"]};
                border: 1px solid {self.colors["danger_border"]};
                border-radius: 8px;
                padding: 10px 16px;
                font-weight: 600;
            }}
            QLabel#InfoBanner {{
                background: {self.colors["primary_soft"]};
                color: {self.colors["accent"]};
                border: 1px solid {self.colors["primary_border"]};
                border-radius: 8px;
                padding: 10px 16px;
                font-weight: 600;
            }}
            QLabel#SuccessBanner {{
                background: {self.colors["success_soft"]};
                color: {self.colors["success"]};
                border: 1px solid {self.colors["success_border"]};
                border-radius: 8px;
                padding: 10px 16px;
                font-weight: 600;
            }}
            QFrame#ResultSection {{
                background: {self.colors["bg_card"]};
                border: 1px solid {self.colors["border"]};
                border-radius: 12px;
            }}
            QLabel#ResultSectionTitle {{
                color: {self.colors["text_secondary"]};
                background: transparent;
                font-size: 8pt;
                font-weight: 700;
                letter-spacing: 1.2px;
            }}
            QLabel#RecommendationItem {{
                color: {self.colors["text_primary"]};
                background: {self.colors["bg_main"]};
                border: 1px solid {self.colors["border"]};
                border-radius: 8px;
                padding: 8px 12px;
                font-size: 10pt;
            }}
            QFrame#StatsSummaryBar {{
                background: {self.colors["primary_soft"]};
                border: 1px solid {self.colors["primary_border"]};
                border-radius: 8px;
            }}
            QTextEdit#RecommendationPanel {{
                background: {self.colors["bg_card"]};
                border: 1px solid {self.colors["border"]};
                border-radius: 10px;
                padding: 12px;
                color: {self.colors["text_primary"]};
            }}
            QScrollArea {{
                border: 0;
                background: transparent;
            }}
            QScrollBar:vertical {{
                background: transparent;
                width: 8px;
                margin: 0;
            }}
            QScrollBar::handle:vertical {{
                background: {self.colors["border"]};
                min-height: 32px;
                border-radius: 4px;
            }}
            QScrollBar::handle:vertical:hover {{
                background: {self.colors["text_muted"]};
            }}
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
                height: 0;
            }}
            QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
                background: transparent;
            }}
            QTableWidget {{
                background: {self.colors["bg_card"]};
                border: 1px solid {self.colors["border"]};
                border-radius: 10px;
                gridline-color: {self.colors["table_grid"]};
                alternate-background-color: {self.colors["table_alt"]};
                selection-background-color: {self.colors["bg_hover"]};
                selection-color: {self.colors["text_primary"]};
                font-size: 11.5pt;
            }}
            QTableWidget::item {{
                padding: 9px 10px;
                border: none;
            }}
            QTableWidget::item:selected {{
                background: {self.colors["bg_hover"]};
                color: {self.colors["text_primary"]};
            }}
            QHeaderView::section {{
                background: {self.colors["bg_main"]};
                color: {self.colors["text_secondary"]};
                padding: 12px 10px;
                border: none;
                border-bottom: 2px solid {self.colors["border"]};
                font-weight: 800;
                font-size: 12.5pt;
                letter-spacing: 0.3px;
            }}
            QSlider::groove:horizontal {{
                height: 4px;
                background: {self.colors["border"]};
                border-radius: 2px;
            }}
            QSlider::handle:horizontal {{
                background: {self.colors["accent"]};
                border: 2px solid white;
                width: 16px;
                height: 16px;
                margin: -6px 0;
                border-radius: 8px;
            }}
            QSlider::sub-page:horizontal {{
                background: {self.colors["accent"]};
                border-radius: 2px;
            }}
            QToolTip {{
                background-color: {self.colors["text_primary"]};
                color: {self.colors["bg_card"]};
                border: none;
                border-radius: 6px;
                padding: 6px 10px;
                font-size: 9.5pt;
            }}
            """
        )

    def _apply_card_shadow(self, widget, blur: int = 18, offset_y: int = 2, opacity: float = 0.08):
        """Apply a subtle drop-shadow to a widget for the premium card effect."""
        shadow = QGraphicsDropShadowEffect(widget)
        shadow.setBlurRadius(blur)
        shadow.setOffset(0, offset_y)
        shadow.setColor(QColor(0, 0, 0, int(255 * opacity)))
        widget.setGraphicsEffect(shadow)

    def create_actions(self):
        file_menu = self.menuBar().addMenu("File")
        export_action = QAction("Export Predictions to CSV", self)
        export_action.triggered.connect(self.export_predictions)
        file_menu.addAction(export_action)
        file_menu.addSeparator()
        exit_action = QAction("Exit", self)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        tools_menu = self.menuBar().addMenu("Tools")
        for label, slot in [
            ("Load Sample Student", self.load_sample_student),
            ("Select Training CSV", self.select_training_csv),
            ("Retrain Current CSV", self.retrain_current_csv),
            ("Load Saved Model", self.load_saved_model),
        ]:
            action = QAction(label, self)
            action.triggered.connect(slot)
            tools_menu.addAction(action)

        help_menu = self.menuBar().addMenu("Help")
        about_action = QAction("About", self)
        about_action.triggered.connect(self.show_about)
        help_menu.addAction(about_action)

    def create_layout(self):
        central = QWidget()
        root_layout = QHBoxLayout(central)
        root_layout.setContentsMargins(18, 18, 18, 18)
        root_layout.setSpacing(16)

        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(236)
        sidebar_layout = QVBoxLayout(sidebar)
        sidebar_layout.setContentsMargins(16, 20, 16, 18)
        sidebar_layout.setSpacing(10)

        app_name = QLabel("Academic Analyzer", objectName="AppName")
        app_name.setWordWrap(True)
        caption = QLabel("Prediction, risk insight, and model control", objectName="SidebarCaption")
        caption.setWordWrap(True)
        sidebar_layout.addWidget(app_name)
        sidebar_layout.addWidget(caption)
        sidebar_layout.addSpacing(8)

        self.pages = QStackedWidget()
        self.nav_buttons = []
        page_specs = [
            ("Prediction", self.create_prediction_tab, QStyle.StandardPixmap.SP_FileDialogContentsView),
            ("Dashboard", self.create_dashboard_tab, QStyle.StandardPixmap.SP_ComputerIcon),
            ("History", self.create_history_tab, QStyle.StandardPixmap.SP_FileDialogDetailedView),
            ("Model Training", self.create_model_tab, QStyle.StandardPixmap.SP_BrowserReload),
            ("Settings", self.create_settings_tab, QStyle.StandardPixmap.SP_FileDialogInfoView),
        ]
        self.history_page_index = next(i for i, spec in enumerate(page_specs) if spec[0] == "History")
        self.settings_nav_button = None
        for index, (label, factory, icon_name) in enumerate(page_specs):
            button = QPushButton(label, objectName="NavButton")
            if label == "Settings":
                self.settings_nav_button = button
                button.setIcon(self._gear_icon())
            else:
                self.set_button_icon(button, icon_name)
            button.setIconSize(QSize(18, 18))
            button.setProperty("active", index == 0)
            button.clicked.connect(lambda checked=False, page_index=index: self.navigate_to(page_index))
            sidebar_layout.addWidget(button)
            self.nav_buttons.append(button)
            self.pages.addWidget(factory())

        sidebar_layout.addStretch()

        # Theme toggle button — switches between light and dark instantly.
        self.theme_toggle_btn = QPushButton("🌙  Dark Mode", objectName="GhostButton")
        self.theme_toggle_btn.setMinimumHeight(44)
        self.theme_toggle_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.theme_toggle_btn.setToolTip("Toggle light / dark theme (Ctrl+D)")
        self.theme_toggle_btn.clicked.connect(self.toggle_theme)
        sidebar_layout.addWidget(self.theme_toggle_btn)

        model_mini = QFrame()
        model_mini.setObjectName("ModelMini")
        mini_layout = QVBoxLayout(model_mini)
        mini_layout.setContentsMargins(12, 12, 12, 12)
        mini_layout.setSpacing(6)

        # Title row with status dot
        title_row = QHBoxLayout()
        title_row.setSpacing(7)
        self.model_status_dot = QLabel()
        self.model_status_dot.setFixedSize(12, 12)
        self.model_status_dot.setStyleSheet(
            "background: #DC2626; border-radius: 6px;"
        )
        self.model_mini_title = QLabel("Model Status", objectName="ModelMiniTitle")
        title_row.addWidget(self.model_status_dot, 0, Qt.AlignmentFlag.AlignVCenter)
        title_row.addWidget(self.model_mini_title, 1)
        mini_layout.addLayout(title_row)

        self.training_status_label = QLabel("Preparing model status...", objectName="ModelMiniText")
        self.training_status_label.setWordWrap(True)
        mini_layout.addWidget(self.training_status_label)

        retrain_mini_btn = QPushButton("⟳  Retrain", objectName="SmallButton")
        retrain_mini_btn.setFixedHeight(26)
        retrain_mini_btn.clicked.connect(self.retrain_current_csv)
        mini_layout.addWidget(retrain_mini_btn)
        sidebar_layout.addWidget(model_mini)

        self._apply_card_shadow(sidebar, blur=24, offset_y=0, opacity=0.07)
        root_layout.addWidget(sidebar)
        root_layout.addWidget(self.pages, stretch=1)
        self.setCentralWidget(central)

    def _scrollable(self, widget):
        """Wrap a page widget in a vertical scroll area so it stays usable when short."""
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.setWidget(widget)
        return scroll

    def setup_shortcuts(self):
        """Register application-wide keyboard shortcuts."""
        predict_sc = QShortcut(QKeySequence("Ctrl+Return"), self)
        predict_sc.activated.connect(self.predict_performance)
        sample_sc = QShortcut(QKeySequence("Ctrl+L"), self)
        sample_sc.activated.connect(self.load_sample_student)
        refresh_sc = QShortcut(QKeySequence("Ctrl+Shift+R"), self)
        refresh_sc.activated.connect(self.refresh_history)
        export_sc = QShortcut(QKeySequence("Ctrl+E"), self)
        export_sc.activated.connect(self.export_predictions)
        theme_sc = QShortcut(QKeySequence("Ctrl+D"), self)
        theme_sc.activated.connect(self.toggle_theme)

    def navigate_to(self, index: int):
        self.pages.setCurrentIndex(index)
        # Auto-refresh the History tab whenever it is opened (keeps it realtime).
        if index == getattr(self, "history_page_index", -1):
            self.refresh_history()
        for button_index, button in enumerate(self.nav_buttons):
            button.setProperty("active", button_index == index)
            button.style().unpolish(button)
            button.style().polish(button)

    def set_button_icon(self, button: QPushButton, icon_name):
        button.setIcon(self.style().standardIcon(icon_name))

    def _gear_icon(self) -> QIcon:
        """Theme-aware gear icon for the Settings tab."""
        name = "gear-dark.svg" if self.theme == "dark" else "gear-light.svg"
        return QIcon(os.path.join(os.path.dirname(__file__), "assets", name))

    # ── Theme handling ──────────────────────────────────────
    def toggle_theme(self):
        """Switch between light and dark themes instantly."""
        self.theme = "dark" if self.theme == "light" else "light"
        apply_chart_theme(self.theme)
        self.setup_style()
        self._refresh_theme_dependent()

    def _refresh_theme_dependent(self):
        """Re-apply inline (non-stylesheet) colors so the toggle is fully instant."""
        c = self.colors
        if hasattr(self, "theme_toggle_btn"):
            self.theme_toggle_btn.setText(
                "☀  Light Mode" if self.theme == "dark" else "🌙  Dark Mode"
            )

        # Model status dot
        self._set_status_dot(getattr(self, "_model_state", "none"))

        # Settings gear icon (theme-aware)
        if getattr(self, "settings_nav_button", None) is not None:
            self.settings_nav_button.setIcon(self._gear_icon())

        # Muted helper labels
        muted_labels = {
            "context_note_label": f"color: {c['muted']};",
            "input_note_label": f"color: {c['muted']}; font-size: 9pt;",
            "dashboard_status_label": f"color: {c['muted']}; font-weight: 600;",
            "model_info_label": f"color: {c['muted']}; font-weight: 600;",
            "setting_app_name": f"color: {c['muted']}; font-weight: 600;",
            "setting_db_path": f"color: {c['muted']}; font-weight: 600;",
            "setting_model_path": f"color: {c['muted']}; font-weight: 600;",
        }
        for attr, style in muted_labels.items():
            widget = getattr(self, attr, None)
            if widget is not None:
                widget.setStyleSheet(style)
        if hasattr(self, "risk_threshold_label"):
            self.risk_threshold_label.setStyleSheet(f"color: {c['primary']}; font-weight: 800;")

        # Probability mini-bars (track + chunk + percentage colors)
        for key, (lbl, bar, pct_lbl, color_key) in getattr(self, "_prob_bar_meta", {}).items():
            color = c[color_key]
            lbl.setStyleSheet(f"color: {c['muted']}; font-size: 9.5pt; font-weight: 700;")
            bar.setStyleSheet(
                f"QProgressBar::chunk {{ background: {color}; border-radius: 5px; }}"
                f"QProgressBar {{ background: {c['scroll_track']}; border: 0; border-radius: 5px; }}"
            )
            pct_lbl.setStyleSheet(f"color: {color}; font-size: 9.5pt; font-weight: 800;")

        if hasattr(self, "predict_progress"):
            self.predict_progress.setStyleSheet(
                f"QProgressBar::chunk {{ background: {c['accent']}; }}"
                f"QProgressBar {{ background: transparent; border: 0; }}"
            )

        # Mark availability badges + entry styles
        if hasattr(self, "mark_rows"):
            self.update_mark_availability()

        # Re-render prediction-dependent visuals with the new palette
        if self.current_prediction:
            self.display_prediction_results(self.current_prediction, show_alert=False)
            self.update_dashboard()
        else:
            if hasattr(self, "risk_badge_label"):
                self.risk_badge_label.setText("Awaiting Prediction")
                self.risk_badge_label.setStyleSheet(
                    f"background: {c['border']}; color: {c['text_secondary']}; "
                    f"border-radius: 10px; padding: 14px 16px; font-weight: 700; font-size: 11pt;"
                )
            for attr in ("predicted_gpa_value", "predicted_cgpa_value", "failure_value", "improvement_card_value"):
                widget = getattr(self, attr, None)
                if widget is not None:
                    widget.setStyleSheet("")

        # Recolor history risk cells under the new palette
        if hasattr(self, "history_table"):
            self.apply_history_filters()

        # Update item color and dynamic stylesheet properties for placeholders on theme toggle
        for combo in (getattr(self, "entry_semester", None), getattr(self, "entry_department", None)):
            if combo is not None:
                placeholder_color = c.get("text_muted", "#9CA3AF")
                combo.setItemData(0, QColor(placeholder_color), Qt.ItemDataRole.ForegroundRole)
                combo.style().unpolish(combo)
                combo.style().polish(combo)

    # ── Responsive layout ───────────────────────────────────
    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._apply_responsive_layout()

    def _apply_responsive_layout(self):
        """Reflow side-by-side panels into a vertical stack on narrow windows."""
        if not hasattr(self, "prediction_body_layout"):
            return
        narrow = self.width() < 1024
        vertical = QBoxLayout.Direction.TopToBottom
        horizontal = QBoxLayout.Direction.LeftToRight
        try:
            self.prediction_body_layout.setDirection(vertical if narrow else horizontal)
            self.prediction_result_panel.setMaximumWidth(16777215 if narrow else 490)
        except RuntimeError:
            pass
        for attr in ("_dash_row1", "_dash_row2"):
            row = getattr(self, attr, None)
            if row is None:
                continue
            try:
                row.setDirection(vertical if narrow else horizontal)
            except RuntimeError:
                pass

    def _update_window_title(self, name: str = "", semester: str = ""):
        if name:
            sem_part = f" · Sem {semester}" if semester else ""
            self.setWindowTitle(f"Academic Analyzer — {name}{sem_part}")
        else:
            self.setWindowTitle("Academic Analyzer")

    def _set_status_dot(self, state: str):
        """state: 'none' | 'training' | 'ready'"""
        self._model_state = state
        color_map = {
            "none": self.colors["risk_high"],
            "training": self.colors["risk_medium"],
            "ready": self.colors["risk_low"],
        }
        if hasattr(self, "model_status_dot"):
            color = color_map.get(state, self.colors["risk_high"])
            self.model_status_dot.setStyleSheet(
                f"background: {color}; border-radius: 6px; min-width: 12px; min-height: 12px; max-width: 12px; max-height: 12px;"
            )
        if state == "training":
            self._dot_pulse_timer.start(700)
        else:
            self._dot_pulse_timer.stop()

    def _pulse_status_dot(self):
        if not hasattr(self, "model_status_dot"):
            return
        self._dot_pulse_state = not self._dot_pulse_state
        color = self.colors["risk_medium"] if self._dot_pulse_state else self.colors["bg_hover"]
        self.model_status_dot.setStyleSheet(
            f"background: {color}; border-radius: 6px; min-width: 12px; min-height: 12px; max-width: 12px; max-height: 12px;"
        )

    def create_prediction_tab(self):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        layout = QHBoxLayout(content)
        layout.setContentsMargins(4, 4, 12, 18)
        layout.setSpacing(18)
        self.prediction_body_layout = layout

        input_panel = QFrame()
        input_panel.setObjectName("InputPanel")
        input_panel.setMinimumWidth(360)
        self.prediction_input_panel = input_panel
        input_layout = QVBoxLayout(input_panel)
        input_layout.setContentsMargins(0, 0, 0, 0)
        input_layout.setSpacing(14)

        result_panel = QFrame()
        result_panel.setObjectName("ResultPanel")
        result_panel.setMinimumWidth(320)
        result_panel.setMaximumWidth(490)
        self.prediction_result_panel = result_panel
        result_layout = QVBoxLayout(result_panel)
        result_layout.setContentsMargins(0, 0, 0, 0)
        result_layout.setSpacing(14)

        # ── Page header ─────────────────────────────────────
        page_title = QLabel("Prediction Workspace", objectName="PageTitle")
        page_subtitle = QLabel("Enter student details, run the model, and review risk guidance in one workspace.")
        page_subtitle.setObjectName("SectionSubtitle")
        page_subtitle.setWordWrap(True)
        input_layout.addWidget(page_title)
        input_layout.addWidget(page_subtitle)

        # ── Inline startup / model banner ────────────────────
        self.startup_banner = QLabel("", objectName="InfoBanner")
        self.startup_banner.setWordWrap(True)
        self.startup_banner.setVisible(False)
        input_layout.addWidget(self.startup_banner)

        # ── Workflow stepper ─────────────────────────────────
        workflow_hint = QFrame()
        workflow_hint.setObjectName("WorkflowHint")
        workflow_layout = QHBoxLayout(workflow_hint)
        workflow_layout.setContentsMargins(14, 10, 14, 10)
        workflow_layout.setSpacing(12)
        self.workflow_steps = []
        for step in ["1. Identify student", "2. Enter academic profile", "3. Predict and review risk"]:
            step_label = QLabel(step, objectName="WorkflowStep")
            step_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            workflow_layout.addWidget(step_label)
            self.workflow_steps.append(step_label)
        input_layout.addWidget(workflow_hint)

        # ── Student Information ──────────────────────────────
        student_box = QGroupBox("Student Information")
        student_grid = QGridLayout(student_box)
        student_grid.setHorizontalSpacing(14)
        student_grid.setVerticalSpacing(10)
        self.entry_name = QLineEdit()
        self.entry_name.setPlaceholderText("Full student name")
        self.entry_semester = self.combo_with_placeholder(
            [str(i) for i in range(1, 9)], "Select your semester"
        )
        self.entry_department = self.combo_with_placeholder(
            DEPARTMENTS, "Select your department"
        )
        student_grid.addWidget(QLabel("Student Name"), 0, 0)
        student_grid.addWidget(self.entry_name, 0, 1)
        student_grid.addWidget(QLabel("Semester (1-8)"), 0, 2)
        student_grid.addWidget(self.entry_semester, 0, 3)
        student_grid.addWidget(QLabel("Department"), 1, 0)
        student_grid.addWidget(self.entry_department, 1, 1, 1, 3)
        student_grid.setColumnStretch(1, 1)
        student_grid.setColumnStretch(3, 1)
        input_layout.addWidget(student_box)

        # ── Prediction Setup ─────────────────────────────────
        setup_box = QGroupBox("Prediction Setup")
        setup_layout = QVBoxLayout(setup_box)
        setup_layout.setSpacing(9)
        self.prediction_group = QButtonGroup(self)
        self.prediction_group.setExclusive(True)
        self.radio_current = QRadioButton("Current semester data I know so far")
        self.radio_previous = QRadioButton("Previous completed semester data")
        self.radio_current.setChecked(True)
        self.prediction_group.addButton(self.radio_current)
        self.prediction_group.addButton(self.radio_previous)
        self.radio_current.toggled.connect(self.update_prediction_context)
        setup_layout.addWidget(self.radio_current)
        setup_layout.addWidget(self.radio_previous)
        self.context_note_label = QLabel("For current semester prediction, leave unavailable marks unchecked.")
        self.context_note_label.setStyleSheet(f"color: {self.colors['muted']};")
        self.context_note_label.setWordWrap(True)
        setup_layout.addWidget(self.context_note_label)
        input_layout.addWidget(setup_box)

        # ── Academic Profile ─────────────────────────────────
        academic_box = QGroupBox("Academic Profile")
        academic_grid = QGridLayout(academic_box)
        academic_grid.setHorizontalSpacing(14)
        academic_grid.setVerticalSpacing(10)
        self.entry_cgpa = self.number_entry("", 0, 4, 2)
        self.entry_prev_gpa = self.number_entry("", 0, 4, 2)
        self.entry_attendance = self.number_entry("", 0, 100, 1)
        self.entry_study_hours = self.number_entry("", 0, 80, 1)
        self.entry_backlog = self.combo([str(i) for i in range(0, 11)], "0")
        self.entry_workload = self.combo([str(i) for i in range(0, 11)], "0")

        # Wire real-time validation on numeric fields
        self._validated_fields = [
            (self.entry_cgpa, "Current CGPA", 0.0, 4.0),
            (self.entry_prev_gpa, "Previous GPA", 0.0, 4.0),
            (self.entry_attendance, "Attendance", 0.0, 100.0),
            (self.entry_study_hours, "Study Hours/Week", 0.0, 80.0),
        ]
        for entry, _, _, _ in self._validated_fields:
            entry.textChanged.connect(self._run_inline_validation)

        academic_grid.addWidget(QLabel("Core Metrics", objectName="FieldGroupTitle"), 0, 0, 1, 2)
        academic_grid.addWidget(QLabel("Assessment Marks", objectName="FieldGroupTitle"), 0, 2, 1, 4)
        left_fields = [
            ("Current CGPA", self.entry_cgpa, "0.00 – 4.00"),
            ("Previous GPA", self.entry_prev_gpa, "0.00 – 4.00"),
            ("Attendance %", self.entry_attendance, "0 – 100"),
            ("Study Hrs / Week", self.entry_study_hours, "0 – 80"),
            ("Backlog Subjects", self.entry_backlog, ""),
            ("Workload Level", self.entry_workload, "1=Low 10=High"),
        ]
        for row, (label, widget, tip) in enumerate(left_fields, 1):
            field_label = QLabel(label)
            if tip:
                field_label.setToolTip(tip)
            academic_grid.addWidget(field_label, row, 0)
            academic_grid.addWidget(widget, row, 1)

        self.assignment_available_var = QCheckBox("Known")
        self.quiz_available_var = QCheckBox("Known")
        self.midterm_available_var = QCheckBox("Known")
        self.final_available_var = QCheckBox("Known")
        for box in [self.assignment_available_var, self.quiz_available_var, self.midterm_available_var,
                    self.final_available_var]:
            box.setChecked(False)
            box.stateChanged.connect(self.update_mark_availability)

        self.entry_assignment = self.number_entry("", 0, 100, 1)
        self.entry_quiz = self.number_entry("", 0, 100, 1)
        self.entry_midterm = self.number_entry("", 0, 100, 1)
        self.entry_final = self.number_entry("", 0, 100, 1)
        self.assignment_status_label = QLabel("Entered", objectName="EstimateBadge")
        self.quiz_status_label = QLabel("Entered", objectName="EstimateBadge")
        self.midterm_status_label = QLabel("Entered", objectName="EstimateBadge")
        self.final_status_label = QLabel("Estimated", objectName="EstimateBadge")
        self.mark_rows = [
            ("Assignment Score", self.entry_assignment, self.assignment_available_var, self.assignment_status_label),
            ("Quiz Score", self.entry_quiz, self.quiz_available_var, self.quiz_status_label),
            ("Midterm Marks", self.entry_midterm, self.midterm_available_var, self.midterm_status_label),
            ("Final Marks", self.entry_final, self.final_available_var, self.final_status_label),
        ]
        for row, (label, entry, checkbox, status_label) in enumerate(self.mark_rows, 1):
            academic_grid.addWidget(QLabel(label), row, 2)
            academic_grid.addWidget(entry, row, 3)
            academic_grid.addWidget(checkbox, row, 4)
            academic_grid.addWidget(status_label, row, 5)
        academic_grid.setColumnStretch(1, 1)
        academic_grid.setColumnStretch(3, 1)
        input_layout.addWidget(academic_box)

        # ── Action Bar ───────────────────────────────────────
        action_bar = QFrame()
        action_bar.setObjectName("ActionBar")
        button_row = QHBoxLayout(action_bar)
        button_row.setContentsMargins(12, 10, 12, 10)
        button_row.setSpacing(10)

        self.predict_button = QPushButton("  Predict Performance", objectName="PrimaryButton")
        self.set_button_icon(self.predict_button, QStyle.StandardPixmap.SP_MediaPlay)
        self.predict_button.setMinimumHeight(46)
        self.predict_button.setMinimumWidth(210)
        self.predict_button.setToolTip("Ctrl+Enter")
        self.predict_button.clicked.connect(self.predict_performance)

        clear_button = QPushButton("Clear Form", objectName="GhostButton")
        self.set_button_icon(clear_button, QStyle.StandardPixmap.SP_DialogResetButton)
        clear_button.setMinimumHeight(46)
        clear_button.clicked.connect(self.clear_form)

        sample_button = QPushButton("Load Sample", objectName="GhostButton")
        self.set_button_icon(sample_button, QStyle.StandardPixmap.SP_DirOpenIcon)
        sample_button.setMinimumHeight(46)
        sample_button.setToolTip("Ctrl+L — Load a sample student profile")
        sample_button.clicked.connect(self.load_sample_student)

        # Inline validation banner (hidden until error)
        self.validation_banner = QLabel("", objectName="ValidationBanner")
        self.validation_banner.setWordWrap(True)
        self.validation_banner.setVisible(False)

        button_row.addWidget(self.predict_button)
        button_row.addWidget(clear_button)
        button_row.addWidget(sample_button)
        button_row.addStretch()
        input_layout.addWidget(action_bar)
        input_layout.addWidget(self.validation_banner)
        input_layout.addStretch()

        # ── Result Panel ─────────────────────────────────────
        result_title = QLabel("Prediction Summary", objectName="PageTitle")
        result_title.setStyleSheet("font-size: 16pt; font-weight: 900; background: transparent;")
        result_subtitle = QLabel("Outcome, risk, confidence, and recommended actions.")
        result_subtitle.setObjectName("SectionSubtitle")
        result_subtitle.setWordWrap(True)
        result_layout.addWidget(result_title)
        result_layout.addWidget(result_subtitle)

        # Risk banner
        self.risk_badge_label = QLabel("Awaiting Prediction", objectName="RiskBadge")
        self.risk_badge_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.risk_badge_label.setStyleSheet(
            f"background: {self.colors['border']}; color: {self.colors['text_secondary']}; "
            f"border-radius: 10px; padding: 14px 16px; font-weight: 700; font-size: 11pt;"
        )
        result_layout.addWidget(self.risk_badge_label)

        self.predict_progress = QProgressBar()
        self.predict_progress.setRange(0, 0)
        self.predict_progress.setTextVisible(False)
        self.predict_progress.setFixedHeight(4)
        self.predict_progress.setStyleSheet(
            f"QProgressBar::chunk {{ background: {self.colors['accent']}; }}"
            f"QProgressBar {{ background: transparent; border: 0; }}"
        )
        self.predict_progress.setVisible(False)
        result_layout.addWidget(self.predict_progress)

        # GPA metric cards row
        card_row_one = QHBoxLayout()
        card_row_one.setSpacing(10)
        self.predicted_gpa_value = self.create_metric_card(card_row_one, "Predicted GPA", "--", "out of 4.0", hero=True)
        self.predicted_cgpa_value = self.create_metric_card(card_row_one, "Predicted CGPA", "--", "cumulative", hero=True)
        result_layout.addLayout(card_row_one)

        # Failure risk + improvement card
        card_row_two = QHBoxLayout()
        card_row_two.setSpacing(10)
        self.failure_value = self.create_metric_card(card_row_two, "Failure Risk", "--", "probability")
        self.improvement_card_value = self.create_metric_card(card_row_two, "Improvement", "--", "probability")
        result_layout.addLayout(card_row_two)

        # Hidden legacy compat label
        self.risk_value = QLabel("--")
        self.risk_value.hide()
        self.model_value = QLabel("--")
        self.model_value.hide()

        # Probability mini-bars section
        self.prob_section = QFrame()
        self.prob_section.setObjectName("ResultSection")
        prob_layout = QVBoxLayout(self.prob_section)
        prob_layout.setContentsMargins(14, 12, 14, 12)
        prob_layout.setSpacing(8)
        prob_title = QLabel("PROBABILITY SIGNALS", objectName="ResultSectionTitle")
        prob_layout.addWidget(prob_title)
        self._prob_bars = {}
        for label, key, color_key in [
            ("Improvement", "improvement", "success"),
            ("Decline", "decline", "warning"),
            ("Failure", "failure", "danger"),
        ]:
            color = self.colors[color_key]
            row_layout = QHBoxLayout()
            row_layout.setSpacing(10)
            lbl = QLabel(label)
            lbl.setFixedWidth(88)
            lbl.setStyleSheet(f"color: {self.colors['muted']}; font-size: 9.5pt; font-weight: 700;")
            bar = QProgressBar()
            bar.setRange(0, 100)
            bar.setValue(0)
            bar.setTextVisible(False)
            bar.setFixedHeight(10)
            bar.setStyleSheet(
                f"QProgressBar::chunk {{ background: {color}; border-radius: 5px; }}"
                f"QProgressBar {{ background: {self.colors['scroll_track']}; border: 0; border-radius: 5px; }}"
            )
            pct_lbl = QLabel("--")
            pct_lbl.setFixedWidth(42)
            pct_lbl.setStyleSheet(f"color: {color}; font-size: 9.5pt; font-weight: 800;")
            pct_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            row_layout.addWidget(lbl)
            row_layout.addWidget(bar, 1)
            row_layout.addWidget(pct_lbl)
            prob_layout.addLayout(row_layout)
            self._prob_bars[key] = (bar, pct_lbl)
            self._prob_bar_meta[key] = (lbl, bar, pct_lbl, color_key)
        result_layout.addWidget(self.prob_section)

        # Recommendations section
        self.reco_section = QFrame()
        self.reco_section.setObjectName("ResultSection")
        reco_layout = QVBoxLayout(self.reco_section)
        reco_layout.setContentsMargins(14, 12, 14, 12)
        reco_layout.setSpacing(8)
        reco_title = QLabel("RECOMMENDED ACTIONS", objectName="ResultSectionTitle")
        reco_layout.addWidget(reco_title)
        self.reco_items_layout = QVBoxLayout()
        self.reco_items_layout.setSpacing(5)
        no_reco = QLabel("Run a prediction to see personalized recommendations.",
                         objectName="SectionSubtitle")
        no_reco.setWordWrap(True)
        self.reco_items_layout.addWidget(no_reco)
        reco_layout.addLayout(self.reco_items_layout)
        result_layout.addWidget(self.reco_section)

        # Model info note
        self.input_note_label = QLabel("No prediction yet. Enter student details and run a prediction.")
        self.input_note_label.setWordWrap(True)
        self.input_note_label.setStyleSheet(f"color: {self.colors['muted']}; font-size: 9pt;")
        result_layout.addWidget(self.input_note_label)
        result_layout.addStretch()

        # Hidden legacy compat (result_label kept for display_prediction_results compat)
        self.result_label = QTextEdit()
        self.result_label.setObjectName("RecommendationPanel")
        self.result_label.setReadOnly(True)
        self.result_label.hide()

        layout.addWidget(input_panel, stretch=3)
        layout.addWidget(result_panel, stretch=2)

        scroll.setWidget(content)
        self.update_prediction_context()
        return scroll

    def create_metric_card(self, parent_layout, label: str, value: str, hint: str, hero: bool = False):
        card = QFrame()
        card.setObjectName("HeroMetricCard" if hero else "MetricCard")
        card.setMinimumHeight(118 if hero else 106)
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(16, 14, 16, 14)
        card_layout.setSpacing(4)
        label_widget = QLabel(label.upper(), objectName="MetricLabel")
        value_widget = QLabel(value, objectName="MetricValue")
        value_widget.setWordWrap(True)
        hint_widget = QLabel(hint, objectName="MetricHint")
        card_layout.addWidget(label_widget)
        card_layout.addWidget(value_widget)
        card_layout.addStretch()
        card_layout.addWidget(hint_widget)
        self._apply_card_shadow(card)
        parent_layout.addWidget(card)
        return value_widget

    def create_dashboard_tab(self):
        page = QWidget()
        page_layout = QVBoxLayout(page)
        page_layout.setContentsMargins(4, 4, 4, 12)
        page_layout.setSpacing(12)
        header = QFrame()
        header.setObjectName("Toolbar")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(12, 10, 12, 10)
        title = QLabel("Visual Dashboard", objectName="PageTitle")
        self.dashboard_status_label = QLabel("Run a prediction to populate analytics.")
        self.dashboard_status_label.setStyleSheet(f"color: {self.colors['muted']}; font-weight: 600;")
        self.export_summary_button = QPushButton("Export Summary", objectName="AccentButton")
        self.set_button_icon(self.export_summary_button, QStyle.StandardPixmap.SP_DialogSaveButton)
        self.export_summary_button.clicked.connect(self.export_prediction_summary)
        self.export_summary_button.setEnabled(False)
        header_layout.addWidget(title)
        header_layout.addWidget(self.dashboard_status_label, stretch=1)
        header_layout.addWidget(self.export_summary_button)
        page_layout.addWidget(header)

        self.dashboard_scroll = DashboardScrollArea()
        self.dashboard_scroll.setWidgetResizable(True)
        self.dashboard_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self.dashboard_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.dashboard_content = QWidget()
        self.dashboard_layout = QVBoxLayout(self.dashboard_content)
        self.dashboard_layout.setContentsMargins(4, 4, 18, 22)
        self.dashboard_layout.setSpacing(16)
        self.dashboard_scroll.setWidget(self.dashboard_content)
        self.show_empty_dashboard()
        page_layout.addWidget(self.dashboard_scroll, stretch=1)
        return page

    def create_model_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(4, 4, 14, 18)
        layout.setSpacing(14)

        title = QLabel("Model Training", objectName="PageTitle")
        layout.addWidget(title)

        status_box = QGroupBox("Current Model")
        status_layout = QGridLayout(status_box)
        self.model_name_value = QLabel("No model loaded")
        self.model_dataset_value = QLabel("Dataset: --")
        self.model_rows_value = QLabel("Rows Used: --")
        self.model_split_value = QLabel("Train/Test Split: --")
        self.model_r2_value = QLabel("R2 Score: --")
        self.model_error_value = QLabel("RMSE / MAE: --")
        for widget in [
            self.model_name_value,
            self.model_dataset_value,
            self.model_rows_value,
            self.model_split_value,
            self.model_r2_value,
            self.model_error_value,
        ]:
            widget.setStyleSheet("font-size: 12pt; font-weight: 700;")
            widget.setWordWrap(True)
        status_layout.addWidget(self.model_name_value, 0, 0, 1, 2)
        status_layout.addWidget(self.model_dataset_value, 1, 0, 1, 2)
        status_layout.addWidget(self.model_rows_value, 2, 0)
        status_layout.addWidget(self.model_split_value, 2, 1)
        status_layout.addWidget(self.model_r2_value, 3, 0)
        status_layout.addWidget(self.model_error_value, 3, 1)
        layout.addWidget(status_box)

        action_box = QGroupBox("Training Actions")
        action_layout = QVBoxLayout(action_box)
        self.training_progress = QProgressBar()
        self.training_progress.setRange(0, 1)
        self.training_progress.setValue(0)
        self.training_progress.setTextVisible(False)
        action_layout.addWidget(self.training_progress)
        button_row = QHBoxLayout()
        load_button = QPushButton("Load Saved Model", objectName="PrimaryButton")
        self.set_button_icon(load_button, QStyle.StandardPixmap.SP_DialogOpenButton)
        load_button.clicked.connect(self.load_saved_model)
        train_button = QPushButton("Select Training CSV", objectName="AccentButton")
        self.set_button_icon(train_button, QStyle.StandardPixmap.SP_DirOpenIcon)
        train_button.clicked.connect(self.select_training_csv)
        retrain_button = QPushButton("Retrain Current CSV", objectName="GhostButton")
        self.set_button_icon(retrain_button, QStyle.StandardPixmap.SP_BrowserReload)
        retrain_button.clicked.connect(self.retrain_current_csv)
        button_row.addWidget(load_button)
        button_row.addWidget(train_button)
        button_row.addWidget(retrain_button)
        button_row.addStretch()
        action_layout.addLayout(button_row)
        layout.addWidget(action_box)

        info_box = QGroupBox("Dataset Requirements")
        info_layout = QVBoxLayout(info_box)
        info = QLabel(
            "Training CSV must include academic feature columns such as current CGPA, previous GPA, attendance, "
            "assessment scores, study hours, backlog subjects, workload level, and target GPA."
        )
        info.setWordWrap(True)
        info.setStyleSheet(f"color: {self.colors['muted']}; font-weight: 600;")
        self.model_info_label = info
        info_layout.addWidget(info)
        layout.addWidget(info_box)
        layout.addStretch()
        return self._scrollable(page)

    def create_settings_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(4, 4, 14, 18)
        layout.setSpacing(14)
        title = QLabel("Settings", objectName="PageTitle")
        layout.addWidget(title)

        app_box = QGroupBox("Application Paths")
        app_layout = QFormLayout(app_box)
        self.setting_app_name = QLabel("Predictive Academic Performance Analyzer v1.0")
        self.setting_db_path = QLabel(os.path.abspath(self.db.db_path))
        self.setting_model_path = QLabel(self.model_cache_path)
        for widget in [self.setting_app_name, self.setting_db_path, self.setting_model_path]:
            widget.setWordWrap(True)
            widget.setStyleSheet(f"color: {self.colors['muted']}; font-weight: 600;")
        app_layout.addRow("Software", self.setting_app_name)
        app_layout.addRow("Database", self.setting_db_path)
        app_layout.addRow("Model Cache", self.setting_model_path)

        folder_row = QHBoxLayout()
        open_db_btn = QPushButton("Open DB Folder", objectName="GhostButton")
        self.set_button_icon(open_db_btn, QStyle.StandardPixmap.SP_DirOpenIcon)
        open_db_btn.clicked.connect(lambda: self._open_folder(os.path.dirname(os.path.abspath(self.db.db_path))))
        open_model_btn = QPushButton("Open Model Folder", objectName="GhostButton")
        self.set_button_icon(open_model_btn, QStyle.StandardPixmap.SP_DirOpenIcon)
        open_model_btn.clicked.connect(lambda: self._open_folder(os.path.dirname(self.model_cache_path)))
        folder_row.addWidget(open_db_btn)
        folder_row.addWidget(open_model_btn)
        folder_row.addStretch()
        app_layout.addRow("", folder_row)
        layout.addWidget(app_box)

        workflow_box = QGroupBox("Workflow Defaults")
        workflow_layout = QVBoxLayout(workflow_box)
        workflow_layout.setSpacing(10)
        self.setting_auto_dashboard = QCheckBox("Open dashboard automatically after prediction")
        self.setting_auto_dashboard.setChecked(False)
        self.setting_risk_alerts = QCheckBox("Show risk alert dialogs for high-risk students")
        self.setting_risk_alerts.setChecked(True)
        workflow_layout.addWidget(self.setting_auto_dashboard)
        workflow_layout.addWidget(self.setting_risk_alerts)

        thresh_row = QHBoxLayout()
        thresh_lbl = QLabel("Risk Alert Threshold:")
        self.risk_threshold_slider = QSlider(Qt.Orientation.Horizontal)
        self.risk_threshold_slider.setRange(10, 90)
        self.risk_threshold_slider.setValue(50)
        self.risk_threshold_slider.setFixedWidth(180)
        self.risk_threshold_label = QLabel("50%")
        self.risk_threshold_label.setStyleSheet(f"color: {self.colors['primary']}; font-weight: 800;")
        self.risk_threshold_slider.valueChanged.connect(
            lambda v: self.risk_threshold_label.setText(f"{v}%")
        )
        thresh_row.addWidget(thresh_lbl)
        thresh_row.addWidget(self.risk_threshold_slider)
        thresh_row.addWidget(self.risk_threshold_label)
        thresh_row.addStretch()
        workflow_layout.addLayout(thresh_row)
        layout.addWidget(workflow_box)

        danger_box = QGroupBox("Data Management")
        danger_layout = QVBoxLayout(danger_box)
        clear_btn = QPushButton("Clear All Prediction History", objectName="DangerButton")
        self.set_button_icon(clear_btn, QStyle.StandardPixmap.SP_TrashIcon)
        clear_btn.setFixedWidth(260)
        clear_btn.clicked.connect(self._clear_all_history)
        danger_layout.addWidget(clear_btn)
        layout.addWidget(danger_box)

        layout.addStretch()
        return self._scrollable(page)

    def create_history_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(4, 4, 4, 12)
        layout.setSpacing(12)
        header_row = QHBoxLayout()
        title = QLabel("Saved Predictions", objectName="PageTitle")
        header_row.addWidget(title)
        header_row.addStretch()
        export_button = QPushButton("Export CSV", objectName="AccentButton")
        self.set_button_icon(export_button, QStyle.StandardPixmap.SP_DialogSaveButton)
        export_button.clicked.connect(self.export_predictions)
        delete_button = QPushButton("Delete Selected", objectName="DangerButton")
        self.set_button_icon(delete_button, QStyle.StandardPixmap.SP_TrashIcon)
        delete_button.clicked.connect(self.delete_selected_prediction)
        header_row.addWidget(export_button)
        header_row.addWidget(delete_button)
        layout.addLayout(header_row)

        # Stats summary bar
        self.history_stats_bar = QFrame()
        self.history_stats_bar.setObjectName("StatsSummaryBar")
        stats_bar_layout = QHBoxLayout(self.history_stats_bar)
        stats_bar_layout.setContentsMargins(14, 8, 14, 8)
        self.history_stats_label = QLabel("No predictions yet.", objectName="WorkflowStep")
        stats_bar_layout.addWidget(self.history_stats_label)
        stats_bar_layout.addStretch()
        layout.addWidget(self.history_stats_bar)

        filter_bar = QFrame()
        filter_bar.setObjectName("Toolbar")
        filter_layout = QHBoxLayout(filter_bar)
        filter_layout.setContentsMargins(12, 10, 12, 10)
        self.history_search = QLineEdit()
        self.history_search.setPlaceholderText("Search name, department, risk, or date")
        self.history_search.textChanged.connect(self.apply_history_filters)
        self.history_risk_filter = self.combo(["All Risks", "Low Risk", "Medium Risk", "High Risk", "Critical Risk"], "All Risks")
        self.history_risk_filter.currentTextChanged.connect(self.apply_history_filters)
        self.history_dept_filter = self.combo(["All Departments"] + DEPARTMENTS, "All Departments")
        self.history_dept_filter.currentTextChanged.connect(self.apply_history_filters)
        self.history_from_enabled = QCheckBox("From")
        self.history_from_enabled.stateChanged.connect(self.apply_history_filters)
        self.history_from_filter = self.date_filter_widget()
        self.history_from_filter.dateChanged.connect(self.apply_history_filters)
        self.history_to_enabled = QCheckBox("To")
        self.history_to_enabled.stateChanged.connect(self.apply_history_filters)
        self.history_to_filter = self.date_filter_widget()
        self.history_to_filter.dateChanged.connect(self.apply_history_filters)
        filter_layout.addWidget(self.history_search, stretch=2)
        filter_layout.addWidget(self.history_risk_filter)
        filter_layout.addWidget(self.history_dept_filter)
        filter_layout.addWidget(self.history_from_enabled)
        filter_layout.addWidget(self.history_from_filter)
        filter_layout.addWidget(self.history_to_enabled)
        filter_layout.addWidget(self.history_to_filter)
        layout.addWidget(filter_bar)

        columns = ["ID", "Name", "Semester", "Department", "Predicted GPA", "Predicted CGPA", "Risk Level", "Date"]
        self.history_table = QTableWidget(0, len(columns))
        self.history_table.setHorizontalHeaderLabels(columns)
        self.history_table.setAlternatingRowColors(True)
        self.history_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.history_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.history_table.verticalHeader().setVisible(False)
        self.history_table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.history_table.customContextMenuRequested.connect(self._show_history_context_menu)
        header = self.history_table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        header.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.history_table.setColumnWidth(0, 64)
        self.history_table.setColumnWidth(2, 102)
        self.history_table.setColumnWidth(4, 136)
        self.history_table.setColumnWidth(5, 150)
        self.history_table.setColumnWidth(6, 136)
        self.history_table.setColumnWidth(7, 184)
        self.history_table.itemSelectionChanged.connect(self.show_history_details)
        layout.addWidget(self.history_table, stretch=1)

        details_box = QGroupBox("Prediction Details")
        details_layout = QVBoxLayout(details_box)
        self.history_details = QTextEdit()
        self.history_details.setReadOnly(True)
        self.history_details.setMinimumHeight(120)
        self.history_details.setPlainText("Select a prediction row to view details.")
        details_layout.addWidget(self.history_details)
        layout.addWidget(details_box)
        return page

    def combo(self, values, current):
        combo = QComboBox()
        combo.addItems([str(value) for value in values])
        combo.setCurrentText(str(current))
        return combo

    def combo_with_placeholder(self, values, placeholder: str):
        """Create a QComboBox with a greyed placeholder as the first item."""
        combo = QComboBox()
        combo.addItem(placeholder)
        combo.addItems([str(v) for v in values])
        combo.setCurrentIndex(0)
        # Style the placeholder item to look muted so it reads as a prompt
        placeholder_color = self.colors.get("text_muted", "#9CA3AF")
        combo.setItemData(0, QColor(placeholder_color), Qt.ItemDataRole.ForegroundRole)
        model = combo.model()
        if model:
            item = model.item(0)
            if item:
                font = item.font()
                font.setItalic(False)
                font.setBold(False)
                item.setFont(font)
                # Make placeholder non-selectable as a real value but still visible
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEnabled)

        # Update styling based on selection (placeholder or real value)
        def handle_index_change(idx):
            combo.setProperty("placeholder_active", idx == 0)
            combo.style().unpolish(combo)
            combo.style().polish(combo)

        combo.currentIndexChanged.connect(handle_index_change)
        combo.setProperty("placeholder_active", True)
        return combo

    def number_entry(self, value, bottom, top, decimals):
        entry = QLineEdit(str(value))
        validator = QDoubleValidator(float(bottom), float(top), decimals)
        validator.setNotation(QDoubleValidator.Notation.StandardNotation)
        entry.setValidator(validator)
        return entry

    def date_filter_widget(self):
        widget = QDateEdit()
        widget.setCalendarPopup(True)
        widget.setDisplayFormat("yyyy-MM-dd")
        widget.setDate(QDate.currentDate())
        widget.setMinimumWidth(128)
        widget.setEnabled(False)
        return widget

    def show_startup_training_options(self):
        if os.path.exists(self.model_cache_path):
            try:
                results = self.ml_engine.load_trained_model(self.model_cache_path)
                self.training_complete = True
                self.training_csv_path = results.get("csv_path")
                self.on_training_complete(results, loaded_from_cache=True)
                # Show non-blocking inline banner instead of blocking dialog
                metrics = results.get("best_metrics", {}) or {}
                model_name = results.get("best_model", "Model")
                r2 = metrics.get("r2_score", 0) * 100
                if hasattr(self, "startup_banner"):
                    self.startup_banner.setText(
                        f"✓ Saved model loaded: {model_name}  |  R² {r2:.1f}%  —  "
                        "Ready to predict. Use Tools > Retrain Current CSV to refresh."
                    )
                    self.startup_banner.setObjectName("SuccessBanner")
                    self.startup_banner.setVisible(True)
                    self.startup_banner.style().unpolish(self.startup_banner)
                    self.startup_banner.style().polish(self.startup_banner)
                    QTimer.singleShot(8000, lambda: self.startup_banner.setVisible(False))
            except Exception as error:
                if hasattr(self, "startup_banner"):
                    self.startup_banner.setText(
                        f"⚠ Saved model could not be loaded: {error}. "
                        "Go to Tools > Select Training CSV to re-train."
                    )
                    self.startup_banner.setObjectName("ValidationBanner")
                    self.startup_banner.setVisible(True)
                    self.startup_banner.style().unpolish(self.startup_banner)
                    self.startup_banner.style().polish(self.startup_banner)
                self._set_status_dot("none")
        else:
            # Show inline no-model banner instead of blocking QMessageBox.question
            if hasattr(self, "startup_banner"):
                self.startup_banner.setText(
                    "⚠ No trained model found. Go to ‘Model Training’ or use "
                    "Tools > Select Training CSV to train a model before predicting."
                )
                self.startup_banner.setObjectName("InfoBanner")
                self.startup_banner.setVisible(True)
                self.startup_banner.style().unpolish(self.startup_banner)
                self.startup_banner.style().polish(self.startup_banner)
            self.training_status_label.setText("No trained model loaded")
            self._set_status_dot("none")
            self.update_model_panel(None)

    def format_training_stats(self, results: dict) -> str:
        metrics = results.get("best_metrics", {}) or {}
        summary = results.get("training_summary", {}) or {}
        csv_path = results.get("csv_path") or self.training_csv_path or ""
        dataset_name = os.path.basename(csv_path) if csv_path else "Unknown"
        rows_used = summary.get("training_rows") or summary.get("rows_after_cleaning") or summary.get("rows_loaded") or 0
        train_rows = summary.get("train_rows")
        test_rows = summary.get("test_rows")
        split_text = f"{train_rows:,} train / {test_rows:,} test" if train_rows is not None and test_rows is not None else "Retrain once to refresh saved split stats"
        return (
            f"Dataset: {dataset_name}\n"
            f"Best Model: {results.get('best_model', 'Unknown')}\n"
            f"Rows Used: {rows_used:,}\n"
            f"Train/Test Split: {split_text}\n"
            f"R2 Score: {metrics.get('r2_score', 0) * 100:.2f}%\n"
            f"RMSE: {metrics.get('rmse', 0):.4f}\n"
            f"MAE: {metrics.get('mae', 0):.4f}"
        )

    def update_model_panel(self, results: dict | None = None):
        if not hasattr(self, "model_name_value"):
            return
        if not results:
            self.model_name_value.setText("No model loaded")
            self.model_dataset_value.setText("Dataset: --")
            self.model_rows_value.setText("Rows Used: --")
            self.model_split_value.setText("Train/Test Split: --")
            self.model_r2_value.setText("R2 Score: --")
            self.model_error_value.setText("RMSE / MAE: --")
            return

        metrics = results.get("best_metrics", {}) or {}
        summary = results.get("training_summary", {}) or {}
        csv_path = results.get("csv_path") or self.training_csv_path or ""
        dataset_name = os.path.basename(csv_path) if csv_path else "Unknown"
        rows_used = summary.get("training_rows") or summary.get("rows_after_cleaning") or summary.get("rows_loaded") or 0
        train_rows = summary.get("train_rows")
        test_rows = summary.get("test_rows")
        split_text = f"{train_rows:,} train / {test_rows:,} test" if train_rows is not None and test_rows is not None else "--"

        self.model_name_value.setText(f"Best Model: {results.get('best_model', 'Unknown')}")
        self.model_dataset_value.setText(f"Dataset: {dataset_name}")
        self.model_rows_value.setText(f"Rows Used: {rows_used:,}")
        self.model_split_value.setText(f"Train/Test Split: {split_text}")
        self.model_r2_value.setText(f"R2 Score: {metrics.get('r2_score', 0) * 100:.2f}%")
        self.model_error_value.setText(f"RMSE / MAE: {metrics.get('rmse', 0):.4f} / {metrics.get('mae', 0):.4f}")

    def ask_startup_model_action(self, results: dict):
        """Legacy – kept for compatibility; startup_banner replaces blocking dialog."""
        pass

    def ask_first_training_action(self):
        """Legacy – kept for compatibility; startup_banner replaces blocking dialog."""
        pass

    def load_saved_model(self):
        if not os.path.exists(self.model_cache_path):
            QMessageBox.warning(self, "No Saved Model", "No saved trained model was found.")
            return
        try:
            results = self.ml_engine.load_trained_model(self.model_cache_path)
            self.training_complete = True
            self.training_csv_path = results.get("csv_path")
            self.on_training_complete(results, loaded_from_cache=True)
            QMessageBox.information(self, "Model Loaded", self.format_training_stats(results))
        except Exception as error:
            QMessageBox.critical(self, "Load Failed", f"Could not load saved model:\n{error}")

    def select_training_csv(self):
        filepath, _ = QFileDialog.getOpenFileName(
            self,
            "Select Training CSV",
            os.path.dirname(__file__),
            "CSV files (*.csv);;All files (*.*)",
        )
        if filepath:
            self.training_csv_path = filepath
            self.initialize_ml_models(filepath)

    def retrain_current_csv(self):
        if self.training_csv_path and os.path.exists(self.training_csv_path):
            self.initialize_ml_models(self.training_csv_path)
        else:
            self.select_training_csv()

    def initialize_ml_models(self, csv_path: str):
        if self.training_worker and self.training_worker.isRunning():
            QMessageBox.information(self, "Training In Progress", "Model training is already running.")
            return
        self.training_status_label.setText("Training models...")
        self._set_status_dot("training")
        if hasattr(self, "training_progress"):
            self.training_progress.setRange(0, 0)
        self.training_complete = False
        self.training_worker = TrainingWorker(self.ml_engine, csv_path, self.model_cache_path)
        self.training_worker.finished_ok.connect(self.on_training_complete)
        self.training_worker.failed.connect(self.on_training_failed)
        self.training_worker.start()

    def on_training_failed(self, error: str):
        self.training_status_label.setText("Training failed")
        self._set_status_dot("none")
        if hasattr(self, "training_progress"):
            self.training_progress.setRange(0, 1)
            self.training_progress.setValue(0)
        QMessageBox.critical(self, "Training Failed", f"Could not train from CSV:\n{error}")

    def on_training_complete(self, results: dict, loaded_from_cache: bool = False):
        self.training_complete = True
        self.training_csv_path = results.get("csv_path") or self.training_csv_path
        metrics = results.get("best_metrics", {}) or {}
        label = "Loaded" if loaded_from_cache else "Trained"
        self.training_status_label.setText(
            f"{label}: {results.get('best_model', 'Model')} | R² {metrics.get('r2_score', 0) * 100:.1f}%"
        )
        self._set_status_dot("ready")
        self.update_model_panel(results)
        if hasattr(self, "training_progress"):
            self.training_progress.setRange(0, 1)
            self.training_progress.setValue(1)
        if results.get("save_warning"):
            QMessageBox.warning(self, "Model Save Warning", f"Training completed, but the model was not saved:\n{results['save_warning']}")
        if not loaded_from_cache:
            QMessageBox.information(self, "Training Complete", self.format_training_stats(results))

    def update_prediction_context(self):
        previous_mode = self.radio_previous.isChecked()
        self.context_note_label.setText(
            "Previous semester mode expects all assessment marks to be known."
            if previous_mode
            else "For current semester prediction, leave unavailable marks unchecked. Missing scores will be estimated."
        )
        if previous_mode:
            for _, _, checkbox, _ in self.mark_rows:
                checkbox.setChecked(True)
        self.update_mark_availability()

    def update_mark_availability(self):
        estimate_text = "Estimated"
        for _, entry, checkbox, status_label in self.mark_rows:
            entry.setEnabled(checkbox.isChecked())
            if checkbox.isChecked():
                entry.setStyleSheet("")
                status_label.setText("Entered")
                status_label.setStyleSheet(
                    f"background: {self.colors['success_soft']}; color: {self.colors['success']}; "
                    f"border: 1px solid {self.colors['success_border']}; border-radius: 6px; padding: 4px 8px; font-weight: 700; font-size: 8pt;"
                )
            else:
                entry.setStyleSheet(
                    f"background: {self.colors['disabled_bg']}; color: {self.colors['disabled_text']}; "
                    f"border: 1.5px solid {self.colors['border']}; border-radius: 8px;"
                )
                status_label.setText(estimate_text)
                status_label.setStyleSheet(
                    f"background: {self.colors['warning_soft']}; color: {self.colors['warning']}; "
                    f"border: 1px solid {self.colors['warning_border']}; border-radius: 6px; padding: 4px 8px; font-weight: 700; font-size: 8pt;"
                )

    def estimate_missing_score(self, cgpa: float, previous_gpa: float, attendance: float) -> float:
        gpa_component = ((cgpa + previous_gpa) / 2.0) * 25.0
        attendance_component = attendance * 0.22
        return round(max(0.0, min(100.0, (gpa_component * 0.78) + attendance_component)), 1)

    def get_optional_score(self, entry: QLineEdit, available_box: QCheckBox, label: str, estimate: float):
        if not available_box.isChecked():
            return estimate, True
        if not entry.text().strip():
            raise ValueError(f"{label} is marked as known, so please enter it or uncheck Known")
        try:
            value = float(entry.text())
        except ValueError:
            raise ValueError(f"{label} must be a number")
        if not 0 <= value <= 100:
            raise ValueError(f"{label} must be between 0 and 100")
        return value, False

    def validate_number_field(self, entry: QLineEdit, label: str, low: float, high: float):
        text = entry.text().strip()
        if not text:
            raise ValueError(f"{label} is required")
        try:
            value = float(text)
        except ValueError:
            raise ValueError(f"{label} must be a number")
        if not low <= value <= high:
            raise ValueError(f"{label} must be between {low:g} and {high:g}")
        return value

    def collect_student_data(self) -> dict:
        cgpa = float(self.entry_cgpa.text())
        previous_gpa = float(self.entry_prev_gpa.text())
        attendance = float(self.entry_attendance.text())
        estimate = self.estimate_missing_score(cgpa, previous_gpa, attendance)

        assignment, assignment_estimated = self.get_optional_score(self.entry_assignment, self.assignment_available_var, "Assignment score", estimate)
        quiz, quiz_estimated = self.get_optional_score(self.entry_quiz, self.quiz_available_var, "Quiz score", estimate)
        midterm, midterm_estimated = self.get_optional_score(self.entry_midterm, self.midterm_available_var, "Midterm marks", estimate)
        final, final_estimated = self.get_optional_score(self.entry_final, self.final_available_var, "Final marks", estimate)

        unavailable_scores = []
        if assignment_estimated:
            unavailable_scores.append("assignment score")
        if quiz_estimated:
            unavailable_scores.append("quiz score")
        if midterm_estimated:
            unavailable_scores.append("midterm marks")
        if final_estimated:
            unavailable_scores.append("final marks")

        return {
            "current_cgpa": cgpa,
            "previous_gpa": previous_gpa,
            "attendance": attendance,
            "assignment_score": assignment,
            "quiz_score": quiz,
            "midterm_marks": midterm,
            "final_marks": final,
            "study_hours_week": float(self.entry_study_hours.text()),
            "backlog_subjects": int(self.entry_backlog.currentText()),
            "workload_level": int(self.entry_workload.currentText()),
            "grades": [{
                "prediction_context": "previous" if self.radio_previous.isChecked() else "current",
                "estimated_missing_scores": unavailable_scores,
                "estimated_score_value": estimate if unavailable_scores else None,
            }],
        }

    def _run_inline_validation(self):
        """Real-time field validation — marks fields red and shows/hides the validation banner."""
        if not hasattr(self, "_validated_fields") or not hasattr(self, "validation_banner"):
            return
        errors = []
        for entry, label, low, high in self._validated_fields:
            text = entry.text().strip()
            is_bad = False
            if not text:
                is_bad = True
                errors.append(f"{label} is required")
            else:
                try:
                    val = float(text)
                    if not (low <= val <= high):
                        is_bad = True
                        errors.append(f"{label} must be {low:g}–{high:g}")
                except ValueError:
                    is_bad = True
                    errors.append(f"{label} must be a number")
            entry.setProperty("invalid", "true" if is_bad else "false")
            entry.style().unpolish(entry)
            entry.style().polish(entry)

        if errors:
            self.validation_banner.setText("⚠  " + "  •  ".join(errors))
            self.validation_banner.setVisible(True)
            if hasattr(self, "predict_button"):
                self.predict_button.setEnabled(False)
        else:
            self.validation_banner.setVisible(False)
            if hasattr(self, "predict_button"):
                self.predict_button.setEnabled(True)

    def _get_semester(self) -> int:
        """Return the selected semester as int, or raise ValueError if placeholder is still shown."""
        idx = self.entry_semester.currentIndex()
        if idx <= 0:
            raise ValueError("Please select a semester")
        return int(self.entry_semester.currentText())

    def _get_department(self) -> str:
        """Return the selected department, or raise ValueError if placeholder is still shown."""
        idx = self.entry_department.currentIndex()
        if idx <= 0:
            raise ValueError("Please select a department")
        return self.entry_department.currentText()

    def validate_inputs(self):
        try:
            self._get_semester()
            self._get_department()
            required = [
                (self.entry_cgpa, "Current CGPA", 0.0, 4.0),
                (self.entry_prev_gpa, "Previous GPA", 0.0, 4.0),
                (self.entry_attendance, "Attendance", 0.0, 100.0),
                (self.entry_study_hours, "Study hours per week", 0.0, 80.0),
            ]
            for entry, label, low, high in required:
                self.validate_number_field(entry, label, low, high)
            self.collect_student_data()
            return True, ""
        except ValueError as error:
            return False, str(error) or "Please enter valid numeric values"

    def calculate_predicted_cgpa(self, current_cgpa: float, predicted_gpa: float, semester: int) -> float:
        completed_semesters = max(0, semester - 1)
        if completed_semesters == 0:
            return round(max(0.0, min(4.0, predicted_gpa)), 2)
        predicted_cgpa = ((current_cgpa * completed_semesters) + predicted_gpa) / (completed_semesters + 1)
        return round(max(0.0, min(4.0, predicted_cgpa)), 2)

    def predict_performance(self):
        if not self.training_complete and not self.ml_engine.is_trained:
            if hasattr(self, "startup_banner"):
                self.startup_banner.setText(
                    "⚠ No trained model loaded. Go to Model Training or use Tools > Select Training CSV."
                )
                self.startup_banner.setObjectName("ValidationBanner")
                self.startup_banner.setVisible(True)
                self.startup_banner.style().unpolish(self.startup_banner)
                self.startup_banner.style().polish(self.startup_banner)
            return

        is_valid, error_msg = self.validate_inputs()
        if not is_valid:
            if hasattr(self, "validation_banner"):
                self.validation_banner.setText(f"⚠  {error_msg}")
                self.validation_banner.setVisible(True)
            return

        if self.prediction_worker and self.prediction_worker.isRunning():
            return

        student_data = self.collect_student_data()
        self.predict_button.setEnabled(False)
        self.predict_button.setText("⏳  Predicting...")
        if hasattr(self, "validation_banner"):
            self.validation_banner.setVisible(False)

        if hasattr(self, "predict_progress"):
            self.predict_progress.setVisible(True)

        # Show spinner in result panel
        if hasattr(self, "risk_badge_label"):
            self.risk_badge_label.setText("Computing prediction...")
            self.risk_badge_label.setStyleSheet(
                f"background: {self.colors['accent']}; color: white; border-radius: 10px; "
                f"padding: 14px 16px; font-weight: 800; font-size: 12pt;"
            )

        self._pending_student_data = student_data
        self.prediction_worker = PredictionWorker(self.ml_engine, student_data)
        self.prediction_worker.finished_ok.connect(self._on_prediction_finished)
        self.prediction_worker.failed.connect(self._on_prediction_failed)
        self.prediction_worker.start()

    def _on_prediction_finished(self, prediction: dict):
        try:
            student_data = self._pending_student_data
            prediction["predicted_cgpa"] = self.calculate_predicted_cgpa(
                student_data.get("current_cgpa", 0),
                prediction.get("predicted_gpa", 0),
                self._get_semester(),
            )
            prediction["risk_level"] = RiskAssessmentModule.assess_risk(
                prediction["predicted_gpa"], prediction["failure_probability"]
            )
            prediction["recommendations"] = RecommendationEngine.generate_recommendations(student_data, prediction)
            self.current_prediction = prediction
            self.current_student_data = student_data
            self.save_prediction_to_db(student_data, prediction)
            self.display_prediction_results(prediction)
            self.update_dashboard()
            self.refresh_history()
            # Update window title
            name = self.entry_name.text().strip()
            semester = str(self._get_semester())
            self._update_window_title(name, semester)
            if not hasattr(self, "setting_auto_dashboard") or self.setting_auto_dashboard.isChecked():
                self.navigate_to(1)
        except Exception as error:
            QMessageBox.critical(self, "Prediction Error", f"Failed to process prediction:\n{error}")
        finally:
            self.predict_button.setEnabled(True)
            self.predict_button.setText("  Predict Performance")
            if hasattr(self, "predict_progress"):
                self.predict_progress.setVisible(False)

    def _on_prediction_failed(self, error: str):
        if hasattr(self, "risk_badge_label"):
            self.risk_badge_label.setText("Prediction Failed")
            self.risk_badge_label.setStyleSheet(
                f"background: {self.colors['danger']}; color: white; border-radius: 10px; "
                f"padding: 14px 16px; font-weight: 800; font-size: 12pt;"
            )
        QMessageBox.critical(self, "Prediction Error", f"Failed to make prediction:\n{error}")
        self.predict_button.setEnabled(True)
        self.predict_button.setText("  Predict Performance")
        if hasattr(self, "predict_progress"):
            self.predict_progress.setVisible(False)

    def save_prediction_to_db(self, student_data: dict, prediction: dict):
        try:
            name = self.entry_name.text().strip() or "Unknown"
            student_id = self.db.add_student(
                name,
                self._get_semester(),
                self._get_department(),
            )
            self.current_student_id = student_id
            self.db.add_academic_record(student_id, student_data)
            self.db.add_prediction(student_id, prediction)
        except Exception as error:
            print(f"Database error: {error}")

    def display_prediction_results(self, prediction: dict, show_alert: bool = True):
        risk_color = {
            "Low Risk": self.colors["success"],
            "Medium Risk": self.colors["warning"],
            "High Risk": self.colors["danger"],
            "Critical Risk": self.colors["critical"],
        }.get(prediction["risk_level"], self.colors["ink"])
        metrics = prediction.get("metrics", {}) or {}

        # — Risk banner
        if hasattr(self, "risk_badge_label"):
            self.risk_badge_label.setText(prediction["risk_level"].upper())
            self.risk_badge_label.setStyleSheet(
                f"background: {risk_color}; color: white; border-radius: 10px; "
                f"padding: 14px 16px; font-weight: 800; font-size: 13pt; letter-spacing: 0.3px;"
            )

        # — GPA metric cards
        self.predicted_gpa_value.setText(f"{prediction['predicted_gpa']:.2f}")
        gpa_val = prediction['predicted_gpa']
        gpa_color = (
            self.colors["success"] if gpa_val >= 3.0
            else self.colors["warning"] if gpa_val >= 2.0
            else self.colors["danger"]
        )
        self.predicted_gpa_value.setStyleSheet(
            f"color: {gpa_color}; background: transparent; font-size: 22pt; font-weight: 900;"
        )
        self.predicted_cgpa_value.setText(f"{prediction.get('predicted_cgpa', 0):.2f}")

        # — Failure + improvement cards
        self.failure_value.setText(f"{prediction['failure_probability']:.1f}%")
        fp = prediction['failure_probability']
        fail_color = self.colors["danger"] if fp > 50 else self.colors["warning"] if fp > 25 else self.colors["success"]
        self.failure_value.setStyleSheet(
            f"color: {fail_color}; background: transparent; font-size: 22pt; font-weight: 900;"
        )
        if hasattr(self, "improvement_card_value"):
            self.improvement_card_value.setText(f"{prediction['improvement_probability']:.1f}%")

        # — Probability mini-bars
        if hasattr(self, "_prob_bars"):
            for key, val in [
                ("improvement", prediction["improvement_probability"]),
                ("decline", prediction["decline_probability"]),
                ("failure", prediction["failure_probability"]),
            ]:
                bar, lbl = self._prob_bars[key]
                bar.setValue(int(val))
                lbl.setText(f"{val:.1f}%")

        # — Recommendations list
        if hasattr(self, "reco_items_layout"):
            # Clear old items
            while self.reco_items_layout.count():
                item = self.reco_items_layout.takeAt(0)
                if item.widget():
                    item.widget().deleteLater()
            recos = prediction.get("recommendations", [])
            if recos:
                for i, rec in enumerate(recos, 1):
                    lbl = QLabel(f"{i}. {rec}", objectName="RecommendationItem")
                    lbl.setWordWrap(True)
                    self.reco_items_layout.addWidget(lbl)
            else:
                placeholder = QLabel("No specific recommendations generated.",
                                     objectName="SectionSubtitle")
                placeholder.setWordWrap(True)
                self.reco_items_layout.addWidget(placeholder)

        # — Model info note
        input_meta = (self.current_student_data or {}).get("grades", [{}])[0]
        estimated_scores = input_meta.get("estimated_missing_scores", [])
        note_parts = [
            f"Model: {prediction['model_used']}  |  "
            f"R² {metrics.get('r2_score', 0):.4f}  |  "
            f"RMSE {metrics.get('rmse', 0):.4f}"
        ]
        if estimated_scores:
            note_parts.append(
                f"Note: {', '.join(estimated_scores).title()} estimated at "
                f"{input_meta.get('estimated_score_value')}/100."
            )
        self.input_note_label.setText("  •  ".join(note_parts))

        # Legacy result_label update (kept for export compatibility)
        lines = [
            f"Predicted GPA: {prediction['predicted_gpa']:.2f} / 4.0",
            f"Predicted CGPA: {prediction.get('predicted_cgpa', 0):.2f} / 4.0",
            f"Risk Level: {prediction['risk_level']}",
            f"Improvement: {prediction['improvement_probability']:.1f}%  |  "
            f"Decline: {prediction['decline_probability']:.1f}%  |  "
            f"Failure: {prediction['failure_probability']:.1f}%",
        ]
        if hasattr(self, "result_label"):
            self.result_label.setPlainText("\n".join(lines))

        # — Risk alert
        show_alerts = show_alert and (not hasattr(self, "setting_risk_alerts") or self.setting_risk_alerts.isChecked())
        if show_alerts and prediction["risk_level"] in ["High Risk", "Critical Risk"]:
            QMessageBox.warning(
                self,
                "Risk Alert",
                f"{prediction['risk_level']} detected for this student.\n\n"
                f"Predicted GPA: {prediction['predicted_gpa']:.2f}\n"
                f"Predicted CGPA: {prediction.get('predicted_cgpa', 0):.2f}\n"
                f"Failure Probability: {prediction['failure_probability']:.1f}%\n\n"
                "Please review recommendations immediately.",
            )

    def clear_layout(self, layout):
        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            child_layout = item.layout()
            if widget:
                widget.deleteLater()
            elif child_layout:
                self.clear_layout(child_layout)

    def chart_card(self, title: str, chart_widget, minimum_height: int = 470):
        box = QGroupBox()
        box.setObjectName("ChartCard")
        layout = QVBoxLayout(box)
        layout.setContentsMargins(12, 18, 12, 12)
        box.setMinimumHeight(minimum_height + 58)
        box.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        chart_widget.setMinimumHeight(minimum_height)
        chart_widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        if hasattr(self, "dashboard_scroll"):
            self.dashboard_scroll.register_scroll_child(chart_widget)
        self._apply_card_shadow(box)
        # Smooth hover-lift animation on the card's shadow.
        animator = CardHoverAnimator(box, box.graphicsEffect())
        animator.attach(box)
        animator.attach(chart_widget)
        box._hover_animator = animator
        layout.addWidget(chart_widget)
        return box

    def create_dashboard_summary_cards(self, student_data: dict, prediction: dict):
        row = QHBoxLayout()
        self.create_metric_card(row, "Predicted GPA", f"{prediction.get('predicted_gpa', 0):.2f}", "forecast")
        self.create_metric_card(row, "Predicted CGPA", f"{prediction.get('predicted_cgpa', 0):.2f}", "cumulative forecast")
        risk_label = self.create_metric_card(row, "Risk Level", prediction.get("risk_level", "--"), "classification")
        risk_color = {
            "Low Risk": self.colors["success"],
            "Medium Risk": self.colors["warning"],
            "High Risk": self.colors["danger"],
            "Critical Risk": self.colors["critical"],
        }.get(prediction.get("risk_level"), self.colors["ink"])
        risk_label.setStyleSheet(f"color: {risk_color}; background: transparent; font-size: 20pt; font-weight: 900;")
        self.create_metric_card(row, "Attendance", f"{student_data.get('attendance', 0):.1f}%", "current")
        self.create_metric_card(row, "Failure Risk", f"{prediction.get('failure_probability', 0):.1f}%", "probability")
        return row

    def show_empty_dashboard(self):
        self._dash_row1 = None
        self._dash_row2 = None
        self._dash_summary_row = None
        self.clear_layout(self.dashboard_layout)
        if hasattr(self, "dashboard_status_label"):
            self.dashboard_status_label.setText("Run a prediction to populate analytics.")
        if hasattr(self, "export_summary_button"):
            self.export_summary_button.setEnabled(False)
        empty = QGroupBox("Dashboard")
        layout = QVBoxLayout(empty)
        label = QLabel("No prediction yet. Complete the prediction form to generate visual analytics.")
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label.setStyleSheet(f"font-size: 14pt; font-weight: 800; color: {self.colors['muted']}; padding: 42px;")
        layout.addWidget(label)
        self.dashboard_layout.addWidget(empty)
        self.dashboard_layout.addStretch()

    def update_dashboard(self):
        self.clear_layout(self.dashboard_layout)
        if not self.current_prediction:
            self.show_empty_dashboard()
            return
        try:
            student_data = self.current_student_data or self.collect_student_data()
            if hasattr(self, "dashboard_status_label"):
                self.dashboard_status_label.setText(
                    f"{self.entry_name.text().strip() or 'Current student'} | {self.current_prediction.get('risk_level', '')}"
                )
            if hasattr(self, "export_summary_button"):
                self.export_summary_button.setEnabled(True)
            summary_row = self.create_dashboard_summary_cards(student_data, self.current_prediction)
            self._dash_summary_row = summary_row
            self.dashboard_layout.addLayout(summary_row)
            first_chart_row = QHBoxLayout()
            first_chart_row.setSpacing(14)
            self._dash_row1 = first_chart_row
            first_chart_row.addWidget(
                self.chart_card(
                    "Performance Comparison",
                    self.viz_dashboard.create_performance_comparison_chart(student_data, self.current_prediction),
                    390,
                )
            )
            first_chart_row.addWidget(
                self.chart_card(
                    "Probability Signals",
                    self.viz_dashboard.create_risk_probability_chart(self.current_prediction),
                    390,
                )
            )
            self.dashboard_layout.addLayout(first_chart_row)

            second_chart_row = QHBoxLayout()
            second_chart_row.setSpacing(14)
            self._dash_row2 = second_chart_row
            second_chart_row.addWidget(
                self.chart_card(
                    "Attendance vs Performance",
                    self.viz_dashboard.create_attendance_correlation_chart(student_data),
                    390,
                )
            )
            second_chart_row.addWidget(
                self.chart_card(
                    "GPA Progression",
                    self.viz_dashboard.create_gpa_progression_chart(student_data, self.current_prediction),
                    390,
                )
            )
            self.dashboard_layout.addLayout(second_chart_row)
            self.dashboard_layout.addStretch()
            self._apply_responsive_layout()
        except Exception as error:
            label = QLabel(f"Error creating dashboard: {error}")
            self.dashboard_layout.addWidget(label)

    def _default_export_name(self, extension: str) -> str:
        """Build a default filename: <StudentName>_<YYYY-MM-DD>.<ext>."""
        import re
        from datetime import date
        name = self.entry_name.text().strip() if hasattr(self, "entry_name") else ""
        safe = re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_") or "student"
        return f"{safe}_{date.today().isoformat()}.{extension}"

    def export_prediction_summary(self):
        if not self.current_prediction:
            QMessageBox.warning(self, "No Prediction", "Run a prediction before exporting a summary.")
            return
        default_path = os.path.join(os.path.dirname(__file__), self._default_export_name("png"))
        filepath, _ = QFileDialog.getSaveFileName(
            self,
            "Export Prediction Summary",
            default_path,
            "PNG image (*.png);;PDF file (*.pdf);;All files (*.*)",
        )
        if not filepath:
            return
        if not filepath.lower().endswith((".png", ".pdf")):
            filepath += ".png"
        try:
            from matplotlib import pyplot as plt
            fig = create_prediction_dashboard_figure(self.current_student_data or {}, self.current_prediction, dpi=220)
            fig.savefig(filepath, bbox_inches="tight", dpi=220)
            plt.close(fig)
            QMessageBox.information(self, "Export Complete", f"Summary exported to:\n{filepath}")
        except Exception as error:
            QMessageBox.critical(self, "Export Failed", f"Could not export summary:\n{error}")

    def refresh_history(self):
        self.all_predictions = self.db.get_all_predictions()
        self.apply_history_filters()

    def apply_history_filters(self):
        if not hasattr(self, "history_table"):
            return
        predictions = list(self.all_predictions)
        search = self.history_search.text().strip().lower() if hasattr(self, "history_search") else ""
        risk = self.history_risk_filter.currentText() if hasattr(self, "history_risk_filter") else "All Risks"
        department = self.history_dept_filter.currentText() if hasattr(self, "history_dept_filter") else "All Departments"
        date_from = (
            self.history_from_filter.date().toString("yyyy-MM-dd")
            if hasattr(self, "history_from_enabled") and self.history_from_enabled.isChecked()
            else ""
        )
        date_to = (
            self.history_to_filter.date().toString("yyyy-MM-dd")
            if hasattr(self, "history_to_enabled") and self.history_to_enabled.isChecked()
            else ""
        )
        if hasattr(self, "history_from_filter"):
            self.history_from_filter.setEnabled(self.history_from_enabled.isChecked())
        if hasattr(self, "history_to_filter"):
            self.history_to_filter.setEnabled(self.history_to_enabled.isChecked())

        def matches(pred):
            timestamp = str(pred.get("timestamp", ""))
            haystack = " ".join([
                str(pred.get("name", "")),
                str(pred.get("department", "")),
                str(pred.get("risk_level", "")),
                timestamp,
            ]).lower()
            if search and search not in haystack:
                return False
            if risk != "All Risks" and pred.get("risk_level") != risk:
                return False
            if department != "All Departments" and pred.get("department") != department:
                return False
            date_value = timestamp[:10]
            if date_from and date_value < date_from:
                return False
            if date_to and date_value > date_to:
                return False
            return True

        predictions = [pred for pred in predictions if matches(pred)]
        self.history_table.setRowCount(len(predictions))
        for row, pred in enumerate(predictions):
            risk = pred.get("risk_level", "")
            values = [
                pred.get("prediction_id", ""),
                pred.get("name", ""),
                pred.get("semester", ""),
                pred.get("department", ""),
                f"{pred.get('predicted_gpa', 0):.2f}",
                f"{pred.get('predicted_cgpa') or 0:.2f}",
                risk,
                pred.get("timestamp", ""),
            ]
            for col, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                if col == 0:
                    item.setData(Qt.ItemDataRole.UserRole, pred.get("prediction_id"))
                if col == 6:
                    item.setForeground(self.risk_brush(risk))
                    if risk in ("High Risk", "Critical Risk"):
                        item.setBackground(QBrush(QColor(254, 242, 242)))
                self.history_table.setItem(row, col, item)
        if not predictions:
            if hasattr(self, "history_details"):
                self.history_details.setPlainText("No predictions match the current filters.")

        # Update summary stats bar
        if hasattr(self, "history_stats_label") and self.all_predictions:
            total = len(self.all_predictions)
            shown = len(predictions)
            high = sum(1 for p in self.all_predictions if p.get("risk_level") in ("High Risk", "Critical Risk"))
            avg_gpa = sum(p.get("predicted_gpa", 0) for p in self.all_predictions) / total if total else 0
            self.history_stats_label.setText(
                f"{shown} of {total} records  ·  "
                f"High/Critical risk: {high}  ·  "
                f"Avg GPA: {avg_gpa:.2f}"
            )
        elif hasattr(self, "history_stats_label"):
            self.history_stats_label.setText("No predictions yet.")

    def risk_brush(self, risk_level: str):
        from PyQt6.QtGui import QColor, QBrush
        return QBrush(QColor({
            "Low Risk": self.colors["success"],
            "Medium Risk": self.colors["warning"],
            "High Risk": self.colors["danger"],
            "Critical Risk": self.colors["critical"],
        }.get(risk_level, self.colors["ink"])))

    def show_history_details(self):
        selected = self.history_table.selectionModel().selectedRows()
        if not selected:
            return
        row = selected[0].row()
        prediction_id = self.history_table.item(row, 0).text()
        pred = next((item for item in self.all_predictions if str(item.get("prediction_id")) == prediction_id), None)
        if not pred:
            return
        details = [
            f"Student: {pred.get('name', '')}",
            f"Department: {pred.get('department', '')}",
            f"Semester: {pred.get('semester', '')}",
            f"Predicted GPA: {pred.get('predicted_gpa', 0):.2f}",
            f"Predicted CGPA: {pred.get('predicted_cgpa') or 0:.2f}",
            f"Risk Level: {pred.get('risk_level', '')}",
            f"Failure Probability: {pred.get('failure_probability', 0):.1f}%",
            f"Improvement Probability: {pred.get('improvement_probability', 0):.1f}%",
            f"Decline Probability: {pred.get('decline_probability', 0):.1f}%",
            f"Model Used: {pred.get('model_used', '')}",
            f"R2 Score: {pred.get('r2_score', 0):.4f}",
            f"RMSE: {pred.get('rmse', 0):.4f}",
            f"MAE: {pred.get('mae', 0):.4f}",
            f"Date: {pred.get('timestamp', '')}",
        ]
        self.history_details.setPlainText("\n".join(details))

    def delete_selected_prediction(self):
        selected = self.history_table.selectionModel().selectedRows()
        if not selected:
            QMessageBox.warning(self, "No Selection", "Please select a prediction to delete.")
            return
        if QMessageBox.question(self, "Confirm Delete", "Are you sure you want to delete the selected prediction?") != QMessageBox.StandardButton.Yes:
            return
        row = selected[0].row()
        prediction_id = int(self.history_table.item(row, 0).text())
        if self.db.delete_prediction(prediction_id):
            self.refresh_history()
            QMessageBox.information(self, "Deleted", "Prediction deleted successfully.")
        else:
            QMessageBox.critical(self, "Error", "Failed to delete prediction.")

    def _show_history_context_menu(self, pos):
        """Context menu for right-click actions on the history table."""
        row_index = self.history_table.rowAt(pos.y())
        if row_index < 0:
            return
        self.history_table.selectRow(row_index)
        menu = QMenu(self)
        view_action = QAction("View Details", self)
        view_action.triggered.connect(self.show_history_details)
        load_action = QAction("Load into Prediction Form", self)
        load_action.triggered.connect(lambda: self._load_history_row_into_form(row_index))
        delete_action = QAction("Delete This Prediction", self)
        delete_action.triggered.connect(self.delete_selected_prediction)
        export_action = QAction("Export All to CSV", self)
        export_action.triggered.connect(self.export_predictions)
        menu.addAction(view_action)
        menu.addAction(load_action)
        menu.addSeparator()
        menu.addAction(export_action)
        menu.addSeparator()
        menu.addAction(delete_action)
        menu.exec(self.history_table.viewport().mapToGlobal(pos))

    def _load_history_row_into_form(self, row_index: int):
        """Pre-fill the prediction form from a saved history record."""
        prediction_id = self.history_table.item(row_index, 0).text()
        pred = next(
            (p for p in self.all_predictions if str(p.get("prediction_id")) == prediction_id),
            None,
        )
        if not pred:
            return
        self.entry_name.setText(pred.get("name", ""))
        semester = str(pred.get("semester", "1"))
        if self.entry_semester.findText(semester) >= 0:
            self.entry_semester.setCurrentText(semester)
        dept = pred.get("department", "")
        if self.entry_department.findText(dept) >= 0:
            self.entry_department.setCurrentText(dept)
        self.navigate_to(0)

    def export_predictions(self):
        filepath, _ = QFileDialog.getSaveFileName(self, "Export Predictions", os.path.dirname(__file__), "CSV files (*.csv);;All files (*.*)")
        if filepath:
            if not filepath.lower().endswith(".csv"):
                filepath += ".csv"
            if self.db.export_predictions_to_csv(filepath):
                QMessageBox.information(self, "Export Complete", f"Predictions exported to:\n{filepath}")
            else:
                QMessageBox.warning(self, "No Data", "No predictions to export.")

    def load_sample_student(self):
        samples = get_sample_student_profiles()
        dialog = QDialog(self)
        dialog.setWindowTitle("Select Sample Student")
        dialog.resize(360, 170)
        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel("Choose a sample profile"))
        sample_combo = QComboBox()
        sample_combo.addItems([sample["name"] for sample in samples])
        layout.addWidget(sample_combo)
        load_button = QPushButton("Load", objectName="PrimaryButton")
        layout.addWidget(load_button)

        def apply_sample():
            selected_name = sample_combo.currentText()
            for sample in samples:
                if sample["name"] == selected_name:
                    self.fill_form_with_sample(sample)
                    break
            dialog.accept()

        load_button.clicked.connect(apply_sample)
        dialog.exec()

    def set_text(self, entry: QLineEdit, value):
        entry.setText(str(value))

    def fill_form_with_sample(self, sample: dict):
        self.radio_previous.setChecked(True)
        for _, _, checkbox, _ in self.mark_rows:
            checkbox.setChecked(True)
        self.update_mark_availability()
        self.set_text(self.entry_name, sample["name"])

        # Automatically select default semester and department for sample profiles
        self.entry_semester.setCurrentIndex(1)
        self.entry_department.setCurrentText("Information Technology")

        self.set_text(self.entry_cgpa, sample["current_cgpa"])
        self.set_text(self.entry_prev_gpa, sample["previous_gpa"])
        self.set_text(self.entry_attendance, sample["attendance"])
        self.set_text(self.entry_assignment, sample["assignment_score"])
        self.set_text(self.entry_quiz, sample["quiz_score"])
        self.set_text(self.entry_midterm, sample["midterm_marks"])
        self.set_text(self.entry_final, sample["final_marks"])
        self.set_text(self.entry_study_hours, sample["study_hours_week"])
        self.entry_backlog.setCurrentText(str(sample["backlog_subjects"]))
        self.entry_workload.setCurrentText(str(sample["workload_level"]))
        self.update_prediction_context()

    def clear_form(self):
        self.entry_name.clear()
        self.radio_current.setChecked(True)
        # Uncheck all "Known" mark checkboxes so scores show as Estimated
        for box in [self.assignment_available_var, self.quiz_available_var,
                    self.midterm_available_var, self.final_available_var]:
            box.setChecked(False)
        # Clear all numeric fields to blank
        for entry in [self.entry_cgpa, self.entry_prev_gpa, self.entry_attendance,
                      self.entry_assignment, self.entry_quiz, self.entry_midterm,
                      self.entry_final, self.entry_study_hours]:
            entry.clear()
        self.entry_backlog.setCurrentIndex(0)
        self.entry_workload.setCurrentIndex(0)
        self.entry_semester.setCurrentIndex(0)
        self.entry_department.setCurrentIndex(0)
        self.current_student_data = None
        self.current_prediction = None
        self.predicted_gpa_value.setText("--")
        self.predicted_cgpa_value.setText("--")
        self.failure_value.setText("--")
        if hasattr(self, "improvement_card_value"):
            self.improvement_card_value.setText("--")
        if hasattr(self, "_prob_bars"):
            for bar, lbl in self._prob_bars.values():
                bar.setValue(0)
                lbl.setText("--")
        if hasattr(self, "reco_items_layout"):
            while self.reco_items_layout.count():
                item = self.reco_items_layout.takeAt(0)
                if item.widget():
                    item.widget().deleteLater()
            placeholder = QLabel("Run a prediction to see personalized recommendations.",
                                 objectName="SectionSubtitle")
            placeholder.setWordWrap(True)
            self.reco_items_layout.addWidget(placeholder)
        if hasattr(self, "risk_badge_label"):
            self.risk_badge_label.setText("Awaiting Prediction")
            self.risk_badge_label.setStyleSheet(
                f"background: {self.colors['border']}; color: {self.colors['text_secondary']}; "
                f"border-radius: 10px; padding: 14px 16px; font-weight: 700; font-size: 11pt;"
            )
        if hasattr(self, "predict_progress"):
            self.predict_progress.setVisible(False)
        if hasattr(self, "validation_banner"):
            self.validation_banner.setVisible(False)
        if hasattr(self, "startup_banner"):
            self.startup_banner.setVisible(False)
        self.input_note_label.setText("No prediction yet. Enter student details and run a prediction.")
        if hasattr(self, "dashboard_layout"):
            self.show_empty_dashboard()
        self._update_window_title()
        self.update_prediction_context()

    def _open_folder(self, path: str):
        """Open a folder in the system file explorer."""
        try:
            if os.path.isdir(path):
                subprocess.Popen(f'explorer "{path}"')
            else:
                subprocess.Popen(f'explorer /select,"{path}"')
        except Exception as error:
            QMessageBox.warning(self, "Cannot Open", f"Could not open folder:\n{error}")

    def _clear_all_history(self):
        """Clear all prediction history from the database after confirmation."""
        count = len(self.all_predictions)
        if count == 0:
            QMessageBox.information(self, "Nothing to Clear", "The prediction history is already empty.")
            return
        if QMessageBox.question(
            self,
            "Confirm Clear History",
            f"This will permanently delete all {count} prediction records.\n\nAre you sure?",
        ) != QMessageBox.StandardButton.Yes:
            return
        try:
            self.db.clear_all_predictions()
            self.refresh_history()
            QMessageBox.information(self, "Cleared", "All prediction history has been cleared.")
        except Exception as error:
            QMessageBox.critical(self, "Error", f"Could not clear history:\n{error}")

    def show_about(self):
        QMessageBox.information(
            self,
            "About",
            "Predictive Academic Performance Analyzer v1.0\n\n"
            "This PyQt6 version uses a Linear Regression model to predict student GPA, "
            "classify risk, visualize trends, and generate personalized recommendations.\n\n"
            "Technology Stack:\n"
            "- Python 3.x\n"
            "- PyQt6 GUI (light / dark themes)\n"
            "- Scikit-learn (Linear Regression)\n"
            "- SQLite\n"
            "- Matplotlib and Seaborn",
        )


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Predictive Academic Performance Analyzer")
    icon_path = os.path.join(os.path.dirname(__file__), "icon.ico")
    if os.path.exists(icon_path):
        app.setWindowIcon(QIcon(icon_path))
    window = AcademicPerformanceAnalyzerApp()
    if os.path.exists(icon_path):
        window.setWindowIcon(QIcon(icon_path))
    window.showMaximized()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
