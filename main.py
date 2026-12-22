"""Главное окно судового вибродиагностического комплекса «СЭУ-ВиброПрогноз» (СЭУ и ABB Azipod, 9 каналов)."""

import os
import sys
from datetime import datetime
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Qt5Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
import numpy as np
import pandas as pd

from PyQt5.QtCore import QPointF, QRectF, QSignalBlocker, Qt, QTimer
from PyQt5.QtGui import QBrush, QColor, QFont, QPainter, QPen, QPolygonF
from PyQt5.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from config import (
    APP_TITLE,
    APP_VERSION,
    AZIPOD_CHANNEL_TILE_LABELS,
    DEFAULT_SENSOR_NAMES,
    DEFAULT_SENSOR_SHORT,
    FAULT_MODES,
    HardwareConfig,
    SENSOR_KEYS,
    SYSTEM_FAULT_MODES,
    SYSTEM_PROFILES,
    VESSEL_MODE_AZIPOD,
    VESSEL_MODE_CLASSIC,
    VESSEL_MODES,
)
from dsp_diagnostics import DiagnosticResult, analyze_signal
from predictor import HistoryPoint, PredictionResult, compute_health_and_anomaly, predict_sensor_failure
from schematic_widget import PropulsionSchematicWidget, ZONE_COLORS
from simulator import (
    SimulationSettings,
    generate_frame_dataframe,
    load_parquet_measurement,
    load_x5_measurement,
    simulate_voyage_progression,
)

plt.style.use("dark_background")

APP_DIR = os.path.dirname(os.path.abspath(sys.executable if getattr(sys, "frozen", False) else __file__))
CONFIG_PATH = os.path.join(APP_DIR, "ship_vibro_config.json")

CHANNEL_TILE_LABELS: Dict[str, str] = {
    "sensor_1": "Д1\nГД НОС",
    "sensor_2": "Д2\nГД КОРМА",
    "sensor_3": "Д3\nВАЛОПР.",
    "sensor_4": "Д4\nДЕЙДВУД",
    "sensor_5": "Д5\nДИЗ.-ГЕН.",
    "sensor_6": "Д6\nРЕДУКТ.",
    "sensor_7": "Д7\nПОДРУЛ.",
    "sensor_8": "Д8\nНАСОСЫ",
    "sensor_9": "Д9\nРУЛЕВАЯ",
}


class TacticalTimelineWidget(QWidget):
    """Верхняя лента событий и времени замеров (9 каналов СЭУ)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(52)
        self.zones: List[str] = ["A"]
        self.event_time_str: str = "00:00:00"
        self.status_text: str = "ВСЁ В НОРМЕ"
        self.worst_zone: str = "A"
        self.mode_label: str = "СИМУЛЯЦИЯ (9 CH)"
        self.setToolTip(
            "Лента последних замеров (слева направо — от старых к текущему).\n"
            "Цвет квадрата показывает состояние судна: зелёный (норма), голубой (допустимо),\n"
            "оранжевый (нужен осмотр), красный (аварийный уровень вибрации)."
        )

    def update_timeline(self, zones: List[str], event_time_str: str, worst_zone: str, mode_label: str):
        self.zones = zones[-28:] if zones else ["A"]
        self.event_time_str = event_time_str
        self.worst_zone = worst_zone
        self.mode_label = mode_label
        status_map = {
            "A": "ВСЁ В НОРМЕ",
            "B": "ДОПУСТИМО (РАБОЧИЙ РЕЖИМ)",
            "C": "ВНИМАНИЕ: НУЖЕН ОСМОТР",
            "D": "АВАРИЙНЫЙ УРОВЕНЬ ВИБРАЦИИ!",
        }
        self.status_text = status_map.get(worst_zone, "ВСЁ В НОРМЕ")
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w = float(self.width())
        h = float(self.height())

        p.fillRect(self.rect(), QColor("#060a0f"))
        p.setPen(QPen(QColor("#1a2938"), 1.0))
        p.drawLine(0, int(h - 1), int(w), int(h - 1))

        # Левый блок: время замера
        p.setPen(QColor("#8fa4ba"))
        p.setFont(QFont("Segoe UI", 8, QFont.Bold))
        p.drawText(QRectF(12, 4, 165, 16), Qt.AlignLeft | Qt.AlignVCenter, "ВРЕМЯ ЗАМЕРА")
        p.setPen(QColor("#e6edf3"))
        p.setFont(QFont("Consolas", 11, QFont.Bold))
        p.drawText(QRectF(12, 22, 165, 24), Qt.AlignLeft | Qt.AlignVCenter, self.event_time_str)

        # Центральная сегментная шкала истории замеров с маркерами ▲
        bar_l = 185.0
        bar_r = w - 340.0
        if bar_r > bar_l + 80:
            p.setPen(QPen(QColor("#1c2d3e"), 1.0))
            p.setBrush(QBrush(QColor("#0b121a")))
            p.drawRect(QRectF(bar_l, 14, bar_r - bar_l, 24))

            slots = 28
            slot_w = (bar_r - bar_l - 8) / slots
            start_idx = max(0, slots - len(self.zones))
            for i in range(slots):
                sx = bar_l + 4 + i * slot_w
                if i >= start_idx:
                    z = self.zones[i - start_idx]
                    col = ZONE_COLORS.get(z, QColor("#49d4a6"))
                    is_last = (i == slots - 1)
                    fill = QColor(col.red(), col.green(), col.blue(), 200 if is_last else 105)
                    p.fillRect(QRectF(sx + 1, 17, max(3.0, slot_w - 3), 18), fill)
                    if z in ("C", "D") or is_last:
                        p.setBrush(QBrush(col))
                        p.setPen(Qt.NoPen)
                        cx = sx + slot_w * 0.5
                        tri = QPolygonF([QPointF(cx - 4.0, 5), QPointF(cx + 4.0, 5), QPointF(cx, 11)])
                        p.drawPolygon(tri)
                else:
                    p.fillRect(QRectF(sx + 1, 23, max(3.0, slot_w - 3), 6), QColor("#14202d"))

            cx_last = bar_l + 4 + (slots - 0.5) * slot_w
            p.setPen(QPen(QColor("#74c7ff"), 1.4))
            p.drawEllipse(QPointF(cx_last, 26), 8, 8)

        # Правый блок: источник данных и итоговый статус
        st_col = ZONE_COLORS.get(self.worst_zone, QColor("#49d4a6"))
        p.setPen(QColor("#74c7ff"))
        p.setFont(QFont("Segoe UI", 8, QFont.Bold))
        p.drawText(QRectF(w - 330, 5, 318, 16), Qt.AlignRight | Qt.AlignVCenter, self.mode_label)
        p.setPen(st_col)
        p.setFont(QFont("Segoe UI", 10, QFont.Bold))
        prefix = "▲ " if self.worst_zone in ("C", "D") else "● "
        p.drawText(QRectF(w - 330, 23, 318, 22), Qt.AlignRight | Qt.AlignVCenter, prefix + self.status_text)


class ShipVibroApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"{APP_TITLE} v{APP_VERSION}")
        self.resize(1460, 940)
        self._apply_hud_theme()

        self.cfg = HardwareConfig.load(CONFIG_PATH)
        self.sim_settings = SimulationSettings.for_vessel_mode(self.cfg.vessel_mode)
        self.active_channel = "sensor_1"
        self.current_df: Optional[pd.DataFrame] = None
        self.current_fs: float = self.cfg.sample_rate_hz
        self.latest_diags: Dict[str, DiagnosticResult] = {}
        self.latest_preds: Dict[str, PredictionResult] = {}
        self.history: Dict[str, List[HistoryPoint]] = {k: [] for k in SENSOR_KEYS}
        self.timeline_zones: List[str] = []
        self.step_counter: int = 0
        self.live_running: bool = False
        self.mode_source_label: str = (
            "РЕЖИМ: АЗИПОД PORT+STBD (9 CH)" if self.cfg.is_azipod_mode() else "РЕЖИМ: СИМУЛЯЦИЯ (9 CH)"
        )
        self.spec_mode_idx: int = 0

        self.live_timer = QTimer(self)
        self.live_timer.timeout.connect(self._on_live_tick)

        self._build_ui()
        self._apply_mode_labels_and_spins()
        self.run_single_simulation_step()

    def _apply_hud_theme(self):
        self.setStyleSheet("""
            QMainWindow, QWidget {
                background-color: #060a0f;
                color: #e6edf3;
                font-family: 'Segoe UI';
                font-size: 13px;
            }
            QToolTip {
                background-color: #102030;
                color: #ffffff;
                border: 1px solid #74c7ff;
                padding: 7px 10px;
                font-family: 'Segoe UI';
                font-size: 13px;
            }
            QFrame#hud_panel {
                background-color: #0b1118;
                border: 1px solid #1c2c3d;
            }
            QGroupBox {
                background-color: #0b1118;
                border: 1px solid #1c2c3d;
                margin-top: 16px;
                padding: 12px 10px 10px 10px;
                font-family: 'Segoe UI';
                font-size: 13px;
                font-weight: bold;
                color: #74c7ff;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 6px;
                background-color: #060a0f;
            }
            QLabel {
                font-size: 13px;
            }
            QPushButton {
                background-color: #101822;
                color: #d6e3f0;
                border: 1px solid #223548;
                border-radius: 2px;
                padding: 7px 12px;
                font-family: 'Segoe UI';
                font-size: 12px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #162332;
                border-color: #74c7ff;
                color: #ffffff;
            }
            QPushButton:checked {
                background-color: #16293d;
                border-color: #e8a24a;
                color: #e8a24a;
            }
            QPushButton#tile_btn {
                background-color: #101822;
                border: 1px solid #223447;
                padding: 6px 5px;
                min-height: 44px;
                font-size: 11px;
                text-align: center;
            }
            QPushButton#tile_btn:hover {
                background-color: #182738;
                border-color: #74c7ff;
            }
            QPushButton#tile_btn:checked {
                background-color: #1b2836;
                border: 1px solid #e8a24a;
                color: #e8a24a;
            }
            QPushButton#tile_amber {
                background-color: #1d160e;
                border: 1px solid #8a5b22;
                color: #f0ae59;
                min-height: 44px;
                font-size: 11px;
            }
            QPushButton#tile_amber:hover {
                background-color: #2b2013;
                border-color: #e8a24a;
            }
            QPushButton#tile_cyan {
                background-color: #0e1e2e;
                border: 1px solid #2d628c;
                color: #8fd4ff;
                min-height: 44px;
                font-size: 11px;
            }
            QPushButton#tile_cyan:hover {
                background-color: #152b42;
                border-color: #74c7ff;
            }
            QPushButton#nav_btn {
                background-color: #0d141d;
                border: 1px solid #223447;
                color: #9ab0c7;
                padding: 9px 14px;
                font-size: 12px;
            }
            QPushButton#nav_btn:checked {
                background-color: #162638;
                border-top: 2px solid #74c7ff;
                border-color: #74c7ff;
                color: #ffffff;
            }
            QCheckBox {
                color: #d6e3f0;
                font-family: 'Segoe UI';
                font-size: 13px;
                spacing: 6px;
            }
            QTextEdit, QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
                background-color: #090f16;
                color: #e6edf3;
                border: 1px solid #223447;
                border-radius: 2px;
                padding: 6px 8px;
                font-family: 'Segoe UI';
                font-size: 13px;
            }
            QComboBox QAbstractItemView {
                background-color: #0b1118;
                color: #e6edf3;
                selection-background-color: #1b3047;
                font-size: 13px;
            }
            QTableWidget {
                background-color: #090f16;
                gridline-color: #1c2c3d;
                border: 1px solid #1c2c3d;
                font-family: 'Segoe UI';
                font-size: 13px;
            }
            QHeaderView::section {
                background-color: #101923;
                color: #74c7ff;
                padding: 8px;
                border: 1px solid #1c2c3d;
                font-family: 'Segoe UI';
                font-size: 12px;
                font-weight: bold;
            }
            QTableCornerButton::section {
                background-color: #101923;
                border: 1px solid #1c2c3d;
            }
            QScrollArea {
                background-color: #060a0f;
                border: none;
            }
            QScrollBar:vertical {
                background: #070c12;
                width: 8px;
                border: none;
            }
            QScrollBar::handle:vertical {
                background: #23374b;
                min-height: 24px;
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
                height: 0px;
            }
            QSlider::groove:horizontal {
                height: 4px;
                background: #1a2938;
            }
            QSlider::handle:horizontal {
                background: #74c7ff;
                width: 12px;
                margin: -4px 0;
            }
            QSplitter::handle {
                background-color: #162433;
                width: 2px;
            }
        """)

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(6, 4, 6, 6)
        root.setSpacing(6)

        # 1. Верхняя тактическая лента событий
        self.timeline_bar = TacticalTimelineWidget()
        root.addWidget(self.timeline_bar)

        # 2. Основной стек экранов
        self.stack = QStackedWidget()
        root.addWidget(self.stack, stretch=1)

        self._build_tab_monitoring()
        self._build_tab_prediction()
        self._build_tab_simulator()
        self._build_tab_guide()

        # 3. Нижняя командная панель навигации и быстрых действий
        bottom_bar = QFrame()
        bottom_bar.setObjectName("hud_panel")
        b_lay = QHBoxLayout(bottom_bar)
        b_lay.setContentsMargins(8, 6, 8, 6)
        b_lay.setSpacing(6)

        self.nav_group = QButtonGroup(self)
        self.nav_group.setExclusive(True)
        nav_items = [
            ("1. СХЕМА И ДИАГНОСТИКА", "Главный экран: схема судна, датчики, осциллограмма, спектр и диагноз"),
            ("2. ПРОГНОЗ ИЗНОСА (RUL)", "Тренды роста вибрации и расчёт оставшегося времени работы до ремонта"),
            ("3. СИМУЛЯТОР И СТЕНД АЦП", "Внесение дефектов вручную, обороты агрегатов и настройки АЦП ADS1256"),
            ("4. ИНСТРУКЦИЯ", "Понятная пошаговая памятка: что означают пункты, цвета, кнопки и показатели"),
        ]
        self.nav_buttons: List[QPushButton] = []
        for idx, (title, tip) in enumerate(nav_items):
            btn = QPushButton(title)
            btn.setObjectName("nav_btn")
            btn.setCheckable(True)
            btn.setToolTip(tip)
            if idx == 0:
                btn.setChecked(True)
            btn.clicked.connect(lambda checked, i=idx: self._switch_tab(i))
            self.nav_group.addButton(btn, idx)
            self.nav_buttons.append(btn)
            b_lay.addWidget(btn)

        b_lay.addStretch()

        self.btn_step = QPushButton("▶ Новый замер")
        self.btn_step.setObjectName("tile_cyan")
        self.btn_step.setMinimumHeight(36)
        self.btn_step.setToolTip("Снять один новый замер вибрации с текущими настройками симулятора")
        self.btn_step.clicked.connect(self.run_single_simulation_step)
        b_lay.addWidget(self.btn_step)

        self.btn_live = QPushButton("⏱ Авто 2с: ВЫКЛ")
        self.btn_live.setCheckable(True)
        self.btn_live.setMinimumHeight(36)
        self.btn_live.setToolTip("Включить или выключить автоматический съём замеров каждые 2 секунды")
        self.btn_live.clicked.connect(self.toggle_live_monitoring)
        b_lay.addWidget(self.btn_live)

        self.btn_voyage = QPushButton("📈 Рейс 240 ч")
        self.btn_voyage.setObjectName("tile_amber")
        self.btn_voyage.setMinimumHeight(36)
        self.btn_voyage.setToolTip("Смоделировать постепенный износ выбранного узла на 240 часов и построить прогноз ремонта")
        self.btn_voyage.clicked.connect(lambda: self.run_voyage_simulation())
        b_lay.addWidget(self.btn_voyage)

        self.btn_load_pq = QPushButton("📂 Открыть файл")
        self.btn_load_pq.setMinimumHeight(36)
        self.btn_load_pq.setToolTip("Загрузить реальные замеры .parquet (signals/) или архив FAG ProCheck (.x5)")
        self.btn_load_pq.clicked.connect(self.open_parquet_dialog)
        b_lay.addWidget(self.btn_load_pq)

        self.btn_save_pq = QPushButton("💾 Сохранить")
        self.btn_save_pq.setMinimumHeight(36)
        self.btn_save_pq.setToolTip("Сохранить текущий 9-канальный замер вибрации в файл .parquet")
        self.btn_save_pq.clicked.connect(self.save_parquet_dialog)
        b_lay.addWidget(self.btn_save_pq)

        self.btn_report = QPushButton("📄 Отчёт HTML")
        self.btn_report.setMinimumHeight(36)
        self.btn_report.setToolTip("Выгрузить готовый наглядный отчёт по всем 9 датчикам (открывается в любом браузере)")
        self.btn_report.clicked.connect(self.export_html_report)
        b_lay.addWidget(self.btn_report)

        root.addWidget(bottom_bar)

    def _switch_tab(self, index: int):
        self.stack.setCurrentIndex(index)
        if 0 <= index < len(self.nav_buttons):
            self.nav_buttons[index].setChecked(True)
        if index == 1 and getattr(self, "_pred_plot_dirty", False):
            self._render_prediction_plots()

    def _build_tab_monitoring(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        # Голографическая мнемосхема 9 систем СЭУ
        self.schematic = PropulsionSchematicWidget()
        self.schematic.sensor_selected.connect(self.select_channel)
        layout.addWidget(self.schematic)

        splitter = QSplitter(Qt.Horizontal)

        # === ЛЕВАЯ КОЛОНКА: ПОНЯТНЫЙ ОТЧЁТ ПО ДАТЧИКУ ===
        left = QFrame()
        left.setObjectName("hud_panel")
        left.setMinimumWidth(340)
        left_lay = QVBoxLayout(left)
        left_lay.setContentsMargins(8, 8, 8, 8)
        left_lay.setSpacing(6)

        hdr_l = QLabel("ОТЧЁТ ПО ВЫБРАННОМУ ДАТЧИКУ")
        hdr_l.setStyleSheet(
            "color: #e8a24a; font-family: 'Segoe UI'; font-size: 13px; font-weight: bold; "
            "border-bottom: 1px solid #1e2e3f; padding-bottom: 4px;"
        )
        left_lay.addWidget(hdr_l)

        self.lbl_channel_meta = QLabel("Ожидание данных...")
        self.lbl_channel_meta.setWordWrap(True)
        self.lbl_channel_meta.setStyleSheet(
            "color: #dce8f5; font-family: 'Segoe UI'; font-size: 12px; padding: 6px; "
            "background: #070c12; border: 1px solid #182635;"
        )
        left_lay.addWidget(self.lbl_channel_meta)

        self.lbl_suggested_action = QLabel("РЕКОМЕНДАЦИЯ: ВСЁ В НОРМЕ — НАБЛЮДЕНИЕ")
        self.lbl_suggested_action.setWordWrap(True)
        self.lbl_suggested_action.setStyleSheet(
            "color: #49d4a6; font-family: 'Segoe UI'; font-size: 12px; font-weight: bold; "
            "padding: 7px; background: #0a1816; border: 1px solid #1d4d42;"
        )
        left_lay.addWidget(self.lbl_suggested_action)

        self.txt_verdict = QTextEdit()
        self.txt_verdict.setReadOnly(True)
        self.txt_verdict.setFont(QFont("Segoe UI", 11))
        self.txt_verdict.setToolTip("Подробная расшифровка замера, норм ISO/ГОСТ/РМРС, диагноза и рекомендаций судомеханику")
        left_lay.addWidget(self.txt_verdict, stretch=1)
        splitter.addWidget(left)

        # === ЦЕНТРАЛЬНАЯ КОЛОНКА: ОСЦИЛЛОГРАММА + СПЕКТР ===
        center = QFrame()
        center.setObjectName("hud_panel")
        center_lay = QVBoxLayout(center)
        center_lay.setContentsMargins(6, 6, 6, 6)
        center_lay.setSpacing(4)

        self.fig_mon, (self.ax_time, self.ax_spec) = plt.subplots(2, 1, figsize=(7.4, 5.2))
        self.fig_mon.patch.set_facecolor("#060a0f")
        self.canvas_mon = FigureCanvas(self.fig_mon)
        center_lay.addWidget(self.canvas_mon)
        splitter.addWidget(center)

        # === ПРАВАЯ КОЛОНКА: ПАНЕЛЬ УПРАВЛЕНИЯ ===
        right = QFrame()
        right.setObjectName("hud_panel")
        right.setMinimumWidth(285)
        right.setMaximumWidth(330)
        right_outer = QVBoxLayout(right)
        right_outer.setContentsMargins(2, 2, 2, 2)
        right_outer.setSpacing(0)

        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)
        right_scroll.setFrameShape(QFrame.NoFrame)
        right_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        right_scroll.setStyleSheet("QScrollArea { background-color: #0b1118; border: none; }")

        right_content = QWidget()
        right_content.setStyleSheet("background-color: #0b1118;")
        right_lay = QVBoxLayout(right_content)
        right_lay.setContentsMargins(8, 8, 8, 8)
        right_lay.setSpacing(8)

        hdr_r = QLabel("ПАНЕЛЬ УПРАВЛЕНИЯ")
        hdr_r.setStyleSheet(
            "color: #74c7ff; font-family: 'Segoe UI'; font-size: 13px; font-weight: bold; "
            "border-bottom: 1px solid #1e2e3f; padding-bottom: 4px;"
        )
        right_lay.addWidget(hdr_r)

        # 0) Переключатель схемы судна: Классическая СЭУ <-> Азиподы PORT/STBD
        lbl_vessel = QLabel("0. ТИП СУДОВОЙ УСТАНОВКИ:")
        lbl_vessel.setStyleSheet("color: #e8a24a; font-family: 'Segoe UI'; font-size: 11px; font-weight: bold;")
        right_lay.addWidget(lbl_vessel)

        self.mode_btn_group = QButtonGroup(self)
        self.mode_btn_group.setExclusive(True)
        mode_grid = QGridLayout()
        mode_grid.setSpacing(5)

        self.btn_mode_classic = QPushButton("Классическая СЭУ\n(ГД + 9 систем)")
        self.btn_mode_classic.setObjectName("tile_btn")
        self.btn_mode_classic.setCheckable(True)
        self.btn_mode_classic.setMinimumHeight(40)
        self.btn_mode_classic.setToolTip("Переключить схему на классическую СЭУ: ГД, редуктор, валопровод и общесудовые узлы")
        self.btn_mode_classic.clicked.connect(lambda: self.switch_vessel_mode(VESSEL_MODE_CLASSIC))
        self.mode_btn_group.addButton(self.btn_mode_classic, 0)
        mode_grid.addWidget(self.btn_mode_classic, 0, 0)

        self.btn_mode_azipod = QPushButton("Азиподы PORT/STBD\n(NB 512 ProCheck)")
        self.btn_mode_azipod.setObjectName("tile_btn")
        self.btn_mode_azipod.setCheckable(True)
        self.btn_mode_azipod.setMinimumHeight(40)
        self.btn_mode_azipod.setToolTip(
            "Переключить схему на судно с двумя ВРК ABB Azipod PORT/STBD (2560 Гц, 105–250 об/мин, пороги ProCheck 4.95/7.1 мм/с)"
        )
        self.btn_mode_azipod.clicked.connect(lambda: self.switch_vessel_mode(VESSEL_MODE_AZIPOD))
        self.mode_btn_group.addButton(self.btn_mode_azipod, 1)
        mode_grid.addWidget(self.btn_mode_azipod, 0, 1)
        right_lay.addLayout(mode_grid)

        # 1) Компактный выбор активного датчика (дополняет клик по схеме сверху)
        lbl_ch = QLabel("1. АКТИВНЫЙ ДАТЧИК (или клик по схеме):")
        lbl_ch.setStyleSheet("color: #9cb2c9; font-family: 'Segoe UI'; font-size: 11px; font-weight: bold;")
        right_lay.addWidget(lbl_ch)

        ch_row = QHBoxLayout()
        ch_row.setSpacing(5)

        self.btn_prev_ch = QPushButton("◀")
        self.btn_prev_ch.setFixedWidth(36)
        self.btn_prev_ch.setMinimumHeight(34)
        self.btn_prev_ch.setToolTip("Предыдущий датчик")
        self.btn_prev_ch.clicked.connect(lambda: self._cycle_channel(-1))
        ch_row.addWidget(self.btn_prev_ch)

        self.combo_channel_select = QComboBox()
        self.combo_channel_select.setMinimumHeight(34)
        self.combo_channel_select.setToolTip("Быстрый выбор датчика (либо нажмите на кружок/карточку прямо на схеме судна)")
        for k in SENSOR_KEYS:
            self.combo_channel_select.addItem(DEFAULT_SENSOR_SHORT[k], k)
        self.combo_channel_select.currentIndexChanged.connect(self._on_channel_combo_changed)
        ch_row.addWidget(self.combo_channel_select, stretch=1)

        self.btn_next_ch = QPushButton("▶")
        self.btn_next_ch.setFixedWidth(36)
        self.btn_next_ch.setMinimumHeight(34)
        self.btn_next_ch.setToolTip("Следующий датчик")
        self.btn_next_ch.clicked.connect(lambda: self._cycle_channel(1))
        ch_row.addWidget(self.btn_next_ch)
        right_lay.addLayout(ch_row)

        # 2) Режим нижнего графика
        lbl_m = QLabel("2. НИЖНИЙ ГРАФИК СПЕКТРА:")
        lbl_m.setStyleSheet("color: #9cb2c9; font-family: 'Segoe UI'; font-size: 11px; font-weight: bold;")
        right_lay.addWidget(lbl_m)

        self.spec_btn_group = QButtonGroup(self)
        self.spec_btn_group.setExclusive(True)
        spec_grid = QGridLayout()
        spec_grid.setSpacing(5)
        spec_tiles = [
            ("Скорость\n(мм/с)", 0, "Спектр виброскорости — главный график оценки по стандарту ISO"),
            ("Ускорение\n(м/с²)", 1, "Спектр виброускорения — виден высокочастотный шум и зубья"),
            ("Подшипники\n(огибающая)", 2, "Огибающая Гильберта — поиск трещин на подшипниках (BPFO/BPFI)"),
        ]
        self.spec_tile_buttons: List[QPushButton] = []
        for col_i, (label, mode_i, tip) in enumerate(spec_tiles):
            b = QPushButton(label)
            b.setObjectName("tile_btn")
            b.setCheckable(True)
            b.setToolTip(tip)
            if mode_i == 0:
                b.setChecked(True)
            b.clicked.connect(lambda checked, m=mode_i: self._set_spec_mode(m))
            self.spec_btn_group.addButton(b, mode_i)
            self.spec_tile_buttons.append(b)
            spec_grid.addWidget(b, 0, col_i)
        right_lay.addLayout(spec_grid)

        # 3) Готовые сценарии демонстрации (компактные, без дублей нижней панели)
        lbl_p = QLabel("3. БЫСТРЫЕ СЦЕНАРИИ ПРОВЕРКИ:")
        lbl_p.setStyleSheet("color: #9cb2c9; font-family: 'Segoe UI'; font-size: 11px; font-weight: bold;")
        right_lay.addWidget(lbl_p)

        preset_col = QVBoxLayout()
        preset_col.setSpacing(5)

        self.btn_preset_ok = QPushButton("Сценарий 1: Всё в норме")
        self.btn_preset_ok.setMinimumHeight(34)
        self.btn_preset_ok.setToolTip("Установить исправную работу на всех 9 узлах (Зелёная зона A)")
        self.btn_preset_ok.clicked.connect(lambda: self.apply_preset("all_normal"))
        preset_col.addWidget(self.btn_preset_ok)

        self.btn_preset_crisis = QPushButton("Сценарий 2: Редуктор + Вал")
        self.btn_preset_crisis.setObjectName("tile_amber")
        self.btn_preset_crisis.setMinimumHeight(34)
        self.btn_preset_crisis.setToolTip("Смоделировать дефекты ключевых узлов и подшипников")
        self.btn_preset_crisis.clicked.connect(lambda: self.apply_preset("shaft_crisis"))
        preset_col.addWidget(self.btn_preset_crisis)

        self.btn_preset_mixed = QPushButton("Сценарий 3: Вспом. системы")
        self.btn_preset_mixed.setMinimumHeight(34)
        self.btn_preset_mixed.setToolTip("Смоделировать набор различных дефектов по судовым системам")
        self.btn_preset_mixed.clicked.connect(lambda: self.apply_preset("mixed_faults"))
        preset_col.addWidget(self.btn_preset_mixed)

        right_lay.addLayout(preset_col)

        # 4) Краткая сводка по активному каналу
        self.lbl_hud_stats = QLabel("A01 // ОЖИДАНИЕ")
        self.lbl_hud_stats.setWordWrap(True)
        self.lbl_hud_stats.setStyleSheet(
            "color: #dce8f5; font-family: 'Segoe UI'; font-size: 12px; "
            "background: #070c12; border: 1px solid #182635; padding: 8px;"
        )
        right_lay.addWidget(self.lbl_hud_stats)
        right_lay.addStretch()

        right_scroll.setWidget(right_content)
        right_outer.addWidget(right_scroll)

        splitter.addWidget(right)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 6)
        splitter.setStretchFactor(2, 2)
        layout.addWidget(splitter, stretch=1)

        self.stack.addWidget(tab)

    def _set_spec_mode(self, mode_idx: int):
        self.spec_mode_idx = mode_idx
        self._render_monitoring_plots()

    def _on_channel_combo_changed(self, idx: int):
        key = self.combo_channel_select.itemData(idx)
        if key:
            self.select_channel(key)

    def _cycle_channel(self, step: int = 1):
        idx = (SENSOR_KEYS.index(self.active_channel) + step) % len(SENSOR_KEYS)
        self.select_channel(SENSOR_KEYS[idx])

    def _build_tab_prediction(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        ctrl_bar = QFrame()
        ctrl_bar.setObjectName("hud_panel")
        ctrl = QHBoxLayout(ctrl_bar)
        ctrl.setContentsMargins(10, 8, 10, 8)
        lbl_tr = QLabel("Датчик на графике тренда:")
        lbl_tr.setStyleSheet("font-weight: bold;")
        ctrl.addWidget(lbl_tr)
        self.combo_trend_sensor = QComboBox()
        self.combo_trend_sensor.setMinimumWidth(260)
        self.combo_trend_sensor.setToolTip("Выберите судовой узел, чтобы посмотреть историю роста вибрации и прогноз до ремонта")
        for k in SENSOR_KEYS:
            self.combo_trend_sensor.addItem(DEFAULT_SENSOR_SHORT[k], k)
        self.combo_trend_sensor.currentIndexChanged.connect(self._render_prediction_tab)
        ctrl.addWidget(self.combo_trend_sensor)

        btn_clear_hist = QPushButton("🗑 Очистить историю")
        btn_clear_hist.setToolTip("Сбросить накопленные замеры на графиках тренда")
        btn_clear_hist.clicked.connect(self.clear_history)
        ctrl.addWidget(btn_clear_hist)

        lbl_hint = QLabel("Подсказка: нажмите на любую строку таблицы снизу, чтобы увидеть график этого узла")
        lbl_hint.setStyleSheet("color: #8fa4ba; font-size: 12px; margin-left: 12px;")
        ctrl.addWidget(lbl_hint)
        ctrl.addStretch()
        layout.addWidget(ctrl_bar)

        plot_frame = QFrame()
        plot_frame.setObjectName("hud_panel")
        pf_lay = QVBoxLayout(plot_frame)
        pf_lay.setContentsMargins(6, 6, 6, 6)
        self.fig_pred, (self.ax_trend_vel, self.ax_trend_health) = plt.subplots(1, 2, figsize=(11, 4.2))
        self.ax_trend_kurt = self.ax_trend_health.twinx()
        self.fig_pred.patch.set_facecolor("#060a0f")
        self.canvas_pred = FigureCanvas(self.fig_pred)
        pf_lay.addWidget(self.canvas_pred)
        layout.addWidget(plot_frame, stretch=3)

        self.tbl_pred = QTableWidget(len(SENSOR_KEYS), 7)
        self.tbl_pred.setHorizontalHeaderLabels([
            "Узел / Датчик",
            "СКЗ (мм/с)",
            "Зона ISO",
            "Здоровье",
            "Стадия износа",
            "Остаток до ремонта (RUL)",
            "Вероятный дефект",
        ])
        self.tbl_pred.verticalHeader().setVisible(False)
        self.tbl_pred.verticalHeader().setDefaultSectionSize(36)
        self.tbl_pred.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.tbl_pred.setEditTriggers(QTableWidget.NoEditTriggers)
        self.tbl_pred.setToolTip("Сводная таблица состояния по всем 9 датчикам судна. Нажмите на строку для выбора узла.")
        self.tbl_pred.cellClicked.connect(self._on_pred_table_clicked)
        layout.addWidget(self.tbl_pred, stretch=2)

        self.stack.addWidget(tab)

    def _on_pred_table_clicked(self, row: int, _col: int):
        if 0 <= row < len(SENSOR_KEYS):
            self.combo_trend_sensor.setCurrentIndex(row)

    def _build_tab_simulator(self):
        tab = QWidget()
        layout = QHBoxLayout(tab)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        # Левая колонка в QScrollArea
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setFrameShape(QFrame.NoFrame)
        left_scroll.setStyleSheet("QScrollArea { background-color: #060a0f; border: none; }")
        left_container = QWidget()
        left_container.setStyleSheet("background-color: #060a0f;")
        left = QVBoxLayout(left_container)
        left.setContentsMargins(2, 2, 6, 2)
        left.setSpacing(8)

        seu_box = QGroupBox("1. РЕЖИМ РАБОТЫ СЭУ / ВРК И ПАРАМЕТРЫ МЕХАНИЗМОВ")
        form_seu = QFormLayout(seu_box)

        self.combo_vessel_mode = QComboBox()
        self.combo_vessel_mode.addItem(VESSEL_MODES[VESSEL_MODE_CLASSIC], VESSEL_MODE_CLASSIC)
        self.combo_vessel_mode.addItem(VESSEL_MODES[VESSEL_MODE_AZIPOD], VESSEL_MODE_AZIPOD)
        self.combo_vessel_mode.setToolTip("Переключение конфигурации между классической СЭУ и двухвинтовой установкой ABB Azipod PORT/STBD")
        self.combo_vessel_mode.currentIndexChanged.connect(
            lambda _idx: self.switch_vessel_mode(self.combo_vessel_mode.currentData())
        )
        form_seu.addRow("Тип силовой установки:", self.combo_vessel_mode)

        self.spin_rpm = QDoubleSpinBox()
        self.spin_rpm.setRange(60.0, 3000.0)
        self.spin_rpm.setValue(self.sim_settings.rpm)
        self.spin_rpm.setSuffix(" об/мин")
        self.spin_rpm.setToolTip("Частота вращения ГД/вала (750 об/мин) или винта Azipod PORT (105–250 об/мин)")
        self.lbl_rpm_row = QLabel("Обороты ГД / вала (RPM):")
        form_seu.addRow(self.lbl_rpm_row, self.spin_rpm)

        self.spin_stbd_rpm = QDoubleSpinBox()
        self.spin_stbd_rpm.setRange(60.0, 3000.0)
        self.spin_stbd_rpm.setValue(self.cfg.azipod_stbd_rpm)
        self.spin_stbd_rpm.setSuffix(" об/мин")
        self.spin_stbd_rpm.setToolTip("Частота вращения винта правого борта Azipod STBD (в режиме Азиподов: 105–250 об/мин)")
        self.lbl_stbd_rpm_row = QLabel("Обороты Azipod STBD (RPM):")
        form_seu.addRow(self.lbl_stbd_rpm_row, self.spin_stbd_rpm)

        self.spin_power = QDoubleSpinBox()
        self.spin_power.setRange(10.0, 40000.0)
        self.spin_power.setValue(self.sim_settings.power_kw)
        self.spin_power.setSuffix(" кВт")
        self.spin_power.setToolTip("Суммарная мощность пропульсивной установки в киловаттах")
        form_seu.addRow("Мощность установки:", self.spin_power)

        self.spin_hours = QDoubleSpinBox()
        self.spin_hours.setRange(0.0, 200000.0)
        self.spin_hours.setValue(self.sim_settings.running_hours)
        self.spin_hours.setSuffix(" ч")
        self.spin_hours.setToolTip("Счётчик наработки в моточасах — используется на графиках тренда износа")
        form_seu.addRow("Наработка (моточасы):", self.spin_hours)

        self.spin_temp = QDoubleSpinBox()
        self.spin_temp.setRange(0.0, 90.0)
        self.spin_temp.setValue(self.sim_settings.engine_room_temp)
        self.spin_temp.setSuffix(" °C")
        self.spin_temp.setToolTip("Температура в машинном отделении")
        form_seu.addRow("t° маш. отделения:", self.spin_temp)

        self.spin_blades = QSpinBox()
        self.spin_blades.setRange(2, 8)
        self.spin_blades.setValue(self.cfg.propeller_blades)
        self.spin_blades.setToolTip("Число лопастей гребного винта — задаёт лопастную частоту BFF = (RPM/60) × лопасти")
        form_seu.addRow("Лопастей гребного винта:", self.spin_blades)

        self.spin_engine_cyl = QSpinBox()
        self.spin_engine_cyl.setRange(1, 20)
        self.spin_engine_cyl.setValue(self.cfg.engine_cylinders)
        self.spin_engine_cyl.setToolTip("Число цилиндров Главного Двигателя (нужно для расчёта частоты вспышек FIRING)")
        form_seu.addRow("Цилиндров ГД:", self.spin_engine_cyl)

        self.spin_engine_strokes = QSpinBox()
        self.spin_engine_strokes.setRange(2, 4)
        self.spin_engine_strokes.setSingleStep(2)
        self.spin_engine_strokes.setValue(self.cfg.engine_strokes)
        self.spin_engine_strokes.setToolTip("Тактность ГД: 2-тактный (1 вспышка за оборот) или 4-тактный (1 вспышка за 2 оборота)")
        form_seu.addRow("Тактность ГД (2 / 4):", self.spin_engine_strokes)

        # Кинематика новых судовых систем (ДГ, Редуктор, ПУ, Насосы, Рулевая машина)
        self.spin_dg_rpm = QDoubleSpinBox()
        self.spin_dg_rpm.setRange(300.0, 3600.0)
        self.spin_dg_rpm.setValue(self.cfg.dg_rpm)
        self.spin_dg_rpm.setSuffix(" об/мин")
        form_seu.addRow("ДГ (Д5): обороты ротора:", self.spin_dg_rpm)

        self.spin_dg_cyl = QSpinBox()
        self.spin_dg_cyl.setRange(1, 20)
        self.spin_dg_cyl.setValue(self.cfg.dg_cylinders)
        form_seu.addRow("ДГ (Д5): число цилиндров:", self.spin_dg_cyl)

        self.spin_dg_strokes = QSpinBox()
        self.spin_dg_strokes.setRange(2, 4)
        self.spin_dg_strokes.setSingleStep(2)
        self.spin_dg_strokes.setValue(self.cfg.dg_strokes)
        form_seu.addRow("ДГ (Д5): тактность (2 / 4):", self.spin_dg_strokes)

        self.spin_gb_ratio = QDoubleSpinBox()
        self.spin_gb_ratio.setRange(1.0, 15.0)
        self.spin_gb_ratio.setSingleStep(0.1)
        self.spin_gb_ratio.setValue(self.cfg.gearbox_ratio)
        form_seu.addRow("Редуктор (Д6): передат. число:", self.spin_gb_ratio)

        self.spin_gb_teeth = QSpinBox()
        self.spin_gb_teeth.setRange(8, 120)
        self.spin_gb_teeth.setValue(self.cfg.gearbox_pinion_teeth)
        form_seu.addRow("Редуктор (Д6): зубьев шестерни:", self.spin_gb_teeth)

        self.spin_thr_rpm = QDoubleSpinBox()
        self.spin_thr_rpm.setRange(100.0, 3000.0)
        self.spin_thr_rpm.setValue(self.cfg.thruster_rpm)
        self.spin_thr_rpm.setSuffix(" об/мин")
        form_seu.addRow("ПУ (Д7): обороты винта:", self.spin_thr_rpm)

        self.spin_thr_blades = QSpinBox()
        self.spin_thr_blades.setRange(2, 8)
        self.spin_thr_blades.setValue(self.cfg.thruster_blades)
        form_seu.addRow("ПУ (Д7): лопастей винта:", self.spin_thr_blades)

        self.spin_thr_bevel = QSpinBox()
        self.spin_thr_bevel.setRange(8, 80)
        self.spin_thr_bevel.setValue(self.cfg.thruster_bevel_teeth)
        form_seu.addRow("ПУ (Д7): зубьев конич. шестерни:", self.spin_thr_bevel)

        self.spin_pump_rpm = QDoubleSpinBox()
        self.spin_pump_rpm.setRange(200.0, 4000.0)
        self.spin_pump_rpm.setValue(self.cfg.pump_rpm)
        self.spin_pump_rpm.setSuffix(" об/мин")
        form_seu.addRow("Насосы (Д8): обороты:", self.spin_pump_rpm)

        self.spin_pump_vanes = QSpinBox()
        self.spin_pump_vanes.setRange(2, 24)
        self.spin_pump_vanes.setValue(self.cfg.pump_vanes)
        form_seu.addRow("Насосы (Д8): лопаток рабочего колеса:", self.spin_pump_vanes)

        self.spin_steer_rpm = QDoubleSpinBox()
        self.spin_steer_rpm.setRange(200.0, 4000.0)
        self.spin_steer_rpm.setValue(self.cfg.steering_rpm)
        self.spin_steer_rpm.setSuffix(" об/мин")
        form_seu.addRow("Рулевая маш. (Д9): обороты гидроприв.:", self.spin_steer_rpm)

        self.spin_steer_pistons = QSpinBox()
        self.spin_steer_pistons.setRange(3, 24)
        self.spin_steer_pistons.setValue(self.cfg.steering_pistons)
        form_seu.addRow("Рулевая маш. (Д9): плунжеров насоса:", self.spin_steer_pistons)

        left.addWidget(seu_box)

        sens_box = QGroupBox("2. ВНОСИМЫЕ НЕИСПРАВНОСТИ ПО 9 ДАТЧИКАМ (выберите дефект и степень износа %)")
        grid_s = QGridLayout(sens_box)
        self.fault_combos: Dict[str, QComboBox] = {}
        self.fault_row_labels: Dict[str, QLabel] = {}
        self.sev_sliders: Dict[str, QSlider] = {}
        self.sev_labels: Dict[str, QLabel] = {}

        for row_idx, key in enumerate(SENSOR_KEYS):
            lbl_sens = QLabel(DEFAULT_SENSOR_SHORT[key])
            lbl_sens.setToolTip(DEFAULT_SENSOR_NAMES.get(key, key))
            grid_s.addWidget(lbl_sens, row_idx, 0)
            self.fault_row_labels[key] = lbl_sens
            cb = QComboBox()
            cb.setToolTip(f"Выберите тип неисправности для узла «{DEFAULT_SENSOR_SHORT[key]}»")
            allowed_modes = SYSTEM_FAULT_MODES.get(key, list(FAULT_MODES.keys()))
            for fk in allowed_modes:
                cb.addItem(FAULT_MODES[fk], fk)
            cur_mode = self.sim_settings.fault_modes.get(key, "normal")
            idx = cb.findData(cur_mode)
            cb.setCurrentIndex(idx if idx >= 0 else 0)
            grid_s.addWidget(cb, row_idx, 1)
            self.fault_combos[key] = cb

            sl = QSlider(Qt.Horizontal)
            sl.setRange(0, 100)
            sl.setValue(int(self.sim_settings.severities.get(key, 0.1) * 100))
            sl.setToolTip("Степень развития дефекта от 0% (исправен) до 100% (авария)")
            lbl = QLabel(f"{sl.value()}%")
            sl.valueChanged.connect(lambda val, l=lbl: l.setText(f"{val}%"))
            grid_s.addWidget(sl, row_idx, 2)
            grid_s.addWidget(lbl, row_idx, 3)
            self.sev_sliders[key] = sl
            self.sev_labels[key] = lbl

        left.addWidget(sens_box)

        preset_box = QGroupBox("3. БЫСТРЫЕ ГОТОВЫЕ СЦЕНАРИИ")
        preset_lay = QHBoxLayout(preset_box)

        self.btn_sim_preset_ok = QPushButton("Сценарий 1: Всё в норме")
        self.btn_sim_preset_ok.clicked.connect(lambda: self.apply_preset("all_normal"))
        preset_lay.addWidget(self.btn_sim_preset_ok)

        self.btn_sim_preset_crisis = QPushButton("Сценарий 2: Редуктор + Вал")
        self.btn_sim_preset_crisis.setObjectName("tile_amber")
        self.btn_sim_preset_crisis.setMinimumHeight(36)
        self.btn_sim_preset_crisis.clicked.connect(lambda: self.apply_preset("shaft_crisis"))
        preset_lay.addWidget(self.btn_sim_preset_crisis)

        self.btn_sim_preset_mixed = QPushButton("Сценарий 3: Вспом. системы")
        self.btn_sim_preset_mixed.clicked.connect(lambda: self.apply_preset("mixed_faults"))
        preset_lay.addWidget(self.btn_sim_preset_mixed)

        left.addWidget(preset_box)
        left.addStretch()
        left_scroll.setWidget(left_container)
        layout.addWidget(left_scroll, stretch=1)

        # Правая колонка в QScrollArea
        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)
        right_scroll.setFrameShape(QFrame.NoFrame)
        right_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        right_scroll.setStyleSheet("QScrollArea { background-color: #060a0f; border: none; }")
        right_container = QWidget()
        right_container.setStyleSheet("background-color: #060a0f;")
        right = QVBoxLayout(right_container)
        right.setContentsMargins(2, 2, 6, 2)
        right.setSpacing(8)

        hw_box = QGroupBox("4. ПРОФИЛЬ РЕАЛЬНОГО СТЕНДА (RASPBERRY PI + АЦП ADS1256)")
        form_hw = QFormLayout(hw_box)

        self.spin_fs = QDoubleSpinBox()
        self.spin_fs.setRange(200.0, 30000.0)
        self.spin_fs.setValue(self.cfg.sample_rate_hz)
        self.spin_fs.setSuffix(" Гц")
        self.spin_fs.setToolTip("Сколько замеров в секунду снимает АЦП с одного датчика (по стандарту от 2000 Гц)")
        form_hw.addRow("Частота дискретизации (fs):", self.spin_fs)

        self.spin_vref = QDoubleSpinBox()
        self.spin_vref.setRange(1.0, 5.5)
        self.spin_vref.setValue(self.cfg.adc_vref)
        self.spin_vref.setSuffix(" В")
        self.spin_vref.setToolTip("Опорное напряжение АЦП ADS1256 (обычно 2.5 В или 5.0 В)")
        form_hw.addRow("Опорное напряжение ADS1256:", self.spin_vref)

        self.spin_sens = QDoubleSpinBox()
        self.spin_sens.setRange(1.0, 5000.0)
        self.spin_sens.setValue(self.cfg.sensor_sensitivity_mv_per_g)
        self.spin_sens.setSuffix(" мВ/g")
        self.spin_sens.setToolTip("Паспортная чувствительность вибродатчика: сколько милливольт он выдаёт на 1g ускорения")
        form_hw.addRow("Чувствительность датчиков:", self.spin_sens)

        self.spin_zone_b = QDoubleSpinBox()
        self.spin_zone_b.setRange(0.5, 50.0)
        self.spin_zone_b.setValue(self.cfg.zone_b_max_mms)
        self.spin_zone_b.setSuffix(" мм/с")
        self.spin_zone_b.setToolTip("Граница перехода в оранжевую Зону C (требуется контроль и планирование ТО)")
        form_hw.addRow("Базовый порог предупреждения (Зона C):", self.spin_zone_b)

        self.spin_zone_c = QDoubleSpinBox()
        self.spin_zone_c.setRange(1.0, 100.0)
        self.spin_zone_c.setValue(self.cfg.zone_c_max_mms)
        self.spin_zone_c.setSuffix(" мм/с")
        self.spin_zone_c.setToolTip("Граница перехода в красную Зону D (аварийная вибрация, требуется остановка)")
        form_hw.addRow("Базовый аварийный порог (Зона D):", self.spin_zone_c)

        self.chk_system_iso = QCheckBox("Свои нормы ISO по типу узла")
        self.chk_system_iso.setChecked(bool(self.cfg.use_system_iso_zones))
        self.chk_system_iso.setToolTip("Если включено, для насосов, рулевой машины, ДГ и ГД применяются их собственные нормы ISO/ГОСТ/РМРС")
        form_hw.addRow("Классификация ISO:", self.chk_system_iso)

        self.name_edits: Dict[str, QLineEdit] = {}
        self.name_edit_labels: Dict[str, QLabel] = {}
        for k in SENSOR_KEYS:
            ed = QLineEdit(self.cfg.sensor_names.get(k, DEFAULT_SENSOR_NAMES[k]))
            lbl_ed = QLabel(f"Название {k}:")
            form_hw.addRow(lbl_ed, ed)
            self.name_edit_labels[k] = lbl_ed
            self.name_edits[k] = ed

        btn_save_cfg = QPushButton("💾 Применить и сохранить настройки стенда")
        btn_save_cfg.setObjectName("tile_cyan")
        btn_save_cfg.setMinimumHeight(40)
        btn_save_cfg.setToolTip("Сохранить настройки в ship_vibro_config.json и сразу пересчитать замер")
        btn_save_cfg.clicked.connect(self.save_hardware_config)
        form_hw.addRow(btn_save_cfg)

        right.addWidget(hw_box)

        note_box = QGroupBox("5. ПАМЯТКА ПО ПЕРЕХОДУ НА РЕАЛЬНЫЙ СТЕНД (ADS1256)")
        note_lbl = QLabel(
            "1. Укажите паспортную чувствительность датчиков (мВ/g), частоту опроса (fs) и обороты механизмов.\n"
            "2. Формула перевода кода 24-бит АЦП в ускорение: a = ((V_adc - V_zero) / (S_mv / 1000)) × 9.80665.\n"
            "3. Программа читает 9-канальные и 4-канальные Parquet-файлы, а также реальные судовые замеры из signals/."
        )
        note_lbl.setWordWrap(True)
        note_lbl.setStyleSheet("color: #c2d4e6; font-family: 'Segoe UI'; font-size: 13px; padding: 6px;")
        n_lay = QVBoxLayout(note_box)
        n_lay.addWidget(note_lbl)
        right.addWidget(note_box)
        right.addStretch()

        right_scroll.setWidget(right_container)
        layout.addWidget(right_scroll, stretch=1)
        self.stack.addWidget(tab)

    def _build_tab_guide(self):
        """Вкладка 4: простая и понятная инструкция с расшифровкой всех пунктов интерфейса."""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(6, 6, 6, 6)

        frame = QFrame()
        frame.setObjectName("hud_panel")
        f_lay = QVBoxLayout(frame)
        f_lay.setContentsMargins(12, 12, 12, 12)

        guide = QTextEdit()
        guide.setReadOnly(True)
        guide.setStyleSheet(
            "QTextEdit { background-color: #080d14; color: #e6edf3; border: 1px solid #1e2f42; "
            "padding: 14px; font-family: 'Segoe UI'; font-size: 15px; }"
        )
        guide.setHtml("""
        <h2 style="color:#74c7ff; margin-top:0;">ИНСТРУКЦИЯ: КАК ПОЛЬЗОВАТЬСЯ ПРОГРАММОЙ «СЭУ-ВиброПрогноз»</h2>
        <p style="color:#c8d8e8;">Программа оценивает техническое состояние <b>9 ключевых механизмов судна</b> по вибросигналам (нормы ISO 20816 / ГОСТ ИСО 10816 / РМРС), находит конкретный дефект и прогнозирует, сколько часов осталось до ремонта.</p>

        <h3 style="color:#e8a24a;">0. Два режима работы судна (переключатель вверху правой панели)</h3>
        <ul style="line-height:1.6;">
          <li><b>«Классическая СЭУ (ГД + 9 систем)»:</b> традиционная схема с главным двигателем (750 об/мин), редуктором, валопроводом, ДГ и судовыми механизмами.</li>
          <li><b>«Азиподы PORT / STBD (NB 512 ProCheck)»:</b> реальная двухвинтовая пропульсивная установка ABB Azipod: по 4 датчика (<code>70-Q1..Q4</code> NDE/DE/осевой) на левом (PORT) и правом (STBD) Азиподах + питание ГЭС, частота дискретизации <code>2560 Гц</code>, рабочий диапазон <code>105–250 об/мин</code> и заводские пороги FAG ProCheck (<code>4.95</code> и <code>7.1 мм/с</code> по DIN ISO 10816-3).</li>
        </ul>

        <h3 style="color:#e8a24a;">1. Как быстро проверить программу (3 простых шага)</h3>
        <ol style="line-height:1.6;">
          <li>На вкладке <b>«1. СХЕМА И ДИАГНОСТИКА»</b> нажмите в правой панели кнопку <b>«Сценарий 2: Редуктор + Вал»</b> (или любой другой сценарий).</li>
          <li>На схеме судна сверху появятся цветные кружки и карточки <b>Д1–Д9</b>. Нажмите мышкой на любой датчик (например, <b>Д6 Редуктор</b> или <b>Д3 Валопровод</b>) — сразу обновятся графики и отчёт слева.</li>
          <li>Нажмите <b>«Прогноз износа (Рейс 240 ч)»</b> — программа прогонит 24 шага старения выбранного узла и откроет вкладку <b>«2. ПРОГНОЗ ИЗНОСА (RUL)»</b> с графиком, когда узел выйдет в аварию.</li>
        </ol>

        <h3 style="color:#e8a24a;">2. Что означают цвета и зоны (ISO 20816 / РМРС)</h3>
        <ul style="line-height:1.6;">
          <li><b style="color:#49d4a6;">[A] Зелёный — ВСЁ В НОРМЕ:</b> механизм исправен, вибрация минимальная.</li>
          <li><b style="color:#74c7ff;">[B] Голубой — ДОПУСТИМО:</b> нормальная длительная работа без ограничений.</li>
          <li><b style="color:#e8a24a;">[C] Оранжевый — ВНИМАНИЕ (предупреждение):</b> дефект развивается, нужно усилить контроль и запланировать ТО.</li>
          <li><b style="color:#e35252;">[D] Красный — АВАРИЯ (СТОП!):</b> опасный уровень вибрации, есть риск разрушения узла.</li>
        </ul>

        <h3 style="color:#e8a24a;">3. Что означает каждый блок на главном экране</h3>
        <ul style="line-height:1.6;">
          <li><b>Верхняя лента («ВРЕМЯ ЗАМЕРА»):</b> история последних замеров (каждый квадратик — один замер) и общий статус судна справа.</li>
          <li><b>Схема судна:</b> расположение всех 9 датчиков от носа к корме (Д7 Подруливающее, Д5 Дизель-генератор, Д1/Д2 Главный двигатель, Д6 Редуктор, Д8 Насосы, Д3 Валопровод, Д4 Дейдвуд/Винт, Д9 Рулевая машина). Слева крупная цифра — минимальный индекс здоровья по судну (от 0 до 100%), справа — максимальная вибрация в мм/с.</li>
          <li><b>Левая колонка («ОТЧЁТ ПО ВЫБРАННОМУ ДАТЧИКУ»):</b> подробные цифры, найденный дефект и подсказка, что делать механику.</li>
          <li><b>Центральные графики:</b> сверху — <i>Осциллограмма</i> (как вибрирует узел во времени), снизу — <i>Спектр</i> (на каких частотах находятся пики вибрации).</li>
          <li><b>Правая «ПАНЕЛЬ УПРАВЛЕНИЯ»:</b> переключение вида нижнего графика, быстрый выбор любого из 9 датчиков и готовые сценарии демонстрации.</li>
          <li><b>Нижняя панель кнопок:</b> переключение 4 вкладок + кнопки <i>«Новый замер»</i>, <i>«Авто 2с»</i> (непрерывный опрос), <i>«Рейс 240 ч»</i>, загрузка/сохранение файлов <code>.parquet</code> и выгрузка готового отчёта в HTML.</li>
        </ul>

        <h3 style="color:#e8a24a;">4. Расшифровка главных показателей и частот</h3>
        <ul style="line-height:1.6;">
          <li><b>СКЗ (мм/с):</b> среднеквадратичная виброскорость — главный показатель тяжести вибрации по ISO 20816.</li>
          <li><b>Здоровье (%):</b> интегральная оценка состояния узла (100% — новый узел, ближе к 0% — предаварийное состояние).</li>
          <li><b>RUL (часы):</b> <i>Remaining Useful Life</i> — прогноз, сколько часов узел проработает до опасного порога.</li>
          <li><b>Эксцесс:</b> показатель резких ударных импульсов (норма без ударов ~3; если больше 5–8 — появляются удары в подшипнике или зубьях).</li>
          <li><b>1X / 2X:</b> 1X — оборотная частота вала (рост = <i>дисбаланс</i>); 2X — двойная частота (рост = <i>расцентровка валов</i>).</li>
          <li><b>BPFO / BPFI:</b> частоты ударов по наружному и внутреннему кольцу подшипника (смотрят на графике <i>«Подшипники (огибающая)»</i>).</li>
          <li><b>FIRING / 0.5X:</b> частота вспышек в цилиндрах дизеля (0.5X растёт при пропуске вспышки).</li>
          <li><b>GMF:</b> зубцовая частота главного редуктора (растёт при износе или сколе зуба шестерни).</li>
          <li><b>BFF / VPF / PPF:</b> лопастные и плунжерные частоты гребного винта, насосов и гидропривода рулевой машины.</li>
        </ul>

        <h3 style="color:#e8a24a;">5. Загрузка реальных замеров (signals/*.parquet и .x5 FAG ProCheck) и стенд ADS1256</h3>
        <p style="line-height:1.6;">Кнопка <b>«Открыть файл»</b> поддерживает как <code>.parquet</code> из папки <code>signals/PORT|STBD</code> (автоматически подгружая соседние датчики одного замера на <code>2560 Гц</code>), так и архивы <b>FAG ProCheck <code>.x5</code></b> с автоматическим переключением в режим <b>Азиподы PORT/STBD</b>. Для физического стенда на Raspberry Pi + ADS1256 параметры задаются на вкладке <b>«3. СИМУЛЯТОР И СТЕНД АЦП»</b>.</p>
        """)
        f_lay.addWidget(guide)
        layout.addWidget(frame)
        self.stack.addWidget(tab)

    def _apply_mode_labels_and_spins(self):
        """Синхронизирует все подписи, поля, пороги и списки дефектов с активным режимом судна."""
        is_az = self.cfg.is_azipod_mode()
        tile_map = AZIPOD_CHANNEL_TILE_LABELS if is_az else CHANNEL_TILE_LABELS
        short_map = self.cfg.get_sensor_short()
        default_names = self.cfg.get_default_sensor_names()

        with QSignalBlocker(self.btn_mode_classic):
            self.btn_mode_classic.setChecked(not is_az)
        with QSignalBlocker(self.btn_mode_azipod):
            self.btn_mode_azipod.setChecked(is_az)
        with QSignalBlocker(self.combo_vessel_mode):
            cidx = self.combo_vessel_mode.findData(self.cfg.vessel_mode)
            if cidx >= 0:
                self.combo_vessel_mode.setCurrentIndex(cidx)

        self.lbl_rpm_row.setText("Обороты Azipod PORT (RPM):" if is_az else "Обороты ГД / вала (RPM):")
        self.spin_stbd_rpm.setEnabled(is_az)
        self.lbl_stbd_rpm_row.setEnabled(is_az)

        with QSignalBlocker(self.spin_rpm):
            self.spin_rpm.setValue(float(self.sim_settings.rpm))
        with QSignalBlocker(self.spin_stbd_rpm):
            self.spin_stbd_rpm.setValue(float(self.cfg.azipod_stbd_rpm))
        with QSignalBlocker(self.spin_power):
            self.spin_power.setValue(float(self.sim_settings.power_kw))
        with QSignalBlocker(self.spin_hours):
            self.spin_hours.setValue(float(self.sim_settings.running_hours))
        with QSignalBlocker(self.spin_temp):
            self.spin_temp.setValue(float(self.sim_settings.engine_room_temp))
        with QSignalBlocker(self.spin_fs):
            self.spin_fs.setValue(float(self.cfg.sample_rate_hz))
        with QSignalBlocker(self.spin_zone_b):
            self.spin_zone_b.setValue(float(self.cfg.zone_b_max_mms))
        with QSignalBlocker(self.spin_zone_c):
            self.spin_zone_c.setValue(float(self.cfg.zone_c_max_mms))

        for idx, k in enumerate(SENSOR_KEYS):
            if idx < self.combo_channel_select.count():
                self.combo_channel_select.setItemText(idx, short_map[k])
            if idx < self.combo_trend_sensor.count():
                self.combo_trend_sensor.setItemText(idx, short_map[k])
            if k in self.fault_row_labels:
                self.fault_row_labels[k].setText(short_map[k])
                self.fault_row_labels[k].setToolTip(default_names.get(k, k))
            if k in self.fault_combos:
                cb = self.fault_combos[k]
                with QSignalBlocker(cb):
                    cb.clear()
                    for fk in self.cfg.get_allowed_fault_modes(k):
                        cb.addItem(FAULT_MODES[fk], fk)
                    cur_mode = self.sim_settings.fault_modes.get(k, "normal")
                    fidx = cb.findData(cur_mode)
                    cb.setCurrentIndex(fidx if fidx >= 0 else 0)
            if k in self.sev_sliders:
                val = int(round(self.sim_settings.severities.get(k, 0.1) * 100))
                self.sev_sliders[k].setValue(val)
            if k in self.name_edits:
                self.name_edits[k].setText(self.cfg.sensor_names.get(k, default_names[k]))

        if is_az:
            self.btn_preset_crisis.setText("Сценарий 2: PORT + STBD подш.")
            self.btn_preset_crisis.setToolTip("Смоделировать дефект подшипников PORT/STBD и кавитацию винта ВРК")
            self.btn_preset_mixed.setText("Сценарий 3: Статор 100Гц + Ось")
            self.btn_preset_mixed.setToolTip("Смоделировать электромагнитную вибрацию 100 Гц статора ВРК и расцентровку")
            self.btn_sim_preset_crisis.setText("Сценарий 2: PORT + STBD подш.")
            self.btn_sim_preset_mixed.setText("Сценарий 3: Статор 100Гц + Ось")
        else:
            self.btn_preset_crisis.setText("Сценарий 2: Редуктор + Вал")
            self.btn_preset_crisis.setToolTip("Смоделировать дефекты главного редуктора, подшипника валопровода и гребного винта")
            self.btn_preset_mixed.setText("Сценарий 3: Вспом. системы")
            self.btn_preset_mixed.setToolTip("Смоделировать пропуск вспышки ДГ, износ зубьев, кавитацию ПУ и пульсации насосов")
            self.btn_sim_preset_crisis.setText("Сценарий 2: Редуктор + Вал")
            self.btn_sim_preset_mixed.setText("Сценарий 3: Вспом. системы")

    def switch_vessel_mode(self, mode: str, run_step: bool = True):
        """Переключает комплекс между Классической СЭУ и Азиподами PORT/STBD (NB 512)."""
        if mode not in (VESSEL_MODE_CLASSIC, VESSEL_MODE_AZIPOD):
            return
        self.cfg.vessel_mode = mode
        self.cfg.sensor_names = dict(self.cfg.get_default_sensor_names())
        if mode == VESSEL_MODE_AZIPOD:
            self.cfg.sample_rate_hz = 2560.0
            self.cfg.propeller_blades = 4
            self.cfg.azipod_stbd_rpm = 190.0
            self.cfg.dg_rpm = 750.0
            self.cfg.zone_b_max_mms = 4.95
            self.cfg.zone_c_max_mms = 7.1
            self.sim_settings = SimulationSettings.for_vessel_mode(VESSEL_MODE_AZIPOD)
            self.mode_source_label = "РЕЖИМ: АЗИПОД PORT+STBD (9 CH)"
        else:
            self.cfg.sample_rate_hz = 2000.0
            self.cfg.propeller_blades = 4
            self.cfg.dg_rpm = 1500.0
            self.cfg.zone_b_max_mms = 4.5
            self.cfg.zone_c_max_mms = 11.2
            self.sim_settings = SimulationSettings.for_vessel_mode(VESSEL_MODE_CLASSIC)
            self.mode_source_label = "РЕЖИМ: СИМУЛЯЦИЯ (9 CH)"

        self.history = {k: [] for k in SENSOR_KEYS}
        self.timeline_zones = []
        self.step_counter = 0
        self._apply_mode_labels_and_spins()
        if run_step:
            self.run_single_simulation_step()

    def _sync_settings_from_ui(self):
        self.cfg.sample_rate_hz = float(self.spin_fs.value())
        self.cfg.propeller_blades = int(self.spin_blades.value())
        self.cfg.engine_cylinders = int(self.spin_engine_cyl.value())
        self.cfg.engine_strokes = int(self.spin_engine_strokes.value())
        self.cfg.zone_b_max_mms = float(self.spin_zone_b.value())
        self.cfg.zone_c_max_mms = float(self.spin_zone_c.value())
        self.cfg.azipod_stbd_rpm = float(self.spin_stbd_rpm.value())

        self.cfg.dg_rpm = float(self.spin_dg_rpm.value())
        self.cfg.dg_cylinders = int(self.spin_dg_cyl.value())
        self.cfg.dg_strokes = int(self.spin_dg_strokes.value())
        self.cfg.gearbox_ratio = float(self.spin_gb_ratio.value())
        self.cfg.gearbox_pinion_teeth = int(self.spin_gb_teeth.value())
        self.cfg.thruster_rpm = float(self.spin_thr_rpm.value())
        self.cfg.thruster_blades = int(self.spin_thr_blades.value())
        self.cfg.thruster_bevel_teeth = int(self.spin_thr_bevel.value())
        self.cfg.pump_rpm = float(self.spin_pump_rpm.value())
        self.cfg.pump_vanes = int(self.spin_pump_vanes.value())
        self.cfg.steering_rpm = float(self.spin_steer_rpm.value())
        self.cfg.steering_pistons = int(self.spin_steer_pistons.value())
        self.cfg.use_system_iso_zones = bool(self.chk_system_iso.isChecked())

        self.sim_settings.rpm = float(self.spin_rpm.value())
        self.sim_settings.power_kw = float(self.spin_power.value())
        self.sim_settings.running_hours = float(self.spin_hours.value())
        self.sim_settings.engine_room_temp = float(self.spin_temp.value())
        for k in SENSOR_KEYS:
            self.sim_settings.fault_modes[k] = self.fault_combos[k].currentData()
            self.sim_settings.severities[k] = self.sev_sliders[k].value() / 100.0

    def save_hardware_config(self):
        self.cfg.adc_vref = float(self.spin_vref.value())
        self.cfg.sensor_sensitivity_mv_per_g = float(self.spin_sens.value())
        default_names = self.cfg.get_default_sensor_names()
        for k in SENSOR_KEYS:
            self.cfg.sensor_names[k] = self.name_edits[k].text().strip() or default_names[k]
        self._sync_settings_from_ui()
        self.cfg.save(CONFIG_PATH)
        self.run_single_simulation_step()
        self._notify_info("Настройки сохранены", f"Конфигурация стенда сохранена в:\n{CONFIG_PATH}")

    def _notify_info(self, title: str, message: str):
        if QApplication.platformName() == "offscreen":
            return
        QMessageBox.information(self, title, message)

    def apply_preset(self, preset_name: str):
        if self.cfg.is_azipod_mode():
            presets = {
                "all_normal": {k: ("normal", 10) for k in SENSOR_KEYS},
                "shaft_crisis": {
                    "sensor_1": ("normal", 14),
                    "sensor_2": ("bearing", 72),
                    "sensor_3": ("misalignment", 55),
                    "sensor_4": ("cavitation", 64),
                    "sensor_5": ("normal", 12),
                    "sensor_6": ("bearing", 68),
                    "sensor_7": ("normal", 14),
                    "sensor_8": ("imbalance", 58),
                    "sensor_9": ("normal", 12),
                },
                "mixed_faults": {
                    "sensor_1": ("electromagnetic_2f", 68),
                    "sensor_2": ("bearing", 48),
                    "sensor_3": ("misalignment", 60),
                    "sensor_4": ("cavitation", 62),
                    "sensor_5": ("electromagnetic_2f", 62),
                    "sensor_6": ("looseness", 50),
                    "sensor_7": ("misalignment", 54),
                    "sensor_8": ("cavitation", 66),
                    "sensor_9": ("cylinder_misfire", 65),
                },
            }
        else:
            presets = {
                "all_normal": {
                    "sensor_1": ("normal", 10),
                    "sensor_2": ("normal", 12),
                    "sensor_3": ("normal", 8),
                    "sensor_4": ("normal", 10),
                    "sensor_5": ("normal", 10),
                    "sensor_6": ("normal", 10),
                    "sensor_7": ("normal", 10),
                    "sensor_8": ("normal", 10),
                    "sensor_9": ("normal", 10),
                },
                "shaft_crisis": {
                    "sensor_1": ("normal", 15),
                    "sensor_2": ("misalignment", 48),
                    "sensor_3": ("bearing", 75),
                    "sensor_4": ("imbalance", 62),
                    "sensor_5": ("normal", 12),
                    "sensor_6": ("gear_tooth_crack", 72),
                    "sensor_7": ("normal", 14),
                    "sensor_8": ("normal", 12),
                    "sensor_9": ("normal", 12),
                },
                "mixed_faults": {
                    "sensor_1": ("looseness", 42),
                    "sensor_2": ("misalignment", 58),
                    "sensor_3": ("bearing", 30),
                    "sensor_4": ("cavitation", 68),
                    "sensor_5": ("cylinder_misfire", 65),
                    "sensor_6": ("gear_wear", 62),
                    "sensor_7": ("cavitation", 64),
                    "sensor_8": ("hydraulic_pulsation", 70),
                    "sensor_9": ("hydraulic_pulsation", 58),
                },
            }
        p = presets.get(preset_name)
        if not p:
            return
        for k, (mode, sev) in p.items():
            if k in self.fault_combos:
                idx = self.fault_combos[k].findData(mode)
                if idx >= 0:
                    self.fault_combos[k].setCurrentIndex(idx)
            if k in self.sev_sliders:
                self.sev_sliders[k].setValue(sev)
        self.run_single_simulation_step()

    def select_channel(self, sensor_key: str):
        if sensor_key not in SENSOR_KEYS:
            return
        self.active_channel = sensor_key
        idx = SENSOR_KEYS.index(sensor_key)
        with QSignalBlocker(self.combo_channel_select):
            self.combo_channel_select.setCurrentIndex(idx)
        with QSignalBlocker(self.combo_trend_sensor):
            self.combo_trend_sensor.setCurrentIndex(idx)
        self._refresh_ui()

    def run_single_simulation_step(self):
        self._sync_settings_from_ui()
        self.mode_source_label = (
            "РЕЖИМ: АЗИПОД PORT+STBD (9 CH)"
            if self.cfg.is_azipod_mode()
            else "РЕЖИМ: СИМУЛЯЦИЯ (9 CH)"
        )
        df = generate_frame_dataframe(self.sim_settings, self.cfg)
        self.current_df = df
        self.current_fs = self.cfg.sample_rate_hz
        self._process_frame(df, self.current_fs, append_history=True)
        self.spin_hours.setValue(self.spin_hours.value() + 1.0)

    def _on_live_tick(self):
        self.run_single_simulation_step()

    def toggle_live_monitoring(self, checked: bool):
        self.live_running = checked
        if checked:
            self.btn_live.setText("⏹ Авто 2с: ВКЛ")
            self.live_timer.start(2000)
        else:
            self.btn_live.setText("⏱ Авто 2с: ВЫКЛ")
            self.live_timer.stop()

    def run_voyage_simulation(self, degrading_sensor: Optional[str] = None):
        """Симулирует 24-шаговый рейс с постепенным развитием профильного дефекта выбранного узла."""
        self._sync_settings_from_ui()
        ch = degrading_sensor if (isinstance(degrading_sensor, str) and degrading_sensor in SENSOR_KEYS) else self.active_channel
        prof = self.cfg.get_profile(ch)
        target_fault = prof.default_voyage_fault if prof is not None else "bearing"

        self.clear_history(refresh=False)
        frames = simulate_voyage_progression(
            self.sim_settings,
            self.cfg,
            steps=24,
            hours_per_step=10.0,
            degrading_sensor=ch,
            target_fault=target_fault,
            start_severity=0.06,
            end_severity=0.86,
        )
        for df, _st in frames:
            self.current_df = df
            self.current_fs = self.cfg.sample_rate_hz
            self._process_frame(df, self.current_fs, append_history=True, refresh_ui=False)
        self.spin_hours.setValue(frames[-1][1].running_hours + 10.0)
        self.active_channel = ch
        self.combo_trend_sensor.setCurrentIndex(SENSOR_KEYS.index(ch))
        self._refresh_ui()
        self._switch_tab(1)

    def clear_history(self, refresh: bool = True):
        self.history = {k: [] for k in SENSOR_KEYS}
        self.timeline_zones = []
        self.step_counter = 0
        if refresh and self.current_df is not None:
            self._process_frame(self.current_df, self.current_fs, append_history=True)

    def _process_frame(self, df: pd.DataFrame, fs: float, append_history: bool = True, refresh_ui: bool = True):
        main_rpm = float(df["rpm"].iloc[0]) if "rpm" in df.columns else self.sim_settings.rpm
        hours = float(df["running_hours"].iloc[0]) if "running_hours" in df.columns else self.sim_settings.running_hours
        ts = str(df["timestamp"].iloc[0]) if "timestamp" in df.columns else datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        if append_history:
            self.step_counter += 1

        zone_order = {"A": 0, "B": 1, "C": 2, "D": 3}
        frame_worst = "A"

        for k in SENSOR_KEYS:
            sig = df[k].to_numpy(dtype=np.float64)
            rpm_col = f"{k}_rpm"
            ch_rpm = float(df[rpm_col].iloc[0]) if rpm_col in df.columns else self.cfg.get_channel_rpm(k, main_rpm)
            diag = analyze_signal(sig, k, ch_rpm, fs, self.cfg)
            self.latest_diags[k] = diag
            if zone_order.get(diag.iso_zone, 0) > zone_order.get(frame_worst, 0):
                frame_worst = diag.iso_zone

            health, anomaly = compute_health_and_anomaly(diag, self.cfg)
            if append_history:
                self.history[k].append(
                    HistoryPoint(
                        step_idx=self.step_counter,
                        running_hours=hours,
                        timestamp=ts,
                        rms_vel_mms=diag.rms_vel_mms,
                        kurtosis_val=diag.kurtosis_val,
                        env_peak=max(diag.env_bpfo, diag.env_bpfi, diag.env_1x),
                        crest_factor=diag.crest_factor,
                        health_index=health,
                        anomaly_score=anomaly,
                    )
                )
                if len(self.history[k]) > 150:
                    self.history[k] = self.history[k][-150:]

            self.latest_preds[k] = predict_sensor_failure(k, diag, self.history[k], self.cfg)

        if append_history:
            self.timeline_zones.append(frame_worst)
            if len(self.timeline_zones) > 40:
                self.timeline_zones = self.timeline_zones[-40:]

        if refresh_ui:
            self._refresh_ui()

    def _refresh_ui(self):
        if not self.latest_diags or self.current_df is None:
            return

        rpm = float(self.current_df["rpm"].iloc[0]) if "rpm" in self.current_df.columns else self.sim_settings.rpm
        power = float(self.current_df["power_kw"].iloc[0]) if "power_kw" in self.current_df.columns else self.sim_settings.power_kw
        ts = str(self.current_df["timestamp"].iloc[0]) if "timestamp" in self.current_df.columns else datetime.now().strftime("%H:%M:%S")
        time_only = ts.split(" ")[-1] if " " in ts else ts

        zone_order = {"A": 0, "B": 1, "C": 2, "D": 3}
        worst_zone = "A"
        short_map = self.cfg.get_sensor_short()
        sch_states = {}
        for k in SENSOR_KEYS:
            d = self.latest_diags[k]
            pr = self.latest_preds[k]
            if zone_order.get(d.iso_zone, 0) > zone_order.get(worst_zone, 0):
                worst_zone = d.iso_zone
            sch_states[k] = {
                "zone": d.iso_zone,
                "vel": d.rms_vel_mms,
                "health": pr.health_index,
                "rul": pr.rul_hours,
                "label": short_map.get(k, k),
            }

        self.timeline_bar.update_timeline(
            self.timeline_zones or [worst_zone],
            f"{time_only}:{self.step_counter % 60:02d}",
            worst_zone,
            self.mode_source_label,
        )
        self.schematic.update_state(rpm, power, sch_states, selected=self.active_channel, vessel_mode=self.cfg.vessel_mode)

        self._render_monitoring_text()
        self._render_monitoring_plots()
        self._render_prediction_tab()

    def _render_monitoring_text(self):
        d = self.latest_diags[self.active_channel]
        pr = self.latest_preds[self.active_channel]
        df = self.current_df
        hours = float(df["running_hours"].iloc[0]) if "running_hours" in df.columns else 0.0
        temp = float(df["engine_room_temp"].iloc[0]) if "engine_room_temp" in df.columns else 0.0
        ts = str(df["timestamp"].iloc[0]) if "timestamp" in df.columns else "-"
        ch_idx = SENSOR_KEYS.index(self.active_channel) + 1
        iso_a, iso_b, iso_c = d.iso_zone_thresholds

        self.lbl_channel_meta.setText(
            f"<span style='color:#74c7ff;'><b>[A{ch_idx:02d}] {d.sensor_name}</b></span><br>"
            f"СИСТЕМА: {d.system_type} &nbsp;|&nbsp; {d.iso_standard_ref}<br>"
            f"ЗАМЕР: {ts} &nbsp;|&nbsp; fs: {d.fs:.0f} Гц<br>"
            f"ОБОРОТЫ УЗЛА: {d.rpm:.1f} об/мин ({d.rot_freq_hz:.2f} Гц)<br>"
            f"НАРАБОТКА: {hours:.1f} ч &nbsp;|&nbsp; t° МО: {temp:.1f} °C"
        )

        if d.iso_zone == "D":
            self.lbl_suggested_action.setText(f"▲ АВАРИЯ (ЗОНА D): {d.dominant_fault}")
            self.lbl_suggested_action.setStyleSheet(
                "color: #ff8a8a; font-family: 'Segoe UI'; font-size: 12px; font-weight: bold; "
                "padding: 7px; background: #261012; border: 1px solid #963232;"
            )
        elif d.iso_zone == "C":
            self.lbl_suggested_action.setText(f"▲ ВНИМАНИЕ (ЗОНА C): {d.dominant_fault}")
            self.lbl_suggested_action.setStyleSheet(
                "color: #f0ae59; font-family: 'Segoe UI'; font-size: 12px; font-weight: bold; "
                "padding: 7px; background: #21180e; border: 1px solid #8a5b22;"
            )
        else:
            self.lbl_suggested_action.setText("● РЕКОМЕНДАЦИЯ: ВСЁ В НОРМЕ — ПРОДОЛЖАТЬ НАБЛЮДЕНИЕ")
            self.lbl_suggested_action.setStyleSheet(
                "color: #49d4a6; font-family: 'Segoe UI'; font-size: 12px; font-weight: bold; "
                "padding: 7px; background: #0a1816; border: 1px solid #1d4d42;"
            )

        rul_str = (
            "0 ч (ПОРОГ ПРЕВЫШЕН — ТРЕБУЕТСЯ ТО!)" if pr.rul_hours == 0.0
            else (f"~{pr.rul_hours:.1f} ч" if pr.rul_hours is not None else "> 500 ч (износ не растёт)")
        )
        recs_txt = "\n".join(f"  ▸ {r}" for r in d.recommendations)
        char_line = (
            f"Характерная частота {d.characteristic_label} ({d.characteristic_freq_hz:.1f} Гц): "
            f"{d.characteristic_amp:.2f} мм/с  |  ВЧ-шум (>280 Гц): {d.hf_energy_ratio * 100:.1f}%\n"
        )
        extra_line = ""
        if d.system_type in ("gearbox", "thruster"):
            extra_line = (
                f"Зубцовая частота GMF ({d.marker_freqs.get('GMF', 0.0):.1f} Гц): {d.amp_gmf_acc:.2f} м/с² "
                f"(боковые ±1X: {d.amp_gmf_sidebands:.2f} м/с², Огиб. 1X: {d.env_1x:.3f})\n"
            )
        elif d.system_type.startswith("azipod_"):
            extra_line = (
                f"Электромагнит. 2f сети (100 Гц): {d.amp_emf_2f:.2f} мм/с  |  "
                f"Огиб. 1X ({d.rot_freq_hz:.2f} Гц): {d.env_1x:.3f}\n"
            )
        elif d.system_type in ("main_engine", "diesel_gen"):
            extra_line = (
                f"Полуоборотная 0.5X ({d.marker_freqs.get('0.5X', 0.0):.1f} Гц): {d.amp_sub_05x:.2f} мм/с  |  "
                f"1.5X: {d.amp_15x:.2f} мм/с\n"
            )

        report = (
            f"━━ 1. ОЦЕНКА ПО НОРМАТИВУ ({d.iso_standard_ref}) ━━\n"
            f"Допуски узла:   Норма ≤ {iso_a:.1f} | Допуст. ≤ {iso_b:.1f} | Пред. ≤ {iso_c:.1f} мм/с\n"
            f"Итог по норме:  {d.iso_label}\n"
            f"Виброскорость (СКЗ): {d.rms_vel_mms:.2f} мм/с  (2–200 Гц: {d.rms_vel_2_200:.2f} | ВЧ: {d.rms_vel_hf_200_plus:.2f})\n"
            f"Виброускорение (СКЗ): {d.rms_acc_ms2:.2f} м/с²  |  Пик: {d.peak_acc_ms2:.2f} м/с²\n"
            f"Ударность (эксцесс): {d.kurtosis_val:.2f} (норма ~3)  |  Пик-фактор: {d.crest_factor:.2f}\n\n"
            f"━━ 2. ЧАСТОТЫ СПЕКТРА И ПОДШИПНИКОВ ━━\n"
            f"1X оборотная ({d.marker_freqs.get('1X', 0.0):.1f} Гц): {d.amp_1x:.2f} мм/с  |  "
            f"2X двойная ({d.marker_freqs.get('2X', 0.0):.1f} Гц): {d.amp_2x:.2f} мм/с\n"
            f"{char_line}"
            f"{extra_line}"
            f"Огибающая BPFO ({d.marker_freqs.get('BPFO', 0.0):.1f} Гц): {d.env_bpfo:.3f}  |  "
            f"BPFI ({d.marker_freqs.get('BPFI', 0.0):.1f} Гц): {d.env_bpfi:.3f}\n\n"
            f"━━ 3. ДИАГНОЗ И ПРОГНОЗ РЕСУРСА (RUL) ━━\n"
            f"Выявленный дефект: {d.dominant_fault}\n"
            f"Здоровье узла:     {pr.health_index:.1f}%  (аномалия: {pr.anomaly_score:.1f}%)\n"
            f"Стадия износа:     {pr.degradation_stage}\n"
            f"Остаток до ТО:     {rul_str}\n"
            f"Пояснение тренда:  {pr.summary_text}\n\n"
            f"━━ 4. РЕКОМЕНДАЦИИ СУДОМЕХАНИКУ ━━\n{recs_txt}"
        )
        self.txt_verdict.setText(report)

        self.lbl_hud_stats.setText(
            f"Датчик A{ch_idx:02d}  |  Зона {d.iso_zone}\n"
            f"Виброскорость: {d.rms_vel_mms:.2f} мм/с\n"
            f"Здоровье узла: {pr.health_index:.1f}%\n"
            f"Ударность (эксцесс): {d.kurtosis_val:.2f}\n"
            f"Частота {d.characteristic_label}: {d.characteristic_freq_hz:.1f} Гц ({d.characteristic_amp:.2f})\n"
            f"До ремонта (RUL): {rul_str}"
        )

    def _style_hud_axes(self, ax):
        ax.set_facecolor("#060a0f")
        ax.grid(True, linestyle="-", linewidth=0.5, color="#152332", alpha=0.85)
        for spine in ax.spines.values():
            spine.set_color("#1e3042")
            spine.set_linewidth(0.8)
        ax.tick_params(colors="#9bb0c7", labelsize=9.5)

    def _render_monitoring_plots(self):
        if not self.latest_diags or self.current_df is None:
            return
        d = self.latest_diags[self.active_channel]
        t = self.current_df["time_sec"].to_numpy()
        sig = self.current_df[self.active_channel].to_numpy()
        ch_idx = SENSOR_KEYS.index(self.active_channel) + 1

        # 1. Временная осциллограмма
        max_pts = min(len(t), int(d.fs * 2.5))
        step = max(1, max_pts // 1800)
        tx = t[:max_pts:step]
        yx = sig[:max_pts:step]

        self.ax_time.clear()
        self._style_hud_axes(self.ax_time)
        self.ax_time.axhline(0.0, color="#29435c", linewidth=0.8)
        self.ax_time.fill_between(tx, yx, 0, color="#4998d6", alpha=0.14)
        self.ax_time.plot(tx, yx, color="#dceeff", linewidth=0.9)
        self.ax_time.set_title(
            f"ОСЦИЛЛОГРАММА [A{ch_idx:02d}] — {d.sensor_name}",
            color="#74c7ff", fontsize=10.5, fontname="Segoe UI", fontweight="bold", loc="left", pad=6
        )
        self.ax_time.set_xlabel("Время, с", color="#9bb0c7", fontsize=9.5)
        self.ax_time.set_ylabel("Ускорение, м/с²", color="#9bb0c7", fontsize=9.5)
        self.ax_time.text(
            0.99, 0.92,
            f"СКЗ ускор.: {d.rms_acc_ms2:.2f} м/с²  |  Ударность (эксцесс): {d.kurtosis_val:.2f}",
            transform=self.ax_time.transAxes, ha="right", va="top",
            color="#e8a24a", fontsize=9.5, fontname="Segoe UI", fontweight="bold",
            bbox=dict(boxstyle="square,pad=0.3", facecolor="#0b1118", edgecolor="#23374b", alpha=0.92),
        )

        # 2. Спектр БПФ или Огибающая Гильберта
        self.ax_spec.clear()
        self._style_hud_axes(self.ax_spec)
        if self.spec_mode_idx == 0:
            x, y = d.freqs, d.amps_vel
            ylabel, title, col = "Скорость, мм/с", "СПЕКТР ВИБРОСКОРОСТИ (БПФ) — амплитуда по частотам", "#74c7ff"
            xlim_max = min(d.fs * 0.45, 500.0)
        elif self.spec_mode_idx == 1:
            x, y = d.freqs, d.amps_acc
            ylabel, title, col = "Ускорение, м/с²", "СПЕКТР ВИБРОУСКОРЕНИЯ (БПФ) — ВЧ шум и зубья", "#e8a24a"
            xlim_max = min(d.fs * 0.48, 900.0)
        else:
            x, y = d.env_freqs, d.env_amps
            ylabel, title, col = "Амплитуда, Ед.", "ОГИБАЮЩАЯ ГИЛЬБЕРТА — поиск дефектов подшипников", "#49d4a6"
            xlim_max = min(d.fs * 0.40, 400.0)

        self.ax_spec.fill_between(x, y, 0, color=col, alpha=0.16)
        self.ax_spec.plot(x, y, color=col, linewidth=1.1)
        self.ax_spec.set_xlim(0, xlim_max)
        self.ax_spec.set_title(title, color="#74c7ff", fontsize=10.5, fontname="Segoe UI", fontweight="bold", loc="left", pad=6)
        self.ax_spec.set_xlabel("Частота, Гц", color="#9bb0c7", fontsize=9.5)
        self.ax_spec.set_ylabel(ylabel, color="#9bb0c7", fontsize=9.5)

        marker_colors = {
            "1X": "#74c7ff",
            "2X": "#c39eff",
            "BFF": "#e8a24a",
            "BPFO": "#e35252",
            "BPFI": "#ff8d57",
            "FIRING": "#49d4a6",
            "0.5X": "#f7d060",
            "EMF_2F": "#6ee7ff",
            "GMF": "#f28b50",
            "1X_OUT": "#95c5ff",
            "VPF": "#e8a24a",
            "PPF": "#e8a24a",
        }
        plotted_count = 0
        for name, f_val in d.marker_freqs.items():
            if 0 < f_val < xlim_max:
                plotted_count += 1
                self.ax_spec.axvline(
                    f_val, color=marker_colors.get(name, "#7d90a6"),
                    linestyle=":", linewidth=1.15, alpha=0.9, label=f"{name}={f_val:.1f} Гц"
                )
        if plotted_count > 0:
            ncol = 2 if plotted_count > 4 else 1
            leg = self.ax_spec.legend(
                loc="upper right",
                ncol=ncol,
                fontsize=8.0 if ncol == 2 else 8.5,
                facecolor="#0b1118",
                edgecolor="#223447",
            )
            for txt in leg.get_texts():
                txt.set_color("#dce8f5")

        self.fig_mon.tight_layout()
        self.canvas_mon.draw()

    def _render_prediction_tab(self):
        if not self.latest_preds:
            return
        self._pred_plot_dirty = True
        if self.stack.currentIndex() == 1:
            self._render_prediction_plots()

        zone_bg = {"A": "#0d2922", "B": "#10273b", "C": "#33220f", "D": "#381316"}
        for row_idx, k in enumerate(SENSOR_KEYS):
            d = self.latest_diags[k]
            pr = self.latest_preds[k]
            rul_txt = (
                "ПРЕВЫШЕН (0 ч)" if pr.rul_hours == 0.0
                else (f"~{pr.rul_hours:.1f} ч" if pr.rul_hours is not None else "> 500 ч")
            )
            vals = [
                d.sensor_name,
                f"{d.rms_vel_mms:.2f}",
                f"Зона {d.iso_zone}",
                f"{pr.health_index:.1f}%",
                pr.degradation_stage,
                rul_txt,
                d.dominant_fault,
            ]
            for col_idx, val in enumerate(vals):
                item = QTableWidgetItem(val)
                if col_idx == 2:
                    item.setBackground(QColor(zone_bg.get(d.iso_zone, "#0b1118")))
                self.tbl_pred.setItem(row_idx, col_idx, item)

    def _render_prediction_plots(self):
        if not self.latest_preds:
            return
        self._pred_plot_dirty = False
        sel_key = self.combo_trend_sensor.currentData() or self.active_channel
        hist = self.history.get(sel_key, [])
        pred = self.latest_preds.get(sel_key)

        self.ax_trend_vel.clear()
        self.ax_trend_health.clear()
        self.ax_trend_kurt.clear()
        self._style_hud_axes(self.ax_trend_vel)
        self._style_hud_axes(self.ax_trend_health)

        _, zone_b_max, zone_c_max = self.cfg.get_iso_thresholds(sel_key)

        if hist and pred:
            hrs = np.array([p.running_hours for p in hist], dtype=float)
            if np.ptp(hrs) < 1e-6:
                hrs = np.arange(len(hist), dtype=float)
            vels = [p.rms_vel_mms for p in hist]
            hlths = [p.health_index for p in hist]
            kurts = [p.kurtosis_val for p in hist]

            self.ax_trend_vel.plot(hrs, vels, "o-", color="#74c7ff", linewidth=1.6, markersize=3.8, label="Фактический СКЗ")
            if len(pred.forecast_hours) > 1:
                self.ax_trend_vel.plot(pred.forecast_hours, pred.forecast_vel_mms, "--", color="#e8a24a", linewidth=1.7, label="Прогноз деградации")
            self.ax_trend_vel.axhline(zone_b_max, color="#e8a24a", linestyle=":", label=f"Зона C ({zone_b_max:.1f} мм/с)")
            self.ax_trend_vel.axhline(zone_c_max, color="#e35252", linestyle="--", label=f"Авария Зона D ({zone_c_max:.1f} мм/с)")
            short_map = self.cfg.get_sensor_short()
            self.ax_trend_vel.set_title(
                f"ТРЕНД И ПРОГНОЗ ВИБРОСКОРОСТИ — {short_map.get(sel_key, sel_key)}",
                color="#74c7ff", fontsize=10.5, fontname="Segoe UI", fontweight="bold", loc="left"
            )
            self.ax_trend_vel.set_xlabel("Наработка, ч", color="#9bb0c7", fontsize=9.5)
            self.ax_trend_vel.set_ylabel("СКЗ, мм/с", color="#9bb0c7", fontsize=9.5)
            self.ax_trend_vel.legend(loc="upper left", fontsize=8.5, facecolor="#0b1118", edgecolor="#223447")

            self.ax_trend_health.plot(hrs, hlths, "s-", color="#49d4a6", linewidth=1.6, markersize=3.8, label="Индекс здоровья (%)")
            self.ax_trend_kurt.plot(hrs, kurts, "^:", color="#e8a24a", linewidth=1.2, markersize=3.8, label="Ударность (эксцесс)")
            self.ax_trend_kurt.yaxis.set_label_position("right")
            self.ax_trend_kurt.yaxis.tick_right()
            self.ax_trend_kurt.set_ylabel("Ударность (эксцесс)", color="#e8a24a", fontsize=9.5)
            self.ax_trend_kurt.tick_params(colors="#e8a24a", labelsize=9.5)
            for sp in self.ax_trend_kurt.spines.values():
                sp.set_color("#1e3042")
            self.ax_trend_health.set_ylim(0, 105)
            self.ax_trend_health.set_title("СНИЖЕНИЕ ЗДОРОВЬЯ УЗЛА И УДАРНОСТЬ", color="#74c7ff", fontsize=10.5, fontname="Segoe UI", fontweight="bold", loc="left")
            self.ax_trend_health.set_xlabel("Наработка, ч", color="#9bb0c7", fontsize=9.5)
            self.ax_trend_health.set_ylabel("Здоровье, %", color="#49d4a6", fontsize=9.5)
            self.ax_trend_health.legend(loc="lower left", fontsize=8.5, facecolor="#0b1118", edgecolor="#223447")

        self.fig_pred.tight_layout()
        self.canvas_pred.draw()

    def open_parquet_dialog(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Открыть файл вибрации (Parquet или архив ProCheck .x5)",
            APP_DIR,
            "Данные вибрации (*.parquet *.x5);;Parquet Files (*.parquet);;ProCheck Archives (*.x5)",
        )
        if not path:
            return
        try:
            if path.lower().endswith(".x5"):
                if not self.cfg.is_azipod_mode():
                    self.switch_vessel_mode(VESSEL_MODE_AZIPOD, run_step=False)
                df, fs, meta = load_x5_measurement(path, default_rpm=self.spin_rpm.value())
                self.current_df = df
                self.current_fs = fs
                with QSignalBlocker(self.spin_fs):
                    self.spin_fs.setValue(float(fs))
                with QSignalBlocker(self.spin_rpm):
                    self.spin_rpm.setValue(float(meta["rpm"]))
                with QSignalBlocker(self.spin_stbd_rpm):
                    self.spin_stbd_rpm.setValue(float(meta["rpm"]))
                self.cfg.sample_rate_hz = float(fs)
                self.cfg.azipod_stbd_rpm = float(meta["rpm"])
                self.mode_source_label = f"PROCHECK .X5 ({meta['side']}): {os.path.basename(path)} (9 CH)"
                self._process_frame(df, fs, append_history=True)
            else:
                df, fs = load_parquet_measurement(
                    path,
                    default_fs=self.cfg.sample_rate_hz,
                    default_rpm=self.spin_rpm.value(),
                    cfg=self.cfg,
                )
                if "vessel_mode" in df.columns and df["vessel_mode"].iloc[0] == VESSEL_MODE_AZIPOD:
                    if not self.cfg.is_azipod_mode():
                        self.switch_vessel_mode(VESSEL_MODE_AZIPOD, run_step=False)
                    with QSignalBlocker(self.spin_fs):
                        self.spin_fs.setValue(float(fs))
                    self.cfg.sample_rate_hz = float(fs)
                    if "rpm" in df.columns:
                        r_val = float(df["rpm"].iloc[0])
                        with QSignalBlocker(self.spin_rpm):
                            self.spin_rpm.setValue(r_val)
                        with QSignalBlocker(self.spin_stbd_rpm):
                            self.spin_stbd_rpm.setValue(r_val)
                        self.cfg.azipod_stbd_rpm = r_val
                self.current_df = df
                self.current_fs = fs
                self.mode_source_label = f"ФАЙЛ: {os.path.basename(path)} (9 CH)"
                self._process_frame(df, fs, append_history=True)
        except Exception as e:
            if QApplication.platformName() != "offscreen":
                QMessageBox.critical(self, "Ошибка чтения файла", str(e))

    def save_parquet_dialog(self):
        if self.current_df is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Сохранить замер в Parquet",
            os.path.join(APP_DIR, "vibration_9channels.parquet"),
            "Parquet Files (*.parquet)",
        )
        if not path:
            return
        self.current_df.to_parquet(path, engine="pyarrow", index=False)
        self._notify_info("Сохранено", f"Пакет вибрации сохранён:\n{path}")

    def export_html_report(self, output_path: Optional[str] = None):
        if not self.latest_diags:
            return
        default_name = os.path.join(APP_DIR, f"vibro_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html")
        interactive = not isinstance(output_path, str)
        if isinstance(output_path, str):
            path = output_path
        else:
            path, _ = QFileDialog.getSaveFileName(self, "Сохранить отчёт диагностики", default_name, "HTML Report (*.html)")
        if not path:
            return

        rows_html = []
        for idx, k in enumerate(SENSOR_KEYS, start=1):
            d = self.latest_diags[k]
            pr = self.latest_preds[k]
            rul_txt = "0 ч (Превышен)" if pr.rul_hours == 0.0 else (f"~{pr.rul_hours:.1f} ч" if pr.rul_hours is not None else "> 500 ч")
            recs = "<br>".join(d.recommendations)
            iso_a, iso_b, iso_c = d.iso_zone_thresholds
            rows_html.append(
                f"<tr><td>A{idx:02d}: {d.sensor_name}</td><td>{d.iso_standard_ref}<br><small>A≤{iso_a:.1f} B≤{iso_b:.1f} C≤{iso_c:.1f}</small></td>"
                f"<td>{d.rpm:.0f}</td><td>{d.rms_vel_mms:.2f}</td><td>Зона {d.iso_zone}</td>"
                f"<td>{pr.health_index:.1f}%</td><td>{d.kurtosis_val:.2f}</td>"
                f"<td>{d.characteristic_label}: {d.characteristic_freq_hz:.1f} Гц ({d.characteristic_amp:.2f})</td>"
                f"<td>{rul_txt}</td><td>{d.dominant_fault}</td><td>{recs}</td></tr>"
            )

        mode_hdr = (
            "Азиподы PORT / STBD (NB 512, FAG ProCheck)"
            if self.cfg.is_azipod_mode()
            else "Классическая СЭУ (9 судовых систем)"
        )
        rpm_lbl = "Обороты Азиподов" if self.cfg.is_azipod_mode() else "Обороты ГД"

        html = f"""<!DOCTYPE html>
<html lang="ru"><head><meta charset="utf-8"><title>Отчёт вибродиагностики — {mode_hdr}</title>
<style>body{{font-family:Segoe UI,sans-serif;background:#ffffff;color:#000000;padding:24px;}}
table{{border-collapse:collapse;width:100%;background:#fff;}} th,td{{border:1px solid #333;padding:7px 9px;text-align:left;font-size:12px;color:#000;}}
th{{background:#eaeef2;color:#000;}}</style></head>
<body>
<h2>Отчёт вибродиагностики и прогноза поломок — {mode_hdr}</h2>
<p><b>Дата:</b> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | <b>{rpm_lbl}:</b> {self.sim_settings.rpm:.0f} об/мин | <b>Мощность:</b> {self.sim_settings.power_kw:.0f} кВт</p>
<table><tr><th>Канал / Узел</th><th>Норматив ISO/ГОСТ/РМРС</th><th>об/мин</th><th>СКЗ (мм/с)</th><th>ISO</th><th>Здоровье</th><th>Эксцесс</th><th>Характерная частота</th><th>Прогноз RUL</th><th>Диагноз</th><th>Рекомендации</th></tr>
{''.join(rows_html)}
</table></body></html>"""

        with open(path, "w", encoding="utf-8") as f:
            f.write(html)
        if interactive:
            self._notify_info("Отчёт готов", f"HTML-отчёт сохранён:\n{path}")


def main():
    app = QApplication(sys.argv)
    win = ShipVibroApp()
    if "--smoke-test" in sys.argv:
        app.processEvents()
        if len(win.latest_diags) != len(SENSOR_KEYS):
            sys.exit(2)
        win.select_channel(SENSOR_KEYS[-1])
        app.processEvents()
        pix = win.schematic.grab()
        if pix.isNull():
            sys.exit(3)
        sys.exit(0)
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
