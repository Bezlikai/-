"""Голографическая HUD-мнемосхема СЭУ (стиль Rolls-Royce Shore Control Centre, 9 каналов)."""

import math
from typing import Dict, List, Optional, Tuple
from PyQt5.QtCore import Qt, QRectF, QPointF, pyqtSignal
from PyQt5.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetrics,
    QFontMetricsF,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
    QRadialGradient,
)
from PyQt5.QtWidgets import QWidget

from config import (
    AZIPOD_CARD_SHORT,
    AZIPOD_SCHEMATIC_DISPLAY_ORDER,
    AZIPOD_SENSOR_SHORT,
    DEFAULT_SENSOR_SHORT,
    SCHEMATIC_CARD_SHORT,
    SCHEMATIC_DISPLAY_ORDER,
    SENSOR_KEYS,
    VESSEL_MODE_AZIPOD,
    VESSEL_MODE_CLASSIC,
)


# Палитра HUD (вдохновлена концептом Rolls-Royce Control Centre)
HUD_BG = QColor("#060a0f")
HUD_GRID = QColor(28, 46, 64, 110)
HUD_CYAN = QColor("#74c7ff")
HUD_CYAN_SOFT = QColor(116, 199, 255, 75)
HUD_CYAN_FILL = QColor(42, 118, 178, 34)
HUD_AMBER = QColor("#e8a24a")
HUD_RED = QColor("#e35252")
HUD_MINT = QColor("#49d4a6")
HUD_TEXT = QColor("#e6edf3")
HUD_MUTED = QColor("#7d90a6")

ZONE_COLORS = {
    "A": HUD_MINT,   # Норма — бирюзово-зелёный
    "B": HUD_CYAN,   # Допустимо — ледяной голубой
    "C": HUD_AMBER,  # Предупреждение — янтарно-медный
    "D": HUD_RED,    # Авария — красный
}


class PropulsionSchematicWidget(QWidget):
    """Отрисовывает голографический разрез судна с 9 интерактивными HUD-узлами СЭУ."""

    sensor_selected = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(315)
        self.setMaximumHeight(365)
        self.setMouseTracking(True)
        self.setToolTip(
            "Интерактивная схема судна с 9 вибродатчиками.\n"
            "Нажмите на любой кружок на схеме или карточку снизу, чтобы выбрать датчик и посмотреть его графики."
        )
        self.selected_sensor: str = "sensor_1"
        self.hover_sensor: Optional[str] = None
        self.vessel_mode: str = VESSEL_MODE_CLASSIC
        self.rpm: float = 750.0
        self.power_kw: float = 4200.0
        self.sensor_states: Dict[str, dict] = {
            k: {"zone": "A", "vel": 0.7, "health": 98.0, "rul": None, "label": DEFAULT_SENSOR_SHORT[k]}
            for k in SENSOR_KEYS
        }
        self._node_rects: Dict[str, QRectF] = {}
        self._ring_centers: Dict[str, QPointF] = {}
        self._leader_segments: Dict[str, List[Tuple[QPointF, QPointF]]] = {}
        self._hull_label_rects: List[QRectF] = []

    def update_state(
        self,
        rpm: float,
        power_kw: float,
        states: Dict[str, dict],
        selected: Optional[str] = None,
        vessel_mode: Optional[str] = None,
    ) -> None:
        self.rpm = rpm
        self.power_kw = power_kw
        self.sensor_states = states
        if selected:
            self.selected_sensor = selected
        if vessel_mode in (VESSEL_MODE_CLASSIC, VESSEL_MODE_AZIPOD):
            self.vessel_mode = vessel_mode
        self.update()

    def _hit_test(self, pos: QPointF) -> Optional[str]:
        for key, rect in self._node_rects.items():
            if rect.contains(pos):
                return key
        for key, c in self._ring_centers.items():
            dx = pos.x() - c.x()
            dy = pos.y() - c.y()
            if (dx * dx + dy * dy) <= 22.0 * 22.0:
                return key
        return None

    def mouseMoveEvent(self, event):
        hit = self._hit_test(QPointF(event.pos()))
        if hit != self.hover_sensor:
            self.hover_sensor = hit
            self.setCursor(Qt.PointingHandCursor if hit else Qt.ArrowCursor)
            self.update()
        super().mouseMoveEvent(event)

    def mousePressEvent(self, event):
        hit = self._hit_test(QPointF(event.pos()))
        if hit:
            self.selected_sensor = hit
            self.sensor_selected.emit(hit)
            self.update()
            return
        super().mousePressEvent(event)

    def _draw_corner_brackets(self, p: QPainter, rect: QRectF, color: QColor, size: float = 7.0, width: float = 1.4):
        p.setPen(QPen(color, width))
        x1, y1, x2, y2 = rect.left(), rect.top(), rect.right(), rect.bottom()
        # Top-left
        p.drawLine(QPointF(x1, y1 + size), QPointF(x1, y1))
        p.drawLine(QPointF(x1, y1), QPointF(x1 + size, y1))
        # Top-right
        p.drawLine(QPointF(x2 - size, y1), QPointF(x2, y1))
        p.drawLine(QPointF(x2, y1), QPointF(x2, y1 + size))
        # Bottom-left
        p.drawLine(QPointF(x1, y2 - size), QPointF(x1, y2))
        p.drawLine(QPointF(x1, y2), QPointF(x1 + size, y2))
        # Bottom-right
        p.drawLine(QPointF(x2 - size, y2), QPointF(x2, y2))
        p.drawLine(QPointF(x2, y2), QPointF(x2, y2 - size))

    def _draw_tactical_grid(self, p: QPainter, w: float, h: float):
        # Радиальное свечение в центре под голограммой
        grad = QRadialGradient(w * 0.54, h * 0.44, max(w, h) * 0.55)
        grad.setColorAt(0.0, QColor(20, 44, 68, 120))
        grad.setColorAt(0.65, QColor(9, 17, 26, 220))
        grad.setColorAt(1.0, HUD_BG)
        p.fillRect(self.rect(), grad)

        # Координатная сетка
        p.setPen(QPen(HUD_GRID, 1.0))
        step = 34
        for x in range(0, int(w), step):
            p.drawLine(x, 0, x, int(h))
        for y in range(0, int(h), step):
            p.drawLine(0, y, int(w), y)

        # Радарные окружности за корпусом судна
        cx, cy = w * 0.54, h * 0.44
        p.setBrush(Qt.NoBrush)
        for r, alpha in [(82, 55), (145, 42), (220, 28)]:
            p.setPen(QPen(QColor(116, 199, 255, alpha), 1.0, Qt.DashLine if r == 145 else Qt.SolidLine))
            p.drawEllipse(QPointF(cx, cy), r, r)

        # Калибровочные крестики '+' по углам HUD
        p.setPen(QPen(QColor(116, 199, 255, 110), 1.0))
        for px, py in [(w * 0.25, h * 0.14), (w * 0.80, h * 0.14), (w * 0.25, h * 0.60), (w * 0.80, h * 0.60)]:
            p.drawLine(QPointF(px - 6, py), QPointF(px + 6, py))
            p.drawLine(QPointF(px, py - 6), QPointF(px, py + 6))

        # Перспективная линия голографического стола под килем
        p.setPen(QPen(QColor(116, 199, 255, 48), 1.0))
        base_y = h * 0.62
        p.drawLine(QPointF(w * 0.16, base_y), QPointF(w * 0.91, base_y))
        for frac in [0.24, 0.38, 0.52, 0.66, 0.80]:
            tx = w * frac
            bx = w * (0.52 + (frac - 0.52) * 1.18)
            p.drawLine(QPointF(tx, base_y - 10), QPointF(bx, base_y + 12))

    def _draw_left_kpi_hud(self, p: QPainter, min_health: float, worst_zone: str):
        num_color = HUD_AMBER if worst_zone == "C" else (HUD_RED if worst_zone == "D" else HUD_TEXT)
        f_big = QFont("Segoe UI Light", 32)
        if not QFont(f_big).exactMatch():
            f_big = QFont("Bahnschrift Light", 30)
        p.setFont(f_big)
        p.setPen(num_color)
        score_str = f"{int(round(min_health)):02d}"
        p.drawText(QRectF(14, 8, 76, 54), Qt.AlignLeft | Qt.AlignVCenter, score_str)

        # Вертикальный тонкий разделитель
        p.setPen(QPen(QColor(116, 199, 255, 110), 1.2))
        p.drawLine(QPointF(92, 14), QPointF(92, 58))

        p.setPen(HUD_AMBER if worst_zone in ("C", "D") else HUD_CYAN)
        p.setFont(QFont("Segoe UI", 10, QFont.Bold))
        title_txt = (
            "АЗИПОДЫ PORT + STBD (NB 512) // 9 ДАТЧИКОВ"
            if self.vessel_mode == VESSEL_MODE_AZIPOD
            else "СУДОВАЯ СЭУ // 9 ДАТЧИКОВ"
        )
        p.drawText(QRectF(102, 10, 340, 20), Qt.AlignLeft | Qt.AlignVCenter, title_txt)

        p.setPen(QColor("#b8c9dc"))
        p.setFont(QFont("Segoe UI", 9))
        status_map = {
            "A": "В норме",
            "B": "Допустимо",
            "C": "Внимание: нужен осмотр",
            "D": "АВАРИЯ!",
        }
        p.drawText(
            QRectF(102, 30, 320, 18),
            Qt.AlignLeft | Qt.AlignVCenter,
            f"Статус: {status_map.get(worst_zone, 'В норме')}  |  {self.rpm:.0f} об/мин",
        )
        p.drawText(
            QRectF(102, 48, 320, 18),
            Qt.AlignLeft | Qt.AlignVCenter,
            f"Мощность: {self.power_kw:.0f} кВт  |  Мин. здоровье: {min_health:.1f}%",
        )

        # Подпись секции строго под блоком POWER (x=14, y=70, ширина <= 232 px чтобы не заходить на Д7)
        cap_font = QFont("Segoe UI", 8, QFont.Bold)
        p.setFont(cap_font)
        p.setPen(QColor(116, 199, 255, 175))
        cap_text = "СХЕМА РАЗМЕЩЕНИЯ ДАТЧИКОВ"
        fm = QFontMetricsF(cap_font)
        cap_w = min(232.0, fm.horizontalAdvance(cap_text) + 4.0)
        cap_rect = QRectF(14.0, 70.0, cap_w, 16.0)
        p.drawText(cap_rect, Qt.AlignLeft | Qt.AlignVCenter, cap_text)
        self._hull_label_rects.append(cap_rect)

    def _draw_right_radial_gauge(self, p: QPainter, w: float, max_vel: float, worst_zone: str):
        cx, cy = w - 58.0, 46.0
        radius = 29.0
        rect = QRectF(cx - radius, cy - radius, radius * 2, radius * 2)

        # Фоновое кольцо
        p.setPen(QPen(QColor(34, 52, 70, 180), 4.5))
        p.drawArc(rect, 0, 360 * 16)

        # Активная дуга по уровню виброскорости (до 15 мм/с = 100%)
        ratio = min(1.0, max(0.06, max_vel / 15.0))
        arc_col = ZONE_COLORS.get(worst_zone, HUD_CYAN)
        p.setPen(QPen(HUD_CYAN, 4.5, Qt.SolidLine, Qt.FlatCap))
        p.drawArc(rect, 210 * 16, int(-min(ratio, 0.5) * 280 * 16))
        if ratio > 0.35:
            p.setPen(QPen(arc_col, 5.0, Qt.SolidLine, Qt.FlatCap))
            p.drawArc(rect, (210 - int(0.35 * 280)) * 16, int(-(ratio - 0.35) * 280 * 16))

        inner = QRectF(cx - 20, cy - 20, 40, 40)
        p.setPen(QPen(QColor(116, 199, 255, 90), 1.0, Qt.DotLine))
        p.drawEllipse(inner)

        # Код активного канала в центре (A01..A09)
        idx_num = SENSOR_KEYS.index(self.selected_sensor) + 1 if self.selected_sensor in SENSOR_KEYS else 1
        p.setPen(HUD_TEXT)
        p.setFont(QFont("Consolas", 10, QFont.Bold))
        p.drawText(QRectF(cx - 22, cy - 11, 44, 22), Qt.AlignCenter, f"A{idx_num:02d}")

        # Подпись слева от кольца
        p.setPen(HUD_AMBER if worst_zone in ("C", "D") else HUD_TEXT)
        p.setFont(QFont("Segoe UI Light", 19))
        p.drawText(QRectF(cx - 165, 14, 128, 30), Qt.AlignRight | Qt.AlignVCenter, f"{max_vel:.1f}")
        p.setPen(QColor("#9bb0c7"))
        p.setFont(QFont("Segoe UI", 8, QFont.Bold))
        p.drawText(QRectF(cx - 235, 46, 198, 18), Qt.AlignRight | Qt.AlignVCenter, "МАКС. ВИБРАЦИЯ (мм/с)")

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)

        w = float(self.width())
        h = float(self.height())

        self._node_rects.clear()
        self._ring_centers.clear()
        self._leader_segments.clear()
        self._hull_label_rects.clear()

        self._draw_tactical_grid(p, w, h)

        # Тонкая внешняя рамка с HUD-уголками
        p.setPen(QPen(QColor("#1a2938"), 1.0))
        p.drawRect(QRectF(2, 2, w - 4, h - 4))
        self._draw_corner_brackets(p, QRectF(4, 4, w - 8, h - 8), HUD_CYAN, size=10.0, width=1.6)

        # Агрегатные метрики по 9 каналам СЭУ
        min_health = min((self.sensor_states.get(k, {}).get("health", 100.0) for k in SENSOR_KEYS), default=100.0)
        max_vel = max((self.sensor_states.get(k, {}).get("vel", 0.0) for k in SENSOR_KEYS), default=0.0)
        zone_order = {"A": 0, "B": 1, "C": 2, "D": 3}
        worst_zone = max(
            (self.sensor_states.get(k, {}).get("zone", "A") for k in SENSOR_KEYS),
            key=lambda z: zone_order.get(z, 0),
        )

        self._draw_left_kpi_hud(p, min_health, worst_zone)
        self._draw_right_radial_gauge(p, w, max_vel, worst_zone)

        is_azipod = (self.vessel_mode == VESSEL_MODE_AZIPOD)
        display_order = AZIPOD_SCHEMATIC_DISPLAY_ORDER if is_azipod else SCHEMATIC_DISPLAY_ORDER
        card_short_map = AZIPOD_CARD_SHORT if is_azipod else SCHEMATIC_CARD_SHORT

        # === ГОЛОГРАФИЧЕСКИЙ СИЛУЭТ КОРПУСА СУДНА ===
        cy = h * 0.44
        hull_l = max(w * 0.20, 250.0)
        hull_r = w * 0.89
        hull_w = max(hull_r - hull_l, 400.0)
        keel_y = cy + 36.0
        deck_y = cy - 28.0
        shaft_y = cy + 8.0

        if is_azipod:
            # Силовой корпус судна (двойной кормовой вырез под Азиподы PORT и STBD)
            hull_rect = QRectF(hull_l + 6, deck_y - 10, hull_w - 12, keel_y - deck_y + 12)
            p.setBrush(QBrush(HUD_CYAN_FILL))
            p.setPen(QPen(QColor(116, 199, 255, 165), 1.5))
            p.drawRoundedRect(hull_rect, 18.0, 18.0)

            # Ось и переборки между гондолами и центральным ГЭС
            p.setPen(QPen(QColor(116, 199, 255, 42), 1.0))
            for frac in (0.43, 0.57):
                fx = hull_l + hull_w * frac
                p.drawLine(QPointF(fx, deck_y - 8), QPointF(fx, keel_y))

            # Гондола Azipod PORT (левый борт, датчики 70-Q4, 70-Q2, 70-Q1, 70-Q3)
            port_box = QRectF(hull_l + hull_w * 0.045, cy - 18.0, hull_w * 0.365, 48.0)
            p.setBrush(QBrush(QColor(30, 92, 150, 62)))
            p.setPen(QPen(HUD_CYAN, 1.4))
            p.drawRoundedRect(port_box, 10.0, 10.0)
            p.setPen(QPen(QColor(116, 199, 255, 195), 3.0))
            p.drawLine(QPointF(port_box.left() - 14, cy + 6.0), QPointF(port_box.right() - 8, cy + 6.0))
            # 4-лопастной винт PORT
            prop_p_x = port_box.left() - 14.0
            p.setBrush(QBrush(QColor(116, 199, 255, 100)))
            p.setPen(QPen(HUD_CYAN, 1.3))
            for sgn in (-1.0, 1.0):
                p.drawPolygon(QPolygonF([
                    QPointF(prop_p_x, cy + 6.0),
                    QPointF(prop_p_x - 5.0, cy + 6.0 + sgn * 18.0),
                    QPointF(prop_p_x + 6.0, cy + 6.0 + sgn * 16.0),
                ]))

            # Гондола Azipod STBD (правый борт, датчики 70-Q3, 70-Q1, 70-Q2, 70-Q4)
            stbd_box = QRectF(hull_l + hull_w * 0.59, cy - 18.0, hull_w * 0.365, 48.0)
            p.setBrush(QBrush(QColor(30, 92, 150, 62)))
            p.setPen(QPen(HUD_CYAN, 1.4))
            p.drawRoundedRect(stbd_box, 10.0, 10.0)
            p.setPen(QPen(QColor(116, 199, 255, 195), 3.0))
            p.drawLine(QPointF(stbd_box.left() + 8, cy + 6.0), QPointF(stbd_box.right() + 14, cy + 6.0))
            # 4-лопастной винт STBD
            prop_s_x = stbd_box.right() + 14.0
            p.setBrush(QBrush(QColor(116, 199, 255, 100)))
            p.setPen(QPen(HUD_CYAN, 1.3))
            for sgn in (-1.0, 1.0):
                p.drawPolygon(QPolygonF([
                    QPointF(prop_s_x, cy + 6.0),
                    QPointF(prop_s_x - 6.0, cy + 6.0 + sgn * 16.0),
                    QPointF(prop_s_x + 5.0, cy + 6.0 + sgn * 18.0),
                ]))

            # Центральный ДГ / ГЭС + шины электропитания на PORT и STBD
            ges_x = hull_l + hull_w * 0.50
            ges_rect = QRectF(ges_x - 28.0, cy - 22.0, 56.0, 30.0)
            p.setBrush(QBrush(QColor(36, 110, 175, 70)))
            p.setPen(QPen(HUD_CYAN, 1.4))
            p.drawRect(ges_rect)
            p.setPen(QPen(QColor(73, 212, 166, 150), 1.4, Qt.DashLine))
            p.drawLine(QPointF(ges_rect.left(), cy - 6.0), QPointF(port_box.right(), cy - 6.0))
            p.drawLine(QPointF(ges_rect.right(), cy - 6.0), QPointF(stbd_box.left(), cy - 6.0))

            # Названия секций строго НАД бейджами (y = 72..88, ниже правого кольца)
            pod_font = QFont("Segoe UI", 8, QFont.Bold)
            p.setFont(pod_font)
            p.setPen(QColor(210, 238, 255, 230))
            for label_txt, lx, lw in (
                ("AZIPOD PORT (ЛЕВ. БОРТ)", port_box.left(), port_box.width()),
                ("ГЭС (ПИТАНИЕ)", ges_x - 52.0, 104.0),
                ("AZIPOD STBD (ПРАВ. БОРТ)", stbd_box.left(), stbd_box.width()),
            ):
                lrect = QRectF(lx, 72.0, lw, 15.0)
                p.drawText(lrect, Qt.AlignCenter, label_txt)
                self._hull_label_rects.append(lrect)

            node_anchors: Dict[str, QPointF] = {
                "sensor_4": QPointF(hull_l + hull_w * 0.08, cy + 16.0),
                "sensor_2": QPointF(hull_l + hull_w * 0.18, cy - 4.0),
                "sensor_1": QPointF(hull_l + hull_w * 0.28, cy + 16.0),
                "sensor_3": QPointF(hull_l + hull_w * 0.38, cy - 4.0),
                "sensor_9": QPointF(hull_l + hull_w * 0.50, cy - 10.0),
                "sensor_7": QPointF(hull_l + hull_w * 0.62, cy - 4.0),
                "sensor_5": QPointF(hull_l + hull_w * 0.72, cy + 16.0),
                "sensor_6": QPointF(hull_l + hull_w * 0.82, cy - 4.0),
                "sensor_8": QPointF(hull_l + hull_w * 0.92, cy + 16.0),
            }
        else:
            hull_path = QPainterPath()
            hull_path.moveTo(hull_l + 18, keel_y)
            hull_path.quadTo(hull_l - 4, keel_y - 16, hull_l + 6, deck_y - 10)  # Форштевень (не заходит на заголовок)
            hull_path.lineTo(hull_l + hull_w * 0.66, deck_y - 10)                # Главная палуба
            hull_path.lineTo(hull_l + hull_w * 0.70, deck_y - 30)                # Рубка / надстройка
            hull_path.lineTo(hull_l + hull_w * 0.86, deck_y - 30)
            hull_path.lineTo(hull_l + hull_w * 0.91, deck_y - 6)
            hull_path.lineTo(hull_r, deck_y - 6)                                 # Кормовой подзор
            hull_path.lineTo(hull_r - 20, keel_y - 18)                           # Туннель гребного винта
            hull_path.lineTo(hull_r - 36, keel_y)
            hull_path.closeSubpath()

            p.setBrush(QBrush(HUD_CYAN_FILL))
            p.setPen(QPen(QColor(116, 199, 255, 165), 1.5))
            p.drawPath(hull_path)

            # Внутренние шпангоуты и ватерлинии на голограмме корпуса
            p.setPen(QPen(QColor(116, 199, 255, 42), 1.0))
            p.drawLine(QPointF(hull_l + 8, shaft_y), QPointF(hull_r - 14, shaft_y))
            for i in range(1, 10):
                fx = hull_l + hull_w * (i / 10.0)
                p.drawLine(QPointF(fx, deck_y - 8), QPointF(fx, keel_y - 2))

            # === УЗЛЫ СЭУ ВНУТРИ РАЗРЕЗА (9 СИСТЕМ) ===
            # 1) Носовое подруливающее устройство (Д7, x=0.07)
            thr_x = hull_l + hull_w * 0.07
            thr_y = cy + 16.0
            p.setBrush(QBrush(QColor(24, 72, 118, 65)))
            p.setPen(QPen(HUD_CYAN, 1.2))
            p.drawRect(QRectF(thr_x - 10, deck_y + 4, 20, keel_y - deck_y - 6))
            p.drawEllipse(QPointF(thr_x, thr_y), 9.0, 9.0)
            p.drawLine(QPointF(thr_x - 7, thr_y), QPointF(thr_x + 7, thr_y))

            # 2) Дизель-генераторы ДГ (Д5, x=0.16, полностью слева от ГД)
            dg_x = hull_l + hull_w * 0.16
            dg_y = cy - 16.0
            dg_w = min(46.0, hull_w * 0.068)
            dg_rect = QRectF(dg_x - dg_w * 0.5, dg_y - 12.0, dg_w, 24.0)
            p.setBrush(QBrush(QColor(36, 110, 175, 58)))
            p.setPen(QPen(HUD_CYAN, 1.3))
            p.drawRect(dg_rect)
            p.drawLine(QPointF(dg_rect.center().x(), dg_rect.top()), QPointF(dg_rect.center().x(), dg_rect.bottom()))

            # 3) Главный двигатель (Д1 x=0.28, Д2 x=0.40)
            eng_x = hull_l + hull_w * 0.24
            eng_w = hull_w * 0.20
            eng_top = cy - 4.0
            eng_h = 36.0
            eng_rect = QRectF(eng_x, eng_top, eng_w, eng_h)

            p.setBrush(QBrush(QColor(36, 110, 175, 58)))
            p.setPen(QPen(HUD_CYAN, 1.5))
            p.drawRect(eng_rect)
            cyl_w = (eng_w - 10.0) / 6.0
            for ci in range(6):
                cx_cyl = eng_rect.left() + 5.0 + ci * cyl_w
                p.drawRect(QRectF(cx_cyl + 1.0, eng_rect.top() - 6.0, max(3.0, cyl_w - 2.0), 6.0))

            eng_font = QFont("Segoe UI", 8, QFont.Bold)
            p.setFont(eng_font)
            p.setPen(QColor(210, 238, 255, 230))
            eng_text_rect = QRectF(eng_rect.left() + 2.0, eng_rect.top() + 1.0, eng_rect.width() - 4.0, 14.0)
            p.drawText(eng_text_rect, Qt.AlignCenter, "ГЛАВНЫЙ ДВИГАТЕЛЬ")
            fm_eng = QFontMetricsF(eng_font)
            eng_txt_w = min(eng_text_rect.width(), fm_eng.horizontalAdvance("ГЛАВНЫЙ ДВИГАТЕЛЬ") + 4.0)
            self._hull_label_rects.append(
                QRectF(eng_text_rect.center().x() - eng_txt_w * 0.5, eng_text_rect.top(), eng_txt_w, eng_text_rect.height())
            )

            # 4) Линия гребного вала от ГД к винту
            shaft_start = eng_rect.right()
            prop_x = hull_l + hull_w * 0.855
            p.setPen(QPen(QColor(116, 199, 255, 190), 3.6))
            p.drawLine(QPointF(shaft_start, shaft_y), QPointF(prop_x, shaft_y))
            p.setPen(QPen(QColor(225, 245, 255, 220), 1.1))
            p.drawLine(QPointF(shaft_start, shaft_y - 1.0), QPointF(prop_x, shaft_y - 1.0))

            # 5) Главный редуктор (Д6, x=0.51)
            gb_x = hull_l + hull_w * 0.51
            gb_w = min(44.0, hull_w * 0.056)
            gb_rect = QRectF(gb_x - gb_w * 0.5, shaft_y - 17.0, gb_w, 34.0)
            p.setBrush(QBrush(QColor(36, 110, 175, 72)))
            p.setPen(QPen(HUD_CYAN, 1.3))
            p.drawRect(gb_rect)
            p.drawEllipse(QPointF(gb_x - 5.0, shaft_y - 3.0), 6.0, 6.0)
            p.drawEllipse(QPointF(gb_x + 6.0, shaft_y + 4.0), 8.0, 8.0)

            # 6) Судовые насосы и компрессоры (Д8, x=0.59, верхняя платформа МО)
            pump_x = hull_l + hull_w * 0.59
            pump_y = cy - 28.0
            pump_rect = QRectF(pump_x - 18.0, pump_y - 10.0, 36.0, 20.0)
            p.setBrush(QBrush(QColor(36, 110, 175, 65)))
            p.setPen(QPen(HUD_CYAN, 1.2))
            p.drawRect(pump_rect)
            p.drawEllipse(QPointF(pump_x, pump_y), 6.5, 6.5)

            # 7) Валопровод / Упорный подшипник (Д3, x=0.68)
            thrust_x = hull_l + hull_w * 0.68
            thrust_rect = QRectF(thrust_x - 16.0, shaft_y - 15.0, 32.0, 30.0)
            p.setBrush(QBrush(QColor(36, 110, 175, 72)))
            p.setPen(QPen(HUD_CYAN, 1.3))
            p.drawRect(thrust_rect)

            # 8) Дейдвудное устройство (Д4, x=0.80) + Гребной винт
            stern_x = hull_l + hull_w * 0.80
            stern_rect = QRectF(stern_x - 18.0, shaft_y - 12.0, 36.0, 24.0)
            p.setBrush(QBrush(QColor(36, 110, 175, 72)))
            p.setPen(QPen(HUD_CYAN, 1.3))
            p.drawRect(stern_rect)

            p.setBrush(QBrush(QColor(116, 199, 255, 95)))
            p.setPen(QPen(HUD_CYAN, 1.4))
            for ang_deg in (-90, 90):
                rad = math.radians(ang_deg)
                tip_y = shaft_y + math.sin(rad) * 24.0
                blade = QPolygonF([
                    QPointF(prop_x, shaft_y),
                    QPointF(prop_x - 6, shaft_y + math.sin(rad) * 22.0),
                    QPointF(prop_x + 8, tip_y),
                ])
                p.drawPolygon(blade)
            p.drawEllipse(QPointF(prop_x, shaft_y), 5.0, 5.0)

            # 9) Рулевая машина (Д9, x=0.90) + контур пера руля
            steer_x = hull_l + hull_w * 0.90
            steer_y = cy - 18.0
            steer_rect = QRectF(steer_x - 16.0, steer_y - 9.0, 32.0, 18.0)
            p.setBrush(QBrush(QColor(36, 110, 175, 68)))
            p.setPen(QPen(HUD_CYAN, 1.2))
            p.drawRect(steer_rect)
            p.setPen(QPen(QColor(116, 199, 255, 160), 1.4))
            p.drawLine(QPointF(steer_x, steer_y + 9.0), QPointF(steer_x, keel_y - 14.0))
            rudder = QPolygonF([
                QPointF(steer_x - 5.0, keel_y - 14.0),
                QPointF(steer_x + 7.0, keel_y - 14.0),
                QPointF(steer_x + 5.0, keel_y + 10.0),
                QPointF(steer_x - 5.0, keel_y + 6.0),
            ])
            p.setBrush(QBrush(QColor(36, 110, 175, 55)))
            p.drawPolygon(rudder)

            node_anchors = {
                "sensor_7": QPointF(thr_x, thr_y),
                "sensor_5": QPointF(dg_x, dg_y),
                "sensor_1": QPointF(hull_l + hull_w * 0.28, cy + 24.0),
                "sensor_2": QPointF(hull_l + hull_w * 0.40, cy + 24.0),
                "sensor_6": QPointF(gb_x, shaft_y),
                "sensor_8": QPointF(pump_x, pump_y),
                "sensor_3": QPointF(thrust_x, shaft_y),
                "sensor_4": QPointF(stern_x, shaft_y),
                "sensor_9": QPointF(steer_x, steer_y),
            }

        self._ring_centers = dict(node_anchors)

        margin_x = 14.0
        gap_x = 6.0
        n_cards = len(display_order)
        card_w = (w - 2.0 * margin_x - (n_cards - 1) * gap_x) / float(n_cards)
        card_h = 70.0
        card_y = h - card_h - 8.0

        card_mids: List[QPointF] = []
        for idx in range(n_cards):
            cx_card = margin_x + idx * (card_w + gap_x) + card_w * 0.5
            card_mids.append(QPointF(cx_card, card_y))

        left_indices = [
            i for i, k in enumerate(display_order)
            if card_mids[i].x() <= node_anchors[k].x()
        ]
        right_indices = [
            i for i, k in enumerate(display_order)
            if card_mids[i].x() > node_anchors[k].x()
        ]
        lane_map: Dict[int, int] = {}
        for rank, i in enumerate(left_indices):
            lane_map[i] = rank
        for rank, i in enumerate(reversed(right_indices)):
            lane_map[i] = rank
        max_lanes = max(len(left_indices), len(right_indices), 1)
        lane_step = min(4.8, 25.0 / max(max_lanes - 1, 1)) if max_lanes > 1 else 0.0
        base_elbow_y = card_y - 34.0

        badge_font = QFont("Consolas", 8, QFont.Bold)
        card_num_font = QFont("Consolas", 10, QFont.Bold)
        card_name_font = QFont("Segoe UI", 9, QFont.Bold)
        card_zone_font = QFont("Consolas", 9, QFont.Bold)
        card_metric_font = QFont("Segoe UI", 9)
        card_rul_font = QFont("Segoe UI", 8, QFont.Bold)
        fm_name = QFontMetrics(card_name_font)

        for idx, key in enumerate(display_order):
            card_x = margin_x + idx * (card_w + gap_x)
            rect = QRectF(card_x, card_y, card_w, card_h)
            self._node_rects[key] = rect

            st = self.sensor_states.get(key, {})
            zone = st.get("zone", "A")
            color = ZONE_COLORS.get(zone, HUD_MINT)
            is_sel = (key == self.selected_sensor)
            is_hov = (key == self.hover_sensor)
            anchor = node_anchors[key]
            ch_num = SENSOR_KEYS.index(key) + 1

            # Выносная линия с индивидуальным непересекающимся уровнем elbow_y
            card_top_mid = card_mids[idx]
            elbow_y = base_elbow_y + lane_map[idx] * lane_step
            p1 = QPointF(anchor.x(), elbow_y)
            p2 = QPointF(card_top_mid.x(), elbow_y)
            self._leader_segments[key] = [(anchor, p1), (p1, p2), (p2, card_top_mid)]

            p.setPen(QPen(color if (is_sel or zone in ("C", "D")) else QColor(116, 199, 255, 130), 1.6 if is_sel else 1.1))
            p.drawLine(anchor, p1)
            p.drawLine(p1, p2)
            p.drawLine(p2, card_top_mid)

            # Целевое кольцо узла
            r_outer = 12.5 if is_sel else 10.0
            ring_fill = QColor(color.red(), color.green(), color.blue(), 88 if (is_sel or zone in ("C", "D")) else 42)
            p.setBrush(QBrush(ring_fill))
            p.setPen(QPen(color, 1.8 if is_sel else 1.2))
            p.drawEllipse(anchor, r_outer, r_outer)
            p.setBrush(QBrush(color))
            p.drawEllipse(anchor, 3.0, 3.0)

            if is_sel or is_hov:
                p.setBrush(Qt.NoBrush)
                p.setPen(QPen(QColor(color.red(), color.green(), color.blue(), 145), 1.0, Qt.DashLine))
                p.drawEllipse(anchor, r_outer + 4.0, r_outer + 4.0)

            # Компактный HUD-бейдж узла (Д1..Д9) вне зоны колец, выносных линий и подписей
            if is_azipod:
                badge_rect = QRectF(anchor.x() - 13.0, anchor.y() - 32.0, 26.0, 14.0)
            elif key in ("sensor_5", "sensor_8", "sensor_9", "sensor_6", "sensor_3", "sensor_4", "sensor_7"):
                badge_rect = QRectF(anchor.x() - 12.0, anchor.y() - 31.0, 24.0, 14.0)
            elif key == "sensor_1":
                badge_rect = QRectF(anchor.x() - 40.0, anchor.y() - 7.0, 24.0, 14.0)
            else:  # sensor_2
                badge_rect = QRectF(anchor.x() + 16.0, anchor.y() - 7.0, 24.0, 14.0)

            p.setBrush(QBrush(QColor(8, 15, 22, 225)))
            p.setPen(QPen(color if is_sel else QColor(116, 199, 255, 145), 1.0))
            p.drawRect(badge_rect)
            p.setFont(badge_font)
            p.setPen(color if is_sel else HUD_TEXT)
            p.drawText(badge_rect, Qt.AlignCenter, f"Д{ch_num}")
            self._hull_label_rects.append(badge_rect)

            # Карточка канала HUD в нижней ленте
            bg_card = QColor(18, 30, 44, 240) if is_sel else QColor(10, 16, 24, 226)
            p.setBrush(QBrush(bg_card))
            border_col = color if (is_sel or is_hov or zone in ("C", "D")) else QColor("#24374b")
            p.setPen(QPen(border_col, 1.7 if is_sel else 1.1))
            p.drawRect(rect)

            if is_sel:
                self._draw_corner_brackets(p, rect.adjusted(-2, -2, 2, 2), color, size=6.0, width=1.6)

            # Номер канала (Д1..Д9) + понятное имя + зона [A..D]
            p.setPen(color)
            p.setFont(card_num_font)
            p.drawText(QRectF(rect.left() + 6, rect.top() + 4, 22, 20), Qt.AlignLeft | Qt.AlignVCenter, f"Д{ch_num}")

            raw_short = card_short_map.get(key, st.get("label", key))
            # Убираем дублирующий префикс "Д1 " чтобы осталось больше места для названия
            short_name = raw_short.split(" ", 1)[1] if raw_short.startswith(f"Д{ch_num} ") else raw_short
            avail_name_w = int(max(20.0, card_w - 60.0))
            elided_name = fm_name.elidedText(short_name, Qt.ElideRight, avail_name_w)
            p.setPen(HUD_TEXT)
            p.setFont(card_name_font)
            p.drawText(QRectF(rect.left() + 28, rect.top() + 4, avail_name_w, 20), Qt.AlignLeft | Qt.AlignVCenter, elided_name)

            p.setPen(color)
            p.setFont(card_zone_font)
            p.drawText(QRectF(rect.right() - 32, rect.top() + 4, 26, 20), Qt.AlignRight | Qt.AlignVCenter, f"[{zone}]")

            # Понятные числовые параметры по-русски
            vel = st.get("vel", 0.0)
            health = st.get("health", 100.0)
            rul = st.get("rul", None)
            rul_txt = f"Ресурс ~{rul:.0f} ч" if (rul is not None and rul > 0) else ("СТОП! Авария" if rul == 0 else "Ресурс >500 ч")

            p.setPen(QColor("#d4e2f0"))
            p.setFont(card_metric_font)
            p.drawText(
                QRectF(rect.left() + 6, rect.top() + 26, card_w - 12, 19),
                Qt.AlignLeft | Qt.AlignVCenter,
                f"{vel:.2f} мм/с  |  {health:.0f}%",
            )
            p.setPen(HUD_RED if rul == 0 else (HUD_AMBER if (rul is not None and rul < 150) else QColor("#9cb2c9")))
            p.setFont(card_rul_font)
            p.drawText(
                QRectF(rect.left() + 6, rect.top() + 46, card_w - 12, 18),
                Qt.AlignLeft | Qt.AlignVCenter,
                rul_txt,
            )
