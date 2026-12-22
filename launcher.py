"""Быстрый стартовый загрузчик СЭУ-ВиброПрогноз: мгновенный HUD-экран при запуске."""

import sys
from PyQt5.QtCore import Qt, QRectF
from PyQt5.QtGui import QColor, QFont, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import QApplication, QSplashScreen


def _build_hud_splash_pixmap() -> QPixmap:
    w, h = 540, 250
    pm = QPixmap(w, h)
    pm.fill(QColor("#060a0f"))
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)

    # Тонкая сетка
    p.setPen(QPen(QColor(28, 46, 64, 90), 1.0))
    for x in range(0, w, 30):
        p.drawLine(x, 0, x, h)
    for y in range(0, h, 30):
        p.drawLine(0, y, w, h)

    # Рамка и HUD-уголки
    p.setPen(QPen(QColor("#1e3042"), 1.2))
    p.drawRect(QRectF(2, 2, w - 4, h - 4))
    p.setPen(QPen(QColor("#74c7ff"), 2.0))
    for x1, y1, dx, dy in [(6, 6, 14, 14), (w - 6, 6, -14, 14), (6, h - 6, 14, -14), (w - 6, h - 6, -14, -14)]:
        p.drawLine(x1, y1, x1 + dx, y1)
        p.drawLine(x1, y1, x1, y1 + dy)

    p.setPen(QColor("#74c7ff"))
    p.setFont(QFont("Segoe UI", 18, QFont.Bold))
    p.drawText(QRectF(28, 44, w - 56, 38), Qt.AlignLeft | Qt.AlignVCenter, "СЭУ-ВиброПрогноз")

    p.setPen(QColor("#e8a24a"))
    p.setFont(QFont("Segoe UI", 11, QFont.Bold))
    p.drawText(QRectF(28, 86, w - 56, 26), Qt.AlignLeft | Qt.AlignVCenter, "Система вибродиагностики (9 каналов СЭУ)")

    p.setPen(QColor("#9cb2c9"))
    p.setFont(QFont("Segoe UI", 10))
    p.drawText(
        QRectF(28, 126, w - 56, 48),
        Qt.AlignLeft | Qt.AlignTop | Qt.TextWordWrap,
        "Инициализация модулей БПФ-спектра, огибающей Гильберта, норм ISO 20816 / РМРС и прогноза ресурса...",
    )

    p.setPen(QColor("#49d4a6"))
    p.setFont(QFont("Consolas", 10, QFont.Bold))
    p.drawText(QRectF(28, 192, w - 56, 24), Qt.AlignLeft | Qt.AlignVCenter, "● ЗАГРУЗКА ИНТЕРФЕЙСА...")
    p.end()
    return pm


def launch():
    app = QApplication(sys.argv)
    smoke = "--smoke-test" in sys.argv
    splash = None
    if not smoke:
        splash = QSplashScreen(_build_hud_splash_pixmap())
        splash.setWindowFlags(Qt.SplashScreen | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
        splash.show()
        app.processEvents()

    import main as vibro_main
    from config import SENSOR_KEYS

    win = vibro_main.ShipVibroApp()
    if smoke:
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
    if splash is not None:
        splash.finish(win)
    sys.exit(app.exec_())


if __name__ == "__main__":
    launch()
