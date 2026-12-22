"""Конфигурация судового вибродиагностического комплекса СЭУ и ABB Azipod (9 каналов)."""

from dataclasses import dataclass, field, asdict
from typing import Dict, List, Tuple
import json
import os


APP_TITLE = "СЭУ-ВиброПрогноз — Вибродиагностика СЭУ и Азиподов (9 каналов)"
APP_VERSION = "2.1.0"

VESSEL_MODE_CLASSIC = "classic_seu"
VESSEL_MODE_AZIPOD = "azipod_twin"
VESSEL_MODES: Dict[str, str] = {
    VESSEL_MODE_CLASSIC: "Классическая СЭУ (ГД + Валопровод, 9 систем)",
    VESSEL_MODE_AZIPOD: "Азиподы PORT / STBD (NB 512, FAG ProCheck)",
}

SENSOR_KEYS: List[str] = [
    "sensor_1",  # Д1: ГД Нос
    "sensor_2",  # Д2: ГД Корма
    "sensor_3",  # Д3: Валопровод
    "sensor_4",  # Д4: Дейдвуд/Винт
    "sensor_5",  # Д5: Дизель-генераторы
    "sensor_6",  # Д6: Главный редуктор
    "sensor_7",  # Д7: Подруливающее устройство
    "sensor_8",  # Д8: Судовые насосы и компрессоры
    "sensor_9",  # Д9: Рулевая машина
]

DEFAULT_SENSOR_NAMES: Dict[str, str] = {
    "sensor_1": "ГД — Носовая опора",
    "sensor_2": "ГД — Кормовая опора / Маховик",
    "sensor_3": "Валопровод — Упорный подшипник",
    "sensor_4": "Дейдвуд — Вал гребного винта",
    "sensor_5": "Дизель-генераторы (ДГ) — Опора генератора",
    "sensor_6": "Главный редуктор — Зубчатая передача",
    "sensor_7": "Подруливающее устройство — Приводной узел",
    "sensor_8": "Судовые насосы/компрессоры — Насосный агрегат",
    "sensor_9": "Рулевая машина — Гидропривод / Баллер",
}

DEFAULT_SENSOR_SHORT: Dict[str, str] = {
    "sensor_1": "Д1: ГД Нос",
    "sensor_2": "Д2: ГД Корма",
    "sensor_3": "Д3: Валопровод",
    "sensor_4": "Д4: Дейдвуд/Винт",
    "sensor_5": "Д5: Дизель-ген.",
    "sensor_6": "Д6: Гл. редуктор",
    "sensor_7": "Д7: Подрул. устр.",
    "sensor_8": "Д8: Насосы/Компр.",
    "sensor_9": "Д9: Рулевая маш.",
}

SCHEMATIC_CARD_SHORT: Dict[str, str] = {
    "sensor_1": "Д1 ГД Нос",
    "sensor_2": "Д2 ГД Корма",
    "sensor_3": "Д3 Валопров.",
    "sensor_4": "Д4 Дейдвуд",
    "sensor_5": "Д5 Диз.-ген.",
    "sensor_6": "Д6 Редуктор",
    "sensor_7": "Д7 Подрул.",
    "sensor_8": "Д8 Насосы",
    "sensor_9": "Д9 Рул. маш.",
}

# Порядок отображения на голографическом разрезе от носа к корме (исключает пересечение выносных линий)
SCHEMATIC_DISPLAY_ORDER: List[str] = [
    "sensor_7",
    "sensor_5",
    "sensor_1",
    "sensor_2",
    "sensor_6",
    "sensor_8",
    "sensor_3",
    "sensor_4",
    "sensor_9",
]


@dataclass(frozen=True)
class SystemProfile:
    """Профиль кинематики, подшипников и норм ISO/ГОСТ/РМРС судового механизма."""
    sensor_key: str
    system_type: str
    nominal_rpm: float
    uses_main_rpm: bool
    bearing_factors: Dict[str, float]
    iso_a_max: float
    iso_b_max: float
    iso_c_max: float
    iso_standard_ref: str
    characteristic_label: str
    default_voyage_fault: str


SYSTEM_PROFILES: Dict[str, SystemProfile] = {
    "sensor_1": SystemProfile(
        sensor_key="sensor_1",
        system_type="main_engine",
        nominal_rpm=750.0,
        uses_main_rpm=True,
        bearing_factors={"BPFO": 8.98, "BPFI": 11.02, "BSF": 3.42, "FTF": 0.449},
        iso_a_max=1.8,
        iso_b_max=4.5,
        iso_c_max=11.2,
        iso_standard_ref="ISO 20816-6 / РМРС (ГД)",
        characteristic_label="FIRING",
        default_voyage_fault="bearing",
    ),
    "sensor_2": SystemProfile(
        sensor_key="sensor_2",
        system_type="main_engine",
        nominal_rpm=750.0,
        uses_main_rpm=True,
        bearing_factors={"BPFO": 8.98, "BPFI": 11.02, "BSF": 3.42, "FTF": 0.449},
        iso_a_max=1.8,
        iso_b_max=4.5,
        iso_c_max=11.2,
        iso_standard_ref="ISO 20816-6 / РМРС (ГД)",
        characteristic_label="FIRING",
        default_voyage_fault="misalignment",
    ),
    "sensor_3": SystemProfile(
        sensor_key="sensor_3",
        system_type="shaft_line",
        nominal_rpm=750.0,
        uses_main_rpm=True,
        bearing_factors={"BPFO": 14.62, "BPFI": 17.41, "BSF": 5.71, "FTF": 0.457},
        iso_a_max=1.8,
        iso_b_max=4.5,
        iso_c_max=11.2,
        iso_standard_ref="ISO 20816-3 / РМРС (Валопровод)",
        characteristic_label="BFF",
        default_voyage_fault="bearing",
    ),
    "sensor_4": SystemProfile(
        sensor_key="sensor_4",
        system_type="propeller",
        nominal_rpm=750.0,
        uses_main_rpm=True,
        bearing_factors={"BPFO": 10.40, "BPFI": 13.60, "BSF": 4.20, "FTF": 0.435},
        iso_a_max=1.8,
        iso_b_max=4.5,
        iso_c_max=11.2,
        iso_standard_ref="ISO 20816-3 / РМРС (Дейдвуд)",
        characteristic_label="BFF",
        default_voyage_fault="cavitation",
    ),
    "sensor_5": SystemProfile(
        sensor_key="sensor_5",
        system_type="diesel_gen",
        nominal_rpm=1500.0,
        uses_main_rpm=False,
        bearing_factors={"BPFO": 7.64, "BPFI": 10.36, "BSF": 2.95, "FTF": 0.424},
        iso_a_max=2.3,
        iso_b_max=4.5,
        iso_c_max=11.2,
        iso_standard_ref="ГОСТ ИСО 10816-6 / РМРС (ДГ на аморт.)",
        characteristic_label="FIRING",
        default_voyage_fault="cylinder_misfire",
    ),
    "sensor_6": SystemProfile(
        sensor_key="sensor_6",
        system_type="gearbox",
        nominal_rpm=750.0,
        uses_main_rpm=True,
        bearing_factors={"BPFO": 11.20, "BPFI": 13.80, "BSF": 4.45, "FTF": 0.448},
        iso_a_max=1.8,
        iso_b_max=4.5,
        iso_c_max=11.2,
        iso_standard_ref="ISO 20816-3 / РМРС (Главный редуктор)",
        characteristic_label="GMF",
        default_voyage_fault="gear_wear",
    ),
    "sensor_7": SystemProfile(
        sensor_key="sensor_7",
        system_type="thruster",
        nominal_rpm=900.0,
        uses_main_rpm=False,
        bearing_factors={"BPFO": 9.85, "BPFI": 12.15, "BSF": 3.85, "FTF": 0.446},
        iso_a_max=1.8,
        iso_b_max=4.5,
        iso_c_max=11.2,
        iso_standard_ref="ISO 20816-3 / РМРС (Подрул. устр.)",
        characteristic_label="BFF",
        default_voyage_fault="cavitation",
    ),
    "sensor_8": SystemProfile(
        sensor_key="sensor_8",
        system_type="pumps_compressors",
        nominal_rpm=1480.0,
        uses_main_rpm=False,
        bearing_factors={"BPFO": 6.82, "BPFI": 9.18, "BSF": 2.68, "FTF": 0.415},
        iso_a_max=1.4,
        iso_b_max=2.8,
        iso_c_max=7.1,
        iso_standard_ref="ГОСТ ИСО 10816-3 / ISO 20816-7 (Насосы)",
        characteristic_label="VPF",
        default_voyage_fault="hydraulic_pulsation",
    ),
    "sensor_9": SystemProfile(
        sensor_key="sensor_9",
        system_type="steering_gear",
        nominal_rpm=1450.0,
        uses_main_rpm=False,
        bearing_factors={"BPFO": 6.45, "BPFI": 8.55, "BSF": 2.52, "FTF": 0.410},
        iso_a_max=1.4,
        iso_b_max=3.5,
        iso_c_max=7.1,
        iso_standard_ref="ISO 20816-3 / РМРС (Рулевая машина)",
        characteristic_label="PPF",
        default_voyage_fault="hydraulic_pulsation",
    ),
}

# Коэффициенты подшипников (по умолчанию из судовой практики; сохранены старые 4 ключа + добавлены 5 систем)
DEFAULT_BEARING_FACTORS: Dict[str, Dict[str, float]] = {
    "ГД Нос (Рамовый / опорный)": dict(SYSTEM_PROFILES["sensor_1"].bearing_factors),
    "ГД Корма (Маховик / опора)": dict(SYSTEM_PROFILES["sensor_2"].bearing_factors),
    "Валопровод (Упорный подшипник)": dict(SYSTEM_PROFILES["sensor_3"].bearing_factors),
    "Дейдвуд / Гребной винт": dict(SYSTEM_PROFILES["sensor_4"].bearing_factors),
    "Дизель-генератор (Опора генератора)": dict(SYSTEM_PROFILES["sensor_5"].bearing_factors),
    "Главный редуктор (Вал-шестерня)": dict(SYSTEM_PROFILES["sensor_6"].bearing_factors),
    "Подруливающее устройство (Угловой редуктор)": dict(SYSTEM_PROFILES["sensor_7"].bearing_factors),
    "Судовые насосы / компрессоры": dict(SYSTEM_PROFILES["sensor_8"].bearing_factors),
    "Рулевая машина (Гидропривод)": dict(SYSTEM_PROFILES["sensor_9"].bearing_factors),
}

FAULT_MODES: Dict[str, str] = {
    "normal": "Норма (исправная работа)",
    "imbalance": "Дисбаланс вала / ротора / винта (1X)",
    "misalignment": "Расцентровка / перекос валов (2X)",
    "bearing": "Дефект подшипника (ударная огибающая)",
    "cavitation": "Кавитация / аэрация (ВЧ-шум)",
    "looseness": "Ослабление фундамента / люфт опоры",
    "cylinder_misfire": "Несимметрия циклов / пропуск вспышки (0.5X + FIRING)",
    "gear_wear": "Износ / питтинг зубьев передачи (GMF)",
    "gear_tooth_crack": "Скол / трещина зуба шестерни (ударная модуляция GMF)",
    "hydraulic_pulsation": "Пульсация лопаток / плунжеров (VPF / PPF)",
    "electromagnetic_2f": "Электромагнитная вибрация статора (2f = 100 Гц)",
}

SYSTEM_FAULT_MODES: Dict[str, List[str]] = {
    "sensor_1": ["normal", "imbalance", "misalignment", "bearing", "looseness", "cylinder_misfire"],
    "sensor_2": ["normal", "imbalance", "misalignment", "bearing", "looseness", "cylinder_misfire"],
    "sensor_3": ["normal", "imbalance", "misalignment", "bearing", "looseness"],
    "sensor_4": ["normal", "imbalance", "bearing", "cavitation", "looseness"],
    "sensor_5": ["normal", "imbalance", "misalignment", "bearing", "looseness", "cylinder_misfire"],
    "sensor_6": ["normal", "gear_wear", "gear_tooth_crack", "bearing", "misalignment", "looseness"],
    "sensor_7": ["normal", "cavitation", "imbalance", "bearing", "gear_wear", "looseness"],
    "sensor_8": ["normal", "hydraulic_pulsation", "cavitation", "bearing", "imbalance", "misalignment", "looseness"],
    "sensor_9": ["normal", "hydraulic_pulsation", "looseness", "bearing", "cavitation", "imbalance", "misalignment"],
}

# === КОНФИГУРАЦИЯ РЕЖИМА «АЗИПОДЫ PORT / STBD (NB 512, IMO 9753727, FAG PROCHECK)» ===
AZIPOD_SENSOR_NAMES: Dict[str, str] = {
    "sensor_1": "Azipod PORT 70-Q1 — Подшипник NDE (радиальный, верт.)",
    "sensor_2": "Azipod PORT 70-Q2 — Подшипник DE винта (радиальный, верт.)",
    "sensor_3": "Azipod PORT 70-Q3 — Корпус подшипника NDE (осевой)",
    "sensor_4": "Azipod PORT 70-Q4 — Подшипник DE винта №2 (радиальный, верт.)",
    "sensor_5": "Azipod STBD 70-Q1 — Подшипник NDE (радиальный, верт.)",
    "sensor_6": "Azipod STBD 70-Q2 — Подшипник DE винта (радиальный, верт.)",
    "sensor_7": "Azipod STBD 70-Q3 — Корпус подшипника NDE (осевой)",
    "sensor_8": "Azipod STBD 70-Q4 — Подшипник DE винта №2 (радиальный, верт.)",
    "sensor_9": "ГЭС / Главный дизель-генератор — Питание ВРК",
}

AZIPOD_SENSOR_SHORT: Dict[str, str] = {
    "sensor_1": "Д1: PORT 70-Q1 (NDE)",
    "sensor_2": "Д2: PORT 70-Q2 (DE)",
    "sensor_3": "Д3: PORT 70-Q3 (Осев.)",
    "sensor_4": "Д4: PORT 70-Q4 (DE2)",
    "sensor_5": "Д5: STBD 70-Q1 (NDE)",
    "sensor_6": "Д6: STBD 70-Q2 (DE)",
    "sensor_7": "Д7: STBD 70-Q3 (Осев.)",
    "sensor_8": "Д8: STBD 70-Q4 (DE2)",
    "sensor_9": "Д9: ГЭС / ДГ ВРК",
}

AZIPOD_CARD_SHORT: Dict[str, str] = {
    "sensor_1": "Д1 PORT NDE",
    "sensor_2": "Д2 PORT DE1",
    "sensor_3": "Д3 PORT Ось",
    "sensor_4": "Д4 PORT DE2",
    "sensor_5": "Д5 STBD NDE",
    "sensor_6": "Д6 STBD DE1",
    "sensor_7": "Д7 STBD Ось",
    "sensor_8": "Д8 STBD DE2",
    "sensor_9": "Д9 ГЭС/ДГ",
}

AZIPOD_CHANNEL_TILE_LABELS: Dict[str, str] = {
    "sensor_1": "Д1 PORT\n70-Q1 NDE",
    "sensor_2": "Д2 PORT\n70-Q2 DE",
    "sensor_3": "Д3 PORT\n70-Q3 Ось",
    "sensor_4": "Д4 PORT\n70-Q4 DE2",
    "sensor_5": "Д5 STBD\n70-Q1 NDE",
    "sensor_6": "Д6 STBD\n70-Q2 DE",
    "sensor_7": "Д7 STBD\n70-Q3 Ось",
    "sensor_8": "Д8 STBD\n70-Q4 DE2",
    "sensor_9": "Д9 ГЭС\nДИЗ.-ГЕН.",
}

# Слева направо для двойной ВРК-схемы без пересечения выносных линий
AZIPOD_SCHEMATIC_DISPLAY_ORDER: List[str] = [
    "sensor_4",
    "sensor_2",
    "sensor_1",
    "sensor_3",
    "sensor_9",
    "sensor_7",
    "sensor_5",
    "sensor_6",
    "sensor_8",
]

_AZIPOD_NDE_FACTORS: Dict[str, float] = {"BPFO": 14.62, "BPFI": 17.41, "BSF": 5.71, "FTF": 0.457}
_AZIPOD_DE_FACTORS: Dict[str, float] = {"BPFO": 10.40, "BPFI": 13.60, "BSF": 4.20, "FTF": 0.435}

AZIPOD_SYSTEM_PROFILES: Dict[str, SystemProfile] = {
    "sensor_1": SystemProfile(
        sensor_key="sensor_1",
        system_type="azipod_port_nde",
        nominal_rpm=190.0,
        uses_main_rpm=True,
        bearing_factors=dict(_AZIPOD_NDE_FACTORS),
        iso_a_max=1.8,
        iso_b_max=4.95,
        iso_c_max=7.1,
        iso_standard_ref="DIN ISO 10816-3 / FAG ProCheck PORT",
        characteristic_label="BFF",
        default_voyage_fault="bearing",
    ),
    "sensor_2": SystemProfile(
        sensor_key="sensor_2",
        system_type="azipod_port_de",
        nominal_rpm=190.0,
        uses_main_rpm=True,
        bearing_factors=dict(_AZIPOD_DE_FACTORS),
        iso_a_max=1.8,
        iso_b_max=4.95,
        iso_c_max=7.1,
        iso_standard_ref="DIN ISO 10816-3 / FAG ProCheck PORT",
        characteristic_label="BFF",
        default_voyage_fault="bearing",
    ),
    "sensor_3": SystemProfile(
        sensor_key="sensor_3",
        system_type="azipod_port_axial",
        nominal_rpm=190.0,
        uses_main_rpm=True,
        bearing_factors=dict(_AZIPOD_NDE_FACTORS),
        iso_a_max=1.8,
        iso_b_max=4.95,
        iso_c_max=7.1,
        iso_standard_ref="DIN ISO 10816-3 / FAG ProCheck PORT",
        characteristic_label="BFF",
        default_voyage_fault="misalignment",
    ),
    "sensor_4": SystemProfile(
        sensor_key="sensor_4",
        system_type="azipod_port_de",
        nominal_rpm=190.0,
        uses_main_rpm=True,
        bearing_factors=dict(_AZIPOD_DE_FACTORS),
        iso_a_max=1.8,
        iso_b_max=4.95,
        iso_c_max=7.1,
        iso_standard_ref="DIN ISO 10816-3 / FAG ProCheck PORT",
        characteristic_label="BFF",
        default_voyage_fault="cavitation",
    ),
    "sensor_5": SystemProfile(
        sensor_key="sensor_5",
        system_type="azipod_stbd_nde",
        nominal_rpm=190.0,
        uses_main_rpm=False,
        bearing_factors=dict(_AZIPOD_NDE_FACTORS),
        iso_a_max=1.8,
        iso_b_max=4.95,
        iso_c_max=7.1,
        iso_standard_ref="DIN ISO 10816-3 / FAG ProCheck STBD",
        characteristic_label="BFF",
        default_voyage_fault="bearing",
    ),
    "sensor_6": SystemProfile(
        sensor_key="sensor_6",
        system_type="azipod_stbd_de",
        nominal_rpm=190.0,
        uses_main_rpm=False,
        bearing_factors=dict(_AZIPOD_DE_FACTORS),
        iso_a_max=1.8,
        iso_b_max=4.95,
        iso_c_max=7.1,
        iso_standard_ref="DIN ISO 10816-3 / FAG ProCheck STBD",
        characteristic_label="BFF",
        default_voyage_fault="bearing",
    ),
    "sensor_7": SystemProfile(
        sensor_key="sensor_7",
        system_type="azipod_stbd_axial",
        nominal_rpm=190.0,
        uses_main_rpm=False,
        bearing_factors=dict(_AZIPOD_NDE_FACTORS),
        iso_a_max=1.8,
        iso_b_max=4.95,
        iso_c_max=7.1,
        iso_standard_ref="DIN ISO 10816-3 / FAG ProCheck STBD",
        characteristic_label="BFF",
        default_voyage_fault="misalignment",
    ),
    "sensor_8": SystemProfile(
        sensor_key="sensor_8",
        system_type="azipod_stbd_de",
        nominal_rpm=190.0,
        uses_main_rpm=False,
        bearing_factors=dict(_AZIPOD_DE_FACTORS),
        iso_a_max=1.8,
        iso_b_max=4.95,
        iso_c_max=7.1,
        iso_standard_ref="DIN ISO 10816-3 / FAG ProCheck STBD",
        characteristic_label="BFF",
        default_voyage_fault="cavitation",
    ),
    "sensor_9": SystemProfile(
        sensor_key="sensor_9",
        system_type="diesel_gen",
        nominal_rpm=750.0,
        uses_main_rpm=False,
        bearing_factors={"BPFO": 7.64, "BPFI": 10.36, "BSF": 2.95, "FTF": 0.424},
        iso_a_max=2.3,
        iso_b_max=4.5,
        iso_c_max=11.2,
        iso_standard_ref="ГОСТ ИСО 10816-6 / РМРС (ГЭС ВРК)",
        characteristic_label="FIRING",
        default_voyage_fault="cylinder_misfire",
    ),
}

AZIPOD_SYSTEM_FAULT_MODES: Dict[str, List[str]] = {
    "sensor_1": ["normal", "bearing", "imbalance", "misalignment", "looseness", "electromagnetic_2f"],
    "sensor_2": ["normal", "bearing", "cavitation", "imbalance", "misalignment", "looseness"],
    "sensor_3": ["normal", "misalignment", "bearing", "cavitation", "looseness", "imbalance"],
    "sensor_4": ["normal", "cavitation", "bearing", "imbalance", "looseness"],
    "sensor_5": ["normal", "bearing", "imbalance", "misalignment", "looseness", "electromagnetic_2f"],
    "sensor_6": ["normal", "bearing", "cavitation", "imbalance", "misalignment", "looseness"],
    "sensor_7": ["normal", "misalignment", "bearing", "cavitation", "looseness", "imbalance"],
    "sensor_8": ["normal", "cavitation", "bearing", "imbalance", "looseness"],
    "sensor_9": ["normal", "imbalance", "misalignment", "bearing", "looseness", "cylinder_misfire"],
}

# Базовые пороги виброскорости СКЗ (мм/с, ориентир ISO 20816 / ГОСТ ИСО 10816 / РМРС)
ISO_ZONES = {
    "A_MAX": 1.8,   # Отличное состояние
    "B_MAX": 4.5,   # Допустимо для длительной работы
    "C_MAX": 11.2,  # Предупреждение (требуется контроль / ТО)
    # Выше C_MAX — Зона D (Аварийный уровень)
}

G_TO_MS2 = 9.80665


@dataclass
class HardwareConfig:
    """Параметры АЦП ADS1256 (Raspberry Pi), калибровки датчиков и кинематики СЭУ."""
    sample_rate_hz: float = 2000.0
    adc_vref: float = 2.5
    adc_gain: int = 1
    sensor_sensitivity_mv_per_g: float = 100.0
    zero_offset_v: float = 1.25
    propeller_blades: int = 4
    engine_cylinders: int = 6
    engine_strokes: int = 4
    zone_a_max_mms: float = ISO_ZONES["A_MAX"]
    zone_b_max_mms: float = ISO_ZONES["B_MAX"]
    zone_c_max_mms: float = ISO_ZONES["C_MAX"]
    # Кинематические параметры систем для расчёта характерных частот вибрации
    dg_rpm: float = 1500.0
    dg_cylinders: int = 6
    dg_strokes: int = 4
    gearbox_ratio: float = 3.0
    gearbox_pinion_teeth: int = 24
    thruster_rpm: float = 900.0
    thruster_blades: int = 4
    thruster_bevel_teeth: int = 19
    pump_rpm: float = 1480.0
    pump_vanes: int = 6
    steering_rpm: float = 1450.0
    steering_pistons: int = 7
    vessel_mode: str = VESSEL_MODE_CLASSIC
    azipod_stbd_rpm: float = 190.0
    use_system_iso_zones: bool = True
    sensor_names: Dict[str, str] = field(default_factory=lambda: dict(DEFAULT_SENSOR_NAMES))

    def is_azipod_mode(self) -> bool:
        return self.vessel_mode == VESSEL_MODE_AZIPOD

    def get_default_sensor_names(self) -> Dict[str, str]:
        return AZIPOD_SENSOR_NAMES if self.is_azipod_mode() else DEFAULT_SENSOR_NAMES

    def get_sensor_short(self) -> Dict[str, str]:
        return AZIPOD_SENSOR_SHORT if self.is_azipod_mode() else DEFAULT_SENSOR_SHORT

    def get_schematic_card_short(self) -> Dict[str, str]:
        return AZIPOD_CARD_SHORT if self.is_azipod_mode() else SCHEMATIC_CARD_SHORT

    def get_schematic_display_order(self) -> List[str]:
        return AZIPOD_SCHEMATIC_DISPLAY_ORDER if self.is_azipod_mode() else SCHEMATIC_DISPLAY_ORDER

    def get_profile(self, sensor_key: str) -> SystemProfile:
        profiles = AZIPOD_SYSTEM_PROFILES if self.is_azipod_mode() else SYSTEM_PROFILES
        return profiles.get(sensor_key, profiles["sensor_1"])

    def get_allowed_fault_modes(self, sensor_key: str) -> List[str]:
        table = AZIPOD_SYSTEM_FAULT_MODES if self.is_azipod_mode() else SYSTEM_FAULT_MODES
        return list(table.get(sensor_key, list(FAULT_MODES.keys())))

    def get_bearing_factors(self, sensor_key: str) -> Dict[str, float]:
        profiles = AZIPOD_SYSTEM_PROFILES if self.is_azipod_mode() else SYSTEM_PROFILES
        if sensor_key in profiles:
            return dict(profiles[sensor_key].bearing_factors)
        return dict(DEFAULT_BEARING_FACTORS["ГД Нос (Рамовый / опорный)"])

    def get_iso_thresholds(self, sensor_key: str) -> Tuple[float, float, float]:
        """Возвращает пороги (A_MAX, B_MAX, C_MAX) мм/с с учётом класса машины и режима судна."""
        if not self.use_system_iso_zones:
            a = float(self.zone_a_max_mms)
            b = max(float(self.zone_b_max_mms), round(a + 0.1, 2))
            c = max(float(self.zone_c_max_mms), round(b + 0.1, 2))
            return a, b, c

        profiles = AZIPOD_SYSTEM_PROFILES if self.is_azipod_mode() else SYSTEM_PROFILES
        p = profiles.get(sensor_key)
        base_a = p.iso_a_max if p is not None else 1.8
        base_b = p.iso_b_max if p is not None else (4.95 if self.is_azipod_mode() else 4.5)
        base_c = p.iso_c_max if p is not None else (7.1 if self.is_azipod_mode() else 11.2)

        ref_b = 4.95 if self.is_azipod_mode() else 4.5
        ref_c = 7.1 if self.is_azipod_mode() else 11.2

        sa = float(self.zone_a_max_mms) / 1.8
        sb = float(self.zone_b_max_mms) / ref_b
        sc = float(self.zone_c_max_mms) / ref_c

        a = round(base_a * sa, 2)
        b = max(round(base_b * sb, 2), round(a + 0.1, 2))
        c = max(round(base_c * sc, 2), round(b + 0.1, 2))
        return a, b, c

    def get_channel_rpm(self, sensor_key: str, main_rpm: float) -> float:
        """Возвращает частоту вращения (об/мин) для указанного канала СЭУ/ВРК."""
        if self.is_azipod_mode():
            if sensor_key in ("sensor_1", "sensor_2", "sensor_3", "sensor_4"):
                return float(main_rpm)
            if sensor_key in ("sensor_5", "sensor_6", "sensor_7", "sensor_8"):
                return float(self.azipod_stbd_rpm)
            if sensor_key == "sensor_9":
                return float(self.dg_rpm)
            return float(main_rpm)

        if sensor_key == "sensor_5":
            return float(self.dg_rpm)
        if sensor_key == "sensor_7":
            return float(self.thruster_rpm)
        if sensor_key == "sensor_8":
            return float(self.pump_rpm)
        if sensor_key == "sensor_9":
            return float(self.steering_rpm)
        return float(main_rpm)

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str) -> "HardwareConfig":
        if not os.path.exists(path):
            return cls()
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            cfg = cls()
            for k, v in data.items():
                if k == "sensor_names":
                    base_names = AZIPOD_SENSOR_NAMES if data.get("vessel_mode") == VESSEL_MODE_AZIPOD else DEFAULT_SENSOR_NAMES
                    merged = dict(base_names)
                    if isinstance(v, dict):
                        for sk, sv in v.items():
                            merged[str(sk)] = str(sv)
                    cfg.sensor_names = merged
                elif hasattr(cfg, k):
                    setattr(cfg, k, v)
            return cfg
        except Exception:
            return cls()
