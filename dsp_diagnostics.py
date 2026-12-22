"""Модуль цифровой обработки вибросигналов (DSP) и экспертной диагностики СЭУ / ABB Azipod (9 каналов)."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.fft import rfft, rfftfreq
from scipy.signal import butter, filtfilt, hilbert
from scipy.stats import kurtosis

from config import (
    DEFAULT_BEARING_FACTORS,
    DEFAULT_SENSOR_NAMES,
    HardwareConfig,
    SYSTEM_PROFILES,
)


@dataclass
class DiagnosticResult:
    sensor_key: str
    sensor_name: str
    fs: float
    rpm: float
    rot_freq_hz: float
    rms_acc_ms2: float
    peak_acc_ms2: float
    crest_factor: float
    kurtosis_val: float
    rms_vel_mms: float
    rms_vel_2_200: float
    rms_vel_hf_200_plus: float
    iso_zone: str               # "A", "B", "C", "D"
    iso_label: str
    amp_1x: float
    amp_2x: float
    amp_3x: float
    amp_bff: float
    amp_bpfo: float
    amp_bpfi: float
    env_bpfo: float
    env_bpfi: float
    hf_energy_ratio: float
    dominant_fault: str
    fault_code: str             # "normal", "imbalance", "misalignment", "bearing", "cavitation", "looseness", ...
    recommendations: List[str] = field(default_factory=list)
    freqs: np.ndarray = field(default_factory=lambda: np.array([]))
    amps_acc: np.ndarray = field(default_factory=lambda: np.array([]))
    amps_vel: np.ndarray = field(default_factory=lambda: np.array([]))
    env_freqs: np.ndarray = field(default_factory=lambda: np.array([]))
    env_amps: np.ndarray = field(default_factory=lambda: np.array([]))
    marker_freqs: Dict[str, float] = field(default_factory=dict)
    # Расширенные поля 9-канальной диагностики систем СЭУ
    system_type: str = "main_engine"
    iso_standard_ref: str = "ISO 20816 / ГОСТ ИСО 10816 / РМРС"
    iso_zone_thresholds: Tuple[float, float, float] = (1.8, 4.5, 11.2)
    amp_sub_05x: float = 0.0
    amp_15x: float = 0.0
    amp_gmf: float = 0.0
    amp_gmf_acc: float = 0.0
    amp_gmf_sidebands: float = 0.0
    amp_firing: float = 0.0
    amp_vane_piston: float = 0.0
    amp_emf_2f: float = 0.0
    env_1x: float = 0.0
    characteristic_label: str = "BFF"
    characteristic_freq_hz: float = 0.0
    characteristic_amp: float = 0.0


def _compute_spectrum(signal: np.ndarray, fs: float) -> Tuple[np.ndarray, np.ndarray]:
    """Вычисляет односторонний амплитудный спектр с окном Ханна."""
    n = len(signal)
    if n < 16 or fs <= 0:
        return np.array([0.0]), np.array([0.0])
    sig = signal - np.mean(signal)
    window = np.hanning(n)
    coherent_gain = np.mean(window)
    yf = rfft(sig * window)
    xf = rfftfreq(n, 1.0 / fs)
    amps = (2.0 / (n * coherent_gain)) * np.abs(yf)
    amps[0] = 0.0
    return xf, amps


def _integrate_to_velocity_mms(freqs: np.ndarray, amps_ms2: np.ndarray, f_min: float = 2.0) -> np.ndarray:
    """Переход из спектра ускорения (м/с^2) в спектр виброскорости (мм/с)."""
    vel = np.zeros_like(amps_ms2)
    mask = freqs >= f_min
    vel[mask] = (amps_ms2[mask] / (2.0 * np.pi * freqs[mask])) * 1000.0
    return vel


def _band_rms(freqs: np.ndarray, amps: np.ndarray, f_low: float, f_high: float) -> float:
    """СКЗ по амплитудному спектру в полосе частот."""
    if f_high <= f_low:
        return 0.0
    mask = (freqs >= f_low) & (freqs <= f_high)
    if not np.any(mask):
        return 0.0
    return float(np.sqrt(np.sum(0.5 * (amps[mask] ** 2))))


def _peak_near(freqs: np.ndarray, amps: np.ndarray, target_hz: float, tol_ratio: float = 0.06, min_tol_hz: float = 1.5) -> float:
    """Максимальная амплитуда в окрестности целевой частоты."""
    if target_hz <= 0 or len(freqs) == 0:
        return 0.0
    tol = max(target_hz * tol_ratio, min_tol_hz)
    mask = (freqs >= target_hz - tol) & (freqs <= target_hz + tol)
    if not np.any(mask):
        return 0.0
    return float(np.max(amps[mask]))


def _compute_envelope(signal: np.ndarray, fs: float) -> Tuple[np.ndarray, np.ndarray]:
    """Спектр огибающей через полосовой фильтр Баттерворта и преобразование Гильберта."""
    nyq = 0.5 * fs
    if len(signal) < 64 or nyq <= 20.0:
        return np.array([0.0]), np.array([0.0])

    lowcut = min(350.0, nyq * 0.25)
    highcut = min(0.85 * nyq, 900.0 if nyq > 950.0 else nyq * 0.85)
    if not (0.0 < lowcut < highcut < nyq) or (highcut - lowcut <= 10.0):
        return np.array([0.0]), np.array([0.0])

    sig = signal - np.mean(signal)
    b, a = butter(4, [lowcut / nyq, highcut / nyq], btype="band")
    filtered = filtfilt(b, a, sig)
    envelope = np.abs(hilbert(filtered))
    envelope = envelope - np.mean(envelope)
    return _compute_spectrum(envelope, fs)


def _bearing_factors_for_sensor(sensor_key: str, cfg: Optional[HardwareConfig] = None) -> Dict[str, float]:
    if cfg is not None:
        return cfg.get_bearing_factors(sensor_key)
    if sensor_key in SYSTEM_PROFILES:
        return dict(SYSTEM_PROFILES[sensor_key].bearing_factors)
    mapping = {
        "sensor_1": "ГД Нос (Рамовый / опорный)",
        "sensor_2": "ГД Корма (Маховик / опора)",
        "sensor_3": "Валопровод (Упорный подшипник)",
        "sensor_4": "Дейдвуд / Гребной винт",
        "sensor_5": "Дизель-генератор (Опора генератора)",
        "sensor_6": "Главный редуктор (Вал-шестерня)",
        "sensor_7": "Подруливающее устройство (Угловой редуктор)",
        "sensor_8": "Судовые насосы / компрессоры",
        "sensor_9": "Рулевая машина (Гидропривод)",
    }
    return DEFAULT_BEARING_FACTORS.get(
        mapping.get(sensor_key, ""),
        {"BPFO": 8.98, "BPFI": 11.02, "BSF": 3.42, "FTF": 0.449},
    )


def _build_recommendations(fault_code: str, system_type: str) -> Tuple[str, List[str]]:
    """Формирует диагноз и предметные рекомендации по вибродиагностике и ревизии узла."""
    is_azipod = system_type.startswith("azipod_")
    if fault_code == "electromagnetic_2f":
        return (
            "Электромагнитная вибрация статора ВРК (рост 2f = 100 Гц и боковых полос)",
            [
                "Проверить воздушный зазор статор–ротор тягового электродвигателя внутри гондолы Azipod.",
                "Проверить симметрию фазных токов, изоляцию обмоток и контактные кольца токосъёмника (Slip Ring).",
                "Оценить состояние шпоночных соединений и затяжку статорного пакета на опоре NDE.",
            ],
        )
    if fault_code == "gear_tooth_crack":
        return (
            "Скол / трещина зуба шестерни (ударная модуляция GMF на частоте 1X)",
            [
                "Немедленно снизить нагрузку на передачу и выполнить бороскопический осмотр зубчатого венца.",
                "Проверить магнитные пробки / фильтры масляной системы редуктора на наличие крупных металлических частиц.",
                "Проверить пятно контакта, боковой зазор и целостность зубьев шестерни и колеса.",
            ],
        )
    if fault_code == "bearing":
        if is_azipod:
            return (
                "Дефект подшипника гондолы Azipod (ударные импульсы BPFO/BPFI)",
                [
                    "Проверить состояние смазки и уплотнений упорного (NDE) / гребного (DE) подшипников ВРК, взять пробу масла.",
                    "Контролировать рост огибающей BPFO/BPFI и температуру узла в системе FAG ProCheck.",
                    "При приближении к Main Alarm (7.1 мм/с) ограничить мощность ВРК и запланировать доковую/водолазную ревизию.",
                ],
            )
        return (
            "Дефект подшипникового узла (ударные импульсы / огибающая)",
            [
                "Проверить состояние смазки и наличие металлической стружки / продуктов износа.",
                "Контролировать уровень огибающей на частотах BPFO/BPFI и нагрев подшипникового узла.",
                "Запланировать ревизию и замену подшипника на ближайшей стоянке.",
            ],
        )
    if fault_code == "gear_wear":
        return (
            "Износ / питтинг зубьев зубчатой передачи (рост гармоник GMF и боковых полос)",
            [
                "Выполнить ревизию зубчатого зацепления, проверить пятно контакта и выработку профиля зубьев.",
                "Проверить состояние смазочного слоя и центровку входного/выходного валов редуктора.",
                "Участить контроль амплитуд GMF и боковых полос GMF ± 1X.",
            ],
        )
    if fault_code == "hydraulic_pulsation":
        if system_type == "steering_gear":
            return (
                "Пульсация плунжеров / гидропривода рулевой машины (рост PPF)",
                [
                    "Проверить гидронасос рулевой машины, плунжерную группу и распределительные золотники.",
                    "Удалить воздух из гидросистемы, проверить кавитацию на всасывании и уплотнения цилиндров.",
                    "Осмотреть демпферы пульсаций давления и крепление гидроагрегата к фундаменту.",
                ],
            )
        return (
            "Лопастная / плунжерная гидропульсация насосного агрегата (рост VPF / PPF)",
            [
                "Проверить рабочее колесо, направляющий аппарат и зазоры в уплотнительных кольцах насоса.",
                "Убедиться в отсутствии завоздушивания всасывающей магистрали и резонанса трубопровода.",
                "Проверить равномерность подачи и состояние клапанной группы (для поршневых компрессоров/насосов).",
            ],
        )
    if fault_code == "cylinder_misfire":
        return (
            "Несимметрия рабочих циклов / пропуск вспышки в цилиндрах (0.5X + FIRING)",
            [
                "Выполнить диагностику топливной аппаратуры (ТНВД, форсунки) для выявления цилиндра с нарушенным сгоранием.",
                "Проверить компрессию, газораспределительный механизм и регулировку тепловых зазоров клапанов.",
                "Оценить динамику субгармоники 0.5X и полупорядковых составляющих (1.5X) после балансировки цикловой подачи.",
            ],
        )
    if fault_code == "cavitation":
        if is_azipod:
            return (
                "Кавитация / гидродинамическая нагрузка винта Azipod (ВЧ-шум > 280 Гц + BFF)",
                [
                    "Снизить обороты ВРК или скорректировать угол перекладки колонки для выхода из кавитационного режима.",
                    "Выполнить водолазный осмотр лопастей винта и гондолы на наличие кавитационной эрозии, повреждений или намотки.",
                ],
            )
        if system_type == "thruster":
            return (
                "Кавитация лопастей подруливающего устройства (ВЧ-шум > 280 Гц)",
                [
                    "Скорректировать режим работы (обороты / шаг лопастей) подруливающего устройства для выхода из кавитации.",
                    "Проверить решетку туннеля и кромки лопастей винта ПУ на эрозию и посторонние предметы.",
                ],
            )
        if system_type in ("pumps_compressors", "steering_gear"):
            return (
                "Кавитация / аэрация рабочей жидкости (высокочастотный ВЧ-шум > 280 Гц)",
                [
                    "Проверить подпор на всасывающем патрубке, чистоту приёмных фильтров и герметичность сальников.",
                    "Исключить подсос воздуха и дросселирование на всасывающей линии.",
                ],
            )
        return (
            "Кавитация гребного винта / высокочастотная турбулентность",
            [
                "Скорректировать режим (снизить обороты ГД / шаг винта при выходе из зоны кавитации).",
                "Проверить обтекание и состояние лопастей винта при осмотре.",
                "Оценить динамику ВЧ-составляющей (>280 Гц) при изменении осадки и скорости хода.",
            ],
        )
    if fault_code == "misalignment":
        return (
            "Расцентровка / несоосность валопровода и муфт (преобладает 2X)",
            [
                "Выполнить лазерную или часовую проверку соосности соединительной муфты и опорных узлов.",
                "Проверить тепловые деформации корпуса / фундамента и затяжку соединительных болтов.",
            ],
        )
    if fault_code == "looseness":
        return (
            "Механическое ослабление фундамента / люфт опоры (серия гармоник 1X–3X)",
            [
                "Проверить момент затяжки фундаментных и анкерных болтов агрегата.",
                "Провести визуальный осмотр амортизаторов, прокладок, подшипниковых щитов и рамы.",
            ],
        )
    if fault_code == "imbalance":
        return (
            "Дисбаланс вращающихся масс / ротора / винта (преобладает 1X)",
            [
                "Осмотреть ротор, маховик, муфту или лопасти винта на загрязнение, обрастание или механическое повреждение.",
                "При сохранении повышенной 1X выполнить динамическую балансировку узла.",
            ],
        )
    return (
        "Дефектов не выявлено",
        [
            "Эксплуатация в штатном режиме.",
            "Продолжать периодический мониторинг вибропараметров и накопление базовой линии.",
        ],
    )


def analyze_signal(
    signal: np.ndarray,
    sensor_key: str,
    rpm: float,
    fs: float,
    cfg: HardwareConfig,
) -> DiagnosticResult:
    """Выполняет полный частотно-временной анализ вибросигнала (в м/с^2)."""
    sig = np.asarray(signal, dtype=np.float64)
    if len(sig) > 0:
        sig = sig - np.mean(sig)
    default_names = cfg.get_default_sensor_names()
    sensor_name = cfg.sensor_names.get(sensor_key, default_names.get(sensor_key, sensor_key))

    profile = cfg.get_profile(sensor_key)
    system_type = profile.system_type
    iso_standard_ref = profile.iso_standard_ref
    a_max, b_max, c_max = cfg.get_iso_thresholds(sensor_key)
    iso_thresholds = (a_max, b_max, c_max)

    rms_acc = float(np.sqrt(np.mean(sig ** 2))) if len(sig) else 0.0
    peak_acc = float(np.max(np.abs(sig))) if len(sig) else 0.0
    crest = (peak_acc / rms_acc) if rms_acc > 1e-9 else 1.0
    kurt_val = float(kurtosis(sig, fisher=False)) if len(sig) > 16 and rms_acc > 1e-9 else 3.0

    rot_hz = max(rpm / 60.0, 0.5)
    f_band_min = 1.0 if (cfg.is_azipod_mode() or rot_hz < 5.0) else 2.0

    freqs, amps_acc = _compute_spectrum(sig, fs)
    amps_vel = _integrate_to_velocity_mms(freqs, amps_acc, f_min=f_band_min)

    nyq = 0.48 * fs
    rms_vel_2_200 = _band_rms(freqs, amps_vel, f_band_min, min(200.0, nyq))
    rms_vel_total = _band_rms(freqs, amps_vel, f_band_min, min(1000.0, nyq))
    rms_vel_hf = _band_rms(freqs, amps_vel, 200.0, min(1000.0, nyq))
    rms_vel = rms_vel_total

    # Классификация по системным нормам ISO 20816 / ГОСТ ИСО 10816 / DIN ISO 10816-3 (ProCheck)
    if rms_vel <= a_max:
        iso_zone, iso_label = "A", "Зона A (Отличное состояние)"
    elif rms_vel <= b_max:
        iso_zone, iso_label = "B", "Зона B (Допустимо для эксплуатации)"
    elif rms_vel <= c_max:
        iso_zone, iso_label = "C", "Зона C (Предупреждение — требуется ТО)"
    else:
        iso_zone, iso_label = "D", "Зона D (Аварийный уровень!)"

    bf = _bearing_factors_for_sensor(sensor_key, cfg)
    bpfo_hz = rot_hz * bf["BPFO"]
    bpfi_hz = rot_hz * bf["BPFI"]

    # Узкое окно поиска на малых оборотах (105–250 об/мин Азипода), чтобы не перепутать 1X и 2X
    low_tol = max(0.35, 0.25 * rot_hz) if rot_hz < 6.0 else 1.5

    # Базовые роторные и подшипниковые гармоники
    amp_sub_05x = _peak_near(freqs, amps_vel, 0.5 * rot_hz, tol_ratio=0.08, min_tol_hz=min(1.0, low_tol)) if 0.5 * rot_hz < nyq else 0.0
    amp_1x = _peak_near(freqs, amps_vel, rot_hz, tol_ratio=0.06, min_tol_hz=low_tol) if rot_hz < nyq else 0.0
    amp_15x = _peak_near(freqs, amps_vel, 1.5 * rot_hz, tol_ratio=0.06, min_tol_hz=low_tol) if 1.5 * rot_hz < nyq else 0.0
    amp_2x = _peak_near(freqs, amps_vel, 2.0 * rot_hz, tol_ratio=0.06, min_tol_hz=low_tol) if 2.0 * rot_hz < nyq else 0.0
    amp_3x = _peak_near(freqs, amps_vel, 3.0 * rot_hz, tol_ratio=0.06, min_tol_hz=low_tol) if 3.0 * rot_hz < nyq else 0.0
    amp_bpfo = _peak_near(freqs, amps_acc, bpfo_hz) if bpfo_hz < nyq else 0.0
    amp_bpfi = _peak_near(freqs, amps_acc, bpfi_hz) if bpfi_hz < nyq else 0.0

    # Огибающая Гильберта
    env_freqs, env_amps = _compute_envelope(sig, fs)
    env_1x = _peak_near(env_freqs, env_amps, rot_hz) if rot_hz < nyq else 0.0
    env_bpfo = _peak_near(env_freqs, env_amps, bpfo_hz) if bpfo_hz < nyq else 0.0
    env_bpfi = _peak_near(env_freqs, env_amps, bpfi_hz) if bpfi_hz < nyq else 0.0
    env_floor = float(np.median(env_amps[env_freqs > 10.0])) if np.any(env_freqs > 10.0) else 0.01
    env_snr = max(env_bpfo, env_bpfi) / max(env_floor, 1e-4)
    env_1x_snr = env_1x / max(env_floor, 1e-4)

    # Характерные частоты в зависимости от типа судовой системы
    amp_bff = 0.0
    amp_gmf = 0.0
    amp_gmf_acc = 0.0
    amp_gmf_sidebands = 0.0
    amp_firing = 0.0
    amp_vane_piston = 0.0
    amp_emf_2f = 0.0
    gmf_hz = 0.0
    characteristic_label = profile.characteristic_label
    characteristic_freq_hz = 0.0
    characteristic_amp = 0.0

    markers: Dict[str, float] = {
        "1X": rot_hz,
        "2X": 2.0 * rot_hz,
        "BPFO": bpfo_hz,
        "BPFI": bpfi_hz,
    }

    if system_type == "main_engine":
        firing_hz = rot_hz * (max(cfg.engine_cylinders, 1) / (2.0 if cfg.engine_strokes == 4 else 1.0))
        bff_hz = rot_hz * max(cfg.propeller_blades, 1)
        amp_firing = _peak_near(freqs, amps_vel, firing_hz) if firing_hz < nyq else 0.0
        amp_bff = _peak_near(freqs, amps_vel, bff_hz) if bff_hz < nyq else 0.0
        characteristic_label = "FIRING"
        characteristic_freq_hz = firing_hz
        characteristic_amp = amp_firing
        markers["FIRING"] = firing_hz
        markers["0.5X"] = 0.5 * rot_hz
        markers["BFF"] = bff_hz

    elif system_type == "diesel_gen":
        firing_hz = rot_hz * (max(cfg.dg_cylinders, 1) / (2.0 if cfg.dg_strokes == 4 else 1.0))
        emf_2f_hz = 100.0
        amp_firing = _peak_near(freqs, amps_vel, firing_hz) if firing_hz < nyq else 0.0
        characteristic_label = "FIRING"
        characteristic_freq_hz = firing_hz
        characteristic_amp = amp_firing
        markers["FIRING"] = firing_hz
        markers["0.5X"] = 0.5 * rot_hz
        markers["EMF_2F"] = emf_2f_hz

    elif system_type == "gearbox":
        gmf_hz = rot_hz * max(cfg.gearbox_pinion_teeth, 1)
        out_rot_hz = rot_hz / max(cfg.gearbox_ratio, 1.0)
        amp_gmf = _peak_near(freqs, amps_vel, gmf_hz) if gmf_hz < nyq else 0.0
        amp_gmf_acc = _peak_near(freqs, amps_acc, gmf_hz) if gmf_hz < nyq else 0.0
        sb_low = _peak_near(freqs, amps_acc, gmf_hz - rot_hz) if (gmf_hz - rot_hz) > 0 and (gmf_hz - rot_hz) < nyq else 0.0
        sb_high = _peak_near(freqs, amps_acc, gmf_hz + rot_hz) if (gmf_hz + rot_hz) < nyq else 0.0
        amp_gmf_sidebands = max(sb_low, sb_high)
        characteristic_label = "GMF"
        characteristic_freq_hz = gmf_hz
        characteristic_amp = amp_gmf
        markers["GMF"] = gmf_hz
        markers["1X_OUT"] = out_rot_hz

    elif system_type == "thruster":
        bff_hz = rot_hz * max(cfg.thruster_blades, 1)
        gmf_hz = rot_hz * max(cfg.thruster_bevel_teeth, 1)
        amp_bff = _peak_near(freqs, amps_vel, bff_hz) if bff_hz < nyq else 0.0
        amp_gmf = _peak_near(freqs, amps_vel, gmf_hz) if gmf_hz < nyq else 0.0
        amp_gmf_acc = _peak_near(freqs, amps_acc, gmf_hz) if gmf_hz < nyq else 0.0
        sb_low = _peak_near(freqs, amps_acc, gmf_hz - rot_hz) if (gmf_hz - rot_hz) > 0 and (gmf_hz - rot_hz) < nyq else 0.0
        sb_high = _peak_near(freqs, amps_acc, gmf_hz + rot_hz) if (gmf_hz + rot_hz) < nyq else 0.0
        amp_gmf_sidebands = max(sb_low, sb_high)
        characteristic_label = "BFF"
        characteristic_freq_hz = bff_hz
        characteristic_amp = amp_bff
        markers["BFF"] = bff_hz
        markers["GMF"] = gmf_hz

    elif system_type == "pumps_compressors":
        vpf_hz = rot_hz * max(cfg.pump_vanes, 1)
        amp_vane_piston = _peak_near(freqs, amps_vel, vpf_hz) if vpf_hz < nyq else 0.0
        characteristic_label = "VPF"
        characteristic_freq_hz = vpf_hz
        characteristic_amp = amp_vane_piston
        markers["VPF"] = vpf_hz

    elif system_type == "steering_gear":
        ppf_hz = rot_hz * max(cfg.steering_pistons, 1)
        amp_vane_piston = _peak_near(freqs, amps_vel, ppf_hz) if ppf_hz < nyq else 0.0
        characteristic_label = "PPF"
        characteristic_freq_hz = ppf_hz
        characteristic_amp = amp_vane_piston
        markers["PPF"] = ppf_hz

    elif system_type.startswith("azipod_"):
        bff_hz = rot_hz * max(cfg.propeller_blades, 1)
        emf_2f_hz = 100.0
        amp_bff = _peak_near(freqs, amps_vel, bff_hz, tol_ratio=0.06, min_tol_hz=min(1.0, low_tol * 1.5)) if bff_hz < nyq else 0.0
        amp_emf_2f = _peak_near(freqs, amps_vel, emf_2f_hz, tol_ratio=0.03, min_tol_hz=1.5) if emf_2f_hz < nyq else 0.0
        characteristic_label = "BFF"
        characteristic_freq_hz = bff_hz
        characteristic_amp = amp_bff
        markers["BFF"] = bff_hz
        markers["EMF_2F"] = emf_2f_hz

    else:  # shaft_line / propeller
        bff_hz = rot_hz * max(cfg.propeller_blades, 1)
        amp_bff = _peak_near(freqs, amps_vel, bff_hz) if bff_hz < nyq else 0.0
        characteristic_label = "BFF"
        characteristic_freq_hz = bff_hz
        characteristic_amp = amp_bff
        markers["BFF"] = bff_hz

    # Высокочастотная энергия ускорения (> 280 Гц) и её широкополосная составляющая без тональных пиков (VPF/PPF/GMF)
    acc_total = _band_rms(freqs, amps_acc, 2.0, nyq)
    acc_hf = _band_rms(freqs, amps_acc, 280.0, nyq)
    hf_ratio = (acc_hf / acc_total) if acc_total > 1e-9 else 0.0

    acc_lf = _band_rms(freqs, amps_acc, 2.0, min(280.0, nyq))
    hf_mask = (freqs >= 280.0) & (freqs <= nyq)
    hf_amps = amps_acc[hf_mask]
    if len(hf_amps) > 16:
        trim_count = min(max(6, len(hf_amps) // 100), len(hf_amps) // 4)
        bb_amps = np.sort(hf_amps)[:-trim_count]
        acc_hf_broadband = float(np.sqrt(np.sum(0.5 * (bb_amps ** 2))))
    else:
        acc_hf_broadband = acc_hf
    acc_total_bb = float(np.hypot(acc_lf, acc_hf_broadband))
    hf_bb_ratio = (acc_hf_broadband / acc_total_bb) if acc_total_bb > 1e-9 else 0.0

    # Приоритетный экспертный классификатор неисправностей
    gear_tooth_crack_hit = (
        system_type in ("gearbox", "thruster")
        and gmf_hz > 0.0
        and env_1x > 0.22
        and env_1x_snr > 4.5
        and kurt_val > 3.8
        and env_1x >= 0.85 * max(env_bpfo, env_bpfi, 1e-6)
    )

    env_bearing_hit = (
        not gear_tooth_crack_hit
        and ((env_bpfo > 0.25) or (env_bpfi > 0.25))
        and (env_snr > 5.0)
    )

    gear_wear_hit = (
        system_type in ("gearbox", "thruster")
        and gmf_hz > 0.0
        and (amp_gmf_acc > 1.4 or amp_gmf > 1.0)
        and (amp_gmf_acc >= 0.45 * acc_hf or amp_gmf_sidebands > 0.25)
    )

    hydraulic_pulsation_hit = (
        system_type in ("pumps_compressors", "steering_gear")
        and (amp_vane_piston > 1.15 and amp_vane_piston >= 1.1 * max(amp_1x, 0.2))
    )

    cylinder_misfire_hit = (
        system_type in ("main_engine", "diesel_gen")
        and (
            amp_sub_05x > 0.85
            and amp_firing > 0.55
            and amp_sub_05x >= 0.45 * max(amp_1x, 0.2)
            and (amp_15x > 0.45 or amp_2x < 1.4 * max(amp_sub_05x, 0.2))
        )
    )

    electromagnetic_2f_hit = (
        system_type.startswith("azipod_")
        and (amp_emf_2f > 1.8)
        and (amp_emf_2f >= 1.3 * max(amp_1x, amp_2x, 0.2))
        and not env_bearing_hit
    )

    cavitation_hit = (
        hf_bb_ratio > 0.52
        and acc_hf_broadband > 0.35
        and not env_bearing_hit
        and not gear_wear_hit
        and not gear_tooth_crack_hit
        and not electromagnetic_2f_hit
    )

    misalign_hit = (
        (amp_2x > 1.6)
        and (amp_2x >= 1.15 * max(amp_1x, 0.1))
        and (amp_2x >= 1.4 * max(amp_3x, 0.1))
    )

    looseness_hit = (
        amp_1x > 1.2
        and amp_2x > 0.95
        and amp_3x > 0.75
        and amp_2x >= 0.25 * amp_1x
        and amp_3x >= 0.20 * amp_1x
        and not misalign_hit
        and not cylinder_misfire_hit
    )

    imbalance_hit = (amp_1x > 2.0) and (amp_1x >= 1.35 * max(amp_2x, 0.1))

    if gear_tooth_crack_hit:
        fault_code = "gear_tooth_crack"
    elif env_bearing_hit:
        fault_code = "bearing"
    elif gear_wear_hit:
        fault_code = "gear_wear"
    elif hydraulic_pulsation_hit:
        fault_code = "hydraulic_pulsation"
    elif cylinder_misfire_hit:
        fault_code = "cylinder_misfire"
    elif electromagnetic_2f_hit:
        fault_code = "electromagnetic_2f"
    elif cavitation_hit:
        fault_code = "cavitation"
    elif misalign_hit:
        fault_code = "misalignment"
    elif looseness_hit:
        fault_code = "looseness"
    elif imbalance_hit or (iso_zone in ("C", "D") and amp_1x > 1.6):
        fault_code = "imbalance"
    elif iso_zone in ("C", "D"):
        fault_code = "imbalance"
    else:
        fault_code = "normal"

    dominant_fault, recs = _build_recommendations(fault_code, system_type)
    if fault_code == "imbalance" and not imbalance_hit and amp_1x <= 1.6 and iso_zone in ("C", "D"):
        dominant_fault = "Повышенная широкополосная вибрация (требуется осмотр узла)"
        recs = [
            "Провести внеочередной осмотр узла в машинном отделении.",
            "Участить интервал снятия вибросигналов для контроля тренда.",
        ]

    return DiagnosticResult(
        sensor_key=sensor_key,
        sensor_name=sensor_name,
        fs=fs,
        rpm=rpm,
        rot_freq_hz=rot_hz,
        rms_acc_ms2=rms_acc,
        peak_acc_ms2=peak_acc,
        crest_factor=crest,
        kurtosis_val=kurt_val,
        rms_vel_mms=rms_vel,
        rms_vel_2_200=rms_vel_2_200,
        rms_vel_hf_200_plus=rms_vel_hf,
        iso_zone=iso_zone,
        iso_label=iso_label,
        amp_1x=amp_1x,
        amp_2x=amp_2x,
        amp_3x=amp_3x,
        amp_bff=amp_bff,
        amp_bpfo=amp_bpfo,
        amp_bpfi=amp_bpfi,
        env_bpfo=env_bpfo,
        env_bpfi=env_bpfi,
        hf_energy_ratio=hf_ratio,
        dominant_fault=dominant_fault,
        fault_code=fault_code,
        recommendations=recs,
        freqs=freqs,
        amps_acc=amps_acc,
        amps_vel=amps_vel,
        env_freqs=env_freqs,
        env_amps=env_amps,
        marker_freqs=markers,
        system_type=system_type,
        iso_standard_ref=iso_standard_ref,
        iso_zone_thresholds=iso_thresholds,
        amp_sub_05x=amp_sub_05x,
        amp_15x=amp_15x,
        amp_gmf=amp_gmf,
        amp_gmf_acc=amp_gmf_acc,
        amp_gmf_sidebands=amp_gmf_sidebands,
        amp_firing=amp_firing,
        amp_vane_piston=amp_vane_piston,
        amp_emf_2f=amp_emf_2f,
        env_1x=env_1x,
        characteristic_label=characteristic_label,
        characteristic_freq_hz=characteristic_freq_hz,
        characteristic_amp=characteristic_amp,
    )
