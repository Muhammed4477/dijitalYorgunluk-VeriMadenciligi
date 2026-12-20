"""Practical Screen Time connector, life-impact calculator, and 7-day digital detox planner."""

from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

from src.config import DAILY_USAGE_ORDER
from src.data_loader import KNOWN_PLATFORMS
from src.predictor import UserProfileInput

# Canonical mapping for common aliases from iOS Screen Time / Android Digital Wellbeing / CSV exports
APP_ALIAS_MAP: dict[str, str] = {
    "instagram": "Instagram",
    "ig": "Instagram",
    "tiktok": "TikTok",
    "youtube": "YouTube",
    "yt": "YouTube",
    "snapchat": "Snapchat",
    "snap": "Snapchat",
    "twitter": "Twitter",
    "x": "Twitter",
    "x (twitter)": "Twitter",
    "discord": "Discord",
    "reddit": "Reddit",
    "facebook": "Facebook",
    "fb": "Facebook",
    "pinterest": "Pinterest",
}

PLATFORM_STIMULATION_WEIGHT: dict[str, float] = {
    "TikTok": 1.35,
    "Instagram": 1.25,
    "Snapchat": 1.15,
    "Discord": 1.05,
    "Twitter": 0.95,
    "Facebook": 0.90,
    "Reddit": 0.88,
    "Pinterest": 0.85,
    "YouTube": 0.82,
}


@dataclass
class ScreenTimeProfile:
    """Daily Screen Time telemetry entered manually or imported from iOS/Android/CSV."""

    app_minutes: dict[str, int] = field(
        default_factory=lambda: {
            "Instagram": 75,
            "TikTok": 45,
            "YouTube": 50,
            "Discord": 20,
            "Snapchat": 0,
            "Twitter": 15,
            "Reddit": 0,
            "Facebook": 0,
            "Pinterest": 0,
        }
    )
    daily_pickups: int = 58
    daily_notifications: int = 68
    late_night_minutes: int = 35
    weekly_minutes: list[int] | None = None

    @property
    def total_daily_minutes(self) -> int:
        return int(sum(max(int(v), 0) for v in self.app_minutes.values()))

    @property
    def total_daily_hours(self) -> float:
        return round(self.total_daily_minutes / 60.0, 2)

    @property
    def active_platforms(self) -> list[str]:
        active = [p for p in KNOWN_PLATFORMS if self.app_minutes.get(p, 0) >= 5]
        return active if active else ["YouTube"]

    @property
    def top_apps(self) -> list[tuple[str, int]]:
        items = [(p, int(m)) for p, m in self.app_minutes.items() if int(m) > 0]
        return sorted(items, key=lambda kv: kv[1], reverse=True)


def hours_to_usage_band(hours: float) -> str:
    """Map continuous daily social media hours to the exact survey categorical band."""
    if hours < 1.0:
        return DAILY_USAGE_ORDER[0]
    if hours < 2.0:
        return DAILY_USAGE_ORDER[1]
    if hours < 3.0:
        return DAILY_USAGE_ORDER[2]
    if hours < 4.0:
        return DAILY_USAGE_ORDER[3]
    if hours < 5.0:
        return DAILY_USAGE_ORDER[4]
    return DAILY_USAGE_ORDER[5]


def estimate_habits_from_screen_time(st_prof: ScreenTimeProfile) -> dict[str, int]:
    """Derive grounded 1-5 behavioral Likert estimates from concrete Screen Time telemetry."""
    total_min = max(st_prof.total_daily_minutes, 1)
    shortform_min = (
        st_prof.app_minutes.get("TikTok", 0)
        + st_prof.app_minutes.get("Instagram", 0)
        + st_prof.app_minutes.get("Snapchat", 0)
    )
    shortform_ratio = shortform_min / total_min

    # Purposeless scrolling rises with total time + short-form video concentration
    purp_raw = 1.2 + (st_prof.total_daily_hours * 0.62) + (shortform_ratio * 1.15)
    purposeless = int(min(max(round(purp_raw), 1), 5))

    # Distracted while busy scales strongly with daily phone pickups & notifications
    dist_raw = 1.0 + (st_prof.daily_pickups / 30.0) + (st_prof.daily_notifications / 55.0)
    distracted = int(min(max(round(dist_raw), 1), 5))

    # Restlessness scales with late-night scrolling + frequent pickups
    rest_raw = 1.0 + (st_prof.late_night_minutes / 22.0) + (st_prof.daily_pickups / 55.0)
    restless = int(min(max(round(rest_raw), 1), 5))

    # Social comparison frequency rises with visual social platforms (Instagram, TikTok, Snapchat)
    comp_raw = 1.2 + (shortform_min / 50.0)
    comp_freq = int(min(max(round(comp_raw), 1), 5))

    # Comparison feeling (1=negative, 3=neutral) dips when visual social exposure is heavy
    comp_feel = 2 if shortform_min >= 90 else 3

    # Validation seeking correlates mildly with active social posting platforms
    val_raw = 1.2 + ((st_prof.app_minutes.get("Instagram", 0) + st_prof.app_minutes.get("TikTok", 0)) / 65.0)
    validation = int(min(max(round(val_raw), 1), 5))

    return {
        "purposeless_use": purposeless,
        "distracted_while_busy": distracted,
        "restless_without_sm": restless,
        "social_comparison_freq": comp_freq,
        "social_comparison_feeling": comp_feel,
        "validation_seeking": validation,
    }


def screen_time_to_user_profile(
    st_prof: ScreenTimeProfile,
    age: int = 23,
    gender: str = "Female",
    relationship_status: str = "Single",
    occupation_status: str = "University Student",
    habit_overrides: dict[str, int] | None = None,
) -> UserProfileInput:
    """Convert Screen Time telemetry + optional habit overrides into a validated model input."""
    habits = estimate_habits_from_screen_time(st_prof)
    if habit_overrides:
        habits.update(habit_overrides)

    return UserProfileInput(
        age=int(age),
        gender=gender,
        relationship_status=relationship_status,
        occupation_status=occupation_status,
        daily_usage_band=hours_to_usage_band(st_prof.total_daily_hours),
        platforms=st_prof.active_platforms,
        purposeless_use=int(habits["purposeless_use"]),
        distracted_while_busy=int(habits["distracted_while_busy"]),
        restless_without_sm=int(habits["restless_without_sm"]),
        social_comparison_freq=int(habits["social_comparison_freq"]),
        social_comparison_feeling=int(habits["social_comparison_feeling"]),
        validation_seeking=int(habits["validation_seeking"]),
    )


def compute_life_impact_metrics(
    st_prof: ScreenTimeProfile,
    prediction: dict[str, Any],
) -> dict[str, Any]:
    """Translate Screen Time & XGBoost risk into concrete, relatable everyday life metrics."""
    daily_hours = st_prof.total_daily_hours
    annual_hours = daily_hours * 365.0
    annual_full_days = annual_hours / 24.0
    ten_year_years = (annual_hours * 10.0) / (24.0 * 365.0)

    # Healthy target benchmark from K-Means balanced cluster (~1.92 hours/day)
    balanced_hours = float(prediction["balanced_benchmark"].get("daily_usage_hours", 1.92))
    reclaimable_hours_day = max(round(daily_hours - balanced_hours, 2), 0.0)
    reclaimable_hours_year = reclaimable_hours_day * 365.0
    reclaimable_days_year = reclaimable_hours_year / 24.0

    # Intuitive 0-100 Digital Battery / Cognitive Clarity score (inverse of fatigue risk + score)
    prob = float(prediction["risk_probability"])
    norm_score = (float(prediction["predicted_fatigue_score"]) - 1.0) / 4.0
    battery_score = round(max(5.0, min(98.0, (1.0 - (0.58 * prob + 0.42 * norm_score)) * 100.0)), 1)

    # Attention residue / re-focus tax: conservative 0.75 min cognitive cost per pickup above 25/day
    excess_pickups = max(st_prof.daily_pickups - 25, 0)
    distracted_lvl = float(prediction.get("user_habits", {}).get("distracted_while_busy", 3))
    focus_tax_min_day = int(round(excess_pickups * 0.75 + distracted_lvl * 4.5))

    # Sleep impact index combining cluster sleep risk & late-night minutes
    base_sleep = float(prediction["persona"].get("external_mean_sleep_issues", 3.2))
    late_penalty = min(st_prof.late_night_minutes / 60.0 * 0.65, 1.1)
    estimated_sleep_strain = round(min(5.0, max(1.0, base_sleep * 0.75 + late_penalty + 0.45)), 2)

    # Concrete real-world equivalents for reclaimed annual hours
    books_per_year = int(round(reclaimable_hours_year / 6.5))       # ~6.5 hrs per book
    workouts_per_year = int(round(reclaimable_hours_year / 1.0))    # 1 hr workout
    language_levels = round(reclaimable_hours_year / 200.0, 1)      # ~200 hrs per CEFR level

    return {
        "digital_battery_score": battery_score,
        "daily_hours": round(daily_hours, 2),
        "daily_hours_int": int(st_prof.total_daily_minutes // 60),
        "daily_minutes_rem": int(st_prof.total_daily_minutes % 60),
        "annual_hours": round(annual_hours, 0),
        "annual_full_days": round(annual_full_days, 1),
        "ten_year_years": round(ten_year_years, 2),
        "balanced_hours": round(balanced_hours, 2),
        "reclaimable_hours_day": reclaimable_hours_day,
        "reclaimable_hours_year": round(reclaimable_hours_year, 0),
        "reclaimable_days_year": round(reclaimable_days_year, 1),
        "focus_tax_min_day": focus_tax_min_day,
        "estimated_sleep_strain": estimated_sleep_strain,
        "books_per_year": books_per_year,
        "workouts_per_year": workouts_per_year,
        "language_levels": language_levels,
    }


def build_daily_rhythm_spectrum(st_prof: ScreenTimeProfile) -> dict[str, Any]:
    """Generate a 48-slot (30-min resolution) circadian digital load profile across 24 hours."""
    # Realistic diurnal social media & cognitive fatigue curve shaped by user's telemetry
    hours = [i * 0.5 for i in range(48)]
    labels = [f"{int(h):02d}:{'30' if h % 1 else '00'}" for h in hours]

    total_scale = max(st_prof.total_daily_minutes / 180.0, 0.35)
    night_scale = max(st_prof.late_night_minutes / 35.0, 0.25)
    pickup_scale = max(st_prof.daily_pickups / 65.0, 0.4)

    values: list[float] = []
    for h in hours:
        # Morning scroll spike (07:30-09:00), lunch bump (12:30-14:00), evening + late-night peak (20:30-23:30)
        morning = 24.0 * pickup_scale * (2.71828 ** (-((h - 8.2) ** 2) / 2.2))
        midday = 30.0 * total_scale * (2.71828 ** (-((h - 13.2) ** 2) / 3.8))
        afternoon = 26.0 * pickup_scale * (2.71828 ** (-((h - 17.5) ** 2) / 4.0))
        evening = 52.0 * total_scale * (2.71828 ** (-((h - 21.5) ** 2) / 4.2))
        late_night = 38.0 * night_scale * (2.71828 ** (-((h - 23.2) ** 2) / 1.8))
        baseline = 4.0 if (h < 6.5) else 9.0
        val = round(min(100.0, baseline + morning + midday + afternoon + evening + late_night), 1)
        values.append(val)

    peak_idx = max(range(len(values)), key=lambda i: values[i])
    highlight_start = max(0, peak_idx - 3)
    highlight_end = min(len(values) - 1, peak_idx + 3)

    return {
        "labels": labels,
        "values": values,
        "peak_idx": peak_idx,
        "peak_label": labels[peak_idx],
        "peak_value": values[peak_idx],
        "highlight_range": (highlight_start, highlight_end),
    }


def parse_screen_time_upload(raw_bytes: bytes, filename: str) -> ScreenTimeProfile:
    """Parse uploaded CSV or JSON Screen Time exports into a ScreenTimeProfile."""
    text = raw_bytes.decode("utf-8-sig", errors="replace").strip()
    app_totals: dict[str, int] = {p: 0 for p in KNOWN_PLATFORMS}
    pickups = 70
    notifications = 85
    late_night = 40
    weekly: list[int] | None = None

    if filename.lower().endswith(".json"):
        payload = json.loads(text)
        apps_src = payload.get("apps", payload.get("app_minutes", payload))
        if isinstance(apps_src, dict):
            for k, v in apps_src.items():
                canonical = APP_ALIAS_MAP.get(str(k).strip().lower())
                if canonical:
                    app_totals[canonical] = max(int(round(float(v))), 0)
        pickups = int(payload.get("daily_pickups", payload.get("pickups", pickups)))
        notifications = int(payload.get("daily_notifications", payload.get("notifications", notifications)))
        late_night = int(payload.get("late_night_minutes", late_night))
        if isinstance(payload.get("weekly_minutes"), list) and len(payload["weekly_minutes"]) == 7:
            weekly = [max(int(x), 0) for x in payload["weekly_minutes"]]
    else:
        reader = csv.DictReader(io.StringIO(text))
        day_sums: dict[str, int] = {}
        day_count_per_app: dict[str, set[str]] = {p: set() for p in KNOWN_PLATFORMS}
        for row in reader:
            norm_row = {str(k).strip().lower(): str(v).strip() for k, v in row.items() if k is not None}
            app_raw = norm_row.get("app") or norm_row.get("uygulama") or norm_row.get("platform") or ""
            mins_raw = norm_row.get("minutes") or norm_row.get("dakika") or norm_row.get("duration_min") or "0"
            date_raw = norm_row.get("date") or norm_row.get("tarih") or "day1"
            try:
                mins = max(int(round(float(mins_raw.replace(",", ".")))), 0)
            except ValueError:
                mins = 0

            canonical = APP_ALIAS_MAP.get(app_raw.lower())
            if canonical:
                app_totals[canonical] += mins
                day_count_per_app[canonical].add(date_raw)
                day_sums[date_raw] = day_sums.get(date_raw, 0) + mins

            if "pickups" in norm_row and norm_row["pickups"].isdigit():
                pickups = int(norm_row["pickups"])
            if "notifications" in norm_row and norm_row["notifications"].isdigit():
                notifications = int(norm_row["notifications"])
            if "late_night_minutes" in norm_row and norm_row["late_night_minutes"].isdigit():
                late_night = int(norm_row["late_night_minutes"])

        n_days = max(len(day_sums), 1)
        if n_days > 1:
            for p in KNOWN_PLATFORMS:
                app_totals[p] = int(round(app_totals[p] / n_days))
            weekly = list(day_sums.values())[-7:]

    return ScreenTimeProfile(
        app_minutes=app_totals,
        daily_pickups=pickups,
        daily_notifications=notifications,
        late_night_minutes=late_night,
        weekly_minutes=weekly,
    )


def generate_sample_screen_time_csv() -> str:
    """Return a clean downloadable CSV template for Screen Time import."""
    return "\n".join(
        [
            "date,app,minutes,pickups,notifications,late_night_minutes",
            "2026-12-14,Instagram,90,78,95,45",
            "2026-12-14,TikTok,60,78,95,45",
            "2026-12-14,YouTube,50,78,95,45",
            "2026-12-14,Discord,25,78,95,45",
            "2026-12-14,Twitter,15,78,95,45",
        ]
    )


def build_seven_day_detox_plan(
    st_prof: ScreenTimeProfile,
    prediction: dict[str, Any],
) -> list[dict[str, str]]:
    """Create an actionable, personalized 7-day digital detox roadmap driven by XGBoost XAI."""
    top_app = st_prof.top_apps[0][0] if st_prof.top_apps else "Instagram"
    top_app_min = st_prof.top_apps[0][1] if st_prof.top_apps else 60
    target_cap = max(20, int(round(top_app_min * 0.6)))
    top_shap = prediction.get("shap_explanation", {}).get("top_factors", [])
    top_driver = top_shap[0]["label_tr"] if top_shap else "Alışkanlık Döngüsü"
    short_focus = "Alışkanlık Döngüsü" if len(top_driver) > 22 else top_driver

    return [
        {
            "day": "1. Gün",
            "title": "Bildirim Detoksu & Sessiz Odak",
            "focus": "Dikkat Bölünmesi",
            "task": f"Günlük ~{st_prof.daily_notifications} bildirimi azaltmak için {top_app} ve sosyal uygulamaların tüm anlık bildirimlerini kapatın; yalnızca çağrı ve acil mesajlara izin verin.",
            "impact": "Odak bölünme vergisini ilk günden %40+ düşürür",
        },
        {
            "day": "2. Gün",
            "title": f"{top_app} İçin Günlük Süre Kilidi ({target_cap} dk)",
            "focus": "En Yoğun Uygulama",
            "task": f"Telefonunuzda Ekran Süresi / Dijital Denge bölümünden {top_app} uygulamasını {top_app_min} dakikadan {target_cap} dakikaya sınırlandırın.",
            "impact": f"Haftada ~{round((top_app_min - target_cap) * 7 / 60, 1)} saat zaman geri kazanımı",
        },
        {
            "day": "3. Gün",
            "title": "Yatak Odası Dışında Şarj Kuralı",
            "focus": "Uyku Kalitesi",
            "task": f"Gece 23:00 sonrası {st_prof.late_night_minutes} dakikalık ekran akışını kesmek için telefonu uyuduğunuz odanın dışında şarj edin.",
            "impact": "Melatonin ve uykuya geçiş kalitesini belirgin iyileştirir",
        },
        {
            "day": "4. Gün",
            "title": "Ana Ekran Sürtünme Tasarımı (Gri Tonlama)",
            "focus": short_focus,
            "task": "Sosyal medya simgelerini ana ekrandan kaldırıp 3. sayfadaki bir klasöre taşıyın; akşam 21:00'den sonra ekranı Gri Tonlama (Grayscale) moduna alın.",
            "impact": "Refleksif telefon açma (pickup) sayısını %30 azaltır",
        },
        {
            "day": "5. Gün",
            "title": "Akış Temizliği & Kıyaslama Filtresi",
            "focus": "Sosyal Kıyaslama",
            "task": "Size yetersizlik veya stres hissettiren 10 hesabı sessize alın; akışınızı yalnızca öğrenme, mizah veya yakın arkadaşlarla sınırlandırın.",
            "impact": "Duygusal yorgunluk ve kıyaslama baskısını doğrudan düşürür",
        },
        {
            "day": "6. Gün",
            "title": "İki Bloklu Derin Çalışma (2 × 45 dk)",
            "focus": "Bilişsel Toparlanma",
            "task": "Günde iki kez 45 dakikalık bloklarda telefonu başka odaya bırakın; molalarda akış kaydırmak yerine kısa yürüyüş veya su molası verin.",
            "impact": "Dikkat kalıntısını (attention residue) sıfırlar",
        },
        {
            "day": "7. Gün",
            "title": "Haftalık Ekran Süresi Karşılaştırması",
            "focus": "Kalıcı Alışkanlık",
            "task": "Telefonunuzun haftalık Ekran Süresi özetini tekrar bu panele girin; yeni XGBoost risk skorunuzu ve kazandığınız saatleri ölçün.",
            "impact": "Sürdürülebilir dijital denge alışkanlığı oluşturur",
        },
    ]


def generate_detox_ics(
    focus_hour: int = 10,
    wind_down_hour: int = 23,
    top_app: str = "Sosyal Medya",
) -> str:
    """Generate a valid RFC 5545 .ics calendar file for daily Focus & Screen-Free Bedtime routines."""
    now_utc = datetime.now(timezone.utc)
    tomorrow = (now_utc + timedelta(days=1)).date()
    dtstamp = now_utc.strftime("%Y%m%dT%H%M%SZ")

    focus_start = f"{tomorrow.strftime('%Y%m%d')}T{focus_hour:02d}0000"
    focus_end = f"{tomorrow.strftime('%Y%m%d')}T{min(focus_hour + 1, 23):02d}3000"
    night_start = f"{tomorrow.strftime('%Y%m%d')}T{wind_down_hour:02d}0000"
    night_end = f"{tomorrow.strftime('%Y%m%d')}T{wind_down_hour:02d}4500"

    lines = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        "PRODID:-//DijitalYorgunluk//XGBoost Detox Planner//TR",
        "CALSCALE:GREGORIAN",
        "BEGIN:VEVENT",
        f"UID:focus-block-{tomorrow.strftime('%Y%m%d')}@dijitalyorgunluk.local",
        f"DTSTAMP:{dtstamp}",
        f"DTSTART:{focus_start}",
        f"DTEND:{focus_end}",
        "RRULE:FREQ=DAILY;COUNT=7",
        "SUMMARY:Derin Odak Bloku (Bildirimler Kapali)",
        f"DESCRIPTION:DijitalYorgunluk 7 Gunluk Detoks: Telefonu gorus alani disina alin ve {top_app} bildirimlerini kapatin.",
        "END:VEVENT",
        "BEGIN:VEVENT",
        f"UID:winddown-block-{tomorrow.strftime('%Y%m%d')}@dijitalyorgunluk.local",
        f"DTSTAMP:{dtstamp}",
        f"DTSTART:{night_start}",
        f"DTEND:{night_end}",
        "RRULE:FREQ=DAILY;COUNT=7",
        "SUMMARY:Ekransiz Uyku Hazirligi (Telefon Oda Disinda)",
        "DESCRIPTION:Uyku oncesi son 45 dakikada sosyal medya akisina ara verip zihinsel toparlanma saglayin.",
        "END:VEVENT",
        "END:VCALENDAR",
    ]
    return "\r\n".join(lines) + "\r\n"


def generate_detox_markdown_report(
    st_prof: ScreenTimeProfile,
    prediction: dict[str, Any],
    impact: dict[str, Any],
    plan: list[dict[str, str]],
) -> str:
    """Create a clean downloadable Markdown summary of the user's Screen Time & Detox Plan."""
    lines = [
        "# Kişisel Dijital Denge & 7 Günlük Detoks Raporu",
        "",
        f"- **Dijital Pil Skoru:** {impact['digital_battery_score']:.1f} / 100",
        f"- **XGBoost Yüksek Yorgunluk Riski:** %{prediction['risk_probability_pct']:.1f} ({prediction['risk_band']['label']})",
        f"- **Tahmini Dijital Yorgunluk Skoru:** {prediction['predicted_fatigue_score']:.2f} / 5.0",
        f"- **K-Means Davranış Personası:** {prediction['persona']['persona_name']}",
        f"- **Günlük Sosyal Medya Süresi:** {impact['daily_hours_int']} saat {impact['daily_minutes_rem']} dk (Yılda **{impact['annual_full_days']:.1f} tam gün**)",
        f"- **Geri Kazanılabilir Süre Potansiyeli:** Günde **{impact['reclaimable_hours_day']:.1f} saat** (Yılda ~{impact['books_per_year']} kitap veya {impact['workouts_per_year']} antrenman)",
        "",
        "## 7 Günlük Kişisel Detoks Planınız",
        "",
    ]
    for step in plan:
        lines.append(f"### {step['day']} — {step['title']} ({step['focus']})")
        lines.append(f"- **Adım:** {step['task']}")
        lines.append(f"- **Beklenen Etki:** {step['impact']}")
        lines.append("")

    lines.append("---")
    lines.append("*DijitalYorgunluk · XGBoost & CRISP-DM Veri Madenciliği Uygulaması (Bilgilendirme amaçlıdır, tıbbi tanı yerine geçmez).*")
    return "\n".join(lines)
