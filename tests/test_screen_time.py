"""Unit tests for Screen Time connector, CSV/JSON parsing, life-impact math, and Detox exports."""

import json

from src.predictor import DigitalFatigueEngine
from src.screen_time import (
    ScreenTimeProfile,
    build_daily_rhythm_spectrum,
    build_seven_day_detox_plan,
    compute_life_impact_metrics,
    generate_detox_ics,
    generate_detox_markdown_report,
    generate_sample_screen_time_csv,
    parse_screen_time_upload,
    screen_time_to_user_profile,
)


def test_parse_sample_csv_and_json_screen_time():
    csv_bytes = generate_sample_screen_time_csv().encode("utf-8")
    prof_csv = parse_screen_time_upload(csv_bytes, "my_screen_time.csv")
    assert prof_csv.total_daily_minutes == 240
    assert prof_csv.app_minutes["Instagram"] == 90
    assert prof_csv.app_minutes["TikTok"] == 60
    assert prof_csv.daily_pickups == 78

    json_payload = json.dumps(
        {
            "apps": {"Instagram": 100, "TikTok": 50, "X": 20},
            "daily_pickups": 65,
            "daily_notifications": 80,
            "late_night_minutes": 35,
        }
    ).encode("utf-8")
    prof_json = parse_screen_time_upload(json_payload, "export.json")
    assert prof_json.app_minutes["Instagram"] == 100
    assert prof_json.app_minutes["Twitter"] == 20
    assert prof_json.total_daily_minutes == 170


def test_screen_time_end_to_end_life_impact_and_exports():
    engine = DigitalFatigueEngine()
    st_prof = ScreenTimeProfile(
        app_minutes={"Instagram": 120, "TikTok": 90, "YouTube": 60, "Discord": 30},
        daily_pickups=95,
        daily_notifications=110,
        late_night_minutes=60,
    )
    user_prof = screen_time_to_user_profile(st_prof, age=21)
    pred = engine.predict(user_prof, engine_mode="xgboost")
    impact = compute_life_impact_metrics(st_prof, pred)
    spectrum = build_daily_rhythm_spectrum(st_prof)
    plan = build_seven_day_detox_plan(st_prof, pred)
    ics = generate_detox_ics(focus_hour=10, wind_down_hour=23, top_app="Instagram")
    md = generate_detox_markdown_report(st_prof, pred, impact, plan)

    assert impact["daily_hours"] == 5.0
    assert impact["annual_full_days"] > 70.0
    assert 5.0 <= impact["digital_battery_score"] <= 98.0
    assert len(spectrum["values"]) == 48
    assert len(plan) == 7
    assert "BEGIN:VCALENDAR" in ics and "RRULE:FREQ=DAILY;COUNT=7" in ics
    assert "7 Günlük Kişisel Detoks Planınız" in md
