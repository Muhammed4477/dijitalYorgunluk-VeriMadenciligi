"""Centralized configuration, file paths, and column mappings."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODELS_DIR = PROJECT_ROOT / "models"

RAW_DATA_PATH = DATA_RAW_DIR / "smmh.csv"
CLEAN_DATA_PATH = DATA_PROCESSED_DIR / "smmh_clean.csv"
EDA_SUMMARY_PATH = REPORTS_DIR / "eda_summary.json"

RANDOM_STATE = 42

# Exact mapping from raw Google Forms survey headers to clean snake_case names
RAW_TO_CLEAN_COLUMNS = {
    "Timestamp": "timestamp",
    "1. What is your age?": "age",
    "2. Gender": "gender",
    "3. Relationship Status": "relationship_status",
    "4. Occupation Status": "occupation_status",
    "5. What type of organizations are you affiliated with?": "organization_type",
    "6. Do you use social media?": "uses_social_media",
    "7. What social media platforms do you commonly use?": "platforms",
    "8. What is the average time you spend on social media every day?": "daily_usage_band",
    "9. How often do you find yourself using Social media without a specific purpose?": "purposeless_use",
    "10. How often do you get distracted by Social media when you are busy doing something?": "distracted_while_busy",
    "11. Do you feel restless if you haven't used Social media in a while?": "restless_without_sm",
    "12. On a scale of 1 to 5, how easily distracted are you?": "easily_distracted",
    "13. On a scale of 1 to 5, how much are you bothered by worries?": "bothered_by_worries",
    "14. Do you find it difficult to concentrate on things?": "concentration_difficulty",
    "15. On a scale of 1-5, how often do you compare yourself to other successful people through the use of social media?": "social_comparison_freq",
    "16. Following the previous question, how do you feel about these comparisons, generally speaking?": "social_comparison_feeling",
    "17. How often do you look to seek validation from features of social media?": "validation_seeking",
    "18. How often do you feel depressed or down?": "depressed_or_down",
    "19. On a scale of 1 to 5, how frequently does your interest in daily activities fluctuate?": "interest_fluctuation",
    "20. On a scale of 1 to 5, how often do you face issues regarding sleep?": "sleep_issues",
}

# Ordered mapping for daily social media usage duration
DAILY_USAGE_ORDER = [
    "Less than an Hour",
    "Between 1 and 2 hours",
    "Between 2 and 3 hours",
    "Between 3 and 4 hours",
    "Between 4 and 5 hours",
    "More than 5 hours",
]

DAILY_USAGE_TO_HOURS = {
    "Less than an Hour": 0.5,
    "Between 1 and 2 hours": 1.5,
    "Between 2 and 3 hours": 2.5,
    "Between 3 and 4 hours": 3.5,
    "Between 4 and 5 hours": 4.5,
    "More than 5 hours": 6.0,
}

# Behavioral / habit inputs (Likert 1-5)
HABIT_LIKERT_COLS = [
    "purposeless_use",
    "distracted_while_busy",
    "restless_without_sm",
    "social_comparison_freq",
    "social_comparison_feeling",
    "validation_seeking",
]

# Well-being / digital fatigue outcome indicators (Likert 1-5)
OUTCOME_LIKERT_COLS = [
    "easily_distracted",
    "bothered_by_worries",
    "concentration_difficulty",
    "depressed_or_down",
    "interest_fluctuation",
    "sleep_issues",
]

ALL_LIKERT_COLS = HABIT_LIKERT_COLS + OUTCOME_LIKERT_COLS

# Display labels (Turkish) for reports and plots
COL_LABELS_TR = {
    "age": "Yaş",
    "daily_usage_hours": "Günlük Süre (Saat)",
    "platform_count": "Platform Sayısı",
    "purposeless_use": "Amaçsız Gezinme",
    "distracted_while_busy": "Meşgulken Dikkat Dağılması",
    "restless_without_sm": "Kullanmayınca Huzursuzluk",
    "social_comparison_freq": "Sosyal Kıyaslama Sıklığı",
    "social_comparison_feeling": "Kıyaslama Duygu Etkisi",
    "validation_seeking": "Onay Arayışı",
    "easily_distracted": "Genel Dikkat Dağınıklığı",
    "bothered_by_worries": "Kaygı / Endişe Düzeyi",
    "concentration_difficulty": "Odaklanma Zorluğu",
    "depressed_or_down": "Çökkün / Depresif Hissetme",
    "interest_fluctuation": "İlgi Dalgalanması",
    "sleep_issues": "Uyku Sorunları",
    "digital_fatigue_score": "Dijital Yorgunluk Skoru",
}
