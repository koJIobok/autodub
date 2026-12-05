"""Deterministic translation checks."""

import pytest

from core.review.checks import HIGH, LOW, MEDIUM, NONE, check_line, target_is_cyrillic

TERMS = [{"src": "neural network", "tgt": "нейросеть", "note": ""}]

# Reading speed is a per-language config value; pin it so the threshold tests
# assert on the logic rather than on whatever target language config names.
CPS_LIMIT = 20.0


@pytest.fixture(autouse=True)
def _fixed_reading_speed(monkeypatch):
    monkeypatch.setattr("core.review.checks.max_cps", lambda *a, **k: CPS_LIMIT)


def check(source, translation, duration=4.0, terms=TERMS, cyrillic=True, ratio=1.6):
    return check_line(source, translation, duration, terms, cyrillic, ratio)


def test_clean_line_reports_nothing():
    severity, issues = check("The cat sat on the mat.", "Кот сидел на коврике.")

    assert severity == NONE
    assert issues == []


def test_empty_translation_is_critical():
    severity, issues = check("Something was said.", "   ")

    assert severity == HIGH
    assert "пуст" in issues[0]


def test_untranslated_line_is_caught():
    severity, issues = check("The quick brown fox", "The quick brown fox")

    assert severity == HIGH
    assert any("не переведена" in issue for issue in issues)


def test_a_short_identical_token_is_not_treated_as_untranslated():
    # Proper nouns and interjections legitimately survive unchanged.
    severity, _ = check("OK", "OK")

    assert severity == NONE


def test_dropped_number_is_critical():
    severity, issues = check(
        "We shipped 1500 units in 2024.", "Мы отгрузили партию в 2024 году."
    )

    assert severity == HIGH
    assert any("1500" in issue for issue in issues)


def test_locale_specific_digit_grouping_is_not_a_false_positive():
    severity, issues = check("It costs 1,500 dollars.", "Это стоит 1.500 долларов.")

    assert not any("числ" in issue for issue in issues)
    assert severity == NONE


def test_glossary_violation_is_flagged():
    severity, issues = check(
        "The neural network learns.", "Нейронная сеть обучается."
    )

    assert severity == MEDIUM
    assert any("нейросеть" in issue for issue in issues)


def test_untranslated_latin_is_a_soft_warning():
    severity, issues = check("It runs on a backend.", "Он работает на backend.")

    assert severity == LOW
    assert any("латиница" in issue for issue in issues)


def test_glossary_terms_kept_in_latin_are_allowed():
    terms = [{"src": "Python", "tgt": "Python", "note": ""}]
    severity, issues = check_line(
        "Written in Python.", "Написано на Python.", 4.0, terms, True, 1.6
    )

    assert not any("латиница" in issue for issue in issues)


def test_a_line_that_cannot_be_read_in_its_slot_is_critical():
    long_line = "Очень длинная реплика, которую невозможно произнести за это время. " * 3

    severity, issues = check("Short.", long_line, duration=1.0)

    assert severity == HIGH
    assert any("тайминг" in issue for issue in issues)


def test_a_merely_dense_line_is_a_medium_warning():
    # ~24 characters per second against a default limit of 20.
    severity, issues = check("Short.", "х" * 48, duration=2.0)

    assert severity == MEDIUM
    assert any("плотная" in issue for issue in issues)


@pytest.mark.parametrize(
    "language,expected",
    [
        ("Русский", True),
        ("Russian", True),
        ("українська", True),
        ("简体中文", False),
        ("English", False),
    ],
)
def test_cyrillic_target_detection(language, expected):
    assert target_is_cyrillic(language) is expected
