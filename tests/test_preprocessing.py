from spam_model_export.preprocessing import clean_text, extract_features
from backend.schemas import EmailInput


def test_training_subject_body_format():
    assert EmailInput(subject="  Project", body="notes  ").text == "Project notes"


def test_tokenization():
    assert clean_text("<b>Hi</b> ＄42! &amp; test@example.invalid https://example.invalid") == (
        "hi currencytoken numbertoken emailtoken urltoken"
    )


def test_raw_features():
    text = "BUY $12! x@y.io https://example.invalid"
    assert extract_features(text) == {
        "char_count": len(text), "word_count": 4, "url_count": 1, "email_count": 1,
        "digit_count": 2, "special_char_count": 8, "uppercase_ratio": 3 / len(text),
        "exclamation_count": 1, "currency_count": 1,
    }
    assert not any(extract_features("").values())
