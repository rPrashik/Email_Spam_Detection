import re
import html
import unicodedata

def clean_text(text):

    text = html.unescape(str(text))

    text = unicodedata.normalize("NFKC", text)

    text = text.lower()

    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)

    # Preserve URL indicators
    text = re.sub(r"https?://\S+|www\.\S+", " urltoken ", text)

    # Preserve email address indicators
    text = re.sub(r"[\w.+-]+@[\w.-]+\.\w+", " emailtoken ", text)

    # Preserve currency indicators
    text = re.sub(r"[$€£₹]", " currencytoken ", text)

    # Preserve numerical indicators
    text = re.sub(r"\d+", " numbertoken ", text)

    # Remove remaining special characters
    text = re.sub(r"[^\w\s]", " ", text)

    # Remove extra whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def extract_features(text):

    return {
        "char_count": len(text),
        "word_count": len(text.split()),
        "url_count": len(re.findall(
            r"https?://\S+|www\.\S+", text, re.I)),
        "email_count": len(re.findall(
            r"[\w.+-]+@[\w.-]+\.\w+", text)),
        "digit_count": sum(c.isdigit() for c in text),
        "special_char_count": sum(
            not c.isalnum() and not c.isspace()
            for c in text
        ),
        "uppercase_ratio": sum(
            c.isupper() for c in text
        ) / max(len(text), 1),
        "exclamation_count": text.count("!"),
        "currency_count": len(re.findall(
            r"[$€£₹]", text))
    }
