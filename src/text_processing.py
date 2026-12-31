import re


def normalize_text(text):
    text = text.lower().replace("’", "'")
    text = re.sub(r"\bca\s*n\s*'\s*t\b", "can not", text)
    text = re.sub(r"\bwo\s*n\s*'\s*t\b", "will not", text)
    text = re.sub(r"n\s*'\s*t\b", " not", text)
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)
    return " ".join(text.split())


def mark_negation(text):
    tokens = re.findall(r"\w+|[.!?,;:]", normalize_text(text))
    result = []
    negated = False

    for token in tokens:
        if token in {".", "!", "?", ",", ";", ":", "but", "however"}:
            negated = False
        if token in {"not", "never", "no"}:
            negated = True
        elif negated:
            token += "_neg"
        result.append(token)

    return " ".join(result)


def has_contrast(text):
    return bool(re.search(r"\b(but|however|although)\b", text, re.IGNORECASE))


def review_key(text):
    return " ".join(re.findall(r"(?u)\b\w\w+\b", mark_negation(text)))
