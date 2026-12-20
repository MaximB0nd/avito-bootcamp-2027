import re


PRICE_WORDS = re.compile(
    r'\d|\b(?:один|одна|одно|одну|два|две|двух|двумя|три|трёх|трех|'
    r'четыре|четырех|четырёх|пять\w*|шест\w*|сем\w*|восем\w*|девят\w*|'
    r'десят\w*|двадцат\w*|тридцат\w*|сорок\w*|пятьдесят\w*|шестьдесят\w*|'
    r'семьдесят\w*|восемьдесят\w*|сто|сот\w*|двести|триста|четыреста|'
    r'тысяч\w*|миллион\w*|миллиард\w*|полмиллион\w*|полтора|полторы)\b',
    re.IGNORECASE
)


def looks_like_price(text):
    return bool(PRICE_WORDS.search(text))


PRICE_RANGE = re.compile(
    r"^(\d+(?:[.,]\d+)?)\s*[-–—]\s*(\d+(?:[.,]\d+)?)([^\d\n]*)$"
)


def upper_range_price(text):
    match = PRICE_RANGE.fullmatch(text)

    if match is None:
        return text

    start = float(match.group(1).replace(",", "."))
    end = float(match.group(2).replace(",", "."))

    if end >= start:
        return (match.group(2) + match.group(3)).rstrip()

    return text
