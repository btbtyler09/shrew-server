"""Find each number, date and identifier of a summary in the text of a document.

    from values_in_document import check_summary
    for f in check_summary(summary, document):
        f.text, f.start, f.end        the value and its place in the summary
        f.kind                        number, money, share, date, time or identifier
        f.answer                      'stands', 'does not stand' or 'not clear'
        f.doc_start, f.doc_end        the place in the document, or None
        f.reason                      one sentence

Standard library only, no language model. The answer says if the document states the
value. It does not say if the sentence around the value is true: a right number for the
wrong thing "stands".

In a blind count with 150 pairs of a summary and a document, 61 of 64 wrong values were
found, and 30 of 764 right ones were called wrong. So "does not stand" is a reason to look
again, and no reason to throw a sentence away. The usual causes of a wrong alarm are signs
of LaTeX, a unit that stands only in a picture or on another page, and a name of a unit that
is not known here. A number alone in a cell of an HTML table has the unit of the heading of
that table. After this rule was added, the count was not made again. Replace "~" by a space in the document first. The rules are for English text.

The time grows in step with the length of the document. Every look around one place
reads a fixed number of characters, and the LIMITS below stop the number of looks.
"""
import re
from bisect import bisect_right
from functools import lru_cache
from typing import NamedTuple, Optional

STANDS, NO, UNCLEAR = "stands", "does not stand", "not clear"

# LIMITS
MAX_FIGURES = 40          # characters of one number; a longer row of figures is no value
MAX_LOOKS_ONE = 4000      # looks at places with the same number for one summary value
MAX_LOOKS_ALL = 120000    # looks at places in one document
MAX_PLACES = 40           # places with a match that are compared to find the best one
MAX_ID = 60               # characters of one identifier
MAX_SUMMARY = 20000       # characters of a summary


class Finding(NamedTuple):
    text: str
    start: int
    end: int
    kind: str
    answer: str
    doc_start: Optional[int]
    doc_end: Optional[int]
    reason: str


# ---------------------------------------------------------------------------
# 1. One way of writing for signs that mean the same. The length stays the same,
#    so each place in the new text is the place in the original text.
# ---------------------------------------------------------------------------
_SAME = {}
for _group, _to in (
    ("−–—‒―‐‑﹣－", "-"), ("×✕✖⨯", "×"), ("·⋅∙•‧", "·"), ("∗＊", "*"), ("’‘′´`ʹ", "'"),
    ("”“″〃ʺ", '"'), ("⁄∕", "/"), ("º˚", "°"), ("μ", "µ"),
    ("\u00a0\u202f\u2009\u2007\u2008\u200a", "\u00a0"),
    ("（", "("), ("）", ")"), ("＝", "="), ("％", "%"), ("＋", "+"),
    ("\r\f\v\u2028\u2029\u0085", "\n"), ("≃≅∼", "≈"),
):
    for _c in _group:
        _SAME[ord(_c)] = _to
for _n in range(10):
    _SAME[0xFF10 + _n] = str(_n)
    _SAME[0x2080 + _n] = str(_n)          # lowered figures: H₂O
_NO_WIDTH = "\u200b\u200c\u200d\u2060\ufeff\u00ad"
_SUP = "⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺"
_SUP_TO = str.maketrans(_SUP, "0123456789-+")


# "Decem-" and "ber" on the next line are one word; "twenty-" and "five" stay as they are.
_LEFT_OUT = re.compile(r"[%s]+|(?<=[a-z][a-z])(?<!ty)-[ \t]?\n[ \t]{0,40}(?=[a-z]{2})" % _NO_WIDTH)


class _Places:
    """The places of the original text for a text in which some pieces are left out."""

    def __init__(self, pieces):
        self.new, self.old = [p[0] for p in pieces], [p[1] for p in pieces]

    def __getitem__(self, i):
        k = bisect_right(self.new, i) - 1
        return self.old[k] + i - self.new[k]


def _simplify(text):
    """The text with one way of writing, and the old places if pieces were left out."""
    new = text.replace("\r\n", " \n").translate(_SAME)
    out, pieces, start, size = [], [], 0, 0
    for m in _LEFT_OUT.finditer(new):
        out.append(new[start:m.start()])
        pieces.append((size, start))
        size += m.start() - start
        start = m.end()
    if not out:
        return new, None
    pieces.append((size, start))
    return "".join(out) + new[start:], _Places(pieces)


# ---------------------------------------------------------------------------
# 2. Units: a size and base units. Mass and force are one kind here, because
#    texts use "pounds" and "kilograms" for both.
# ---------------------------------------------------------------------------
_G = 9.80665
_LB = 4.4482216152605
_ATOMS = {}


def _unit(names, size, **base):
    for name in names.split("|"):
        _ATOMS[name] = (float(size), base)


_unit("m|meter|meters|metre|metres|Meter", 1, m=1)
_unit("km|kilometer|kilometers|kilometre|kilometres|kms", 1000, m=1)
_unit("cm|centimeter|centimeters|centimetre|centimetres", .01, m=1)
_unit("mm|millimeter|millimeters|millimetre|millimetres", .001, m=1)
_unit("µm|um|micron|microns|micrometer|micrometers|micrometre|micrometres|Mikron", 1e-6, m=1)
_unit("nm|nanometer|nanometers|nanometre|nanometres", 1e-9, m=1)
_unit('in|in.|inch|inches|"|ins', .0254, m=1)
_unit("ft|ft.|feet|foot|'", .3048, m=1)
_unit("yd|yds|yard|yards", .9144, m=1)
_unit("mi|mi.|mile|miles", 1609.344, m=1)
_unit("nmi|NM|nautical mile|nautical miles", 1852, m=1)
_unit("mil|mils", 2.54e-5, m=1)
_unit("acre|acres|ac", 4046.8564224, m=2)
_unit("ha|hectare|hectares", 10000, m=2)
_unit("sf|SF|sqft", .09290304, m=2)
_unit("cy|CY", .764554857984, m=3)
_unit("L|l|liter|liters|litre|litres|Liter|Ltr", .001, m=3)
_unit("mL|ml|milliliter|milliliters|millilitre|millilitres|cc", 1e-6, m=3)
_unit("µL|microliter|microliters", 1e-9, m=3)
_unit("gal|gal.|gallon|gallons|gals", .003785411784, m=3)
_unit("qt|quart|quarts", .000946352946, m=3)
_unit("pint|pints", .000473176473, m=3)
_unit("bbl|barrel|barrels", .158987294928, m=3)
_unit("bushel|bushels|bu", 1, bushel=1)
_unit("cf|CF|cuft", .028316846592, m=3)
_unit("g|gram|grams|gm", _G / 1000, N=1)
_unit("kg|kilogram|kilograms|kgs|kilo|kilos|kgf|Kg|KG", _G, N=1)
_unit("mg|milligram|milligrams", _G / 1e6, N=1)
_unit("µg|ug|microgram|micrograms|mcg", _G / 1e9, N=1)
_unit("t|tonne|tonnes|metric ton|metric tons|Tonnen", _G * 1000, N=1)
_unit("lb|lbs|lbf|lb.|lbs.|LB|LBS|lbm|#|pound|pounds|Pfund", _LB, N=1)
_unit("kip|kips", _LB * 1000, N=1)
_unit("ton|tons|short ton|short tons", _LB * 2000, N=1)
_unit("long ton|long tons", _LB * 2240, N=1)
_unit("oz|ounce|ounces", _LB / 16, N=1)
_unit("N|newton|newtons", 1, N=1)
_unit("kN|kilonewton|kilonewtons", 1e3, N=1)
_unit("MN", 1e6, N=1)
_unit("daN", 10, N=1)
_unit("Pa|pascal|pascals", 1, N=1, m=-2)
_unit("kPa|kilopascal|kilopascals|KPa", 1e3, N=1, m=-2)
_unit("MPa|Mpa|megapascal|megapascals", 1e6, N=1, m=-2)
_unit("GPa", 1e9, N=1, m=-2)
_unit("hPa|mbar|millibar|millibars|mb", 100, N=1, m=-2)
_unit("bar|bars|barg|bara", 1e5, N=1, m=-2)
_unit("atm|atmosphere|atmospheres", 101325, N=1, m=-2)
_unit("psi|PSI|psig|psia|psid|PSIG|PSIA|Psi", 6894.757293168, N=1, m=-2)
_unit("ksi|KSI", 6894757.293168, N=1, m=-2)
_unit("psf|PSF|psfa", 47.88025898, N=1, m=-2)
_unit("mmHg|torr|Torr", 133.322387415, N=1, m=-2)
_unit("inHg", 3386.389, N=1, m=-2)
_unit("pcf|PCF", 157.087463, N=1, m=-3)
_unit("plf|PLF", 14.5939029, N=1, m=-1)
_unit("J|joule|joules", 1, N=1, m=1)
_unit("kJ|kilojoule|kilojoules", 1e3, N=1, m=1)
_unit("MJ|megajoule|megajoules", 1e6, N=1, m=1)
_unit("GJ", 1e9, N=1, m=1)
_unit("Nm", 1, N=1, m=1)
_unit("kNm", 1e3, N=1, m=1)
_unit("ftlb|ftlbs|lbft|lbfft", 1.3558179483, N=1, m=1)
_unit("Btu|BTU|btu|Btus|BTUs", 1055.05585262, N=1, m=1)
_unit("kBtu|kBTU|MBtu", 1055055.85262, N=1, m=1)
_unit("MMBtu|MMBTU|mmBtu", 1055055852.62, N=1, m=1)
_unit("therm|therms", 105505585.262, N=1, m=1)
_unit("quad|quads", 1055.05585262e15, N=1, m=1)
_unit("cal|calorie|calories", 4.184, N=1, m=1)
_unit("kcal", 4184, N=1, m=1)
_unit("Wh", 3600, N=1, m=1)
_unit("kWh|kwh|KWH|kilowatt-hour|kilowatt-hours|kilowatt hour|kilowatt hours", 3.6e6, N=1, m=1)
_unit("MWh|megawatt-hour|megawatt-hours|megawatt hour|megawatt hours", 3.6e9, N=1, m=1)
_unit("GWh|gigawatt-hour|gigawatt-hours|gigawatt hours", 3.6e12, N=1, m=1)
_unit("TWh|terawatt hours|terawatt-hours", 3.6e15, N=1, m=1)
_unit("W|watt|watts", 1, N=1, m=1, s=-1)
_unit("kW|KW|kilowatt|kilowatts", 1e3, N=1, m=1, s=-1)
_unit("MW|megawatt|megawatts|MWe|MWt", 1e6, N=1, m=1, s=-1)
_unit("GW|gigawatt|gigawatts", 1e9, N=1, m=1, s=-1)
_unit("mW|milliwatt|milliwatts", 1e-3, N=1, m=1, s=-1)
_unit("hp|HP|Hp|bhp|BHP|shp|horsepower", 745.69987158, N=1, m=1, s=-1)
_unit("s|sec|sec.|secs|second|seconds|Sekunden", 1, s=1)
_unit("ms|millisecond|milliseconds|msec", 1e-3, s=1)
_unit("µs|microsecond|microseconds|usec", 1e-6, s=1)
_unit("ns|nanosecond|nanoseconds", 1e-9, s=1)
_unit("min|min.|mins|minute|minutes|Minuten", 60, s=1)
_unit("h|hr|hrs|hr.|hrs.|hour|hours|HR|HRS|Std|Std.|Stunden|Stunde|heures|horas", 3600, s=1)
_unit("d|day|days|Tag|Tage|Tagen|jours|días|giorni", 86400, s=1)
_unit("wk|wks|week|weeks|Wochen|Woche|semaines|semanas", 604800, s=1)
_unit("month|months|mo|mos|Monat|Monate|Monaten|mois|meses", 2629800, s=1)
_unit("yr|yrs|yr.|year|years|Jahr|Jahre|Jahren|ans|años|anni", 31557600, s=1)
_unit("decade|decades", 315576000, s=1)
_unit("mph|MPH", .44704, m=1, s=-1)
_unit("kmh|kph", 1 / 3.6, m=1, s=-1)
_unit("kt|kts|knot|knots|kn|Kt|KT|KTS|KIAS|KCAS|KTAS", 1852 / 3600, m=1, s=-1)
_unit("fps|FPS", .3048, m=1, s=-1)
_unit("fpm|FPM", .3048 / 60, m=1, s=-1)
_unit("gpm|GPM", .003785411784 / 60, m=3, s=-1)
_unit("gph|GPH", .003785411784 / 3600, m=3, s=-1)
_unit("mgd|MGD", 3785.411784 / 86400, m=3, s=-1)
_unit("cfm|CFM|acfm|ACFM|scfm|SCFM", .028316846592 / 60, m=3, s=-1)
_unit("cfs|CFS", .028316846592, m=3, s=-1)
_unit("lps", .001, m=3, s=-1)
_unit("Hz|hertz|cps", 1, Hz=1)
_unit("kHz|kilohertz", 1e3, Hz=1)
_unit("MHz|megahertz|Mhz", 1e6, Hz=1)
_unit("GHz|gigahertz", 1e9, Hz=1)
_unit("rpm|RPM", 1, rpm=1)
_unit("V|volt|volts|Vac|VAC|VDC|Vdc|vac|vdc", 1, V=1)
_unit("kV|kilovolt|kilovolts|KV", 1e3, V=1)
_unit("mV|millivolt|millivolts", 1e-3, V=1)
_unit("A|amp|amps|ampere|amperes|Amps", 1, A=1)
_unit("mA|milliamp|milliamps|milliampere|milliamperes", 1e-3, A=1)
_unit("kA", 1e3, A=1)
_unit("Ah", 3600, A=1, s=1)
_unit("VA", 1, V=1, A=1)
_unit("kVA|KVA", 1e3, V=1, A=1)
_unit("MVA", 1e6, V=1, A=1)
_unit("ohm|ohms|Ω", 1, ohm=1)
_unit("kΩ", 1e3, ohm=1)
_unit("MΩ|megohm|megohms", 1e6, ohm=1)
_unit("S|siemens", 1, S=1)
_unit("mS", 1e-3, S=1)
_unit("µS", 1e-6, S=1)
_unit("dB|dBA|decibel|decibels", 1, dB=1)
_unit("ppm|parts per million", 1e-6, part=1)
_unit("ppb|parts per billion", 1e-9, part=1)
_unit("ppt|parts per trillion", 1e-12, part=1)
_unit("mol|mole|moles", 1, mol=1)
_unit("mmol", 1e-3, mol=1)
_unit("rad|radians", 1, rad=1)
_unit("Sv|sievert|sieverts", 1, Sv=1)
_unit("mSv", 1e-3, Sv=1)
_unit("µSv", 1e-6, Sv=1)
_unit("rem", .01, Sv=1)
_unit("mrem|millirem", 1e-5, Sv=1)
_unit("Ci|curie|curies", 3.7e10, Bq=1)
_unit("Bq|becquerel|becquerels", 1, Bq=1)
_unit("cP|centipoise", 1, cP=1)
_unit("cSt|centistokes", 1, cSt=1)
_unit("bit|bits", 1, bit=1)
_unit("byte|bytes", 8, bit=1)
_unit("kB|KB|kilobyte|kilobytes", 8e3, bit=1)
_unit("MB|megabyte|megabytes", 8e6, bit=1)
_unit("GB|gigabyte|gigabytes", 8e9, bit=1)
_unit("TB|terabyte|terabytes", 8e12, bit=1)
_unit("kbps", 1e3, bit=1, s=-1)
_unit("Mbps", 1e6, bit=1, s=-1)
_unit("Gbps", 1e9, bit=1, s=-1)
_unit("%|percent|pct|pct.|per cent|Prozent", 1, percent=1)
_unit("‰", .1, percent=1)
_unit("percentage point|percentage points|percentage-point|pp|Prozentpunkte", 1, points=1)
_unit("basis point|basis points|bp|bps", .01, points=1)
_unit("°|deg|deg.|degree|degrees|degs|Grad", 1, deg=1)
_unit("K|kelvin|kelvins|Kelvin", 1, T=1)
_unit("°C|℃|degC|Celsius|celsius|centigrade", 1, T=1, C=1)
_unit("°F|℉|degF|Fahrenheit|fahrenheit", 1, T=1, F=1)
_unit("°R|Rankine", 5 / 9, T=1)
_unit("dollar|dollars|Dollar|USD|US$|U.S. dollars|US dollars", 1, USD=1)
_unit("cent|cents|¢", .01, USD=1)
_unit("euro|euros|Euro|Euros|EUR|€", 1, EUR=1)
_unit("GBP|£|sterling", 1, GBP=1)
_unit("pence", .01, GBP=1)
_unit("yen|JPY|¥", 1, JPY=1)
_unit("franc|francs|CHF", 1, CHF=1)
_unit("NOK", 1, NOK=1)
_unit("SEK", 1, SEK=1)
_unit("DKK", 1, DKK=1)
_unit("PLN|zł", 1, PLN=1)
_unit("CZK", 1, CZK=1)
_unit("INR|₹|Rs|Rs.|rupees", 1, INR=1)
_unit("CNY|RMB|yuan", 1, CNY=1)
_unit("CAD|C$|Canadian dollars", 1, CAD=1)
_unit("AUD|A$|Australian dollars", 1, AUD=1)
_unit("NZD|NZ$", 1, NZD=1)
_unit("HKD|HK$", 1, HKD=1)
_unit("SGD|S$", 1, SGD=1)
_DOLLARS = {"USD", "CAD", "AUD", "NZD", "HKD", "SGD"}
_MONEY = _DOLLARS | {"EUR", "GBP", "JPY", "CHF", "NOK", "SEK", "DKK", "PLN", "CZK", "INR", "CNY"}
_ANY_CASE = {}
for _name, _u in _ATOMS.items():
    if len(_name) > 2:
        _ANY_CASE.setdefault(_name.lower(), _u)
for _name in ("FT", "IN", "KM", "CM", "KG", "YD", "MI", "OZ", "GM", "CC"):
    _ATOMS.setdefault(_name, _ATOMS[_name.lower()])
_ATOMS.setdefault("HZ", _ATOMS["Hz"])
_TWO_WORDS = re.compile("(?:%s)(?![A-Za-z])" % "|".join(
    re.escape(n).replace(r"\ ", r"\s{1,3}") for n in sorted((n for n in _ATOMS if " " in n or "-" in n), key=len, reverse=True)), re.I)
# Letters and words that are a unit only directly behind a number or in brackets.
_WEAK = set("""in m g t h d s l A V W N J K S L ' " # C F a mo ac bar bars cal min sec mil ton tons
    second seconds pound pounds month months year years day days cent cents quad rem part bit bits rad
    degree degrees deg yard yards bu cf cy mb pp nm NM mi gm kn ns ms Nm MN pint pints foot
    barrel barrels ans anni mois Tag euro mole Rs dollar minute kilo kilos hour week IN MI""".split())
_LONG_WEAK = {w for w in _WEAK if len(w) > 2}

_POWER = re.compile(r"\^\(?([-+]?\d)\)?|\*\*([-+]?\d)|([⁻⁺]?[¹²³⁴])|([234])(?![\d.,]\d|\d)(?![A-Za-z])|(-[123])(?![\d.,])|"
                    r"( squared)\b|( cubed)\b")
_ATOM = re.compile(r"(?:(?P<sq>(?:[Ss]quare|SQUARE|[Ss]q|SQ)\.?\s?)|(?P<cu>(?:[Cc]ubic|CUBIC|[Cc]u|CU)\.?\s?))?"
                   r"(?P<w>° ?[CFR](?![A-Za-z])|[Dd]eg(?:rees?|\.)?[ -][CFK](?![A-Za-z])|DEG(?:REES)?\.? [CFK](?![A-Za-z])|"
                   r"[°%‰\"'#€£¥₹¢℃℉]|(?:US|C|A|NZ|HK|S)\$|\$|[A-Za-zµΩñí]{1,16}\.?)")
_JOIN = re.compile(r"(?P<div>\s?/\s?|\s{1,3}(?:of\s[a-z]{3,12}(?:\s[a-z]{3,12})?\s{1,3})?per\s{1,3}|\s{1,2}an?\s(?=(?:year|month|day|week|hour|minute|second|barrel|gallon|"
                   r"square|ton|tonne|kilogram|pound|mile|foot|unit|kWh)\b))|(?P<mul>\s?[·*]\s?|-|\s)(?=[(A-Za-zµ°])")
_NOT_IN = re.compile(r"\s*(?:wide|long|thick|high|deep|tall|diameter|dia|pipe|bore|x\b|by\b|and\b|or\b|to\b|of water|"
                     r"w\.? ?[gc]|od\b|id\b|xt\b|yt\b|zt\b|hg\b|per\b|below|above|from|away|apart|cover|plate|bolts?\b|on\b|at\b|for\b|with\b|of\b|in\b|is\b|was\b|between|across|longer|shorter|wider)", re.I)
_DEGREES = re.compile(r"\s+(celsius|centigrade|fahrenheit|kelvin)\b", re.I)
_WATER = re.compile(r"\.?\s{0,3}(?:of\s)?(?:(w\.? ?[gc]\.?(?![A-Za-z])|water\b|H2O\b)|(Hg\b\.?|mercury\b))", re.I)
_UNIT_END = re.compile(r"\s?\((?:g|a|abs|gauge|gage)\)|\s(?:gauge|gage|absolute|CAS|TAS|IAS)\b|\s?(?:AC|DC)\b")


class U(NamedTuple):
    size: float
    base: tuple           # sorted (name, power)
    end: int
    top: float = 0.0      # the size of the first part: cents in "cents per kWh"


def _look_up(word):
    found = _ATOMS.get(word) or word.endswith(".") and _ATOMS.get(word[:-1])
    if found:
        return found
    w = word.rstrip(".").lower()
    return _ANY_CASE.get(w) if len(w) > 2 else None


def _atom(t, i):
    """(size, base, end, word) of one unit name at i, or None."""
    m = _TWO_WORDS.match(t, i)
    if m:
        size, base = _ANY_CASE[re.sub(r"\s+", " ", m.group().lower())]
        return size, base, m.end(), "two words"
    m = _ATOM.match(t, i)
    if not m:
        return None
    w, end = m.group("w"), m.end()
    if w[0] == "°" and len(w) > 1:
        w = "°" + w[-1]
    elif w[-1] in "CFK" and w[:3].lower() == "deg" and len(w) > 4:
        w = {"C": "°C", "F": "°F", "K": "K"}[w[-1]]
    elif w.lower().rstrip(".") in ("degree", "degrees", "deg") or w == "°":
        m2 = _DEGREES.match(t, end)
        if m2:
            w, end = m2.group(1).lower(), m2.end()
    elif w == "$":
        w = "USD"
    if len(w) > 1 and w[-1] == ".":
        if w.lower() not in ("in.", "ft.", "lb.", "lbs.", "mm.", "cm.", "gal.", "hr.", "sec."):
            end -= 1
        w = w[:-1]
    if t[end:end + 1].isalpha() and w[-1].isalpha() and w != "USD":
        return None
    found = _look_up(w)
    if not found:
        return None
    size, base = found
    p = 2 if m.group("sq") else 3 if m.group("cu") else 1
    if p > 1:
        if base != {"m": 1}:
            return None
        size, base = size ** p, {"m": p}
    return size, base, end, w


def _power(t, i, base):
    m = _POWER.match(t, i)
    if not m:
        return 1, i
    if m.group(4) and set(base) != {"m"}:
        return 1, i
    if m.group(5) and not (t[i - 1:i].isalpha() and set(base) <= {"m", "s"}):
        return 1, i
    if m.group(6) or m.group(7):
        return (2 if m.group(6) else 3), m.end()
    return int(m.group(1) or m.group(2) or (m.group(3) or "").translate(_SUP_TO) or m.group(4) or m.group(5)), m.end()


def _read_unit(t, i):
    """The unit that starts at i, or None."""
    first = _atom(t, i)
    if first is None:
        return None
    size, base, end, word = first
    base = dict(base)
    if word in ("in", "IN", "In") and t[end - 1] != "." and t[end:end + 1] in (" ", "\n"):
        nxt = t[end + 1:end + 14].lstrip()
        if nxt[:1].isalnum() and not _NOT_IN.match(t, end) and not nxt[:3].isupper():
            return None
    if word == "a" and re.compile(r"\s[a-z]{2}").match(t, end):
        return None
    p, end = _power(t, end, base)
    if p != 1:
        size, base = size ** p, {k: e * p for k, e in base.items()}
    top = size
    if base == {"m": 1}:
        m = _WATER.match(t, end)
        if m:
            return U(size * (9806.65 if m.group(1) else 133322.387), (("N", 1), ("m", -2)), m.end())
    for _ in range(5):
        m = _JOIN.match(t, end)
        if not m:
            break
        j, div = m.end(), bool(m.group("div"))
        joiner = m.group("mul") or ""
        bracket = t[j:j + 1] == "("
        if bracket:
            j += 1
        nxt = _atom(t, j)
        if nxt is None or joiner and not (set(nxt[1]) | set(base)) <= {"N", "m", "s", "A"}:
            break
        if joiner and not joiner.strip():          # "ft lb", "kip ft", "N m" and nothing else
            if nxt[3] == "in" and re.compile(r"\s\w").match(t, nxt[2]):
                break
            if not (set(base) == {"N"} and set(nxt[1]) == {"m"} and (len(nxt[3]) > 1 or word in ("N", "kN")) or
                    base == {"m": 1} and set(nxt[1]) == {"N"} and len(nxt[3]) > 1):
                break
        if joiner == "-" and not (("N" in base) != ("N" in nxt[1])):
            break
        s2, b2, e2 = nxt[0], dict(nxt[1]), nxt[2]
        q, e2 = _power(t, e2, b2)
        s2, b2 = s2 ** q, {k: e * q for k, e in b2.items()}
        for _ in range(4):                          # BTU/(hr sq ft)
            if not bracket or t[e2:e2 + 1] == ")":
                break
            more = _atom(t, re.compile(r"\s?[·*-]?\s?").match(t, e2).end())
            if more is None:
                break
            b3 = dict(more[1])
            q, e2 = _power(t, more[2], b3)
            s2 *= more[0] ** q
            for k, e in b3.items():
                b2[k] = b2.get(k, 0) + e * q
        if bracket and t[e2:e2 + 1] == ")":
            e2 += 1
        if div and b2 == base:                      # four weeks per year
            break
        sign = -1 if div else 1
        size *= s2 ** sign
        for k, e in b2.items():
            base[k] = base.get(k, 0) + sign * e
        end = e2
    m = _UNIT_END.match(t, end)
    if m:
        end = m.end()
    base = {k: e for k, e in base.items() if e}
    if base == {"s": -1}:                          # min⁻¹ of a turning machine
        size, base = size * 60, {"rpm": 1}
    if not base:
        return None
    return U(size, tuple(sorted(base.items())), end, top)


def _names(u):
    return {k for k, _ in u.base}


def _is_money(u):
    return bool(u) and bool(_names(u) & _MONEY)


def _is_share(u):
    return bool(u) and u.base == (("percent", 1),)


def _is_weak(w):
    w = re.split(r"[\s/·*]", w)[0].rstrip(".")
    return w in _WEAK or w.lower() in _LONG_WEAK or len(w) == 1 and w not in "%$€£¥°"


def _convert(x, a, b):
    """The number x in unit a as a number in unit b."""
    na, nb = _names(a), _names(b)
    if "T" in na and "T" in nb and a.base != b.base:
        kelvin = x + 273.15 if "C" in na else (x + 459.67) / 1.8 if "F" in na else x * a.size
        return kelvin - 273.15 if "C" in nb else kelvin * 1.8 - 459.67 if "F" in nb else kelvin / b.size
    return x * a.size / b.size


# ---------------------------------------------------------------------------
# 3. Numbers in figures and in words
# ---------------------------------------------------------------------------
class Reading(NamedTuple):
    value: float
    step: float           # the size of the last written place: 1 for "1,200", 0.01 for "1.25"
    figures: int          # written figures that count, with zeros at the end
    zeros: int            # zeros at the end of a whole number
    sure: bool            # False: comma or point can be read in two ways


def _reading(whole, decimals, sure=True):
    digits = (whole + decimals).lstrip("0")
    zeros = 0 if decimals else len(digits) - len(digits.rstrip("0"))
    return Reading(float((whole or "0") + "." + (decimals or "0")), 10.0 ** -len(decimals),
                   max(len(digits), 1), zeros, sure)


_GROUPS = re.compile(r"\d{1,3}(?:[,. ']\d{3})*$")


def _readings(token, style):
    """All fair readings of a number in figures. style: the decimal sign of the text, or None."""
    if len(token) > MAX_FIGURES:
        return ()
    if token.isdecimal():
        return (_reading(token, ""),)
    token = re.sub(r"\s+", " ", token)
    signs = [c for c in token if not c.isdecimal()]
    if len(set(signs)) == 1:
        s = signs[0]
        parts = token.split(s)
        groups = len(parts[0]) in (1, 2, 3) and all(len(p) == 3 for p in parts[1:]) and parts[0] != "0"
        joined = "".join(parts)
        if s in " '":
            return (_reading(joined, ""),) if groups else ()
        if len(signs) > 1:
            if groups or s == "," and len(parts[-1]) == 3 and all(len(p) == 2 for p in parts[1:-1]) and len(parts[0]) < 3:
                return (_reading(joined, ""),)     # 1,234,567 and 12,34,567
            return ()
        if parts[0] == "" or not groups:
            return (_reading(parts[0], parts[1]),)
        thousand, decimal = _reading(joined, ""), _reading(parts[0], parts[1])
        if s == ",":
            if style == ",":
                return (decimal, thousand._replace(sure=False))
            return (thousand,) if style == "." else (thousand, decimal._replace(sure=False))
        if style == ",":
            return (thousand, decimal._replace(sure=False))
        return (decimal,) if style == "." else (decimal, thousand._replace(sure=False))
    last = signs[-1]
    if signs.count(last) != 1 or last in " '":
        return ()
    whole, decimals = token.rsplit(last, 1)
    if not _GROUPS.match(whole):
        return ()
    return (_reading(re.sub(r"\D", "", whole), decimals),)


_COMMA = re.compile(r"(?<![\d.,])(?:\d{1,3}(?:\.\d{3})+,\d+|\d{1,12},(?:\d{1,2}|\d{4,9})|\d{1,3}(?:\.\d{3}){2,})(?![\d,]|\.\d|, ?\d)")
_POINT = re.compile(r"(?<![\d.,])(?:\d{1,3}(?:,\d{3})+\.\d+|\d{1,3}(?:,\d{3}){2,}|\d{0,12}\.(?:\d{1,2}|\d{4,9}))(?![\d.]|,\d)")


def _decimal_sign(t):
    """'.' or ',' if the numbers of the text show which one they use, else None."""
    comma = sum(1 for _ in _COMMA.finditer(t, 0, 400000))
    point = sum(1 for _ in _POINT.finditer(t, 0, 400000))
    return "," if comma > 2 * point else "." if point > 2 * comma else None


_ONES = {w: i for i, w in enumerate("""zero one two three four five six seven eight nine ten eleven twelve
    thirteen fourteen fifteen sixteen seventeen eighteen nineteen""".split())}
_TENS = {w: 10 * i for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)}
_BIG = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12}
_OTHER_WORDS = {"zwei": 2, "drei": 3, "vier": 4, "fünf": 5, "sechs": 6, "sieben": 7, "acht": 8, "neun": 9,
                "zehn": 10, "elf": 11, "zwölf": 12, "deux": 2, "trois": 3, "quatre": 4, "cinq": 5, "sept": 7,
                "huit": 8, "neuf": 9, "dix": 10, "dos": 2, "tres": 3, "cuatro": 4, "cinco": 5, "seis": 6,
                "siete": 7, "ocho": 8, "nueve": 9, "diez": 10, "due": 2, "tre": 3, "quattro": 4, "cinque": 5}
_PARTS = {"half": 2, "halves": 2, "third": 3, "quarter": 4, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7,
          "eighth": 8, "ninth": 9, "tenth": 10, "twelfth": 12, "twentieth": 20, "sixteenth": 16, "hundredth": 100}
_PARTS.update({k + "s": v for k, v in list(_PARTS.items()) if k not in ("half", "halves")})
_UNITW = "|".join(sorted(list(_ONES) + list(_TENS), key=len, reverse=True))
_WORDNUM = re.compile(
    r"(?<![A-Za-z\d])(?:(?:an?|half\san?|(?:%s))(?=[\s-]{1,3}(?:hundred|thousand|million|billion|trillion|dozen)\b)|half\s(?=dozen)|(?:%s))"
    r"(?:(?:[ ]{1,3}|[ ]?\n[ \t]{0,40}|-\s?)(?:and\s{1,3}(?!an?\s(?:half|quarter|third)|(?:one|two|three)[\s-](?:half|quarter|third)))?"
    r"(?:%s|hundred|thousand|million|billion|trillion|dozen)(?![A-Za-z])){0,12}(?![A-Za-z])"
    % (_UNITW, _UNITW, _UNITW), re.I)
_OTHERWORD = re.compile(r"(?<![A-Za-zäöüé\d])(?:%s)(?![A-Za-zäöüßé])" % "|".join(_OTHER_WORDS), re.I)
_FRACTION = re.compile(
    r"(?<![A-Za-z\d-])(?:(?P<n>an?|one|two|three|four|five|six|seven|eight|nine)[\s-]{1,3})?"
    r"(?P<d>%s)(?![A-Za-z])(?!-(?:life|time|way|hearted|scale|size|hourly|thousandths))" % "|".join(sorted(_PARTS, key=len, reverse=True)), re.I)
_AND_PART = re.compile(r"\s{1,3}and\s{1,3}(?P<n>an?|one|two|three)[\s-]{1,3}(?P<d>half|thirds?|quarters?|fourths?|fifths?|eighths?)\b", re.I)
_SCALE_SIZE = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12, "mln": 1e6, "mio": 1e6, "mrd": 1e9, "bn": 1e9,
               "millionen": 1e6, "milliarden": 1e9, "millions": 1e6, "billions": 1e9, "tausend": 1e3, "hundred": 100, "dozen": 12,
               "hundred thousand": 1e5, "hundred million": 1e8, "hundredths": .01, "thousandths": 1e-3, "millionths": 1e-6}
_SCALE = re.compile(r"[\s-]{0,3}(?P<w>hundred\sthousand|hundred\smillion|ten-thousandths|%s)\b(?:(?<=mio)\.|(?<=mrd)\.)?" % "|".join(
    sorted((k for k in _SCALE_SIZE if " " not in k), key=len, reverse=True)), re.I)
_LETTER_SCALE = {"k": 1e3, "K": 1e3, "M": 1e6, "MM": 1e6, "m": 1e6, "mn": 1e6, "B": 1e9, "bn": 1e9, "BN": 1e9}


def _scale_at(t, i):
    m = _SCALE.match(t, i)
    if not m:
        return None, i
    w = re.sub(r"\s+", " ", m.group("w").lower())
    return 1e-4 if w == "ten-thousandths" else _SCALE_SIZE[w], m.end()


def _word_value(text):
    """The number of "two hundred and five thousand", "a dozen", "half a million"."""
    words = re.findall(r"[a-z]+", text.lower())
    total, part, i = 0.0, 0.0, 0
    if words[0] == "half":
        part, i = .5, 2 if words[1:2] and words[1] in ("a", "an") else 1
    for w in words[i:]:
        if w in ("a", "an"):
            part += 1
        elif w == "and":
            continue
        elif w in _ONES:
            if part % 100 and (part % 100 not in _TENS.values() or _ONES[w] > 9):
                return None                        # "two three"
            part += _ONES[w]
        elif w in _TENS:
            if part % 100:
                return None
            part += _TENS[w]
        elif w == "hundred":
            part = (part or 1) * 100
        elif w == "dozen":
            part = (part or 1) * 12
        else:
            total += (part or 1) * _BIG[w]
            part = 0.0
    return total + part


def _word_reading(x, part):
    if part or x != int(x):
        return Reading(x, 1e-6, 6, 0, True)
    s = "%d" % x
    return Reading(x, 1.0, len(s), len(s) - len(s.rstrip("0")) if x else 0, True)


def _and_part(t, i):
    """(0.5, end) for " and a half"."""
    p = _AND_PART.match(t, i)
    if not p:
        return 0.0, i
    return {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3}[p.group("n").lower()] / _PARTS[p.group("d").lower()], p.end()


def _fraction_at(t, m):
    """(value, start, end) of a fraction in words, or None for an order word or a quarter of a year."""
    n, d = (m.group("n") or "").lower(), m.group("d").lower()
    before = t[max(0, m.start() - 14):m.start()].lower()
    if re.search(r"\band\s{1,3}$", before) and n and re.search(r"(?:\d|[a-z]{3})\s{1,3}and\s{1,3}$", before) and d in ("half", "quarter", "third"):
        if re.search(r"(?:%s|\d)\s{1,3}and\s{1,3}$" % _UNITW, before):
            return None                            # "two and a half"
    if d in ("half", "halves"):
        if not n and re.search(r"(?:first|second|other|latter|last|and a|and one)[\s-]$", before) and not re.compile(r"[\s-](?:hour|mile|minute|second)\b").match(t, m.end()):
            return None
        if re.compile(r"[\s-](?:million|billion|thousand|dozen|an?\s(?:million|billion|dozen|thousand|hundred))\b", re.I).match(t, m.end()):
            return None
        if not n and re.search(r"(?:the|this|each|its|top|bottom|upper|lower|left|right|front|rear|northern|southern|eastern|western)\s$", before) \
                and not re.compile(r"[\s-](?:of|the|an?|its|hour|mile|inch|second|minute|met(?:er|re)|kilomet(?:er|re)|ton|dozen)s?\b").match(t, m.end()):
            return None
    elif not n:
        return None
    if d in ("quarter", "quarters") and re.compile(r"\s(?:of\s(?:the\s)?(?:FY|fiscal|\d{4})|\d{4})").match(t, m.end()):
        return None
    if n in ("a", "an") and d not in ("half", "quarter") and not re.compile(r"\s(?:of|the|as|to|less|more|and|or|in|were|was|are|is|had|have|said|done|complete|completed|finished|full|empty|over)\b|\s?[,.;)]|-").match(t, m.end()) \
            and not re.search(r"(?:about|around|nearly|almost|roughly|over|than|only|some|approximately|by|least)\s$", before):
        return None                                # "a third pump"
    top, bottom = 1 if n in ("", "a", "an") else _ONES[n], _PARTS[d]
    return (top / bottom, m.start(), m.end()) if top < bottom else None


# One number in figures. A longer row of figures is read as one piece and then left out.
_SCI = re.compile(
    r"(?<![\w.,])(?P<m>\d{1,12}(?:[.,]\d{1,12})?|[.,]\d{1,12})"
    r"(?:\s{0,2}[x×*·]\s{0,2}10\s?(?:\^\s?\(?(?P<a>[-+]?\d{1,3})\)?|\*\*\s?(?P<b>[-+]?\d{1,3})|(?P<c>[%s]{1,4})|(?P<l>-?\d{1,2})(?![\d.,]))"
    r"|\s?[EeD]\s?(?P<e>[-+]?\d{1,3})(?![\w.])|(?<=\d\d\d)(?P<f>[-+]\d\d)(?![\w.,-]))" % _SUP)
_NUM = re.compile(r"(?:(?<![\w.,])[.,])?\d+(?:[.,']\d+)*")
_SPACED = re.compile(r"(?<![\d.,'])\d{1,3}(?:[ \u00a0]\d{3}){1,5}(?!\d)(?:[.,]\d{1,6}(?!\d))?")
_CUT = re.compile(r"(?<![\d.,'])\d{1,3}(?:[,.]\d{3}){0,4}(?:[,.][ \t]{0,40}\n[ \t]{0,40}\d{3}|[ \t]{0,40}\n[ \t]{0,40}[,.]\d{3})(?:[,.]\d{3}){0,3}(?!\d)(?:[.,]\d{1,4}(?!\d))?"
                  r"|(?<![\d.,'])\d{1,6}[.,][ \t]{0,40}\n[ \t]{0,40}\d{1,6}(?![\d.,]\d|\d)")
_VULGAR = {"½": (1, 2), "¼": (1, 4), "¾": (3, 4), "⅓": (1, 3), "⅔": (2, 3), "⅛": (1, 8), "⅜": (3, 8), "⅝": (5, 8),
           "⅞": (7, 8), "⅕": (1, 5), "⅖": (2, 5), "⅗": (3, 5), "⅘": (4, 5), "⅙": (1, 6), "⅚": (5, 6)}
_V = "".join(_VULGAR)
_MIXED = re.compile(r"(?<![\w.,/])(?:(?P<w>\d{1,4})(?:[ \u00a0-]{1,2}|(?=[%s])))?"
                    r"(?:(?P<n>\d{1,2})/(?P<d>2|3|4|5|6|8|10|12|16|32|64)(?![\d/]|[.,]\d)|(?P<v>[%s]))" % (_V, _V))
_FEET_IN = re.compile(r"(?<![\w.,/])(\d{1,5})(?:'|\s?ft\.?|\s?feet)[\s,-]{0,3}(\d{1,2}(?:\.\d{1,6})?)(?:[\s-](\d{1,2})/(\d{1,2}))?\s?(?:\"|in\b\.?|inch(?:es)?\b)")


def _sci_at(m, style):
    """The Reading of 1.2 x 10^3, 6.100E+03 or .1000+03, or None."""
    rs = _readings(m.group("m"), style)
    lost = m.group("l")
    e = m.group("a") or m.group("b") or (m.group("c") or "").translate(_SUP_TO) or lost or m.group("e") or m.group("f")
    if not rs or not e.strip("+-") or abs(int(e)) > 60 or lost and not lost.startswith("-") and int(lost) < 3:
        return None
    if m.group("f") and "." not in m.group("m"):
        return None
    f = 10.0 ** int(e)
    r = rs[0]
    return Reading(float("%.15g" % (r.value * f)), r.step * f, r.figures, 0, r.sure)


def _mixed_at(m):
    n, d = _VULGAR[m.group("v")] if m.group("v") else (int(m.group("n")), int(m.group("d")))
    if n >= d:
        return None, ""
    w = int(m.group("w") or 0)
    return Reading(w + n / d, 1e-6 if w else 1e-3, 3, 0, True), "mixed" if w else "part"


class Num(NamedTuple):
    start: int
    end: int
    value: float
    step: float
    figures: int
    zeros: int
    unit: Optional[U]
    negative: bool
    kind: str             # figures, words, mixed, power, cut, part (a fraction), ratio
    sure: bool
    noun: str             # the words behind the number
    shared: bool          # the unit stands behind a later number of the same list or range
    a: int                # where the number itself starts and ends
    b: int


def _feet_at(m):
    more = int(m.group(3)) / int(m.group(4)) if m.group(3) and int(m.group(4)) else 0
    x = int(m.group(1)) + (float(m.group(2)) + more) / 12
    return Num(m.start(), m.end(), x, 1 / 12, 3, 0, U(.3048, (("m", 1),), m.end()), False, "figures", True, "", False, m.start(), m.end())


# 1 hour and 35 minutes, 2 h 15 min, 5 years 6 months; a day and a half
_COUNT = r"(?:\d{1,5}(?:\.\d{1,2})?|%s|an?)" % _UNITW
_TWO_UNITS = re.compile(r"(?<![\w.,/$€£-])(?P<n>%s)[\s-]?(?P<u>days?|hours?|hrs?\.?|h|years?|yrs?\.?|minutes?|mins?\.?|weeks?|lbs?\.?|pounds?|m)"
                        r"(?:\s{1,2}and\s{1,2}|,?\s{0,2})(?P<n2>\d{1,2}(?:\.\d)?|%s)[\s-]?(?P<u2>hours?|hrs?\.?|h|minutes?|mins?\.?|min|seconds?|secs?\.?|s|months?|mos?\.?|days?|ounces?|oz\.?|cm)(?![\w²³/])"
                        % (_COUNT, _UNITW), re.I)
_UNIT_AND_HALF = re.compile(r"(?<![\w.,/$€£-])(?P<n>%s)[\s-](?P<u>[a-z]{3,12})\sand\s(?P<p>an?\shalf|a\squarter|three\squarters)(?![A-Za-z])(?!\s(?:million|billion|thousand|dozen))" % _COUNT, re.I)


def _compounds(t):
    """Numbers with two units, or with a half behind the unit."""
    def count(s):
        s = s.lower()
        return 1.0 if s in ("a", "an") else float(s) if s[0].isdecimal() else float(_ONES.get(s) or _TENS.get(s) or 0)

    out = []
    for m in _TWO_UNITS.finditer(t):
        u, u2 = _read_unit(m.group("u"), 0), _read_unit(m.group("u2"), 0)
        if u and u2 and u.base == u2.base and u.size > u2.size:
            parts = round(u.size / u2.size)
            y = count(m.group("n2"))
            if y < parts:
                x = count(m.group("n")) * parts + y
                out.append(Num(m.start(), m.end(), x, 1.0, 3, 0, u2, False, "compound", True, "", False, m.start(), m.end()))
    for m in _UNIT_AND_HALF.finditer(t) if re.search(r"\sand\s(?:a\s(?:half|quarter)|three\squarters)", t, re.I) else ():
        u = _read_unit(m.group("u"), 0)
        if u and u.end == len(m.group("u")):
            x = count(m.group("n")) + {"h": .5, "a": .25, "t": .75}["h" if "half" in m.group("p").lower() else m.group("p")[0].lower()]
            out.append(Num(m.start(), m.end(), x, 1e-6, 3, 0, u, False, "mixed", True, "", False, m.start(), m.end()))
    return out


# ---------------------------------------------------------------------------
# 4. The words around a number
# ---------------------------------------------------------------------------
_BEFORE_LABEL = re.compile(r"(?:(?<![A-Za-z])(?:table|figure|fig|figs|section|sections|sec|chapter|clause|appendix|annex|paragraph|para|page|pg|phase|item|step|"
                           r"note|notes|volume|vol|revision|rev|version|part|article|line|sheet|grade|class|type|model|room|"
                           r"unit|building|bldg|lot|rule|title|exhibit|attachment)s?\.?\s?(?:no\.?\s?|#\s?)?|§\s?|\bno\.\s?)$", re.I)
_HINT = re.compile(r"(?:(?P<about>\babout|\baround|\bapproximately|\bapprox\.?|\broughly|\bsome|\bcirca|\bca\.?|\bestimated|\bclose to|"
                   r"\bin the region of|\bin the order of|\bon the order of|\bnear|≈|~|\bjust about)|"
                   r"(?P<over>\bmore than|\bover|\babove|\bat least|\bjust over|\bslightly over|\bslightly more than|\ba little over|\bupwards of|\bexceeding|\bexceeds|"
                   r"\bgreater than|\bwell over|\bin excess of|\ba little more than|\bexceed(?:ed)?|>|≥)|"
                   r"(?P<under>\bnearly|\balmost|\bless than|\bunder|\bbelow|\bjust under|\bup to|\bfewer than|\bslightly less than|\bslightly under|\bat most|"
                   r"\bnot quite|\ba little under|\ba little less than|\bjust short of|\bno more than|<|≤|\bshort of))"
                   r"(?:\s+(?:an?|the|its|another|of))?[\s$€£(]*(?:US\$|USD|EUR|GBP|minus|a total of)?\s*$", re.I)
# Words that carry a minus. "Fell by 12 %" is a change of -12 %. "Fell to 5 °C" is a level, and a level keeps its sign.
_CHANGE_DOWN = re.compile(r"\b(?:fell|falls?|falling|fallen|lost|loses?|decreas\w*|declin\w*|drop\w*|down|reduc\w*|lower\w*|shrank|shrink\w*|contracted|contraction|cuts?|"
                          r"undercut\w*|slipp\w*|slid|weaken\w*|withdr[ae]w\w*|shed|sav(?:ed|es?|ings?)|delet\w*|remov\w*)\b", re.I)
_MINUS_WORD = re.compile(r"\b(?:loss|losses|deficit|shortfall|negative|minus|overrun|credit|suction|vacuum|outflow|used|paid|repaid|spen[dt]|spending|put|invest\w*|"
                         r"expens\w*|costs?|capital expenditures?|distributed|dividends?|charges?|short)\b", re.I)
_MINUS_AFTER = re.compile(r"\s(?:of\s)?(?:[a-z]+\s){0,3}?(?:below|under|less|lower|down|loss(?:es)?|deficit|decreas\w*|declin\w*|drop|fall|reduction|cut|shortfall|short|fewer|overrun)\b(?!\sthan\s\d)", re.I)
_LEVEL_BEFORE = re.compile(r"\b(?:to|at|as low as|as far as|until|reach\w*)\s+(?:about|around|almost|nearly|some|roughly|approximately|just|a|an|under|below|over|above|more than|less than|\s)*[\s$€£(+-]*$", re.I)


def _carries_minus(t, a, b):
    """Is there a word near t[a:b] that says that the value is a loss or a fall?"""
    before = re.split(r"[.;:]\s|\n\s*\n", t[max(0, a - 70):a])[-1]
    after = re.split(r"[.;:,]\s|\n|\d", t[b:b + 45])[0]
    level = _LEVEL_BEFORE.search(before)
    if _MINUS_WORD.search(before) or not level and re.search(r"\d", before) is None and _CHANGE_DOWN.search(before):
        return True
    if not level and _CHANGE_DOWN.search(re.split(r"\d[\d.,]*", before)[-1]):
        return True
    return _MINUS_AFTER.match(after) is not None and not (level and not re.search(r"below|under|less|lower", after))


_LINK = re.compile(r"\s{0,3}(?:-|to|and|or|by|x|X|×|,\s?and|,\s?or|,|;|through|thru|until|bis|\.{2,3}|…|±|\+/-|/|&|\+)\s{0,3}(?=[-+±]?\s?[.\da-z$€£])")
_WORD = re.compile(r"[A-Za-zÀ-ÿ]+")
_STOP = set("""the a an of and or to in on at for from by with is are was were be been as that this these those it its than then per each
    which who will would can may must shall not no but if so up out about over under more less other all any both only also into during
    between after before had has have when while where their they there such same new total percent""".split())
_NOUN = re.compile(r"[ \n-]{1,3}(?:(?:of\s)?(?:the|its|these|those|their)\s)?([A-Za-z][A-Za-z-]*)(?:[ \n]([A-Za-z][A-Za-z-]*))?(?:[ \n]([A-Za-z][A-Za-z-]*))?")


def _noun(t, i):
    """The first words behind a number, for things that are counted."""
    m = _NOUN.match(t, i)
    words = []
    for w in m.groups() if m else ():
        if not w or w.lower() in _STOP:
            break
        words.append(w.lower())
    return " ".join(words)


def _stem(w):
    w = w.lower()
    for a, b in (("ies", "y"), ("sses", "ss"), ("shes", "sh"), ("ches", "ch"), ("xes", "x"), ("ss", "ss"), ("s", "")):
        if w.endswith(a) and len(w) > len(a) + 2:
            return w[:-len(a)] + b
    return w


_CUR_BEFORE = re.compile(r"(?:(US\$|C\$|A\$|NZ\$|HK\$|S\$|\$|€|£|¥|₹)|(?<![A-Za-z])(USD|EUR|GBP|CHF|NOK|SEK|DKK|PLN|CZK|INR|CNY|CAD|AUD|NZD|JPY|HKD|SGD|Rs\.?)[:.]?)\s{0,8}(?P<minus>-\s?)?(?P<bracket>\(\s?)?$")
_MINUS_BEFORE = re.compile(r"(?:\bminus|\bnegative)\s+$", re.I)
_RANGE_LEFT = re.compile(r"(?:^|[^\w./-])\d[\d.,']*-$")
_RANGE_RIGHT = re.compile(r"-\d[\d.,']*(?![\w-]*-\d)(?!/)([A-Z]\b)?")
_WORD_SLASH = re.compile(r"(?:^|\s|\d)(?:and|or|[a-z]{1,4})/$")
_BELOW_ZERO = re.compile(r"\s(?:degrees\s)?below\szero(?:\s(Celsius|Fahrenheit))?\b", re.I)
_NEXT_NUMBER = re.compile(r"[-+±]?\s?(?:(?:US)?[$€£]\s?)?(?:\d{1,4}\s\d{1,2}/\d{1,2}|\d[\d.,']{0,20}\d|\d|\.\d{1,8}|(?:%s)(?![A-Za-z]))[%s]?" % (_UNITW, _V), re.I)
_GAP_TO_UNIT = re.compile(r"(?:\sof\san\s(?=inch)|\sof\san?\s(?=(?:second|millimet|met|degree|percent|mil))|[ \t]{0,3}\n[ \t]{0,40}|[ \t\u00a0]{0,3})(?:-(?=[A-Za-zµ°]))?")
_ADJECTIVE = re.compile(r"[\s-](?:operating|working|calendar|flight|business|consecutive|running|school|man|person|machine|labou?r|rentable|usable|gross|net|linear|"
                        r"full|additional|extra|more|further|wet|dry|US|U\.S\.|imperial|statute|successive)[\s-](?=[a-z])|"
                        r"[\s-](?!(?:to|and|or|of|by|in|at|on|for|the|per|within|every|after|before|until|over|with|from|than|than|hours|days|weeks|months|years|minutes|percent)\b)"
                        r"[a-z]{3,14}[\s-](?=(?:hours|days|weeks|months|years|minutes|miles|percent)\b)|\s?(?:vol|wt|mol|mass)\.?\s?(?=%)")
_SAME_IN_BRACKETS = re.compile(r"\s?\(\s?\d[\d,.]{0,12}\s?\)(?=\s?[A-Za-z%])")
_GAP_PART = re.compile(r"[\s-]{0,2}(?:of\san?\s|of\sone\s|of\s(?=percent)|an?\s)?")
_BRACKET_UNIT = re.compile(r"\s?\(\s?(?=[A-Za-z°%µ/]{1,7}\s?\))")


def _behind_adjective(t, i):
    """The unit in "10 working days"."""
    m = _ADJECTIVE.match(t, i)
    return _read_unit(t, m.end()) if m else None


def _around(t, a, b, r, kind="figures", style=None):
    """A Num for the number t[a:b] with reading r, or None if it is a part of something else."""
    start, end = a, b
    value, step = r.value, r.step
    c = t[a - 1:a] if a else ""
    negative = False
    left = t[max(0, a - 16):a]
    cur = _CUR_BEFORE.search(left)
    if cur:
        start = a - len(left) + cur.start()
        c = t[start - 1:start] if start else ""
        negative = c == "-" and not t[max(0, start - 2):start - 1].isalnum() or cur.group("minus") is not None
    elif c:
        before = t[a - 2:a - 1] if a > 1 else ""
        if c.isalpha() or c in "_^":
            if not (c in "xX×" and before.isdecimal() or c == "M" and not before.isalnum() and re.fullmatch(r"\d\.\d", t[a:b])):
                return None                        # M6.0 is a magnitude
        elif c in "-+":
            if before.isalpha() or before == ")":
                return None
            if before.isdecimal():
                if not _RANGE_LEFT.search(t, max(0, a - 24), a):
                    return None                    # 50-12-4
            elif c == "-" and t[max(0, a - 3):a] != "+/-" and before not in tuple("%\"'°" + _V + _SUP):
                negative, start = True, a - 1
        elif c == "/" and kind == "figures":
            if before.isalpha() and not _WORD_SLASH.search(t, max(0, a - 6), a):
                return None
        elif c == "." and before.isalnum():
            return None
        elif c == ":" and before.isdecimal():
            return None
    m = None if negative else _MINUS_BEFORE.search(left)
    if m:
        negative, start = True, a - len(left) + m.start()
    # behind the number
    unit = None
    if t[b:b + 1] == ")" and (cur and cur.group("bracket") or c == "(" and not re.search(r"[A-Za-z]\s?\($", left)):
        m = re.compile(r"\)\s?%").match(t, b)         # $(3.0) million, (3.0) million dollars, (12.5)%
        sc = _scale_at(t, b + 1)[0]
        if cur or m or sc and sc >= 1000:
            negative, start, end, b = True, start if cur else a - 1, b + 1, b + 1
    d = t[b:b + 1]
    if d and t[b + 1:b + 2].isdecimal():
        if d == "-" and kind == "figures":
            m = _RANGE_RIGHT.match(t, b)
            if not m or m.group(1) and m.group(1) not in "AVWKLNJCFM":
                return None
        elif d in ":." or d == "/" and re.compile(r"/\d+/\d").match(t, b):
            return None
    scale = 1.0
    if d.isalpha() or d == "_":
        m = re.compile(r"(MM|bn|BN|[kKMB]|mn|m)(?![A-Za-z\d])").match(t, b)
        w = _WORD.match(t, b)
        w = w.group() if w else ""
        if w in ("st", "nd", "rd", "th") and kind == "figures":
            end = b + 2
        elif m and (cur or m.group(1) != "m"):
            scale, end = _LETTER_SCALE[m.group(1)], m.end()
        elif w[:1] in "xX" and w and re.compile(r"[xX]\s?\d|[xX](?!\w)").match(t, b):
            pass
        elif w == "s" and kind == "figures":
            return None
        else:
            unit = _read_unit(t, b)
            if unit is None and _scale_at(t, b)[0] is None:
                return None
    if scale == 1.0 and unit is None and kind != "part":
        sc, e2 = _scale_at(t, end)
        if sc and not (sc in (12, 100) and kind != "figures"):
            scale, end = sc, e2
        elif cur:
            m = re.compile(r"\s(MM|M|B|K|k|m)(?![\w'])").match(t, b)
            if m:
                scale, end = _LETTER_SCALE[m.group(1)], m.end()
    value, step = value * scale, step * scale
    if cur and scale == 1.0 and value < 1000:      # between $3 and $5 million
        sc = _later_unit(t, end)[1]
        if sc:
            value, step = value * sc, step * sc
    if cur and unit is None:
        size, base = _look_up({"$": "USD"}.get(cur.group(1), cur.group(1)) if cur.group(1) else cur.group(2))
        unit = U(size, tuple(sorted(base.items())), end)
    elif unit is None:
        m = (_GAP_PART if kind == "part" else _GAP_TO_UNIT).match(t, end)
        unit = _read_unit(t, m.end())
        if unit and "\n" in m.group() and t[m.end():m.end() + 1] in "'\"#":
            unit = None
        if unit and kind == "part" and t[m.end():m.end() + 1] in "'#":
            unit = None
        if unit is None and kind != "part":
            m = _BRACKET_UNIT.match(t, end)        # 12 (kN)
            unit = _read_unit(t, m.end()) if m else None
        if unit is None:
            unit = _behind_adjective(t, end)
        if unit is None:                           # three (3) years
            m = _SAME_IN_BRACKETS.match(t, end) if kind == "words" else re.compile(r"\s?\)").match(t, end) if c == "(" and re.search(r"[a-z]\s?\($", left) else None
            unit = (_read_unit(t, _GAP_TO_UNIT.match(t, m.end()).end()) or _behind_adjective(t, m.end())) if m else None
        if unit is not None:
            end = max(end, unit.end)
    else:
        end = max(end, unit.end)
    shared = False
    if unit is None and kind != "ratio":
        unit, sc = _later_unit(t, end)
        shared = unit is not None or bool(sc)
        if sc and scale == 1.0 and value < 1000:
            value, step = value * sc, step * sc
    if (cur is None and unit is None or cur or t[b:b + 1] == ")") and start and t[start - 1] == "(" and (t[end:end + 1] == ")" or t[b:b + 1] == ")"):
        # (1,234) in a table is a loss, (0.126) in a sentence is not
        if start < 2 or t[start - 2] in "\n\t|$" or t[max(0, start - 3):start - 1] in ("  ", "| "):
            negative = True
    if not negative and unit is not None:
        m = _BELOW_ZERO.match(t, end)
        if m:
            negative, end = True, m.end()
            if m.group(1):
                size, base = _look_up(m.group(1).lower())
                unit = U(size, tuple(sorted(base.items())), end)
    return Num(start, end, value, step, r.figures, r.zeros, unit, negative, kind, r.sure,
               "" if unit is not None and not shared else _noun(t, end), shared, a, b)


def _later_unit(t, i):
    """The unit behind a later number: "10 to 20 psi", "6 by 8 in.", "3, 4 and 5 kW"."""
    for _ in range(5):
        m = _LINK.match(t, i)
        m = m and _NEXT_NUMBER.match(t, m.end())
        if not m:
            return None, 0.0
        i = m.end()
        if t[i:i + 1] == "-" and t[i + 1:i + 2].isdecimal():
            return None, 0.0
        scale, i2 = _scale_at(t, i)
        if scale and scale >= 1000:
            i = i2
        else:
            scale = 0.0
        u = _read_unit(t, _GAP_TO_UNIT.match(t, i).end())
        if u is not None and (_is_money(u) or t[i:i + 1] != "\n") or scale:
            return u, scale
    return None, 0.0


# ---------------------------------------------------------------------------
# 5. Dates and times
# ---------------------------------------------------------------------------
_MONTHS = {}
for _i, _words in enumerate((
    "january jan januar janvier enero gennaio janv ene", "february feb februar février fevrier febrero febbraio févr",
    "march mar märz mars marzo mrz", "april apr avril abril aprile avr abr", "may mai mayo maggio", "june jun juni juin junio giugno",
    "july jul juli juillet julio luglio juil", "august aug août agosto aout ago", "september sep sept septembre septiembre settembre",
    "october oct oktober octobre octubre ottobre okt", "november nov novembre noviembre", "december dec dezember décembre diciembre dicembre dez déc dic"), 1):
    for _w in _words.split():
        _MONTHS[_w] = _i
_MON = "(?:%s)" % "|".join(sorted(_MONTHS, key=len, reverse=True))
_M = r"(?<![A-Za-z])(?P<m>" + _MON + r")(?![A-Za-zäéû])\.?"
_YEAR = r"(?:1[5-9]|20)\d\d"
_D = r"(?P<%s>3[01]|[12]\d|0?[1-9])(?:st|nd|rd|th|\.)?"
_ORD = {"first": 1, "second": 2, "third": 3, "fourth": 4, "last": 4, "1st": 1, "2nd": 2, "3rd": 3, "4th": 4, "1": 1, "2": 2, "3": 3, "4": 4}


class Date(NamedTuple):
    start: int
    end: int
    year: Optional[int]
    month: Optional[int]      # also the number of a quarter or half, or the second year of a span
    day: Optional[int]
    other: Optional[tuple]    # (month, day) of the second reading of 03/04/2021, or ("fiscal",)
    form: str                 # day, month, year, fiscal, quarter, half, decade, span


_DATE_FORMS = (
    # 14 to 16 March 2021, 3-5 June 2021
    ("dd", re.compile(r"(?<![\w.,/-])" + _D % "d" + r"\s?(?:-|to|and|until|bis|/|through)\s?" + _D % "d2" + r"[\s.-]{1,3}(?:of\s)?" + _M +
                      r"(?:[\s,.-]{1,3}(?P<y>%s)(?!\d))?" % _YEAR, re.I)),
    # March 14-16, 2021
    ("dd", re.compile(_M + r"\s{1,3}" + _D % "d" + r"\s?(?:-|to|and|through|until)\s?" + _D % "d2" + r"(?![\d:/-]|\.\d|\s?(?:%s)\b)" % _MON +
                      r"(?:[\s,]{1,3}(?P<y>%s)(?!\d))?" % _YEAR, re.I)),
    # 2021 MAR 3
    ("ymd", re.compile(r"(?<![\d.,/-])(?P<y>%s)[\s-]" % _YEAR + _M + r"[\s-]" + _D % "d" + r"(?!\d)", re.I)),
    # 3 March 2021, 03-Mar-21, 3rd of March, 14.März 2025
    ("dmy", re.compile(r"(?<![\w.,/-])" + _D % "d" + r"[\s-]{0,3}(?:day\s)?(?:of\s{1,3})?" + _M +
                       r"(?:(?:[\s,.-]{1,4}|,?[ \t]{0,3}\n[ \t]{0,60})(?P<y>%s)(?!\d)|[\s-]'?(?P<yy>\d\d)(?![\d:-]|[.,]\d))?" % _YEAR, re.I)),
    # March 3, 2021
    ("mdy", re.compile(_M + r"[\s-]{1,3}" + _D % "d" + r"(?![\d:/]|\.\d|-\d|,\d{3}(?!\d))(?:(?:[\s,.-]{1,4}|,?[ \t]{0,3}\n[ \t]{0,60})(?P<y>%s)(?!\d)|,?\s'(?P<yy>\d\d)(?!\d))?" % _YEAR, re.I)),
    # first day of April, 2025
    ("ord", re.compile(r"\b(?P<o>first|1st|last)\sday\sof\s{1,4}" + _M + r"(?:[\s,]{1,5}(?P<y>%s)(?!\d))?" % _YEAR, re.I)),
    # March 2021, Mar-21
    ("my", re.compile(_M + r"(?:[\s,.-]{1,3}(?:of\s)?(?P<y>%s)(?![\d-]\d|\d)|-(?P<yy>\d\d)(?![\d-])|\s'(?P<yy2>\d\d)(?!\d))" % _YEAR, re.I)),
    ("iso", re.compile(r"(?<![\w.,/-])(?P<y>%s)([-/.])(?P<m>0\d|1[0-2]|[1-9])\2(?P<d>3[01]|[12]\d|0?[1-9])(?=T\d|\D|$)(?![-/]\w)" % _YEAR)),
    ("num", re.compile(r"(?<![\w.,/-])(?P<a>3[01]|[12]\d|0?[1-9])\s?(?P<s>[-/.])\s?(?P<b>3[01]|[12]\d|0?[1-9])\s?(?P=s)\s?(?P<y>%s|\d\d)(?![\w/-]|\.\d)" % _YEAR)),
    ("ym", re.compile(r"(?<![\w.,/-])(?P<y>%s)-(?P<m>0[1-9]|1[0-2])(?![\w-])" % _YEAR)),
    ("fy", re.compile(r"(?<![A-Za-z])(?:FYs?|fiscal(?:\syears?)?|fiscal-year|financial\syear|Geschäftsjahr)[\s-]?'?(?P<y>%s|\d\d)(?!\d)(?:\s?[-/]\s?(?P<y2>%s|\d\d)(?!\d))?" % (_YEAR, _YEAR), re.I)),
    ("q", re.compile(r"(?<![A-Za-z\d])(?:Q(?P<q>[1-4])|(?P<q2>[1-4])Q|(?P<q3>first|second|third|fourth|last|1st|2nd|3rd|4th)[\s-]quarter)"
                     r"[\s,'-]{0,3}(?:of\s)?(?:the\s)?(?P<f>FY|fiscal(?:\syear)?|calendar\syear)?[\s']{0,2}(?P<y>%s|\d\d(?![\d.,%%]|\s?[a-z]))" % _YEAR, re.I)),
    ("h", re.compile(r"\b(?P<q3>first|second)[\s-]half\sof\s(?:the\s)?(?P<f>FY|fiscal(?:\syear)?)?\s?(?P<y>%s)" % _YEAR, re.I)),
    ("dec", re.compile(r"(?<![\w.,/])(?:mid-|early-|late-)?(?P<y>(?:1[5-9]|20)\d0)'?s(?![A-Za-z])", re.I)),
    ("span", re.compile(r"(?<![\w.,/-])(?P<y>%s)\s?(?P<s>[-/])\s?(?P<y2>\d\d)(?![\w/-]|[.,]\d)" % _YEAR)),
)
_LETTERS = re.compile(r"[A-Za-zäéû]+")
_NEEDS = {"fy": r"[Ff][Yy]|[Ff][Ii][Ss][Cc][Aa][Ll]|inancial|INANCIAL|Gesch", "q": r"Q[1-4]|q[1-4]|[1-4][Qq]|quarter|Quarter|QUARTER", "h": r"half|Half|HALF",
          "dec": r"0'?[sS]"}        # a text without this has no such date
_NEEDS = {k: re.compile(v) for k, v in _NEEDS.items()}


def _full_year(y):
    if y is None:
        return None
    y = int(y)
    return y if y > 99 else 2000 + y if y < 70 else 1900 + y


def _find_dates(t, order=None):
    """All dates of a text, without single years. order: 'dm', 'md' or None for 03/04/2021."""
    found = []
    taken = []                                     # not overlapping, sorted
    # The forms with a month in words are looked for only around the months.
    parts = []
    for m in _LETTERS.finditer(t):
        if m.group().lower() not in _MONTHS:
            continue
        a, b = max(0, m.start() - 40), m.end() + 110
        if parts and a <= parts[-1][1]:
            parts[-1] = parts[-1][0], b
        else:
            parts.append((a, b))

    def free(a, b):
        i = bisect_right(taken, (a, 1 << 60))
        return not (i and taken[i - 1][1] > a) and not (i < len(taken) and taken[i][0] < b)

    for name, form in _DATE_FORMS:
        if name in _NEEDS and not _NEEDS[name].search(t):
            continue
        new, places = [], []
        where = parts if name in ("dd", "dmy", "mdy", "ymd", "my", "ord") else [(0, len(t))]
        for m in (m for a, b in where for m in form.finditer(t, a, b)):
            a, b = m.span()
            if not free(a, b):
                continue
            g = m.groupdict()
            word = g.get("m") or ""
            if word in ("may", "march", "mar") and g.get("y") is None and g.get("yy") is None:
                continue                           # the verb
            mo = _MONTHS.get(word.lower()) or (int(word) if word else None)
            y = _full_year(g.get("y") or g.get("yy") or g.get("yy2"))
            if name == "dd":
                front = m.start("d") < m.start("m")
                new.append(Date(m.start("d") if front else a, m.end("d"), y, mo, int(g["d"]), None, "day"))
                new.append(Date(m.start("d2"), b, y, mo, int(g["d2"]), None, "day"))
            elif name in ("dmy", "mdy", "ymd", "iso"):
                new.append(Date(a, b, y, mo, int(g["d"]), None, "day"))
            elif name == "ord":
                last = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)[mo - 1]
                new.append(Date(a, b, y, mo, last if g["o"].lower() == "last" else 1, None, "day"))
            elif name in ("my", "ym"):
                new.append(Date(a, b, y, mo, None, None, "month"))
            elif name == "num":
                p, q, s = int(g["a"]), int(g["b"]), g["s"]
                if p > 12 and q > 12 or s in ".-" and len(g["y"]) == 2 and not len(g["a"]) == len(g["b"]) == 2:
                    continue
                dm = p > 12 or q <= 12 and (s == "." or order == "dm")
                open_ = p <= 12 and q <= 12 and p != q and order is None and s != "."
                day, mo = (p, q) if dm else (q, p)
                new.append(Date(a, b, y, mo, day, (day, mo) if open_ else None, "day"))
            elif name == "fy":
                new.append(Date(a, b, y, None, None, None, "fiscal"))
                if g.get("y2"):
                    new.append(Date(a, b, _full_year(g["y2"]), None, None, None, "fiscal"))
            elif name in ("q", "h"):
                q = g.get("q") or g.get("q2") or g["q3"]
                fiscal = g.get("f") and "calendar" not in g["f"].lower()
                new.append(Date(a, b, y, _ORD[q.lower()], None, ("fiscal",) if fiscal else None, "quarter" if name == "q" else "half"))
            elif name == "dec":
                new.append(Date(a, b, y, None, None, None, "decade"))
            else:
                y2 = y - y % 100 + int(g["y2"])
                if y2 != y + 1 and (g["s"] == "/" or not y < y2 <= y + 40):
                    continue
                new.append(Date(a, b, y, y2, None, None, "span"))
            places.append((a, b))
        taken = sorted(taken + places)
        found += new
    return sorted(found, key=lambda d: (d.start, d.end))


def _date_order(t):
    dm = re.search(r"(?<![\w.,/-])(?:3[01]|2\d|1[3-9])[/-](?:0?[1-9]|1[0-2])[/-](?:%s|\d\d)(?![\w/-])" % _YEAR, t)
    md = re.search(r"(?<![\w.,/-])(?:0?[1-9]|1[0-2])[/-](?:3[01]|2\d|1[3-9])[/-](?:%s|\d\d)(?![\w/-])" % _YEAR, t)
    return "dm" if dm and not md else "md" if md and not dm else None


_ZONES = {"utc": 0, "gmt": 0, "z": 0, "est": -300, "edt": -240, "et": None, "cst": -360, "cdt": -300, "ct": None, "mst": -420, "mdt": -360,
          "mt": None, "pst": -480, "pdt": -420, "pt": None, "akst": -540, "akdt": -480, "hst": -600, "chst": 600, "cet": 60, "cest": 120,
          "bst": 60, "jst": 540, "ist": 330, "eet": 120, "eest": 180, "wet": 0, "aest": 600}
_ZONE = r"(?:\s?\(?(?P<z>%s)\)?(?![A-Za-z]))?" % "|".join(sorted(_ZONES, key=len, reverse=True))
_TIME_FORMS = (
    re.compile(r"(?<![\w:.,/-])(?P<h>[01]?\d|2[0-4]):(?P<m>[0-5]\d)(?::[0-5]\d(?:[.,]\d{1,6})?)?(?![\d:])\s?(?:(?P<p>[ap])\.?\s?m\b\.?|(?:hours|hrs|hr|h|Uhr|local|LT)\b)?" + _ZONE, re.I),
    re.compile(r"(?<=T)(?P<h>[01]\d|2[0-4]):(?P<m>[0-5]\d)(?::[0-5]\d(?:[.,]\d{1,6})?)?" + _ZONE, re.I),
    re.compile(r"(?<![\w:.,/$-])(?P<h>1[0-2]|0?\d)[:.]?(?P<m>[0-5]\d)?\s?(?P<p>[ap])(?:\.\s?m\.?|m\b)" + _ZONE, re.I),
    re.compile(r"(?<![\w:.,/$-])(?P<h>[01]\d|2[0-4])[:.]?(?P<m>[0-5]\d)\s?(?:hours|hrs|hr|h|Uhr|local|LT|(?=\s?(?:UTC|GMT|Z|EST|EDT|CST|CDT|MST|MDT|PST|PDT|CET|CEST)\b))(?![A-Za-z\d])" + _ZONE, re.I),
    re.compile(r"(?<![\w:.,/$-])(?P<h>[01]?\d|2[0-4])\s?(?:h|Uhr)(?P<m>[0-5]\d)?(?![\w])"),
    re.compile(r"\b(?P<noon>noon|midday|midnight)\b" + _ZONE, re.I),
)
_FIRST_OF_TWO = re.compile(r"(?<![\w:.,/$-])(1[0-2]|0?[1-9])(?::([0-5]\d))?\s?(?:-|to|and|until)\s?$")


class Time(NamedTuple):
    start: int
    end: int
    minutes: int
    half: bool           # True: morning or afternoon is not known
    zone: Optional[str]


def _find_times(t, document=False):
    found, taken = [], set()
    for k, form in enumerate(_TIME_FORMS):
        if k == 4 and not document:
            continue
        for m in form.finditer(t):
            g = m.groupdict()
            if m.start() in taken or m.end() - 1 in taken:
                continue
            z = g.get("z")
            zone = z.lower() if z and (z.isupper() or z == "ChST") else None
            if g.get("noon"):
                minutes, half = 0 if g["noon"].lower() == "midnight" else 720, False
            else:
                h, mi, p = int(g["h"]), int(g.get("m") or 0), (g.get("p") or "").lower()
                h += 12 if p == "p" and h < 12 else -12 if p == "a" and h == 12 else 0
                minutes = h % 24 * 60 + mi
                half = k == 0 and not p and len(g["h"]) == 1 and h > 0 and zone != "z"
            found.append(Time(m.start(), m.end(), minutes, half, zone))
            taken.update(range(m.start(), m.end()))
    # "2 to 4 p.m.": the first one takes the half of the day from the second one
    for f in list(found):
        if not re.search(r"\d\s?[ap]\.?\s?m", t[f.start:f.end], re.I):
            continue
        m = _FIRST_OF_TWO.search(t, max(0, f.start - 14), f.start)
        if m:
            v = int(m.group(1)) % 12 * 60 + int(m.group(2) or 0) + (720 if f.minutes >= 720 else 0)
            if v > f.minutes >= 720:
                v -= 720
            end = m.end(2) if m.group(2) else m.end(1)
            found = [x for x in found if not (x.start < end and m.start() < x.end)]
            found.append(Time(m.start(), end, v, False, f.zone))
    return sorted(found)


# ---------------------------------------------------------------------------
# 6. Identifiers of a summary
# ---------------------------------------------------------------------------
_LABEL_WORDS = [w.strip() for w in """table|tab|figure|fig|figs|section|sec|sect|chapter|chap|ch|part|article|art|clause|appendix|annex|exhibit|
    attachment|schedule|paragraph|para|page|pg|phase|stage|unit|building|bldg|room|suite|floor|level|line|item|step|task|lot|batch|volume|vol|
    issue|revision|rev|version|ver|amendment|amd|modification|mod|option|category|cat|class|type|grade|group|zone|area|region|district|sector|
    block|bay|gate|pier|berth|dock|station|sta|channel|run|test|case|sample|specimen|well|borehole|boring|hole|site|plot|parcel|tank|pump|
    compressor|boiler|turbine|engine|reactor|valve|train|car|bus|flight|route|highway|interstate|exit|runway|taxiway|track|platform|lane|bidder|
    vendor|offeror|contractor|supplier|warehouse|store|plant|facility|house|hall|wing|segment|element|panel|column|row|sheet|drawing|dwg|note|
    question|recommendation|finding|condition|criterion|requirement|goal|objective|rule|regulation|directive|standard|specification|spec|
    public law|professional paper|circular|bulletin|memorandum|order|purchase order|contract|project|program|report|document|certificate|permit|
    license|licence|claim|docket|ticket|invoice|quotation|quote|size|model|series|serial|part number|catalog|safety recommendation|provision|
    supplement|endorsement|addenda|rider|observation|deviation|citation|control|change order|title|book|tier|priority|scenario|alternative|configuration|config|cell|port|slot|circuit|breaker|transformer|feeder|
    motor|fan|chiller|elevator|lift|crane|vessel|module|assembly|loop|system|division|subpart|addendum|enclosure|event|incident|mission|
    expedition""".split("|")]
_ALIAS = {}
for _g in ("table|tab", "figure|fig|figs", "section|sec|sect|§|§§|paragraph|para|clause|subsection|article|art|part", "chapter|chap|ch", "page|pg|p|pp",
           "building|bldg", "volume|vol", "revision|rev", "version|ver|v", "amendment|amd|amend|modification|mod", "category|cat",
           "station|sta", "drawing|dwg", "specification|spec", "configuration|config", "appendix|annex|app|attachment", "phase|stage",
           "elevator|lift", "license|licence", "schedule|sched", "issue|iss", "floor|fl", "channel|ch", "public law|pub l|pl", "highway|hwy",
           "segment|seg", "runway|rwy"):
    for _w in _g.split("|"):
        _ALIAS.setdefault(_w, set()).update(_g.split("|"))
_LABEL_ALT = "|".join(sorted((re.escape(w).replace(r"\ ", r"\s+") for w in _LABEL_WORDS), key=len, reverse=True))
_DECIMAL_LABELS = set("table section sec sect figure fig version ver clause paragraph para appendix chapter part article rev revision item".split())
_ROMAN = {w: i for i, w in enumerate("I II III IV V VI VII VIII IX X XI XII XIII XIV XV XVI XVII XVIII XIX XX".split(), 1)}
_TO_ROMAN = {v: k for k, v in _ROMAN.items()}
_SKIP = re.compile(r"https?://\S+|www\.\S+|\S+@\S+\.\w+|(?<![\w-])(?:CO2|H2O|SO2|NO2|N2O|CH4|O2|N2|H2|O3|NH3|SF6|H2S|PM ?2\.5|PM ?10|"
                   r"COVID-?19|SARS-CoV-2|[2345]-?D|B2B|24/7|9/11|H2SO4|Al2O3|SiO2|TiO2|Fe2O3|CaCO3|UF6|UO2)(?![\w-])")
_PUBLISHERS = set("""ISO IEC EN DIN BS NF UNE ASTM ASME ANSI IEEE NFPA API AWS ACI AISC ASCE SAE UL RFC IETF MIL STD HDBK SANS NEMA TIA
    ECSS CFR USC UFC UFGS NUREG FAR DFARS AC AD TM TP TN SP CR CP TR TO MS NAS AN GL NZS AS JIS GB GOST IPC JESD VDI AGMA NACA NASA FIPS OMB
    AASHTO AMS NIST BPVC SB TC CB PL EO SR US AR DA FM IR NRC RG SRP CSA CGA EIA ITU ETSI TWT FAA EASA""".split())
_NOT_PUBLISHER = set("""USD EUR GBP CHF NOK SEK DKK PLN CZK INR CNY CAD AUD NZD JPY HKD SGD FY UTC GMT EST EDT CST CDT MST MDT PST PDT CET CEST AM PM
    THE AND FOR OF IN AT TO BY ON OR IS""".split()) | {m.upper() for m in _MONTHS}
_SUB = r"(?:\([A-Za-z0-9]{1,3}\)){0,4}"
_PUB = re.compile(r"(?<![\w/.-])(?P<n>\d{1,2}\s(?:CFR|C\.F\.R\.|U\.?S\.?C\.?)(?:\s(?:§+|[Pp]arts?|[Ss]ec(?:tion|\.))?)?|(?:Pub\.\sL\.|P\.L\.)(?:\sNo\.)?|"
                  r"(?:[A-Z][A-Za-z]{0,5}(?:[-/][A-Z]{1,6})?\s){1,4}?)\s?(?P<c>(?:[A-Z]{1,3}\s)?[A-Z]{0,8}-?\d[A-Za-z0-9]*(?:[-/._+:][A-Za-z0-9]+)*" + _SUB + ")")
_LABELLED = re.compile(r"(?<![\w-])(?P<l>%s)(?P<s>s?)\.?\s{1,2}(?:(?:no\.?|number|#|nr\.?)\s?)?(?P<v>\d{1,6}[A-Za-z]{0,2}(?:[-./:]\w{1,14}){0,5}%s|[A-Z]\s\d{1,4}|"
                       r"(?:X{0,2}(?:IX|IV|V?I{1,3})|X{1,2}|V)(?![\w-])|[A-Z]-?\d{1,4}|[A-Z](?![\w'-]|\.\w))(?![\w%%])" % (_LABEL_ALT, _SUB), re.I)
_LABELLED_LIST = re.compile(r"\s?(?:,\s?and|,|and|or|to|through|-|&)\s?(?P<v>\d{1,4}[A-Za-z]?|[IVX]{1,5}|[A-Z])(?![\w%.-]\w|\w)")
_MARK = re.compile(r"§+\s?(?P<v>\d+[A-Za-z]?(?:[-.]\d+[A-Za-z]?)*%s)" % _SUB)
_MIXED_ID = re.compile(r"(?<![\w/.,$€£-])[A-Za-z0-9\"]+(?:[-/._+:&][A-Za-z0-9\"]+)*%s(?![\w])" % _SUB)
_NUMBER_ID = re.compile(r"(?<![\w.,/$€£-])\d{3,6}(?:\s\d{2,4}){2,4}(?![\w,]|\.\d|\s(?:thousand|million|%))")
_VERB = re.compile(r"\s(?:is|was|has|and|or|for|the|at|in|of|on|to|from|with|did|had|will|shows?|gives?|covers?|serves?|runs?|ran|must|may|can|by|as|that|which|who|"
                   r"rotorcraft|airplanes?|equipment|stainless|failed|started|stopped|were|are|lists|says|states|describes|requires|allows|deals|sums)\b")


class Id(NamedTuple):
    start: int
    end: int
    text: str
    label: str            # "table", "unit" ... for a label with a short number, else ""
    value: str


def _is_code(w):
    """A word with figures that is an identifier and not a number with a unit."""
    if len(w) > MAX_ID or not re.search(r"\d", w):
        return False
    if re.search(r"[A-Za-z]", w):
        if re.fullmatch(r"\d+(?:st|nd|rd|th|s|x|X)", w):
            return False
        if re.fullmatch(r"\d[\d.,]*(?:-?[a-z]{2,})(?:-[a-z]+)*", w):
            return False                                    # 12-ft, 3-year-old, 64-bit
        if re.fullmatch(r"\d[\d.,]*(?:[xX]\d[\d.,]*)+|\d[\d.,]*(?:[kKMB]|MM|bn)|\d[\d.,]*[eE][-+]?\d+", w):
            return False
        m = re.fullmatch(r"(\d[\d.,]*)-?([A-Za-zµ°]+(?:/[A-Za-z0-9]+)*)", w)
        if m:
            u = _read_unit(m.group(2), 0)
            if u and u.end == len(m.group(2)):
                return False                                # 12kN, 24VAC
        if re.fullmatch(r"[a-z]+-\d+", w) and not re.match(r"db|rev|unit|no", w):
            return False                                    # mid-20
        return bool(re.search(r"[A-Z]|\d[a-z]|[a-z]\d", w))
    if '"' in w:
        return False
    parts = re.split(r"[-/._+:&]", w)
    if len(parts) > 2:
        return all(parts)
    if len(parts) < 2 or not all(parts) or re.search(r"[.:]", w):
        return False
    a, b = parts
    if not (a.isdecimal() and b.isdecimal()):
        return False
    if "-" in w:
        if a[0] == "0" and len(a) > 1 or b[0] == "0" and len(b) > 1:
            return True
        if int(a) >= int(b) and len(a) + len(b) > 3 and not (len(a) == 4 and len(b) == 2):
            return True
        return len(b) - len(a) >= 2 or len(a) >= 5
    return "/" in w and (len(a) + len(b) >= 5 or a == "1" and b == "0")


def _find_ids(t, blocked):
    """Identifiers in a summary. blocked(a, b) says if the place is taken."""
    found = []

    def add(a, b, label="", value=None):
        while b > a and t[b - 1] in ".,;:":
            b -= 1
        text = t[a:b]
        if len(text) > MAX_ID or blocked(a, b) or any(f.start < b and a < f.end for f in found):
            return False
        found.append(Id(a, b, text, label, value or text))
        return True

    for m in _MARK.finditer(t):
        add(m.start(), m.end(), "section", m.group("v"))
    pos = 0
    while True:
        m = _PUB.search(t, pos)
        if not m:
            break
        pos = m.end()
        name, core = m.group("n"), m.group("c").rstrip(".,:-/")
        end = m.start("c") + len(core)
        if name[0].isdecimal() or "." in name:
            add(m.start(), end)
            continue
        # Keep only the words directly in front that look like the name of a publisher.
        words = [(w.group(), m.start() + w.start()) for w in re.finditer(r"\S+", name)]
        k = len(words)
        while k and re.sub(r"[^A-Za-z]", "", words[k - 1][0]).isupper() and len(words[k - 1][0]) > 1 and words[k - 1][0] not in _NOT_PUBLISHER:
            k -= 1
        keep = words[k:]
        behind = t[end:end + 12]
        if not keep:
            pos = m.start("c") if words else m.end()
            continue
        known = any(p in _PUBLISHERS for w, _ in keep for p in re.split(r"[-/]", w))
        if re.fullmatch(r"\d+(?:\.\d+)?", core):
            if re.match(r",\d{3}|\s?%", behind) or _scale_at(t, end)[0]:
                continue
            if not known and (len(core) < 3 or "." in core or re.fullmatch(_YEAR, core) or _read_unit(t, end + (behind[:1] == " ")) or re.match(r"\s[a-z]{3}", behind) and not _VERB.match(behind)):
                continue
            if known and keep[-1][0] in ("US", "NASA", "NRC", "FAA", "NIST", "AR", "AS", "SR", "AN", "TO") and re.match(r"\s[a-z]{3}", behind) and not _VERB.match(behind):
                continue
        elif re.fullmatch(r"\d+-[a-z]{2,}(?:-[a-z]+)*", core) or not known and not _is_code(core) and not re.search(r"\d[-/]\d", core):
            continue
        add(keep[0][1], end)
    for m in _LABELLED.finditer(t):
        label, v = re.sub(r"\s+", " ", m.group("l").lower()), m.group("v")
        s = m.start("v")
        e = s + len(v.rstrip(".,:-/"))
        v = t[s:e]
        behind = t[e:e + 14]
        if not v[0].isdecimal() and v != v.upper():
            continue
        if re.match(r"\"?-[A-Za-z0-9]", behind) and not re.match(r"-[a-z]{2}", behind) or behind[:1] == '"':
            continue                               # line 6"-CW-2107
        if v.isdecimal():
            if re.match(r",\d{3}|\.\d|\s?%", behind) or _scale_at(t, e)[0] or re.fullmatch(_YEAR, v) and label != "model":
                continue
            u = _read_unit(t, e + 1) if behind[:1] in (" ", "-") else None
            if u and (label not in ("table", "section", "figure") or _is_share(u)):
                continue
            if t[m.start()].islower() and re.match(r"\s[a-z]{3}", behind) and not _VERB.match(behind) and not m.group("s"):
                if label not in ("unit", "phase", "table", "section", "building", "pump", "tank", "pier", "compressor", "runway", "well"):
                    continue
        elif re.fullmatch(r"\d+\.\d+", v) and label not in _DECIMAL_LABELS:
            continue
        elif v == "A" and re.match(r"\s[a-z]", behind) and not _VERB.match(behind):
            continue
        elif v == "I" and label not in ("phase", "part", "class", "type", "volume", "title", "table", "stage", "category", "section", "group"):
            continue
        if v.isdecimal() and len(v) >= 5 or _is_code(v) and not re.fullmatch(r"\d{1,3}[A-Z]|[A-Z]\d{1,2}|\d{1,2}-\d{1,2}|[\d.]+(?:\(\w+\))*", v):
            add(s, e)
            continue
        ok = add(m.start(), e, label, v)
        while ok and m.group("s"):
            m2 = _LABELLED_LIST.match(t, e)
            if not m2 or _read_unit(t, m2.end() + 1):
                break
            add(m2.start("v"), m2.end("v"), label, m2.group("v"))
            e = m2.end()
    for m in re.finditer(r"(?<![\w.,$€£/-])\d{7,14}(?![\w%-]|[.,/]\d)", t):      # 4500771932
        e = m.end()
        if not _scale_at(t, e)[0] and not (t[e:e + 1] == " " and _read_unit(t, e + 1)):
            add(m.start(), e)
    for m in _NUMBER_ID.finditer(t):
        if not all(len(g) == 3 for g in m.group().split()[1:]):
            add(m.start(), m.end())
    for m in _MIXED_ID.finditer(t):
        w = m.group()
        if w.count('"') == 1 and w.endswith('"') or not _is_code(w):
            continue
        plural = re.search(r"[A-Z0-9]s$", w) and re.search(r"[A-Z]", w)
        add(m.start(), m.end() - bool(plural))
    return sorted(found)


# ---------------------------------------------------------------------------
# 7. The document: lines, cells and headings
# ---------------------------------------------------------------------------
_COUNT_HEAD = re.compile(r"\b(?:qty|quantity|quantities|count|counts|number of|no\. of|nos|pcs|ea|each|pieces)\b", re.I)
_CUR_NAME = r"(?:EUR|USD|GBP|NOK|SEK|DKK|CHF|€|£|\$|US\$)"
_HEAD_SCALE = re.compile(
    r"(?P<k>\b(?:in\s)?thousands\b|\(thousand\b|\bin 1,?000|\(1,000|\b1,000 (?:hours|tons|units)|(?<![\d,.])000s?\b(?=\)|\s|$)|\$000|\bT€|\bk€|\b[Tk]EUR|\b%s k\b|\$K\b|"
    r"\bthousand (?:dollars|euros?|hours|tons|tonnes|units|persons|people|barrels)|\bthousand\b(?=[ \t]*(?:\)|\||$)))|"
    r"(?P<m>\b(?:in\s)?millions\b|\(million\b|\bmill\. |%s ?m(?:illion)?\b|\bM€|\$M\b|\bMEUR|\bMio\b|\bmillion (?:dollars|euros?|hours|tons|tonnes|units|persons|people|barrels)|\bmillion\b(?=[ \t]*(?:\)|\||$)))|"
    r"(?P<b>\b(?:in\s)?billions\b|\(billion\b|%s ?(?:bn|billion)\b|\$B\b)" % (_CUR_NAME, _CUR_NAME, _CUR_NAME), re.M | re.I)


def _scale_size(m):
    return 1e3 if m.group("k") else 1e6 if m.group("m") else 1e9


_AFTER_NUMBER = re.compile(r"\d[\d.,]*[\s-]?$")
_SCALE_HINT = re.compile(r"[Tt][Hh][Oo][Uu]|[Ii][Ll][Ll][Ii][Oo][Nn]|[Mm][Ii][Ll][Ll]\.|[Mm][Ii][Oo]\b|000|[TtKkMm](?:€|EUR|eur)|(?:[$€£]|USD|EUR|GBP|NOK|SEK|DKK|CHF) ?[kKmMbB]")
_BLOCK = 40                # lines above a number that can hold its heading


# An HTML table with one cell on each line: the heading of a number can stand hundreds of lines above it
_CELL = re.compile(r"<(t[dh])\b([^>]*)>(.*?)</t[dh]>", re.S)
_TAG = re.compile(r"<[^>]{0,200}>")
_NOTE_SIGN = re.compile(r"<sup>[^<]{0,12}</sup>|[*†‡]")
_ALONE = re.compile(r"\s*[$€£]?\s?[-+(]?\s?[$€£]?\s?\d[\d.,]*\s?\)?\s*$")
_TITLE_LINE = re.compile(r"[#*\s]*(?:table|exhibit|schedule|figure)\b|#|\[|\(", re.I)
_SIZE_WORD = re.compile(r"\b(?:(thousand)|(million)|(billion))s?\s(?:of\s)?$", re.I)


def _span(signs, kind):
    m = re.search(kind + r"span\s?=\s?[\"']?(\d{1,3})", signs)
    return max(1, int(m.group(1))) if m else 1


class _Doc:
    def __init__(self, text):
        self.t, self.places = _simplify(text)
        t = self.t
        self.style = _decimal_sign(t)
        self.order = _date_order(t)
        self.lines = [0] + [m.end() for m in re.finditer("\n", t)]
        self.looks = 0
        self.dates = _find_dates(t, self.order)
        self.times = _find_times(t, True)
        # where a figure belongs to a date or time and is no number
        self.taken = sorted([(d.start, d.end) for d in self.dates if d.form != "span"] + [(x.start, x.end) for x in self.times])
        self._squashed = None
        self._cells = {}
        self._columns = {}
        self._units = self._scales = self._percents = self._tables = None
        self.si_units = re.search(r"\b(?:MKS|SI)\b\s{1,9}units?\b", t[:200000], re.I) is not None

    def units_near(self, a, b, here, wanted):
        """Units of the wanted kind in the text a to b: (those that stand free or very near, those that
        belong to other numbers)."""
        if self._units is None:
            found = _all_units(self.t)
            self._units = [x[0] for x in found], found
            self._percents = [m.start() for m in _PERCENT_HEAD.finditer(self.t)]
        starts, found = self._units
        free, tied = {}, {}
        for i in range(bisect_right(starts, a - 1), min(bisect_right(starts, b), len(starts))):
            pos, u, number = found[i]
            if not _names(u) & wanted:
                continue
            if _is_share(u):
                k = bisect_right(self._percents, a)
                number = k >= len(self._percents) or self._percents[k] > b
            elif number and not _is_money(u) and abs(pos - here) <= 200:
                number = False
            (tied if number else free)[u.size, u.base] = u
        return list(free.values()), list(tied.values())

    @property
    def scales(self):
        """Words such as "in thousands" that do not belong to a number: (start, end, size)."""
        if self._scales is None:
            self._scales, t, done = [], self.t, 0
            for hint in _SCALE_HINT.finditer(t):           # a fast look first
                if hint.start() < done:
                    continue
                end = t.find("\n", hint.end(), hint.end() + 300)
                done = end if end >= 0 else hint.end() + 300
                for m in _HEAD_SCALE.finditer(t, max(0, hint.start() - 14), done):
                    if not _AFTER_NUMBER.search(t, max(0, m.start() - 12), m.start()):
                        self._scales.append((m.start(), m.end(), _scale_size(m)))
            self._scales = sorted(set(self._scales))
        return self._scales

    def place(self, a, b):
        return (a, b) if self.places is None else (self.places[a], self.places[b - 1] + 1)

    def line_no(self, pos):
        return bisect_right(self.lines, pos) - 1

    def line(self, k):
        a = self.lines[k]
        b = self.lines[k + 1] - 1 if k + 1 < len(self.lines) else len(self.t)
        return a, min(b, a + 1200)

    def cells(self, k):
        """The cells of line k as (start, end, column or None)."""
        if k in self._cells:
            return self._cells[k]
        a, b = self.line(k)
        s = self.t[a:b]
        out = []
        if "|" in s or "\t" in s:
            i = 0
            for col, part in enumerate(re.split(r"[|\t]", s)):
                p = part.strip()
                lead = len(part) - len(part.lstrip())
                out.append((a + i + lead, a + i + lead + len(p), col))
                i += len(part) + 1
        else:
            out = [(a + m.start(), a + m.end(), None) for m in re.finditer(r"\S+(?: \S+)*", s)]
        if len(self._cells) > 20000:
            self._cells.clear()
        self._cells[k] = out
        return out

    def cell_at(self, pos):
        k = self.line_no(pos)
        return k, next((c for c in self.cells(k) if c[0] <= pos < max(c[1], c[0] + 1)), None)

    def column(self, k, mine):
        """Texts above a cell: its heading, a row of units, the row above with words."""
        key = (k, mine)
        if key in self._columns:
            return self._columns[key]
        out, blank = [], 0
        la = self.lines[k]
        n = len(self.cells(k))
        for j in range(k - 1, max(-1, k - 1 - _BLOCK), -1):
            above = self.cells(j)
            if not any(c[1] > c[0] for c in above):
                blank += 1
                if blank > 2 or out:
                    break
                continue
            if (above[0][2] is None) != (mine[2] is None):
                if mine[2] is not None:
                    break
                continue
            if mine[2] is not None:
                hit = [c for c in above if c[2] == mine[2]] if abs(len(above) - n) <= 1 else []
            else:
                x0, x1, aa = mine[0] - la, mine[1] - la, self.lines[j]
                hit = [c for c in above if c[0] - aa < x1 + 2 and c[1] - aa > x0 - 2] if len(above) > 1 else []
            for c in hit:
                s = self.t[c[0]:c[1]]
                if re.match(r"[-+(<]?\s?[$€£]\s?\d", s):
                    s = s[re.search(r"[$€£]", s).start()]          # a sum of money in the first row
                    if s not in out:
                        out.append(s)
                elif re.search(r"[A-Za-z%$€£°\"]", s) and not re.match(r"[-+(<]?\s?\d[\d.,]*\s*[%A-Za-z)]*$", s):
                    out.append(s)
            if len(out) >= 4:
                break
        if len(self._columns) > 20000:
            self._columns.clear()
        self._columns[key] = out
        return out

    def head(self, pos):
        """(texts of the column, text directly in front, first cell of the row, other cells, is it a table)"""
        k, mine = self.cell_at(pos)
        cells = self.cells(k)
        row = self.t[max(self.lines[k], pos - 90):pos]
        m = None
        for m in re.finditer(r"\d[\d.,]*%?", row):
            pass
        near = row[m.end():] if m else row
        others = [self.t[c[0]:c[1]] for c in cells if c is not mine]
        first = others[0][:120] if others and cells[0] is not mine else ""
        table = mine is not None and (mine[2] is not None or len(cells) > 1)
        return (self.column(k, mine) if table else []), near, first, others[1:], table

    def table_heading(self, pos):
        """For a number that stands alone in a cell of an HTML table: the texts that can give its unit, the nearest
        first: (heading of its column, first cell of its row, caption and title). None for each other place."""
        t = self.t
        if self._tables is None:
            self._tables = [m.start() for m in re.finditer(r"<table\b", t)]
            self._table_heads = {}
        i = bisect_right(self._tables, pos)
        if not i or t.find("</table>", self._tables[i - 1], pos) >= 0:
            return None
        start = self._tables[i - 1]
        row = t.rfind("<tr", max(start, pos - 20000), pos)
        end = t.find("</tr>", pos, pos + 20000)
        if row < 0 or end < 0:
            return None
        cells, mine, column = [], None, 0
        for m in _CELL.finditer(t, row, end):
            if m.start(3) <= pos < m.end(3):
                mine = column, m.group(3)
            cells.append(m.group(3))
            column += _span(m.group(2), "col")
        if mine is None or not _ALONE.match(_TAG.sub(" ", _NOTE_SIGN.sub("", mine[1]))):
            return None
        if start not in self._table_heads:
            self._table_heads[start] = self._read_head(start)
        title, heads, width, head_end = self._table_heads[start]
        if pos < head_end:
            return None
        if width == column:
            above = [text for a, b, text in heads if a <= mine[0] < b]
        else:                                              # the columns cannot be counted: each heading can be the one
            above = [text for _, _, text in heads]
        return above, [_TAG.sub(" ", cells[0])[:300]] if mine[0] else [], title

    def _read_head(self, start):
        """(caption and title, headings as (first column, column after it, text), number of columns, end of the heading)"""
        t = self.t
        end = t.find("</table>", start, start + 20000)
        end = end if end >= 0 else min(len(t), start + 20000)
        title = [_TAG.sub(" ", m.group(1))[:600] for m in re.finditer(r"<caption[^>]*>(.*?)</caption>", t[start:end], re.S)]
        for line in reversed([x.strip() for x in t[max(0, start - 1500):start].split("\n") if x.strip()][-2:]):
            if not _TITLE_LINE.match(line):
                break
            title.append(line[:600])
            if line[0] not in "[(":
                break
        heads, taken, head_end, width = [], {}, start, 0
        for r, m in enumerate(re.finditer(r"<tr\b.*?</tr>", t[start:end], re.S)):
            cells = _CELL.findall(m.group())
            if r > 5 or not cells or any(kind != "th" for kind, _, _ in cells):
                break
            column = 0
            for _, signs, text in cells:
                while taken.get(column, 0) > r:
                    column += 1
                after = column + _span(signs, "col")
                for c in range(column, after):
                    taken[c] = r + _span(signs, "row")
                heads.append((column, after, _TAG.sub(" ", text)[:300]))
                column = after
            width, head_end = max(width, max(taken) + 1), start + m.end()
        return title, heads, width, head_end

    def in_date(self, a, b):
        i = bisect_right(self.taken, (a, 1 << 60))
        return bool(i) and self.taken[i - 1][1] >= b

    @property
    def squashed(self):
        """The text in capital letters without spaces and hyphens, to rule out identifiers fast."""
        if self._squashed is None:
            self._squashed = self.t.upper().translate({ord(c): None for c in " -\n\t\u00a0"})
        return self._squashed


# ---------------------------------------------------------------------------
# 8. Comparing numbers
# ---------------------------------------------------------------------------
def _hint(t, start, end):
    m = _HINT.search(t, max(0, start - 40), start)
    if m:
        return "about" if m.group("about") else "over" if m.group("over") else "under"
    m = re.compile(r"\s(?:or so|or more|or less)\b").match(t, end)
    return "about" if m else ""


_EPS = 1e-9


def _near(s, x, xstep, hint, converted=False):
    """How well the document's number x fits the summary's number s: (grade, words) or None.
    Grade 3: the same, 2: stands with rounding, 1: not clear."""
    v = s.value
    size = max(abs(v), abs(x), 1e-300)
    diff = abs(v - x)
    if diff <= _EPS * size:
        return 3, "the same value"
    if converted and diff <= (5e-3 if s.kind == "mixed" or s.kind == "words" and s.step < 1 else 2e-4) * size:
        return 3, "the same value in another unit"
    rough = s.step * 10 ** s.zeros                         # the last figure that is not a zero at the end
    if not converted and s.kind != "part" and xstep > rough * 1.0001:
        return None                                        # the summary is finer than the document
    counted = s.figures - s.zeros
    words = "the same value in another unit, rounded" if converted else "the same value, rounded"
    if diff <= s.step / 2 * (1 + 1e-6) + _EPS * size:
        if s.figures >= 2 or hint or diff <= (.005 if converted else .02) * size:
            return 2, words
        return 1, "one figure only, so the rounding is wide"
    if s.zeros and diff <= rough / 2 * (1 + 1e-6):
        if hint or counted >= 3 or converted and diff <= .01 * size:
            return 2, words
        return 1, "a rounded number without a word such as about"
    if diff <= .1 * size and abs(x / rough - round(x / rough)) > 1e-6 and (hint == "over" and v < x <= v + rough or hint == "under" and v - rough <= x < v):
        return 2, "the same value, rounded in the direction that the words give"
    if converted and diff <= .02 * size:
        return 1, "close to the value in another unit, but not exact"
    return None


_MONTH = 30 * 86400.0


def _sizes(u):
    """Months and years have more than one usual length."""
    if u.base == (("s", 1),):
        if u.size == 2629800:
            return (2629800.0, _MONTH)
        if u.size == 31557600:
            return (31557600.0, 31536000.0, 52 * 604800.0, 12 * _MONTH)
    return (u.size,)


def _compare_share(s, d, du, hint):
    """The summary has a fraction in words: two thirds."""
    if du is None:
        if d.kind in ("part", "ratio") or 0 < d.value < 1.5 and d.step < 1:
            x = d.value * 100
        else:
            return None
    elif _is_share(du):
        x = d.value * du.size
    elif "points" in _names(du) and abs(d.value - s.value * 100) < 1:
        return 1, "percent and percentage points are not the same"
    else:
        return None
    diff = abs(x - s.value * 100)
    if diff < 1e-6:
        return 3, "the same share"
    if diff <= 1 + 1e-6 or hint and diff <= 3 + 1e-6:
        return 2, "the same share, rounded"
    return (1, "close to the share") if diff <= 3 and d.kind != "ratio" else None


def _compare(s, d, du, hint):
    """The summary's number s against the document's number d with the unit du: (grade, words) or None."""
    su = s.unit
    if s.kind == "part" and su is None:
        return _compare_share(s, d, du, hint)
    if su is not None and _is_share(su):
        if du is None:
            if d.kind == "ratio":
                near = _near(s, d.value * 100, 0, hint)
                return (1, "the document gives a count and its total, not the share") if near and near[0] > 1 else None
            if d.kind == "part":
                diff = abs(d.value * 100 - s.value)
                return (3 if diff < 1e-6 else 2, "the same share") if diff <= min(.5, s.step / 2) + 1e-6 else None
            if d.value <= 20 and (d.step < 1 or d.noun.startswith("time")):
                near = _near(s, d.value * 100, d.step * 100, hint)
                return near and (near[0], "the same share as a decimal number")
            return None
        if "points" in _names(du):
            return (1, "percent and percentage points are not the same") if abs(s.value - d.value * du.size) <= s.step / 2 else None
        return _near(s, d.value * du.size, d.step * du.size, hint) if _is_share(du) else None
    if su is None:
        if du is None:
            return _near(s, d.value, d.step, hint)
        if _is_share(du) and (s.noun.startswith("time") or s.step < 1 and s.value <= 1.5):
            near = _near(s, d.value * du.size / 100, d.step / 100, hint)
            if near:
                return near[0], "the same share as a decimal number"
        near = _near(s, d.value, d.step, hint)
        return (1, "the document has a unit with this number, the summary has none") if near and near[0] > 1 else None
    if du is None:
        return None
    if su.base == du.base:
        if {su.size, du.size} == {1852.0, 1e-9}:           # nm can be nautical miles
            return _near(s, d.value, d.step, hint)
        best = None
        for a in _sizes(su):
            for b in _sizes(du):
                x = _convert(d.value, du._replace(size=b), su._replace(size=a))
                near = _near(s, x, d.step * b / a, hint, abs(a - b) > 1e-9 * a)
                if near and (best is None or near[0] > best[0]):
                    best = near
        return best
    a, b = _names(su), _names(du)
    if "points" in a and _is_share(du):
        return (1, "percent and percentage points are not the same") if abs(s.value * su.size - d.value) <= s.step / 2 else None
    if "deg" in a and "T" in b or "deg" in b and "T" in a:
        return _near(s, d.value, d.step, hint)
    if "T" in a and "T" in b:
        sign = -1 if d.negative else 1
        x = _convert(sign * d.value, du, su)
        if (x < 0) != s.negative and abs(x) > s.step:
            return None
        return _near(s, abs(x), d.step, hint, True)
    if "GBP" in a and du.base == (("N", 1),) or "GBP" in b and su.base == (("N", 1),):
        near = _near(s, d.value, d.step, hint)
        return near and (near[0], "the same value; pounds can be money")
    if a & _DOLLARS and b & _DOLLARS and not a & b:
        near = _near(s, d.value, d.step, hint)
        return (1, "dollars of two countries") if near and near[0] > 1 else None
    if a & _MONEY & b:                                     # $85 per hour and $85
        cents = (du.top or du.size) / (su.top or su.size)
        return _near(s, d.value * cents, d.step * cents, hint)
    per = dict(su.base).get("s", 0) - dict(du.base).get("s", 0)
    if abs(per) == 1 and a - {"s"} == b - {"s"} and a - {"s"}:
        long, short = (su, du) if per < 0 else (du, su)    # 413,000 kWh a year and 412,600 kWh per year
        if any(abs(short.size / long.size - x) < 1 for x in (86400, 604800, 2629800, 31557600)):
            near = _near(s, d.value, d.step, hint)
            return near and (near[0], near[1] + "; the time stands on one side only")
    if (a < b or b < a) and all(dict(su.base)[k] == dict(du.base)[k] for k in a & b) and abs(s.value - d.value) <= _EPS * abs(d.value):
        return 1, "the unit has a further part on one side"
    return None


# ---------------------------------------------------------------------------
# 9. The numbers of the document that can belong to a value of the summary
# ---------------------------------------------------------------------------
class Match(NamedTuple):
    grade: int
    start: int
    end: int
    reason: str
    rank: int


_BIG_IN_TEXT = (
    (1e3, r"thousand|tausend|\b000|'000|\b1,000|\d ?[kK]\b|\$K|k€|T€|[Tk]EUR"),
    (1e6, r"million|mill\.|mio|mln|\d ?M\b|\$M|M€|MEUR|\bMM\b|%s ?m\b" % _CUR_NAME), (1e9, r"billion|mrd|bn\b|\d ?B\b|milliarden"),
    (1e12, r"trillion"), (100.0, r"\bhundred\b"), (1e5, r"hundred\s+thousand"), (1e8, r"hundred\s+million"), (12.0, r"\bdozen\b"))
_RATIO = re.compile(r"(?<![\w.,/-])(\d[\d,]{0,11}|%s)\s(?:[A-Za-z]{1,16}\s)?(?:of|out of|in every|in|von)\s{1,2}(?:(?:the|a|its|all|total of|a total of|every)\s{1,2})?"
                    r"(\d[\d,]{0,11}|%s)(?![\w%%]|[.,]\d|\s?(?:%%|percent))" % (_UNITW, _UNITW), re.I)


# Of 48 bolts, 12 were replaced; 48 bolts, of which 12; 48 bolts, 12 of them
_THINGS = r"(?:\s[A-Za-z][A-Za-z-]*){1,6}"
_TOTAL_FIRST = tuple(re.compile(form % {"n": r"(?<![\w.,/-])(\d[\d,]{0,11}|%s)(?![\w%%]|[.,]\d|\s?(?:%%|percent))" % _UNITW, "x": _THINGS}, re.I) for form in (
    r"\bof\s(?:the\s|all\s|its\s|these\s|a\stotal\sof\s)?%(n)s%(x)s,\s(?:only\s|just\s|about\s)?%(n)s",
    r"%(n)s%(x)s,?\s(?:and\s)?of\s(?:which|whom|these|them|those),?\s(?:only\s|just\s|about\s)?%(n)s",
    r"%(n)s%(x)s,?\s(?:and\s)?(?:only\s|just\s|about\s)?%(n)s\s(?:of\s(?:which|whom|these|them|those)|to each)\b"))


def _small(s):
    s = s.replace(",", "").lower()
    return int(s) if s.isdecimal() else _ONES.get(s) or _TENS.get(s) or 0


class _Numbers:
    """Reads the numbers of the document one time and compares each one with the values
    of the summary that its figures can fit."""

    def __init__(self, doc, wanted, summary):
        self.doc, self.wanted = doc, wanted
        self.hints = [_hint(summary, w.start, w.end) for w in wanted]
        self.down = [_carries_minus(summary, w.start, w.end) for w in wanted]
        self.found = [[] for _ in wanted]
        self.refused = [None] * len(wanted)   # a near miss, for the reason
        self.looks = [0] * len(wanted)
        self.stopped = [False] * len(wanted)
        self.cache = {}
        self.last = -1, None                  # the last context
        self.windows = self._windows()

    def _windows(self):
        """For each value the intervals in which the plain figures of a match can be."""
        t = self.doc.t[:3000000]
        big = [1.0] + [f for f, form in _BIG_IN_TEXT if re.search(form, t, re.I)]
        letters = re.search(r"[A-Za-z%°$€£\"'µ]", t) is not None
        out = []
        for w in self.wanted:
            slack = max(w.step * 10 ** w.zeros * 1.01, abs(w.value) * .021)
            lo, hi = w.value - slack, w.value + slack
            sizes = [1.0]
            if w.kind == "part" and w.unit is None:
                lo, hi = w.value * 100 - 3.1, w.value * 100 + 3.1
                sizes = [1.0, 100.0]
            elif w.unit is None or _is_share(w.unit):
                sizes = [1.0, 100.0, .01]
            elif _is_money(w.unit):
                sizes = [1.0, 100.0, .01]
            elif "T" in _names(w.unit):
                out.append([(-1e12, 1e12)])
                continue
            elif letters:
                sizes += [f / w.unit.size for f in self._unit_sizes(w.unit.base)]
            spans = []
            for a, b in sorted((lo / f / g, hi / f / g) for f in sizes for g in big):
                if spans and a <= spans[-1][1]:
                    spans[-1] = (spans[-1][0], max(b, spans[-1][1]))
                else:
                    spans.append((a, b))
            out.append(spans)
        return out

    def _unit_sizes(self, base):
        """Sizes of all units of this kind that can stand in the document."""
        sizes = {size for size, b in _ATOMS.values() if tuple(sorted(b.items())) == base}
        if not hasattr(self.doc, "units"):
            self.doc.units, seen = set(), set()
            for m in re.finditer(r"(?:(?<=\d)|(?<=\d[ -])|(?<=[(\[/ ,\n\t|]))(?=([A-Za-zµ°][A-Za-zµ°0-9²³·/.()⁻ -]{0,28}))", self.doc.t[:2000000]):
                s = m.group(1)
                if s not in seen and len(seen) < 20000:
                    seen.add(s)
                    u = _read_unit(s, 0)
                    if u:
                        self.doc.units.add((u.size, u.base))
        sizes |= {size for size, b in self.doc.units if b == base}
        if base == (("s", 1),):
            sizes |= {_MONTH, 31536000.0}
        if base == (("m", 1),):
            sizes |= {1e-9, 1852.0}
        return sizes

    def fits(self, value):
        """The numbers of the wanted values that plain figures with this value can fit."""
        out = []
        for k, spans in enumerate(self.windows):
            i = bisect_right(spans, (value, 1e300))
            if i and value <= spans[i - 1][1]:
                out.append(k)
        return tuple(out)

    def candidates(self, token):
        hit = self.cache.get(token)
        if hit is None:
            hit = tuple((r, f) for r in _readings(token, self.doc.style) for f in (self.fits(r.value),) if f)
            if not hit and "," in token and len(token) <= MAX_FIGURES and not _readings(token, None):
                hit = None                                 # 254,14,00 is a list
            if len(self.cache) > 300000:
                self.cache.clear()
            self.cache[token] = hit
        return hit

    def look(self, a, b, r, who, kind="figures"):
        doc = self.doc
        who = [k for k in who if len(self.found[k]) < MAX_PLACES and not self.stopped[k]]
        if not who:
            return
        doc.looks += 1
        for k in who:
            self.looks[k] += 1
            if self.looks[k] > MAX_LOOKS_ONE or doc.looks > MAX_LOOKS_ALL:
                self.stopped[k] = True
        d = None if kind == "figures" and doc.in_date(a, b) else _around(doc.t, a, b, r, kind, doc.style)
        if d is None or kind == "figures" and d.unit is None and _BEFORE_LABEL.search(doc.t, max(0, a - 16), a):
            return
        for k in who:
            self.one(k, d)

    def one(self, k, d):
        s, hint, rank = self.wanted[k], self.hints[k], 0
        got = None
        if d.unit is not None:
            got = _compare(s, d, d.unit, hint)
            if d.shared and s.unit is None:
                got = _compare(s, d, None, hint)
            if got is None and _is_money(d.unit) and s.unit is not None and _is_money(s.unit):
                got = self.scaled(k, d)
        elif s.unit is None:
            got = _compare(s, d, None, hint)
            if got is None or got[0] < 2:
                got = self.scaled(k, d) or got
        else:
            got, rank = self.headed(k, d)
        if got is None and s.unit is not None and d.kind == "figures" and (d.unit is None or _is_money(d.unit) and _is_money(s.unit)):
            got, rank = self.table_unit(k, d), 0
        if got is None:
            if d.unit is not None and s.unit is not None and abs(d.value - s.value) <= _EPS * abs(s.value):
                self.refused[k] = self.refused[k] or (d.start, d.end, "The document has this number with another unit.")
            return
        grade, words = got
        if not (d.sure and s.sure):
            grade, words = min(grade, 1), "the comma or point can be read in two ways"
        if d.negative != s.negative and s.value and not (s.unit and "T" in _names(s.unit) and d.unit and "T" in _names(d.unit) and s.unit.base != d.unit.base):
            if not self.down[k] and not (s.negative and _carries_minus(self.doc.t, d.start, d.end)):
                grade, words = min(grade, 1), "the sign is different"
        self.found[k].append(Match(grade, d.start, max(d.end, d.b), words, rank))

    def table_unit(self, k, d):
        """A number alone in a cell has the unit of its own table: "in million gallons" in the caption. The heading of
        the column goes before the row, and the row before the caption. One with another unit ends the search."""
        s, hint = self.wanted[k], self.hints[k]
        if not any(_near(s, d.value * g, d.step * g, None) or _compare(s, d._replace(value=d.value * g, step=d.step * g), s.unit, hint)
                   for g in (1, 1e3, 1e6, 1e9)):
            return None
        for texts in self.doc.table_heading(d.a) or ():
            units = False
            for text in texts:
                general = _HEAD_SCALE.search(text)
                general = _scale_size(general) if general else 1
                found = [(pos, u) for pos, u, number in _all_units(text) if not number]
                if d.unit is not None:                      # "$818.4" in a table "in millions"
                    found = [(pos, u) for pos, u in found if not _is_money(u)] + ([(0, d.unit)] if general > 1 else [])
                for pos, u in found:
                    units = True
                    m = _SIZE_WORD.search(text[max(0, pos - 14):pos])
                    size = (1e3 if m.group(1) else 1e6 if m.group(2) else 1e9) if m else general
                    got = _compare(s, d._replace(value=d.value * size, step=d.step * size), u, hint)
                    if got and got[0] > 1:
                        return got[0], got[1] + "; the unit stands in the heading of the table"
            if units:
                return None
        return None

    def scaled(self, k, d):
        """The heading says "in thousands"."""
        s = self.wanted[k]
        if s.value < 1000 or d.kind != "figures" or not d.sure:
            return None
        for g in (1e3, 1e6, 1e9):
            near = _near(s, d.value * g, d.step * g, self.hints[k])
            if near and self.head_scale(d) == g:
                return near[0], "the same value; the heading gives the scale"
        return None

    def head_scale(self, d):
        doc, t = self.doc, self.doc.t
        column, near, first, _, _ = doc.head(d.a)
        self.strong = True                                 # the scale stands in the heading of this table
        for s in column + [near, first]:
            m = _HEAD_SCALE.search(s)
            if m:
                return _scale_size(m)
        k = doc.line_no(d.a)
        scales = doc.scales
        i = bisect_right(scales, (doc.lines[k], 0, 0))
        if i and scales[i - 1][0] >= max(doc.lines[max(0, k - 60)], d.a - 6000):
            _, end, size = scales[i - 1]
            self.strong = t.count("\n", end, d.a) < 30 and len(re.findall(r"\n[ \t]*(?=\n)", t[end:d.a])) < 2
            return size
        self.strong = False
        end = doc.line(k)[1]
        i = bisect_right(scales, (end, 0, 0))
        return scales[i][2] if i < len(scales) and scales[i][0] < end + 700 else None

    def context(self, pos):
        """The units in the heading of the column and in the row of a number, kept for the next value."""
        if self.last[0] != pos:
            column, near, first, others, table = self.doc.head(pos)
            in_column = [u for c in column for u in _head_units(c)]
            in_row = _head_units(near) + (_head_units(first) if first not in near else []) + [u for o in others[:40] if len(o) < 14 for u in _head_units(o, True)]
            self.last = pos, (near, table, in_column, in_row, _COUNT_HEAD.search(" ".join(column + [near])) is not None)
        return self.last[1]

    def headed(self, k, d):
        """The summary has a unit, the document's number has none: look at the heading.
        Gives (grade and words, rank of the place)."""
        s, hint, doc = self.wanted[k], self.hints[k], self.doc
        if _is_share(s.unit):
            direct = _compare(s, d, None, hint)
            if direct:
                return direct, 0
        near, table, in_column, in_row, count_head = self.context(d.a)
        plain = _near(s, d.value, d.step, hint)
        numbers = [d]
        if s.value >= 1000 and d.sure:
            g = self.head_scale(d)
            if g:
                big = d._replace(value=d.value * g, step=d.step * g)
                numbers = [d, big]
                if self.strong and _is_money(s.unit):
                    numbers = [big]
                    if plain:
                        self.refused[k] = self.refused[k] or (d.start, d.end, "The document has this number, but its heading gives another scale.")
                        plain = None

        def best(units, where):
            top = None
            for u in units:
                for n in numbers:
                    got = _compare(s, n, u, hint)
                    if got and (top is None or got[0] > top[0]) and not (got[0] == 1 and "further part" in got[1]):
                        top = got
            return top and (top[0], top[1] + "; the unit stands " + where)

        got = best(in_column, "in the heading")
        if got:
            return got, 0
        got = best(in_row, "in the same row")
        if got:
            return got, 1
        if in_column or in_row or count_head and not _is_money(s.unit):
            if plain and plain[0] == 3:
                self.refused[k] = self.refused[k] or (d.start, d.end, "The document has this number, but its heading or row gives another unit.")
            return None, 0
        if d.noun and not table and not d.shared and len(d.noun.split()[0]) > 2:
            if plain and plain[0] == 3:
                self.refused[k] = self.refused[k] or (d.start, d.end, "The document has this number for another thing.")
            return None, 0
        # title, sentence and lines around
        a = max(doc.lines[max(0, doc.line_no(d.a) - _BLOCK)], d.a - 2500)
        loose, tied = doc.units_near(a, d.b + 700, d.a, _names(s.unit) | ({"T"} if "deg" in _names(s.unit) else {"deg"} if "T" in _names(s.unit) else set()))
        got = best(loose, "in the text around")
        if got:
            return got, 2
        got = best(tied, "in the text around, but with other numbers")
        if got:
            sum_in_table = _is_money(s.unit) and table and d.figures >= 4 and not d.noun
            return (got if sum_in_table else (1, got[1])), 2
        if not plain and len(numbers) == 1 and numbers[0] is not d:
            plain = _near(s, numbers[0].value, numbers[0].step, hint)
        if plain and plain[0] > 1:
            if s.unit.size == 1 and doc.si_units and _names(s.unit) <= {"m", "s", "N", "T", "V", "A", "Hz"}:
                return (2, plain[1] + "; the document says that all units are SI units"), 2
            return (1, "the document has the number, but no unit near it"), 3
        return None, 0

    def read(self):
        doc, t = self.doc, self.doc.t
        special = set()
        for m in _SCI.finditer(t):
            r = _sci_at(m, doc.style)
            if r and len(special) < 200000:
                special.add(m.start("m"))
                who = self.fits(r.value)
                if who:
                    self.look(m.start("m"), m.end(), r, who, "power")
        for m in _NUM.finditer(t):
            hit = self.candidates(m.group())
            if hit is None:
                for m2 in re.finditer(r"\d+(?:\.\d+)?", m.group()):
                    a, b = m.start() + m2.start(), m.start() + m2.end()
                    for r, who in self.candidates(m2.group()) or ():
                        self.look(a, b, r, who, "listed")
            elif hit and m.start() not in special:
                for r, who in hit:
                    self.look(m.start(), m.end(), r, who)
        for m in _SPACED.finditer(t):
            for r, who in self.candidates(m.group()) or ():
                self.look(m.start(), m.end(), r, who, "spaced")
        for m in _CUT.finditer(t):
            token = re.sub(r"\s", "", m.group())
            sure = re.search(r"[.,]\d{3}(?:\D|$)", token) is not None
            for r, who in self.candidates(token) or ():
                self.look(m.start(), m.end(), r if sure else r._replace(sure=False), who, "cut")
        for m in _MIXED.finditer(t):
            r, kind = _mixed_at(m)
            who = self.fits(r.value) if r else ()
            if who:
                self.look(m.start(), m.end(), r, who, kind)
        for n in [_feet_at(m) for m in _FEET_IN.finditer(t)] + _compounds(t):
            for k, w in enumerate(self.wanted):
                if w.unit is not None and w.unit.base == n.unit.base and len(self.found[k]) < MAX_PLACES:
                    self.one(k, n)
        self.words()
        shares = [k for k, w in enumerate(self.wanted) if w.kind == "part" and w.unit is None or w.unit is not None and _is_share(w.unit)]
        ratios = [(m, _small(m.group(1)), _small(m.group(2))) for m in _RATIO.finditer(t)] if shares else []
        for form in _TOTAL_FIRST if shares else ():
            ratios += [(m, _small(m.group(2)), _small(m.group(1))) for m in form.finditer(t)]
        for m, x, y in ratios:
            if not x or x >= y or 1900 < y < 2100 and re.search(r"\sin\s", m.group()):
                continue
            kind = "part" if y in (100, 1000, 10000, 1000000) and re.search(r"\sin\s", m.group()) else "ratio"
            n = Num(m.start(), m.end(), x / y, 1e-6, 9, 0, None, False, kind, True, "", False, m.start(), m.end())
            for k in shares:
                if len(self.found[k]) < MAX_PLACES:
                    self.one(k, n)

    def words(self):
        t = self.doc.t
        for m in _WORDNUM.finditer(t):
            x = _word_value(m.group())
            if x is None:
                continue
            part, end = _and_part(t, m.end())
            x += part
            who = set(self.fits(x)) | set(self.fits(x * (_scale_at(t, end)[0] or 1.0)))
            if who and not (m.group().lower() == "one" and not part and not _read_unit(t, end + 1)):
                self.look(m.start(), end, _word_reading(x, part), who, "words")
        if self.doc.style == "," or re.search(r"\b(?:der|die|und|les|des|los|las|il)\b", t[:20000]):
            for m in _OTHERWORD.finditer(t):
                x = float(_OTHER_WORDS[m.group().lower()])
                who = self.fits(x)
                if who:
                    self.look(m.start(), m.end(), _word_reading(x, 0), who, "words")
        for m in _FRACTION.finditer(t):
            f = _fraction_at(t, m)
            who = self.fits(f[0]) if f else ()
            if who:
                self.look(f[1], f[2], Reading(f[0], 1e-3, 3, 0, True), who, "part")
        # "a gallon", "per gallon" for "one gallon"
        for k, w in enumerate(self.wanted):
            if w.value == 1.0 and w.unit is not None and not self.found[k] and not _is_money(w.unit) and not _is_share(w.unit):
                for n, m in enumerate(re.finditer(r"\b(?:an?|per|every)\s", t)):
                    u = _read_unit(t, m.end())
                    if n > MAX_LOOKS_ONE:
                        break
                    if u and u.base == w.unit.base and abs(u.size - w.unit.size) < 1e-9 * u.size:
                        self.found[k].append(Match(2, m.start(), u.end, "the same value, written with a", 0))
                        break


_HEAD_BRACKET = re.compile(r"[\[(,]\s?(?:in\s)?([A-Za-zµ°%$€£¥\"'][^\])(,\n]{0,24})")
_HEAD_WORD = re.compile(r"(?<![A-Za-z0-9])(?:[A-Za-zµ°]+(?:/[A-Za-z0-9²³]+)+|°\s?[CFR]|[A-Za-z]+(?:\.|\b)|[%$€£¥])")


@lru_cache(maxsize=20000)
def _head_units(s, whole=False):
    """Units in a heading or a label. Weak letters count only in brackets, behind a comma or alone."""
    s = s.strip()
    if not s:
        return []
    if len(s) <= 26:
        u = _read_unit(s, 0)
        if u and u.end >= len(s) - 1:
            return [u]
    if whole:
        return []
    out = []
    for m in _HEAD_BRACKET.finditer(s):
        w = m.group(1).strip()
        u = _read_unit("°" + w if w in ("F", "C") else w, 0)
        if u and (u.end >= len(w) - 1 or not _is_weak(w)):
            out.append(u)
    for m in _HEAD_WORD.finditer(s):
        w = m.group().rstrip(".")
        before, after = s[:m.start()], s[m.end():]
        if _is_weak(w) and not (w.lower() in _LONG_WEAK and (not before and w[-1] == "s" and len(w) > 3 or re.search(r"(?:\b(?:in|per)\s|[=:(-]\s?)$", before) or re.match(r"\s*[=:]|\s*$", after))):
            continue
        u = _read_unit(s, m.start())
        if u:
            out.append(u)
        if len(out) > 12:
            break
    return out


_PERCENT_HEAD = re.compile(r"(?:\((?:in\s)?|\bin\s|\bas\s(?:a\s)?)(?:percent|%|per cent|pct)", re.I)


_FREE_WORD = re.compile(r"(?<![A-Za-z0-9])(?:[A-Za-zµ°]+(?:/[A-Za-z0-9²³]+)*|[%$€£¥]|°\s?[CF])")
_FIRST_WORDS = {"square", "cubic", "sq", "cu", "deg", "degrees", "degree", "nautical", "parts", "basis", "percentage", "metric", "short", "long",
                "kilowatt", "megawatt", "gigawatt", "terawatt", "per", "us", "canadian", "australian"}


def _all_units(t):
    """Units in the text, not the weak ones, which are also words: (place, unit, belongs to a number)."""
    out, no_unit = [], {}
    for m in _FREE_WORD.finditer(t):
        w = m.group()
        skip = no_unit.get(w)
        if skip is None:
            first = re.split(r"[/ ]", w[:40])[0]
            skip = no_unit[w[:40]] = not (_look_up(first) or first.lower() in _FIRST_WORDS or first in ("F", "C", "$") or "°" in first)
            if len(no_unit) > 200000:
                no_unit.clear()
        if skip:
            continue
        if _is_weak(w):
            before = t[max(0, m.start() - 8):m.start()]
            if not (w.lower() in _LONG_WEAK and re.search(r"(?:\bin|\bare|\bof|\()\s?$", before) or re.search(r"[(\[]\s?$", before) and re.match(r"\s?[)\]]", t[m.end():m.end() + 2])):
                continue
        u = _read_unit("°" + w, 0) if w in ("F", "C") else _read_unit(t, m.start())
        if u is not None:
            number = re.search(r"\d[\s-]{0,2}$", t[max(0, m.start() - 4):m.start()]) or _is_money(u) and re.match(r"\s?\d", t[m.end():m.end() + 2])
            out.append((m.start(), u, bool(number)))
    return out


# ---------------------------------------------------------------------------
# 10. Looking for one identifier
# ---------------------------------------------------------------------------
_GAP = r"[\s-]{0,4}"
_GAP_ANY = r"[\s\-./_:+,()]{0,3}"
_FURTHER = re.compile(r"[-/.:+][A-Za-z0-9]")
_NOT_FURTHER = re.compile(r"-[a-z]{3}|\.[A-Z][a-z]|:\s|/[A-Z]{1,4}-?\d")


def _key(text):
    return re.sub(r"[\s-]+", "", text).upper()


def _pattern(chars, gap=_GAP):
    return gap.join(re.escape(c) for c in chars)


def _find_code(doc, text, gap=_GAP):
    """Places of an identifier: list of (grade, start, end, reason)."""
    key = _key(text) if gap is _GAP else re.sub(r"[^A-Za-z0-9]", "", text).upper()
    if len(key) < 2 or gap is _GAP and key not in doc.squashed:
        return []
    t, out = doc.t, []
    pat = re.compile(r"(?<![A-Za-z0-9])" + _pattern(key, gap), re.I)
    same = _key(text) == text.upper().replace("-", "")
    for n, m in enumerate(pat.finditer(t)):
        if n > 20000 or len(out) >= MAX_PLACES:
            break
        a, b = m.span()
        before, after = t[a - 1:a] if a else "", t[b:b + 1]
        if after.isascii() and after.isalnum() and not (after == "s" and not t[b + 1:b + 2].isalnum()):
            continue
        if before in tuple(".,") and key[0].isdecimal() and t[max(0, a - 2):a - 1].isdecimal():
            continue
        grade, why = 3, "the same identifier" if t[a:b].upper() == text.upper() else "the same identifier with other hyphens, spaces or letters"
        if _FURTHER.match(t, b) and not _NOT_FURTHER.match(t, b):
            grade, why = 1, "the document has a longer identifier that starts with this one"
        elif re.compile(r"\([a-z0-9]{1,3}\)").match(t, b) and key[-1].isdecimal():
            grade, why = 2, "the same identifier; the document names a part of it"
        if before in tuple("-/._") and t[max(0, a - 2):a - 1].isalnum() and not (
                " " in text and re.compile(r"(?<![\w-])[A-Za-z]{4,}-$").search(t, max(0, a - 20), a)):
            grade, why = 1, "the document has a longer identifier that ends with this one"
        if grade == 3 and t[a:b].upper() != text.upper():
            if re.search(r"[ ]([A-Za-z])$", t[a:b]) and not re.search(r"[\s-][A-Za-z]$", text) and re.match(r"\s[a-z]", t[b:b + 2]):
                grade, why = 1, "the last letter can be a word of the sentence"
            if key.isdecimal() and same and re.search(r"\d[ \u00a0]+\d", t[a:b]):
                grade, why = 1, "the figures stand in several groups"
        out.append((grade, a, b, why))
    return out


def _cut_code(doc, text):
    """An identifier that a table cell cuts in two: the rest stands in one of the next rows."""
    key, t = _key(text), doc.t
    if len(key) < 5:
        return []
    for n, m in enumerate(re.finditer(r"(?<![A-Za-z0-9])" + _pattern(key[:3]), t, re.I)):
        if n > 2000:
            break
        i, j = m.end(), 3
        while j < len(key) and i < len(t):
            if t[i].upper() == key[j]:
                i, j = i + 1, j + 1
            elif t[i] == "-" and t[i + 1:i + 2].isalnum() or t[i] == " " and t[i + 1:i + 2].isalnum():
                i += 1
            else:
                break
        if j >= len(key) or not re.compile(r"-?[ ]*(?:$|\n|\||\t|\s{2})").match(t, i):
            continue
        k, mine = doc.cell_at(m.start())
        for row in range(k + 1, min(k + 4, len(doc.lines))):
            for c in doc.cells(row):
                if mine is None or c[1] <= c[0] or (c[2] is None) != (mine[2] is None):
                    continue
                col = c[0] - doc.lines[row]
                if c[2] == mine[2] if c[2] is not None else min(abs(col - (x - doc.lines[k])) for x in (mine[0], m.start())) <= 2:
                    word = re.compile(r"-?\s?[\w./-]+").match(t, c[0], c[1])
                    if word and _key(word.group()) == key[j:]:
                        return [(3, m.start(), word.end(), "the same identifier; a table cell cuts it in two")]
    return []


def _series(doc, text):
    """Identifiers that the document names in a short list or a range: D-40869, -72, -74; M-310 to M-316."""
    m = re.match(r"(.*?)(\d+)$", text)
    if not m or not m.group(1) and len(m.group(2)) < 4:
        return []
    front, number = _key(m.group(1)), m.group(2)
    t, n, size = doc.t, int(number), len(number)
    if len(number) > 12 or front and front not in doc.squashed:
        return []
    pf = _pattern(front) + _GAP if front else ""
    first = re.compile(r"(?<![A-Za-z0-9])" + pf + r"(\d{1,%d})(?!\d)" % (size + 1), re.I)
    more = re.compile(r"\s{0,3}(?P<k>,\s?and|,\s?&|,|;|and|&|or|/|to|through|thru|-|bis)\s{0,3}(?P<p>%s)?-?(?P<n>\d{1,%d})(?![\d\w])" % (pf or "(?!)", size + 1), re.I)
    for c, m in enumerate(first.finditer(t)):
        if c > 5000:
            break
        last, i = m.group(1), m.end()
        for _ in range(40):
            m2 = more.match(t, i)
            if not m2:
                break
            piece, sign = m2.group("n"), m2.group("k").lower()
            full = piece if len(piece) >= len(last) else last[:len(last) - len(piece)] + piece
            if len(full) == size:
                if sign in ("to", "through", "thru", "bis") or sign == "-" and m2.group("p"):
                    if int(last) <= n <= int(full) and int(full) - int(last) < 10000:
                        return [(2, m.start(), m2.end(), "the document names a range that has this identifier in it")]
                if int(full) == n:
                    return [(3, m.start(), m2.end(), "the document names this identifier in a short list")]
            last, i = full, m2.end()
    m = re.match(r"(.{4,}?)(-\w{1,4})$", text)          # "-02" in a cell below "D-40869-01"
    if m and _key(m.group(1)) in doc.squashed:
        m2 = re.search(r"(?:^|\n|\||\t|\s{2})[ \t]*(%s)(?=[ \t]*(?:\||\t|\n|\s{2}|$))" % re.escape(m.group(2)), t, re.I)
        if m2:
            return [(2, m2.start(1), m2.end(1), "the short form of this identifier stands in a table")]
    return []


def _number_forms(v):
    """A short number of a label in figures, Roman figures and words."""
    forms = [re.escape(v).replace(r"\-", r"\s?-\s?")]
    n = _ROMAN.get(v) or (int(v) if v.isdecimal() and len(v) < 3 else 0)
    if v in _ROMAN:
        forms.append(str(n))
    elif n in _TO_ROMAN:
        forms.append(_TO_ROMAN[n])
    if 0 < n < 20:
        forms.append(next(w for w, x in _ONES.items() if x == n))
    if re.fullmatch(r"[A-Z]\s\d+", v):
        forms.append(v[0] + r"\s?-?\s?" + v.split()[1])
    return "(?:%s)" % "|".join(forms)


_AND_SO_ON = r"\s{0,2}(?:,\s?and|,\s?&|,|and|&|or|/|to|through|thru|-|bis)\s{0,2}"


def _find_label(doc, f):
    """Table 4, Unit 3, Phase II, Section 5.2."""
    t, label, v = doc.t, f.label, f.value
    names = _ALIAS.get(label, {label})
    alt = "(?:%s)" % "|".join(re.escape(n).replace(r"\ ", r"\W{1,3}") for n in sorted(names, key=len, reverse=True))
    form = _number_forms(v)
    letter = len(v) == 1 and v.isalpha()
    pat = re.compile(r"(?<![A-Za-z])%s(?:s|es)?\.?[\s:=#(-]{0,4}(?:(?:no|number|nr|num|code)\.?[\s:=#]{0,4})?(?P<v>%s)(?![A-Za-z0-9]|[.-]\d|\.[A-Z0-9])" % (alt, form), re.I)
    for n, m in enumerate(pat.finditer(t)):
        if n > 1000:
            break
        if not (letter and m.group("v").islower()):
            return [(3, m.start(), m.end(), "the same label and number")]
    # lists: Units 2, 3 and 4; Phases I-III
    want = _ROMAN.get(v) or (int(v) if v.isdecimal() else None)
    lst = re.compile(r"(?<![A-Za-z])%s(?:s|es)?\.?[\s:#]{0,3}(?:(?:nos?|numbers?)\.?\s?)?(\w{1,7}(?:[.-]\d{1,4})?(?:%s\w{1,7}(?:[.-]\d{1,4})?){1,24})" % (alt, _AND_SO_ON), re.I)
    for n, m in enumerate(lst.finditer(t)):
        if n > 5000:
            break
        last = None
        for sign, w in re.findall(r"(,|\band\b|&|\bor\b|/|\bto\b|\bthrough\b|\bthru\b|-|\bbis\b)?\s*(\w+(?:[.-]\d+)?)", m.group(1)):
            x = int(w) if w.isdecimal() else _ROMAN.get(w)
            if w == v or x is not None and x == want:
                return [(3, m.start(), m.end(), "the document names it in a list")]
            if sign in ("to", "through", "thru", "-", "bis") and None not in (want, last, x) and last < want < x:
                return [(2, m.start(), m.end(), "the document names a range that has it in it")]
            if x is None and not re.fullmatch(r"[A-Z]|\d+[A-Z]?(?:[.-]\d+)?|and|or|to", w):
                break
            last = x
    # a heading "5.2 Results", a cell "II" below the heading "Phase", a list of contents "9-4. Cost"
    label_word = re.compile(r"(?<![A-Za-z])%s(?:s|es)?(?![A-Za-z])" % alt, re.I)
    known = label_word.search(t) is not None
    parts = re.search(r"[.-]", v) is not None
    m = re.search(r"(?:^|\n|\|)[ \t#*]{0,20}(?P<v>%s)(?=[.):]?(?:[ \t]|\||\n|$))" % form, t)
    if m and (label in _DECIMAL_LABELS and (parts or re.compile(r"[.):]?[ \t]+[A-Z]").match(t, m.end())) or known):
        return [(3 if parts else 2, m.start("v"), m.end("v"), "the number stands at the start of a heading or row")]
    unclear = []
    for n, m in enumerate(re.finditer(r"(?<![A-Za-z0-9.,/-])%s(?![A-Za-z0-9]|[.,-]\d|%%)" % form, t)):
        if n > 3000:
            break
        k, mine = doc.cell_at(m.start())
        alone = mine and mine[1] - mine[0] == m.end() - m.start()
        if letter and not alone:
            continue
        if label in ("page", "pg") and known and re.match(r"[ \t]*(?:\n|$)", t[m.end():m.end() + 40]) and re.search(r"(?:\.\s?\.|\s{2}|\|\s?)\s*$", t[max(0, m.start() - 12):m.start()]):
            return [(2, m.start(), m.end(), "the number stands at the end of a row in a list of contents")]
        if known and mine and (alone or not letter):
            column, near, _, _, _ = doc.head(m.start())
            if any(label_word.search(c) for c in column) or label_word.search(near) or letter:
                return [(2, m.start(), m.end(), "the number stands below or beside this label")]
        if len(re.findall(r"[.-]", v)) > 1 or len(v) > 4 or label in ("version", "ver") and "." in v:
            return [(2, m.start(), m.end(), "the same number, without this label")]
        if not letter and not unclear:
            unclear = [(1, m.start(), m.end(), "the document has the number, but not with this label")]
    return unclear


_LAWS = (
    (r"(?:Pub\.\s?L\.|P\.L\.|Public Law)\s?(?:No\.\s?)?", ("Pub. L. No. ", "Pub. L. ", "P.L. ", "PL ", "Public Law ", "Public Law No. ")),
    (r"(\d+)\sC\.?F\.?R\.?\s(?:§+\s?|[Pp]arts?\s|[Ss]ec(?:tion|\.)\s)?", (r"\1 CFR ", r"\1 C.F.R. ", r"\1 CFR § ", r"\1 C.F.R. § ", r"\1 CFR part ", r"\1 CFR parts ", r"\1 CFR section ")),
    (r"(\d+)\sU\.?S\.?C\.?\s(?:§+\s?|[Ss]ec(?:tion|\.)\s)?", (r"\1 U.S.C. ", r"\1 USC ", r"\1 U.S.C. § ", r"\1 U.S.C. §§ ", r"\1 U.S. Code § ")))


def _check_id(doc, f):
    if f.label:
        hits = _find_label(doc, f)
        if not hits and len(_key(f.value)) > 2 and not f.value.isdecimal():
            hits = _find_code(doc, f.value)
        return hits
    text, t = f.text, doc.t
    hits = _find_code(doc, text)
    good = lambda: any(h[0] > 1 for h in hits)
    if not good():
        hits += _series(doc, text) or _cut_code(doc, text)
    for law, names in _LAWS:
        if not good() and re.match(law, text):
            for name in names:
                hits += _find_code(doc, re.sub(law, name, text))
            rest = re.sub(law, "", text)
            if not good() and len(_key(rest)) >= 4:
                hits += [(1, a, b, "the number stands there without this name in front") for g, a, b, _ in _find_code(doc, rest) if g > 1][:1]
    # a name in front that is only in the summary: BS EN ISO 4126-1 for ISO 4126-1
    words = text.split()
    while not hits and len(words) > 1 and re.fullmatch(r"[A-Z][A-Za-z.]*(?:[-/][A-Z]+)?", words[0]):
        gone = words.pop(0)
        rest = " ".join(words)
        if len(_key(rest)) < 4:
            break
        for g, a, b, _ in _find_code(doc, rest):
            front = re.compile(r"(?<![A-Za-z])([A-Z]{2,6})[\s-]{1,2}$").search(t, max(0, a - 9), a)
            if g > 1 and not (front and front.group(1) != gone.upper() and rest[0].isdecimal()):
                if gone.upper() not in _PUBLISHERS and re.search(r"(?<![A-Za-z])%s(?![A-Za-z])" % re.escape(gone), t):
                    hits.append((2, a, b, "the same identifier; the name stands in the text"))      # UN number: 1090
                else:
                    hits.append((1, a, b, "the document has it without the name in front"))
                break
    if not hits and re.search(r"[-/._:+()]", text):
        for g, a, b, _ in _find_code(doc, text, _GAP_ANY):
            if g > 1:
                hits.append((1, a, b, "the document has another sign inside the identifier"))
                break
    return hits


def _distance(a, b):
    last = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        new = [i]
        for j, y in enumerate(b, 1):
            new.append(min(last[j] + 1, new[-1] + 1, last[j - 1] + (x != y)))
        last = new
    return last[-1]


def _closest_id(doc, text):
    """An identifier of the document that differs in one or two characters, for the reason."""
    key, t = _key(text), doc.t
    if len(key) < 5 or len(t) > 3000000:
        return None
    half = max(3, len(key) // 2)
    for part in (key[:half], key[-half:]):
        for n, m in enumerate(re.finditer(_pattern(part), t, re.I)):
            if n > 200:
                break
            a, b = m.span()
            while a and m.start() - a < 40 and (t[a - 1].isalnum() or t[a - 1] in "-/._" and t[max(0, a - 2):a - 1].isalnum()):
                a -= 1
            while b < len(t) and b - m.end() < 40 and (t[b].isalnum() or t[b] in "-/._" and t[b + 1:b + 2].isalnum()):
                b += 1
            other = _key(t[a:b])
            if other != key and abs(len(other) - len(key)) <= 1 and _distance(other, key) <= 2:
                return a, b
    return None


# ---------------------------------------------------------------------------
# 11. Looking for one date or time
# ---------------------------------------------------------------------------
def _check_date(doc, d):
    t, out, y = doc.t, [], d.year

    def add(grade, x, why):
        out.append((grade, x.start, x.end, why))

    def year_there():
        return y is not None and re.search(r"(?<!\d)%d(?!\d)" % y, t) is not None

    if d.form == "day":
        mine = [(d.month, d.day)] + ([d.other] if d.other else [])
        for x in doc.dates:
            if x.form != "day" or not set(mine) & set([(x.month, x.day)] + ([x.other] if x.other else [])):
                continue
            if y is None or x.year == y:
                sure = not (x.other or d.other)
                add(3 if sure else 1, x, "the same date" if sure else "day and month can be read in two ways")
            elif x.year is None and re.compile(r"[\s,]{1,120}(?:\d{4}\s{1,40}){0,5}%d(?!\d)" % y).match(t, x.end):
                add(2, x, "the same day; the year stands in the next line")
            elif x.year is None and year_there():
                add(1, x, "the document gives this day without the year")
        if not out and y is not None:
            m = re.search(r"(?<!\d)%d%02d%02d(?!\d)" % (y, d.month, d.day), t)
            if m:
                out.append((3, m.start(), m.end(), "the same date in figures"))
    elif d.form == "month":
        for x in doc.dates:
            if x.form not in ("day", "month") or x.month != d.month and not (x.other and x.other[0] == d.month):
                continue
            if x.year == y:
                add(1 if x.other else 3 if x.form == "month" else 2, x, "day and month can be read in two ways" if x.other else "the same month" if x.form == "month" else "a day in this month")
            elif x.year is None and year_there():
                add(1, x, "the document gives this month without the year")
        if not any(h[0] > 1 for h in out):             # January to March 2021
            names = "|".join(w for w, i in _MONTHS.items() if i == d.month and len(w) > 2)
            for x in doc.dates:
                if x.form == "month" and x.year == y and x.month != d.month:
                    m = re.compile(r"\b(?:%s)\b\.?[\s,]{0,3}(?:(?:to|and|through|-|until|or)\s{0,2}|[A-Za-z]{3,9},?\s(?:and\s)?){0,4}$" % names, re.I).search(t, max(0, x.start - 44), x.start)
                    if m:
                        out.append((3, m.start(), x.end, "the same month; the year stands behind a later month"))
                        break
    elif d.form == "fiscal":
        for x in doc.dates:
            if x.year == y and (x.form == "fiscal" or x.other == ("fiscal",)):
                add(3, x, "the same fiscal year")
        m = None if out else re.search(r"(?<![\w.,])%d(?![\d,]|\.\d)" % y, t)
        if m:
            out.append((1, m.start(), m.end(), "the document has the year, but does not call it a fiscal year"))
    elif d.form in ("quarter", "half"):
        size = 3 if d.form == "quarter" else 6
        months = range((d.month - 1) * size + 1, d.month * size + 1)
        for x in doc.dates:
            if x.year == y and x.form == d.form and x.month == d.month:
                add(3, x, "the same part of the year")
            elif x.year == y and x.form in ("day", "month") and x.month in months:
                add(1 if d.other else 2, x, "a date in this part of the year")
        if not out:
            word = ("first", "second", "third", "fourth")[d.month - 1]
            m = re.search(r"\b(?:%s|%d(?:st|nd|rd|th))[\s-]%s\b|\b%s%d\b" % (word, d.month, d.form, d.form[0].upper(), d.month), t, re.I)
            if m and year_there():
                out.append((2, m.start(), m.end(), "the same part of the year; the year stands in the text around"))
    elif d.form == "decade":
        for x in doc.dates:
            if x.year is not None and y <= x.year < y + 10:
                add(3 if x.form == "decade" else 2, x, "the same decade" if x.form == "decade" else "a year in this decade")
        m = None if out else re.search(r"(?<![\w.,/-])%d\d(?![\w,]|\.\d)" % (y // 10), t)
        if m:
            out.append((2, m.start(), m.end(), "a year in this decade"))
    elif d.form == "span":
        for x in doc.dates:
            if x.form == "span" and (x.year, x.month) == (y, d.month):
                add(3, x, "the same years")
        m = None if out else re.search(r"(?<!\d)%d\s?(?:-|to|and|through|/|until)\s?(?:FY\s?)?%d(?!\d)" % (y, d.month), t)
        if m:
            out.append((3, m.start(), m.end(), "the same years"))
        elif not out:
            a, b = (re.search(r"(?<!\d)%d(?!\d)" % z, t) for z in (y, d.month))
            if a and b:
                out.append((1, a.start(), a.end(), "the two years stand at different places"))
    else:                                              # a year alone
        for x in doc.dates:
            if x.year == y or x.form == "span" and x.month == y:
                if x.form != "decade":
                    add(3, x, "a date in this year" if x.form != "fiscal" else "the fiscal year")
                    if len(out) >= MAX_PLACES:
                        break
        for m in re.finditer(r"(?:(?<![\w.,/-])|(?<=mid-)|(?<=early-)|(?<=late-))%d(?!\w|,\d|\.\d|-\w|/\w)|(?<=\d\d\d\d[-/])%d(?![\w-])|(?<![\w./-])%d(?=\s?[-/]\s?(?:\d{2}|\d{4})(?![\w-]))" % (y, y, y), t):
            out.append((3, m.start(), m.end(), "the same year"))
            if len(out) >= 2 * MAX_PLACES:
                break
        if not out:
            m = re.search(r"(?<!\d)%d(?!\d)" % y, t) or re.search(r"(?<![\w'])'%02d(?!\d)" % (y % 100), t)
            if m:
                out.append((1, m.start(), m.end(), "the year stands only inside a longer code or number"))
    return out


def _check_time(doc, x):
    out = []
    for d in doc.times:
        a, b = x.minutes, d.minutes
        za = _ZONES.get(x.zone) if x.zone else None
        zb = _ZONES.get(d.zone) if d.zone else None
        if x.zone != d.zone and za is not None and zb is not None:
            if (a - za) % 1440 == (b - zb) % 1440:
                out.append((3, d.start, d.end, "the same time in another time zone"))
        elif a == b:
            out.append((3, d.start, d.end, "the same time"))
        elif (x.half or d.half) and a % 720 == b % 720:
            out.append((3 if x.half else 1, d.start, d.end, "the same time; morning or afternoon stands only on one side"))
    if not out:
        m = re.search(r"(?<![\w:.,/-])%02d%02d(?![\w:-]|[.,]\d)" % divmod(x.minutes, 60), doc.t)
        if m:
            named = re.search(r"\b(?:time|hours?|utc|gmt|local)\b", doc.t, re.I) or re.search(r"\b(?:at|from|to|until|till|between|and|by)\s$", doc.t[max(0, m.start() - 9):m.start()])
            out.append((2 if named else 1, m.start(), m.end(), "the same time in four figures"))
    return out


# ---------------------------------------------------------------------------
# 12. The values of a summary
# ---------------------------------------------------------------------------
_LIST_MARK = re.compile(r"(?:^|\n)[ \t]{0,20}\(?\d{1,2}[.)][ \t]+")
_ODD = re.compile(r"(?<![\w:.,/$-])(?:(?P<t>\d{1,2}:\d\d)|(?P<r>\d{1,3}:\d{1,4})|(?P<d>\d{4}s))(?![\w:]|[.,]\d)")
_ONE_IN = re.compile(r"\s(?:in|out of(?: every)?|in every)\s(%s|\d{1,3})\b(?!\s?(?:%%|percent|%s))" % (_UNITW, _MON), re.I)
_ONE_IN_FIGURES = re.compile(r"\s(?:in|out of)(?:\severy)?\s(10|100|1,?000|10,?000|100,?000)(?![\w%]|[.,]\d)", re.I)
_NICE = {2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 20, 50, 100}


def _summary_values(t):
    """(start, end, kind, thing) for each value, in the order of the text."""
    taken = [m.span() for m in _SKIP.finditer(t)] + [m.span() for m in _LIST_MARK.finditer(t)]
    out = []

    def blocked(a, b):
        return any(x < b and a < y for x, y in taken)

    for x in _find_times(t):
        if not blocked(x.start, x.end):
            taken.append((x.start, x.end))
            out.append((x.start, x.end, "time", x))
    dates = [d for d in _find_dates(t, _date_order(t)) if not blocked(d.start, d.end)]
    for m in _ODD.finditer(t):                         # 14:68, 1:12, 1978s: only the same text stands
        a, b = m.span()
        if not blocked(a, b) and not any(d.start < b and a < d.end for d in dates):
            taken.append((a, b))
            out.append((a, b, "time" if m.group("t") else "date" if m.group("d") else "identifier", Id(a, b, m.group(), "", m.group())))
    for f in _find_ids(t, blocked):
        clash = [d for d in dates if d.start < f.end and f.start < d.end]
        if clash:                                      # AD 2013-06-05 is no date, FY 2021 is no identifier
            inside = f.start < clash[0].start and re.match(r"[A-Z]{2}", f.text) or f.start < clash[0].start and f.end >= clash[-1].end
            if not inside or re.search(r"\b%s\b" % _MON, f.text, re.I) or re.match(r"FY|Q\d|\dQ", f.text):
                continue
            dates = [d for d in dates if d not in clash]
        taken.append((f.start, f.end))
        out.append((f.start, f.end, "identifier", f))
    for d in dates:
        taken.append((d.start, d.end))
        out.append((d.start, d.end, "date", d))
    style = "," if _decimal_sign(t) == "," else "."
    nums = []

    def number(a, b, r, kind):
        if r is None or blocked(a, b) or any(n.a < b and a < n.b for n in nums):
            return
        n = _around(t, a, b, r, kind, style)
        if n is not None:
            nums.append(n)

    for n in [_feet_at(m) for m in _FEET_IN.finditer(t)] + _compounds(t):
        if not blocked(n.start, n.end) and not any(x.a < n.b and n.a < x.b for x in nums):
            nums.append(n)
    for m in _SCI.finditer(t):
        number(m.start("m"), m.end(), _sci_at(m, style), "power")
    for m in _MIXED.finditer(t):
        r, kind = _mixed_at(m)
        number(m.start(), m.end(), r, kind)
    for m in _WORDNUM.finditer(t):
        x = _word_value(m.group())
        fr = _FRACTION.match(t, m.start())
        if x is None or fr and _fraction_at(t, fr) and fr.end() > m.end():
            continue
        part, end = _and_part(t, m.end())
        x += part
        r = _ONE_IN.match(t, end)
        if r and x < 10 and not part and _small(r.group(1)) in _NICE and _small(r.group(1)) > x:
            number(m.start(), r.end(), Reading(x / _small(r.group(1)), 1e-3, 3, 0, True), "part")
        elif x != 1 or _read_unit(t, end + 1) and t[end:end + 1] in tuple(" -\n"):
            number(m.start(), end, _word_reading(x, part), "words")
    for m in _FRACTION.finditer(t):
        f = _fraction_at(t, m)
        if f:
            number(f[1], f[2], Reading(f[0], 1e-3, 3, 0, True), "part")
    for m in _SPACED.finditer(t):
        rs = _readings(m.group(), style)
        if rs and not re.compile(r"\s\d").match(t, m.end()):
            number(m.start(), m.end(), rs[0], "spaced")
    for m in _NUM.finditer(t):
        rs = _readings(m.group(), style)
        a, b = m.span()
        if not rs or blocked(a, b) or any(n.a < b and a < n.b for n in nums):
            continue
        if re.fullmatch(_YEAR, m.group()) and not _CUR_BEFORE.search(t, max(0, a - 6), a) and not _scale_at(t, b)[0]:
            n = _around(t, a, b, rs[0], "figures", style)
            if n is None and (t[b:b + 1] == "-" or re.search(r"(?:mid|early|late)-$", t[max(0, a - 6):a], re.I)) or n is not None and (n.unit is None or n.shared):
                taken.append((a, b))
                out.append((a, b, "date", Date(a, b, int(m.group()), None, None, None, "year")))
                continue
        r = _ONE_IN_FIGURES.match(t, b)                    # 94 in every 100
        if r and rs[0].step == 1 and rs[0].value < int(r.group(1).replace(",", "")) and not _read_unit(t, r.end() + 1):
            number(a, r.end(), Reading(rs[0].value / int(r.group(1).replace(",", "")), 1e-3, 3, 0, True), "part")
            continue
        number(a, b, rs[0], "figures")
    for n in nums:
        share = n.unit is not None and _names(n.unit) & {"percent", "points"} or n.unit is None and n.kind == "part"
        out.append((n.start, n.end, "money" if _is_money(n.unit) else "share" if share else "number", n))
    return sorted(out, key=lambda x: (x[0], x[1]))


def _best_place(doc, hits, summary, a, b):
    """Of several places the one whose words are nearest to the words of the sentence."""
    top = min((-h[0], h[4] if len(h) > 4 else 0) for h in hits)
    hits = [h for h in hits if (-h[0], h[4] if len(h) > 4 else 0) == top]
    if len(hits) == 1:
        return hits[0]
    s0 = max(summary.rfind(". ", 0, a), summary.rfind("\n", 0, a)) + 1
    s1 = summary.find(". ", b)
    find = lambda s: {_stem(w) for w in re.findall(r"[A-Za-z]{3,}|\d{2,}", s)} - _STOP
    words = find(summary[s0:a] + " " + summary[b:s1 if s1 > 0 else len(summary)])
    near = find(summary[max(0, a - 30):a] + " " + summary[b:b + 30])
    return max(hits, key=lambda h: (len(words & find(doc.t[max(0, h[1] - 160):h[2] + 160])) + 2 * len(near & find(doc.t[max(0, h[1] - 60):h[2] + 40])), -h[1]))


def _counted(doc, s):
    """For a small count: (place with the same number for these things, place with another number)."""
    if s.unit is not None or s.kind not in ("words", "figures") or s.value != int(s.value) or not 0 < s.value <= 12:
        return None
    other = None
    for w in [w for w in s.noun.split() if len(w) > 2][::-1]:
        for n, m in enumerate(re.finditer(r"(?<![\w.,/-])(\d{1,6}|%s)[\s-]{1,3}(?:[A-Za-z]+[\s-]{1,2}){0,2}?%s(?:s|es|ies)?\b" % (_UNITW, re.escape(_stem(w))), doc.t, re.I)):
            x = _small(m.group(1))
            if x == s.value or n > 2000:
                return m, None
            if x and other is None and not re.fullmatch(_YEAR, m.group(1)):
                other = m
        if other:
            break
    return None, other


_CODE_WORD = re.compile(r"(?<!\S)[A-Z0-9][A-Z0-9./-]*(?![\w%])")


def _wider(doc, t, values, out_of):
    """Values that are one identifier with spaces: "4500 118 92", "AAR 97/01". Only an identifier
    that stands in the document exactly like this is taken."""
    result = []
    words = [m.span() for m in _CODE_WORD.finditer(t)]
    for i, (a, b, kind, v) in enumerate(values):
        best = None
        if out_of(i) and kind in ("identifier", "number"):
            near = [w for w in words if w[0] >= a - 24 and w[1] <= b + 24]
            for x in near:
                for y in near:
                    s = t[x[0]:y[1]]
                    if x[0] <= a and y[1] >= b and x[0] < y[0] and " " in s and "\n" not in s and re.search(r"\d", s) and len(_key(s)) >= 5 \
                            and re.fullmatch(r"[A-Z0-9./-]+(?: [A-Z0-9./-]+){1,3}", s) and (best is None or len(s) > best[1] - best[0]):
                        s = s.rstrip(".-/")
                        if any(h[0] == 3 for h in _find_code(doc, s)):
                            best = (x[0], x[0] + len(s))
        result.append(best)
    return result


def _same_words(doc, t, v):
    """A number that stands in the document behind the same word: "Endorsement 7" for "Endorsement No. 7"."""
    m = re.compile(r"([A-Za-z]{4,})\s$").search(t, max(0, v.a - 24), v.a)
    if v.unit is not None or not m or m.group(1).lower() in _STOP or not t[v.a:v.b].isdecimal():
        return None
    return re.compile(r"(?<![A-Za-z])%s[\s:=]{1,3}(?:(?:no|number|nr)\.?|#)?[\s:=]{0,3}%s(?![\d\w]|[.,]\d)" % (m.group(1), t[v.a:v.b]), re.I).search(doc.t)


def check_summary(summary, document):
    """The values of the summary, each with its answer. See the top of this file."""
    if len(summary) > MAX_SUMMARY:
        raise ValueError("The summary is longer than %d characters." % MAX_SUMMARY)
    t, back = _simplify(summary)
    doc = _Doc(document)
    values = _summary_values(t)
    numbers = _Numbers(doc, [v for *_, v in values if isinstance(v, Num)], t)
    if numbers.wanted:
        numbers.read()
    out, k = [], 0
    results = []
    for a, b, kind, v in values:
        note = None
        if isinstance(v, Num):
            hits = numbers.found[k]
            refused, stopped = numbers.refused[k], numbers.stopped[k]
            k += 1
            if not any(h[0] > 1 for h in hits):
                counted = _counted(doc, v)
                words = _same_words(doc, t, v)
                if words:
                    hits = [(3, words.start(), words.end(), "the same number behind the same word")]
                elif counted and counted[1]:
                    note = (NO, "The document gives another number for these things: %s." % " ".join(counted[1].group().split()))
                elif counted:
                    note = (UNCLEAR, "The document gives no such number. The writer may have counted a list.")
                elif not hits and stopped:
                    note = (UNCLEAR, "The document has too many numbers of this kind to look at all of them.")
                elif not hits and refused:
                    note = (NO, refused[2])
        elif isinstance(v, Date):
            hits = _check_date(doc, v)
        elif isinstance(v, Time):
            hits = _check_time(doc, v)
        else:
            hits = _check_id(doc, v)
            near = None if hits else _closest_id(doc, v.value)
            if near:
                pa, pb = doc.place(*near)
                note = (NO, "The document has a similar identifier: %s." % " ".join(document[pa:pb].split()))
        results.append((note, hits))
    wide = _wider(doc, t, values, lambda i: results[i][0] or not any(h[0] > 1 for h in results[i][1]))
    done = 0
    for i, (a, b, kind, v) in enumerate(values):
        note, hits = results[i]
        for x in wide:
            if x and x[0] < b and a < x[1]:
                a, b, kind, note, hits = *x, "identifier", None, _find_code(doc, t[x[0]:x[1]])
                break
        if a < done:
            continue
        done = b
        pa = pb = None
        if note:
            answer, reason = note
        elif hits:
            h = _best_place(doc, hits, t, a, b)
            answer = STANDS if h[0] > 1 else UNCLEAR
            pa, pb = doc.place(h[1], h[2])
            reason = ("In the document: " if h[0] > 1 else "Look at this place: ") + h[3] + "."
        else:
            answer, reason = NO, "The document has no such %s." % kind
        if back:
            a, b = back[a], back[b - 1] + 1
        out.append(Finding(summary[a:b], a, b, kind, answer, pa, pb, reason))
    return out
