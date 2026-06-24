import re

# Regexy wykrywające parametry techniczne
PARAM_PATTERNS = {
    "temperature": re.compile(r"(\d+(?:[.,]\d+)?)\s*°\s*C", re.IGNORECASE),
    "voltage": re.compile(r"(\d+(?:[.,]\d+)?)\s*V\b", re.IGNORECASE),
    "power": re.compile(r"(\d+(?:[.,]\d+)?)\s*W\b", re.IGNORECASE),
    "frequency": re.compile(r"(\d+(?:[.,]\d+)?)\s*Hz\b", re.IGNORECASE),
    "dpi": re.compile(r"(\d+(?:[.,]\d+)?)\s*dpi\b", re.IGNORECASE),
    "meters": re.compile(r"(\d+(?:[.,]\d+)?)\s*m\b", re.IGNORECASE),
    "centimeters": re.compile(r"(\d+(?:[.,]\d+)?)\s*cm\b", re.IGNORECASE),
    "millimeters": re.compile(r"(\d+(?:[.,]\d+)?)\s*mm\b", re.IGNORECASE),
    "liters": re.compile(r"(\d+(?:[.,]\d+)?)\s*l\b", re.IGNORECASE),
    "percent": re.compile(r"(\d+(?:[.,]\d+)?)\s*%", re.IGNORECASE),
    "weight": re.compile(r"(\d+(?:[.,]\d+)?)\s*kg\b", re.IGNORECASE),
    "amperage": re.compile(r"(\d+(?:[.,]\d+)?)\s*A\b", re.IGNORECASE),
    "pressure": re.compile(r"(\d+(?:[.,]\d+)?)\s*bar\b", re.IGNORECASE),
}

def extract_technical_params(text):
    params = {}
    for name, pattern in PARAM_PATTERNS.items():
        matches = pattern.findall(text)
        if matches:
            normalized = [float(m.replace(",", ".")) for m in matches]
            params[name] = normalized
    return params or None
