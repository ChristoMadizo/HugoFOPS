from configs._base import *

COLLECTION_NAME = "latex_3200_v2_PL"
PDF_PATH        = "/home/hugo/kontenery/backend/data/Instrukcje PDF/FOPS_latex3200.pdf"
MACHINE_NAME    = "Latex 3200"
SOURCE_FILE     = "FOPS_latex3200.pdf"
DOC_TITLE       = "FOPS Latex 3200 – Instrukcja serwisowa"
LANGUAGE        = "pl"
CAPTION_MAX_DISTANCE = 150   # px – max odstęp bloku tekstowego od górnej krawędzi obrazu

# Regexy stopki specyficzne dla tego PDF (format: "PLWW ... 42" lub "42 Rozdział... PLWW")
FOOTER_PATTERN_ODD  = r"PLWW\s+(?:.+\s)?(\d+)\s*$"
FOOTER_PATTERN_EVEN = r"^\s*(\d+)\s+.+PLWW"
