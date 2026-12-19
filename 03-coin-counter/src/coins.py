"""Egyptian coins in circulation: real diameter, colour and value.

Sizes: 25 PT (2008+) 21 mm nickel-plated steel; 50 PT (2007+) 23 mm brass-plated steel;
1 EGP (2005+) 25 mm bimetallic; 1 EGP (2026) 21 mm brass-plated steel.
Sources are listed in the README.
"""

COINS = {
    "25PT":     {"value": 0.25, "d_mm": 21, "inner": "silver", "outer": "silver", "text": "25"},
    "50PT":     {"value": 0.50, "d_mm": 23, "inner": "gold",   "outer": "gold",   "text": "50"},
    "1EGP":     {"value": 1.00, "d_mm": 25, "inner": "gold",   "outer": "silver", "text": "1"},
    "1EGP_new": {"value": 1.00, "d_mm": 21, "inner": "gold",   "outer": "gold",   "text": "1"},
}

CARD_MM = (85.60, 53.98)   # reference object: any bank / ID card (ISO ID-1 size)
