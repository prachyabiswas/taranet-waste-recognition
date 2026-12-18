"""Unified Waste Taxonomy Mapping (proposal Step 1 and Step 3).

Every source dataset names its classes differently ("cardboard",
"Corrugated carton", "brown-glass", "Food Organics", ...). This module maps
each dataset-specific label onto

* a **coarse** material class the model is trained on
  (plastic, paper, glass, metal, organic, other), and
* a **fine** sub-category kept as metadata (cardboard, brown_glass, ...),

so the model learns shared material concepts instead of memorising
dataset-specific label names.

Labels that do not belong to any known material class (batteries,
e-waste, textiles, footwear) are mapped to ``unknown`` with their *family*
as the fine label. They are never used as known classes: they feed the
open-set experiments (Step 10, Step 11, Step 16).

Resolution order for a label: config override -> explicit per-dataset
table -> generic table -> keyword rules -> ``unmapped``. Run
``scripts/inspect_labels.py`` before training to see how every label in the
real data was resolved.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

KNOWN_CLASSES: tuple[str, ...] = ("plastic", "paper", "glass", "metal", "organic", "other")
UNKNOWN = "unknown"
IGNORE = "ignore"
UNMAPPED = "unmapped"

# Out-of-taxonomy families used for open-set recognition.
UNKNOWN_FAMILIES: tuple[str, ...] = ("battery", "e_waste", "textile", "footwear")


@dataclass(frozen=True)
class LabelMapping:
    coarse: str  # one of KNOWN_CLASSES, UNKNOWN, IGNORE or UNMAPPED
    fine: str    # sub-category (or unknown family)
    rule: str    # override | explicit | generic | keyword | unmapped


def normalize(label: str) -> str:
    """'Rope & strings' -> 'rope_strings', 'brown-glass' -> 'brown_glass'."""
    text = re.sub(r"[^0-9a-zA-Z]+", "_", str(label).strip().lower())
    return re.sub(r"_+", "_", text).strip("_")


def _m(coarse: str, fine: str) -> tuple[str, str]:
    return (coarse, fine)


# Explicit per-dataset tables (keys are normalised labels).
EXPLICIT: dict[str, dict[str, tuple[str, str]]] = {
    # TrashNet (Yang & Thung, 2016): 6 classes.
    "trashnet": {
        "cardboard": _m("paper", "cardboard"),
        "glass": _m("glass", "glass"),
        "metal": _m("metal", "metal"),
        "paper": _m("paper", "paper"),
        "plastic": _m("plastic", "plastic"),
        "trash": _m("other", "trash"),
    },
    # RealWaste (Single et al., 2023): 9 classes.
    "realwaste": {
        "cardboard": _m("paper", "cardboard"),
        "food_organics": _m("organic", "food"),
        "glass": _m("glass", "glass"),
        "metal": _m("metal", "metal"),
        "miscellaneous_trash": _m("other", "misc_trash"),
        "paper": _m("paper", "paper"),
        "plastic": _m("plastic", "plastic"),
        "textile_trash": _m(UNKNOWN, "textile"),
        "vegetation": _m("organic", "vegetation"),
    },
    # Garbage Classification (12-class Kaggle version; also covers the 10-class v2 names).
    "garbage_classification": {
        "battery": _m(UNKNOWN, "battery"),
        "biological": _m("organic", "food"),
        "brown_glass": _m("glass", "brown_glass"),
        "cardboard": _m("paper", "cardboard"),
        "clothes": _m(UNKNOWN, "textile"),
        "green_glass": _m("glass", "green_glass"),
        "metal": _m("metal", "metal"),
        "paper": _m("paper", "paper"),
        "plastic": _m("plastic", "plastic"),
        "shoes": _m(UNKNOWN, "footwear"),
        "trash": _m("other", "trash"),
        "white_glass": _m("glass", "white_glass"),
        "glass": _m("glass", "glass"),
    },
    # Waste Segregation Image Dataset. Folder names are resolved by the
    # explicit entries below when they match, otherwise by keyword rules.
    # Always confirm with scripts/inspect_labels.py on the real download.
    "waste_segregation": {
        "food_waste": _m("organic", "food"),
        "leaf_waste": _m("organic", "vegetation"),
        "wood_waste": _m("organic", "wood"),
        "paper_waste": _m("paper", "paper"),
        "metal_cans": _m("metal", "can"),
        "plastic_bags": _m("plastic", "bag"),
        "plastic_bottles": _m("plastic", "bottle"),
        "ewaste": _m(UNKNOWN, "e_waste"),
        "e_waste": _m(UNKNOWN, "e_waste"),
    },
    # TACO (Proenca & Simoes, 2020): 60 object categories, cropped from photos.
    "taco": {
        # plastic
        "other_plastic_bottle": _m("plastic", "bottle"),
        "clear_plastic_bottle": _m("plastic", "bottle"),
        "plastic_bottle_cap": _m("plastic", "cap"),
        "disposable_plastic_cup": _m("plastic", "cup"),
        "other_plastic_cup": _m("plastic", "cup"),
        "foam_cup": _m("plastic", "foam"),
        "plastic_lid": _m("plastic", "lid"),
        "other_plastic": _m("plastic", "misc"),
        "plastic_film": _m("plastic", "film"),
        "six_pack_rings": _m("plastic", "film"),
        "garbage_bag": _m("plastic", "bag"),
        "other_plastic_wrapper": _m("plastic", "wrapper"),
        "single_use_carrier_bag": _m("plastic", "bag"),
        "polypropylene_bag": _m("plastic", "bag"),
        "crisp_packet": _m("plastic", "wrapper"),
        "spread_tub": _m("plastic", "container"),
        "tupperware": _m("plastic", "container"),
        "disposable_food_container": _m("plastic", "container"),
        "foam_food_container": _m("plastic", "foam"),
        "other_plastic_container": _m("plastic", "container"),
        "plastic_glooves": _m("plastic", "gloves"),
        "plastic_utensils": _m("plastic", "utensils"),
        "squeezable_tube": _m("plastic", "tube"),
        "plastic_straw": _m("plastic", "straw"),
        "styrofoam_piece": _m("plastic", "foam"),
        # paper / cardboard
        "toilet_tube": _m("paper", "cardboard"),
        "other_carton": _m("paper", "carton"),
        "egg_carton": _m("paper", "carton"),
        "drink_carton": _m("paper", "carton"),
        "corrugated_carton": _m("paper", "cardboard"),
        "meal_carton": _m("paper", "carton"),
        "pizza_box": _m("paper", "cardboard"),
        "paper_cup": _m("paper", "cup"),
        "magazine_paper": _m("paper", "paper"),
        "tissues": _m("paper", "tissue"),
        "wrapping_paper": _m("paper", "paper"),
        "normal_paper": _m("paper", "paper"),
        "paper_bag": _m("paper", "bag"),
        "paper_straw": _m("paper", "straw"),
        # glass
        "glass_bottle": _m("glass", "bottle"),
        "broken_glass": _m("glass", "broken"),
        "glass_cup": _m("glass", "cup"),
        "glass_jar": _m("glass", "jar"),
        # metal
        "aluminium_foil": _m("metal", "foil"),
        "metal_bottle_cap": _m("metal", "cap"),
        "food_can": _m("metal", "can"),
        "aerosol": _m("metal", "aerosol"),
        "drink_can": _m("metal", "can"),
        "metal_lid": _m("metal", "lid"),
        "pop_tab": _m("metal", "pop_tab"),
        "scrap_metal": _m("metal", "scrap"),
        # organic
        "food_waste": _m("organic", "food"),
        # other / residual (composites and residual litter)
        "aluminium_blister_pack": _m("other", "composite"),
        "carded_blister_pack": _m("other", "composite"),
        "plastified_paper_bag": _m("other", "composite"),
        "cigarette": _m("other", "cigarette"),
        # out of taxonomy -> open-set families
        "battery": _m(UNKNOWN, "battery"),
        "shoe": _m(UNKNOWN, "footwear"),
        "rope_strings": _m(UNKNOWN, "textile"),
        # material unknown, label unusable
        "unlabeled_litter": _m(IGNORE, "unlabeled"),
    },
}

# Applies to any dataset when the explicit table has no entry.
GENERIC: dict[str, tuple[str, str]] = {
    # Binary bio / non-bio labels say nothing about material: drop unless overridden.
    "biodegradable": _m(IGNORE, "biodegradable"),
    "non_biodegradable": _m(IGNORE, "non_biodegradable"),
    "recyclable": _m(IGNORE, "recyclable"),
    "non_recyclable": _m(IGNORE, "non_recyclable"),
}

# (coarse, fine-or-None, substrings, whole tokens). Checked in order.
KEYWORD_RULES: list[tuple[str, str | None, tuple[str, ...], tuple[str, ...]]] = [
    (UNKNOWN, "battery", ("batter",), ()),
    (UNKNOWN, "e_waste", ("ewaste", "e_waste", "electronic", "circuit"), ("pcb",)),
    (UNKNOWN, "textile", ("cloth", "textile", "fabric", "garment"), ("rope", "strings")),
    (UNKNOWN, "footwear", ("shoe", "footwear", "sneaker"), ("boot", "boots")),
    ("glass", None, ("glass",), ()),
    ("metal", None, ("metal", "alumin", "steel", "aerosol", "foil"), ("can", "cans", "tin", "tins", "iron")),
    ("paper", None, ("paper", "cardboard", "carton", "newspaper", "magazine", "tissue"), ("box", "boxes")),
    ("plastic", None, ("plastic", "polyethylene", "polypropylene", "styrofoam", "foam"), ("pet", "hdpe", "ldpe")),
    ("organic", None, ("food", "organic", "biolog", "compost", "leaf", "leaves", "vegetation",
                       "vegetable", "fruit", "garden", "wood"), ()),
    ("other", None, ("trash", "residual", "misc", "landfill", "mixed", "general"), ("other",)),
]


def parse_override(value: str) -> tuple[str, str]:
    """'organic' -> ('organic', 'organic'); 'unknown/textile' -> ('unknown', 'textile')."""
    parts = str(value).split("/", 1)
    coarse = parts[0].strip().lower()
    fine = parts[1].strip() if len(parts) > 1 else coarse
    valid = set(KNOWN_CLASSES) | {UNKNOWN, IGNORE}
    if coarse not in valid:
        raise ValueError(f"Override target {value!r}: coarse class must be one of {sorted(valid)}")
    if coarse == UNKNOWN and fine not in UNKNOWN_FAMILIES:
        raise ValueError(f"Unknown family {fine!r} must be one of {UNKNOWN_FAMILIES}")
    return coarse, fine


def map_label(dataset: str, raw_label: str, overrides: dict | None = None) -> LabelMapping:
    key = normalize(raw_label)
    ds = normalize(dataset)

    if overrides:
        ds_over = {normalize(k): v for k, v in (overrides.get(dataset) or overrides.get(ds) or {}).items()}
        if key in ds_over:
            coarse, fine = parse_override(ds_over[key])
            return LabelMapping(coarse, fine, "override")

    table = EXPLICIT.get(ds, {})
    if key in table:
        coarse, fine = table[key]
        return LabelMapping(coarse, fine, "explicit")
    if key in GENERIC:
        coarse, fine = GENERIC[key]
        return LabelMapping(coarse, fine, "generic")

    tokens = set(key.split("_"))
    for coarse, fine, substrings, whole_tokens in KEYWORD_RULES:
        if any(s in key for s in substrings) or tokens.intersection(whole_tokens):
            return LabelMapping(coarse, fine or key, "keyword")
    return LabelMapping(UNMAPPED, key, "unmapped")


def is_known(coarse: str) -> bool:
    return coarse in KNOWN_CLASSES
