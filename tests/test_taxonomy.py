import pytest

from taranet.data.taxonomy import IGNORE, UNKNOWN, UNMAPPED, map_label, normalize, parse_override


def test_normalize():
    assert normalize("Rope & strings") == "rope_strings"
    assert normalize("brown-glass") == "brown_glass"
    assert normalize("  Food Organics ") == "food_organics"


@pytest.mark.parametrize("dataset,label,coarse,fine", [
    ("trashnet", "cardboard", "paper", "cardboard"),
    ("trashnet", "trash", "other", "trash"),
    ("realwaste", "Food Organics", "organic", "food"),
    ("realwaste", "Textile Trash", UNKNOWN, "textile"),
    ("garbage_classification", "brown-glass", "glass", "brown_glass"),
    ("garbage_classification", "shoes", UNKNOWN, "footwear"),
    ("garbage_classification", "battery", UNKNOWN, "battery"),
    ("taco", "Corrugated carton", "paper", "cardboard"),
    ("taco", "Drink can", "metal", "can"),
    ("taco", "Rope & strings", UNKNOWN, "textile"),
    ("taco", "Unlabeled litter", IGNORE, "unlabeled"),
])
def test_explicit_tables(dataset, label, coarse, fine):
    m = map_label(dataset, label)
    assert (m.coarse, m.fine, m.rule) == (coarse, fine, "explicit")


@pytest.mark.parametrize("label,coarse", [
    ("Plastic Bottles", "plastic"), ("Lithium Battery", UNKNOWN), ("tin cans", "metal"),
    ("Green Glass Jars", "glass"), ("kitchen food scraps", "organic"), ("Old Clothes", UNKNOWN),
    ("newspaper", "paper"), ("general waste", "other"),
])
def test_keyword_fallback(label, coarse):
    m = map_label("some_new_dataset", label)
    assert m.coarse == coarse and m.rule == "keyword"


def test_unmapped_and_generic():
    assert map_label("x", "zzz_qq").coarse == UNMAPPED
    assert map_label("x", "Non-Biodegradable").coarse == IGNORE


def test_override_wins():
    over = {"trashnet": {"trash": "unknown/footwear"}}
    m = map_label("trashnet", "trash", over)
    assert (m.coarse, m.fine, m.rule) == (UNKNOWN, "footwear", "override")


def test_override_validation():
    with pytest.raises(ValueError):
        parse_override("wood")
    with pytest.raises(ValueError):
        parse_override("unknown/spaceship")
    assert parse_override("organic") == ("organic", "organic")
