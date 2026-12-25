"""Segmentation targets, keyed by native annotation values."""

LABELS = {
    1: ('spleen', 'organ'),
    2: ('right_kidney', 'organ'),
    3: ('left_kidney', 'organ'),
    4: ('gallbladder', 'organ'),
    6: ('liver', 'organ'),
    7: ('stomach', 'organ'),
    8: ('aorta', 'organ'),
    10: ('pancreas', 'organ'),
    11: ('right_adrenal_gland', 'organ'),
    12: ('left_adrenal_gland', 'organ'),
    16: ('hcc', 'lesion'),
    17: ('icc', 'lesion'),
    18: ('liver_metastasis', 'lesion'),
    20: ('fnh', 'lesion'),
    21: ('hepatic_cyst', 'lesion'),
}
ORGAN_IDS = frozenset(i for i, (_, family) in LABELS.items() if family == "organ")
LESION_IDS = tuple(i for i, (_, family) in LABELS.items() if family == "lesion")
ACTIVE_LABELS = frozenset(LABELS)


def eligible_targets(record):
    return [t for t in record["targets"] if int(t["label_value"]) in ACTIVE_LABELS]
