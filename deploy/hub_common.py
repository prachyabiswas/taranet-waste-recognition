"""Shared text for the Hugging Face Hub uploads: dataset licences and the weights licence note.

The licence labels below are copied from each dataset's Kaggle page as shown when the
project was built. They are what the uploaders declared, not a legal opinion. Check the
source page again before relying on a label.
"""

from __future__ import annotations

GITHUB = "https://github.com/prachyabiswas/taranet-waste-recognition"
SPACE = "https://huggingface.co/spaces/prachya1/TaraNet"

# name used in the manifest -> (source, licence label shown there, note)
DATASET_LICENSES = {
    "waste_segregation": ("Kaggle: aashidutt3/waste-segregation-image-dataset", "CC BY-NC-SA 4.0",
                          "non-commercial, share-alike"),
    "trashnet": ("Kaggle: feyzazkefe/trashnet", "Unknown", "no licence stated on the Kaggle page"),
    "taco": ("Kaggle: kneroma/tacotrashdataset", "Other (specified in description)",
             "images are hosted on Flickr under their own licences"),
    "realwaste": ("Kaggle: joebeachcapital/realwaste", "CC BY 4.0", "attribution required"),
    "garbage_classification": ("Kaggle: mostafaabla/garbage-classification",
                               "Open Database (database), (c) original authors (contents)", ""),
}

WEIGHTS_LICENSE_NAME = "non-commercial-research"
WEIGHTS_LICENSE_LINK = GITHUB + "#data-and-weights-license"

WEIGHTS_LICENSE_NOTE = (
    "The code is MIT. The trained weights were fitted on images from several public datasets, "
    "and at least one of them (Waste Segregation Image Dataset) is CC BY-NC-SA 4.0. Until that is "
    "settled, treat the weights and this demo as non-commercial research material, and do not "
    "assume they may be used in a product. This is a cautious reading, not legal advice."
)
