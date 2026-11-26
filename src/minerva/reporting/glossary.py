"""French vocabulary used by the report template; the validator will reject terms outside it.

TODO(reporting owner): cite a published source (SFR / SFNR guidance, French neuroradiology
literature) for every entry before M3, per docs/adr/0003.
"""

from minerva.pipeline.schema import Hemisphere, TumourType

TUMOUR_TYPES = {
    TumourType.GLIOMA: "gliome",
    TumourType.MENINGIOMA: "méningiome",
    TumourType.METASTASIS: "métastase",
}

HEMISPHERES = {
    Hemisphere.LEFT: "hémisphère gauche",
    Hemisphere.RIGHT: "hémisphère droit",
    Hemisphere.BILATERAL: "bilatérale",
}

# Keys are the region names the atlas step writes into Location.lobes.
REGIONS = {
    "frontal": "lobe frontal",
    "parietal": "lobe pariétal",
    "temporal": "lobe temporal",
    "occipital": "lobe occipital",
    "insula": "insula",
    "deep_grey": "noyaux gris centraux",
    "cerebellum": "cervelet",
    "brainstem": "tronc cérébral",
}

# BraTS 2023 sub-regions, worded after what the labels mean rather than our field names:
# label 1 is non-enhancing tumour core, label 2 is surrounding FLAIR hyperintensity.
SUBREGIONS = {
    "enhancing": "composante prenant le contraste",
    "necrosis": "composante nécrotique ou non rehaussée",
    "oedema": "hypersignal FLAIR péri-lésionnel (œdème ou infiltration)",
}

SECTIONS = ("Indication", "Technique", "Résultats", "Conclusion")

TECHNIQUE = (
    "IRM cérébrale. Séquences analysées : T1, T1 après injection de gadolinium, T2, T2 FLAIR."
)

DISCLAIMER = (
    "Compte rendu généré automatiquement par un outil d'aide à la décision à visée de "
    "recherche, non validé cliniquement. Il ne se substitue pas à l'interprétation d'un "
    "radiologue."
)
