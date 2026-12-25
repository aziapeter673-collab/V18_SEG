"""Input order and target scope of the V18 AT1."""

from v18_at1.labels import ACTIVE_LABELS, LESION_IDS, ORGAN_IDS

PHASES = ("lap", "preartery", "pv", "delay", "adc", "dwi(b0)", "dwi(b1)", "ip", "op", "t2")
SEQUENCE_GROUPS = (
    ("preartery", "pv", "delay"),  # T1 dynamic phases, with LAP as the reference
    ("ip", "op"),                 # T1 Dixon pair
    ("t2",),                      # T2-weighted image
    ("dwi(b0)", "dwi(b1)", "adc"), # Diffusion and derived ADC
)
