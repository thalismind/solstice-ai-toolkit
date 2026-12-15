# Solstice-62M (32x32 RGBA pixel art) for ai-toolkit: `model.arch: "solstice"`. See README.md in the repository
# this folder ships with. The model class is imported lazily so a missing dependency only affects this arch.
from .solstice_model import SolsticeModel

AI_TOOLKIT_MODELS = [SolsticeModel]
