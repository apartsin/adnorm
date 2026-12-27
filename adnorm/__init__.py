"""adnorm: normalize anomaly-detection datasets before measuring anything on them."""
from .core import PRESETS, VERDICTS, Task, __version__, check_split, normalize, verify
from .io import load_table
from .rules import EasyRule, one_feature_auc, same_data

__all__ = ["normalize", "check_split", "verify", "same_data", "load_table", "Task", "EasyRule", "one_feature_auc", "PRESETS", "VERDICTS", "__version__"]
