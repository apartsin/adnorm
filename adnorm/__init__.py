"""adnorm: normalize anomaly-detection datasets before measuring anything on them."""
from .core import PRESETS, VERDICTS, Task, __version__, check_split, normalize, verify
from .flags import anomaly_diversity, id_columns, leak_columns, same_columns
from .io import label_values, load_table
from .rules import EasyRule, one_feature_auc, same_data

__all__ = ["normalize", "check_split", "verify", "same_data", "same_columns", "anomaly_diversity", "id_columns", "leak_columns", "load_table", "label_values", "Task", "EasyRule", "one_feature_auc", "PRESETS", "VERDICTS", "__version__"]
