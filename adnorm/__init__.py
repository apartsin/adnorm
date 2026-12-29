"""adnorm: normalize anomaly-detection datasets before measuring anything on them."""
from .core import PRESETS, REASONS, VERDICTS, Task, __version__, audit, check_split, normalize, verify
from .flags import anomaly_diversity, id_columns, leak_columns, same_columns
from .io import FORMATS, Table, label_values, load_table, normalize_table, read_table
from .report import html_index, html_report
from .rules import EasyRule, feature_aucs, one_feature_auc, same_data

__all__ = ["normalize", "audit", "check_split", "verify", "read_table", "normalize_table", "load_table", "label_values", "html_report", "html_index", "same_data", "same_columns", "anomaly_diversity", "id_columns", "leak_columns",
           "Task", "Table", "EasyRule", "one_feature_auc", "feature_aucs", "PRESETS", "REASONS", "VERDICTS", "FORMATS", "__version__"]
