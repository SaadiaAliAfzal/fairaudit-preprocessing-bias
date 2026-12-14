"""fairaudit: diagnose preprocessing bias with controlled ablation.

Main entry points
-----------------
* :func:`fairaudit.audit.run_audit`    audit one pipeline on one split
* :func:`fairaudit.audit.run_many`     audit many pipelines and seeds
* :mod:`fairaudit.synthetic`           planted-bias validation experiment
* :mod:`fairaudit.mitigation`          missing-value mitigation study (Adult)
"""

__version__ = "1.0.0"

from .pipeline import AuditPipeline, PipelineSpec, make_classifier  # noqa: F401
from .audit import run_audit, run_many, summarize  # noqa: F401
