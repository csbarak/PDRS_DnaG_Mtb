"""
Workflow mixins for SequenceAnalysisManager.

These mixins split the large PrimaseDataWorkflow.py into manageable modules
while maintaining the same public API via multiple inheritance.
"""
from src.core.workflows.eda_workflows import EdaWorkflowsMixin
from src.core.workflows.feature_workflows import FeatureWorkflowsMixin
from src.core.workflows.model_workflows import ModelWorkflowsMixin
from src.core.workflows.sequence_workflows import SequenceWorkflowsMixin
from src.core.workflows.validation_workflows import ValidationWorkflowsMixin

__all__ = [
    'EdaWorkflowsMixin',
    'FeatureWorkflowsMixin',
    'ModelWorkflowsMixin',
    'SequenceWorkflowsMixin',
    'ValidationWorkflowsMixin',
]
