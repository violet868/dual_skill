# registry/__init__.py

from .registry import Registry

DATALOADER_REGISTRY = Registry("dataloader")
HANDLER_REGISTRY = Registry("handler")
PIPELINE_REGISTRY = Registry("pipeline")
METRICS_REGISTRY = Registry("metrics")
AGENT_LOOP_REGISTRY = Registry("agent_loop")
INTERACTION_REGISTRY = Registry("interaction")
