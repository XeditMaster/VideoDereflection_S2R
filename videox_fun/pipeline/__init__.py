# NOTE: This is a trimmed copy of videox_fun/pipeline/__init__.py that keeps
# only the Wan2.1 pipelines used by the reflection removal / generation
# scripts. All CogVideoX / Flux / QwenImage / Wan2.2 / Phantom / VACE / S2V /
# Animate pipelines have been removed to keep the supplementary code minimal.
#
# WanPipelineRelight (in pipeline_wan.py) and WanFunInpaintPipeline_addReflection
# (in pipeline_wan_fun_inpaint.py) are intentionally NOT re-exported here; import
# them directly from their modules, matching the upstream package.

from .pipeline_wan import WanPipeline
from .pipeline_wan_fun_inpaint import WanFunInpaintPipeline

WanFunPipeline = WanPipeline
WanI2VPipeline = WanFunInpaintPipeline

