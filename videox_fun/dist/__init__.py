import importlib.util

# NOTE: This is a trimmed copy of videox_fun/dist/__init__.py that keeps only
# the distributed helpers used by the Wan transformer (fuser + wan_xfuser) and
# the FSDP shard helper. The CogVideoX / Flux / Qwen attention processors have
# been removed as they are not needed by the reflection scripts.

from .fsdp import shard_model
from .fuser import (get_sequence_parallel_rank,
                    get_sequence_parallel_world_size, get_sp_group,
                    get_world_group, init_distributed_environment,
                    initialize_model_parallel, sequence_parallel_all_gather,
                    sequence_parallel_chunk, set_multi_gpus_devices,
                    xFuserLongContextAttention)
from .wan_xfuser import usp_attn_forward, usp_attn_s2v_forward
