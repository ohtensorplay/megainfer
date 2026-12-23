"""Cold-path model adapters that translate model facts into ModelSpec."""

from megainfer.adapters.gemma4 import (
    gemma4_model_spec_from_config,
    load_gemma4_model_spec,
)
from megainfer.adapters.diffusiongemma import (
    diffusion_gemma_model_spec_from_config,
    load_diffusion_gemma_model_spec,
)
from megainfer.adapters.generic_causal_lm import (
    generic_causal_lm_spec_from_config,
    load_generic_causal_lm_spec,
)
from megainfer.adapters.inkling2 import (
    inkling2_model_spec_from_config,
    load_inkling2_model_spec,
)
from megainfer.adapters.nanbeige import (
    load_nanbeige_model_spec,
    nanbeige_model_spec_from_config,
)
from megainfer.adapters.qwen2_5_omni import (
    qwen2_5_omni_model_spec_from_config,
)
from megainfer.adapters.qwen3 import (
    load_qwen3_model_spec,
    qwen3_model_spec_from_config,
)
from megainfer.adapters.qwen3_5 import (
    load_qwen3_5_model_spec,
    qwen3_5_model_spec_from_config,
)
from megainfer.adapters.qwen3_vl import (
    load_qwen3_vl_model_spec,
    qwen3_vl_model_spec_from_config,
)
from megainfer.adapters.oxr import (
    load_oxr_model_spec,
    oxr_model_spec_from_config,
)
from megainfer.adapters.inspector import (
    CheckpointInspection,
    SafetensorsHeaderSummary,
    WeightAudit,
    format_inspection_report,
    inspect_checkpoint,
    read_safetensors_headers,
)
from megainfer.adapters.registry import load_model_spec

__all__ = [
    "CheckpointInspection",
    "SafetensorsHeaderSummary",
    "WeightAudit",
    "diffusion_gemma_model_spec_from_config",
    "format_inspection_report",
    "gemma4_model_spec_from_config",
    "generic_causal_lm_spec_from_config",
    "inkling2_model_spec_from_config",
    "inspect_checkpoint",
    "load_diffusion_gemma_model_spec",
    "load_gemma4_model_spec",
    "load_generic_causal_lm_spec",
    "load_inkling2_model_spec",
    "load_model_spec",
    "load_nanbeige_model_spec",
    "nanbeige_model_spec_from_config",
    "load_oxr_model_spec",
    "load_qwen3_5_model_spec",
    "load_qwen3_model_spec",
    "load_qwen3_vl_model_spec",
    "qwen2_5_omni_model_spec_from_config",
    "qwen3_5_model_spec_from_config",
    "oxr_model_spec_from_config",
    "qwen3_model_spec_from_config",
    "qwen3_vl_model_spec_from_config",
    "read_safetensors_headers",
]
