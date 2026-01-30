# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from vllm.logger import init_logger
from vllm_gaudi.platform import HpuPlatform

from vllm_omni.diffusion.attention.backends.registry import DiffusionAttentionBackendEnum
from vllm_omni.platforms.interface import OmniPlatform, OmniPlatformEnum

logger = init_logger(__name__)


class HPUOmniPlatform(OmniPlatform, HpuPlatform):
    """HPU/Intel Gaudi implementation of OmniPlatform.

    Inherits all HPU-specific implementations from vllm-gaudi's HpuPlatform,
    and adds Omni-specific interfaces from OmniPlatform.
    """

    _omni_enum = OmniPlatformEnum.HPU
    dist_backend: str = "hccl"

    @classmethod
    def get_omni_ar_worker_cls(cls) -> str:
        return "vllm_omni.platforms.hpu.worker.hpu_ar_worker.HPUARWorker"

    @classmethod
    def get_omni_generation_worker_cls(cls) -> str:
        return "vllm_omni.platforms.hpu.worker.hpu_generation_worker.HPUGenerationWorker"

    @classmethod
    def get_default_stage_config_path(cls) -> str:
        return "vllm_omni/platforms/hpu/stage_configs"

    @classmethod
    def get_diffusion_attn_backend_cls(
        cls,
        selected_backend: str | None,
        head_size: int,
    ) -> str:
        from importlib.util import find_spec

        if selected_backend is not None:
            backend_upper = selected_backend.upper()
            backend = DiffusionAttentionBackendEnum[backend_upper]
            logger.info("Using diffusion attention backend '%s'", backend_upper)
            return backend.get_path()

        # TODO: Add FAv2 
        # https://github.com/vllm-project/vllm-gaudi/blob/6c13d8adcba50ce102ea1a7817b2106e4da38af0/vllm_gaudi/extension/kernels.py
        # if fav2:
        #     logger.info("Defaulting to diffusion attention backend FLASH_ATTN")
        #     return DiffusionAttentionBackendEnum.FLASH_ATTN.get_path()

        logger.info("Falling back to diffusion attention backend SDPA")
        return DiffusionAttentionBackendEnum.TORCH_SDPA.get_path()

    @classmethod
    def get_torch_device(cls, local_rank: int | None = None) -> torch.device:
        return torch.device("hpu")

    @classmethod
    def get_device_count(cls) -> int:
        return torch.hpu.device_count()

    @classmethod
    def get_device_version(cls) -> str | None:
        return None

    @classmethod
    def synchronize(cls) -> None:
        torch.hpu.synchronize()

    @classmethod
    def get_free_memory(cls, device: torch.device | None = None) -> int:
        free_hpu_memory, _ = torch.hpu.mem_get_info()
        return free_hpu_memory

    @classmethod
    def get_device_total_memory(cls, device_id: int = 0) -> int:
        _, total_hpu_memory = torch.hpu.mem_get_info()
        return total_hpu_memory
