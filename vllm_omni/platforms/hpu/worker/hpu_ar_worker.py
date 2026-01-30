# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.v1.worker.workspace import init_workspace_manager

from vllm_gaudi.v1.worker.hpu_worker import HPUWorker
from vllm.distributed import (ensure_model_parallel_initialized, init_distributed_environment)

from vllm_omni.platforms.hpu.worker.hpu_ar_model_runner import HPUARModelRunner
from vllm_omni.worker.mixins import OmniWorkerMixin


class HPUARWorker(OmniWorkerMixin, HPUWorker):
    """HPU AR worker for thinker/talker stages in Omni model."""

    def init_device(self):
        self.device = torch.device("hpu")
        num_ubatches = 1
        init_workspace_manager(self.device, num_ubatches)

        self.model_runner = HPUARModelRunner(self.vllm_config, self.device)
