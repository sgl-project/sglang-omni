# SPDX-License-Identifier: Apache-2.0
"""SGLang-native VoxCPM (V1) synthesis model."""

from sglang_omni.models.voxcpm_common.model import VoxCPMModelBase


class VoxCPMSGLangModel(VoxCPMModelBase):
    version = "v1"


EntryClass = VoxCPMSGLangModel
