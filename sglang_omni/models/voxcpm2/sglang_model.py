# SPDX-License-Identifier: Apache-2.0
"""SGLang-native VoxCPM2 synthesis model."""

from sglang_omni.models.voxcpm_common.model import VoxCPMModelBase


class VoxCPM2SGLangModel(VoxCPMModelBase):
    version = "v2"


EntryClass = VoxCPM2SGLangModel
