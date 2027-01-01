# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import os

from flagmega.runtime.hal.tsingmicro.hal import TsingmicroDeviceHal


def test_hal_declares_txda_device_contract(monkeypatch):
    monkeypatch.delenv("PRECISION_MODE", raising=False)
    hal = TsingmicroDeviceHal()
    assert hal.supports_target("tsingmicro-tx81")
    assert not hal.supports_target("nvidia-sm90")
    assert hal.device_type == "txda"
    assert hal.stream_attr == "txda_stream"
    assert hal.source_root_dtypes["bfloat16"] == 2
    hal.prepare_process_environment("tsingmicro-tx81")
    assert os.environ["PRECISION_MODE"] == "2"
