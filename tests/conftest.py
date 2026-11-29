import os
import tempfile

import pytest

# До імпорту тестових модулів: finmon.api створює Copilot під час імпорту, і він не має писати в data/checkpoints.sqlite.
os.environ["FINMON_CHECKPOINT"] = f"sqlite:///{tempfile.mkdtemp(prefix='finmon-cp-')}/import.sqlite"


@pytest.fixture(autouse=True)
def _isolated_checkpoints(monkeypatch, tmp_path):
    """Кожен тест — власна база контрольних точок."""
    monkeypatch.setenv("FINMON_CHECKPOINT", f"sqlite:///{tmp_path}/checkpoints.sqlite")
