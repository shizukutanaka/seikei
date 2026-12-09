from seikei.environment import GpuInfo, best_vram_gb


def test_best_vram_picks_largest():
    gpus = [GpuInfo("A", 8.0), GpuInfo("B", 24.0)]
    assert best_vram_gb(gpus) == 24.0


def test_best_vram_none_when_empty():
    assert best_vram_gb([]) is None
