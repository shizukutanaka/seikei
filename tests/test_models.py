from seikei.models import BACKENDS, get_backend, recommend


def test_registry_entries_are_complete():
    for info in BACKENDS.values():
        assert info.display_name and info.provider and info.license
        assert info.vram_gb >= 0 and info.weights_gb >= 0
        assert info.kind in ("shape", "textured")


def test_hunyuan_license_risk_is_flagged():
    info = get_backend("hunyuan3d21")
    assert not info.license_ok_commercial
    assert info.explicit_opt_in
    assert "EU" in info.license_warning


def test_mit_backends_are_commercially_clean():
    for bid in ("triposg", "triposr", "trellis", "trellis2"):
        assert get_backend(bid).license_ok_commercial, bid


def test_recommend_respects_vram_and_skips_mock():
    recs = recommend(8.0, want_texture=False)
    ids = [r.id for r in recs]
    assert "triposg" in ids and "triposr" in ids
    assert "trellis2" not in ids and "mock" not in ids


def test_recommend_prefers_clean_license():
    recs = recommend(32.0, want_texture=True)
    assert recs[0].license_ok_commercial
    assert recs[-1].id == "hunyuan3d21"


def test_unknown_backend_raises():
    try:
        get_backend("nope")
    except ValueError as exc:
        assert "unknown backend" in str(exc)
    else:
        raise AssertionError("expected ValueError")
