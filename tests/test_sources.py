from ensdiv import sources


def test_class_order_and_index_are_consistent():
    assert sources.CLASSES == ["NV", "MEL", "BCC", "BKL", "AK", "SCC", "VASC", "DF"]
    assert [sources.IDX[c] for c in sources.CLASSES] == list(range(8))


def test_label_maps_only_target_known_classes_and_cover_expected_ones():
    known = set(sources.CLASSES)
    for m in (sources.DERM7PT_MAP, sources.PAD_MAP, sources.HAM_MAP):
        assert set(m.values()) <= known
    assert set(sources.PAD_MAP.values()) == {"AK", "BCC", "MEL", "NV", "SCC", "BKL"}
    assert set(sources.HAM_MAP.values()) == known - {"SCC"}
    assert set(sources.DERM7PT_MAP.values()) == {"BCC", "NV", "MEL", "BKL", "DF", "VASC"}
    assert sources.DERM7PT_MAP["melanoma (in situ)"] == "MEL"
    assert sources.HAM_MAP["akiec"] == "AK"


def test_tables_registry_matches_config_tables():
    from ensdiv import config

    cfg = config.load()
    assert set(sources.TABLES) == {"isic2019", *cfg.data.external}
    assert all(callable(f) for f in sources.TABLES.values())
