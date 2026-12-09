import posttrain_rt


def test_package_import_exposes_version() -> None:
    assert isinstance(posttrain_rt.__version__, str)
    assert len(posttrain_rt.__version__) > 0
