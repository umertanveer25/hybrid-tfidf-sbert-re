"""Verify all 5 bundled RE datasets load cleanly with expected dimensions."""

from hybrid_re import DATASET_SPECS, load_dataset


EXPECTED = {
    "PROMISE_exp": (969, 12, 10),
    "DOSSPRE": (1316, 11, 10),
    "FR_NFR": (6086, 2, 10),
    "FNFC": (7060, 14, 5),
    "Medical_Req": (320, 2, 10),
}


def test_all_five_datasets_present_and_valid():
    assert set(DATASET_SPECS.keys()) == set(EXPECTED.keys())
    for name, (exp_n, exp_c, exp_folds) in EXPECTED.items():
        ds = load_dataset(name)
        assert ds["n_samples"] == exp_n
        assert ds["n_classes"] == exp_c
        assert ds["n_splits"] == exp_folds
        assert len(ds["texts"]) == exp_n
        assert len(ds["y"]) == exp_n
        assert all(isinstance(t, str) and len(t) > 0 for t in ds["texts"])
