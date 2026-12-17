import numpy as np
import pandas as pd
import pytest

from src.data import (PATHOLOGIES, add_label_columns, class_weights, clean_metadata,
                      labels_to_vector, patient_split, subset_patients)


def test_labels_ids():
    y = labels_to_vector([3, 5])
    assert y.shape == (14,)
    assert np.flatnonzero(y).tolist() == [2, 4]  # Effusion, Mass
    assert PATHOLOGIES[2] == "Effusion" and PATHOLOGIES[4] == "Mass"


def test_labels_no_finding_and_names():
    assert labels_to_vector([0]).sum() == 0
    assert labels_to_vector(["Pleural_Thickening", "Hernia"]).tolist()[-2:] == [1.0, 1.0]
    assert labels_to_vector("Effusion|Mass").sum() == 2
    with pytest.raises(ValueError):
        labels_to_vector([15])


def _df(n_patients=200, per=5):
    ids = [f"p{i}" for i in range(n_patients) for _ in range(per)]
    return pd.DataFrame({"patient_id": ids})


def test_no_patient_overlap():
    s = patient_split(_df()["patient_id"], seed=1)
    tr, va, te = map(set, (s["train"], s["val"], s["test"]))
    assert not tr & va and not tr & te and not va & te
    assert len(tr | va | te) == 200


def test_split_is_reproducible_and_seed_dependent():
    ids = _df()["patient_id"]
    assert patient_split(ids, 7) == patient_split(ids, 7)
    assert patient_split(ids, 7) != patient_split(ids, 8)


def test_subset_inside_train():
    s = patient_split(_df()["patient_id"], 1)
    sub = subset_patients(s["train"], 0.1, 1)
    assert set(sub) <= set(s["train"])
    assert len(sub) == round(len(s["train"]) * 0.1)
    assert sub == subset_patients(s["train"], 0.1, 1)


def test_clean_flags_bad_ages_and_duplicates():
    df = pd.DataFrame({"patient_id": ["a", "a", "b"], "scan_id": [0, 0, 1],
                       "age": [30, 30, 414], "labels": [[0], [0], [3]]})
    out, rep = clean_metadata(df, 100)
    assert len(out) == 2 and rep["dropped_duplicates"] == 1
    assert rep["impossible_ages_flagged"] == 1 and out["age"].isna().sum() == 1


def test_class_weight_by_hand():
    df = add_label_columns(pd.DataFrame({"labels": [[2]] + [[0]] * 39}))
    assert class_weights(df)["Cardiomegaly"] == pytest.approx(39.0)  # 39 neg / 1 pos
