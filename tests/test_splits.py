import pytest
from datasets.split_sequences import split_sequences, save_splits, assert_disjoint


def test_split_integrity(tmp_path):
    records = [{'sequence': str(i//3), 'frame_id': str(i)} for i in range(300)]
    evaluation = [{'sequence': 'untouched', 'frame_id': 'x'}]
    a = split_sequences(records, evaluation)
    assert [len(a[p]) for p in ('train', 'validation', 'calibration')] == [255, 15, 30]
    assert a == split_sequences(records, evaluation)
    assert a['evaluation'] == evaluation
    save_splits(a, tmp_path)
    assert_disjoint([tmp_path / f'{p}.json' for p in a])
    with pytest.raises(FileExistsError): save_splits(a, tmp_path)
    with pytest.raises(ValueError): split_sequences(records, [{'sequence': '0'}])
