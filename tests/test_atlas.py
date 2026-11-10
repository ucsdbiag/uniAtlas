import io
import multiprocessing
import sys
import time

import numpy as np
import pytest
import torch
from tqdm import tqdm

from uniatlas.atlas import AtlasConfig, _check_config, _check_gpus, _wait_for, aggregate, mean_velocity, vote


def test_aggregate():
    arrays = [np.full((2, 2), x, dtype=np.float32) for x in (1, 2, 3, 4, 100)]
    assert aggregate(arrays, "mean").tolist() == [[22.0] * 2] * 2
    assert aggregate(arrays, "median").tolist() == [[3.0] * 2] * 2
    # trim 0.2 of 5 values drops the lowest and the highest
    assert aggregate(arrays, "trimmed-mean", 0.2).tolist() == [[3.0] * 2] * 2
    assert aggregate(arrays, "trimmed-mean", 0.1).tolist() == [[22.0] * 2] * 2
    assert aggregate(arrays, "median").dtype == np.float32
    assert aggregate(iter(arrays), "mean").tolist() == [[22.0] * 2] * 2
    assert aggregate(arrays, "mean").dtype == np.float32


def test_centering_weights_modalities_equally():
    # 3 CT velocities around +1 and 1 MRI velocity at -1: the balanced center is 0,
    # not the subject mean of 0.5.
    ct = [torch.full((1, 3, 2, 2, 2), x) for x in (0.5, 1.0, 1.5)]
    mri = [torch.full((1, 3, 2, 2, 2), -1.0)]
    assert torch.allclose(mean_velocity({"ct": ct, "mri": mri}), torch.zeros(1, 3, 2, 2, 2))


def test_single_modality_centering_is_subject_mean():
    vs = [torch.full((1, 3, 2, 2, 2), x) for x in (1.0, 2.0, 6.0)]
    assert torch.allclose(mean_velocity({"ct": vs}), torch.full((1, 3, 2, 2, 2), 3.0))


def test_vote():
    stack = np.array([[0, 1, 2], [1, 1, 2], [1, 0, 3]])
    assert vote(stack).tolist() == [1, 1, 2]
    # Labels outside label_ids are never chosen.
    assert vote(stack, np.array([0, 1])).tolist() == [1, 1, 0]
    # A tie goes to the lower label.
    assert vote(np.array([[2, 5], [1, 0]])).tolist() == [1, 0]
    assert vote([np.zeros((2, 2), np.uint8), np.ones((2, 2), np.uint8)]).dtype == np.uint8


@pytest.mark.parametrize("labels", [[0], [1, 256], [-1]])
def test_labels_outside_1_to_255_are_rejected(labels):
    with pytest.raises(ValueError, match="between 1 and 255"):
        _check_config(AtlasConfig(labels=labels, save_segmentations=True))


def test_labels_without_segmentations_are_reported(capsys):
    _check_config(AtlasConfig(labels=[1]))
    assert "--labels has no effect" in capsys.readouterr().out
    _check_config(AtlasConfig(labels=[1], save_segmentations=True))
    assert capsys.readouterr().out == ""


def test_missing_gpu_is_rejected():
    with pytest.raises(ValueError, match="not found"):
        _check_gpus([torch.cuda.device_count()])
    assert _check_gpus([]) == []


def test_repeated_gpu_is_rejected():
    with pytest.raises(ValueError, match="listed more than once"):
        _check_gpus([0, 1, 0])


def test_a_failed_worker_ends_the_wait(tmp_path):
    context = multiprocessing.get_context("fork")
    busy = context.Process(target=time.sleep, args=(60,))
    failing = context.Process(target=sys.exit, args=(3,))
    workers = [(0, busy), (1, failing)]
    for _, process in workers:
        process.start()
    try:
        with pytest.raises(RuntimeError, match="GPU 1 failed with exit code 3"):
            _wait_for(workers, tmp_path, tqdm(total=2, file=io.StringIO()))
        assert busy.is_alive()
    finally:
        busy.terminate()
        busy.join()


def save_after(delay, path):
    time.sleep(delay)
    path.touch()


def test_wait_counts_the_saved_velocities(tmp_path):
    context = multiprocessing.get_context("fork")
    workers = [(gpu, context.Process(target=save_after, args=(0.05, tmp_path / f"{gpu}.pt"))) for gpu in (0, 1)]
    for _, process in workers:
        process.start()
    progress = tqdm(total=2, file=io.StringIO())
    _wait_for(workers, tmp_path, progress)
    assert [process.exitcode for _, process in workers] == [0, 0]
    assert progress.n == 2
