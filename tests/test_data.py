import itk
import numpy as np
import pytest

from uniatlas.data import Grid, check_prepared, find_cohorts, modality_kind, prepare_dataset, read_grid


def write(path, array, spacing=(1.0, 1.0, 1.0), origin=(0.0, 0.0, 0.0)):
    path.parent.mkdir(parents=True, exist_ok=True)
    image = itk.image_from_array(np.ascontiguousarray(array))
    image.SetSpacing(spacing)
    image.SetOrigin(origin)
    itk.imwrite(image, str(path))


def box_case(shape, box, value=100.0, label=3):
    image = np.full(shape, 1.0, dtype=np.float32)
    seg = np.zeros(shape, dtype=np.uint8)
    image[box] = value
    seg[box] = label
    return image, seg


@pytest.fixture
def raw(tmp_path):
    root = tmp_path / "raw"
    for name, shape, box, spacing in [
        ("ct", (20, 24, 28), np.s_[5:10, 6:12, 8:16], (1.0, 1.0, 2.0)),
        ("mri", (16, 30, 30), np.s_[2:8, 10:20, 4:12], (1.5, 1.0, 1.0)),
    ]:
        image, seg = box_case(shape, box)
        write(root / name / "images" / "case.nii.gz", image, spacing, (10.0, -5.0, 3.0))
        write(root / name / "segmentations" / "case.nii.gz", seg, spacing, (10.0, -5.0, 3.0))
    return root


def test_find_cohorts(raw):
    cohorts = find_cohorts(raw)
    assert list(cohorts) == ["ct", "mri"]
    assert cohorts["ct"][0].kind == "ct" and cohorts["mri"][0].kind == "mri"
    assert cohorts["ct"][0].seg is not None
    assert find_cohorts(raw, modality_types={"mri": "ct"})["mri"][0].kind == "ct"


@pytest.mark.parametrize("name", ["ct", "CT", "CT_arterial", "abdomen-ct", "pet_ct", "ct2"])
def test_ct_as_a_separate_word_is_ct(name):
    assert modality_kind(name) == "ct"


@pytest.mark.parametrize("name", ["mri", "t1", "structural", "t1_corrected", "reconstructed", "oct", "cta"])
def test_ct_inside_another_word_is_mri(name):
    assert modality_kind(name) == "mri"


def test_ambiguous_folder_names_and_unused_segmentations_are_reported(tmp_path, capsys):
    image, seg = box_case((8, 9, 10), np.s_[2:4, 2:4, 2:4])
    write(tmp_path / "structural" / "images" / "a.nii.gz", image)
    write(tmp_path / "structural" / "segmentations" / "a.nii.gz", seg)
    write(tmp_path / "structural" / "segmentations" / "b.nii.gz", seg)
    cohorts = find_cohorts(tmp_path)
    assert cohorts["structural"][0].kind == "mri" and cohorts["structural"][0].seg is not None
    out = capsys.readouterr().out
    assert "--modality-type structural=ct" in out
    assert "1 files" in out and "b.nii.gz" in out
    # Nothing is reported once the type is given.
    find_cohorts(tmp_path, modality_types={"structural": "mri"})
    assert "--modality-type" not in capsys.readouterr().out


def test_prepare_puts_everything_on_one_grid(raw, tmp_path):
    out = tmp_path / "prepared"
    summary = prepare_dataset(raw, out, crop_labels=[3], margin_mm=2, center="organ", spacing=(1, 1, 1))
    cohorts = find_cohorts(out)
    grid = check_prepared(cohorts)
    assert grid.spacing.tolist() == [1.0, 1.0, 1.0]
    assert all(n % 16 == 0 for n in summary["grid"]["size"])

    # Organ centering puts each labeled box's center at the physical origin.
    for subjects in cohorts.values():
        seg = itk.imread(subjects[0].seg)
        coords = np.argwhere(itk.array_from_image(seg) > 0)
        center = Grid.of(seg).physical(((coords.min(0) + coords.max(0)) / 2)[::-1])
        assert np.all(np.abs(center) <= 1.0)
        image = itk.array_from_image(itk.imread(subjects[0].image))
        assert image[tuple(coords[len(coords) // 2])] == pytest.approx(100.0)


def test_existing_shared_grid_is_kept(tmp_path):
    root = tmp_path / "raw"
    for name in ("t1", "t2"):
        image, _ = box_case((8, 9, 10), np.s_[2:4, 2:4, 2:4])
        write(root / name / "images" / "a.nii.gz", image)
    prepare_dataset(root, tmp_path / "out")
    assert read_grid(tmp_path / "out" / "t1" / "images" / "a.nii.gz").size.tolist() == [10, 9, 8]


def test_shared_grid_does_not_need_ras(tmp_path):
    for name in ("t1", "t2"):
        path = tmp_path / name / "images" / "a.nii.gz"
        path.parent.mkdir(parents=True)
        image = itk.image_from_array(np.ones((8, 9, 10), dtype=np.float32))
        image.SetDirection(np.diag([-1.0, -1.0, 1.0]))
        itk.imwrite(image, str(path))
    assert check_prepared(find_cohorts(tmp_path)).size.tolist() == [10, 9, 8]
