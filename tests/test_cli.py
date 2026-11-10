import pytest

from uniatlas.cli import build_main, prepare_main


@pytest.mark.parametrize("main", [prepare_main, build_main])
def test_help(main, capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["--help"])
    assert exit_info.value.code == 0
    assert "examples:" in capsys.readouterr().out


def test_bad_modality_type_is_rejected(tmp_path):
    with pytest.raises(SystemExit):
        build_main(["--data", str(tmp_path), "--output", str(tmp_path / "out"), "--modality-type", "t1=pet"])


def test_bad_gpu_list_is_rejected(tmp_path, capsys):
    with pytest.raises(SystemExit):
        build_main(["--data", str(tmp_path), "--output", str(tmp_path / "out"), "--gpus", "0;1"])
    assert "--gpus expects" in capsys.readouterr().err


def test_build_options_reach_config(monkeypatch, tmp_path):
    import uniatlas.atlas

    captured = {}
    monkeypatch.setattr(uniatlas.atlas, "build_atlas", lambda data, output, cfg, **kw: captured.update(cfg=cfg, **kw))
    build_main(["--data", str(tmp_path), "--output", str(tmp_path / "out"), "--labels", "1", "3",
                "--io-steps", "50", "--seg-guidance", "--io-lr", "1e-4", "--svf-steps", "20", "--sharpen",
                "--modality-type", "pet=mri", "--gpus", "0,2"])
    cfg = captured["cfg"]
    assert cfg.labels == [1, 3] and cfg.io_steps == 50 and cfg.seg_guidance and cfg.sharpen
    assert cfg.io_lr == 1e-4 and cfg.svf_steps == 20 and cfg.iterations == 6
    assert captured["modality_types"] == {"pet": "mri"} and captured["gpus"] == [0, 2]
