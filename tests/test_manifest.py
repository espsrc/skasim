"""Run manifest behavior."""

import json
import re
from datetime import datetime

import pytest

from skasim.config import SimConfig
from skasim.manifest import RunManifest, create_run_context


def test_manifest_serializes_structured_outputs():
    """Manifest outputs include kind, path, and image product metadata."""
    manifest = RunManifest(
        run_id="example",
        started_at=datetime(2026, 5, 22, 17, 30, 0),
        config=SimConfig(),
    )

    manifest.add_output(kind="visibility", path="visibilities.MS")
    manifest.add_output(
        kind="image_product",
        path="example_wsclean-MFS-image.fits",
        image_product_id="example_wsclean",
        imager="wsclean",
        role="image",
    )

    data = json.loads(manifest.model_dump_json())

    assert data["outputs"][0]["kind"] == "visibility"
    assert data["outputs"][0]["path"] == "visibilities.MS"
    assert data["outputs"][1]["kind"] == "image_product"
    assert data["outputs"][1]["imager"] == "wsclean"
    assert data["outputs"][1]["role"] == "image"
    assert "example_wsclean-MFS-image.fits" in manifest.model_dump_json()


def test_create_run_context_records_log_and_manifest_outputs(tmp_path):
    """Run contexts identify log and manifest outputs by kind."""
    config = SimConfig(output_dir=str(tmp_path / "example"))
    ctx = create_run_context(config)

    outputs = {output.kind: output.path for output in ctx.manifest.outputs}

    assert outputs["log"].endswith(".log")
    assert outputs["manifest"] == "run_manifest.json"


def test_create_run_context_overwrite_cleans_existing_output_dir(tmp_path):
    """--overwrite starts from a clean exact output directory."""
    work_dir = tmp_path / "example"
    stale_ms_field = work_dir / "visibilities.MS" / "FIELD"
    stale_ms_field.mkdir(parents=True)
    (stale_ms_field / "table.lock").write_text("stale lock", encoding="utf-8")
    (work_dir / "old-image.fits").write_text("stale image", encoding="utf-8")
    (work_dir / "run_manifest.json").write_text("{}", encoding="utf-8")

    config = SimConfig(output_dir=str(work_dir), overwrite=True)

    ctx = create_run_context(config)

    assert ctx.work_dir == work_dir
    assert not (work_dir / "old-image.fits").exists()
    assert not (work_dir / "visibilities.MS").exists()
    assert ctx.manifest_path.exists()


def test_default_run_id_uses_second_precision(tmp_path, monkeypatch):
    """Default run IDs use YYYYMMDD_HHMMSS_<telescope> without random suffixes."""
    monkeypatch.chdir(tmp_path)

    ctx = create_run_context(SimConfig(telescope="MEERKAT"))

    assert re.fullmatch(r"\d{8}_\d{6}_MEERKAT", ctx.manifest.run_id)
    assert ctx.work_dir.name == ctx.manifest.run_id


def test_create_run_context_keeps_explicit_seed(tmp_path):
    """An explicit seed is recorded unchanged."""
    ctx = create_run_context(SimConfig(output_dir=str(tmp_path / "run"), seed=7))
    assert ctx.manifest.seed == 7
    saved = json.loads(ctx.manifest_path.read_text(encoding="utf-8"))
    assert saved["seed"] == 7


def test_create_run_context_draws_and_records_seed(tmp_path):
    """Without a seed one is drawn, so the run can be replayed with it."""
    ctx = create_run_context(SimConfig(output_dir=str(tmp_path / "run")))
    assert isinstance(ctx.manifest.seed, int)
    saved = json.loads(ctx.manifest_path.read_text(encoding="utf-8"))
    assert saved["seed"] == ctx.manifest.seed


def test_random_streams_follow_the_run_seed(tmp_path):
    """Each stream is fixed by the run seed and independent of the others."""
    a = create_run_context(SimConfig(output_dir=str(tmp_path / "a"), seed=7))
    b = create_run_context(SimConfig(output_dir=str(tmp_path / "b"), seed=7))
    c = create_run_context(SimConfig(output_dir=str(tmp_path / "c"), seed=8))

    assert a.random_seed("noise") == b.random_seed("noise")
    assert a.random_seed("generated_sources") == b.random_seed("generated_sources")
    assert a.random_seed("noise") != a.random_seed("generated_sources")
    assert a.random_seed("noise") != c.random_seed("noise")


def _previous_run(path):
    """Make a directory that looks like an earlier skasim run."""
    path.mkdir(parents=True)
    (path / "run_manifest.json").write_text("{}", encoding="utf-8")
    (path / "old-image.fits").write_text("stale image", encoding="utf-8")
    return path


def test_create_run_context_rejects_non_empty_dir_without_overwrite(tmp_path):
    """Products of an earlier run are never mixed into a new one."""
    work_dir = _previous_run(tmp_path / "run")

    with pytest.raises(FileExistsError, match="is not empty.*--overwrite"):
        create_run_context(SimConfig(output_dir=str(work_dir)))
    assert (work_dir / "old-image.fits").exists()


def test_create_run_context_reuses_empty_existing_dir(tmp_path):
    """An existing empty directory (e.g. made by a batch script) is fine."""
    work_dir = tmp_path / "run"
    work_dir.mkdir()

    ctx = create_run_context(SimConfig(output_dir=str(work_dir)))

    assert ctx.manifest_path.exists()


def test_overwrite_refuses_directory_without_run_manifest(tmp_path):
    """Overwrite deletes only directories that hold a previous skasim run."""
    work_dir = tmp_path / "data"
    work_dir.mkdir()
    (work_dir / "precious.fits").write_text("keep me", encoding="utf-8")

    with pytest.raises(PermissionError, match="no run_manifest.json"):
        create_run_context(SimConfig(output_dir=str(work_dir), overwrite=True))
    assert (work_dir / "precious.fits").exists()


@pytest.mark.parametrize("cwd_below", [False, True])
def test_overwrite_refuses_working_directory_and_its_parents(
    tmp_path, monkeypatch, cwd_below
):
    """output_dir="." (or a parent of it) is never deleted, even with a manifest."""
    work_dir = _previous_run(tmp_path / "run")
    cwd = work_dir / "sub" if cwd_below else work_dir
    cwd.mkdir(exist_ok=True)
    monkeypatch.chdir(cwd)

    output_dir = ".." if cwd_below else "."
    with pytest.raises(PermissionError, match="working directory"):
        create_run_context(SimConfig(output_dir=output_dir, overwrite=True))
    assert (work_dir / "old-image.fits").exists()


def test_overwrite_refuses_home_directory(tmp_path, monkeypatch):
    """The home directory is never deleted, even with a manifest."""
    home = _previous_run(tmp_path / "home")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(tmp_path)

    with pytest.raises(PermissionError, match="home directory"):
        create_run_context(SimConfig(output_dir=str(home), overwrite=True))
    assert (home / "old-image.fits").exists()


def test_create_run_context_rejects_file_as_output_dir(tmp_path):
    """An output path that is a file is an error, with or without overwrite."""
    target = tmp_path / "run"
    target.write_text("not a directory", encoding="utf-8")

    with pytest.raises(FileExistsError, match="not a directory"):
        create_run_context(SimConfig(output_dir=str(target), overwrite=True))
