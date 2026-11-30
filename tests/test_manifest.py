"""Run manifest behavior."""

import json
import re
from datetime import datetime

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
