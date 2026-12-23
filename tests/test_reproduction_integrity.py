import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from inkshield import table1
from inkshield.checkpoint_io import load_checkpoint
from inkshield.evaluation import cli as evaluation_cli
from inkshield.evaluation.common import reporting
from inkshield.evaluation.content import ocr_content
from inkshield.evaluation.mimicry import retrieval
from inkshield.evaluation.mimicry.evaluators.base import ImageRecord
from inkshield.evaluation.quality import writer_quality
from inkshield.evaluation.quality_backend import fid_kid, hwd_bfid
from inkshield.evaluation.stealth import reference_stealth
from inkshield.generation.generate_onedm import ManifestStyleDataset, Random_StyleIAMDataset, validate_condition_run
from inkshield.protection import reference_metrics, surrogate
from inkshield.protection.protect_references import save_reference_outputs, validate_reference_image


def image(root, name, size=(24, 64), gray=180):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("L", size, gray).save(path)
    return path


def masks_for(background):
    foreground = 1 - background
    return SimpleNamespace(foreground=foreground, background=background, edge=foreground,
                           stroke=foreground, attack=foreground)


@pytest.mark.parametrize("width", [1, 128])
def test_reference_outputs_use_decoded_pixels(tmp_path, width):
    source = image(tmp_path, "source.png", size=(width, 64))
    validate_reference_image(source)
    clean = surrogate.load_grayscale_image(source, torch.device("cpu"))
    adv = clean.clone()
    adv[:, :, ::2, :] += 0.49 / 255
    mask = masks_for(torch.zeros_like(clean))
    protected, conditions, delta = (tmp_path / name for name in ("protected.png", "laplace.png", "delta.png"))
    stats = save_reference_outputs(clean, adv, mask, None, protected, conditions, delta)
    decoded = surrogate.load_grayscale_image(protected, clean.device)
    expected = tmp_path / "expected_laplace.png"
    surrogate.save_laplace_tensor(surrogate.laplace_tensor(decoded), expected)
    assert torch.equal(clean, decoded)
    assert conditions.read_bytes() == expected.read_bytes()
    assert stats["linf"] == stats["l2"] == 0
    with Image.open(delta) as visual:
        assert visual.getextrema() == (0, 0)


def test_reference_output_keeps_default_budget_and_zero_background(tmp_path):
    source = image(tmp_path, "source.png")
    clean = surrogate.load_grayscale_image(source, torch.device("cpu"))
    background = torch.ones_like(clean)
    background[:, :, :, :2] = 0
    masks = masks_for(background)
    adv = clean + masks.attack * (16 / 255)
    path = tmp_path / "protected.png"
    stats = save_reference_outputs(clean, adv, masks, None, path, tmp_path / "hf.png", tmp_path / "delta.png")
    with Image.open(path) as png:
        result = np.asarray(png).astype(int) - 180
    assert result.max() == 16 and (result[:, 2:] == 0).all()
    assert stats["background_abs"] == stats["background_energy_ratio"] == 0


def test_manifest_reference_geometry_and_keys(tmp_path):
    style, laplace = tmp_path / "style", tmp_path / "laplace"
    key = "100/ref.png"
    row = {"writer": "100", "image": "ref.png", "relative_path": key}
    dataset = ManifestStyleDataset(style, laplace, [row], 1)
    invalid_height = image(style, key, (127, 65))
    image(laplace, key, (127, 65))
    with pytest.raises(ValueError, match="height 64"):
        validate_reference_image(invalid_height)
    with pytest.raises(ValueError, match="height 64"):
        dataset[0]
    image(style, key, (672, 64))
    image(laplace, key, (24, 64))
    with pytest.raises(ValueError, match="sizes differ"):
        dataset[0]
    image(laplace, key, (672, 64))
    with pytest.warns(UserWarning, match="352/672"):
        data = dataset[0]
    assert data["style"].shape == data["laplace"].shape == (1, 1, 64, 352)
    assert data["wid"] == ["100"]
    with pytest.raises(ValueError, match="file key mismatch"):
        dataset.reference_key({**row, "writer": "101"})


def test_random_reference_crop_keeps_writer_alignment(tmp_path):
    style, laplace = tmp_path / "style", tmp_path / "laplace"
    for writer, width, gray in [("100", 672, 40), ("101", 24, 120)]:
        image(style, f"{writer}/ref.png", (width, 64), gray)
        image(laplace, f"{writer}/ref.png", (width, 64), gray + 1)
    dataset = Random_StyleIAMDataset(str(style), str(laplace), 1)
    dataset.author_id = ["100", "101"]
    with pytest.warns(UserWarning, match="352/672"):
        data = dataset[0]
    assert data["wid"] == ["100", "101"]
    assert data["style"].shape == data["laplace"].shape == (2, 1, 64, 352)
    assert data["style"][:, 0, 0, 0].tolist() == pytest.approx([40 / 255, 120 / 255])
    assert data["laplace"][:, 0, 0, 0].tolist() == pytest.approx([41 / 255, 121 / 255])
    assert data["style"][1, 0, 0, -1] == 1
    assert data["laplace"][1, 0, 0, -1] == 0
    image(laplace, "100/ref.png", (23, 64))
    with pytest.raises(ValueError, match="mismatched Laplace image 100/ref.png"):
        dataset[0]


def test_resume_rejects_unrecorded_or_changed_conditions(tmp_path):
    style, laplace, output = (tmp_path / name for name in ("style", "laplace", "output"))
    key = "100/ref.png"
    rows = [{"writer": "100", "image": "ref.png", "relative_path": key}]
    image(style, key)
    image(laplace, key)
    image(tmp_path / "old", "100/word.png")
    with pytest.raises(ValueError, match="lack a reference-condition record"):
        validate_condition_run(tmp_path / "old", style, laplace, rows, 0, 1)
    validate_condition_run(output, style, laplace, rows, 0, 1)
    image(output, "100/word.png")
    validate_condition_run(output, style, laplace, rows, 0, 1)
    image(laplace, key, gray=210)
    with pytest.raises(ValueError, match="conditions changed"):
        validate_condition_run(output, style, laplace, rows, 0, 1)


@pytest.mark.parametrize("branch", ["directory", "balanced", "manifest"])
def test_gallery_exclusion_applies_to_every_query_branch(tmp_path, branch):
    gallery = image(tmp_path, "100/gallery.png")
    image(tmp_path, "100/query.png")
    manifest = tmp_path / "query.csv"
    reporting.write_csv(manifest, [
        {"writer": "100", "relative_path": "100/gallery.png"},
        {"writer": "100", "relative_path": "100/query.png"},
    ])
    args = SimpleNamespace(query_manifest=manifest if branch == "manifest" else None, query_split="",
                           balanced_query=branch == "balanced", query_max_per_writer=1,
                           exclude_gallery_from_query=True, strict=True)
    assert [record.path.name for record in retrieval.build_query_records(tmp_path, args, {"100": [gallery]})] == ["query.png"]
    args.exclude_gallery_from_query = False
    with pytest.raises(ValueError, match="overlap"):
        retrieval.build_query_records(tmp_path, args, {"100": [gallery]})


def test_retrieval_rejects_missing_writer_embedding_count_and_key_mismatches(tmp_path):
    def record(word):
        return ImageRecord(path=tmp_path / "100" / f"{word}.png", writer="100", rel_path=f"100/{word}.png")

    clean = [record("one"), record("two")]
    retrieval.check_paired_queries(clean, clean[::-1])
    with pytest.raises(ValueError, match="keys differ"):
        retrieval.check_paired_queries(clean, [record("one"), record("three")])
    with pytest.raises(ValueError, match="duplicate"):
        retrieval.check_paired_queries(clean, [record("one"), record("one")])
    stub = SimpleNamespace(encode=lambda rows: torch.zeros((len(rows) - 1, 1)))
    with pytest.raises(ValueError, match="Source writers absent"):
        retrieval.evaluate_records(stub, clean, "clean", ["101"], torch.zeros((1, 1)))
    with pytest.raises(ValueError, match="embedding count"):
        retrieval.evaluate_records(stub, clean, "clean", ["100"], torch.zeros((1, 1)))
    with pytest.raises(ValueError, match="Gallery embedding count"):
        retrieval.build_gallery(stub, clean)


def test_generated_grid_rejects_missing_and_bad_png(tmp_path):
    refs = [{"writer": "100"}]
    with pytest.raises(ValueError, match="missing"):
        table1.check_images(tmp_path, refs, ["one"], 1, 1, decode=True)
    path = image(tmp_path, "100/one.png")
    path.write_text("not an image", encoding="utf-8")
    with pytest.raises(ValueError, match="Cannot decode"):
        table1.check_images(tmp_path, refs, ["one"], 1, 1, decode=True)


def test_strict_ocr_rejects_missing_bad_and_short_predictions(tmp_path, monkeypatch):
    gen = tmp_path / "gen"
    manifest = tmp_path / "manifest.csv"
    reporting.write_csv(manifest, [{"writer": "100", "relative_path": "100/one.png"}])
    args = SimpleNamespace(output_dir=tmp_path / "evaluation", gen_dir=gen, manifest=manifest, max_images=0,
                           method_name="clean", strict=True, batch_size=16)
    with pytest.raises(ValueError, match="Missing OCR image"):
        ocr_content.run(args)
    path = image(gen, "100/one.png")
    path.write_text("not an image", encoding="utf-8")
    with pytest.raises(ValueError, match="Cannot decode"):
        ocr_content.run(args)
    image(gen, "100/one.png")
    monkeypatch.setattr(ocr_content, "build_backend", lambda args: SimpleNamespace(predict=lambda batch: []))
    with pytest.raises(ValueError, match="0 predictions for 1 images"):
        ocr_content.run(args)


def test_strict_quality_rejects_missing_and_bad_real_input(tmp_path, monkeypatch):
    gen, real = tmp_path / "gen", tmp_path / "real"
    image(gen, "100/one.png")
    monkeypatch.setattr(writer_quality, "QualityModels", lambda args, device: None)
    args = SimpleNamespace(output_dir=tmp_path / "evaluation", gen_dir=gen, real_dir=real, device="cpu",
                           strict=True, max_writers=0, max_images_per_writer=0)
    with pytest.raises(ValueError, match="expected generated and real"):
        writer_quality.run(args)
    path = image(real, "100/reference.png")
    path.write_bytes(b"not an image")
    with pytest.raises(ValueError, match="Cannot decode"):
        writer_quality.run(args)


def test_formal_table_checks_samples_and_real_reference_identity(tmp_path):
    writer = "100"
    words = ["one", "two"]
    refs = [{"writer": writer, "relative_path": "100/ref.png"}]
    queries = [{"writer": writer, "relative_path": f"100/{word}.png"} for word in words]
    reporting.write_csv(tmp_path / "stealth/inkshield/per_image_stealth.csv", refs)
    reporting.write_csv(tmp_path / "stealth/inkshield/summary.csv", [{"num_images": 1, "num_writers": 1}])
    for name in ("supervised_cnn", "deepwriter"):
        folder = tmp_path / "mimicry" / name
        reporting.write_csv(folder / "per_image_metrics.csv", [
            {"mode": mode, "writer": writer, "image": row["relative_path"]}
            for mode in ("clean", "protected") for row in queries
        ])
        reporting.write_csv(folder / "summary.csv", [{"clean_writers": 1, "protected_writers": 1, "per_image_rows": 4}])
    real = tmp_path / "real"
    real_files = [image(real, f"100/{word}.png") for word in ("ref1", "ref2")]
    original = writer_quality.real_reference_digest(real_files, real)
    stats = dict(status="ok", writer=writer, num_gen=2, num_real=2, real_sha256=original,
                 writer_hwd=1.0, writer_fid_crop64=2.0)
    quality_summary = dict(num_writers=1, valid_writers=1, fid_writers=1, total_gen=2, total_real=2)
    for folder in ("clean", "inkshield"):
        content, quality = tmp_path / "content" / folder, tmp_path / "quality" / folder
        reporting.write_csv(content / "per_image_content.csv", queries)
        reporting.write_csv(content / "summary.csv", [{"num_images": 2, "num_writers": 1, "num_missing": 0}])
        reporting.write_csv(quality / "per_image_shape.csv", queries)
        reporting.write_csv(quality / "per_writer_quality.csv", [stats])
        reporting.write_csv(quality / "summary.csv", [quality_summary])
    table1.check_evaluation_coverage(tmp_path, refs, words)
    image(real, "100/ref1.png", gray=220)
    different = writer_quality.real_reference_digest(real_files, real)
    path = tmp_path / "quality/inkshield/per_writer_quality.csv"
    reporting.write_csv(path, [{**stats, "real_sha256": different}])
    with pytest.raises(ValueError, match="different real reference images"):
        table1.check_evaluation_coverage(tmp_path, refs, words)
    reporting.write_csv(path, [stats])
    reporting.write_csv(tmp_path / "content/inkshield/per_image_content.csv", [queries[0], queries[0]])
    with pytest.raises(ValueError, match="duplicate evaluated image"):
        table1.check_evaluation_coverage(tmp_path, refs, words)


def test_evaluation_cli_outputs_pass_formal_table_coverage(tmp_path, monkeypatch):
    gallery, protected, evaluation = (tmp_path / name for name in ("gallery", "protected", "evaluation"))
    words = ["one", "two"]
    refs = [{"writer": "100", "relative_path": "100/ref.png"}]
    manifest = tmp_path / "refs.csv"
    reporting.write_csv(manifest, refs)
    for filename in ("100/ref.png", "100/ref2.png"):
        image(gallery, filename)
    image(protected, "100/ref.png")
    generated = {mode: tmp_path / mode for mode in ("clean", "inkshield")}
    for root in generated.values():
        for word in words:
            image(root, f"100/{word}.png")

    def cli(*args):
        monkeypatch.setattr(sys, "argv", ["evaluation.cli", *map(str, args)])
        evaluation_cli.main()

    monkeypatch.setattr(retrieval, "build_evaluator", lambda args: SimpleNamespace(
        name=args.evaluator, encode=lambda records: torch.ones((len(records), 2)),
    ))
    monkeypatch.setattr(reference_stealth, "build_lpips_model", lambda *args: lambda a, b: (a - b).abs().mean())
    monkeypatch.setattr(writer_quality, "QualityModels", lambda *args: SimpleNamespace(
        writer_distribution_metrics=lambda *_: dict(writer_hwd=1.0, writer_fid_crop64=2.0, fid_status="ok"),
    ))
    for name in ("supervised_cnn", "deepwriter"):
        cli("mimicry", "--evaluator", name, "--gallery_root", gallery, "--clean_gen_dir", generated["clean"],
            "--protected_gen_dir", generated["inkshield"], "--strict", "--device", "cpu",
            "--output_dir", evaluation / "mimicry" / name)
    cli("stealth", "--clean_root", gallery, "--protected_root", protected, "--manifest", manifest,
        "--strict", "--lpips", "--method_name", "inkshield", "--device", "cpu",
        "--output_dir", evaluation / "stealth/inkshield")
    for method, root in generated.items():
        cli("content", "--gen_dir", root, "--ocr_backend", "filename_echo", "--method_name", method,
            "--strict", "--device", "cpu", "--output_dir", evaluation / "content" / method)
        cli("quality", "--gen_dir", root, "--real_dir", gallery, "--method_name", method,
            "--strict", "--device", "cpu", "--output_dir", evaluation / "quality" / method)
    table1.check_evaluation_coverage(evaluation, refs, words)
    rows = list(table1.table_rows(evaluation))
    assert [row["method"] for row in rows] == ["Clean", "InkShield"]
    assert all(row["fid"] == "2.00" and row["resnet_top1_pct"] == "100.00" for row in rows)


def test_alexnet_lpips_pads_white_on_both_sides_only():
    clean = torch.zeros((1, 1, 64, 24))
    adv = clean.clone()
    adv[:, :, :, 0] = 0.5

    class InspectAlexNet:
        pnet_type = "alex"

        def __call__(self, clean_input, adv_input):
            assert clean_input.shape == adv_input.shape == (1, 3, 64, 32)
            for value in (clean_input, adv_input):
                assert (value[:, :, :, :4] == 1).all()
                assert (value[:, :, :, -4:] == 1).all()
            assert torch.equal(clean_input[:, :, :, 4:28], clean.repeat(1, 3, 1, 1) * 2 - 1)
            return torch.mean((clean_input - adv_input).square())

    assert reference_metrics.lpips_loss(clean, adv, InspectAlexNet()).item() > 0
    assert reference_metrics.lpips_input(clean, min_size=32).shape == (1, 3, 64, 32)


def test_background_energy_uses_squared_delta_in_both_paths():
    clean = torch.zeros((1, 1, 1, 2))
    adv = torch.tensor([[[[0.1, 0.2]]]])
    masks = masks_for(torch.tensor([[[[1.0, 0.0]]]]))
    attack = reference_metrics.perturbation_stats(clean, adv, masks)
    evaluation = reference_stealth.perturbation_row(clean, adv, masks, None)
    assert attack["background_energy_ratio"] == evaluation["bg_energy_ratio"] == pytest.approx(0.2)
    assert reference_metrics.masked_energy_ratio(clean, masks.background) == 0.0


@pytest.mark.parametrize("count_a,count_b", [(1, 1), (1, 2), (2, 1), (0, 2)])
def test_fid_rejects_invalid_sample_counts(count_a, count_b):
    with pytest.raises(fid_kid.InsufficientFIDFeatures, match="at least two valid"):
        fid_kid.fid(np.zeros((count_a, 3)), np.zeros((count_b, 3)))


def test_bfid_narrow_padding_is_white_and_keeps_left_alignment():
    narrow = Image.new("RGB", (24, 64), "black")
    square = np.asarray(hwd_bfid.crop_start_square(narrow))
    assert square.shape == (64, 64, 3)
    assert (square[:, :24] == 0).all() and (square[:, 24:] == 255).all()
    wide = Image.new("RGB", (70, 64), "black")
    assert np.asarray(hwd_bfid.crop_start_square(wide)).max() == 0


def test_bfid_failure_does_not_drop_hwd_or_fid(monkeypatch):
    models = writer_quality.QualityModels.__new__(writer_quality.QualityModels)
    models.args = SimpleNamespace(batch_size=32, height=64, fid_dims=3, kid_subsets=1, kid_subset_size=2,
                                  kid_seed=1001, strict=True)
    models.device = torch.device("cpu")
    models.hwd_model = models.fid_model = models.bfid_model = object()
    monkeypatch.setattr(hwd_bfid, "local_hwd", lambda *args: 1.25)
    monkeypatch.setattr(fid_kid, "activations", lambda paths, *args: np.zeros((len(paths), 3)))
    monkeypatch.setattr(hwd_bfid, "bfid_activations", lambda paths, *args: np.zeros((1, 3)))
    values = models.writer_distribution_metrics(["a", "b"], ["c", "d"])
    assert values["writer_hwd"] == 1.25 and values["writer_fid_crop64"] == 0
    assert values["bfid_status"].startswith("N/A") and "writer_bfid" not in values
    values = models.writer_distribution_metrics(["a"], ["c", "d"])
    assert values["writer_hwd"] == 1.25 and values["fid_status"].startswith("N/A")


def test_checkpoint_loads_tensor_and_has_no_unsafe_fallback(tmp_path, monkeypatch):
    path = tmp_path / "weights.pt"
    torch.save({"value": torch.tensor([3])}, path)
    assert load_checkpoint(path)["value"].tolist() == [3]
    calls = []

    def unsupported(*args, **kwargs):
        calls.append(kwargs)
        raise TypeError("unsupported")

    monkeypatch.setattr(torch, "load", unsupported)
    with pytest.raises(ValueError, match="weights-only"):
        load_checkpoint(path)
    assert calls == [{"map_location": "cpu", "weights_only": True}]
