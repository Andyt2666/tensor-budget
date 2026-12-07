import json
from pathlib import Path

from tensor_budget.cli import main


def test_cli_models_and_gpus(capsys):
    assert main(["models"]) == 0
    out = capsys.readouterr().out
    assert "llama-3-8b" in out
    assert "deepseek-v3-671b" in out

    assert main(["gpus", "--json"]) == 0
    gpus_json = json.loads(capsys.readouterr().out)
    assert "h100-sxm-80g" in gpus_json


def test_cli_train_html_and_oom_exit_code(tmp_path: Path, capsys):
    html_out = tmp_path / "train.html"
    rc = main([
        "train",
        "--model", "llama-3-8b",
        "--gpu", "h100-sxm-80g",
        "--dp", "4",
        "--zero", "2",
        "--ckpt", "selective",
        "--html", str(html_out),
    ])
    assert rc == 0
    assert html_out.is_file()
    assert "<svg" in html_out.read_text(encoding="utf-8")

    # OOM should return exit code 2
    rc_oom = main([
        "train",
        "--model", "llama-3-70b",
        "--gpu", "rtx-4090-24g",
    ])
    assert rc_oom == 2


def test_cli_infer_plan_and_sweep(capsys):
    assert main(["infer", "--model", "llama-3-8b", "--gpu", "rtx-4090-24g", "--json"]) == 0
    infer_data = json.loads(capsys.readouterr().out)
    assert infer_data["estimate"]["fits_in_vram"] is True

    assert main(["plan", "--mode", "infer", "--model", "llama-3-70b", "--gpu", "h100-sxm-80g", "--max-gpus", "4"]) == 0
    plan_out = capsys.readouterr().out
    assert "Auto-Planner" in plan_out

    assert main(["sweep", "--model", "llama-3-8b", "--gpu", "rtx-4090-24g"]) == 0
    sweep_out = capsys.readouterr().out
    assert "Context Scaling Sweep" in sweep_out


def test_cli_error_returns_1():
    assert main(["train", "--model", "does-not-exist"]) == 1
