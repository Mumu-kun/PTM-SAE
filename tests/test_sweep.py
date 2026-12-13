"""Sweep launcher: grid expansion, concurrency cap, failure isolation, resume, timeouts, benchmark.

The trainer is replaced by tiny real subprocesses (a short Python script per run), so scheduling,
log parsing and process handling are exercised for real while staying offline and fast."""

import json
import sys
import time
from pathlib import Path

import pytest
import yaml

from ptm_sae.training import sweep

# A fake "training run": logs like the real trainer, records when it ran, leaves a best/ checkpoint.
FAKE_TRAIN = """
import json, os, sys, time
from pathlib import Path
args = sys.argv[1:]
ckpt = Path(next(a for a in args if a.startswith("checkpoint_dir=")).split("=", 1)[1].strip('"'))
name = ckpt.name
trace = ckpt.parent / f"trace-{name}.jsonl"  # one file per run: concurrent appends to a shared file lose lines
with open(trace, "a") as f:
    f.write(json.dumps({"name": name, "event": "start", "t": time.time(), "gpu": os.environ.get("CUDA_VISIBLE_DEVICES")}) + "\\n")
ckpt.mkdir(parents=True, exist_ok=True)
metrics = ckpt / "metrics.jsonl"  # what the real trainer writes next to its checkpoints
with open(metrics, "a") as f:
    f.write(json.dumps({"step": 50, "train/tokens_per_sec": 1234.0}) + "\\n")
print("1234 tok/s  ETA 1s", flush=True)
time.sleep(float(os.environ.get("FAKE_SECONDS", "0.4")))
with open(metrics, "a") as f:
    f.write(json.dumps({"step": 500, "val/mse": 0.5, "val/explained_variance": 0.615, "val/never_fired_fraction": 0.025}) + "\\n")
    f.write('{"step": 501, "val/mse"')  # a row cut off mid-write must be ignored, not crash the table
if "fail" in name:
    sys.exit(3)
(ckpt / "best").mkdir(parents=True, exist_ok=True)
(ckpt / "latest").mkdir(parents=True, exist_ok=True)
with open(trace, "a") as f:
    f.write(json.dumps({"name": name, "event": "end", "t": time.time()}) + "\\n")
"""


@pytest.fixture
def fake_trainer(monkeypatch, tmp_path):
    script = tmp_path / "fake_train.py"
    script.write_text(FAKE_TRAIN)
    real = sweep.run_command

    def command(spec, run, sweep_dir, data_root):
        # keep the real command's --set list (checkpoint_dir first among them), swap the program
        args = real(spec, run, sweep_dir, data_root)
        first_set = args.index("--set")
        return [sys.executable, str(script), *args[first_set:]]

    monkeypatch.setattr(sweep, "run_command", command)
    return script


def _events(sweep_dir: Path) -> list[dict]:
    return [json.loads(line) for f in sorted(sweep_dir.glob("trace-*.jsonl")) for line in f.read_text().splitlines()]


def _spec(**extra):
    return {"base_config": "configs/x.yaml", "group": "g", **extra}


def test_expand_runs_combines_runs_grid_and_seeds():
    spec = _spec(
        runs=[{"name": "batchtopk", "set": {"sae_type": "batchtopk"}}],
        grid={"k": [16, 32], "learning_rate": [0.001]},
        seeds=[0, 1],
    )

    runs = sweep.expand_runs(spec)

    assert [r.name for r in runs] == [
        "batchtopk_s0",
        "batchtopk_s1",
        "k16_learning_rate0.001_s0",
        "k16_learning_rate0.001_s1",
        "k32_learning_rate0.001_s0",
        "k32_learning_rate0.001_s1",
    ]
    assert runs[2].overrides == {"k": 16, "learning_rate": 0.001, "seed": 0}


def test_expand_runs_rejects_empty_and_duplicate_specs():
    with pytest.raises(ValueError, match="no runs"):
        sweep.expand_runs(_spec())
    with pytest.raises(ValueError, match="Duplicate"):
        sweep.expand_runs(_spec(runs=[{"name": "a"}, {"name": "a"}]))


def test_run_names_are_made_filesystem_safe():
    runs = sweep.expand_runs(_spec(grid={"wandb.project": ["my proj/1"]}))

    assert runs[0].name == "project" + "my-proj-1"


def test_run_command_gives_each_run_its_own_checkpoint_dir_and_wandb_identity(tmp_path):
    spec = _spec(tags=["ablation"])
    run = sweep.SweepRun("k16", {"k": 16, "wandb.enabled": False})

    cmd = sweep.run_command(spec, run, tmp_path / "sweeps" / "g", tmp_path)

    sets = dict(item.split("=", 1) for item in cmd[cmd.index("--set") :] if "=" in item)
    assert json.loads(sets["k"]) == 16 and json.loads(sets["wandb.enabled"]) is False
    assert json.loads(sets["checkpoint_dir"]) == str(tmp_path / "sweeps" / "g" / "k16")
    assert json.loads(sets["wandb.run_name"]) == "g_k16" and json.loads(sets["wandb.group"]) == "g"
    assert json.loads(sets["wandb.tags"]) == ["ablation", "sweep", "g"]
    assert "--resume-from" not in cmd

    (tmp_path / "sweeps" / "g" / "k16" / "latest").mkdir(parents=True)
    assert "--resume-from" in sweep.run_command(spec, run, tmp_path / "sweeps" / "g", tmp_path)


def test_launch_runs_everything_and_respects_the_concurrency_cap(fake_trainer, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_SECONDS", "0.6")
    spec = _spec(grid={"k": [1, 2, 3, 4]})

    state = sweep.launch(spec, tmp_path, max_parallel=2, poll_s=0.05)

    assert {n: i["status"] for n, i in state.runs.items()} == {f"k{k}": "ok" for k in (1, 2, 3, 4)}
    # Concurrency from the launcher's own start/finish records (independent of interpreter start-up time)
    spans = [(i["started"], i["finished"]) for i in state.runs.values()]
    peak = max(sum(start <= t < end for start, end in spans) for t, _ in spans)
    assert peak == 2  # two ran at once, never three


def test_a_failing_run_is_recorded_and_does_not_stop_the_others(fake_trainer, tmp_path, capsys):
    spec = _spec(runs=[{"name": "good1"}, {"name": "fail_me"}, {"name": "good2"}])

    state = sweep.launch(spec, tmp_path, max_parallel=3, poll_s=0.05)

    assert {n: i["status"] for n, i in state.runs.items()} == {"good1": "ok", "fail_me": "failed", "good2": "ok"}
    assert state.runs["fail_me"]["returncode"] == 3
    table = capsys.readouterr().out
    assert "fail_me" in table and "0.5000" in table and "61.5" in table  # latest metrics read from metrics.jsonl


def test_relaunch_skips_finished_runs_and_retries_failed_ones(fake_trainer, tmp_path):
    spec = _spec(runs=[{"name": "good"}, {"name": "fail_me"}])
    sweep.launch(spec, tmp_path, max_parallel=2, poll_s=0.05)
    sweep_dir = tmp_path / "sweeps" / "g"
    starts_before = sum(e["event"] == "start" for e in _events(sweep_dir))

    state = sweep.launch(spec, tmp_path, max_parallel=2, poll_s=0.05)

    assert sum(e["event"] == "start" for e in _events(sweep_dir)) == starts_before + 1  # only the failed run restarted
    assert state.runs["good"]["status"] == "ok" and state.runs["fail_me"]["status"] == "failed"


def test_runs_are_spread_over_the_given_gpus(fake_trainer, tmp_path):
    spec = _spec(runs=[{"name": "a"}, {"name": "b"}, {"name": "c"}, {"name": "d"}])

    sweep.launch(spec, tmp_path, max_parallel=4, devices=[0, 1], poll_s=0.05)

    gpus = sorted(e["gpu"] for e in _events(tmp_path / "sweeps" / "g") if e["event"] == "start")
    assert gpus == ["0", "0", "1", "1"]


def test_timeout_terminates_running_runs_and_marks_the_rest_not_started(fake_trainer, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_SECONDS", "30")
    spec = _spec(runs=[{"name": "slow1"}, {"name": "slow2"}, {"name": "never"}])
    started = time.time()

    state = sweep.launch(spec, tmp_path, max_parallel=2, timeout_s=1.5, poll_s=0.1)

    assert time.time() - started < 15
    assert {n: i["status"] for n, i in state.runs.items()} == {
        "slow1": "timeout",
        "slow2": "timeout",
        "never": "not started",
    }


def test_dry_run_prints_commands_without_running_them(fake_trainer, tmp_path, capsys):
    sweep.launch(_spec(grid={"k": [1, 2]}), tmp_path, dry_run=True)

    assert capsys.readouterr().out.count("--set") >= 2
    assert _events(tmp_path / "sweeps" / "g") == []


def test_launch_overrides_apply_on_top_of_every_run(fake_trainer, tmp_path, capsys):
    """A missing W&B key must switch logging off for every run, even one the spec sets itself."""
    spec = _spec(runs=[{"name": "a", "set": {"wandb.enabled": True}}, {"name": "b"}])

    sweep.launch(spec, tmp_path, dry_run=True, overrides={"wandb.enabled": False})

    commands = [line for line in capsys.readouterr().out.splitlines() if "--set" in line]
    assert len(commands) == 2
    assert all('wandb.enabled=false' in line and 'wandb.enabled=true' not in line for line in commands)


def test_benchmark_reports_aggregate_throughput_per_concurrency_level(fake_trainer, tmp_path, capsys):
    results = sweep.benchmark_concurrency(
        "configs/x.yaml", levels=[1, 2], steps=10, overrides={}, data_root=tmp_path
    )

    assert [r["concurrent"] for r in results] == [1, 2]
    assert [r["ok_runs"] for r in results] == [1, 2]
    assert results[1]["aggregate_tok_s"] == pytest.approx(2 * 1234)
    assert "speedup" in capsys.readouterr().out


def test_example_spec_expands():
    spec = yaml.safe_load(Path("sweeps/example.yaml").read_text(encoding="utf-8"))

    runs = sweep.expand_runs(spec)

    assert len(runs) == (3 * 2 + 1) * 2  # (grid + the explicit run) x 2 seeds


def test_launcher_overrides_round_trip_through_the_real_training_config(tmp_path):
    from ptm_sae.training.config import SAETrainingConfig

    spec = _spec(base_config="configs/train_topk_baseline.yaml", tags=["ablation"])
    run = sweep.SweepRun("k16", {"k": 16, "learning_rate": 0.001, "wandb.enabled": False})
    cmd = sweep.run_command(spec, run, tmp_path / "sweeps" / "g", tmp_path)
    overrides = [cmd[i + 1] for i, flag in enumerate(cmd) if flag == "--set"]

    config = SAETrainingConfig.from_yaml(spec["base_config"]).with_overrides(overrides)

    assert (config.k, config.learning_rate, config.wandb.enabled) == (16, 0.001, False)
    assert config.checkpoint_dir == str(tmp_path / "sweeps" / "g" / "k16")  # backslashes survive
    assert (config.wandb.run_name, config.wandb.group) == ("g_k16", "g")
    assert config.wandb.tags == ["ablation", "sweep", "g"]


def test_lr_probe_spec_is_a_short_learning_rate_range_test_at_both_widths():
    """Stage 0 of the TopK sweep design (docs/research/topk-sweep-design.md): one k, short runs, no canaries,
    a learning-rate ladder per width."""
    spec = yaml.safe_load((Path(__file__).resolve().parents[1] / "sweeps" / "topk_lr_probe.yaml").read_text(encoding="utf-8"))

    runs = sweep.expand_runs(spec)

    assert spec["base_config"] == "configs/train_topk_baseline.yaml"
    assert {(r.overrides["d_hidden"], r.overrides["learning_rate"]) for r in runs} == {
        (4096, lr) for lr in (0.0001, 0.0002, 0.0004, 0.0008, 0.0016)
    } | {(10240, lr) for lr in (0.0001, 0.0002, 0.0004, 0.0008)}
    assert {r.overrides["k"] for r in runs} == {32}
    assert all(r.overrides["total_steps"] == 3000 and not r.overrides["enable_collapse_check"] for r in runs)


def test_pick_parallel_takes_the_smallest_level_within_five_percent_of_the_best():
    results = [
        {"concurrent": 1, "aggregate_tok_s": 60_000},
        {"concurrent": 2, "aggregate_tok_s": 110_000},
        {"concurrent": 4, "aggregate_tok_s": 118_000},  # within 5% of the best ...
        {"concurrent": 6, "aggregate_tok_s": 120_000},  # ... which is this one
    ]

    assert sweep.pick_parallel(results) == 4
    assert sweep.pick_parallel([{"concurrent": 2, "aggregate_tok_s": 0}]) == 1  # nothing measured: stay serial
    assert sweep.pick_parallel(results[:2]) == 2


def test_benchmark_cli_writes_results_and_the_chosen_concurrency(fake_trainer, tmp_path, monkeypatch):
    out = tmp_path / "bench.json"
    monkeypatch.setattr(
        "sys.argv",
        ["sweep", "--benchmark", "--config", "configs/x.yaml", "--levels", "1,2", "--steps", "10",
         "--data-root", str(tmp_path), "--benchmark-out", str(out)],
    )  # fmt: skip

    sweep.main()

    written = json.loads(out.read_text(encoding="utf-8"))
    assert [r["concurrent"] for r in written["results"]] == [1, 2]
    assert written["chosen"] == 2  # the fake trainer scales linearly with concurrency


SWEEPS = Path(__file__).resolve().parents[1] / "sweeps"


@pytest.mark.parametrize("spec_path", sorted(SWEEPS.glob("*.yaml")), ids=lambda p: p.name)
def test_every_shipped_sweep_spec_expands_and_applies_to_its_base_config(spec_path):
    """A typo in a spec (unknown key, wrong type, duplicate run name) must fail here, not on a Kaggle GPU."""
    from ptm_sae.training.config import SAETrainingConfig

    spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    base = SAETrainingConfig.from_yaml(SWEEPS.parent / spec["base_config"])

    runs = sweep.expand_runs(spec)

    assert runs
    for run in runs:
        base.with_overrides([f"{key}={value}" for key, value in run.overrides.items()])


def test_k_probe_spec_varies_only_k_at_width_4096():
    """Stage 0.5 (docs/research/topk-sweep-design.md): where does explained variance reach the gate? One width, one
    learning rate, k from 64 up to a quarter of the dictionary, short runs, canaries off, concurrency pinned."""
    spec = yaml.safe_load((SWEEPS / "topk_k_probe.yaml").read_text(encoding="utf-8"))

    runs = sweep.expand_runs(spec)

    assert [r.overrides["k"] for r in runs] == [64, 128, 256, 512, 1024]
    assert {r.overrides["d_hidden"] for r in runs} == {4096}
    assert {r.overrides["learning_rate"] for r in runs} == {0.0004}
    assert all(r.overrides["total_steps"] == 3000 and not r.overrides["enable_collapse_check"] for r in runs)
    assert spec["max_parallel"] == 4


def test_canary_read_spec_is_the_k_probe_with_canaries_on_and_two_extra_seeds_at_k128():
    """Stage 0.75 (sweeps/topk_canary_read.yaml): collapse versus k with the canaries on, and the seed noise floor at k = 128."""
    spec = yaml.safe_load((SWEEPS / "topk_canary_read.yaml").read_text(encoding="utf-8"))

    runs = {r.name: r.overrides for r in sweep.expand_runs(spec)}

    assert sorted(o["k"] for o in runs.values()) == [32, 64, 128, 128, 128, 256, 512]
    assert {o["seed"] for n, o in runs.items() if o["k"] == 128 and "seed" in o} == {1, 2}
    assert {o["d_hidden"] for o in runs.values()} == {4096} and {o["learning_rate"] for o in runs.values()} == {0.0004}
    assert all(o["enable_collapse_check"] and o["enable_residue_dominance_check"] for o in runs.values())
    assert all(o["collapse_check_interval_steps"] == 1000 and o["total_steps"] == 3000 and o["train_eval_tokens"] == 100000 for o in runs.values())


def test_seed_source_spec_crosses_init_and_data_order_and_repeats_the_base_as_a_control():
    """sweeps/seed_source_split.yaml: init_seed against seed at the canary settings (width 4,096, k = 128), plus an exact repeat of
    the base run, which is what makes its pairs separable by what differs."""
    spec = yaml.safe_load((SWEEPS / "seed_source_split.yaml").read_text(encoding="utf-8"))

    runs = {r.name: r.overrides for r in sweep.expand_runs(spec)}

    assert {name: (o["init_seed"], o["seed"]) for name, o in runs.items()} == {"i0_o0": (0, 0), "i0_o1": (0, 1), "i1_o0": (1, 0), "i1_o1": (1, 1), "i0_o0_repeat": (0, 0)}
    assert runs["i0_o0"] == runs["i0_o0_repeat"]
    varying = {"seed", "init_seed"}
    assert len({tuple(sorted((k, str(v)) for k, v in o.items() if k not in varying)) for o in runs.values()}) == 1
    assert runs["i0_o0"]["d_hidden"] == 4096 and runs["i0_o0"]["k"] == 128 and runs["i0_o0"]["total_steps"] == 24000  # the converged regime, not the 3,000-step canary


def test_width10240_spec_is_the_canary_read_at_the_larger_width_with_a_seed_pair_at_k256():
    """Stage 0.8 (sweeps/topk_width10240.yaml): the capacity-matched control, same recipe as the canary read at width 10,240."""
    spec = yaml.safe_load((SWEEPS / "topk_width10240.yaml").read_text(encoding="utf-8"))

    runs = {r.name: r.overrides for r in sweep.expand_runs(spec)}

    assert sorted(o["k"] for o in runs.values()) == [64, 256, 256, 512]
    assert {o["seed"] for o in runs.values() if "seed" in o} == {1}
    assert {o["d_hidden"] for o in runs.values()} == {10240} and {o["learning_rate"] for o in runs.values()} == {0.0004}
    assert all(o["enable_collapse_check"] and o["enable_residue_dominance_check"] for o in runs.values())
    assert all(o["collapse_check_interval_steps"] == 1000 and o["total_steps"] == 3000 and o["train_eval_tokens"] == 100000 for o in runs.values())
    assert spec["max_parallel"] == 4
