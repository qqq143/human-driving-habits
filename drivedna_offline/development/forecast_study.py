"""A fixed six-candidate forecast study on existing train/validation roles only."""
import argparse
import html
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd

from drivedna_offline.prediction.common import ROOT, file_digest, load_sealed, read_json, require_inside, seal, utc_now, versions, write_json
from drivedna_offline.prediction.models import RidgeModel, predictions
from drivedna_offline.round8.metrics import grouped_metrics, cases_for
from drivedna_offline.development.round8_followup import development_batch, stop_predict
from .forecast_model import ResidualForecaster, train_candidates


def select(metrics, candidates, config):
    overall = metrics.loc[(metrics.scope == "driver_equal") & (metrics.stratum == "all") & (metrics.horizon == "sequence")]
    baseline = overall.loc[~overall.method.isin(candidates)].sort_values(["rmse_mps", "method"]).iloc[0]
    reference = baseline.method
    trials = []
    for name in candidates:
        score = overall.loc[overall.method == name].iloc[0]
        checks = {"sequence_gain": score.rmse_mps <= baseline.rmse_mps*(1-config["minimum_relative_rmse_gain"])}
        for check, mask, metric, tolerance in [
            ("each_user", (metrics.scope == "driver") & (metrics.stratum == "all") & (metrics.horizon == "sequence"), "rmse_mps", config["maximum_user_rmse_regression"]),
            ("each_horizon", (metrics.scope == "driver_equal") & (metrics.stratum == "all") & (metrics.horizon != "sequence"), "mae_mps", config["maximum_horizon_mae_regression"]),
            ("each_stratum", (metrics.scope == "driver_equal") & (metrics.stratum != "all") & (metrics.horizon == "sequence") & (metrics.sample_windows >= config["minimum_stratum_validation_windows"]), "rmse_mps", config["maximum_stratum_rmse_regression"]),
        ]:
            base = metrics.loc[mask & (metrics.method == reference)].set_index(["scope", "group", "stratum", "horizon"])
            new = metrics.loc[mask & (metrics.method == name)].set_index(["scope", "group", "stratum", "horizon"])
            if not base.index.equals(new.index) or not np.array_equal(base.sample_windows, new.sample_windows):
                raise ValueError("Forecast comparisons require identical samples")
            checks[check] = bool((new[metric] <= base[metric]+tolerance*np.maximum(base[metric], .01)).all())
        trials.append({"model": name, "rmse_mps": float(score.rmse_mps), "relative_gain": float(1-score.rmse_mps/baseline.rmse_mps),
            "checks": {k: bool(v) for k, v in checks.items()}, "eligible": bool(all(checks.values()))})
    good = sorted([t for t in trials if t["eligible"]], key=lambda x: (x["rmse_mps"], x["model"]))
    return {"reference": reference, "reference_rmse_mps": float(baseline.rmse_mps), "trials": trials,
        "selected": good[0]["model"] if good else None, "development_status": "passed" if good else "not_passed",
        "independent_test": "not_executed", "carla_shadow": "not_executed", "enabled_for_control": False}


def run(config_path=ROOT/"configs/forecast_development.json"):
    config = read_json(config_path)
    if config["protocol"] != "causal-regime-residual-v1" or config["allowed_roles"] != ["train", "validation"] or config["enabled_for_control"]:
        raise ValueError("Only offline train/validation development is supported")
    if config["architectures"] != ["residual", "regime_residual"] or len(config["alphas"]) > 3 or len(set(config["alphas"])) != len(config["alphas"]):
        raise ValueError("Candidate budget exceeded")
    run_id = utc_now().replace(":", "").replace("-", "").replace("+0000", "Z")+"_"+uuid4().hex[:8]
    model_folder, folder = ROOT/"models/forecast_development"/run_id, ROOT/"reports/forecast_development"/run_id
    model_folder.mkdir(parents=True, exist_ok=False)
    folder.mkdir(parents=True, exist_ok=False)
    write_json(model_folder/"config.json", seal(config))
    source = require_inside(ROOT/config["source_run"])
    frozen = load_sealed(source/"shared_frozen.json")
    preparation = load_sealed(source/"preparation.json")
    for name, checksum in preparation["input_hashes"].items():
        if file_digest(source/name) != checksum:
            raise ValueError("Frozen training inputs changed")
    for name in ("shared_model.npz",):
        if file_digest(source/name) != frozen["artifacts"][name]:
            raise ValueError("Frozen forecast input changed")
    split_path = require_inside(Path(preparation["processed_folder"])/"splits.json")
    if file_digest(split_path) != preparation["processed_hashes"]["splits.json"]:
        raise ValueError("Original frozen roles changed")
    splits = load_sealed(split_path)
    write_json(model_folder/"frozen_splits.json", splits)
    task = read_json(source/"task.json")
    sources = {str(p.relative_to(ROOT)): file_digest(p) for p in (Path(__file__), Path(__file__).with_name("forecast_model.py"),
        ROOT/"drivedna_offline/round8/learning.py", ROOT/"drivedna_offline/prediction/models.py", ROOT/"drivedna_offline/round8/metrics.py")}
    manifest = {"run_id": run_id, "status": "running", "before_labels_utc": utc_now(), "config_hash": file_digest(model_folder/"config.json"),
        "source_model": str(source), "source_freeze_hash": file_digest(source/"shared_frozen.json"), "code": sources,
        "dependencies": versions(), "source_kind": "real_driving", "test_content_reads": 0}
    write_json(folder/"manifest.json", manifest)
    try:
        batches = {role: development_batch(source, role) for role in config["allowed_roles"]}
        train, valid = batches["train"], batches["validation"]
        for role, batch in batches.items():
            if not set(batch.metadata.trip_key) <= {r["trip_key"] for r in splits["assignments"] if r["role"] == role}:
                raise ValueError("Samples violate original frozen roles")
        if set(train.metadata.trip_key) & set(valid.metadata.trip_key) or set(train.metadata.sample_id) & set(valid.metadata.sample_id):
            raise ValueError("Overlapping development partitions")
        base = RidgeModel.load(source/"shared_model.npz")
        forecasts = predictions(valid.X, base, task)
        forecasts["previous_stop_gate"] = stop_predict(valid.X, forecasts["ridge"], config["previous_stop_threshold_mps"], task)[0]
        candidates = train_candidates(train, task, config)
        validation_reload = []
        for name, model in candidates.items():
            forecasts[name] = model.predict(valid.X)
            model.save(model_folder/name)
            restored = ResidualForecaster.load(model_folder/name)
            difference = float(np.max(np.abs(restored.predict(valid.X)-forecasts[name])))
            if difference > 1e-10:
                raise RuntimeError("Reload prediction mismatch")
            validation_reload.append({"model": name, "max_reload_difference_mps": difference})
        metrics = pd.DataFrame(grouped_metrics(valid, forecasts, task, "forecast_development"))
        selection = select(metrics, candidates, config)
        metrics.to_csv(folder/"metrics.csv", index=False, encoding="utf-8")
        np.savez_compressed(model_folder/"validation_predictions.npz", sample_id=valid.metadata.sample_id.to_numpy(str), y=valid.y, **forecasts)
        for role, batch in batches.items():
            batch.metadata.to_parquet(model_folder/(role+"_sample_index.parquet"), index=False)
        write_json(model_folder/"task.json", task)
        write_json(model_folder/"selection.json", seal(selection))
        best = min(selection["trials"], key=lambda x: (x["rmse_mps"], x["model"]))["model"]
        shown = {n: v for n, v in forecasts.items() if n not in candidates or n == best}
        cases = cases_for(valid, shown, task, "forecast_development")
        write_json(folder/"cases.json", cases)
        evaluation = {"run_id": run_id, "training_status": "completed", "selection": selection, "reload": validation_reload,
            "train_windows": len(train.X), "validation_windows": len(valid.X), "train_trips": int(train.metadata.trip_key.nunique()),
            "validation_trips": int(valid.metadata.trip_key.nunique()), "validation_users": int(valid.metadata[["dataset_id", "driver_id"]].drop_duplicates().shape[0]),
            "source_kind": "real_driving", "test_content_reads": 0, "new_carla_runs": 0, "old_policy_modified": False}
        write_json(folder/"evaluation.json", evaluation)
        render(folder, evaluation, metrics, cases)
        manifest.update(status="completed", model_directory=str(model_folder),
            artifacts={str(p.relative_to(model_folder)): file_digest(p) for p in model_folder.rglob("*") if p.is_file()})
    except Exception as exc:
        manifest.update(status="failed", error=repr(exc))
        raise
    finally:
        manifest["finished_at_utc"] = utc_now()
        write_json(folder/"manifest.json", manifest)
        print(folder, flush=True)
    print(json.dumps(evaluation, ensure_ascii=False), flush=True)
    return folder


def render(folder, evaluation, metrics, cases):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    selection = evaluation["selection"]
    lines = ["# 速度预测增强：开发验证", "", "训练完成；开发门槛：**"+selection["development_status"]+"**。",
        "候选："+str(selection["selected"])+"。保留旧模型与历史结果；没有读取旧测试标签，没有进入控制。",
        "输入仍为过去及当前 5 秒信号，输出未来 3 秒 m/s。新增固定多时间尺度、加减速非对称特征，学习相对当前车速的残差，并比较输入情境分组专家。",
        "仅训练集拟合、驾驶员等权；两架构各三种 alpha，原验证集选型。样本、后处理与各组指标一致。",
        "原验证数据已多次使用，开发提升不等于独立确认，更不等于 CARLA 或用户风格收益。", "",
        "各用户／行程／停车／匀速／加速／减速／1/2/3 秒指标见 metrics.csv；全部预测与预处理器保存在模型目录。",
        "以下包含各验证行程固定首／中／尾样本及每个展示方法最差两例。"]
    (folder/"report.md").write_text("\n".join(lines), encoding="utf-8")
    summary = metrics.loc[(metrics.scope == "driver_equal") & (metrics.horizon == "sequence"),
        ["stratum", "method", "sample_windows", "independent_trips", "mae_mps", "rmse_mps"]]
    sections = []
    for i, case in enumerate(cases):
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.plot(np.arange(-50, 1)/10, case["history_speed_mps"], color="gray", label="observed history")
        t = np.arange(1, 31)/10
        ax.plot(t, case["true_future_speed_mps"], color="black", label="actual future")
        for name, pred in case["predictions_mps"].items():
            ax.plot(t, pred, label=name, alpha=.75)
        ax.set(xlabel="seconds from prediction", ylabel="m/s")
        ax.legend(fontsize=6, ncol=2)
        fig.tight_layout()
        name = "case_"+str(i).zfill(3)+".svg"
        fig.savefig(folder/name)
        plt.close(fig)
        sections.append("<p>"+html.escape(str(case["sample"]))+"<br>"+html.escape(", ".join(case["selection_reasons"]))+"</p><img src='"+name+"' alt='forecast case'>")
    document = '<!doctype html><html lang="zh"><meta charset="utf-8"><title>速度预测增强开发报告</title><style>body{font:15px sans-serif;margin:30px}td,th{padding:5px}pre{white-space:pre-wrap}img{max-width:100%}</style>'
    document += '<h1>速度预测增强：开发验证</h1><pre>'+html.escape("\n".join(lines))+'</pre>'+summary.to_html(index=False, escape=True)+''.join(sections)+'</html>'
    (folder/"report.html").write_text(document, encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=ROOT/"configs/forecast_development.json")
    run(p.parse_args().config)
