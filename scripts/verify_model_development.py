"""Read-only verification of real development artifacts; no fitting or CARLA tick."""
import argparse
import html
import json
import os
from pathlib import Path
import sqlite3
from uuid import uuid4

import numpy as np
import pandas as pd

from drivedna_offline.development.habit import evaluate
from drivedna_offline.development.habit_study import load_inputs
from drivedna_offline.development.forecast_model import ResidualForecaster
from drivedna_offline.development.round8_followup import development_batch
from drivedna_offline.prediction.common import ROOT, file_digest, load_sealed, read_json, write_json
from drivedna_offline.round8.common import verify_files
from drivedna_offline.round8.metrics import grouped_metrics
from drivedna_offline.development.forecast_study import select


def verify(habit, forecast, control):
    destination = ROOT/"outputs/verification/model-development"/uuid4().hex[:12]
    destination.mkdir(parents=True, exist_ok=False)
    habit, forecast, control = [Path(p).resolve() for p in (habit, forecast, control)]
    hm, fm, cm = [read_json(p/n) for p, n in ((habit, "manifest.json"), (forecast, "manifest.json"), (control, "control_manifest.json"))]
    for manifest, key in ((hm, "sources"), (fm, "code")):
        verify_files(ROOT, manifest[key])
    if file_digest(ROOT/"drivedna_offline/development/control_study.py") != cm["source_hash"]:
        raise ValueError("Control experiment code changed")
    verify_files(ROOT, cm["context_sources"])
    verify_files(control, cm["artifacts"])
    hp, fp = Path(hm["model_directory"]), Path(fm["model_directory"])
    verify_files(hp, hm["model_artifacts"])
    verify_files(habit, hm["report_artifacts"])
    verify_files(fp, fm["artifacts"])
    config = load_sealed(hp/"config.json")
    events, _, _ = load_inputs(config)
    validation = [e for e in events if e["role"] == "validation"]
    hresult = read_json(habit/"evaluation.json")
    for path in sorted(hp.glob("*.json")):
        if path.name in ("config.json", "sources.json", "frozen_splits.json", "selection.json"):
            continue
        model = load_sealed(path)
        actual = evaluate(model, validation)
        if actual != hresult["results"][path.stem]:
            raise ValueError("Habit model replay differs")
    source = Path(fm["source_model"])
    batch = development_batch(source, "validation")
    fresult = read_json(forecast/"evaluation.json")
    comparisons = []
    with np.load(fp/"validation_predictions.npz", allow_pickle=False) as archived:
        if not np.array_equal(archived["sample_id"], batch.metadata.sample_id.to_numpy(str)) or not np.array_equal(archived["y"], batch.y):
            raise ValueError("Forecast sample/label archive changed")
        for name in (r["model"] for r in fresult["selection"]["trials"]):
            model = ResidualForecaster.load(fp/name)
            difference = float(np.max(np.abs(model.predict(batch.X)-archived[name])))
            if difference > 1e-10:
                raise ValueError("Forecast replay differs")
            comparisons.append({"model": name, "max_abs_difference_mps": difference})
        forecasts = {name: archived[name].copy() for name in archived.files if name not in ("sample_id", "y")}
    recalculated = pd.DataFrame(grouped_metrics(batch, forecasts, read_json(fp/"task.json"), "forecast_development"))
    pd.testing.assert_frame_equal(recalculated, pd.read_csv(forecast/"metrics.csv"), check_dtype=False, check_exact=False, atol=1e-12, rtol=1e-12)
    names = [r["model"] for r in fresult["selection"]["trials"]]
    if select(recalculated, names, load_sealed(fp/"config.json")) != fresult["selection"]:
        raise ValueError("Forecast selection differs from saved predictions")
    # The historical inventory is only byte-hashed here; no old test labels are parsed.
    original = read_json(ROOT/"outputs/verification/cleanup/before.json")
    for key in ("frozen_code", "artifacts"):
        verify_files(ROOT, original[key])
    with sqlite3.connect((ROOT/"data/runtime/profiles.sqlite3").as_uri()+"?mode=ro", uri=True) as connection:
        database = {name: [list(row) for row in connection.execute('SELECT * FROM "'+name+'"')] for name in original["database"]}
    if database != original["database"]:
        raise ValueError("Daily SQLite records changed")
    result = {"status": "passed", "habit_models_replayed": 4, "forecast_models_replayed": comparisons,
        "frozen_code_unchanged": len(original["frozen_code"]), "historical_files_unchanged": len(original["artifacts"]),
        "sqlite_rows_unchanged": True, "test_labels_parsed": 0, "new_fit_calls": 0, "new_simulation_calls": 0,
        "forecast_metric_rows_recalculated": len(recalculated),
        "habit": str(habit), "forecast": str(forecast), "control": str(control)}
    write_json(destination/"verification.json", result)
    overview = ROOT/"reports/model_development"/destination.name
    overview.mkdir(parents=True, exist_ok=False)
    cr = read_json(control/"control_evaluation.json")
    def link(path, title):
        return '<a href="'+html.escape(os.path.relpath(path, overview).replace("\\", "/"))+'">'+html.escape(title)+'</a>'
    table = pd.DataFrame([{k: r.get(k) for k in ("case_id", "mode", "status", "jerk_p95_mps3", "jerk_peak_mps3")}
                          for r in cr["runs"]]).to_html(index=False, escape=True)
    metrics = pd.read_csv(forecast/"metrics.csv")
    methods = ["constant_speed", "ridge", fresult["selection"]["selected"]]
    scores = metrics.loc[(metrics.scope.isin(["driver_equal", "driver", "trip"])) & (metrics.stratum == "all") &
        (metrics.horizon == "sequence") & metrics.method.isin(methods), ["scope", "group", "method", "sample_windows", "mae_mps", "rmse_mps"]]
    page = '<!doctype html><html lang="zh"><meta charset="utf-8"><title>模型增强实际结果</title><style>body{font:16px sans-serif;margin:30px;line-height:1.5}td,th{padding:6px}table{border-collapse:collapse}pre{white-space:pre-wrap}</style>'
    page += '<h1>模型增强：实际结果</h1><p>习惯收缩候选未通过；控制候选 6 次真实行驶、3 对可比，舒适门槛未通过；速度预测候选通过开发门槛。全部未启用。</p>'
    page += '<p>验证集已经曝光，独立测试未执行，新预测模型 CARLA 影子未执行。整体提升伴随部分用户／行程退化，不能宣称普遍提升。</p>'
    page += '<p>'+link(habit/'report.html', '习惯模型与支持行程')+' · '+link(forecast/'report.html', '预测指标、固定及最差案例')+' · '+link(control/'report.html', '控制轨迹曲线（仅原始任务状态）')+'</p>'
    page += '<h2>控制完整判定</h2><p>原 runner 的路线完成不代表舒适门槛通过。候选三场景全部拒绝，确认阶段和个人参数校准未执行。</p>'+table
    page += '<h2>预测误差及退化组</h2>'+scores.to_html(index=False, escape=True)
    page += '<h2>当前优先问题</h2><p>低速车辆响应与停车控制仍需标定；drive_210 的速度约 80% 相邻值不变，差分加速度 p99 约 13.88 m/s²，需核查信号实际更新与单位语义。不能为提高分数删除尖峰或把未知道路字段当作已知。</p>'
    page += '<p>习惯评价只有 3/4 个验证行程产生合格常规事件；drive_210 没有这类事件。预测评价仍保留全部 4 个验证行程。数据覆盖和评价口径分别报告。</p>'
    page += '<pre>'+html.escape(json.dumps(result, ensure_ascii=False, indent=2))+'</pre></html>'
    (overview/"index.html").write_text(page, encoding="utf-8")
    write_json(overview/"summary.json", {"verification": result, "habit_selection": hresult["selection"],
        "forecast_selection": fresult["selection"], "control_status": cr["status"], "actual_control_runs": cr["actual_runs"]})
    print(destination, flush=True)
    print(overview/"index.html", flush=True)
    return destination


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--habit", type=Path, default=ROOT/"reports/habit_development/20261113T120457.109470Z_b9e2888f")
    p.add_argument("--forecast", type=Path, default=ROOT/"reports/forecast_development/20261113T120242.056338Z_e50d7dbb")
    p.add_argument("--control", type=Path, default=ROOT/"reports/control_development/20261113T115734.437254Z_0f6b4a6f43")
    a = p.parse_args()
    verify(a.habit, a.forecast, a.control)
