"""Readable per-vehicle confirmation from the sealed scoring outputs."""
import pandas as pd
from report_round13 import display,table


def render(out,freeze,vehicles):
    lines=["# 第十七轮逐配置独立动力学验收","",f"冻结 {freeze.name}。评分归档 {out.name}。单步和递推速度误差单位均为 m/s。"]
    for car,data in vehicles.items():
        lines.extend(["","## "+data["type"],"",f"状态 {data['status']}。冻结选择 {data['selected'] or '整车留出，仅评价 A 和 B'}。物理配置 SHA-256 为 `{data['physics_sha256']}`。"])
        def read(name):return pd.read_csv(out/car/(name+".csv"))
        def block(title,headers,rows):
            lines.extend(["","### "+title,""]+table(headers,rows))
        block("各模型全分母及事件结果",["模型","完成 / 计划","负速 / 越域","准时停车 / 其中完整 / 总数","准时起步 / 其中完整 / 总数","全松刹完整 / 合格","部分松刹完整 / 合格","保持完整 / 合格","运动释放完整 / 合格 / 误停"],
            [[label,f"{s['completed']} / {s['planned']}",f"{s['negative']} / {s['domain']}",
              *[f"{s[k]['ontime']} / {s[k]['ontime_complete']} / {s[k]['total']}" for k in ("stop","restart")],
              *[f"{s[k]['complete']} / {s[k]['eligible']}" for k in ("full_release","partial_release","hold")],
              f"{s['moving_release']['complete']} / {s['moving_release']['eligible']} / {s['moving_release']['false']}"] for label,s in data["summary"].items()])
        block("五态训练支持、确认覆盖和拟合有效性",["模型","状态","共享训练样本 / 趟","本车训练样本 / 趟","本车确认样本 / 趟","求解 / 满秩"],
            [[r.model,r.mode,f"{r.narx_train_samples} / {r.narx_train_runs}",f"{r.configuration_train_samples} / {r.configuration_train_runs}",f"{r.scoring_samples} / {r.scoring_runs}",f"{r.solver} / {r.rank}"] for r in read("coverage").itertuples()])
        block("逐趟逐状态单步",["行程","模型","状态","样本","RMSE","峰值","通过"],
            [[r.run,r.model,r.mode,r.samples,display(r.rmse,5),display(r.peak,5),r.passed] for r in read("states").itertuples()])
        block("全部计划窗及首错",["行程","模型","时域 s","计划","完成","支持率","负速","越域","RMSE","峰值","通过"],
            [[r.run,r.model,r.horizon,r.planned,r.completed,f"{r.support:.2%}",r.negative,r.outside,display(r.rmse,5),display(r.peak,5),r.passed] for r in read("rollouts").itertuples()])
        block("A 和 B 共同完成窗",["行程","时域 s","模型","计划","共同完成","RMSE","峰值"],
            [[r.run,r.horizon,r.model,r.planned,r.completed_common,display(r.rmse,5),display(r.peak,5)] for r in read("common_windows").query("comparison=='A|B'").itertuples()])
        lines.extend(["",f"[所有窗口与首错帧]({car}/windows.csv) · [共同完成窗]({car}/common_windows.csv) · [模型间的完成迁移]({car}/migration.csv) · [逐事件时机和终止原因]({car}/events.csv) · [停车前三帧]({car}/approach.csv) · [保持]({car}/holds.csv) · [静止释放]({car}/stationary_release.csv) · [运动释放]({car}/controls.csv) · [原始 jerk]({car}/jerk.csv) · [同工况实测重置与自由递推]({car}/matched_replays/steps.csv)"])
    return "\n".join(lines)+"\n"
