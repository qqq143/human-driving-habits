"""Render frozen round 14 results and the release evidence without running a simulator."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from report_round13 import table,display
from verify_round13 import checked
from drivedna_offline.simulation.common import read_json


def render(folder):
    result=read_json(folder/"manifest.json")
    frozen=Path(result["freeze"]); receipt=read_json(frozen/"freeze.json")
    checked(frozen,{"freeze.json":result["freeze_sha256"]})
    checked(frozen,receipt["files"]);checked(folder/"paired",result["artifacts"])
    def read(name):
        return pd.read_csv(folder/"paired"/(name+".csv"))
    names={"round13":"十三轮","candidate":"十四轮"}
    w=read("rollouts").merge(read("common_windows"),on=["run","model","horizon","planned"],validate="one_to_one")
    lines=["# 第十四轮独立确认明细","",f"确认编号 `{folder.name}`，冻结方案 `{receipt['selected']}`，验收状态 `{result['status']}`。速度误差均以 m/s 计。"]
    def section(title,columns,rows):
        lines.extend(["","## "+title,""]+table(columns,rows))
    section("全部计划窗口及共同完成窗口",
        ["运行","时域 s","模型","计划","完成","支持率","负速","越域","完成窗 RMSE","峰值","共同窗","共同窗 RMSE","共同窗峰值"],
        [[r.run,int(r.horizon),names[r.model],r.planned,r.completed,f"{r.support:.2%}",r.negative,r.outside,
          display(r.rmse),display(r.peak),r.completed_common,display(r.common_rmse,5),display(r.common_peak)] for r in w.itertuples()])
    section("逐趟五态单步",
        ["运行","状态","样本","十三轮 RMSE / 峰值","十四轮 RMSE / 峰值","十四轮通过"],
        [[run,state,g.iloc[0].samples,*[" / ".join(display(g.loc[label,k],4) for k in ("rmse","peak")) for label in names],
          "是" if g.loc["candidate","passed"] else "否"] for (run,state),g in read("states").set_index("model").groupby(["run","mode"])])
    r=read("restart_events").set_index("model")
    rows=[]
    def event(row):
        return f"{display(row.predicted_frame,0)} / {display(row.lag,0)} / {row.timing}"
    for (run,frame),g in r.groupby(["run","actual_frame"]):
        p=g.loc["candidate"]
        rows.append([run,frame,display(p.brake_release_frame,0),display(p.throttle_on_frame,0),
                     f"{int(p.gear_before)}→{int(p.gear_at_event)}",display(p.first_free_launch_in_window,0),
                     event(g.loc["round13"]),event(p),display(p.first_free_failure_frame,0),
                     display(p.overestimate,4),p.terminal_reason if pd.notna(p.terminal_reason) else "完整"])
    section("再起步事件及踏板时间线",["运行","真实首帧","最近松刹帧","最近给油帧","实测挡位前→后","窗内首次预测 launch",
        "十三轮预测帧 / 偏差帧 / 结果","十四轮预测帧 / 偏差帧 / 结果","十四轮中断帧","单步有符号误差","窗结束状态"],rows)
    rows=[]
    for (run,frame),g in read("events").query("kind=='stop'").set_index("model").groupby(["run","actual_frame"]):
        p=g.loc["candidate"]
        rows.append([run,frame,"是" if p.fast else "否",event(g.loc["round13"]),event(p),display(p.overestimate,5)])
    section("独立停车事件",["运行","真实首帧","快速停车","十三轮帧 / 偏差 / 结果","十四轮帧 / 偏差 / 结果","十四轮转换帧有符号误差"],rows)
    approach=read("approach")
    rows=[]
    for (run,offset),group in approach.groupby(["run","offset"]):
        cells=[]
        for model in names:
            e=group[group.model==model].error
            cells.append(f"{np.sqrt(np.mean(e**2)):.4f} / {e.abs().max():.4f}")
        rows.append([run,offset,len(e),*cells])
    section("停车前三帧与停车首帧",["运行","相对帧","事件数","十三轮 RMSE / 峰值","十四轮 RMSE / 峰值"],rows)
    rows=[]
    for typ,source,kind in [("制动保持","holds","false_motion"),("静止松刹","stationary_release","false_launch"),
                             ("短制动后继续运动","controls","false_stop")]:
        d=read(source)
        for (run,model),grp in d.groupby(["run","model"]):
            g=grp[grp.eligible] if "eligible" in grp else grp
            false=g[kind].count() if source=="holds" else int(g[kind].sum())
            rows.append([run,names[model],typ,len(grp),len(g),g.abort.isna().sum(),g.abort.notna().sum(),false])
    section("保持、静止释放与未停车对照",["运行","模型","类型","总窗","合格","完整","中断","已观测错误转换"],rows)
    r=read("release_failures")
    rows=[[t.run,names[t.model],t.start,t.first_divergence_frame,int(t.first_free_failure_step),
           int(t.first_free_failure_frame),t.free_bounds,t.observed_at_free_failure if pd.notna(t.observed_at_free_failure) else "支持"]
          for t in r[r.eligible & r.abort.notna()].itertuples()]
    section("合格未停车窗的首错",["运行","模型","起点","首个明显分歧帧","首错步","首错帧","递推值及训练范围","同帧实测重置"],rows)
    section("原始绝对 jerk",["运行","p95 m/s³","峰值 m/s³","峰值帧"],
            [[g.run,display(g.p95_mps3),display(g.peak_mps3),g.peak_frame] for g in read("jerk").itertuples()])
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation",type=Path,required=True);parser.add_argument("--output",type=Path)
    args=parser.parse_args();report=render(args.evaluation)
    if args.output:
        with args.output.open("x",encoding="utf8") as f:f.write(report)
    else:
        print(report)

