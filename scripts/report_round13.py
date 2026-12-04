"""Render the verified round 13 confirmation tables as Markdown; no simulation or fitting."""
import argparse
from pathlib import Path

import pandas as pd

from verify_round13 import checked
from drivedna_offline.simulation.common import read_json


def display(value, digits=3):
    return "—" if pd.isna(value) else f"{value:.{digits}f}"


def table(columns, rows):
    head="| " + " | ".join(columns) + " |"
    return [head,"| " + " | ".join("---" for _ in columns) + " |"]+[
        "| "+" | ".join(map(str,row))+" |" for row in rows]


def render(out):
    manifest=read_json(out/"manifest.json")
    folder=out/"paired"
    checked(folder,manifest["artifacts"])
    def read(name):
        return pd.read_csv(folder/(name+".csv"))
    names={"baseline":"十一轮","round12":"十二轮","candidate":"十三轮"}
    w=read("rollouts").merge(read("common_windows"),on=["run","model","horizon","planned"],validate="one_to_one")
    rows=[]
    for r in w.itertuples():
        rows.append([r.run,int(r.horizon),names[r.model],r.planned,r.completed,f"{r.support:.1%}",
                     r.negative,r.outside,display(r.rmse),display(r.peak),r.completed_common,
                     display(r.common_rmse),display(r.common_peak)])
    text=["# 第十三轮独立确认数据表","",f"归档 `{out.name}`，判定 `{manifest['status']}`。速度误差单位为 m/s。","",
          "## 全部计划窗口与三个模型共同完成的窗口","",
          "完成窗的 RMSE 按其全部预测步计算。越域与负速度计入计划数。共同窗对三模型使用相同运行、时域、起点和步数。",""]
    text+=table(["运行","时域 s","模型","计划","完成","支持率","负速","越域","完成窗 RMSE","完成窗峰值","共同窗","共同窗 RMSE","共同窗峰值"],rows)
    text+=["","## 整趟确认的逐状态单步误差","","按运行列出“样本量 / RMSE / 最大绝对误差”。",""]
    states=read("states")
    rows=[]
    for (run,mode),group in states.groupby(["run","mode"]):
        g=group.set_index("model")
        rows.append([run,mode]+[f"{g.loc[m,'samples']} / {display(g.loc[m,'rmse'])} / {display(g.loc[m,'peak'])}"
                               for m in names])
    text+=table(["运行","状态",*names.values()],rows)
    text+=["","## 停车和再起步专项","","每个独立事件一行。各模型单元格依次为预测帧 / 相差帧数 / 对实际事件帧的有符号单步速度误差 / 递推结果。提前取负。中断或漏检留空。",""]
    rows=[]
    for (run,kind,frame),group in read("events").groupby(["run","kind","actual_frame"]):
        outrow=[run,kind,frame]
        for model in names:
            r=group[group.model.eq(model)].iloc[0]
            outrow.append(" / ".join([display(r.predicted_frame,0),display(r.lag,0),display(r.overestimate,5),r.reason]))
        rows.append(outrow)
    text+=table(["运行","事件","真实首帧",*names.values()],rows)
    text+=["","## 未停车对照","","每格给出是否完整及是否出现误停。中断后没有后续预测。",""]
    rows=[]
    for (run,start),group in read("controls").groupby(["run","start"]):
        row=[run,start,"纳入" if group.eligible.iloc[0] else "排除"]
        for m in names:
            r=group[group.model.eq(m)].iloc[0]
            row.append(("完整" if pd.isna(r.abort) else str(r.abort))+" / "+("误停" if r.false_stop else "已评分步未误停"))
        rows.append(row)
    text+=table(["运行","起点帧","资格",*names.values()],rows)
    return "\n".join(text)+"\n"


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation",type=Path,required=True)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    content=render(args.evaluation)
    if args.output:
        with args.output.open("x",encoding="utf8") as file:
            file.write(content)
    else:
        print(content)

