"""Render the three-model comparison directly from a round 15 score directory."""
import pandas as pd

from report_round13 import display, table


def render(folder, freeze_name, candidate, status, checks):
    paired=folder/"paired"
    def read(name):
        return pd.read_csv(paired/(name+".csv"))
    names={"round13":"十三轮","round14":"十四轮","candidate":"十五轮"}
    lines=["# 第十五轮独立确认报告","",f"确认编号 `{folder.name}`，冻结编号 `{freeze_name}`，候选 `{candidate}`，验收 `{status}`。速度误差单位 m/s。"]
    def section(title,headers,rows):
        lines.extend(["","## "+title,""]+table(headers,rows))
    section("验收门槛", ["检查","十三轮","十四轮","十五轮"],
            [[key,*["通过" if checks[m][key] else "未通过" for m in names]] for key in checks["candidate"]])
    coverage=read("coverage").query("model=='candidate'")
    section("五态覆盖",["状态","NARX 拟合样本","拟合趟数","本批确认样本","确认趟数","求解 / 秩检查"],
            [[r.mode,r.narx_train_samples,r.narx_train_runs,r.scoring_samples,r.scoring_runs,
              "通过" if r.rank and r.solver else "未通过"] for r in coverage.itertuples()])
    w=read("rollouts").merge(read("common_windows"),on=["run","model","horizon","planned"],validate="one_to_one")
    section("全部计划窗和三模型共同完成窗",["运行","时域 s","模型","计划","完成","支持率","负速","越域","RMSE","峰值","共同窗","共同窗 RMSE","共同窗峰值"],
        [[r.run,int(r.horizon),names[r.model],r.planned,r.completed,f"{r.support:.2%}",r.negative,r.outside,
          display(r.rmse,4),display(r.peak,4),r.completed_common,display(r.common_rmse,5),display(r.common_peak,4)] for r in w.itertuples()])
    states=read("states")
    rows=[]
    for (run,mode),g in states.groupby(["run","mode"]):
        g=g.set_index("model")
        rows.append([run,mode,g.iloc[0].samples,*[display(g.loc[m,"rmse"],4)+" / "+display(g.loc[m,"peak"],4) for m in names],
                     "通过" if g.loc["candidate","passed"] else "未通过"])
    section("五态单步",["运行","状态","样本","十三轮 RMSE / 峰值","十四轮 RMSE / 峰值","十五轮 RMSE / 峰值","十五轮"],rows)
    for kind,title in (("stop","停车"),("restart","再起步")):
        rows=[]
        for (run,frame),g in read("events").query("kind==@kind").groupby(["run","actual_frame"]):
            g=g.set_index("model")
            cells=[]
            for m in names:
                r=g.loc[m]
                cells.append(display(r.predicted_frame,0)+" / "+display(r.lag,0)+" / "+r.timing+" / "+(r.terminal_reason if pd.notna(r.terminal_reason) else "完整"))
            rows.append([run,frame,*cells])
        section(title+"独立事件",["运行","真实首帧","十三轮 预测帧 / 偏差帧 / 时机 / 窗结果",
            "十四轮 预测帧 / 偏差帧 / 时机 / 窗结果","十五轮 预测帧 / 偏差帧 / 时机 / 窗结果"],rows)
    rows=[]
    for (run,offset),g in read("approach").groupby(["run","offset"]):
        cells=[]
        for m in names:
            e=g[g.model==m].error
            cells.append(display((e.pow(2).mean())**.5,4)+" / "+display(e.abs().max(),4))
        rows.append([run,offset,len(e),*cells])
    section("停车前与转换帧误差",["运行","相对帧","样本","十三轮 RMSE / 峰值","十四轮 RMSE / 峰值","十五轮 RMSE / 峰值"],rows)
    rows=[]
    for key,source in (("静止全松刹","full_release"),("所有静止释放","stationary_release"),("运动中的短刹车","controls"),("持续制动保持","holds")):
        d=read(source)
        if source=="full_release":d=d[d.full]
        for (run,model),g in d.groupby(["run","model"]):
            valid=g[g.eligible] if "eligible" in g else g
            false=(valid.false_motion.notna().sum() if source=="holds" else valid.false_stop.sum() if source=="controls" else valid.false_launch.sum())
            rows.append([run,names[model],key,len(g),len(valid),valid.abort.isna().sum(),valid.abort.notna().sum(),int(false)])
    section("相位专项",["运行","模型","类型","总数","合格","完整","中断","已观察的错误转换"],rows)
    migration=read("window_migrations")
    rows=[]
    for (before,after),g in migration.groupby(["old_model","new_model"]):
        c=g.transition.value_counts()
        rows.append([names[before],names[after],len(g),*[int(c.get(k,0)) for k in ("both_completed","newly_completed","newly_failed","both_failed")],
                     int(g.later_domain_after_negative.sum())])
    section("首错迁移",["旧","新","计划","均完成","新增完成","新增失败","均失败","旧先负速、新在更晚步骤越域"],rows)
    section("绝对原始 jerk",["运行","p95 m/s³","峰值 m/s³","峰值帧"],[[r.run,display(r.p95_mps3),display(r.peak_mps3),r.peak_frame] for r in read("jerk").itertuples()])
    return "\n".join(lines)+"\n"

