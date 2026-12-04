"""Build a standalone assessment from the archived paired observations."""
import pandas as pd
from report_round13 import display,table


def render(out,freeze,status,checks,summary):
    labels=("round14","round15","candidate")
    names=dict(round14="十四轮",round15="十五轮",candidate="十六轮")
    lines=["# 第十六轮独立动力学验收","",f"确认 `{out.name}`，冻结 `{freeze.name}`，清单判定 `{status}`。速度单位为 m/s，全部计划窗保留在支持率分母。"]
    def read(k):
        return pd.read_csv(out/"paired"/(k+".csv"))
    def section(title,cols,rows):
        lines.extend(["","## "+title,""]+table(cols,rows))
    section("验收项目",["门槛",*[names[x] for x in labels]],
            [[k,*["通过" if checks[x][k] else "未通过" for x in labels]] for k in checks["candidate"]])
    coverage=read("coverage").query("model=='candidate'")
    section("五态覆盖",["状态","底层模型训练样本 / 趟","本批确认样本 / 趟","求解及秩"],
        [[r.mode,f"{r.narx_train_samples} / {r.narx_train_runs}",f"{r.scoring_samples} / {r.scoring_runs}",
        "通过" if r.solver and r.rank else "未通过"] for r in coverage.itertuples()])
    rows=[]
    for (run,state),g in read("states").groupby(["run","mode"]):
        g=g.set_index("model")
        rows.append([run,state,g.iloc[0].samples,*[display(g.loc[key,"rmse"],5)+" / "+display(g.loc[key,"peak"],5) for key in labels],
                     "通过" if g.loc["candidate","passed"] else "未通过"])
    section("逐趟单步 RMSE 与峰值",["行程","状态","样本",*[names[k] for k in labels],"十六轮"],rows)
    rows=[]
    for (run,offset),g in read("approach").groupby(["run","offset"]):
        cells=[]
        for label in labels:
            sample=g[g.model==label]
            worst=sample.loc[sample.error.abs().idxmax()]
            cells.append(f"{display(worst.error,5)} / {int(worst.frame)}")
        rows.append([run,int(offset),len(g[g.model=="candidate"]),*cells])
    section("临停前三帧与停车首帧，最大绝对误差所在帧的有符号误差及帧号",
            ["行程","相对停车首帧","事件数",*[names[k] for k in labels]],rows)
    roll=read("rollouts").merge(read("common_windows"),on=["model","run","horizon","planned"],validate="one_to_one")
    section("逐趟自由递推及三者共同完成的窗口",["行程","时域 s","模型","计划","完成","支持率","负速","越域","完成窗 RMSE / 峰值","共同完成","共同窗 RMSE / 峰值"],
        [[r.run,int(r.horizon),names[r.model],r.planned,r.completed,f"{r.support:.2%}",r.negative,r.outside,
          display(r.rmse,5)+" / "+display(r.peak,5),r.completed_common,display(r.common_rmse,5)+" / "+display(r.common_peak,5)] for r in roll.itertuples()])
    for kind,title in (("restart","再起步"),("stop","停车")):
        rows=[]
        for (run,frame),g in read("events").query("kind==@kind").groupby(["run","actual_frame"]):
            g=g.set_index("model")
            def cell(r):
                terminal=r.terminal_reason if pd.notna(r.terminal_reason) else "完整"
                return " / ".join([display(r.predicted_frame,0),display(r.lag,0),r.timing,terminal,display(r.overestimate,5)])
            rows.append([run,frame,*[cell(g.loc[k]) for k in labels]])
        section(title+"逐事件，预测首帧 / 偏差帧 / 时机 / 整窗结局 / 首帧速度误差",["行程","真实首帧",*[names[k] for k in labels]],rows)
    rows=[]
    for k in labels:
        v=summary[k]
        for name,n,done,bad in (("静止全松刹",v["full_eligible"],v["full_complete"],v["full_false"]),
             ("静止部分松刹",v["partial_eligible"],v["partial_complete"],v["release_false"]-v["full_false"]),
             ("运动释放",v["moving_controls_eligible"],v["moving_controls_complete"],v["moving_false"]),
             ("持续保持",v["hold_total"],v["hold_complete"],v["hold_false"])):
            rows.append([names[k],name,n,done,n-done,bad])
    section("对照与中断",["模型","类型","合格","完整","中断","已观察到的错误转换"],rows)
    w=read("window_migrations");rows=[]
    for (old,new),g in w.groupby(["old_model","new_model"]):
        c=g.transition.value_counts(); rows.append([names[old],names[new],len(g),
           *[int(c.get(k,0)) for k in ("both_completed","newly_completed","newly_failed","both_failed")],int(g.later_domain_after_negative.sum())])
    section("同起点首错迁移",["旧","新","计划","均完成","新增完成","新增失败","均失败","旧负速后更晚越域"],rows)
    section("原始绝对 jerk",["运行","p95 m/s³","峰值 m/s³","峰值帧"],[[r.run,display(r.p95_mps3),display(r.peak_mps3),r.peak_frame] for r in read("jerk").itertuples()])
    return "\n".join(lines)+"\n"

