"""Build a static index from actual archives without driving, fitting or changing gates."""
import html
import sqlite3
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from drivedna_offline.simulation.common import read_json,write_json,file_digest,utc_now
from drivedna_offline.contextual.report import render_report


def main():
    root=ROOT/'reports/round10';archives=[]
    for path in sorted(root.glob('*/evaluation.json')):
        result=read_json(path);manifest=read_json(path.parent/'context_manifest.json')
        # Re-render derived figures only. Raw logs, configurations and evaluation receipts remain immutable.
        render_report(path.parent,result)
        archives.append({'run_id':path.parent.name,'stage':result['stage'],'phase':result['phase'],
            'status':result['status'],'actual_runs':result['actual_runs'],'planned_runs':result['planned_runs'],
            'passed':sum(r['status']=='passed' for r in result['reports']),
            'failed':sum(r['status']=='failed' for r in result['reports']),
            'not_executed':sum(r['status']=='not_executed' for r in result['reports']),
            'config':manifest['config'],'reports':result['reports'],'pairs':result['pairs'],
            'execution_error':manifest.get('execution_error'),'evaluation_sha256':file_digest(path)})
    selected={}
    for stage in ('observe','uniform','calibrate'):
        chosen=[a for a in archives if a['stage']==stage and a['phase']==('development' if stage=='calibrate' else 'formal') and a['actual_runs']>0]
        selected[stage]=chosen[-1] if chosen else None
    personal=read_json(root/'personal_not_executed.json') if (root/'personal_not_executed.json').exists() else {'status':'not_executed','actual_runs':0}
    personal_archives=[a for a in archives if a['stage']=='personal' and a['phase']=='formal' and a['actual_runs']>0]
    if personal_archives:personal=personal_archives[-1]
    audit_path=sorted(root.glob('audit_*/audit.json'))[-1]
    calibration=root/selected['calibrate']['run_id'] if selected['calibrate'] else None
    mapping=read_json(calibration/'mapping.json') if calibration else None
    summary={'generated_at_utc':utc_now(),'source_kind':'actual_carla_logs_and_real_training_validation_data',
        'actual_total':sum(a['actual_runs'] for a in archives),'engineering_passed':sum(a['passed'] for a in archives),
        'engineering_failed':sum(a['failed'] for a in archives),'planned_but_not_executed':sum(a['not_executed'] for a in archives),
        'selected_stages':selected,'personal_formal':personal,'audit':read_json(audit_path),'mapping':mapping,
        'candidate':read_json(calibration/'candidate_receipt.json') if calibration and (calibration/'candidate_receipt.json').exists() else None,
        'archives':archives,'limitations':['No new independent test labels opened','No personal policy activated','No user approval or multi-user benefit demonstrated',
        'High instantaneous jerk spikes remain despite passing p95 gate','Following, traffic interactions, wet-road physics, real regional semantics and reverse driving are outside this confirmed route scope']}
    database=ROOT/'data/runtime/profiles.sqlite3'
    with sqlite3.connect(database.as_uri()+'?mode=ro',uri=True) as connection:
        summary['offline_versions']=connection.execute('SELECT dataset_id,driver_id,current_version FROM drivers').fetchall()
        summary['driving_versions']=connection.execute('SELECT dataset_id,driver_id,active_version,scheduled_version FROM feedback_state').fetchall()
    write_json(root/'delivery_summary.json',summary)
    status={'passed':'已通过','failed':'未通过','not_executed':'未执行','not_ready':'未通过','ready_for_confirmation':'可进入确认'}
    stage_label=lambda stage:status.get((selected[stage] or {}).get('status'),'未执行')
    title=f"10A 情境影子：{stage_label('observe')}；10B 统一参数：{stage_label('uniform')}；10C 映射校准：{status.get((mapping or {}).get('status'),'未执行')}；正式个人对照：{status.get(personal['status'],personal['status'])}。"
    lines=['# 第十轮实际结果','',
        '**'+title+'**','',
        f"共保存 {summary['actual_total']} 次真实行驶；按本轮工程门槛通过 {summary['engineering_passed']}、未通过 {summary['engineering_failed']}。另 {summary['planned_but_not_executed']} 个已建计划未实际行驶；个人正式对照实际 {personal['actual_runs']}/{personal.get('planned_runs',18)}。",'',
        f"旧数据、测试角色、模型和历史画像保留。候选：{summary['candidate']}；当前查看版本：{summary['offline_versions']}；驾驶活动和排队版本：{summary['driving_versions']}。",'',
        '| 归档 | 阶段 | 类型 | 实际/计划 | 通过/失败/未执行 | 结论 |','|---|---|---|---|---|---|']
    for a in archives:
        lines.append(f"| [{a['run_id']}]({a['run_id']}/report.html) | {a['stage']} | {a['phase']} | {a['actual_runs']}/{a['planned_runs']} | {a['passed']}/{a['failed']}/{a['not_executed']} | {a['status']} |")
    calibration_text=[]
    for key in ('acceleration_mps2','deceleration_mps2'):
        rows=[r for r in (selected['calibrate'] or {}).get('reports',[]) if r.get('calibration',{}).get('parameter')==key]
        calibration_text.append(key+'：'+str([{'reference':r['calibration']['value'],'observed_event_median':r['behavior'][key],
            'unit':'m/s^2','status':r['status'],'jerk_p95_mps3':r.get('context_metrics',{}).get('jerk_abs_p95_mps3')} for r in rows]))
    lines+=['','历史开发记录：两个 6 m/s 配置在末段蠕行和约 5 m/s 附近持续振荡；失败均保留。改为 4.5 m/s 和停车保持，未放宽 p95≤20 m/s³ 阈值。',
        '最终阶段、逐次指标和判定见上述对应归档。重复同条件不是独立道路或用户样本。',
        *calibration_text,
        '原始瞬时 jerk 尖峰仍很大，不能把 p95 通过说成整体舒适性达标。旧测试未打开，独立风格相似性、真实用户认可、多人收益均待验证。','',
        '命令和操作见 [docs/round10.md](../../docs/round10.md)；机器可读逐次统计见 delivery_summary.json，所有曲线在各归档 report.html。']
    (root/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    table='<table border="1" cellpadding="7"><tr><th>归档</th><th>阶段</th><th>类型</th><th>实际/计划</th><th>通过/失败/未执行</th><th>结论</th></tr>'
    for a in archives:
        table+=f'<tr><td><a href="{a["run_id"]}/report.html">{a["run_id"]}</a></td><td>{a["stage"]}</td><td>{a["phase"]}</td><td>{a["actual_runs"]}/{a["planned_runs"]}</td><td>{a["passed"]}/{a["failed"]}/{a["not_executed"]}</td><td>{a["status"]}</td></tr>'
    body='<meta charset="utf-8"><title>第十轮真实报告</title><style>body{font-family:sans-serif;max-width:1250px;margin:35px auto;line-height:1.6}td{font-size:14px}pre{white-space:pre-wrap}</style>'
    body+='<h1>第十轮：情境画像与可控模式切换</h1><p>'+html.escape(lines[2].strip('*'))+'</p><p>'+html.escape(lines[4])+'</p>'+table+'</table><pre>'+html.escape('\n'.join(lines[-8:]))+'</pre>'
    body+='<p><a href="delivery_summary.json">完整 JSON</a> · <a href="personal_not_executed.json">个人对照未执行原因</a> · <a href="final_server_state.json">最终清理状态</a></p>'
    (root/'index.html').write_text(body,encoding='utf-8')
    print({k:summary[k] for k in ('actual_total','engineering_passed','engineering_failed','planned_but_not_executed')})
    print(root/'index.html')


if __name__=='__main__':main()
