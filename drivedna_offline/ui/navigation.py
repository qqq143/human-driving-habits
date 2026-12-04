"""Navigation metadata shared by rendering and old-session migration."""

PRIMARY = ("驾驶画像", "情境驾驶", "反馈与成长", "实验报告")
PROFILE_VIEWS = ("已保存画像", "导入驾驶记录")
REPORT_GROUPS = {
    "仿真与验证": {
        "默认驾驶基线": ("simulation", "render_simulation"),
        "历史个性化对照": ("round5", "render_round5"),
        "跨行程画像验证": ("evaluation", "render_evaluation"),
    },
    "模型研发": {
        "个人驾驶算法": ("personal_driving", "render_personal_driving"),
        "合并训练": ("pooled", "render_pooled"),
        "速度预测": ("prediction", "render_prediction"),
        "共享模型训练": ("round8", "render_round8"),
        "改进研究": ("development", "render_development"),
        "影子验证": ("shadow", "render_shadow"),
    },
    "演示与测试": {"合成数据演示": None},
}
LEGACY_ROUTES = {
    "CSV 分析": ("驾驶画像", "导入驾驶记录"),
    "已保存画像": ("驾驶画像", "已保存画像"),
    "仿真实验": ("实验报告", "仿真与验证", "默认驾驶基线"),
    "第五轮对照": ("实验报告", "仿真与验证", "历史个性化对照"),
    "跨行程验证": ("实验报告", "仿真与验证", "跨行程画像验证"),
    "行为预测": ("实验报告", "模型研发", "速度预测"),
    "训练结果": ("实验报告", "模型研发", "共享模型训练"),
    "改进候选": ("实验报告", "模型研发", "改进研究"),
    "影子预测": ("实验报告", "模型研发", "影子验证"),
}


def migrate_state(state, has_profiles):
    """Upgrade existing browser sessions without changing user or profile identity."""
    old = state.get("workspace_mode")
    if old in LEGACY_ROUTES:
        route = LEGACY_ROUTES[old]
        state["workspace_mode"] = route[0]
        if route[0] == "驾驶画像":
            state["profile_view"] = route[1]
        else:
            state["report_group"], state["report_view"] = route[1:]
    if state.get("workspace_mode") not in PRIMARY:
        state["workspace_mode"] = "驾驶画像"
    if state.get("profile_view") not in PROFILE_VIEWS:
        state["profile_view"] = "已保存画像" if has_profiles else "导入驾驶记录"
