"""Exercise public navigation controls in AppTest, including historical labels."""
from drivedna_offline.ui.navigation import LEGACY_ROUTES


def select_view(app, label):
    if label == "合成数据演示":
        route = ("实验报告", "演示与测试", "合成数据演示")
    else:
        route = LEGACY_ROUTES.get(label, (label,))
    app.radio(key="workspace_mode").set_value(route[0]).run()
    if route[0] == "驾驶画像" and len(route) > 1:
        app.radio(key="profile_view").set_value(route[1]).run()
    elif route[0] == "实验报告" and len(route) > 1:
        app.radio(key="report_group").set_value(route[1]).run()
        app.selectbox(key="report_view").set_value(route[2]).run()
    return app
