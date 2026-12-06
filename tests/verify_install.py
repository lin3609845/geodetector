# -*- coding: utf-8 -*-
"""从 QGIS 用户插件目录直接加载已安装的 geodetector，验证真实安装可用。"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

PLUGINS = os.path.join(
    os.environ.get("APPDATA", r"C:\Users\Admin1\AppData\Roaming"),
    "QGIS", "QGIS3", "profiles", "default", "python", "plugins",
)
if PLUGINS not in sys.path:
    sys.path.insert(0, PLUGINS)

from qgis.core import QgsApplication, Qgis  # noqa: E402
from qgis.PyQt.QtWidgets import QMainWindow  # noqa: E402


def require(condition, message):
    """Fail with a clear error instead of a removable assert."""
    if not condition:
        raise RuntimeError(message)


app = QgsApplication([], True)
app.initQgis()
print("QGIS:", Qgis.QGIS_VERSION, "| from:", sys.executable)

import geodetector  # noqa: E402
loaded = os.path.normcase(os.path.normpath(os.path.dirname(geodetector.__file__)))
expected = os.path.normcase(os.path.normpath(os.path.join(PLUGINS, "geodetector")))
print("loaded from:", loaded)
require(loaded == expected, "plugin loaded from an unexpected path: %s" % (loaded,))

from configparser import ConfigParser  # noqa: E402
md = ConfigParser()
md.read(os.path.join(PLUGINS, "geodetector", "metadata.txt"), encoding="utf-8")
print("metadata: name=%s version=%s experimental=%s" % (
    md.get("general", "name"), md.get("general", "version"),
    md.get("general", "experimental")))
require(bool(md.get("general", "description").strip()), "metadata description is empty")


class FakeIface:
    def __init__(self, win):
        self.win = win

    def mainWindow(self):
        return self.win

    def addPluginToMenu(self, name, action):
        print("  menu add:", name, action.text())

    def addToolBarIcon(self, action):
        print("  toolbar add:", action.text())

    def removePluginMenu(self, name, action):
        print("  menu remove:", name)

    def removeToolBarIcon(self, action):
        print("  toolbar remove")


from geodetector import classFactory  # noqa: E402
win = QMainWindow()
iface = FakeIface(win)
plug = classFactory(iface)
print("classFactory:", type(plug).__name__)
plug.initGui()
require(plug.action is not None and plug.action.objectName() == "geoDetectorOneStopAction", "action not registered")
print("icon is null:", plug.action.icon().isNull())
plug.run()
require(plug.dialog is not None, "dialog not created")
print("dialog windowTitle:", plug.dialog.windowTitle())
plug.unload()
require(plug.action is None and plug.dialog is None, "unload did not clean up")
print("unload OK")

app.exitQgis()
print("VERIFY_OK")
