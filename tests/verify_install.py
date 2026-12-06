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

from qgis.core import QgsApplication, Qgis
from qgis.PyQt.QtWidgets import QMainWindow

app = QgsApplication([], True)
app.initQgis()
print("QGIS:", Qgis.QGIS_VERSION, "| from:", sys.executable)

import geodetector
loaded = os.path.normcase(os.path.normpath(os.path.dirname(geodetector.__file__)))
expected = os.path.normcase(os.path.normpath(os.path.join(PLUGINS, "geodetector")))
print("loaded from:", loaded)
assert loaded == expected, (loaded, expected)

from configparser import ConfigParser
md = ConfigParser()
md.read(os.path.join(PLUGINS, "geodetector", "metadata.txt"), encoding="utf-8")
print("metadata: name=%s version=%s experimental=%s" % (
    md.get("general", "name"), md.get("general", "version"),
    md.get("general", "experimental")))
assert md.get("general", "description").strip()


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


from geodetector import classFactory
win = QMainWindow()
iface = FakeIface(win)
plug = classFactory(iface)
print("classFactory:", type(plug).__name__)
plug.initGui()
assert plug.action is not None and plug.action.objectName() == "geoDetectorOneStopAction"
print("icon is null:", plug.action.icon().isNull())
plug.run()
assert plug.dialog is not None
print("dialog windowTitle:", plug.dialog.windowTitle())
plug.unload()
assert plug.action is None and plug.dialog is None
print("unload OK")

app.exitQgis()
print("VERIFY_OK")
