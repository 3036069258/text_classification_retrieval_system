# wsgi.py - PythonAnywhere WSGI配置文件
import sys
import os

# 添加项目路径到系统路径
path = os.path.dirname(os.path.abspath(__file__))
if path not in sys.path:
    sys.path.insert(0, path)

# 设置环境变量
os.environ['PYTHONANYWHERE_DOMAIN'] = 'true'

print(f"🔧 加载WSGI配置文件，项目路径: {path}")

# 导入Flask应用
from app import app as application

print("✅ Flask应用加载成功")