# config.py - 配置文件
import os
from pathlib import Path

# 基础路径
BASE_DIR = Path(__file__).parent.absolute()

# 环境检测
IS_PYTHONANYWHERE = 'PYTHONANYWHERE_DOMAIN' in os.environ

# 路径配置
PATHS = {
    'data': BASE_DIR / 'data',
    'models': BASE_DIR / 'models',
    'index': BASE_DIR / 'indexdir',
    'templates': BASE_DIR / 'templates',
    'static': BASE_DIR / 'static',
    'logs': BASE_DIR / 'logs'
}

# 确保所有目录存在
for name, path in PATHS.items():
    path.mkdir(exist_ok=True)
    if IS_PYTHONANYWHERE:
        print(f"确保目录: {path}")


# Flask配置
class FlaskConfig:
    SECRET_KEY = os.environ.get('SECRET_KEY', 'dev-secret-key-2024')
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB
    JSON_AS_ASCII = False

    if IS_PYTHONANYWHERE:
        DEBUG = False
        TESTING = False
    else:
        DEBUG = True
        TESTING = False