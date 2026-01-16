#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
文本分类与检索系统 - PythonAnywhere适配版
"""

import os
import sys
import subprocess
import time
import webbrowser


def print_header():
    """打印标题"""
    print("=" * 70)
    print("📚 中文文本分类与检索系统 - PythonAnywhere适配版")
    print("=" * 70)
    print("🌐 部署准备:")
    print("  1. 检查并修复路径兼容性")
    print("  2. 添加PythonAnywhere环境检测")
    print("  3. 生成WSGI配置文件")
    print("  4. 准备requirements.txt")
    print("=" * 70)


def check_pythonanywhere():
    """检查是否为PythonAnywhere环境"""
    is_pa = 'PYTHONANYWHERE_DOMAIN' in os.environ
    if is_pa:
        print("✅ 检测到PythonAnywhere环境")
        print(f"📁 当前工作目录: {os.getcwd()}")
        print(f"📁 脚本所在目录: {os.path.dirname(os.path.abspath(__file__))}")
    else:
        print("💻 本地开发环境")
    return is_pa


def setup_pythonanywhere():
    """设置PythonAnywhere环境"""
    print("\n🔧 设置PythonAnywhere环境...")

    # 创建WSGI文件
    wsgi_content = '''import sys
import os

path = os.path.dirname(os.path.abspath(__file__))
if path not in sys.path:
    sys.path.insert(0, path)

os.environ['PYTHONANYWHERE_DOMAIN'] = 'true'

from app import app as application
print("✅ WSGI应用加载成功")
'''

    with open('wsgi.py', 'w', encoding='utf-8') as f:
        f.write(wsgi_content)
    print("  ✅ 创建 wsgi.py")

    # 创建错误页面模板
    error_template = '''<!DOCTYPE html>
<html>
<head>
    <title>系统错误</title>
    <style>
        body { font-family: Arial, sans-serif; padding: 40px; text-align: center; }
        .error-box { max-width: 600px; margin: 0 auto; padding: 30px; 
                     border: 1px solid #e0e0e0; border-radius: 5px; }
    </style>
</head>
<body>
    <div class="error-box">
        <h2>系统错误</h2>
        <p>{{ message }}</p>
        <p><a href="/">返回首页</a></p>
    </div>
</body>
</html>'''

    os.makedirs('templates', exist_ok=True)
    with open('templates/error.html', 'w', encoding='utf-8') as f:
        f.write(error_template)
    print("  ✅ 创建 error.html 模板")

    return True


def check_dependencies():
    """检查依赖"""
    print("\n🔍 检查依赖包...")

    required_packages = [
        'scikit-learn',
        'flask',
        'pandas',
        'numpy',
        'nltk',
        'whoosh',
        'joblib',
        'jieba',
        'requests',
        'gunicorn'
    ]

    missing_packages = []

    for package in required_packages:
        try:
            __import__(package.replace('-', '_'))
            print(f"  ✅ {package}")
        except ImportError:
            missing_packages.append(package)
            print(f"  ❌ {package}")

    if missing_packages:
        print(f"\n⚠️  缺少以下依赖包: {', '.join(missing_packages)}")
        install = input("是否自动安装? (y/n): ")
        if install.lower() == 'y':
            print("正在安装依赖...")
            try:
                subprocess.check_call([sys.executable, "-m", "pip", "install"] + missing_packages)
                print("✅ 依赖安装完成!")
            except subprocess.CalledProcessError:
                print("❌ 依赖安装失败，请手动安装")
                return False
        else:
            print("请手动安装缺少的包")
            return False

    return True


def setup_project():
    """设置项目"""
    print("\n📁 设置项目目录...")

    directories = ['data', 'models', 'indexdir', 'templates', 'static', 'logs', 'whoosh_index']
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"  ✅ 确保目录存在: {directory}")

    return True


def run_data_preparation():
    """运行数据准备"""
    print("\n📊 准备数据...")

    if os.path.exists('data/train_data.csv') and os.path.exists('data/test_data.csv'):
        print("  ✅ 数据已存在")
        return True

    try:
        from data_loader import SinaNewsDataLoader
        print("  🔄 下载新浪新闻数据...")
        loader = SinaNewsDataLoader()
        train_df, test_df, target_names = loader.prepare_data(use_downloaded=True)
        print(f"  ✅ 数据准备完成: {len(train_df)} 条训练数据")
        return True
    except Exception as e:
        print(f"  ❌ 数据准备失败: {e}")
        return False


def train_classification_model():
    """训练分类模型"""
    print("\n🤖 训练分类模型...")

    if os.path.exists('models/classifier.joblib') and os.path.exists('models/vectorizer.joblib'):
        print("  ✅ 模型已存在")
        return True

    try:
        from classifier_model import ChineseTextClassifier
        classifier = ChineseTextClassifier()
        accuracy = classifier.train_model(model_type='svm')
        classifier.save_model()
        print(f"  ✅ 模型训练完成! 准确率: {accuracy:.4f}")
        return True
    except Exception as e:
        print(f"  ❌ 模型训练失败: {e}")
        return False


def build_search_index():
    """构建搜索索引"""
    print("\n🔍 构建搜索索引...")

    try:
        import pandas as pd
        from search_engine import EnhancedChineseSearchEngine

        # 尝试加载数据
        try:
            train_df = pd.read_csv('data/train_data.csv', encoding='utf-8-sig')
            test_df = pd.read_csv('data/test_data.csv', encoding='utf-8-sig')
            all_data = pd.concat([train_df, test_df], ignore_index=True)
        except:
            print("  ⚠️  数据加载失败，创建测试数据")
            categories = ["体育", "财经", "房产", "家居", "教育", "科技"]
            sample_data = []
            for cat_id, cat_name in enumerate(categories):
                for i in range(10):
                    sample_data.append({
                        'text': f"{cat_name}示例文档 {i + 1}",
                        'category': cat_id,
                        'category_name': cat_name,
                        'clean_text': f"{cat_name} 示例 文档"
                    })
            all_data = pd.DataFrame(sample_data)

        searcher = EnhancedChineseSearchEngine()
        success = searcher.create_index(all_data)

        if success:
            stats = searcher.get_index_stats()
            print(f"  ✅ 索引构建完成: {stats['document_count']} 个文档")
            return True
        else:
            print("  ❌ 索引构建失败")
            return False
    except Exception as e:
        print(f"  ❌ 索引构建失败: {e}")
        return False


def create_deployment_guide():
    """创建部署指南"""
    print("\n📋 创建部署指南...")

    guide = '''# PythonAnywhere 部署指南

将以下文件上传到PythonAnywhere:
- app.py
- wsgi.py
- requirements.txt
- data/ 目录及其内容
- models/ 目录及其内容
- templates/ 目录及其内容

## 2. 创建虚拟环境
```bash
cd ~/text_classification_system
mkvirtualenv --python=/usr/bin/python3.10 venv
workon venv
pip install -r requirements.txt