# app.py - PythonAnywhere适配版本
import os
import sys
from pathlib import Path
from flask import Flask, render_template, request, jsonify

# --- 关键修改1：添加路径处理 ---
# 获取当前文件的绝对路径
BASE_DIR = Path(__file__).parent.absolute()

# 确保Python能找到当前目录
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

# 检测是否为PythonAnywhere环境
IS_PYTHONANYWHERE = 'PYTHONANYWHERE_DOMAIN' in os.environ


# --- 关键修改2：创建必要的目录 ---
def create_directories():
    """创建项目所需目录"""
    directories = [
        BASE_DIR / 'templates',
        BASE_DIR / 'static',
        BASE_DIR / 'data',
        BASE_DIR / 'models',
        BASE_DIR / 'indexdir',
        BASE_DIR / 'whoosh_index',
        BASE_DIR / 'logs'
    ]

    for directory in directories:
        directory.mkdir(exist_ok=True)
        if IS_PYTHONANYWHERE:
            print(f"✅ 确保目录存在: {directory}")


create_directories()

# --- 关键修改3：Flask应用初始化 ---
app = Flask(__name__,
            template_folder=str(BASE_DIR / 'templates'),
            static_folder=str(BASE_DIR / 'static'))

# --- 关键修改4：延迟导入避免初始化问题 ---
# 注意：这里将系统初始化移到函数内部，避免导入错误
system = None


def init_system():
    """初始化系统组件"""
    global system
    try:
        from integrated_system import ChineseIntegratedSystem
        system = ChineseIntegratedSystem()
        print("✅ 系统组件初始化完成")
        return True
    except Exception as e:
        print(f"❌ 系统初始化失败: {e}")
        # 在PythonAnywhere上打印更详细的错误
        import traceback
        traceback.print_exc()
        return False


# --- 关键修改5：添加健康检查路由 ---
@app.route('/health')
def health_check():
    """健康检查端点"""
    return jsonify({
        'status': 'healthy',
        'service': '中文文本分类与检索系统',
        'pythonanywhere': IS_PYTHONANYWHERE,
        'python_version': sys.version.split()[0]
    })


# --- 关键修改6：其他路由保持不变但添加错误处理 ---
@app.route('/')
def index():
    """主页"""
    if system is None:
        success = init_system()
        if not success:
            return render_template('error.html',
                                   message="系统初始化失败，请检查日志")

    try:
        categories = system.get_categories()
        return render_template('index.html', categories=enumerate(categories))
    except Exception as e:
        print(f"首页错误: {e}")
        return render_template('error.html', message=f"系统错误: {str(e)}")


@app.route('/search', methods=['POST'])
def search():
    """搜索接口"""
    if system is None:
        init_system()

    query = request.form.get('query', '').strip()
    category_filter = request.form.get('category_filter', '').strip()
    use_classification = request.form.get('use_classification', 'true') == 'true'

    if not query:
        return jsonify({'error': '请输入查询内容'})

    # 处理类别过滤器
    cat_filter = None
    if category_filter and category_filter != 'all' and category_filter != '':
        try:
            cat_filter = int(category_filter)
        except ValueError:
            pass

    # 执行搜索
    try:
        results = system.process_query(
            query,
            use_classification=use_classification,
            category_filter=cat_filter
        )
        return jsonify(results)
    except Exception as e:
        print(f"搜索错误: {e}")
        return jsonify({'error': str(e)})


@app.route('/category/<int:category_id>')
def category_search(category_id):
    """按类别搜索"""
    if system is None:
        init_system()

    try:
        results = system.search_by_category_only(category_id, limit=50)
        categories = system.get_categories()

        if 0 <= category_id < len(categories):
            category_name = categories[category_id]
        else:
            category_name = f"类别 {category_id}"

        return jsonify({
            'category_id': category_id,
            'category_name': category_name,
            'results': results
        })
    except Exception as e:
        print(f"类别搜索错误: {e}")
        return jsonify({'error': str(e)})


@app.route('/api/categories')
def get_categories():
    """获取类别列表"""
    if system is None:
        init_system()

    try:
        categories = system.get_categories()
        return jsonify({'categories': categories})
    except Exception as e:
        print(f"获取类别错误: {e}")
        return jsonify({'categories': []})


@app.route('/api/stats')
def get_stats():
    """获取系统统计信息"""
    if system is None:
        init_system()

    try:
        stats = system.get_system_stats()
        return jsonify(stats)
    except Exception as e:
        print(f"获取统计错误: {e}")
        return jsonify({
            'error': str(e),
            'categories_count': 0,
            'index_docs': 0,
            'status': 'error'
        })


# --- 关键修改7：启动逻辑 ---
if __name__ == '__main__':
    print("=" * 60)
    print("中文文本分类与检索系统 - PythonAnywhere适配版")
    print("=" * 60)

    # 初始化系统
    init_system()

    if IS_PYTHONANYWHERE:
        print("🌐 运行在PythonAnywhere环境")
        print("📁 项目路径:", BASE_DIR)
        print("💡 提示: 在PythonAnywhere上通过Web界面配置WSGI")
    else:
        print("💻 本地开发环境")
        print("访问: http://localhost:5000")
        print("按 Ctrl+C 停止服务器")
        print("=" * 60)

        # 只在本地运行开发服务器
        app.run(debug=True, port=5000, use_reloader=False)