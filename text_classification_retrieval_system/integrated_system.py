# integrated_system.py - 完整修复版本（Gradio兼容）
import os
import sys
from pathlib import Path

# 添加路径处理（确保Gradio环境能找到文件）
BASE_DIR = Path(__file__).parent.absolute()
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
# integrated_system.py - 完整修复版本
import joblib
import pickle
from classifier_model import ChineseTextClassifier
from search_engine import EnhancedChineseSearchEngine  # 更新导入


class ChineseIntegratedSystem:
    def __init__(self):
        self.classifier = ChineseTextClassifier()
        self.searcher = EnhancedChineseSearchEngine()  # 使用新的搜索引擎

        # 加载模型
        print("🔧 正在初始化中文集成系统...")
        print("1. 加载分类模型...")

        try:
            success = self.classifier.load_model()
            if success:
                print("   ✅ 分类模型加载成功")
            else:
                print("   ⚠️ 分类模型加载失败，将以检索模式运行")
                print("   提示: 请先运行 python classifier_model.py 训练模型")
        except Exception as e:
            print(f"   ❌ 分类模型加载异常: {e}")

        print("2. 初始化搜索引擎...")
        try:
            stats = self.searcher.get_index_stats()
            print(f"   ✅ 搜索引擎初始化成功")
            print(f"      索引文档数: {stats['document_count']}")
        except Exception as e:
            print(f"   ❌ 搜索引擎初始化失败: {e}")

        print("3. 加载类别信息...")
        self.categories = self._load_categories()
        print(f"   ✅ 加载 {len(self.categories)} 个类别")

        print("🎉 中文集成系统初始化完成!")

    def _load_categories(self):
        """加载类别信息"""
        try:
            # 首先尝试从分类器获取
            if self.classifier.target_names is not None:
                return self.classifier.target_names

            # 如果分类器没有，尝试从文件读取
            with open('data/target_names.pkl', 'rb') as f:
                categories = pickle.load(f)
                return categories
        except Exception as e:
            print(f"⚠️ 加载类别信息失败: {e}")
            # 返回默认类别
            return ["体育", "财经", "房产", "家居", "教育", "科技"]

    def process_query(self, query_text, use_classification=True, category_filter=None):
        """处理查询：分类 -> 检索（修复版本）"""
        results = {
            'query': query_text,
            'classification_result': None,
            'search_results': [],
            'status': 'success'
        }

        print(f"\n📝 处理查询: '{query_text}'")
        print(f"   使用分类: {use_classification}, 类别过滤: {category_filter}")

        # 步骤1: 分类（如果启用且模型已加载）
        if use_classification and self.classifier.classifier is not None:
            try:
                classification = self.classifier.predict_category(query_text)
                results['classification_result'] = classification

                print(f"   🏷️ 分类结果: {classification['category_name']}")

                # 使用预测的类别作为过滤器（如果未指定其他过滤器）
                if category_filter is None:
                    category_filter = classification['category']
                    print(f"   自动应用类别过滤: {category_filter}")
            except Exception as e:
                print(f"   ⚠️ 分类失败: {e}")
                results['classification_result'] = None
        else:
            print("   ⚙️ 跳过分类（未启用或模型未加载）")

        # 步骤2: 检索
        try:
            search_results = self.searcher.search(query_text, category_filter=category_filter)
            results['search_results'] = search_results

            print(f"   🔍 检索结果: {len(search_results)} 个")

            if len(search_results) == 0:
                # 如果没有结果，尝试放宽搜索条件
                print("   ⚠️ 无结果，尝试放宽搜索条件...")

                # 尝试无类别过滤
                if category_filter is not None:
                    print(f"   尝试移除类别过滤...")
                    search_results = self.searcher.search(query_text, category_filter=None)
                    results['search_results'] = search_results
                    print(f"   放宽后结果: {len(search_results)} 个")

        except Exception as e:
            print(f"   ❌ 检索失败: {e}")
            results['search_results'] = []
            results['status'] = f'检索失败: {str(e)}'

        return results

    def get_categories(self):
        """获取所有类别"""
        return self.categories

    def search_by_category_only(self, category_id, limit=20):
        """仅按类别检索"""
        try:
            results = self.searcher.search_by_category(category_id, limit=limit)

            # 获取类别名称
            category_name = "未知类别"
            if 0 <= category_id < len(self.categories):
                category_name = self.categories[category_id]

            print(f"📂 按类别检索: {category_name} (ID: {category_id}), 找到 {len(results)} 个结果")

            return results
        except Exception as e:
            print(f"❌ 按类别检索失败: {e}")
            return []

    def get_system_stats(self):
        """获取系统统计信息"""
        try:
            stats = self.searcher.get_index_stats()

            return {
                'categories_count': len(self.categories),
                'index_docs': stats['document_count'],
                'has_classifier': self.classifier.classifier is not None,
                'has_vectorizer': self.classifier.vectorizer is not None,
                'status': 'healthy'
            }
        except Exception as e:
            return {
                'error': str(e),
                'status': 'error'
            }


if __name__ == "__main__":
    # 测试集成系统
    print("🧪 测试集成系统...")

    system = ChineseIntegratedSystem()

    # 获取系统统计
    stats = system.get_system_stats()
    print(f"\n📊 系统统计:")
    print(f"   类别数量: {stats['categories_count']}")
    print(f"   索引文档: {stats['index_docs']}")
    print(f"   分类器状态: {'已加载' if stats['has_classifier'] else '未加载'}")

    # 测试查询
    test_queries = [
        "科技发展",
        "中国",
        "中",
        "教育政策"
    ]

    for query in test_queries:
        print(f"\n{'=' * 50}")
        print(f"测试查询: '{query}'")
        print('=' * 50)

        result = system.process_query(query, use_classification=True)

        if result['classification_result']:
            cls = result['classification_result']
            print(f"📋 分类结果: {cls['category_name']}")
            if cls['confidence']:
                print(f"   置信度: {cls['confidence']:.3f}")

        print(f"🔍 检索结果 ({len(result['search_results'])} 个):")

        if result['search_results']:
            for i, item in enumerate(result['search_results'][:3], 1):
                print(f"{i}. {item['title']}")
                print(f"   类别: {item['category_name']}")
                print(f"   相关度: {item['score']:.3f}")
                if len(item['content']) > 50:
                    print(f"   内容: {item['content'][:50]}...")
                else:
                    print(f"   内容: {item['content']}")
                print()
        else:
            print("   无检索结果")

    print("\n✅ 集成系统测试完成")