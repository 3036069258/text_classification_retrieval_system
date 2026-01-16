# search_engine.py - 完整修复版本（支持单字搜索）
import os
import pandas as pd
from whoosh.index import create_in, open_dir
from whoosh.fields import Schema, TEXT, ID, NUMERIC
from whoosh.qparser import QueryParser, MultifieldParser, OrGroup
from whoosh import scoring
import re
from whoosh.analysis import Tokenizer, Token, LowercaseFilter
import jieba


class ChineseTokenizer(Tokenizer):
    """自定义中文分词器 - 支持单字"""

    def __init__(self):
        # 初始化jieba
        jieba.initialize()

    def __call__(self, text, **kwargs):
        # 使用jieba进行分词
        words = jieba.lcut(text)
        pos = 0

        for word in words:
            # 对每个分词结果，生成token
            if word.strip():  # 跳过空白字符
                token = Token()
                token.original = token.text = word
                token.pos = pos
                token.startchar = text.find(word, token.startchar if pos > 0 else 0)
                token.endchar = token.startchar + len(word)
                yield token
                pos += 1


class EnhancedChineseSearchEngine:
    def __init__(self, index_dir='indexdir'):
        self.index_dir = index_dir

        # 创建自定义分析器：中文分词器 + 小写转换
        self.analyzer = ChineseTokenizer() | LowercaseFilter()

        # 创建Schema，使用自定义分析器
        self.schema = Schema(
            id=ID(stored=True, unique=True),
            title=TEXT(stored=True, analyzer=self.analyzer),
            content=TEXT(stored=True, analyzer=self.analyzer),
            clean_content=TEXT(stored=True, analyzer=self.analyzer),
            category=NUMERIC(stored=True),
            category_name=TEXT(stored=True)
        )

        # 确保索引目录存在
        if not os.path.exists(index_dir):
            os.makedirs(index_dir)
            print(f"📁 创建索引目录: {index_dir}")

        # 初始化索引
        self.ix = self._get_or_create_index()

    def _get_or_create_index(self):
        """获取或创建索引"""
        try:
            # 检查索引目录是否为空
            if not os.listdir(self.index_dir):
                print("📭 索引目录为空，创建新索引")
                return create_in(self.index_dir, self.schema)

            # 尝试打开现有索引
            ix = open_dir(self.index_dir)
            print("✅ 成功加载现有索引")
            return ix
        except Exception as e:
            print(f"⚠️ 加载索引失败: {e}，创建新索引")
            return create_in(self.index_dir, self.schema)

    def create_index(self, data_df):
        """创建索引"""
        print("=" * 60)
        print("开始构建搜索索引...")
        print("=" * 60)

        if data_df is None or len(data_df) == 0:
            print("❌ 错误: 数据为空，无法创建索引")
            return False

        print(f"📊 准备索引 {len(data_df)} 篇文档")

        # 创建writer（这会清空现有索引）
        writer = self.ix.writer()

        added_count = 0
        for idx, row in data_df.iterrows():
            try:
                # 获取数据
                text_content = str(row.get('text', ''))
                if not text_content or text_content.strip() == '':
                    continue

                # 创建标题（使用前30个字符）
                title = text_content[:30] + "..." if len(text_content) > 30 else text_content

                # 获取类别信息
                category = int(row.get('category', 0))
                category_name = str(row.get('category_name', f"类别{category}"))

                clean_text = str(row.get('clean_text', text_content))

                # 添加文档到索引
                writer.add_document(
                    id=str(idx),
                    title=title,
                    content=text_content,
                    clean_content=clean_text,
                    category=category,
                    category_name=category_name
                )
                added_count += 1

                # 显示进度
                if added_count % 50 == 0:
                    print(f"  已添加 {added_count} 个文档...")

            except Exception as e:
                print(f"⚠️ 添加文档 {idx} 时出错: {e}")
                continue

        # 提交索引
        try:
            writer.commit()
            print("=" * 60)
            print(f"✅ 索引构建完成!")
            print(f"   成功添加 {added_count} 个文档到索引")
            print("=" * 60)
            return True
        except Exception as e:
            print(f"❌ 提交索引失败: {e}")
            import traceback
            traceback.print_exc()
            return False

    def search(self, query_text, category_filter=None, limit=20):
        """执行搜索 - 修复单字搜索和类别过滤"""
        results = []

        # 检查索引状态
        if not os.path.exists(self.index_dir) or not os.listdir(self.index_dir):
            print("❌ 索引目录为空，请先运行 create_index()")
            return results

        try:
            with self.ix.searcher(weighting=scoring.TF_IDF()) as searcher:
                # 获取索引统计
                doc_count = searcher.doc_count()
                print(f"🔍 搜索: '{query_text}', 类别过滤: {category_filter}, 索引文档数: {doc_count}")

                if doc_count == 0:
                    print("❌ 索引为空，无法搜索")
                    return results

                # 构建查询解析器，使用OR分组提高召回率
                parser = MultifieldParser(["content", "clean_content", "title"],
                                          schema=self.ix.schema,
                                          group=OrGroup)  # 使用OR分组

                # 处理单字查询 - 如果是单个中文字符，使用通配符
                original_query = query_text
                if len(query_text) == 1 and '\u4e00' <= query_text <= '\u9fff':
                    # 单个中文字符，使用通配符搜索
                    query_text = f"*{query_text}*"
                    print(f"   单字查询，转换为通配符: {query_text}")

                # 如果是常见停用词，也使用通配符
                common_stopwords = ['的', '了', '和', '是', '就', '都', '而']
                if query_text in common_stopwords:
                    query_text = f"*{query_text}*"
                    print(f"   常见词，转换为通配符: {query_text}")

                query = parser.parse(query_text)

                # 应用分类过滤器（如果提供）
                if category_filter is not None:
                    from whoosh.query import Term
                    try:
                        category_filter = int(category_filter)
                        query = query & Term("category", category_filter)
                        print(f"   应用类别过滤: {category_filter}")
                    except ValueError:
                        print(f"   警告: 无效的类别过滤值: {category_filter}")

                # 执行搜索
                search_results = searcher.search(query, limit=limit)
                print(f"📄 找到 {len(search_results)} 个结果")

                for hit in search_results:
                    results.append({
                        'id': hit['id'],
                        'title': hit['title'],
                        'content': hit['content'][:150] + "..." if len(hit['content']) > 150 else hit['content'],
                        'category': hit['category'],
                        'category_name': hit['category_name'],
                        'score': float(hit.score) if hasattr(hit.score, '__float__') else 0.0
                    })

        except Exception as e:
            print(f"❌ 搜索过程中出错: {e}")
            import traceback
            traceback.print_exc()

        return results

    def search_by_category(self, category_id, limit=20):
        """按类别搜索"""
        results = []

        try:
            with self.ix.searcher() as searcher:
                from whoosh.query import Term
                query = Term("category", int(category_id))

                search_results = searcher.search(query, limit=limit)

                for hit in search_results:
                    results.append({
                        'id': hit['id'],
                        'title': hit['title'],
                        'content': hit['content'][:150] + "..." if len(hit['content']) > 150 else hit['content'],
                        'category': hit['category'],
                        'category_name': hit['category_name']
                    })

                print(f"按类别 {category_id} 搜索，找到 {len(results)} 个结果")

        except Exception as e:
            print(f"❌ 按类别搜索失败: {e}")

        return results

    def get_index_stats(self):
        """获取索引统计信息"""
        try:
            with self.ix.searcher() as searcher:
                doc_count = searcher.doc_count()
                # 获取字段信息
                fields = list(self.ix.schema.names())

                return {
                    'document_count': doc_count,
                    'fields': fields,
                    'index_dir': self.index_dir
                }
        except Exception as e:
            print(f"获取索引统计失败: {e}")
            return {'document_count': 0, 'fields': [], 'index_dir': self.index_dir}

    def rebuild_index(self, data_df):
        """重建索引（先删除旧索引）"""
        print("🔄 开始重建索引...")

        # 关闭当前索引
        self.ix.close()

        # 删除索引目录
        import shutil
        if os.path.exists(self.index_dir):
            shutil.rmtree(self.index_dir)
            print(f"🗑️ 已删除旧索引目录: {self.index_dir}")

        # 重新创建目录和索引
        os.makedirs(self.index_dir, exist_ok=True)
        self.ix = create_in(self.index_dir, self.schema)

        # 创建新索引
        return self.create_index(data_df)


def test_search_engine():
    """测试搜索引擎功能"""
    print("🧪 测试搜索引擎修复...")

    # 加载数据
    try:
        train_df = pd.read_csv('data/train_data.csv', encoding='utf-8-sig')
        test_df = pd.read_csv('data/test_data.csv', encoding='utf-8-sig')
        all_data = pd.concat([train_df, test_df], ignore_index=True)
        print(f"✅ 成功加载数据: {len(all_data)} 篇文档")
    except Exception as e:
        print(f"❌ 数据加载失败: {e}")
        return

    # 创建搜索引擎实例
    searcher = EnhancedChineseSearchEngine()

    # 获取当前索引状态
    stats = searcher.get_index_stats()
    print(f"📊 当前索引状态: {stats['document_count']} 个文档")

    # 如果索引为空或文档很少，则重建索引
    if stats['document_count'] < 10:
        print("🔄 索引文档数不足，开始重建...")
        success = searcher.rebuild_index(all_data)
        if not success:
            print("❌ 索引重建失败")
            return

    # 测试各种搜索场景
    print("\n🔍 测试修复后的搜索功能...")
    print("=" * 60)

    test_cases = [
        ("中", "单字查询"),
        ("中国", "双字查询"),
        ("科技", "类别名词"),
        ("发展", "常见词"),
        ("的", "停用词"),
        ("人工智能", "多字词"),
        ("教育政策", "复合查询")
    ]

    for query, description in test_cases:
        print(f"\n测试: {description} - '{query}'")

        # 测试无类别过滤
        results = searcher.search(query, limit=5)
        print(f"  所有类别结果: {len(results)} 个")

        # 显示前2个结果
        if results:
            for i, result in enumerate(results[:2], 1):
                print(f"    {i}. {result['title']}")
                print(f"       类别: {result['category_name']}, 分数: {result['score']:.3f}")
        else:
            print("   无结果")

        # 测试有类别过滤（只测试前2个类别）
        for category in [0, 1]:
            cat_results = searcher.search(query, category_filter=category, limit=3)
            print(f"  类别 {category} 结果: {len(cat_results)} 个")

    print("\n" + "=" * 60)
    print("✅ 搜索测试完成")


if __name__ == "__main__":
    test_search_engine()