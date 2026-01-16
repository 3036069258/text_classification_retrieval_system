# debug_index.py
import os
import sys
import pandas as pd
from whoosh.index import open_dir
from whoosh.qparser import QueryParser


def debug_index_and_search():
    print("=" * 50)
    print("索引与搜索诊断工具")
    print("=" * 50)

    # --- 1. 检查数据源 ---
    data_path = "data/train_data.csv"
    print(f"[1] 检查数据文件: {data_path}")
    if not os.path.exists(data_path):
        print(f"   ❌ 错误: 文件不存在！")
        return
    else:
        try:
            df = pd.read_csv(data_path, encoding='utf-8-sig')
            print(f"   ✅ 文件存在，共有 {len(df)} 行数据")
            if len(df) > 0:
                print(f"      列名: {list(df.columns)}")
                print(f"      前3行文本示例:")
                for i in range(min(3, len(df))):
                    # 显示前50个字符
                    text_preview = str(df.iloc[i].get('text', ''))[:50]
                    print(f"        行{i}: '{text_preview}...'")
            else:
                print("   ⚠️  警告: 数据框为空（0行）！")
        except Exception as e:
            print(f"   ❌ 读取CSV文件失败: {e}")
            return

    # --- 2. 检查索引并统计 ---
    index_dir = "indexdir"
    print(f"\n[2] 检查索引目录: {index_dir}")
    if not os.path.exists(index_dir):
        print("   ❌ 错误: 索引目录不存在！")
        return
    if not os.listdir(index_dir):
        print("   ❌ 错误: 索引目录为空！")
        return

    print("   ✅ 索引目录存在且非空")
    try:
        ix = open_dir(index_dir)
        print(f"   ✅ 成功打开索引")

        # 关键：获取索引中的文档数量
        with ix.searcher() as searcher:
            doc_count = searcher.doc_count()
        print(f"   ℹ️  索引中包含的文档总数: {doc_count}")

        if doc_count == 0:
            print("   ❌ 致命问题: 索引中确实有0个文档！")
            print("      原因: 虽然索引文件存在，但构建时没有添加任何文档。")
            print("      解决方案: 需要重新运行 search_engine.py，并确保它能正确读取 data/train_data.csv")
        else:
            print(f"   ✅ 索引文档数正常 ({doc_count} 个)，问题可能出在搜索查询上。")

    except Exception as e:
        print(f"   ❌ 打开索引失败: {e}")
        return

    # --- 3. 执行一个最宽松的搜索测试 ---
    print(f"\n[3] 执行搜索测试...")
    try:
        ix = open_dir(index_dir)
        with ix.searcher() as searcher:
            # 测试1: 搜索一个极常见的字
            test_query = "的"
            print(f"   测试查询1: '{test_query}' (最常用的中文词)")
            parser = QueryParser("content", ix.schema)  # 注意：这里字段名是 'content'，需与您构建时一致
            query = parser.parse(test_query)
            results = searcher.search(query, limit=5)
            print(f"      结果数: {len(results)}")

            if len(results) > 0:
                print("      ✅ 成功找到文档！问题可能在于之前的查询词太生僻。")
                for i, hit in enumerate(results[:2]):
                    content_preview = hit.get("content", "")[:80]
                    print(f"      文档{i + 1}预览: {content_preview}...")
            else:
                print("      ❌ 连 '的' 都搜不到！")
                print("      可能原因:")
                print("        A) 索引字段名不匹配 (构建时用 'text'，搜索时用 'content' 或反之)")
                print("        B) 索引构建时使用了不同的分词器")
                print("        C) 数据本身是乱码或英文，不包含中文词汇")

            # 测试2: 尝试匹配所有文档
            print(f"\n   测试查询2: '*' (匹配所有)")
            query_all = parser.parse("*")
            results_all = searcher.search(query_all, limit=3)
            print(f"      结果数: {len(results_all)} (限制显示3个)")
            if len(results_all) > 0:
                print("      ✅ 通配符搜索成功，索引内确实有文档。")
    except Exception as e:
        print(f"   ❌ 搜索测试过程中出错: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    debug_index_and_search()