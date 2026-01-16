# data_loader.py - 新浪新闻数据集版本
import os
import requests
import pandas as pd
from sklearn.model_selection import train_test_split
import re
import jieba
import pickle


class SinaNewsDataLoader:
    def __init__(self):
        # 初始化jieba分词
        jieba.initialize()

        # 中文停用词
        self.stopwords = set([
            '的', '了', '和', '是', '就', '都', '而', '及', '与', '在', '这', '那', '你', '我', '他',
            '她', '它', '我们', '你们', '他们', '她们', '它们', '这', '那', '这些', '那些',
            '啊', '哦', '嗯', '吧', '呢', '吗', '呀', '啦', '哇', '哈', '唉', '也', '又',
            '或', '且', '并', '而', '虽然', '但是', '因为', '所以', '如果', '那么',
            '有', '没有', '可以', '可能', '会', '不会', '要', '不要'
        ])

    def download_sina_news(self):
        """从GitHub下载新浪新闻数据集"""
        print("正在下载新浪新闻数据集...")

        # 数据集URL（新浪新闻6分类）
        url = "https://raw.githubusercontent.com/leokongwq/News-Classification/master/data/train.txt"

        try:
            response = requests.get(url, timeout=60)
            response.encoding = 'utf-8'
            data = response.text
            print("数据集下载成功!")
            return data
        except Exception as e:
            print(f"下载失败: {e}")
            return None

    def parse_sina_data(self, data):
        """解析新浪新闻数据"""
        if not data:
            return None

        print("正在解析数据...")
        documents = []
        labels = []
        label_map = {}
        label_counter = 0

        for line in data.split('\n'):
            line = line.strip()
            if line:
                parts = line.split('\t')
                if len(parts) >= 2:
                    label = parts[0].strip()
                    text = parts[1].strip()

                    # 映射标签到数字
                    if label not in label_map:
                        label_map[label] = label_counter
                        label_counter += 1

                    documents.append(text)
                    labels.append(label_map[label])

        # 创建反向标签映射
        reverse_label_map = {v: k for k, v in label_map.items()}

        return documents, labels, reverse_label_map

    def clean_chinese_text(self, text):
        """清洗中文文本"""
        if not isinstance(text, str):
            return ""

        # 去除特殊字符、数字和英文
        text = re.sub(r'[^\u4e00-\u9fa5]', ' ', text)

        # 分词
        words = jieba.lcut(text)

        # 去除停用词和单个字
        words = [word for word in words if word not in self.stopwords and len(word) > 1]

        return ' '.join(words)

    def create_fallback_data(self):
        """创建备用数据（如果下载失败）"""
        print("创建备用数据集...")

        # 新浪新闻的6个主要类别
        categories = {
            0: "体育",
            1: "财经",
            2: "房产",
            3: "家居",
            4: "教育",
            5: "科技"
        }

        # 每个类别的示例新闻
        sample_news = {
            0: [
                "中国女篮在亚洲杯上战胜日本队获得冠军，队员表现出色。",
                "中超联赛第25轮，上海海港主场战胜北京国安，继续保持领先。",
                "中国游泳队在世锦赛上获得多枚金牌，创造了新的亚洲纪录。",
                "乒乓球世界锦标赛在成都举行，中国队包揽了全部五个项目的金牌。",
                "马拉松比赛在北京举行，吸引了来自世界各地的上万名选手参加。",
                "中国体操队在世锦赛上表现出色，获得了团体和个人多项奖牌。",
                "羽毛球全英公开赛上，中国选手获得了男女单打和双打的多项冠军。",
                "冬奥会滑雪项目，中国运动员在自由式滑雪空中技巧上获得金牌。",
                "中国田径队在短跑项目上取得突破，进入了世界级水平。",
                "篮球CBA联赛进入季后赛阶段，各队竞争激烈。"
            ],
            1: [
                "中国股市今日大幅上涨，上证指数突破3300点大关。",
                "人民币汇率保持稳定，对美元汇率在7.2左右波动。",
                "央行宣布降准0.25个百分点，释放长期资金约5000亿元。",
                "新能源汽车销量持续增长，前8个月同比增长超过40%。",
                "房地产市场政策优化，支持刚性和改善性住房需求。",
                "中国外贸进出口保持增长，对一带一路国家出口增长较快。",
                "消费市场持续恢复，社会消费品零售总额同比增长7.5%。",
                "数字经济规模持续扩大，占GDP比重不断提升。",
                "银行理财产品净值回升，投资者信心逐步恢复。",
                "保险业数字化转型加快，服务实体经济能力增强。"
            ],
            2: [
                "北京房地产市场逐步回暖，二手房成交量有所上升。",
                "上海推出人才安居政策，符合条件的人才可享受购房优惠。",
                "深圳加大保障性住房建设力度，计划今年建设筹集8万套。",
                "广州调整限购政策，部分区域取消限购限制。",
                "杭州房地产市场平稳发展，新建商品住宅价格微涨。",
                "成都推出购房补贴政策，促进房地产市场健康发展。",
                "武汉加大老旧小区改造力度，改善居民居住环境。",
                "重庆房地产市场供需基本平衡，价格保持稳定。",
                "南京优化土地供应政策，稳定房地产市场预期。",
                "苏州推出公积金贷款新政，支持职工购房需求。"
            ],
            3: [
                "智能家居产品受到消费者欢迎，市场规模持续扩大。",
                "家装行业推出绿色环保材料，满足消费者健康需求。",
                "家具市场出现新趋势，定制家具成为主流选择。",
                "厨房电器智能化升级，提升烹饪体验和效率。",
                "卫浴产品设计更加人性化，注重舒适和节能。",
                "家纺产品注重品质和设计，满足不同消费者需求。",
                "室内设计趋向简约风格，强调功能性和舒适性。",
                "家居照明智能化控制，创造不同的居家氛围。",
                "家用电器节能环保，减少能源消耗和碳排放。",
                "家居收纳产品创新设计，提高空间利用效率。"
            ],
            4: [
                "全国高考改革稳步推进，注重学生综合素质评价。",
                "职业教育法修订实施，推动职业教育高质量发展。",
                "中小学加强心理健康教育，促进学生身心健康发展。",
                "高等教育优化专业设置，培养社会急需人才。",
                "学前教育资源持续扩大，普惠性幼儿园覆盖率提高。",
                "在线教育规范发展，保障教育质量和学生权益。",
                "教师队伍建设加强，提高教师待遇和专业水平。",
                "教育信息化推进，建设智慧校园和数字教育资源。",
                "教育公平不断促进，缩小城乡和区域教育差距。",
                "终身学习体系建设，满足人民群众学习需求。"
            ],
            5: [
                "人工智能技术快速发展，在多个领域得到应用。",
                "5G网络建设持续推进，用户规模超过6亿。",
                "云计算市场规模扩大，企业上云步伐加快。",
                "大数据技术应用深入，提升政府和企业决策效率。",
                "区块链技术探索应用，在金融和政务领域取得进展。",
                "量子计算研究取得突破，达到国际先进水平。",
                "新能源汽车技术进步，续航里程和安全性能提升。",
                "生物医药研发创新，多个新药获批上市。",
                "航空航天技术发展，空间站建设取得重要进展。",
                "智能制造推进，提高工业生产效率和产品质量。"
            ]
        }

        documents = []
        labels = []

        for category_id, texts in sample_news.items():
            for text in texts:
                documents.append(text)
                labels.append(category_id)

        return documents, labels, categories

    def prepare_data(self, use_downloaded=True):
        """准备数据"""
        data = None

        if use_downloaded:
            data = self.download_sina_news()

        if data:
            documents, labels, label_map = self.parse_sina_data(data)
            if not documents:
                print("解析下载数据失败，使用备用数据")
                documents, labels, label_map = self.create_fallback_data()
        else:
            print("下载失败，使用备用数据")
            documents, labels, label_map = self.create_fallback_data()

        # 创建DataFrame
        df = pd.DataFrame({
            'text': documents,
            'category': labels,
            'category_name': [label_map[l] for l in labels]
        })

        # 清理文本
        print("正在清洗和分词...")
        df['clean_text'] = df['text'].apply(self.clean_chinese_text)

        # 划分训练集和测试集
        train_df, test_df = train_test_split(
            df,
            test_size=0.2,
            random_state=42,
            stratify=df['category']
        )

        # 获取类别名称列表
        target_names = [label_map[i] for i in sorted(label_map.keys())]

        print(f"\n数据集统计:")
        print(f"总文档数: {len(df)}")
        print(f"训练集大小: {len(train_df)}")
        print(f"测试集大小: {len(test_df)}")
        print(f"类别数量: {len(target_names)}")
        print(f"类别: {target_names}")

        return train_df, test_df, target_names


def main():
    """主函数"""
    print("=" * 60)
    print("新浪新闻数据准备脚本")
    print("=" * 60)

    loader = SinaNewsDataLoader()
    train_df, test_df, target_names = loader.prepare_data(use_downloaded=True)

    # 保存数据
    os.makedirs('data', exist_ok=True)
    train_df.to_csv('data/train_data.csv', index=False, encoding='utf-8-sig')
    test_df.to_csv('data/test_data.csv', index=False, encoding='utf-8-sig')

    with open('data/target_names.pkl', 'wb') as f:
        pickle.dump(target_names, f)

    print(f"\n数据已保存到data目录:")
    print(f"- train_data.csv: {len(train_df)} 条训练数据")
    print(f"- test_data.csv: {len(test_df)} 条测试数据")
    print(f"- target_names.pkl: {len(target_names)} 个类别")

    # 显示示例
    print("\n数据示例:")
    print(train_df[['text', 'category_name']].head())


if __name__ == "__main__":
    main()