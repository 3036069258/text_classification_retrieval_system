# classifier_model.py - 中文版本
import pandas as pd
import numpy as np
import pickle
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import os
import jieba
import re


class ChineseTextClassifier:
    def __init__(self):
        self.vectorizer = None
        self.classifier = None
        self.target_names = None
        # 中文停用词
        self.stopwords = set([
            '的', '了', '和', '是', '就', '都', '而', '及', '与', '在', '这', '那', '你', '我', '他'
        ])

    def load_data(self):
        """加载数据"""
        try:
            train_df = pd.read_csv('data/train_data.csv', encoding='utf-8-sig')
            test_df = pd.read_csv('data/test_data.csv', encoding='utf-8-sig')

            with open('data/target_names.pkl', 'rb') as f:
                self.target_names = pickle.load(f)

            print(f"数据加载成功: {len(train_df)} 条训练数据, {len(test_df)} 条测试数据")
            return train_df, test_df
        except Exception as e:
            print(f"数据加载错误: {e}")
            return None, None

    def clean_chinese_text(self, text):
        """清洗中文文本（与data_loader保持一致）"""
        if not isinstance(text, str):
            return ""

        # 去除特殊字符、数字和英文
        text = re.sub(r'[^\u4e00-\u9fa5]', ' ', text)

        # 分词
        words = jieba.lcut(text)

        # 去除停用词和单个字
        words = [word for word in words if word not in self.stopwords and len(word) > 1]

        return ' '.join(words)

    def train_model(self, model_type='svm'):
        """训练分类模型"""
        # 加载数据
        train_df, test_df = self.load_data()
        if train_df is None:
            print("无法加载数据")
            return 0.0

        print("正在提取TF-IDF特征...")
        # 注意：中文需要不同的token pattern
        self.vectorizer = TfidfVectorizer(
            max_features=3000,  # 中文特征可以少一些
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.8,
            token_pattern=r'(?u)\b\w+\b'  # 修改token pattern
        )

        X_train = self.vectorizer.fit_transform(train_df['clean_text'])
        X_test = self.vectorizer.transform(test_df['clean_text'])

        y_train = train_df['category']
        y_test = test_df['category']

        # 选择并训练模型
        print(f"正在训练{model_type}分类器...")

        if model_type == 'svm':
            self.classifier = LinearSVC(
                C=1.0,
                random_state=42,
                max_iter=5000
            )
        elif model_type == 'naive_bayes':
            self.classifier = MultinomialNB(alpha=0.1)
        elif model_type == 'random_forest':
            self.classifier = RandomForestClassifier(
                n_estimators=100,
                random_state=42
            )
        else:
            raise ValueError(f"未知模型类型: {model_type}")

        # 训练模型
        self.classifier.fit(X_train, y_train)

        # 评估模型
        y_pred = self.classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)

        print(f"\n模型评估结果:")
        print(f"准确率: {accuracy:.4f}")
        print("\n分类报告:")
        print(classification_report(y_test, y_pred, target_names=self.target_names))

        # 显示一些预测示例
        print("\n预测示例:")
        test_samples = test_df.head(3)
        for idx, row in test_samples.iterrows():
            prediction = self.predict_category(row['text'])
            print(f"文本: {row['text'][:30]}...")
            print(f"真实类别: {row['category_name']}")
            print(f"预测类别: {prediction['category_name']}")
            print("-" * 40)

        return accuracy

    def predict_category(self, text):
        """预测文本类别"""
        if self.vectorizer is None or self.classifier is None:
            raise ValueError("模型未训练，请先调用train_model()")

        # 清理文本
        clean_text = self.clean_chinese_text(text)

        # 向量化
        X = self.vectorizer.transform([clean_text])

        # 预测
        pred = self.classifier.predict(X)[0]
        if hasattr(self.classifier, 'predict_proba'):
            proba = self.classifier.predict_proba(X)[0]
            confidence = proba[pred]
        else:
            confidence = None

        return {
            'category': int(pred),
            'category_name': self.target_names[pred] if self.target_names else str(pred),
            'confidence': confidence
        }

    def save_model(self):
        """保存模型"""
        os.makedirs('models', exist_ok=True)

        joblib.dump(self.vectorizer, 'models/vectorizer.joblib')
        joblib.dump(self.classifier, 'models/classifier.joblib')

        print("模型已保存到models目录!")

    def load_model(self):
        """加载模型"""
        try:
            self.vectorizer = joblib.load('models/vectorizer.joblib')
            self.classifier = joblib.load('models/classifier.joblib')

            with open('data/target_names.pkl', 'rb') as f:
                self.target_names = pickle.load(f)

            print("模型已加载!")
            return True
        except Exception as e:
            print(f"模型加载失败: {e}")
            return False


if __name__ == "__main__":
    # 训练分类器
    classifier = ChineseTextClassifier()
    accuracy = classifier.train_model(model_type='svm')

    # 保存模型
    classifier.save_model()

    # 测试预测
    test_texts = [
        "人工智能技术快速发展",
        "中国女篮获得亚洲杯冠军",
        "央行宣布降准0.25个百分点"
    ]

    for text in test_texts:
        result = classifier.predict_category(text)
        print(f"测试预测: '{text}'")
        print(f"预测类别: {result['category_name']} (ID: {result['category']})")
        if result['confidence']:
            print(f"置信度: {result['confidence']:.3f}")
        print()