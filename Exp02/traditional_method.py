import numpy as np
import matplotlib.pyplot as plt
import torchvision
from skimage.feature import hog
from skimage.color import rgb2gray
from sklearn.svm import LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
import os

# --- 设置中文字体 ---
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False     # 用来正常显示负号

# 1. 配置路径
os.makedirs('./outputs', exist_ok=True)
data_path = r'D:\autumn\CS_Experiment\机器视觉_Exp2\CV_Lab2\data'

# 2. 加载数据集
print("正在加载数据集...")
train_dataset = torchvision.datasets.CIFAR10(root=data_path, train=True, download=False)
test_dataset = torchvision.datasets.CIFAR10(root=data_path, train=False, download=False)

# 截取子集用于快速实验
X_train_raw, y_train = train_dataset.data[:5000], np.array(train_dataset.targets)[:5000]
X_test_raw, y_test = test_dataset.data[:1000], np.array(test_dataset.targets)[:1000]

# 3. 特征提取工具
def extract_hog_features(images):
    features = [hog(rgb2gray(img), orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2)) for img in images]
    return np.array(features)

def extract_color_histogram(images):
    features = []
    for img in images:
        hist_r, _ = np.histogram(img[:,:,0], bins=8, range=(0, 256))
        hist_g, _ = np.histogram(img[:,:,1], bins=8, range=(0, 256))
        hist_b, _ = np.histogram(img[:,:,2], bins=8, range=(0, 256))
        features.append(np.concatenate([hist_r, hist_g, hist_b]))
    return np.array(features)

print("正在提取 HOG 特征...")
X_train_hog, X_test_hog = extract_hog_features(X_train_raw), extract_hog_features(X_test_raw)
print("正在提取颜色直方图特征...")
X_train_color, X_test_color = extract_color_histogram(X_train_raw), extract_color_histogram(X_test_raw)
print("正在拼接 HOG 与颜色直方图特征...")
X_train_combined = np.concatenate((X_train_hog, X_train_color), axis=1)
X_test_combined = np.concatenate((X_test_hog, X_test_color), axis=1)

# 4. 执行多方案对比 (名称已改为中文)
pipelines = {
    "HOG + 支持向量机": (X_train_hog, X_test_hog, LinearSVC(max_iter=3000, dual=False)),
    "颜色直方图 + KNN": (X_train_color, X_test_color, KNeighborsClassifier(n_neighbors=5)),
    "HOG+颜色直方图 + 支持向量机": (X_train_combined, X_test_combined, LinearSVC(max_iter=3000, dual=False))
}

results = {}
for name, (X_tr, X_te, clf) in pipelines.items():
    print(f"正在训练 {name}...")
    clf.fit(X_tr, y_train)
    y_pred = clf.predict(X_te)
    
    results[name] = {'Acc': accuracy_score(y_test, y_pred), 'F1': f1_score(y_test, y_pred, average='macro')}
    
    # 保存混淆矩阵 (以HOG+SVM为主矩阵)
    if name == "HOG + 支持向量机":
        cm = confusion_matrix(y_test, y_pred)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        fig, ax = plt.subplots(figsize=(8, 6))
        disp.plot(ax=ax, cmap='Blues')
        plt.title("混淆矩阵: HOG + 支持向量机")
        plt.savefig('./outputs/传统方法混淆矩阵.png')

# 5. 生成对比柱状图
labels = list(results.keys())
accs = [results[k]['Acc'] for k in labels]
f1s = [results[k]['F1'] for k in labels]

fig, ax = plt.subplots(figsize=(7, 5))
x = np.arange(len(labels))
ax.bar(x - 0.15, accs, 0.25, label='准确率', color='skyblue')
ax.bar(x + 0.15, f1s, 0.25, label='宏平均F1分数', color='salmon')
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.legend()
plt.title('传统方法性能对比')
plt.savefig('./outputs/传统方法对比柱状图.png')
print("所有实验结果已保存至 ./outputs/ 文件夹。")