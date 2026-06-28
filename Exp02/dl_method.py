import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
import os

# --- 设置中文字体 ---
plt.rcParams['font.sans-serif'] = ['SimHei']  # 设置黑体
plt.rcParams['axes.unicode_minus'] = False     # 解决负号显示问题

os.makedirs('./outputs', exist_ok=True)

# 0. 配置设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"当前使用设备: {device}")

# 1. 数据预处理与加载
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)) 
])

data_path = r'D:\autumn\CS_Experiment\机器视觉_Exp2\CV_Lab2\data'
train_dataset = torchvision.datasets.CIFAR10(root=data_path, train=True, download=False, transform=transform)
test_dataset = torchvision.datasets.CIFAR10(root=data_path, train=False, download=False, transform=transform)

train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=64, shuffle=False)

# 中文类名映射
class_names = ['飞机', '汽车', '鸟', '猫', '鹿', '狗', '青蛙', '马', '船', '卡车']

# 2. 定义简单 CNN 网络结构 (保持不变)
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(32 * 8 * 8, 128)
        self.relu3 = nn.ReLU()
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = x.view(-1, 32 * 8 * 8)
        x = self.relu3(self.fc1(x))
        x = self.fc2(x)
        return x

model = SimpleCNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 4. 训练模型并记录 Loss
epochs = 30
loss_history = []

print("开始训练 CNN...")
for epoch in range(epochs):
    running_loss = 0.0
    for i, data in enumerate(train_loader, 0):
        inputs, labels = data[0].to(device), data[1].to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    
    avg_loss = running_loss / len(train_loader)
    loss_history.append(avg_loss)
    print(f"Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.4f}")

# 绘制并保存 Loss 曲线 (中文修改)
plt.figure()
plt.plot(range(1, epochs+1), loss_history, marker='o', color='b')
plt.title("CNN 训练损失曲线")
plt.xlabel("轮次 (Epoch)")
plt.ylabel("损失值 (Loss)")
plt.grid(True)
plt.savefig('./outputs/cnn_loss_curve.png')

# 5. 模型测试与指标评估
model.eval()
all_preds = []
all_targets = []
error_samples = [] 

print("正在测试集上评估...")
with torch.no_grad():
    for data in test_loader:
        inputs, labels = data[0].to(device), data[1].to(device)
        outputs = model(inputs)
        _, predicted = torch.max(outputs.data, 1)
        
        all_preds.extend(predicted.cpu().numpy())
        all_targets.extend(labels.cpu().numpy())
        
        for i in range(len(labels)):
            if predicted[i] != labels[i] and len(error_samples) < 6:
                img = inputs[i].cpu().numpy() / 2 + 0.5 
                img = np.transpose(img, (1, 2, 0))
                error_samples.append({
                    'image': img,
                    'true_label': class_names[labels[i].item()],
                    'pred_label': class_names[predicted[i].item()]
                })

# 计算指标并保存混淆矩阵 (中文修改)
cm = confusion_matrix(all_targets, all_preds)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
fig, ax = plt.subplots(figsize=(10, 8))
disp.plot(ax=ax, cmap='Reds', xticks_rotation=45)
plt.title("混淆矩阵: 深度学习 (CNN)")
plt.tight_layout()
plt.savefig('./outputs/cnn_confusion_matrix.png')

# 6. 展示并保存分类错误样本 (中文修改)
fig, axes = plt.subplots(2, 3, figsize=(10, 7))
fig.suptitle("6 个 CNN 分类错误样本展示", fontsize=16)
for idx, sample in enumerate(error_samples):
    ax = axes[idx//3, idx%3]
    ax.imshow(sample['image'])
    ax.set_title(f"真实: {sample['true_label']}\n预测: {sample['pred_label']}", color='red')
    ax.axis('off')
plt.tight_layout()
plt.savefig('./outputs/cnn_error_samples.png')

print("\n所有实验结果（含中文图表）已保存至 ./outputs 文件夹中！")