import torch
import torchvision
import torchvision.transforms as T
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import os
import glob

# 解决 OMP 报错: Initializing libomp.dll, but found libiomp5md.dll already initialized.
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

# --- 设置中文字体 ---
plt.rcParams['font.sans-serif'] = ['SimHei']  # 正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False     # 正常显示负号

# COCO 数据集类别字典 (COCO 2017)
COCO_INSTANCE_CATEGORY_NAMES = [
    '__background__', 'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus',
    'train', 'truck', 'boat', 'traffic light', 'fire hydrant', 'N/A', 'stop sign',
    'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
    'elephant', 'bear', 'zebra', 'giraffe', 'N/A', 'backpack', 'umbrella', 'N/A', 'N/A',
    'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
    'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
    'bottle', 'N/A', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl',
    'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza',
    'donut', 'cake', 'chair', 'couch', 'potted plant', 'bed', 'N/A', 'dining table',
    'N/A', 'N/A', 'toilet', 'N/A', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone',
    'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'N/A', 'book',
    'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
]

# 配置路径
base_dir = r'D:\autumn\CS_Experiment\机器视觉_Exp2\CV_Lab2\2.3'
os.makedirs(os.path.join(base_dir, 'outputs'), exist_ok=True)
images_dir = os.path.join(base_dir, 'coco128', 'images', 'train2017')

# 1. 准备模型
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"正在加载 Faster R-CNN 模型，使用设备: {device}...")
# 初始化模型时设定极宽松的阈值，以便我们可以拿到大量的原始预测框，然后在外部手动过滤演示
model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
    pretrained=True, 
    box_score_thresh=0.01, 
    box_nms_thresh=0.99
)
model.to(device)
model.eval()

# 2. 图像预处理
transform = T.Compose([T.ToTensor()])

# 从文件夹中选取 3 张图片
all_images = glob.glob(os.path.join(images_dir, '*.jpg'))
# 挑选特定图片或者随机选3张。这里我们通过查看 coco128 的前几个文件挑选比较有代表性的
selected_images = all_images[:3] 

def detect_and_visualize(img_path, score_threshold, iou_threshold, config_name, ax):
    """
    对图像进行检测推理，应用自定义阈值过滤，并绘制结果
    """
    image = Image.open(img_path).convert("RGB")
    img_tensor = transform(image).to(device)

    with torch.no_grad():
        prediction = model([img_tensor])[0]
        
    boxes = prediction['boxes']
    labels = prediction['labels']
    scores = prediction['scores']
    
    # --- 1. 置信度阈值过滤 (Confidence Threshold) ---
    keep_score = scores > score_threshold
    boxes = boxes[keep_score]
    labels = labels[keep_score]
    scores = scores[keep_score]
    
    # --- 2. NMS 过滤 (Non-Maximum Suppression) ---
    # 根据 IoU 阈值消除重复检测框
    keep_nms = torchvision.ops.nms(boxes, scores, iou_threshold)
    boxes = boxes[keep_nms]
    labels = labels[keep_nms]
    scores = scores[keep_nms]

    # --- 可视化 ---
    ax.imshow(image)
    ax.axis('off')
    title = f"{config_name}\nScore>{score_threshold}, NMS<{iou_threshold}\n共检测到: {len(boxes)} 个目标"
    ax.set_title(title, fontsize=12)

    colors = plt.cm.get_cmap('hsv', len(COCO_INSTANCE_CATEGORY_NAMES))
    
    for i in range(len(boxes)):
        box = boxes[i].cpu().numpy()
        label_id = labels[i].item()
        score = scores[i].item()
        
        # 类别名称
        class_name = COCO_INSTANCE_CATEGORY_NAMES[label_id]
        color = colors(label_id)
        
        # 绘制 bounding box
        rect = patches.Rectangle((box[0], box[1]), box[2] - box[0], box[3] - box[1],
                                 linewidth=2, edgecolor=color, facecolor='none')
        ax.add_patch(rect)
        
        # 绘制文本 (class label 和 confidence score)
        text = f"{class_name}: {score:.2f}"
        ax.text(box[0], box[1] - 5, text, color='white', fontsize=8,
                bbox=dict(facecolor=color, alpha=0.8, edgecolor='none', boxstyle='round,pad=0.2'))


print("开始进行推理与分析对比实验...")

# 对这三张图片，分别运行 4 种不同的配置
configs = [
    {"name": "A. 标准检测", "score_thresh": 0.5, "iou_thresh": 0.5},
    {"name": "B. 观察误检 (置信度极低)", "score_thresh": 0.1, "iou_thresh": 0.5},
    {"name": "C. 观察漏检 (置信度极高)", "score_thresh": 0.9, "iou_thresh": 0.5},
    {"name": "D. 观察重复检测 (NMS阈值过高)", "score_thresh": 0.5, "iou_thresh": 0.9}
]

for idx, img_path in enumerate(selected_images):
    img_name = os.path.basename(img_path)
    print(f"正在处理图像 {idx+1}: {img_name}")
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(f"目标检测分析 - 图像: {img_name}", fontsize=18)
    
    axes = axes.flatten()
    
    for i, cfg in enumerate(configs):
        detect_and_visualize(
            img_path=img_path,
            score_threshold=cfg['score_thresh'],
            iou_threshold=cfg['iou_thresh'],
            config_name=cfg['name'],
            ax=axes[i]
        )
        
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    save_path = os.path.join(base_dir, 'outputs', f'detection_analysis_{img_name}')
    plt.savefig(save_path)
    plt.close(fig)

print(f"\n实验完成！结果已保存至 {os.path.join(base_dir, 'outputs')} 文件夹。")
