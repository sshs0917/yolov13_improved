from ultralytics import YOLO, RTDETR
import os
from pathlib import Path

model = YOLO('runs/detect/train5/weights/best.pt')

#model = RTDETR('runs/detect/train3/weights/best.pt')

# 1. 对整个文件夹进行推理检测
def batch_inference(source_folder, save_dir="runs/detect/predict5"):
    """
    对整个文件夹进行批量推理
    """
    print(f"开始对文件夹 {source_folder} 进行批量推理...")
    
    results = model.predict(
        source=source_folder,
        split='test',
        save=True,
        save_txt=True,  # 保存检测结果为txt文件
        save_conf=True, # 保存置信度
        show=False,
        project=save_dir,
        name="batch_inference",
        exist_ok=True,
        imgsz=640,
        conf=0.25,  # 置信度阈值
        iou=0.45,   # NMS IoU阈值
    )

    # results = model.predict(
    #     source=source_folder,
    #     split='test',
    #     save=True,
    #     save_txt=True,  # 保存检测结果为txt文件
    #     save_conf=True, # 保存置信度
    #     show=False,
    #     project=save_dir,
    #     name="batch_inference",
    #     exist_ok=True,
    #     imgsz=320,
    #     conf=0.25,  # 置信度阈值
    #     iou=0.45,   # NMS IoU阈值
    # )
    
    print(f"推理完成，结果保存在: {save_dir}/batch_inference")
    return results

# 2. 评估模型性能
def evaluate_model(data_yaml_path):
    """
    评估模型在验证集上的性能
    """
    print("开始模型评估...")
    
    metrics = model.val(
        data=data_yaml_path,
        split='test',  # 使用val分割
        imgsz=640,
        batch=16,
        conf=0.001,
        iou=0.6,
        max_det=300,
        half=False,
        device="0",
        dnn=False,
        plots=True,
        save_json=True,
    )

    # metrics = model.val(
    #     data=data_yaml_path,
    #     split='test',  # 使用val分割
    #     imgsz=320,
    #     batch=16,
    #     conf=0.001,
    #     iou=0.6,
    #     max_det=300,
    #     half=False,
    #     device="0",
    #     dnn=False,
    #     plots=True,
    #     save_json=True,
    # )
    
    # 打印评估结果
    print("\n=== 评估结果 ===")
    print(f"mAP50: {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall: {metrics.box.mr:.4f}")
    
    # 分类别的AP值
    if hasattr(metrics.box, 'ap_class_index') and metrics.box.ap_class_index is not None:
        print("\n=== 各类别AP50 ===")
        class_names = ['broiler'] # 类别修改
        for i, ap in enumerate(metrics.box.ap50):
            if i < len(class_names):
                print(f"{class_names[i]}: {ap:.4f}")
    
    return metrics

# 3. 在测试集上进行推理和统计
def test_inference_with_stats(test_folder, save_dir="runs/detect/test"):
    """
    对测试集进行推理并统计检测结果
    """
    print(f"开始对测试集 {test_folder} 进行推理...")
    
    results = model.predict(
        source=test_folder,
        save=True,
        save_txt=True,
        save_conf=True,
        show=False,
        project=save_dir,
        name="test_results",
        exist_ok=True,
        conf=0.25,
        iou=0.45,
    )
    
    # 统计检测结果
    total_images = 0
    total_detections = 0
    class_counts = {}
    
    for result in results:
        total_images += 1
        if result.boxes is not None:
            detections = len(result.boxes)
            total_detections += detections
            
            # 统计各类别数量
            for cls in result.boxes.cls:
                cls_id = int(cls.item())
                class_counts[cls_id] = class_counts.get(cls_id, 0) + 1
    
    print(f"\n=== 测试集推理统计 ===")
    print(f"总图片数: {total_images}")
    print(f"总检测数: {total_detections}")
    print(f"平均每张图片检测数: {total_detections/total_images:.2f}")
    
    class_names = ['Portable_Charger_1', 'Portable_Charger_2', 'Mobile_Phone', 'Laptop', 'Tablet', 'Cosmetic', 'Water', 'Nonmetallic_Lighter']
    print("\n=== 各类别检测统计 ===")
    for cls_id, count in class_counts.items():
        if cls_id < len(class_names):
            print(f"{class_names[cls_id]}: {count}")
    
    return results

def evaluate_test_set(test_images_folder, test_labels_folder, save_dir="runs/detect/test_eval"):
    """
    在有标签的测试集上计算评估指标
    """
    print(f"开始在测试集上计算评估指标...")
    
    # 创建临时的数据配置文件用于测试集评估
    import yaml
    test_yaml_path = "test_eval.yaml"
    test_config = {
        'path': '.',
        'test': test_images_folder,
        'names': {
            0: 'Portable_Charger_1',
            1: 'Portable_Charger_2', 
            2: 'Mobile_Phone',
            3: 'Laptop',
            4: 'Tablet',
            5: 'Cosmetic',
            6: 'Water',
            7: 'Nonmetallic_Lighter'
        }
    }
    
    with open(test_yaml_path, 'w') as f:
        yaml.dump(test_config, f)
    
    # 在测试集上进行评估
    metrics = model.val(
        data=test_yaml_path,
        split='test',  # 使用test分割
        imgsz=640,
        batch=16,
        conf=0.001,
        iou=0.6,
        max_det=300,
        half=False,
        device="0",
        plots=True,
        save_json=True,
        project=save_dir,
        name="test_eval"
    )
    
    # 打印测试集评估结果
    print("\n=== 测试集评估结果 ===")
    print(f"Test mAP50: {metrics.box.map50:.4f}")
    print(f"Test mAP50-95: {metrics.box.map:.4f}")
    print(f"Test Precision: {metrics.box.mp:.4f}")
    print(f"Test Recall: {metrics.box.mr:.4f}")
    print(f"Test F1-Score: {2 * metrics.box.mp * metrics.box.mr / (metrics.box.mp + metrics.box.mr):.4f}")
    
    # 分类别的AP值
    if hasattr(metrics.box, 'ap50') and metrics.box.ap50 is not None:
        print("\n=== 测试集各类别AP50 ===")
        class_names = ['Portable_Charger_1', 'Portable_Charger_2', 'Mobile_Phone', 'Laptop', 'Tablet', 'Cosmetic', 'Water', 'Nonmetallic_Lighter']
        for i, ap in enumerate(metrics.box.ap50):
            if i < len(class_names):
                print(f"{class_names[i]}: {ap:.4f}")
    
    # 清理临时文件
    os.remove(test_yaml_path)
    
    return metrics

# 5. 计算混淆矩阵和详细指标
def detailed_test_evaluation(test_images_folder, test_labels_folder):
    """
    计算详细的测试集评估指标，包括混淆矩阵
    """
    from sklearn.metrics import confusion_matrix, classification_report
    import numpy as np
    
    print("开始详细测试集评估...")
    
    # 推理测试集
    results = model.predict(
        source=test_images_folder,
        save=False,
        conf=0.25,
        iou=0.45,
        imgsz=640
    )
    
    # 收集预测结果和真实标签
    all_pred_classes = []
    all_true_classes = []
    
    for i, result in enumerate(results):
        img_path = result.path
        img_name = Path(img_path).stem
        label_path = Path(test_labels_folder) / f"{img_name}.txt"
        
        # 读取真实标签
        if label_path.exists():
            with open(label_path, 'r') as f:
                true_labels = []
                for line in f:
                    parts = line.strip().split()
                    if parts:
                        true_labels.append(int(parts[0]))
                all_true_classes.extend(true_labels)
        
        # 获取预测结果
        if result.boxes is not None:
            pred_classes = [int(cls.item()) for cls in result.boxes.cls]
            all_pred_classes.extend(pred_classes)
    
    # 计算混淆矩阵
    if all_true_classes and all_pred_classes:
        cm = confusion_matrix(all_true_classes, all_pred_classes)
        print("\n=== 混淆矩阵 ===")
        print(cm)
        
        # 分类报告
        class_names = ['Portable_Charger_1', 'Portable_Charger_2', 'Mobile_Phone', 'Laptop', 'Tablet', 'Cosmetic', 'Water', 'Nonmetallic_Lighter']
        print("\n=== 分类报告 ===")
        print(classification_report(all_true_classes, all_pred_classes, target_names=class_names))
    
    return all_true_classes, all_pred_classes

if __name__ == "__main__":
    # 设置路径
    test_folder = "Broiler/images/test"
    test_labels_folder = "Broiler/labels/test"
    data_yaml = "./broiler.yml"
    
    # 1. 批量推理
    batch_inference(test_folder)
    
    # 2. 验证集模型评估
    evaluate_model(data_yaml)
    
    # 3. 测试集推理统计
    #test_inference_with_stats(test_folder)
    
    # 4. 测试集评估指标（新增）
    # evaluate_test_set(test_folder, test_labels_folder)
    
    # # 5. 详细测试集评估（新增）
    # detailed_test_evaluation(test_folder, test_labels_folder)