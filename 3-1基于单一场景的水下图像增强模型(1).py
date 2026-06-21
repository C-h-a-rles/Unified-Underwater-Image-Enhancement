import os
import cv2
import numpy as np
import pandas as pd
from PIL import Image
import time  # 导入 time 模块
from tensorflow.keras.models import load_model  # 加载深度学习模型

# 使用 Pillow 读取图片并转换为 OpenCV 格式
def read_image_with_pillow(image_path):
    try:
        img = Image.open(image_path)
        img_cv = np.array(img)
        if img.mode == "RGB":
            img_cv = cv2.cvtColor(img_cv, cv2.COLOR_RGB2BGR)
        return img_cv
    except Exception as e:
        print(f"无法读取图片: {image_path}, 错误: {e}")
        return None

# PSNR 计算
def calculate_psnr(image, reference):
    mse = np.mean((image.astype(np.float64) - reference.astype(np.float64)) ** 2)
    if mse == 0:
        return float('inf')
    return 20 * np.log10(255.0 / np.sqrt(mse))

# UCIQE 计算
def calculate_uciqe(image):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    chroma = np.sqrt(a.astype(np.float64) ** 2 + b.astype(np.float64) ** 2)
    return np.std(chroma) + np.std(l) + np.mean(l) / (np.mean(chroma) + 1e-6)

# UIQM 计算
def calculate_uiqm(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    return 0.5 * np.std(h.astype(np.float64)) + 0.25 * np.std(s.astype(np.float64)) + 0.25 * np.mean(
        v.astype(np.float64))

# 白平衡校正
def white_balance(img):
    result = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(result)
    l_mean = np.mean(l)
    a_mean = np.mean(a)
    b_mean = np.mean(b)

    l = cv2.add(l, l_mean - np.mean(l))
    a = cv2.add(a, 128 - a_mean)
    b = cv2.add(b, 128 - b_mean)

    balanced = cv2.merge((l, a, b))
    balanced = cv2.cvtColor(balanced, cv2.COLOR_LAB2BGR)
    return balanced

# 自适应对比度增强
def enhance_with_clahe(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)

    lab = cv2.merge((l, a, b))
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return enhanced

# 锐化图像
def enhance_sharpness(img):
    # 使用高斯模糊
    blurred = cv2.GaussianBlur(img, (0, 0), 3)

    # 使用非锐化掩模技术
    sharpened = cv2.addWeighted(img, 1.5, blurred, -0.5, 0)

    return sharpened

# 使用深度学习去模糊模型（例如DeblurGAN）
def deblur_with_model(image, model):
    # 将图像处理为模型输入格式
    image = cv2.resize(image, (256, 256))  # 依模型要求调整尺寸
    image = np.expand_dims(image, axis=0)  # 增加批量维度
    image = image.astype(np.float32) / 255.0  # 归一化

    # 模型预测去模糊
    deblurred_image = model.predict(image)

    # 将输出图像还原
    deblurred_image = np.squeeze(deblurred_image, axis=0)  # 去除批量维度
    deblurred_image = (deblurred_image * 255).astype(np.uint8)  # 还原至[0, 255]区间

    return deblurred_image

# 综合增强函数
def improve_color_enhancement(img):
    # Step 1: 白平衡校正
    balanced_img = white_balance(img)

    # Step 2: 自适应对比度增强
    final_img = enhance_with_clahe(balanced_img)

    return final_img

# 单一增强模型：亮度增强
def enhance_brightness(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    v = clahe.apply(v)
    hsv_enhanced = cv2.merge((h, s, v))
    return cv2.cvtColor(hsv_enhanced, cv2.COLOR_HSV2BGR)

# 图像增强与验证
def enhance_and_save(image_folder, csv_file, output_excel, model):
    results = []
    df = pd.read_csv(csv_file)

    for index, row in df.iterrows():
        file_name = row['image file name']
        classifications = row['Degraded Image Classification'].split(', ')
        file_path = os.path.join(image_folder, file_name)
        if not os.path.isfile(file_path):
            print(f"跳过非文件: {file_name}")
            continue

        # 记录开始时间
        start_time = time.time()

        # 读取图像
        img = read_image_with_pillow(file_path)
        if img is None:
            print(f"无法处理图像: {file_name}")
            continue

        img = img.astype(np.uint8)
        reference = np.full_like(img, 128, dtype=np.uint8)

        # 原始指标
        psnr_before = calculate_psnr(img, reference)
        uciqe_before = calculate_uciqe(img)
        uiqm_before = calculate_uiqm(img)

        # 增强图像
        enhanced_img = img
        for classification in classifications:
            if classification.strip() == "Color Cast":
                enhanced_img = improve_color_enhancement(enhanced_img)
            if classification.strip() == "Low Light":
                enhanced_img = enhance_brightness(enhanced_img)
            if classification.strip() == "Blur":
                # 使用深度学习去模糊模型
                enhanced_img = deblur_with_model(enhanced_img, model)

        # 增强后指标
        psnr_after = calculate_psnr(enhanced_img, reference)
        uciqe_after = calculate_uciqe(enhanced_img)
        uiqm_after = calculate_uiqm(enhanced_img)

        # 保存增强后的图像到根目录
        enhanced_img_name = f"enhanced_{file_name}"
        try:
            cv2.imwrite(enhanced_img_name, enhanced_img)
            print(f"保存增强图像: {enhanced_img_name}")
        except Exception as e:
            print(f"保存增强图像失败: {file_name}, 错误: {e}")
            continue

        # 记录结束时间并计算处理时间
        end_time = time.time()
        processing_time = end_time - start_time

        # 打印处理时间
        print(f"图像 {file_name} 处理时间: {processing_time:.2f} 秒")

        # 保存结果
        results.append({
            "image file name": file_name,
            "Degraded Image Classification": row['Degraded Image Classification'],
            "PSNR": psnr_before,
            "UCIQE": uciqe_before,
            "UIQM": uiqm_before,
            "PSNR-IM": psnr_after,
            "UCIQE-IM": uciqe_after,
            "UIQM-IM": uiqm_after,
            "Processing Time (seconds)": processing_time  # 添加处理时间
        })

    # 保存到 Excel
    df_results = pd.DataFrame(results)
    df_results.to_excel(output_excel, index=False, engine='openpyxl')
    print(f"增强结果已保存至 {output_excel}")

# 主函数
if __name__ == "__main__":
    # 加载预训练模型
    model = load_model('fpn_ghostnet_gm_hin.h5')  # 这里使用你的DeblurGAN模型路径

    image_folder = r"Attachment 2"
    csv_file = r"问题一分类结果test.csv"  # 输入的CSV文件路径
    output_excel = r"问题三增强后指标.xlsx"  # 输出的Excel文件路径

    enhance_and_save(image_folder, csv_file, output_excel, model)
