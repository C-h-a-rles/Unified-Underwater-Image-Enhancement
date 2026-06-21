import cv2
import numpy as np
import os
import pandas as pd


# 计算 PSNR (峰值信噪比)
def calculate_psnr(original, enhanced):
    mse = np.mean((original - enhanced) ** 2)
    if mse == 0:
        return float('inf')  # 完全相同的图像
    max_pixel = 1.0 if original.max() <= 1 else 255.0
    psnr = 10 * np.log10(max_pixel ** 2 / mse)
    return psnr


# 计算 UCIQE (水下图像清晰度质量评价)
def calculate_uciqe(img):
    img = img.astype(np.float32) / 255.0 if img.max() > 1 else img
    # 转换为 HCL 色彩空间
    img_hsv = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2HSV)
    H, S, V = cv2.split(img_hsv)
    L = V / 255.0  # 归一化亮度

    # 色度标准差
    chroma = np.sqrt(H.astype(float) ** 2 + S.astype(float) ** 2)
    sigma_c = np.std(chroma)

    # 饱和度平均值
    mu_s = np.mean(S / 255.0)

    # 亮度对比度
    contrast_l = np.std(L)

    # 加权求和
    uciqe = 0.4680 * sigma_c + 0.2745 * mu_s + 0.2576 * contrast_l
    return uciqe


# 计算 UIQM (水下图像质量指标)
def calculate_uiqm(img):
    img = img.astype(np.float32) / 255.0 if img.max() > 1 else img
    R, G, B = img[..., 0], img[..., 1], img[..., 2]

    # 饱和度
    saturation = np.sqrt((R - G) ** 2 + (R - B) ** 2 + (G - B) ** 2) / np.sqrt(3)
    UISatM = np.mean(saturation)

    # 对比度（灰度直方图标准差）
    gray = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY) / 255.0
    UIConM = np.std(gray)

    # 色调（实验性实现，可选用更复杂的函数）
    hue = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2HSV)[..., 0]
    UIHueM = np.std(hue / 255.0)

    # 加权
    c1, c2, c3 = 0.0282, 0.2953, 3.5753  # 常用权重
    uiqm = c1 * UIConM + c2 * UISatM + c3 * UIHueM
    return uiqm


# 主函数：加载图像并计算指标
def evaluate_images(original_dir, enhanced_dir, output_file):
    results = []  # 用于存储结果

    # 遍历目录中的所有文件
    for original_file in os.listdir(original_dir):
        original_path = os.path.join(original_dir, original_file)

        # 修改这里以适应增强图像文件的命名格式
        enhanced_file = original_file.replace("test_", "enhanced_test_")
        enhanced_path = os.path.join(enhanced_dir, enhanced_file)

        # 读取原始图像和增强图像
        original_img = cv2.imread(original_path)
        enhanced_img = cv2.imread(enhanced_path)

        if original_img is None or enhanced_img is None:
            print(f"无法读取图像文件: {original_path} 或 {enhanced_path}")
            continue

        # 转换为 RGB 格式，并归一化到 [0, 1]
        original_img = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB) / 255.0
        enhanced_img = cv2.cvtColor(enhanced_img, cv2.COLOR_BGR2RGB) / 255.0

        # 计算指标
        psnr = calculate_psnr(original_img, enhanced_img)
        uciqe = calculate_uciqe(enhanced_img)
        uiqm = calculate_uiqm(enhanced_img)

        # 存储结果
        results.append({
            "文件名": original_file,
            "PSNR": psnr,
            "UCIQE": uciqe,
            "UIQM": uiqm
        })

    # 将结果保存到 Excel 表格中
    df = pd.DataFrame(results)
    df.to_excel(output_file, index=False)
    print(f"结果已保存到 {output_file}")


# 测试函数
if __name__ == "__main__":
    # 替换为你的图像目录路径
    original_dir = r"C:\Users\wei char\PycharmProjects\APMCM2024_11\Q4\Attachment 2"
    enhanced_dir = r"C:\Users\wei char\PycharmProjects\APMCM2024_11\Q4\EnhancedResults2"
    output_file = r"C:\Users\wei char\PycharmProjects\APMCM2024_11\Q4\image_quality_results2.xlsx"

    evaluate_images(original_dir, enhanced_dir, output_file)
