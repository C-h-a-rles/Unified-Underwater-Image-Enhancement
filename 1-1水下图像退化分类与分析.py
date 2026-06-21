import os
import cv2
import numpy as np
import pandas as pd
from PIL import Image

# 固定阈值设定
T_COLOR = 50  # 颜色偏移阈值
T_HUE_STD = 30  # HSV色调标准差阈值
T_LIGHT = 50  # 低光照阈值
T_BLUR = 10   # 模糊阈值
T_EH = 5000   # 高频能量阈值（用于频率域模糊分析）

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

# 计算 PSNR (Peak Signal-to-Noise Ratio)
def calculate_psnr(image, reference):
    image = image.astype(np.float64)  # 确保数据类型为浮点数
    reference = reference.astype(np.float64)
    mse = np.mean((image - reference) ** 2)
    if mse == 0:
        return float('inf')
    return 20 * np.log10(255.0 / np.sqrt(mse))

# 计算 UCIQE 指标
def calculate_uciqe(image):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(image)
    chroma = np.sqrt(a_channel**2 + b_channel**2).astype(np.float64)  # 转换数据类型
    ucq = np.mean(l_channel.astype(np.float64)) * np.std(chroma) / (np.mean(chroma) + 1e-6)
    return ucq

# 计算 UIQM (Underwater Image Quality Metric)
def calculate_uiqm(image):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(image)
    uiqm = 0.5 * np.std(h.astype(np.float64)) + 0.25 * np.std(s.astype(np.float64)) + 0.25 * np.mean(v.astype(np.float64))
    return uiqm

# 计算HSV空间的色调分布的标准差
def calculate_hue_std(image):
    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h_channel = hsv_image[:, :, 0]  # 提取色调通道
    hue_std = np.std(h_channel)
    return hue_std

# 颜色偏移分析
def analyze_color_cast(img):
    # RGB空间分析
    mean_b, mean_g, mean_r = cv2.mean(img)[:3]
    rgb_diff = max(abs(mean_r - mean_g), abs(mean_g - mean_b), abs(mean_b - mean_r))
    color_cast_rgb = rgb_diff > T_COLOR

    # HSV空间分析
    hue_std = calculate_hue_std(img)
    color_cast_hue = hue_std > T_HUE_STD  # 使用固定阈值

    # 结合RGB和HSV空间的分析
    color_cast = color_cast_rgb or color_cast_hue
    return color_cast

# 图像退化分析函数
def analyze_image(image_path):
    img = read_image_with_pillow(image_path)  # 使用 Pillow 读取图片
    if img is None:
        print(f"无法读取图像: {image_path}")
        return None, None, None, None, None

    # 转为灰度图
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 颜色偏移分析
    color_cast = analyze_color_cast(img)

    # 低光照分析
    mean_light = np.mean(gray.astype(np.float64))  # 确保使用浮点数计算
    low_light = mean_light < T_LIGHT

    # 模糊分析
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    variance = laplacian.var()
    blur = variance < T_BLUR

    # 计算 PSNR
    reference = np.full_like(img, 128)  # 假设为全灰的图像
    psnr = calculate_psnr(img, reference)

    # 计算 UCIQE 和 UIQM
    uciqe = calculate_uciqe(img)
    uiqm = calculate_uiqm(img)

    # 频率域分析（高频能量）
    high_frequency_energy = calculate_high_frequency_energy(gray)

    return color_cast, low_light, blur, psnr, uciqe, uiqm, high_frequency_energy

# 频率域分析：计算高频能量
def calculate_high_frequency_energy(image):
    f = np.fft.fft2(image)
    fshift = np.fft.fftshift(f)  # 将零频率成分移到图像中心
    magnitude = np.abs(fshift)
    high_frequency_energy = np.sum(magnitude[20:40, 20:40]**2)  # 选择高频区域的能量（示例）
    return high_frequency_energy

# 图像分类函数
def classify_images(image_folder, output_excel):
    results = []

    for file_name in os.listdir(image_folder):
        file_path = os.path.join(image_folder, file_name)
        if not os.path.isfile(file_path):
            continue

        # 分析图像退化类型和指标
        color_cast, low_light, blur, psnr, uciqe, uiqm, high_frequency_energy = analyze_image(file_path)
        if color_cast is None:
            continue

        # 分类
        classifications = []
        if color_cast:
            classifications.append("Color Cast")
        if low_light:
            classifications.append("Low Light")
        if blur:
            classifications.append("Blur")
        if not classifications:
            classifications.append("Clear")

        # 记录结果
        results.append({
            "image file name": file_name,
            "Degraded Image Classification": ", ".join(classifications),  # 多分类用逗号连接
            "PSNR": psnr,
            "UCIQE": uciqe,
            "UIQM": uiqm,
            "High Frequency Energy": high_frequency_energy
        })

    # 保存到 Excel
    df = pd.DataFrame(results)
    df.to_excel(output_excel, index=False, engine='openpyxl')
    print(f"分类结果已保存至 {output_excel}")

# 主函数
if __name__ == "__main__":
    image_folder = r"C:\Users\wei char\PycharmProjects\APMCM2024_11\Attachment 1"  # 图片文件夹路径
    output_excel = r"C:\Users\wei char\PycharmProjects\APMCM2024_11\问题一分类结果.xlsx"  # 输出Excel文件路径
    classify_images(image_folder, output_excel)
