import os
import cv2
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt

# 水下成像模型
def underwater_imaging_model(J, t, B):
    """
    水下成像模型，用于描述退化的水下图像
    :param J: 清晰图像
    :param t: 光传输函数
    :param B: 环境光
    :return: 退化的水下图像
    """
    return J * t + B * (1 - t)

# 光传输率模型
def transmission_model(d, beta):
    return np.exp(-beta * d)


# HSV空间颜色偏移分析
def calculate_hue_std(img_cv):
    """
    计算HSV空间中的色调标准差，用于检测颜色偏移
    :param img_cv: OpenCV格式的图像
    :return: 色调标准差
    """
    hsv = cv2.cvtColor(img_cv, cv2.COLOR_BGR2HSV)
    h_channel = hsv[:, :, 0]  # 色调通道
    return np.std(h_channel)


# 高频能量分析
def calculate_high_frequency_energy(gray):
    """
    计算图像的高频能量，用于模糊分析
    :param gray: 灰度图像
    :return: 高频能量
    """
    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)  # 将零频率成分移到中心
    magnitude = np.abs(fshift)
    high_frequency_energy = np.sum(magnitude[20:40, 20:40]**2)  # 选取高频区域能量
    return high_frequency_energy


# 图像退化特性分析
def analyze_degradation(image_path, beta=0.02):
    """
    分析单张图像的退化特性，包括颜色偏移、亮度和模糊。
    :param image_path: 图像路径
    :param beta: 传输衰减系数，默认为0.02
    :return: 颜色偏移系数、亮度分布、模糊特性
    """
    try:
        img = Image.open(image_path)
        img_cv = np.array(img)
        if img.mode == "RGB":
            img_cv = cv2.cvtColor(img_cv, cv2.COLOR_RGB2BGR)
    except Exception as e:
        return None, None, None, None, None

    # 提取颜色通道
    b, g, r = cv2.split(img_cv)
    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)

    # RGB颜色偏移分析
    mean_r, mean_g, mean_b = np.mean(r), np.mean(g), np.mean(b)
    beta_r = np.abs(mean_r - mean_g)
    beta_g = np.abs(mean_g - mean_b)
    beta_b = np.abs(mean_b - mean_r)

    # HSV颜色偏移分析
    hue_std = calculate_hue_std(img_cv)

    # 亮度分析
    brightness = np.mean(gray)

    # 模糊分析（Laplacian方差）
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    blur_level = laplacian.var()

    # 高频能量分析
    high_frequency_energy = calculate_high_frequency_energy(gray)

    # 使用光传输模型计算光传输率
    d = np.mean(gray)  # 简化为使用灰度图像的均值作为距离估计
    transmission_rate = transmission_model(d, beta)

    # 使用水下成像模型计算退化图像
    J = gray / 255.0  # 归一化清晰图像（假设灰度图为清晰图像）
    B = np.min(gray) / 255.0  # 估计环境光
    I = underwater_imaging_model(J, transmission_rate, B) * 255  # 退化图像

    return (beta_r, beta_g, beta_b, hue_std), brightness, blur_level, high_frequency_energy, transmission_rate, I


# 参数拟合与退化建模
def fit_degradation_model(image_folder, classification_csv):
    """
    拟合退化模型参数，包括颜色衰减系数、亮度分布和模糊。
    :param image_folder: 图像文件夹路径
    :param classification_csv: 问题一分类结果 CSV 文件路径
    """
    # 读取分类结果
    classifications = pd.read_csv(classification_csv)
    classifications.set_index('image file name', inplace=True)

    degradation_data = []

    for file_name in os.listdir(image_folder):
        file_path = os.path.join(image_folder, file_name)
        if not os.path.isfile(file_path):
            continue

        # 检查图像是否在分类结果中
        if file_name not in classifications.index:
            continue

        # 获取图像的分类标签
        categories = classifications.loc[file_name, 'Degraded Image Classification'].split(',')

        # 根据分类标签调整分析参数
        beta = 0.02  # 默认值
        if 'color_cast' in categories:
            beta = 0.05  # 颜色偏移的图像使用较大的光衰减系数
        elif 'low_light' in categories:
            beta = 0.01  # 低光照的图像使用较小的光衰减系数
        elif 'blur' in categories:
            beta = 0.02  # 模糊图像使用默认的光衰减系数

        # 分析图像退化特性
        color_shift, brightness, blur, high_freq_energy, transmission_rate, degraded_image = analyze_degradation(file_path, beta)
        if color_shift is None:
            continue

        degradation_data.append({
            "image": file_name,
            "category": ','.join(categories),
            "color_shift_r": color_shift[0],
            "color_shift_g": color_shift[1],
            "color_shift_b": color_shift[2],
            "hue_std": color_shift[3],
            "brightness": brightness,
            "blur": blur,
            "high_frequency_energy": high_freq_energy,
            "transmission_rate": transmission_rate
        })

    return pd.DataFrame(degradation_data)


# 退化特性可视化
def visualize_degradation(df):
    """
    可视化退化特性，包括亮度分布、模糊程度和高频能量。
    :param df: 图像退化数据 DataFrame
    """
    plt.figure(figsize=(20, 5))

    # 亮度分布
    plt.subplot(1, 4, 1)
    plt.plot(df.index, df["brightness"], marker='o', label="Brightness")
    plt.title("Brightness Distribution")
    plt.xlabel("Image Index")
    plt.ylabel("Brightness")
    plt.grid()
    plt.legend()

    # 模糊分布
    plt.subplot(1, 4, 2)
    plt.plot(df.index, df["blur"], marker='s', label="Blur Level", color="red")
    plt.title("Blur Level Distribution")
    plt.xlabel("Image Index")
    plt.ylabel("Blur Level")
    plt.grid()
    plt.legend()

    # 高频能量分布
    plt.subplot(1, 4, 3)
    plt.plot(df.index, df["high_frequency_energy"], marker='^', label="High Frequency Energy", color="green")
    plt.title("High Frequency Energy Distribution")
    plt.xlabel("Image Index")
    plt.ylabel("High Frequency Energy")
    plt.grid()
    plt.legend()

    # 光传输率分布
    plt.subplot(1, 4, 4)
    plt.plot(df.index, df["transmission_rate"], marker='x', label="Transmission Rate", color="blue")
    plt.title("Transmission Rate Distribution")
    plt.xlabel("Image Index")
    plt.ylabel("Transmission Rate")
    plt.grid()
    plt.legend()

    plt.tight_layout()
    plt.show()


# 主函数
if __name__ == "__main__":
    image_folder = r"C:\Users\wei char\PycharmProjects\APMCM2024_11\Attachment 1"  # 图片文件夹路径
    classification_csv = r"C:\Users\wei char\PycharmProjects\APMCM2024_11\问题一分类结果.csv"  # 分类结果 CSV 文件路径
    output_excel = r"C:\Users\wei char\PycharmProjects\APMCM2024_11\问题二分析结果.xlsx"  # 输出Excel文件路径

    # 构建退化模型
    degradation_df = fit_degradation_model(image_folder, classification_csv)

    # 保存数据到 Excel
    degradation_df.to_excel(output_excel, index=False, engine='openpyxl')
    print(f"分析结果已保存至: {output_excel}")

    # 可视化退化特性
    visualize_degradation(degradation_df)
