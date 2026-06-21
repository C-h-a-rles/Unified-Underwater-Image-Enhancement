import os
from PIL import Image

def find_max_size(directory):
    max_width = 0
    max_height = 0
    # 遍历目录中的所有文件
    for filename in os.listdir(directory):
        if filename.lower().endswith('.jpg') or filename.lower().endswith('.jpeg'):
            img_path = os.path.join(directory, filename)
            with Image.open(img_path) as img:
                width, height = img.size
                if width > max_width:
                    max_width = width
                if height > max_height:
                    max_height = height
    return max_width, max_height

def resize_images(directory, max_size):
    # 遍历目录中的所有文件
    for filename in os.listdir(directory):
        if filename.lower().endswith('.jpg') or filename.lower().endswith('.jpeg'):
            img_path = os.path.join(directory, filename)
            with Image.open(img_path) as img:
                # 调整图像大小
                img = img.resize(max_size, Image.ANTIALIAS)
                # 保存调整大小后的图像
                img.save(img_path)
                print(f'已将 {img_path} 调整大小为 {max_size}')

# 指定要遍历的目录
directory = 'Attachment 1'
# 找到最大尺寸
max_size = find_max_size(directory)
print(f'最大尺寸为: {max_size}')
# 调整图像大小
resize_images(directory, max_size)