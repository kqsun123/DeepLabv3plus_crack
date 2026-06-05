import os
from PIL import Image
from deeplab import DeeplabV3
import pdb


# pdb.set_trace()
deeplab = DeeplabV3()

# 指定输入图片文件夹和输出图片文件夹路径
input_dir = "./TE-deepcrack"
output_dir = "./epbest-out"
# 确保输出图片文件夹存在
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# 遍历输入图片文件夹中的所有图片
for img_name in os.listdir(input_dir):
    if img_name.lower().endswith(('.bmp', '.dib', '.png', '.jpg', '.jpeg', '.pbm', '.pgm', '.ppm', '.tif', '.tiff')):
        image_path = os.path.join(input_dir, img_name)
        image = Image.open(image_path)

        # 进行图片预测
        r_image = deeplab.detect_image(image)

        # 保存预测结果到输出图片文件夹
        output_path = os.path.join(output_dir, img_name)
        r_image.save(output_path)

print("Batch prediction done!")
