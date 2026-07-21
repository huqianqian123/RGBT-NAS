import os
import shutil

# -------------------------- 配置 --------------------------
OUTPUT_ROOT = "D:/EXPR/data/VEDAI"
RESOLUTIONS = ["512"]
MODALITIES = ["images", "image"]  # 对应 _co 和 _ir
EXTENSION = ".png"


# -------------------------- 主函数 --------------------------
def rename_images():
    """批量重命名图像文件，移除 _co/_ir 后缀"""
    for res in RESOLUTIONS:
        base_dir = "D:/EXPR/SuperYOLO-main/dataset/VEDAI"
        print(f"\n🔄 正在处理分辨率 {res}...")

        for modality in MODALITIES:
            modality_dir = os.path.join(base_dir, modality)
            if not os.path.exists(modality_dir):
                print(f"❌ 目录不存在：{modality_dir}")
                continue

            for split in ["train", "test"]:
                split_dir = os.path.join(modality_dir, split)
                if not os.path.exists(split_dir):
                    print(f"❌ 子目录不存在：{split_dir}")
                    continue

                # 遍历所有文件
                for filename in os.listdir(split_dir):
                    if not filename.endswith(EXTENSION):
                        continue

                    # 提取文件名（不含后缀）
                    name_without_ext = os.path.splitext(filename)[0]

                    # 移除 _co 或 _ir
                    clean_name = name_without_ext.replace("_co", "").replace("_ir", "")

                    old_path = os.path.join(split_dir, filename)
                    new_path = os.path.join(split_dir, clean_name + EXTENSION)

                    # 重命名
                    if old_path != new_path:
                        try:
                            os.rename(old_path, new_path)
                            # if DEBUG:
                            #     print(f"✅ 重命名：{filename} → {clean_name}{EXTENSION}")
                        except Exception as e:
                            print(f"❌ 重命名失败：{old_path} → {new_path}，错误：{e}")

    print("\n🎉 所有图像已重命名完成！")


if __name__ == "__main__":
    rename_images()
