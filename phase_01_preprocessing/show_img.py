import numpy as np
import matplotlib.pyplot as plt
import os
import random

# مسیر پوشه پچ‌های مثبت (تومورها) را بدهید
# می‌توانید این را به negatives تغییر دهید تا بافت‌های سالم را هم ببینید
FOLDER_PATH = '../extracted_patches/positives/'

# انتخاب تصادفی یکی از فایل‌های کراپ شده
files = os.listdir(FOLDER_PATH)
if not files:
    print("هیچ فایلی در پوشه یافت نشد!")
else:
    random_file = random.choice(files)
    file_path = os.path.join(FOLDER_PATH, random_file)
    
    # 1. خواندن فایل سه‌بعدی (ابعاد: 32x32x32)
    patch_3d = np.load(file_path)
    
    # 2. پیدا کردن نقطه وسط مکعب (ایندکس 16)
    z_mid = patch_3d.shape[0] // 2
    y_mid = patch_3d.shape[1] // 2
    x_mid = patch_3d.shape[2] // 2
    
    # 3. رسم سه نمای اصلی
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(f"Visualizing Patch: {random_file}", fontsize=14)
    
    # نمای آکسیال (برش افقی)
    axes[0].imshow(patch_3d[z_mid, :, :], cmap='gray')
    axes[0].set_title(f'Axial Slice (Z={z_mid})')
    axes[0].axis('off')
    
    # نمای کرونال (برش از روبرو)
    axes[1].imshow(patch_3d[:, y_mid, :], cmap='gray')
    axes[1].set_title(f'Coronal Slice (Y={y_mid})')
    axes[1].axis('off')
    
    # نمای ساژیتال (برش از پهلو)
    axes[2].imshow(patch_3d[:, :, x_mid], cmap='gray')
    axes[2].set_title(f'Sagittal Slice (X={x_mid})')
    axes[2].axis('off')
    
    plt.tight_layout()
    plt.show()