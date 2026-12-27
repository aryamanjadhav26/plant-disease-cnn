import os
import shutil
import random

def select_and_copy_images(source_dir, dest_dir, num_images=2):
    os.makedirs(dest_dir, exist_ok=True)

    for class_name in os.listdir(source_dir):
        class_path = os.path.join(source_dir, class_name)
        
        if os.path.isdir(class_path):
            image_files = [f for f in os.listdir(class_path) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif'))]
        
            selected_images = random.sample(image_files, min(num_images, len(image_files)))
            for i, img_name in enumerate(selected_images):
                img_path = os.path.join(class_path, img_name)
                new_img_name = f"{class_name}_{i+1}{os.path.splitext(img_name)[1]}"  
                new_img_path = os.path.join(dest_dir, new_img_name)

                shutil.copy(img_path, new_img_path)
                print(f"Copied {img_path} -> {new_img_path}")

if __name__ == "__main__":
    source_directory = "../data/Enhanced_Data/test"
    destination_directory = "../data/Demo_Images"
    images_per_class = 5 

    select_and_copy_images(source_directory, destination_directory, images_per_class)
