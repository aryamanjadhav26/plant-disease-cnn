import os
import shutil
import random
import yaml

def merge_folders(train_dir, valid_dir, output_dir):
    """
    Merges class-wise images from train and valid directories into a single output directory.
    
    :param train_dir: Path to the train directory
    :param valid_dir: Path to the valid directory
    :param output_dir: Path to the merged output directory
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # Get all class folders in train directory
    class_folders = os.listdir(train_dir)
    
    for class_folder in class_folders:
        train_class_path = os.path.join(train_dir, class_folder)
        valid_class_path = os.path.join(valid_dir, class_folder)
        output_class_path = os.path.join(output_dir, class_folder)
        
        # Ensure the class folder exists in output
        if not os.path.exists(output_class_path):
            os.makedirs(output_class_path)
        
        # Copy images from train folder
        if os.path.exists(train_class_path):
            for file in os.listdir(train_class_path):
                src_file = os.path.join(train_class_path, file)
                dst_file = os.path.join(output_class_path, file)
                shutil.copy2(src_file, dst_file)
        
        # Copy images from valid folder
        if os.path.exists(valid_class_path):
            for file in os.listdir(valid_class_path):
                src_file = os.path.join(valid_class_path, file)
                dst_file = os.path.join(output_class_path, file)
                shutil.copy2(src_file, dst_file)
    
    print("Merging complete. Data stored in:", output_dir)

def split_data(input_dir, output_dir, split_ratio):
    """
    Splits the merged dataset into train, val, and test sets based on given ratios.
    
    :param input_dir: Path to the merged dataset
    :param output_dir: Path to the output dataset
    :param split_ratio: Dictionary with train, val, and test split ratios
    """
    train_ratio = split_ratio['train']
    val_ratio = split_ratio['val']
    test_ratio = split_ratio['test']
    
    # Ensure output directories exist
    for split in ['train', 'val', 'test']:
        split_path = os.path.join(output_dir, split)
        if not os.path.exists(split_path):
            os.makedirs(split_path)
    
    # Process each class
    class_folders = os.listdir(input_dir)
    for class_folder in class_folders:
        class_path = os.path.join(input_dir, class_folder)
        images = os.listdir(class_path)
        random.shuffle(images)
        
        train_split = int(len(images) * train_ratio)
        val_split = int(len(images) * (train_ratio + val_ratio))
        
        train_images = images[:train_split]
        val_images = images[train_split:val_split]
        test_images = images[val_split:]
        
        for split_name, split_images in zip(['train', 'val', 'test'], [train_images, val_images, test_images]):
            split_class_path = os.path.join(output_dir, split_name, class_folder)
            if not os.path.exists(split_class_path):
                os.makedirs(split_class_path)
            
            for file in split_images:
                src_file = os.path.join(class_path, file)
                dst_file = os.path.join(split_class_path, file)
                shutil.copy2(src_file, dst_file)
    
    print("Splitting complete. Data stored in:", output_dir)


train_dir = "../data/newplantdisease/train"
valid_dir = "../data/newplantdisease/valid"
merged_output_dir = "../data/temp"
preprocessed_output_dir = "../data/Data_Used"
split_ratio = {'train': 0.7, 'val': 0.15, 'test': 0.15}

# Run the merge function
merge_folders(train_dir, valid_dir, merged_output_dir)

# Split into train, val, test
split_data(merged_output_dir, preprocessed_output_dir, split_ratio)
