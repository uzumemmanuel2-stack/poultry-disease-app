import os


def create_class_folders(root_dir, classes):
    for split in ["train", "val", "test"]:
        split_dir = os.path.join(root_dir, split)
        os.makedirs(split_dir, exist_ok=True)
        for label in classes:
            os.makedirs(os.path.join(split_dir, label), exist_ok=True)


def print_dataset_structure(root_dir):
    for split in ["train", "val", "test"]:
        print(f"{split}:")
        split_dir = os.path.join(root_dir, split)
        if not os.path.exists(split_dir):
            print("  (missing)")
            continue
        for label in sorted(os.listdir(split_dir)):
            label_dir = os.path.join(split_dir, label)
            if os.path.isdir(label_dir):
                count = len([name for name in os.listdir(label_dir) if os.path.isfile(os.path.join(label_dir, name))])
                print(f"  {label}: {count} images")
