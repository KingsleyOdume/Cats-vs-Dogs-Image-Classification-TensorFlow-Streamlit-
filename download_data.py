import tensorflow as tf
import os
import shutil

def prepare_data():
    # Download dataset (cats vs dogs filtered dataset)
    zip_path = tf.keras.utils.get_file(
        'cats_and_dogs_filtered.zip',
        origin='https://storage.googleapis.com/mledu-datasets/cats_and_dogs_filtered.zip',
        extract=True,
        cache_dir='.'
    )

    # Possible extraction paths
    possible_paths = [
        os.path.join('.', 'datasets', 'cats_vs_dogs', 'cats_and_dogs_filtered'),
        os.path.join('.', 'datasets', 'cats_and_dogs_filtered_extracted', 'cats_and_dogs_filtered'),
    ]

    dataset_path = None
    for path in possible_paths:
        if os.path.exists(path):
            dataset_path = path
            break

    if dataset_path is None:
        raise FileNotFoundError("❌ Could not find extracted dataset folder.")

    train_dir = os.path.join(dataset_path, 'train')
    val_dir = os.path.join(dataset_path, 'validation')

    target_train = os.path.join('data', 'train')
    target_test = os.path.join('data', 'test')

    os.makedirs(target_train, exist_ok=True)
    os.makedirs(target_test, exist_ok=True)

    # Copy only if not already done
    if not os.listdir(target_train):
        shutil.copytree(train_dir, target_train, dirs_exist_ok=True)
        shutil.copytree(val_dir, target_test, dirs_exist_ok=True)

    print(f"✅ Dataset prepared at {target_train} and {target_test}")

if __name__ == "__main__":
    prepare_data()
