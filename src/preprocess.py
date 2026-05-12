import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

IMG_SIZE = (224, 224)
BATCH_SIZE = 32


def get_datasets(train_dir, validation_dir, test_dir):
    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="categorical",
        shuffle=True
    )
    class_names = train_ds.class_names
    validation_ds = tf.keras.utils.image_dataset_from_directory(
        validation_dir,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="categorical",
        shuffle=False
    )
    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="categorical",
        shuffle=False
    )
    augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomRotation(0.12),
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomZoom(0.15),
        tf.keras.layers.RandomBrightness(0.18)
    ])
    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.map(lambda x, y: (augmentation(x, training=True), y), num_parallel_calls=autotune)
    train_ds = train_ds.map(lambda x, y: (preprocess_input(x), y), num_parallel_calls=autotune).prefetch(autotune)
    validation_ds = validation_ds.map(lambda x, y: (preprocess_input(x), y), num_parallel_calls=autotune).prefetch(autotune)
    test_ds = test_ds.map(lambda x, y: (preprocess_input(x), y), num_parallel_calls=autotune).prefetch(autotune)
    return train_ds, validation_ds, test_ds, class_names


def preprocess_image_array(image):
    image = tf.image.resize(image, IMG_SIZE)
    image = tf.expand_dims(image, 0)
    return preprocess_input(image)
