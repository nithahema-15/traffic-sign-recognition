import os
import sys
import json
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
sys.path.append(str(Path(__file__).resolve().parents[1]))

import tensorflow as tf
from src.load_pickle_data import load_data
from src.model import build_model



class EssentialLogger(tf.keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        loss = logs.get("loss", 0)
        accuracy = logs.get("accuracy", 0)
        val_loss = logs.get("val_loss", 0)
        val_accuracy = logs.get("val_accuracy", 0)
        print(f"Epoch {epoch + 1}: loss={loss:.4f} accuracy={accuracy:.4f} val_loss={val_loss:.4f} val_accuracy={val_accuracy:.4f}")


def export_onnx(saved_model_dir, onnx_path):
    import tf2onnx
    model = tf.keras.models.load_model(saved_model_dir)
    signature = [tf.TensorSpec((None, 32, 32, 3), tf.float32, name="input")]
    tf2onnx.convert.from_keras(model, input_signature=signature, output_path=str(onnx_path))


def main():
    from src.load_pickle_data import load_data

    X_train, y_train, X_valid, y_valid, X_test, y_test = load_data()
    model = build_model(43)
    best_model_path = "models/best_model.keras"
    callbacks = [
        EssentialLogger(),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(str(best_model_path), monitor="val_accuracy", save_best_only=True)
    ]
    history = model.fit(
    X_train,
    y_train,
    validation_data=(X_valid, y_valid),
    epochs=25,
    batch_size=32,
    callbacks=callbacks,
    verbose=1
)
    model = tf.keras.models.load_model(best_model_path)
    loss, accuracy = model.evaluate(X_test, y_test)

    print(f"Test Accuracy: {accuracy:.4f}")
    
    saved_model_dir = "models/saved_model"
    model.save(saved_model_dir, save_format="tf")
    export_onnx(saved_model_dir, "models/traffic_sign_model.onnx")
    with open("models/class_names.json", "w", encoding="utf-8") as file:
        class_names = {
    0: "Speed Limit 15",
    1: "Speed Limit 30",
    2: "Speed Limit 40",
    3: "Speed Limit 50",
    4: "Speed Limit 60",
    5: "Speed Limit 70",
    6: "Speed Limit 80",
    7: "Ahead or Turn Left Only",
    8: "Yield / Give Way",
    9: "No Straight Ahead",
    10: "No Left Turn",
    11: "No Left and Right Turn",
    12: "No Right Turn",
    13: "No Overtaking",
    14: "No U Turn",
    15: "No Motor Vehicles",
    16: "No Horn",
    17: "No Entry",
    18: "No Stopping / No Parking",
    19: "Straight Ahead or Turn Right",
    20: "Ahead Only",
    21: "Turn Left",
    22: "Right and Left",
    23: "Right Turn",
    24: "Keep Left",
    25: "Keep Right",
    26: "Roundabout",
    27: "Parking",
    28: "Horn Sign"
}
        json.dump(class_names, file)
    print("Model export complete")


if __name__ == "__main__":
    main()
