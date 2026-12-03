# Sign Language Gesture Analysis

This project recognizes **static American Sign Language (ASL) letter gestures** from images and camera frames. It combines a convolutional neural network (CNN), MediaPipe hand detection, and two user interfaces: a local OpenCV desktop demo and a Flask web app.

It is a letter classifier, not a complete sign-language translator. It does not recognize words, sentences, grammar, facial expressions, or motion-based signs. In particular, **J and Z are not included**, because their ASL signs require movement.

## At a glance

- **Recognition classes:** 24 letters: A-I and K-Y (J is omitted).
- **Training data:** Sign Language MNIST CSV files: 27,455 training examples and 7,172 test examples.
- **Image format:** 28 x 28 grayscale pixels, normalized to the range 0-1.
- **Classifier:** Keras CNN with 24 softmax outputs.
- **Live input:** MediaPipe finds a hand region; the CNN predicts a letter from the cropped region.
- **Interfaces:** `opencv_demo.py` (desktop webcam) and `app.py` (Flask browser app with camera and photo input).

## Architecture

```text
CSV datasets ──> preprocessing / label mapping ──> CNN training ──> saved Keras model
                                                                      │
Webcam or uploaded photo ──> MediaPipe hand box ──> grayscale crop ──> CNN probabilities
                                                                      │
                                  OpenCV overlay or Flask JSON / web UI <── predicted letter
```

The code is organized as a small research/demo project rather than a layered application with separate packages. The training scripts, model files, and interface programs are separate top-level files.

### Inference pipeline

1. **Get an image.** The desktop program reads frames from a webcam. The web page captures a browser-camera frame or lets a user choose a still photo, then sends it to the Flask server as image data.
2. **Find the hand.** MediaPipe Hands detects up to one hand. The project computes a bounding rectangle from its hand landmarks and adds padding around it. The CNN does not consume MediaPipe landmarks; it consumes the image crop.
3. **Prepare the crop.** OpenCV converts the crop to grayscale, resizes it to the model's input size (28 x 28), and scales pixel values to 0-1.
4. **Classify.** The Keras model returns probabilities for its 24 output indices. The largest probability selects the predicted letter; the web interface also displays the top three.
5. **Present the result.** The desktop app draws a bounding box and prediction. The Flask app returns the prediction, confidence, top-three list, and box as JSON for its browser UI.

The web page requests camera frames periodically; it is not a continuous video stream processed entirely in the browser. When using a remotely hosted web app, camera frames or chosen photos are sent to that server for inference.

### CNN architecture and rationale

The notebook defines the following `Sequential` model:

| Layer | Configuration | Purpose |
| --- | --- | --- |
| Input | 28 x 28 x 1 | One grayscale image |
| Convolution | 32 filters, 3 x 3, ReLU | Learn local edges and simple hand-shape patterns |
| Batch normalization | — | Normalize intermediate activations during training |
| Max pooling | 2 x 2 | Reduce spatial dimensions while retaining strong features |
| Convolution | 64 filters, 3 x 3, ReLU | Learn more complex combinations of visual features |
| Batch normalization | — | Stabilize intermediate activations |
| Max pooling | 2 x 2 | Further reduce spatial dimensions |
| Flatten | — | Convert feature maps into a vector |
| Dense | 128 units, ReLU | Combine learned features for classification |
| Dropout | 0.5 | Regularize the dense representation during training |
| Output | 24 units, softmax | Produce a probability distribution over the letters |

This compact CNN is suitable for small, grayscale, fixed-size images: convolution and pooling learn spatial patterns without requiring a large pretrained vision model. The notebook and fine-tuning script compile it with sparse categorical cross-entropy because labels are integer class indices.

### How many classes?

There are **24 machine-learning output classes**, not 26. The supported letters, in model output order, are:

```text
A B C D E F G H I K L M N O P Q R S T U V W X Y
```

The CSV uses original Sign Language MNIST labels `0-8` and `10-24`; label `9` (J) is absent. `train_model.py` sorts the labels present in the training data and maps them to contiguous model indices `0-23`. The applications map those output indices back to the letter list above.

There are **no user-defined Python `class` declarations** in the application or training scripts; the code is organized around functions. “24 classes” in this README refers to the classifier's letter categories.

## Training and evaluation

### Training data

The CSVs are from the [Sign Language MNIST dataset](https://www.kaggle.com/datasets/datamunge/sign-language-mnist). Each row has one integer label and 784 pixel values representing a 28 x 28 grayscale image. The supplied files are:

- `sign_mnist_train.csv` — 27,455 examples
- `sign_mnist_test.csv` — 7,172 examples

The runtime input comes from a hand crop in a camera/photo image, while the dataset contains small grayscale sign images. As a result, the benchmark and webcam inputs are not identical; lighting, background, scale, hand position, and crop quality can affect predictions.

### Reproducing the fine-tuning run

`train_model.py` fine-tunes the existing `cnn_sign_language_model.h5` checkpoint. It does not construct a fresh CNN. From the repository root, run:

```bash
python train_model.py
```

By default, the script:

1. Loads and validates both CSVs, checks the 28 x 28 pixel layout and label set, and normalizes pixels by 255.
2. Reserves a **stratified 15% validation split** from the training CSV (seed 42 by default).
3. Loads the initial model and verifies it expects 28 x 28 grayscale inputs and has 24 outputs.
4. Fine-tunes with Adam at learning rate `0.0001`, sparse categorical cross-entropy, and online augmentation: rotation up to 10 degrees, zoom up to 10%, and horizontal/vertical shifts up to 10%.
5. Uses a default maximum of 50 epochs and batch size 64. It saves the best validation-loss checkpoint to `cnn_sign_language_model_finetuned.keras`, stops early after validation loss stalls, and reduces the learning rate when progress plateaus.
6. Evaluates the original and fine-tuned model on the supplied test CSV and prints the metrics.

Options can be changed without editing the script:

```bash
python train_model.py --epochs 30 --batch-size 32
python train_model.py --help
```

The script also accepts `--train-csv`, `--test-csv`, `--initial-model`, `--output-model`, and `--seed`. The output path defaults to the model file used by the applications, so running training replaces that candidate output file; the initial `.h5` checkpoint is kept separate.

### Notebook and evaluation caveat

`sign_language.ipynb` documents the original from-scratch experiment: preprocessing, data visualization, CNN definition, augmentation, hyperparameter trials, evaluation, and export of `cnn_sign_language_model.h5`. Its hyperparameter search tries four learning rates (`0.0001`, `0.0005`, `0.001`, `0.005`) and three batch sizes (`32`, `64`, `128`); the notebook records `0.0001` and `32` as the best combination, then trains for up to 50 epochs with early stopping. The notebook tunes and early-stops using the provided test CSV as validation data. Therefore, its test-set score is not an independent estimate of generalization. `train_model.py` instead creates a validation split from the training CSV, but still reports test-set metrics after training; treat those figures as dataset benchmarks, not expected real-world webcam accuracy.

For project-specific model details and an up-to-date score, use the architecture and evaluation output from the actual checkpoint/run. The saved fine-tuned model may not match the results of a future training run.

## Run the applications

### Requirements

The pinned [requirements.txt](requirements.txt) contains the Flask web app and deployment dependencies, including TensorFlow CPU, NumPy, headless OpenCV, Pillow, and MediaPipe. Python 3.11.9 is recorded in [.python-version](.python-version).

Install dependencies and run the web app locally:

```bash
python -m venv .venv
# Activate the virtual environment for your operating system
python -m pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000`. Allow camera access for live recognition, or upload a still image. The model file `cnn_sign_language_model_finetuned.keras` must be present in the working directory. The web app requires MediaPipe for hand detection; the configured requirements install it.

### Desktop webcam demo

```bash
python opencv_demo.py
```

The desktop demo opens the default webcam and an OpenCV window. Press **Q** or **Esc** to quit, **F** to toggle mirroring, and **G** to toggle debug information. It smooths live predictions with a three-result majority vote and uses a 50% confidence threshold for display feedback. If MediaPipe is unavailable, this script uses a centered region instead of detecting a hand. A GUI-capable OpenCV installation is needed for `cv2.imshow`; the requirements file uses headless OpenCV for server deployment.

### Other entry points

- `opencv_demo_web.py` is another Flask interface patterned after the desktop demo. It uses MediaPipe and shares `/`, `/predict`, and `/health` routes with `app.py`.
- `app.py` is the primary web interface. Its page supports both browser-camera frames and photo upload.
- `train_model.py` is the command-line fine-tuning entry point.
- `sign_language.ipynb` is the exploratory training notebook.

## Repository map

| File | Role |
| --- | --- |
| [app.py](app.py) | Primary Flask app; image decoding, hand detection, preprocessing, model inference, browser UI, and HTTP endpoints |
| [opencv_demo.py](opencv_demo.py) | Desktop webcam inference with OpenCV overlays and optional MediaPipe detection |
| [opencv_demo_web.py](opencv_demo_web.py) | Alternate Flask web interface using similar inference behavior |
| [train_model.py](train_model.py) | Validated CSV loading, train/validation split, fine-tuning, checkpointing, and test evaluation |
| [sign_language.ipynb](sign_language.ipynb) | Original notebook for dataset exploration and from-scratch CNN experiments |
| [cnn_sign_language_model.h5](cnn_sign_language_model.h5) | Initial/original Keras model checkpoint used by `train_model.py` |
| [cnn_sign_language_model_finetuned.keras](cnn_sign_language_model_finetuned.keras) | Fine-tuned model loaded by the current applications |
| [sign_mnist_train.csv](sign_mnist_train.csv), [sign_mnist_test.csv](sign_mnist_test.csv) | Sign Language MNIST training and test datasets |
| [requirements.txt](requirements.txt) | Pinned runtime and web deployment dependencies |
| [render.yaml](render.yaml) | Render service build and Gunicorn start configuration |
| [apt-packages](apt-packages) | System packages listed for deployment environments |
| `american_sign_language.PNG`, `amer_sign2.png`, `amer_sign3.png` | ASL reference images |
| `Presentation_*.pdf`, `Presentation_*.pptx` | Project presentation materials |

## Web API and deployment

The Flask app exposes:

- `GET /` — serves the browser interface.
- `POST /predict` — accepts JSON containing an `image` data URL. `app.py` also accepts an optional boolean `mirror` field. Returns prediction, confidence, top three classes, and hand bounding box, or an error.
- `GET /health` — reports whether the model and MediaPipe hand detector are loaded.

`render.yaml` configures Gunicorn to import `app:app`. Note that `app.py` currently calls `initialize_app()` only inside its `if __name__ == '__main__'` block. Importing it through Gunicorn does not run that block, so the model and MediaPipe detector are not initialized by the configured Gunicorn command. The direct `python app.py` path does call initialization. The deployment startup needs to initialize these resources in an import-safe way before the Render configuration will serve predictions correctly.

## Design choices and limitations

- **CNN + grayscale input:** keeps the classifier small and aligns with the dataset's 28 x 28 grayscale format.
- **MediaPipe before classification:** isolates a hand region from a larger scene; the classifier itself remains a conventional image classifier.
- **Flask for the web version:** provides a small HTTP API and serves the UI without a separate frontend build system.
- **Separate training and inference scripts:** makes it possible to retrain or fine-tune the model independently from the desktop and web interfaces.
- **Static alphabet only:** there is no temporal model or sentence/word assembly, so motion signs (including J and Z) and continuous signing are out of scope.
- **Confidence is not a guarantee:** the 50% threshold is a UI feedback cutoff, not a calibrated measure of correctness.
- **Camera conditions matter:** the model was trained on dataset images, not every possible real-world camera, background, skin tone, pose, or lighting condition.
