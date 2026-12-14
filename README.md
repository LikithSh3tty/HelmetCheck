<div align="center">

# HelmetCheck

**No helmet, no gate. A neural network small enough for an ESP32 decides who gets through.**

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21-FF6F00?logo=tensorflow&logoColor=white)
![TFLite](https://img.shields.io/badge/TFLite-int8-FF6F00?logo=tensorflow&logoColor=white)
![Android](https://img.shields.io/badge/Android-7.0+-3DDC84?logo=android&logoColor=white)
![Kotlin](https://img.shields.io/badge/Kotlin-1.9-7F52FF?logo=kotlin&logoColor=white)
![ESP32](https://img.shields.io/badge/ESP32--S3-ESP--IDF%205-E7352C?logo=espressif&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-demo-FF4B4B?logo=streamlit&logoColor=white)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LikithSh3tty/HelmetCheck/blob/main/HelmetCheck_TinyML_QAT.ipynb)

</div>

A helmet compliance gate for two-wheeler riders. A camera at the gate watches the spot where a rider's head appears, and a tiny convolutional network sorts what it sees into `helmet`, `no_helmet` or `background` (nobody there). The gate opens only when the model is confident about a helmet across several frames in a row.

Everything comes out of one notebook. It downloads the data, cleans it, trains the model, quantizes it to 8-bit integers, and then writes out the things you deploy: an Android app, an ESP-IDF firmware project for ESP32 camera boards, and a Streamlit demo for the browser. The Android app is already built and sitting in this repo.

The part that took the most care is the data. Public helmet datasets are full of repeated photos, and if the same photo lands in both training and test, the accuracy looks great and means nothing. So every image is perceptually hashed, near-copies are tied together into groups, and a whole group always goes to the same side of the split.

**Try it:** [download HelmetCheck.apk](https://github.com/LikithSh3tty/HelmetCheck/raw/main/HelmetCheck.apk) and install it on an Android phone.

## What it does

- **Classifies a rider's head in three ways.** `background` is a class of its own, so an empty scene has a proper answer instead of being forced into helmet or no helmet.
- **Runs entirely on the device.** The model is a 614 KB int8 TFLite file. Frames are processed in memory on the phone or the microcontroller, with no server involved.
- **Opens on evidence, not on one lucky frame.** The helmet probability has to clear 0.90 in at least 4 of the last 5 frames, and then the gate stays open for 3 seconds.
- **Deploys from one source.** The notebook writes the threshold, crop size, class order and voting rule into the Android and ESP32 code, so both targets follow the same rules as the trained model.
- **Measures what matters at a gate.** Alongside accuracy it reports how often the gate would open for the wrong person and how often it would turn away a rider who is wearing a helmet.

## How a frame becomes a decision

```
                 camera frame
                      │
                      ▼
          ┌───────────────────────┐
          │  centre square crop   │   60% of the shorter side
          └───────────┬───────────┘
                      ▼
          ┌───────────────────────┐
          │  resize to 96×96 RGB  │
          │  scale to [-1, 1]     │   pixel / 127.5 - 1
          │  quantize to int8     │   256-entry lookup table
          └───────────┬───────────┘
                      ▼
          ┌───────────────────────┐
          │  MobileNetV2 (int8)   │   width 0.35, 614 KB
          └───────────┬───────────┘
                      ▼
       background │ helmet │ no_helmet
                      │
                      ▼
            P(helmet) ≥ 0.90 ?        one vote per frame
                      │
                      ▼
          4 of the last 5 votes yes?
              │                │
             yes               no
              ▼                ▼
        gate opens for     gate stays
          3 seconds          closed
```

- **Centre crop.** The camera is fixed, so the rider's head shows up in a known place. Looking only at that square means the model never has to search the frame.
- **Lookup table.** A pixel has just 256 possible values, so the quantized version of each is computed once at startup. After that, preparing a frame is a table lookup per channel with no floating point.
- **Voting.** One blurry frame can fool any classifier. Asking for 4 out of 5 smooths that out. When the gate opens the votes are cleared, so the next rider starts from zero.

### Why a classifier and not a detector

An object detector finds heads anywhere in the image, but it is heavy for a microcontroller. At a gate the location is already known, so detection is work nobody needs. The datasets come with bounding boxes, which makes it possible to cut out every labelled head and train a much smaller network on a simpler question: what is in this square?

## The data

Three public datasets, all downloaded by the notebook:

| Source | Dataset | Images | Used for |
|---|---|---|---|
| Kaggle | [`andrewmvd/helmet-detection`](https://www.kaggle.com/datasets/andrewmvd/helmet-detection) | 764 | riders with and without helmets |
| Kaggle | [`andrewmvd/hard-hat-detection`](https://www.kaggle.com/datasets/andrewmvd/hard-hat-detection) | 5,000 | bare heads only, as extra `no_helmet` examples |
| Hugging Face | [`cute-face/bike-helmet-dataset`](https://huggingface.co/datasets/cute-face/bike-helmet-dataset) | 1,376 | more variety in riders |

Hard hats are left out on purpose. A construction helmet is not a riding helmet, and the model should not learn that it is.

### From photos to training crops

1. **Parse the annotations.** Pascal VOC XML and COCO JSON are read into one format, and label names like `With Helmet`, `Without Helmet` and `head` are mapped onto the project's classes.
2. **Find the duplicates.** Every image gets a 64-bit perceptual hash. Images whose hashes differ by 6 bits or fewer are joined into a group with union-find, and images with identical hashes are kept only once. Out of 7,140 images, 1,487 were dropped as duplicates and 5,516 groups remained. 611 of those groups contained images from more than one dataset, which is exactly the kind of leak that is easy to miss.
3. **Cut the heads out.** Each labelled head becomes a square crop with a random margin of 1.3 to 2.4 times the box size, so the model sees heads both close up and further away. Heads under 20 pixels are skipped.
4. **Add background.** Random patches are taken from rider photos, rejecting any patch that covers a head.
5. **Split by group.** `StratifiedGroupKFold` keeps the classes balanced while guaranteeing that a group never crosses from one split to another. An assertion checks it.

| Class | Train | Validation | Test |
|---|---|---|---|
| `background` | 511 | 95 | 92 |
| `helmet` | 713 | 124 | 96 |
| `no_helmet` | 789 | 161 | 174 |
| **Total** | **2,013** | **380** | **362** |

During training the crops are augmented to look like they came from a cheap gate camera: scale jitter, flips, changes in brightness, contrast, saturation and hue, low-resolution blur, the occasional grayscale frame, and sensor noise.

## The model

The network is **MobileNetV2** at width 0.35 with a 96×96×3 input, followed by global average pooling, dropout and a 3-way softmax. It has 414,051 parameters. Training runs in three stages:

1. **Train the head.** The ImageNet backbone is frozen and only the new classifier learns, for 12 epochs at a learning rate of 1e-3.
2. **Fine-tune the top.** The last 60 backbone layers are unfrozen at 1e-4, with batch normalization kept frozen. Early stopping watches the validation loss and restores the best weights.
3. **Quantization-aware training.** `tensorflow-model-optimization` inserts fake-quantization into the network, so the forward pass feels int8 rounding while the gradients pass straight through it. This runs for 8 epochs at 1e-5.

![Float model training curves](docs/float-training.png)

### Getting to int8

Microcontrollers want integers. The notebook builds two fully integer models from the same network so they can be compared:

- **Post-training quantization (PTQ)** takes the finished float model and rounds it, using 500 training images to work out the range of each activation.
- **Quantization-aware training (QAT)** continues training with the rounding simulated, so the weights can adjust to it.

Both take int8 in, use int8 weights and activations throughout, and give int8 out. The converted QAT model needs only six operations: `ADD`, `CONV_2D`, `DEPTHWISE_CONV_2D`, `FULLY_CONNECTED`, `MEAN` and `SOFTMAX`. The firmware registers exactly those, which keeps it small.

## Results

Measured on the 362 held-out test crops. Here a frame counts as a gate opening when `helmet` is the top class.

| Model | Size | Accuracy | Macro F1 | False open | Helmet rejected |
|---|---|---|---|---|---|
| TFLite float32 | 1,569.1 KB | 88.67% | 0.886 | 9.02% | 13.54% |
| TFLite PTQ int8 | 608.2 KB | **89.23%** | **0.888** | **6.39%** | 15.62% |
| TFLite QAT int8 (in the app) | 613.8 KB | 76.80% | 0.783 | 26.69% | **7.29%** |

**False open** is the share of `no_helmet` and `background` crops that would open the gate. That is the dangerous mistake. **Helmet rejected** is the share of helmeted riders who would be refused, which is annoying but safe.

![Model size and accuracy comparison](docs/model-comparison.png)

Going to int8 makes the model about 2.6 times smaller, and PTQ does it with no loss of accuracy. QAT is the more interesting result: in this run it finished behind PTQ. Adding fake quantization knocked the network back to about 38% training accuracy in its first epoch, and at a learning rate of 1e-5 it spent all 8 epochs climbing. Validation accuracy was still rising when training stopped, which points to a schedule that was too short and too gentle.

![Quantization-aware training curves](docs/qat-training.png)

The confusion matrices show where the difference comes from. The QAT model calls 62 of the 174 bare heads a helmet, where the float model does so for 20.

| Float32 | QAT int8 |
|---|---|
| ![Float32 confusion matrix](docs/confusion-float32.png) | ![QAT int8 confusion matrix](docs/confusion-qat-int8.png) |

### Choosing the gate threshold

Taking the top class is not strict enough for a gate, so the helmet probability has to clear a threshold. The notebook tries values from 0.30 upwards on the **validation** set and keeps the lowest one where at most 2% of the wrong crops get through. That gave **0.90** for the QAT model. On the test set:

| QAT int8 rule | False open | Helmet rejected |
|---|---|---|
| Top class | 26.69% | 7.29% |
| P(helmet) ≥ 0.90 | 4.89% | 59.38% |

These are single-frame numbers. The threshold trades convenience for safety: far fewer wrong openings, at the cost of refusing more helmeted riders on any one frame. The 4-of-5 vote is then applied on top of it on the device.

## Project layout

```
HelmetCheck/
├── HelmetCheck_TinyML_QAT.ipynb   # the whole pipeline, with its outputs saved
├── HelmetCheck.apk                # ready-to-install Android app (debug build)
├── docs/                          # charts from the notebook, used in this README
└── README.md
```

Running the notebook creates a `helmetcheck_outputs/` folder with everything else:

```
helmetcheck_outputs/
├── helmetcheck_int8.tflite        # the QAT int8 model used by the app and firmware
├── ptq_int8.tflite                # post-training quantized model
├── float32.tflite                 # float baseline
├── float_model.h5                 # Keras model before quantization
├── deploy_config.json             # classes, threshold, crop and voting settings
├── labels.txt
├── model_comparison.csv
├── android/                       # Kotlin source, layout and Gradle snippets
└── esp32_firmware/                # complete ESP-IDF project
    ├── main/
    │   ├── main.cc                # camera, inference, voting and gate output
    │   ├── model_data.cc          # the model as a C array
    │   ├── model_ops.h            # only the operations the model uses
    │   └── model_config.h         # board, threshold and voting settings
    ├── CMakeLists.txt
    └── sdkconfig.defaults*
```

## Running it

### 1. The Android app

You need Android 7.0 or newer.

1. Download [HelmetCheck.apk](https://github.com/LikithSh3tty/HelmetCheck/raw/main/HelmetCheck.apk) on the phone and open it. Android will ask you to allow installs from your browser or file manager.
2. Grant the camera permission.
3. Point the back camera so the rider's head fills the yellow box.

The bar at the bottom shows the decision, the top class with its probability, `P(helmet)`, and how many milliseconds the inference took. Green means the gate is open, red means no helmet, and dark means it is still waiting for a confident answer.

### 2. The notebook

1. Open it with the Colab badge at the top and pick a GPU runtime (Runtime, Change runtime type, T4 GPU).
2. Click the cell that starts with `%%writefile /content/helmetcheck_app.py` and choose **Runtime, Run before**. That covers setup, training, evaluation and both exports, and downloads `HelmetCheck_deploy.zip` at the end.

The datasets are public, so no Kaggle account is usually needed. If Kaggle does ask for one, run `kagglehub.login()` in a new cell. If you need to start again after the imports have run, restart the runtime first: QAT needs Keras 2, and that has to be selected before TensorFlow loads.

Most things worth changing live in the configuration cell:

| Setting | Default | What it controls |
|---|---|---|
| `BOARD` | `XIAO_ESP32S3_SENSE` | which ESP32 camera board the firmware targets |
| `EPOCHS_QAT`, `LR_QAT` | 8, 1e-5 | the quantization-aware training schedule |
| `MAX_FALSE_OPEN` | 0.02 | allowed false opens when picking the threshold |
| `ROI_FRACTION` | 0.6 | how much of the frame the gate looks at |
| `SMOOTH_WINDOW`, `SMOOTH_REQUIRED` | 5, 4 | the voting rule |
| `GATE_OPEN_MS` | 3000 | how long the gate stays open |

To try the model on your own photos, put them in `my_gate_test/helmet/`, `my_gate_test/no_helmet/` and `my_gate_test/background/`. Section 13 scores them with the same centre crop the devices use.

### 3. The browser demo

The Streamlit demo takes an uploaded photo or a webcam shot and shows the decision next to the exact 96×96 image the model saw. You can switch between the three models, move the threshold, and let it search a photo for the head.

After the steps above, run the `%%writefile` cell, then add and run this one:

```python
!pip install -q streamlit
app_path = Path("/content/helmetcheck_app.py")
test_df.to_csv(OUT / "test_split.csv", index=False)
```

Then run the launch cell (section 16.2). It prints a public link that works on a laptop or a phone while the Colab session is alive. The cell after it stops the demo, so leave that one until you are finished.

### 4. The ESP32 firmware

You need ESP-IDF 5.1 or newer and one of the supported boards: **XIAO ESP32S3 Sense**, **ESP32-S3-EYE** or **AI-Thinker ESP32-CAM**. Set `BOARD` before running the notebook, unzip the result, and then:

```bash
cd helmetcheck_outputs/esp32_firmware
idf.py set-target esp32s3      # use esp32 for the AI-Thinker ESP32-CAM
idf.py build flash monitor
```

The TensorFlow Lite Micro and camera components are fetched during the build. The serial monitor prints the class, `P(helmet)`, vote count, gate state and latency for every frame.

| Board | Gate pin |
|---|---|
| XIAO ESP32S3 Sense | GPIO 1 (D0) |
| AI-Thinker ESP32-CAM | GPIO 13 |
| ESP32-S3-EYE | not assigned, set `GATE_GPIO` in `main.cc` |

The gate pin goes high while the gate is open. Connect it to a relay module or a driver, not directly to a motor. Mount the camera at head height near the stop line so the rider's head fills the centre of the frame, because that is the framing the model was trained on.

### 5. Rebuilding the APK

The last code cell (section 14.4) installs JDK 17, the Android SDK and Gradle inside Colab, assembles the project from the exported sources and downloads a fresh `HelmetCheck.apk`. The first build takes around 8 to 12 minutes.

## Things I'd add next

- A longer QAT schedule with a higher starting learning rate, since the curves show it had not finished learning.
- Picking the deployed model automatically from the comparison table, so the best int8 version is always the one that ships.
- A test set photographed at a real gate, including night scenes, caps, turbans and helmets carried in the hand.
- Latency and memory measurements from each supported ESP32 board.

## Author

**Shetty Likith Rajesh**, M.Sc. AI & ML, CHRIST University. Built as a TinyML project.
