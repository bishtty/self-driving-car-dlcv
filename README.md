# Camera-Only Self-Driving Prototype: Steering and Road Perception

> Dashcam video in, steering-wheel angle out.
> A vision transformer learns to steer by imitating a human driver, while two YOLO11 models outline the lanes and road users in the same video.

**This repository explains the project: what it does, how it works and how well it performs. The source code is private.**

<!-- DEMO VIDEO: on github.com, edit this file, replace this whole comment with a "## Demo" heading, and drag the video in below it. -->

## At a glance

| | |
|---|---|
| **Task** | Predict the steering-wheel angle from a single front camera |
| **Data** | 45,406 dashcam frames from one drive, each labelled with the driver's steering angle |
| **Best model** | ImageNet-pretrained vision transformer + a small transformer over 4 frames (6.3 M parameters) |
| **Result** | **6.79°** mean error on road the model never trained on, vs. 10.99° for NVIDIA's PilotNet design and 15.22° for always answering "straight ahead" |
| **Perception** | Fine-tuned YOLO11m-seg for lanes, pretrained YOLO11s-seg for 80 object classes |
| **Tools** | PyTorch, TensorFlow, timm, Ultralytics YOLO11, OpenCV, Slurm on an HPC cluster (NVIDIA V100) |

## What it does

The system does two jobs on each dashcam frame:

1. **Steering.** A neural network predicts the steering-wheel angle a human driver would have used. It learns only from pairs of images and angles. Nobody tells it what a lane or a curve is. This approach is called *behavioural cloning*.
2. **Perception.** Two segmentation models outline the lane markings and the cars, people, bicycles, traffic lights and other objects in view.

The two jobs run side by side. Perception is for display only: the steering model does not use the detected lanes or objects.

## Architecture

### The full system

```mermaid
flowchart LR
    F["Dashcam frame<br/>455 × 256"]

    subgraph STEER["Steering"]
        P["Keep the road area<br/>resize to 200 × 66"] --> M["Steering network"]
        M --> A["Steering-wheel angle"]
    end

    subgraph PERC["Perception"]
        L["YOLO11m-seg, fine-tuned<br/>lane markings"]
        O["YOLO11s-seg, pretrained<br/>80 object classes"]
        L --> V["Masks, boxes<br/>and confidence scores"]
        O --> V
    end

    F --> P
    F --> L
    F --> O
    A --> D["On-screen display<br/>steering wheel + road overlay"]
    V --> D

    style M fill:#fdf1cc,stroke:#c98a00,stroke-width:2px,color:#000
```

### The best steering model

```mermaid
flowchart LR
    F1["Frame t − 21"] --> E
    F2["Frame t − 14"] --> E
    F3["Frame t − 7"] --> E
    F4["Frame t (now)"] --> E

    E["Vision transformer (DeiT-Tiny)<br/>pretrained on ImageNet<br/>same weights for every frame"] --> T["4 feature vectors<br/>one per frame, in time order"]
    T --> X["Temporal transformer<br/>4 layers, 4 attention heads"]
    X --> H["Linear layer"]
    H --> A["Steering angle<br/>for frame t"]

    style E fill:#fdf1cc,stroke:#c98a00,stroke-width:2px,color:#000
    style X fill:#dcebfb,stroke:#2b6cb0,stroke-width:2px,color:#000
```

## How it works

1. **Crop.** Only the bottom 150 rows of the frame are kept. The sky and treetops say little about steering.
2. **Resize.** The crop is scaled to 200 × 66 pixels with the same factor in both directions, so lane angles are preserved.
3. **Read each frame.** The vision transformer splits the image into 192 patches and turns them into one vector that describes the road. Because it was pretrained on ImageNet, it already knows useful visual features before it sees any driving.
4. **Look back in time.** A second, smaller transformer compares the current frame with three earlier ones (7, 14 and 21 frames back). This shows it how the road is moving, which a single picture cannot.
5. **Predict.** A final linear layer outputs the steering angle for the current frame.

During live driving, the three older frames would already have been processed, so each new frame would need only one pass through the vision transformer.

### Why these choices

I trained six network designs with the same training code and compared them on the same stretches of road. Two ideas made a clear difference:

- **Pretraining was the biggest gain.** The pretrained vision transformer cut PilotNet's error by 29%. A CNN-transformer hybrid trained from scratch did no better than PilotNet, so the gain comes from the pretrained features, not from attention alone.
- **Seeing earlier frames was the second.** It lowered the error on every test fold and made the steering 40% steadier from frame to frame.

Flipping and brightness augmentation did not help, and a backbone with 4× more parameters barely did.

## Results

The error is the mean absolute difference, in degrees of steering-wheel angle, between the model and the human driver.

| Model | Frames seen | Pretrained | Parameters | Mean error | Error removed vs. "always 0°" |
|---|:-:|:-:|---:|---:|---:|
| Always predict 0° (baseline) | – | – | – | 15.22° | – |
| CNN + transformer hybrid | 1 | no | 0.9 M | 11.31° | 26% |
| PilotNet (NVIDIA's CNN design) | 1 | no | 1.6 M | 10.99° | 28% |
| PilotNet layers + temporal transformer | 8 | no | 1.1 M | 9.92° | 35% |
| Vision transformer (DeiT-Tiny) | 1 | yes | 5.5 M | 7.85° | 48% |
| Larger vision transformer (DINOv2-S) | 1 | yes | 21.6 M | 7.77° | 49% |
| **Vision transformer + 4 frames** | **4** | **yes** | **6.3 M** | **6.79°** | **55%** |

The last two models were trained for 15 epochs with augmentation, the others for 30 epochs without it.

### Where the best model works, and where it doesn't

| Actual wheel angle | Share of frames | PilotNet error | Best model error |
|---|---:|---:|---:|
| 0–10° (straight) | 59% | 5.6° | **3.5°** |
| 10–45° (gentle curve) | 33% | 10.7° | **4.7°** |
| 45–90° (medium turn) | 5.5% | 23.6° | **11.4°** |
| 90–180° (sharp turn) | 1.8% | 111.1° | **83.5°** |
| over 180° (very sharp turn) | 0.5% | **189.9°** | 211.7° |

The best model halves PilotNet's error on gentle and medium curves. **No model handles sharp turns.** They are only about 2% of the drive, so there is little to learn from, and every model turns the wheel too little on them.

### How the models were tested

Neighbouring video frames are almost identical. If frames are split at random, nearly every test frame has a near-copy in the training set, and the score measures memory instead of driving. The project's original model scored 3.59° that way. A fair test of the same design gives about 11°.

All results above therefore use **blocked 5-fold cross-validation**:

- The drive is cut into blocks of 1,000 consecutive frames, and whole blocks are assigned to 5 folds.
- Training frames within 100 frames of a test block are dropped, so no near-copies cross the boundary.
- Each design is trained 5 times, so every part of the drive is used for testing once.

### Lane detection

The lane model was fine-tuned for 20 epochs and reached a mask mAP50 of 0.993 and a mask mAP50-95 of 0.956 on 85 validation images. Those images come from the same source as its training data, so expect lower accuracy on other roads and cameras.

## Limitations

- **This is a research prototype, not a system for real roads.** It predicts steering only. It has no braking, throttle or collision avoidance.
- **Tested on recordings only.** The models were scored on recorded frames and have never driven a car or a simulator, where small errors can add up.
- **One driver, one drive, one camera.** The results say nothing about other roads, weather or cars.
- **Scores are slightly optimistic.** Each design was trained once per fold, and the best epoch was chosen on the test frames. Differences under about 0.5° should be treated as noise.
- **The live demo still runs the original PilotNet model.** The best model has been evaluated on recorded frames but is not in the live demo yet.

## Next steps

- Give sharp turns more weight during training
- Put the best model into the live demo
- Train on more varied driving data
- Test closed-loop driving in a simulator such as CARLA
- Connect perception to control, for example braking for obstacles

## Credits

- M. Bojarski et al., NVIDIA, [*End to End Learning for Self-Driving Cars*](https://arxiv.org/abs/1604.07316) (2016): the PilotNet architecture
- Sully Chen, *Autopilot-TensorFlow*: the original codebase and dataset format this project started from
- [Ultralytics YOLO11](https://docs.ultralytics.com/): the segmentation models
- DeiT (Meta AI) and DINOv2 (Meta AI): the pretrained vision transformers, loaded through timm
- Roboflow: the lane dataset used for fine-tuning
- Ruche, the Paris-Saclay computing centre: the GPUs used for training

## Author

**Aayush Bisht**, MSc in Artificial Intelligence, CentraleSupélec
Portfolio: [aayushbishtt.github.io](https://aayushbishtt.github.io/)

The source code is not public. Questions about the project are welcome: please open an issue.

© 2026 Aayush Bisht. All rights reserved.
