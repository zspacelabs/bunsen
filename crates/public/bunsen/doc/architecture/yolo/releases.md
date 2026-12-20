### The releases bunsen builds

bunsen knows 45 Ultralytics releases by name, each a release file checked
against its digest: all five sizes of each generation's classifiers and
detectors, and of YOLO26's segmenters and depth estimators.

| task | YOLOv8 | YOLO11 | YOLO26 | data, input |
|---|---|---|---|---|
| classification | `yolov8n-cls` … | `yolo11n-cls` … | `yolo26n-cls` … | ImageNet-1k, 224 pixels, a centre crop |
| detection | `yolov8n` … | `yolo11n` … | `yolo26n` … | COCO's 80 classes, 640 pixels, letterboxed |
| instance segmentation | | | `yolo26n-seg` … | COCO, 640 pixels, letterboxed |
| semantic segmentation | | | `yolo26n-sem` … | Cityscapes' 19 classes, 1024 pixels, letterboxed |
| depth | | | `yolo26n-depth` … | metres, 768 pixels, squashed |

The classifiers are the conv net with a classification head, not the dense
model: the stages and, from YOLO11 on, C2PSA, then a `1x1` conv block to 1280
channels, a global average pool and a linear layer. Ultralytics' releases hold
more than bunsen builds: YOLOv8's and YOLO11's instance segmenters, whose
prototype branch bunsen doesn't lower, and pose and oriented-box models.
