from ultralytics import YOLO, RTDETR

model = YOLO('yolov13_C3k2_DCNv4_Dysample13.yaml')

#model = RTDETR('rtdetr-l.yaml')

#model = YOLO('yolov12n.yaml')

#Train the model
results = model.train(
  data='./broiler.yml',
  epochs=600, 
  batch=32, 
  imgsz=640,
  scale=0.5,  # S:0.9; L:0.9; X:0.9
  mosaic=1.0,
  mixup=0.0,  # S:0.05; L:0.15; X:0.2
  copy_paste=0.1,  # S:0.15; L:0.5; X:0.6
  device="0",
)

# results = model.train(
#   data='./undodd.yml',
#   epochs=600, 
#   batch=32, 
#   imgsz=640,
#   scale=0.5,  # S:0.9; L:0.9; X:0.9
#   mosaic=0.0,
#   mixup=0.0,  # S:0.05; L:0.15; X:0.2
#   copy_paste=0.1,  # S:0.15; L:0.5; X:0.6
#   device="0",
# )

# results = model.train(
#   data='./broiler.yml',
#   epochs=600, 
#   batch=16, 
#   imgsz=320,
#   scale=0.9,  # S:0.9; L:0.9; X:0.9
#   mosaic=1.0,
#   mixup=0.0,  # S:0.05; L:0.15; X:0.2
#   copy_paste=0.5,  # S:0.15; L:0.5; X:0.6
#   device="0",
# )

# # Evaluate model performance on the validation set
# metrics = model.val('coco.yaml')

# # Perform object detection on an image
# results = model("path/to/your/image.jpg")
# results[0].show()