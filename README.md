智慧农业-果园柑橘成熟度检测数据集，1586张，提供yolo，voc，coco三种标注方式
图像尺寸:640*640![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/098a8895ee2c4b2682b92477454451d8.png)

类别数量:2类
训练集图像数量:1126; 验证集图像数量:317； 测试集图像数量:143
类别名称: 每一类图像数 ，每一类标注数
ripe orange 成熟: 790,16806
unripe-orange 不成熟: 780,5465
image num: 1586![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/765cca470ae546aeab1da3910829c84a.png)


模型代码：模型训练使用yolov11n训练，50个epoch训练结果，map如描述图所示。![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/edd38ac4be2b48b0b2e4e3f7ef927f95.png)
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/d5bbdde2906c459da6794a5dee84a6aa.png)

qt界面：运行界面采用pyqt编写，本项目已经训练好模型，配置好环境后可直接使用，运行效果见描述图像![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/cd6f238d0ea7451284937418926748b8.png)



# 果园柑橘成熟度检测数据集![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/f6b6beab7038432f852563413bad806f.png)

## 数据集基础信息表
|项目|参数|
| ---- | ---- |
|数据集名称|果园柑橘成熟度检测数据集|
|图像总量|1586张|
|图像尺寸|640 × 640|
|标注格式|YOLO‑TXT、VOC‑XML、COCO‑JSON|
|任务类型|果园果实目标检测、柑橘成熟度识别、智慧农业采摘辅助|
|类别总数|2类|
|训练集|1126张|
|验证集|317张|
|测试集|143张|

## 类别标签对照表![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/ba8b3f7e198e418e8d0390c653b7cb9e.png)

|英文标签|中文标签|含该类别图像数|标注框总数|
|---|---|---|---|
|ripe‑orange|成熟柑橘|790|16806|
|unripe‑orange|未成熟柑橘|780|5465|

## 关键词![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/1bc8a1559af6422192ccc2c546bba411.png)

智慧果园、柑橘成熟度识别、果树果实检测、无人机果园巡检、自动采摘、YOLOv11、农业视觉检测、果实分级

## 应用场景
1. **果园无人机巡检**：航拍果园画面，自动区分成熟与未成熟柑橘，辅助果农判断采摘时机
2. **果园采摘机器人**：视觉识别成熟果实，实现选择性自动化采摘
3. **果园产量预估**：统计成熟柑橘数量，提前预判果园总产量
4. **科研训练数据集**：复杂枝叶遮挡、光照变化场景下水果目标检测算法研究

## YOLO yaml配置 citrus.yaml
```yaml
path: ./
train: images/train
val: images/val
test: images/test

names:
  0: ripe-orange
  1: unripe-orange
```

## YOLOv11‑n训练代码
```python
from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO("yolo11n.pt")
    results = model.train(
        data="citrus.yaml",
        epochs=50,
        imgsz=640,
        batch=8,
        device=0,
        workers=2,
        project="citrus_result",
        name="yolov11n_train"
    )
```

## 推理检测代码
```python
from ultralytics import YOLO

model = YOLO("runs/detect/yolov11n_train/weights/best.pt")
#图片检测
model.predict(source = "test.jpg",conf = 0.25,save = True)
#视频检测
model.predict(source = "orchard.mp4",conf = 0.25,save = True)
```

## PyQt5可视化系统简易代码
```python
import sys
from PyQt5.QtWidgets import QApplication,QMainWindow,QPushButton,QFileDialog
from ultralytics import YOLO

class CitrusDetect(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("柑橘成熟度检测系统")
        self.resize(1200,800)
        self.model = YOLO("best.pt")
        self.btn = QPushButton("选择图片检测",self)
        self.btn.clicked.connect(self.detect_img)

    def detect_img(self):
        path,_ = QFileDialog.getOpenFileName()
        if path:
            self.model.predict(source=path,save=True)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = CitrusDetect()
    win.show()
    sys.exit(app.exec_())
```

## 环境依赖
```
python>=3.8
torch
ultralytics
opencv-python
PyQt5
numpy
```

