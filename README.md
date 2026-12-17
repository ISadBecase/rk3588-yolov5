# Rk3588-yolo

在香橙派max（瑞芯微3588）部署yolov5进行实时目标检测，单一简单目标识别40帧

部署流程：pt->onnx->rknn

TODO:转kmodel，rk3588实现yolo加速，高速读流与推流

## 相关链接

[airockchip/yolov5源码](https://github.com/airockchip/yolov5)

[rknn-toolkit2编译工具链](https://github.com/airockchip/rknn-toolkit2)

[CSDN pt转rknn指南](https://blog.csdn.net/weixin_51651698/article/details/130187558)

[CSDN YOLOv5普通训练](https://blog.csdn.net/m0_62237233/article/details/127328106)

> [!WARNING]
> 1. 项目陈旧，相关细节请依照最新的第三方使用说明
>
> 2. rknn部署训练所需的yolov5源码与ultralytics/yolov5源码有区别，谨记使用[airockchip/yolov5](https://github.com/airockchip/yolov5)进行训练
>
> 3. rknn-toolkit2建议使用原生linux/WSL转码，本人未尝试虚拟机

## 详细

1. ### 环境

   建议使用Anconda搭建Python运行的虚拟环境，根据显卡选择anconda的版本
   
   ```python
   # 按照yolov5源文件，运行命令安装依赖包
   pip install -r requirements.txt
   ```

3. 在yolov5-master文件夹新建`VOCData`文件夹存放数据，`VOCData`文件夹下确保有`Annotations`文件夹存放xml标签，`images`文件夹存放图片，将原始数据集存放进于`images`

4. 可选: 可使用labelimg标记数据，在`\labelImg\data\predefined_classes.txt`修改标签名，将labelimg的xml存放路径设置为`Annotations`，images选取路径

5. 运行程序`yolov5-master\VOCData\split_train_val.py`划分数据集

6. 运行程序`yolov5-master\VOCData\text_to_yolo.py`将.xml文件转为.txt文件 ，需要修改`classes`和底部的部分文件路径设置(参考公开博客)，生成`labels`文件夹和`dataSet_path`文件夹

7. 修改 `yolov5-master/data/myvoc.yaml`，填写训练集和验证集的路径，设置 `nc`（类别数）和 `names`（类别名称）。`names` 的顺序应与第 6 步中的 `classes` 一致。

8. 确认 `yolov5-master/VOCData/` 下已有 `kmeans.py`。修改 `clauculate_anchors.py` 中的 `FILE_ROOT`、`ANCHORS_TXT_PATH` 和 `CLASS_NAMES`，运行该脚本生成 `anchor.txt`。

9. 如果使用 YOLOv5s 训练，打开 `yolov5-master/VOCData/anchor.txt`，将 `Best Anchors` 中的宽高值四舍五入后，按原顺序填入 `yolov5-master/models/yolov5s.yaml` 的 `anchors`，同时将 `nc` 改为与 `myvoc.yaml` 一致的类别数。

10. 预训练权重已放在 `yolov5-master/weights/yolov5s.pt`，无需重复下载。

11. 在 `yolov5-master` 目录下打开终端，运行以下命令开始训练（Windows 和 Ubuntu 通用）。

    ```shell
    python train.py --weights weights/yolov5s.pt --cfg models/yolov5s.yaml --data data/myvoc.yaml --epoch 200 --batch-size 8 --img 640 --device 0 --workers 0
    ```

> [!WARNING]
> 显存不足时，可适当减小 `--batch-size`。这里以 200 轮为例，实际训练轮数可根据验证集表现调整，避免欠拟合或过拟合。

12. 训练完成后，在 `yolov5-master/runs/train/` 下找到本次训练生成的实验目录（如 `exp3`），训练好的权重保存在该目录的 `weights/best.pt` 中。

13. （可选）使用 `detect.py` 检验模型效果。将 `--weights`、`--source` 和 `--data` 的默认值分别改为训练好的权重、测试图片和数据集配置文件的实际路径，然后运行 `detect.py`。

    ```python
    parser.add_argument("--weights", nargs="+", type=str, default=ROOT / "runs/train/exp3/weights/best.pt", help="model path or triton URL")
    parser.add_argument("--source", type=str, default=ROOT / "VOCData/images/1_1.jpg", help="file/dir/URL/glob/screen/0(webcam)")
    parser.add_argument("--data", type=str, default=ROOT / "data/myvoc.yaml", help="(optional) dataset.yaml path")
    ```

14. 打开 `yolov5-master/models/yolo.py`。如果当前版本提供了训练和导出两套 `forward` 实现，按原文所用版本的顺序，导出 ONNX 前注释掉下方的 `forward`，取消上方 `forward` 的注释。

> [!WARNING]
> 再次训练前，记得注释掉上方的 `forward`，取消下方 `forward` 的注释。具体位置可参考 [CSDN 的 PT 转 RKNN 指南](https://blog.csdn.net/weixin_51651698/article/details/130187558)中的截图。

15. 将第 12 步得到的 `best.pt` 复制到 `yolov5-master` 目录，在该目录下打开终端，运行以下命令导出 ONNX 模型（Windows 和 Ubuntu 通用）。

    ```shell
    python export.py --rknpu --weights best.pt --img 640 --batch 1 --include onnx --opset 12
    ```

    确认已生成 `best.onnx` 和 `RK_anchors.txt` 后，可删除 `yolov5-master` 根目录下临时复制的 `best.pt`，保留训练目录中的原始权重。

> [!WARNING]
> 此步骤使用 [airockchip/yolov5](https://github.com/airockchip/yolov5)。Ultralytics 官方版 YOLOv5 的导出脚本不支持 `--rknpu` 参数，直接运行上述命令会报错，无法生成 `RK_anchors.txt`。

16. ### Linux 端

    使用 RKNN-Toolkit2 将 `best.onnx` 转为 `best.rknn`（步骤待补充）。

17. ### RK3588 端

    在香橙派 Max 上部署 `best.rknn`，进行实时目标检测（步骤待补充）。

