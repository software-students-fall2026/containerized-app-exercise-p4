# Pretrained models

Run `pipenv run python download_models.py` from the machine learning client
directory after installing its dependencies. The script downloads the weights,
checks their SHA-256 hashes against OpenCV Zoo's published Git LFS metadata,
and checks that OpenCV can load both networks. Downloaded weights are ignored by
Git; the download script and this source information belong in the repository.

| Model | Purpose | Source | License |
| --- | --- | --- | --- |
| YuNet, March 2023 | Detect a face and five facial landmarks | [OpenCV Zoo YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | [MIT](https://github.com/opencv/opencv_zoo/blob/main/models/face_detection_yunet/LICENSE) |
| MobileFaceNet FER, July 2022 | Classify facial expressions | [OpenCV Zoo FER](https://github.com/opencv/opencv_zoo/tree/main/models/facial_expression_recognition) | Apache 2.0, as stated in the model directory's README; [license text](https://github.com/opencv/opencv_zoo/blob/main/LICENSE) |

Loading a model successfully only checks that OpenCV can read it. Predictions
on actual photos and the connection to the web app are verified separately.

The recognizer follows the official Python example's RGB normalization, five
alignment reference points, input name `data`, and seven-class label order.
Its similarity transform is implemented using a four-parameter least-squares
fit. The model's `surprised` class is returned as `surprise` to match the game.

For the fixed expression-model SHA in the download script, inspection of the
ONNX graph shows `label` is produced directly by a final `Gemm` layer; no Softmax
node is present. The recognizer applies stable Softmax once to obtain its
`confidence` field. This is a normalized model score, not measured accuracy.
