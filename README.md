## Office-Goods Classifier (Part B)

Python project to train and run an office item image classifier using transfer learning (ResNet-50). Supports training, evaluation, and inference from image files or a live webcam. Reports accuracy, macro-F1, and a confusion matrix.

### Classes (example set)
- stapler
- scissors
- notebook
- pen
- pencil
- tape_dispenser
- calculator
- mouse

You can choose 6–10 classes. Arrange raw data as `data/raw/<class_name>/*.jpg`.

### Setup
1) Create venv and install deps (Windows PowerShell):
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Prepare dataset splits
Option A) Generate a tiny synthetic starter dataset (for quick testing):
```powershell
python -m src.dataset_utils generate_synthetic --classes stapler scissors notebook pen pencil tape_dispenser calculator mouse --num_per_class 40 --out_dir data\raw
```

Option B) Download images from URLs listed in a CSV with headers `url,label`:
```powershell
python -m src.dataset_utils download_from_csv --csv path\to\urls.csv --out_dir data\raw
```

Option C) Place your own images under `data/raw/<class>`.

Then create train/val/test CSV splits:
```powershell
python -m src.dataset_utils split
```

If the above module entry is not available, run the training script once; it will error with a clear message if splits are missing. Alternatively, you can manually create CSVs with headers `filepath,label` into `data/splits/train.csv`, `val.csv`, and `test.csv`.

### Train
```powershell
python .\src\train.py --train_csv data\splits\train.csv --val_csv data\splits\val.csv --out models\resnet50_office_goods.pth
```

### Evaluate
```powershell
python .\src\evaluate.py --csv data\splits\test.csv --weights models\resnet50_office_goods.pth --out_dir assets
```
Outputs:
- `assets/classification_report.txt`
- `assets/confusion_matrix.csv`

### Inference
- Image file:
```powershell
python .\src\infer.py --weights models\resnet50_office_goods.pth --image path\to\image.jpg --save assets\pred.jpg
```

- Webcam:
```powershell
python .\src\infer.py --weights models\resnet50_office_goods.pth --webcam --cam_index 0
```

### Dataset card
Fill in `DATASET_CARD.md` with details: sources, class definitions, counts, licenses, collection notes, and known limitations. If the dataset is large, upload to a cloud drive and paste the link here.

### Troubleshooting
- On Windows without CUDA, training runs on CPU and will be slower.
- If OpenCV cannot open the camera, try a different `--cam_index` or close other apps using the webcam.
- If `torchvision` cannot download pretrained weights, ensure internet access or set `pretrained=False` in `src/config.py`.
- If memory errors occur, reduce `batch_size` in `src/config.py`.


