## Dataset Card: Office-Goods

### Summary
- Purpose: Image classification for common office items (one object per image).
- Intended use: Coursework demo for Part B; not for safety-critical use.

### Classes
List your 6–10 classes and short definitions. Example:
- stapler: hand-held device for joining pages with staples
- scissors: cutting tool with two blades and handles
- notebook: bound paper notebook or notepad
- pen, pencil, tape_dispenser, calculator, mouse, ruler

### Collection
- Sources: own photos (smartphone), open-license images (links), synthetic augmentations.
- Hardware: camera model(s), lighting conditions.
- Procedure: background, distance, angle; single object per frame.

### Splits
- Describe split strategy (stratified train/val/test), sizes and counts per class.
- Provide CSVs in `data/splits/`. If hosted externally, link download here.

### Preprocessing
- Resized to 224x224 for training; normalization mean/std = ImageNet.
- Augmentations: flips, color jitter.

### Ethical/Legal
- Licensing for external images; attribution if required.
- No faces/PII intentionally collected.

### Known limitations
- Limited backgrounds; potential bias to specific surfaces and lighting.
- Single-object assumption; multi-object scenes not supported.

### Metrics
- Report accuracy and macro-F1 on test set.
- Include confusion matrix and brief error analysis.



