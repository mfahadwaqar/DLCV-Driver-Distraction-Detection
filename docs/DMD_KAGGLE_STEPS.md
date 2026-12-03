# Kaggle run: DMD frontal distraction fine-tuning

Prepared Nov 13. Local CPU test fold (hold out driver gA/5, 3 epochs) lifted the unseen
driver from 0.04 to 0.45-0.50 macro-F1 (noisy between epochs) while State Farm
validation fell from 0.82 to about 0.77. This run repeats it on GPU for all three
held-out drivers and trains the final all-driver model.

1. **Upload the bundle.** Kaggle > Datasets > New Dataset. Upload
   `kaggle/dmd_finetune_bundle.zip` (241 MB; Kaggle unzips it). Title:
   `dlcv-dmd-finetune-bundle`, visibility **Private**.
2. **Open the notebook.** Upload or open `notebooks/train_distraction_dmd.ipynb` in
   Kaggle, attach that dataset, set Accelerator to a GPU (T4 is fine), Internet off.
3. **Preflight.** Run All with `RUN_TRAINING = False`. Expect: 6460 DMD frames,
   `{'train': 2000, 'val': 600}`, `Preflight OK`.
4. **Train.** Set `RUN_TRAINING = True`, Run All. Eight runs (4 drivers x 2 State Farm
   mixes), 5 epochs each; expect roughly 15-30 minutes on a T4.
5. **Download** `dmd_finetune_results.zip` from the Output panel and put it in
   `results/incoming/`. Tell me when it is there.

The bundle holds only DMD frames from the three downloaded drivers, the selected State
Farm checkpoint, and a 2,600-image State Farm train/validation sample. No State Farm
test images are included.
