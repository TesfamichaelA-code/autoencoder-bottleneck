# Checklist

Where each item comes from: **[PDF]** the assignment (the source of truth), **[Slide n]** Birhane's deck, **[Me]** my own rules for this project.
Tick an item only when it is done *and* we have checked it.

## A. Data — [PDF §1, Slide 10]
- [x] A1. Load `data/digits_autoencoder.csv` (sample_id, split, pixel_00..pixel_63, row-major).
- [x] A2. Check the counts in code: 1,797 total; train 1,257 / validation 270 / test 270.
- [x] A3. Check the pixel range in code: integers 0–16.
- [x] A4. Convert to float and divide by 16, so every image is a 64-value vector in [0, 1].
- [x] A5. Use the same preprocessing for all three runs.
- [x] A6. Train updates the weights, validation picks the checkpoint, test measures the final result only. Never mix them.
- [x] A7. Treat ID and split as metadata only: they are never fed to the model. No labels are used.

## B. Model — [PDF §1, Slides 3–5]
- [x] B1. A fully connected autoencoder in PyTorch: encoder, then latent vector z (size d), then decoder, then reconstruction x̂.
- [x] B2. Train the encoder and decoder together to reconstruct the normalized input (the target is x itself).
- [x] B3. Explain and justify (with the alternative for each): layer sizes, activations, optimizer, learning rate, reconstruction objective.
- [x] B4. Check the shapes for a batch: [64, 64] → [64, d] → [64, 64].

## C. Experiment: d = 2, 8, 16 — [PDF §2, Slide 19]
- [x] C1. One final model per d ∈ {2, 8, 16}.
- [x] C2. 30 epochs each, batch size 64, seed 42.
- [x] C3. Identical for all three: hidden-layer design, optimizer, learning rate, objective, training procedure, shuffle policy. Only d changes.
- [x] C4. Train each model from scratch (fresh initialization, reseeded).
- [x] C5. Record train loss and validation loss every epoch (saved to a file).
- [x] C6. Select each model's checkpoint with the lowest validation loss; on a tie, take the earliest epoch.
- [x] C7. Report the trainable parameter count of each model and use it when interpreting the results.
- [x] C8. Freeze the setup (config plus selected checkpoints, saved) **before** evaluating the test set.

## D. Test evaluation — [PDF §3]
- [x] D1. Test MSE for each selected checkpoint, averaged over all test images × all 64 pixels.
- [x] D2. Evaluate the test set once, after the freeze, and save the numbers to a results file.
- [x] D3. Reconstruction figure: the **same test IDs for every model**, all on the **same grayscale range**.
- [x] D4. Include the two smallest test IDs as a fixed reference.
- [x] D5. Include the two test images with the highest per-image MSE under the d = 2 model, shown for all three models.
- [x] D6. Never tune anything on the test set. If the setup changes after we see test results, say so in the report. [Me]

## E. Deliverables — [PDF "Submit one package"]
- [x] E1. A runnable script covering data loading, training, validation, test evaluation and figure generation, run with **one command**. [PDF + Me]
- [x] E2. A README with setup, run command, expected dataset location, package versions and random seed.
- [x] E3. A README line: "The code was written with AI assistance; I reviewed each step." [Me + PDF disclosure rule]
- [x] E4. A report of about 2 pages covering: preprocessing, architecture, parameter counts, settings, results, **two failure analyses**, limitations.
- [x] E5. The report answers, with metrics *and* images: [PDF "Explain the evidence"]
  - [x] E5a. Why can we train without digit labels?
  - [x] E5b. What image details are lost with a smaller representation?
  - [x] E5c. Did a larger latent dimension improve held-out reconstruction in our runs?
  - [x] E5d. What separate evaluation would be needed to claim the latents help classification, retrieval or another downstream task?
- [x] E6. The report carries the same AI-assistance disclosure and cites its sources (scikit-learn Digits, PyTorch optimization tutorial). [PDF]
- [x] E7. Saved results: training/validation curves, test MSE by dimension, paired original/reconstruction images (embedded in the report or as separate files).
- [x] E8. About 5 slides: problem & data, model, comparison protocol, results, limitations.
- [x] E9. Every number in the report and slides comes from a results file the script wrote. Nothing is retyped by hand. [Me]

## F. Reproducibility — [PDF criterion + Me]
- [x] F1. Seed torch, numpy, random and the DataLoader generator with 42.
- [x] F2. Use a local `.venv` (uv) with pinned versions of torch (CPU), numpy and matplotlib. → Python 3.12.13, torch 2.16.0+cpu, numpy 2.5.5, matplotlib 3.11.2; `pyproject.toml` + `uv.lock`, clean rebuild tested.
- [x] F3. Prove it: run the full script twice and get identical numbers (diff the result files). → training stage: two runs byte-identical (histories, checkpoints, freeze file). Fresh clone of the public repo + single command reproduced every results file byte-identical.

## G. Presentation — Thu 24 Dec 2026 — [PDF]
- [ ] G1. 0–8 min explain, 8–12 min demo/walkthrough, 12–18 min Q&A, 18–20 min feedback.
- [ ] G2. Bring the saved outputs so a demo failure is covered.
- [ ] G3. Be able to explain every line and every design choice (6 criteria × 0–4: conceptual, implementation, experimental design, interpretation, reproducibility, presentation).

## H. Going beyond — only after A–F are done and frozen [Me]
- [x] H1. Choose the extension(s). → PCA baseline at k = 2, 8, 16 (pre-registered), then an interactive web page.
- [x] H2. Write down predictions **before** running.
- [ ] H3. Keep the extension separate from the graded results (own folder and own results files).
- [ ] H4. Report honestly whether each prediction held.
