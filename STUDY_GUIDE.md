# Study guide: autoencoder bottleneck (exam Thu 24 Dec 2026)

Read one section, cover the answers, and answer each question out loud. Every number here is quoted from
`results/` or from `docs/report.pdf`, which `build_docs.py` filled from those files. If a number ever disagrees with a
results file, the file wins.

---

## 1. The big picture in 60 seconds

An autoencoder is two small networks back to back: an **encoder** that squeezes a 64-pixel image into a code
**z** of d numbers, and a **decoder** that rebuilds all 64 pixels from z. It is trained to make the output x̂ equal
the input x. The input is its own target, so **no labels are needed**. A small d forces the model to keep only what
matters most for rebuilding the image. We compared d = 2, 8 and 16 under identical conditions:

- **2 → 8:** test MSE fell 38.8% (0.0531 → 0.0325), and d = 8 was better on 251 of 270 test images.
- **8 → 16:** test MSE *rose* 3.6% (0.0325 → 0.0337), and d = 16 was better on only 111 of 270 images.
- **Limits:** all three models picked epoch 30 (not converged), and we used one seed, so we cannot say d = 16 is worse in general.

---

## 2. Step by step: ideas, code and check questions

### Step 0: Environment
- `.venv` is the project's own Python and packages. `pyproject.toml` is what we *asked for* (3 pinned packages).
  `uv.lock` is what uv *installed*: all 23 packages, each with an exact version and a checksum. **uv.lock guarantees the examiner gets our exact versions.**
- torch comes from PyTorch's **CPU** index, because PyPI's default torch includes gigabytes of GPU libraries.
  `explicit = true` makes uv use that index *only* for torch. Without it, uv looked for `packaging` there, didn't find version 26.4, and failed.

**Q:** What does a seed do?
**A:** It fixes where the random number generator starts, so the "random" numbers come out the same every run. It fixes two things in training: the **starting weights** and the **batch order**. With different seeds, part of a difference between d = 8 and d = 16 could just be luck. A seed doesn't remove luck; it freezes one draw of it, which is why seed variation is a limitation.

### Step 1: Data (`load_splits`)
- The CSV holds row-major 8×8 images: `pixel_00..07` is the top row.
- `assert` checks the column order, the counts (1,797 = 1,257 + 270 + 270), the split names, that IDs are unique, and the pixel range 0–16. A crash now is better than training on bad data.
- `pixels / 16.0` scales to [0, 1], because the decoder ends in a **sigmoid**, which can only output values between 0 and 1.
- `x[split == s]` is a boolean mask: it keeps only the rows of one split. IDs are kept next to the pixels for labelling pictures, but they are **never** fed to the model.
- `imshow(..., vmin=0, vmax=1)`: matplotlib computes brightness as `(value − vmin)/(vmax − vmin)`. Without fixed limits it uses *each image's own* min and max, so a faint reconstruction whose brightest pixel is 0.5 would be drawn **pure white**. The fixed range keeps the same value the same grey in every panel, which is why the PDF demands "the same grayscale range".

**Q:** Original max 1.0 and reconstruction max 0.6, plotted without vmin/vmax. What's the wrong conclusion?
**A:** That the reconstruction is as bright and strong as the original. Both maximums would show as white.

### Step 2: Model (`Autoencoder`)
- 64 → 32 (ReLU) → d (linear) → 32 (ReLU) → 64 (sigmoid). `nn.Sequential` chains the layers, and `forward` is `decoder(encoder(x))`.
- A `Linear(a, b)` layer has a·b weights and b biases. **Parameters = 4,224 + 65·d**: 4,354 / 4,744 / 5,264.
  Each extra latent unit adds 32 encoder weights, 1 encoder bias, and 32 decoder weights = **65**. The decoder's 32 biases don't depend on d. For d = 3 the count is 4,419.
- Before training, every output is about 0.5. The weights start small and random, so the last layer's sums are near 0, and sigmoid(0) = 0.5 (the outputs ranged 0.393–0.628).

**Q:** Why must the hidden width (32) be bigger than every d?
**A:** So that z is the narrowest point, a true bottleneck. At d = 64 the code would be as wide as the image, so the network could nearly copy its input, and the narrowest layer would be the 32-unit hidden layer, not z.

### Step 3: Training (`train_model`, `mse`)
- Each batch: `zero_grad` (PyTorch *adds* gradients, so clear the old ones), then forward, then `mse_loss(model(xb), xb)` (target = input), then `backward` (compute gradients), then `step` (update the weights).
- One epoch = 20 updates (19 batches of 64 plus 1 of 41). Thirty epochs = 600 updates.
- After every epoch: **full-split** train and validation MSE, under `no_grad` + `eval()`.
- `if val_loss < best["val"]`: **strictly less**, so on a tie the earlier epoch stays. `deepcopy` saves a real copy, not a reference that training would keep changing.
- `set_seed()` before building each model gives fresh, repeatable weights (trained from scratch).
- **The DataLoader has its own generator.** Building a d = 16 model uses more random numbers than a d = 2 model. If shuffling shared the global random stream, the batch order would differ by d. With its own generator, **all three models see the same batch order**.
- **Flat stretch at about 0.073 (epochs 4–9):** the model is outputting the *average training digit* for every input. Proof: always predicting the mean training image gives validation MSE 0.0741. After epoch 10 the decoder starts using z.

### Steps 4–6: All three models, freeze, test
- `--stage train`: trains all three models and writes `loss_history.csv`, `loss_curves.png`, the checkpoints, and `frozen_setup.json` (setup + selected epochs + **SHA-256 fingerprints** of the checkpoints).
- The freeze was committed and pushed (**6a73f73**) *before* the test stage ever ran (**6da36c0**). That's the git evidence that we didn't tune on test.
- `--stage test` refuses to run if a checkpoint's fingerprint no longer matches, then computes test MSE (mean over all 270 × 64 values), per-image MSE, and the reconstruction figure.
- Figure IDs: the two smallest test IDs **5, 13**, plus the d = 2 model's two worst **1572, 732**, shown for every model.
- Reproducibility: two training runs were byte-identical, and a **fresh clone** of the public repo with one command reproduced every results file byte for byte. One CPU thread removes thread-count differences in floating-point sums.

---

## 3. Design choices and alternatives (expect these questions)

| Choice | Why | Alternative, and why not |
|---|---|---|
| Hidden width 32 | Matches the training demo. Wider than every d. Small model for 1,257 images. | 64/128: more overfitting risk. Deeper: more to tune and justify, with no clear need. |
| ReLU hidden | Simple, standard; the gradient doesn't shrink for positive inputs | tanh/sigmoid gradients shrink at large inputs; LeakyReLU adds a setting to justify |
| Linear latent | Every code value stays usable, positive or negative | ReLU on z can kill a unit, which is half the code at d = 2; tanh bounds it for no gain |
| Sigmoid output | Outputs stay in (0, 1) like the targets | Linear output can predict −0.2 or 1.3 that must then be clipped. Catch: sigmoid never reaches exactly 0. |
| MSE loss | It's the metric we report, and the trainer's choice | BCE (often sharper) or L1 (less blur): we'd train on one quantity and report another |
| Adam | Adapts the step size per weight, works without tuning; used in the demo | SGD (the PyTorch tutorial): usually needs a tuned learning rate or more epochs |
| Learning rate 0.001 | Adam's default, fixed in advance, the same for all three models | Tune on validation: legitimate but not done (a limitation). **Never** tune on test. |
| Full-split train loss after each epoch | Same weights and same moment as validation, so the two are comparable | Average of batch losses: cheaper, but mixes weights from across the epoch |
| Checkpoint rule | Validation is unseen data. The rule was fixed in advance. Earliest on ties. | Just take epoch 30: same answer here, but no protection against overfitting |

---

## 4. Results you must be able to read

| d | Params | Selected epoch | Validation MSE | Test MSE |
|---|---|---|---|---|
| 2 | 4,354 | 30 | 0.0565 | 0.0531 |
| 8 | 4,744 | 30 | 0.0355 | 0.0325 |
| 16 | 5,264 | 30 | 0.0366 | 0.0337 |
| average image | 0 | – | 0.0741 | 0.0729 |

- Test MSE is lower than validation MSE for every model, because the test split is slightly easier (even the average-image reference is lower on test).
- d = 2 is 27.1% better than the average-image reference, so its two numbers carry real information.
- **ID 1572** (MSE 0.122 / 0.080 / 0.074): a small loop with a dark hole, and a stem slanting left. d = 2 gives a dim blob that never reaches white. *Every* model fills the hole. d = 16 also loses the loop's left side.
- **ID 732** (0.109 / 0.049 / 0.038): a top arc, a dark gap, a crossbar and a tail. d = 8 and d = 16 fill the gap with grey and fade the middle of the crossbar. Here d = 16 beats d = 8, the opposite of the overall ranking.
- **Lesson:** small codes lose contrast first, then thin strokes and the gaps between strokes. Reconstructions drift toward a "typical" digit. MSE rewards blurry averages.

---

## 5. Likely exam questions (practice out loud)

1. *Why can you train without labels?* The target is the input. The loss compares x̂ with the same image's own pixels.
2. *What is in the bottleneck?* d real numbers per image, the encoder's summary. It isn't designed to be readable, only useful for rebuilding the image.
3. *Why did d = 16 not beat d = 8?* We don't know, and we did not test any explanation. Candidates: not converged at epoch 30 (both still improving), one-seed noise, or 8 dimensions may already capture most of what this decoder can use. We report it honestly and don't generalise.
4. *Is the comparison fair when parameter counts differ?* Only d changes. That adds 65 parameters per dimension, which we report (4,354 → 5,264). A bigger code always means a slightly bigger model.
5. *How do you know you didn't tune on test?* The settings were fixed in advance. Checkpoints are chosen on validation. The freeze commit (6a73f73) was pushed before the test commit (6da36c0). The test stage checks the checkpoint fingerprints.
6. *How would you show the latents are useful?* Freeze the encoder, use digit labels only for evaluation, train a simple classifier on train codes, tune on validation, and report test accuracy against raw-pixel, PCA and untrained-encoder baselines, across several seeds. For retrieval, measure precision@k.
7. *What is the difference between validation and test?* Validation is used to *decide* (pick checkpoints). Test is used *once* to *report*. If you decide using test, the test score becomes optimistic.
8. *Why is the training loss lower than validation?* The model is fitted to the training images. The gap is small (about 0.003), so there's no overfitting.
9. *What happens with d = 64?* The code is as wide as the input, so copying becomes easier and there is no real compression. With hidden width 32, the hidden layer would become the bottleneck.
10. *Walk me through one training step.* zero_grad → forward → MSE(x̂, x) → backward → step.

---

## 6. Talk plan (8 minutes) and demo (4 minutes)

**Talk, one slide each (docs/slides.pdf):**
1. Problem and data (1 min): no labels, the fixed splits, the /16 scaling.
2. Model (1.5 min): walk the diagram, the 65-parameter rule, why each activation.
3. Protocol (2 min): reseeding, the same batch order, the checkpoint rule, freeze before test (commits).
4. Results (2 min): the table, 2→8 vs 8→16, the reconstructions, the two failures.
5. Limitations (1.5 min): not converged, one seed, MSE blur, and what evidence is needed next.

**Demo (about 4 minutes):**
1. `uv run python autoencoder.py`: the whole pipeline in about 10 seconds. Point at the count checks, the selected epochs and the test MSEs.
2. Open `results/loss_curves.png` and `results/reconstructions.png`.
3. Show `results/frozen_setup.json` (the fingerprints) and `git log --oneline` (freeze before test).
4. If anything fails live, every saved output is already in `results/` and `docs/`.

---

## 7. Extension 1: PCA baseline (pre-registered); numbers in `extension/RESULTS.md`

- **What PCA is:** find the k directions in 64-pixel space along which the training images vary most (via an SVD of the
  mean-subtracted train data). Encode an image as k numbers, its position along those directions, and decode by walking
  back. It is the **best possible linear autoencoder**: no linear encoder–decoder with a k-number code has lower squared error on the training data.
- **Protocol:** the predictions were confirmed by you and pushed (commit 0e8ae97) before any PCA code existed. PCA is fitted on train only, has no randomness and no settings, and writes only to `extension/`.
- **Result: all 4 predictions held.** PCA vs AE test MSE: k = 2 −1.1% (a tie, PCA better on 137/270 images), k = 8 −26.8%, k = 16 −66.9% (PCA better on 269/270), with far fewer parameters (64k + 64).
- **What to say:** "Under the required 30-epoch budget our nonlinear autoencoder does not beat the best linear compression. PCA keeps improving from 8 to 16, so the data does reward a bigger code. Our autoencoder's flat 8 → 16 result is consistent with it not having converged. It does not show nonlinear autoencoders are worse in general."
- **Visible detail:** PCA with 16 components keeps the dark gap in ID 732 and part of the hole in ID 1572, which every autoencoder filled in.

**Q:** Why can't a linear autoencoder beat PCA, yet a nonlinear one can in principle?
**A:** PCA is the optimum *among linear maps* for squared error. A nonlinear network can represent curved relationships that no linear map can, so it has the *capacity* to do better. Capacity is useless if training hasn't found good weights, and 30 epochs wasn't enough here.

---

## 8. The web page (`web/index.html`): what to say in the demo

- **Link:** https://tesfamichaela-code.github.io/autoencoder-bottleneck/ (also works offline: open `web/index.html` directly, which is your fallback if the exam room has no internet).
- **What it is:** the frozen d = 2 decoder re-written in about 10 lines of JavaScript (`web/decoder.js`): Linear(2→32), ReLU, Linear(32→64), sigmoid. `export_web_data.py` loads `ae_d2.pt` through the same fingerprint check as the test stage and exports its weights plus the 270 encoded test digits.
- **Proof it's the same model:** on load, the page decodes three points that PyTorch also decoded, and the footer shows the gap ("matches PyTorch to within 2.0e-6"). The gap comes only from rounding the weights to 6 decimals.
- **Demo path (about 90 s):** drag the point, and the digit morphs. Click ID 1572 (the d = 2 worst), and it glides there, showing original vs output and the per-image MSE for all three models. Scroll to the grid ("the whole plane"), then to the results table (PCA beats the autoencoder at every size: narrowly at 2, clearly at 8 and 16).
- **Careful wording:** the dots are *encoded test digits*. The model never saw labels; any regions that look like particular digits emerged from reconstruction alone. The grid shows smooth change because the decoder is a continuous function of z.
