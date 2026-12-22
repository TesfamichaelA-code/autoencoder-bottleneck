# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

Static HTML/CSS/JS in `web/`, with no build step and no server, published from the public repo with GitHub Pages. It must also work when opened offline from the file on the presenter's laptop. The d = 2 decoder runs in the browser from weights exported by a Python script.

## Users

- **Primary:** Tesfamichael (i-Cog Labs trainee) presenting a live 4-minute demo on Thu 24 Dec 2026, driving the page on a laptop or projector while the examiners and the trainer, Birhane Gulilat, watch.
- **Secondary:** the examiners and the trainer, who open the GitHub Pages link on their own before or after the talk and need the page to explain itself.

## Product Purpose

Make the assignment's central idea tangible: a 2-number code is enough to draw a digit-like image, and bigger codes reconstruct better up to a point. Success means an examiner understands what "the latent space" is within seconds of dragging the point, and can see the real held-out results without leaving the page.

## Positioning

It runs the student's *own* trained, frozen d = 2 decoder, with weights fingerprinted in `results/frozen_setup.json`, live in the browser. Every number shown is read from the saved results files, never retyped.

## Operating Context

It's used during a 20-minute assessed presentation (8 min talk, 4 min demo, 6 min Q&A, 2 min feedback), next to `docs/slides.pdf` and `docs/report.pdf`. It may be projected, so it has to be readable from a distance. The venue may not have internet.

## Capabilities and Constraints

- Latent explorer: drag or click a point in the 2-D latent plane, and the decoder redraws the 8×8 digit live. Encoded test digits are shown as reference dots, with the IDs and per-image MSE from the saved files.
- Results section: test MSE for d = 2, 8, 16; the PCA baseline at k = 2, 8, 16; and the reconstruction images, all from `results/` and `extension/`.
- The grayscale is always fixed to 0 = black, 1 = white, to match the report's rule.
- No digit labels are used anywhere. The dataset has none, and the page must not imply the model knows digit classes.
- Terminology follows the trainer's slides: encoder, decoder, latent vector z, d, reconstruction x̂, MSE.

## Brand Commitments

Course materials use Open Sans and a teal accent (#086c65) in Birhane's deck. The report and slides already follow it.

## Evidence on Hand

`results/test_results.json`, `results/per_image_test_mse.csv`, `results/checkpoints/ae_d2.pt`, `results/reconstructions.png`, `results/loss_curves.png`, `extension/pca_results.json`, `extension/pca_reconstructions.png`. There are no testimonials or external claims, and none should be invented.

## Product Principles

1. Honest first: show only numbers from saved files, and state the limitations (not converged, one seed) next to the results.
2. Understand in seconds: one obvious interaction (drag the point) carries the main idea.
3. Demo-proof: works offline, with no server, and loads instantly.
4. The student must be able to explain every part of the page.

## Accessibility & Inclusion

The page must work with a keyboard (arrow keys move the latent point), have visible focus, readable contrast when projected, and respect reduced-motion preferences.
