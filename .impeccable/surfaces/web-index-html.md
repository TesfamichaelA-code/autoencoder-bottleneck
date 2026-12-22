---
version: 1
slug: "web-index-html"
primary_target: "web/index.html"
related_targets: []
---

# Surface brief: web/index.html (latent explorer)

- Scope: one static page, `web/index.html`, plus `web/data.js` exported from the frozen results. Published via GitHub Pages and works offline from file.
- Mode: experience. The explorer leads; a results section follows below.
- Audience: the presenter in a live 4-minute demo (projected), then examiners and the trainer on their own.
- Job: make "a 2-number code draws a digit" tangible in seconds, then show the held-out comparison honestly.
- Proof: the frozen `ae_d2.pt` decoder running live; test digits encoded as dots; numbers from `results/` and `extension/` only.
- Constraints: fixed grayscale (0 black, 1 white) for every digit; no labels implied; keyboard operable; reduced motion respected; no server.

## Direction contract

- **THESIS:** The latent space as a type specimen. One giant digit morphs live while you drag a 2-number code, the way a specimen's glyph thickens under its axis slider. It refuses the category default: a dark dashboard with a neon scatter plot and metric cards.
- **OWN-WORLD:** Paper ground, ink-black type, hairline dividers, square cells, no shadows and no cards. One teal (#086c65, the course colour) is reserved for the live code: the handle, the active slider track, and the z readout. Open Sans sets the prose. A monospace face sets every number, axis label and readout, because they are measurements.
- **STORY:** The examiner sees a huge digit beside a latent pad, drags the handle, and watches the digit change. They read z₁ and z₂, tap a test ID to compare the original with its reconstruction and its MSE, scroll to the decoded grid across the whole plane, then reach the results table with its limitations.
- **FIRST VIEWPORT:** Left 55%: headline and one-line lede, then the giant 8×8 digit as the specimen glyph. Right 45%: the latent-code panel, with a square pad showing 270 test-digit dots and a teal handle, z₁/z₂ range sliders with mono values, and a row of four test-ID presets. The primary action is dragging the pad handle.
- **FORM:** Interactive type specimen (competitive challenger variable-font-specimen, chosen by the user on the decision page); seed:862448f99854e00c.
- **FINISH:** "unreviewed and undocumented is unfinished; this build ends with the finish review, the verdict, DESIGN.md, and every shipping raster carrying its provenance"
