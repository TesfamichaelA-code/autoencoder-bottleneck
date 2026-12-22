---
name: Latent explorer
description: A d = 2 autoencoder for 8×8 handwritten digits, set as an interactive type specimen.
colors:
  paper: "#fafaf8"
  ink: "#0d0d0d"
  muted: "#5e5e5a"
  rule: "#d8d8d6"
  surface: "#f0f0ee"
  teal: "#086c65"
  teal-soft: "#e3efed"
  pad-white: "#ffffff"
  pad-grid: "#ececea"
  pad-axis: "#9a9a96"
  lattice-gap: "#3a3a38"
  digit-black: "#000000"
  error: "#9b1c1c"
typography:
  display:
    fontFamily: "Open Sans, system-ui, sans-serif"
    fontSize: "clamp(34px, min(4.2vw, 7svh), 64px)"
    fontWeight: 700
    lineHeight: 1.04
    letterSpacing: "-0.025em"
  headline:
    fontFamily: "Open Sans, system-ui, sans-serif"
    fontSize: "clamp(26px, 2.6vw, 38px)"
    fontWeight: 700
    lineHeight: 1.1
    letterSpacing: "-0.02em"
  title:
    fontFamily: "Open Sans, system-ui, sans-serif"
    fontSize: "19px"
    fontWeight: 700
    lineHeight: 1.55
    letterSpacing: "-0.01em"
  lede:
    fontFamily: "Open Sans, system-ui, sans-serif"
    fontSize: "clamp(17px, 1.35vw, 20px)"
    fontWeight: 400
    lineHeight: 1.55
  body:
    fontFamily: "Open Sans, system-ui, sans-serif"
    fontSize: "17px"
    fontWeight: 400
    lineHeight: 1.55
  readout:
    fontFamily: "Fragment Mono, ui-monospace, monospace"
    fontSize: "clamp(30px, 3vw, 46px)"
    fontWeight: 400
    lineHeight: 1
    fontFeature: "\"tnum\""
  data:
    fontFamily: "Fragment Mono, ui-monospace, monospace"
    fontSize: "18px"
    fontWeight: 400
    lineHeight: 1.55
    fontFeature: "\"tnum\""
  label:
    fontFamily: "Fragment Mono, ui-monospace, monospace"
    fontSize: "13px"
    fontWeight: 400
    lineHeight: 1.3
    letterSpacing: "0.08em"
rounded:
  square: "0px"
  round: "50%"
spacing:
  gutter: "clamp(20px, 4vw, 56px)"
  stage: "clamp(24px, 3vw, 40px)"
  band: "clamp(40px, 6vw, 88px)"
  control-gap: "14px"
  cell-gap: "8px"
components:
  preset-button:
    backgroundColor: "{colors.paper}"
    textColor: "{colors.ink}"
    typography: "{typography.label}"
    rounded: "{rounded.square}"
    padding: "8px"
  preset-button-hover:
    backgroundColor: "{colors.surface}"
  preset-button-pressed:
    backgroundColor: "{colors.teal-soft}"
    textColor: "{colors.ink}"
  latent-pad:
    backgroundColor: "{colors.pad-white}"
    rounded: "{rounded.square}"
    width: "min(100%, 460px)"
  slider-thumb:
    backgroundColor: "{colors.teal}"
    rounded: "{rounded.round}"
    size: "18px"
  z-readout:
    textColor: "{colors.teal}"
    typography: "{typography.readout}"
  glyph-specimen:
    backgroundColor: "{colors.digit-black}"
    rounded: "{rounded.square}"
    width: "clamp(240px, min(34vw, calc(100svh - 400px)), 560px)"
  compare-thumb:
    backgroundColor: "{colors.digit-black}"
    size: "60px"
---

# Design System: Latent explorer

## Overview

**Creative North Star: "The Type Specimen"**

The latent space is shown the way a foundry shows a variable font: one huge glyph on paper, an axis control beside it, and the glyph changing under your hand. Here the glyph is an 8×8 digit drawn live by the trained d = 2 decoder, and the axes are the two numbers of the code z. Everything else on the page serves that one specimen.

The material is printed matter: paper ground, ink type, hairline rules dividing the page into square-cornered regions, no cards, no shadows, no rounded panels. Colour is almost absent. One teal, the course colour, marks the live code and nothing static. Numbers are set in a monospace face because they are measurements; prose is set in Open Sans because it is the trainer's deck typeface and the page sits next to those slides.

It rejects the category default for ML demos: a dark dashboard, neon scatter plots, metric cards and gradient accents.

**Key Characteristics:**
- One giant pixelated digit as the hero, rendered on a fixed 0-black/1-white grayscale.
- Paper, ink and hairlines; square corners everywhere except circular slider thumbs and the pad handle.
- Teal appears only where the live code is, or where the user is interacting.
- Monospace for every number, axis label and readout; sans for every sentence.
- One authored motion: a 650ms glide through latent space.

## Colors

A near-monochrome paper-and-ink palette with a single teal reserved for the live code.

### Primary
- **Course Teal** (#086c65): the live latent code. Pad handle, selected-cross ring and its dashed stem, slider thumbs and filled track, z₁/z₂ readouts, the pressed preset's border. Also the interaction signal: focus ring, link hover, text selection.
- **Teal Wash** (#e3efed): fill of the pressed preset button only.

### Neutral
- **Paper** (#fafaf8): page ground, preset button rest fill, sticky glyph bar on phones, the ring between slider thumb and track.
- **Ink** (#0d0d0d): headings, body, pad border, preset borders, the bold rule under table headers and above findings, test-digit crosses (at 55% opacity).
- **Muted Graphite** (#5e5e5a): ledes, intros, notes, labels, captions, footer, pad axis numerals.
- **Hairline** (#d8d8d6): every divider: header rule, stage/band rules, controls left border, table row rules, the unfilled slider track.
- **Pale Surface** (#f0f0ee): preset hover and the noscript notice.
- **Pad White** (#ffffff), **Pad Grid** (#ececea), **Pad Axis** (#9a9a96): the latent pad's ground, whole-number grid lines, and the z = 0 axis lines.
- **Lattice Gap** (#3a3a38): the 1-pixel gutter between decoded cells in the 12 × 12 lattice.
- **Fault Red** (#9b1c1c): the footer decoder check, shown only if the JS decoder disagrees with PyTorch.

### Named Rules
**The Live Code Rule.** Teal means "this is z right now, or this is what you are touching." It never colours static content, headings, decorations or data that does not move with the code.

**The Fixed Grayscale Rule.** Every digit canvas (glyph, compare pair, lattice) maps pixel value 0 to #000000 and 1 to #ffffff, unscaled per image, with `image-rendering: pixelated`. No colormap, no tint, no auto-contrast. Original test digits are divided by their 0 to 16 range first, then follow the same map.

## Typography

**Sans Font:** Open Sans (self-hosted variable, weights 300 to 800), fallback system-ui. A brand commitment matching the trainer's deck; the overused-font warning is ignored on purpose.
**Mono Font:** Fragment Mono 400 (self-hosted), fallback ui-monospace, with tabular figures. It sets every number, readout, axis label, nav link, table header and caption.

### Hierarchy
- **Display** (700, clamp(34px, min(4.2vw, 7svh), 64px), 1.04, -0.025em, balanced wrap): the single h1 headline.
- **Headline** (700, clamp(26px, 2.6vw, 38px), 1.1, -0.02em): band section headings.
- **Title** (700, 19px, -0.01em): finding headings; the brand mark uses 700 at 20px.
- **Lede** (400, clamp(17px, 1.35vw, 20px), muted, 46ch): the one sentence under the h1.
- **Body** (400, 17px/1.55; 16px under 640px): prose, intros at 64ch, list items at 58ch.
- **Readout** (Mono 400, clamp(30px, 3vw, 46px), 1): z₁, z₂ (teal) and brightest pixel (ink).
- **Data** (Mono 400, 18px): results table cells and slider outputs; compare stats at 12.5px.
- **Label** (Mono 400, 13px, 0.08em, uppercase, muted): measurement labels over readouts, the "Latent code z" panel heading at 15px; table headers at 12.5px/0.06em.

### Named Rules
**The Measurement Rule.** If it is a number, an axis name or a readout, it is Fragment Mono with tabular figures. If it is a sentence, it is Open Sans. Minus signs are the true U+2212 "−".

## Layout

Full-bleed bands divided by hairlines, with a side gutter of clamp(20px, 4vw, 56px). The first viewport is a two-column stage (1.2fr specimen, 1fr controls) split by a vertical hairline; the specimen column itself is a two-column grid of glyph and readouts. Below, `section.band` blocks pad at clamp(40px, 6vw, 88px). Prose measures cap at 46ch (lede), 64ch (intro) and 58ch (list items); controls cap at 520px, the pad at 460px, the table at 900px, findings at 1200px.

Breakpoints, all `max-width`:
- **1060px:** presets and compare stack; lattice, recon row and findings go to one column.
- **860px:** readouts move under the glyph in a row.
- **720px:** the stage becomes one column, and the glyph becomes a sticky bar at the top (paper fill, hairline below, glyph at min(100%, 34svh)) so the digit stays visible while the user works the pad.
- **640px:** body drops to 16px, the header wraps and hides the subtitle, table padding tightens.

## Elevation & Depth

Flat. There are no drop shadows anywhere. Depth comes from hairline rules and from the contrast between black digit canvases and the paper ground. The only `box-shadow` values are 1px rings that draw outlines (slider thumb ring, pressed preset inset), not elevation.

**Shadow Vocabulary:**
- `0 0 0 1px var(--teal)`: outline ring around the slider thumb.
- `inset 0 0 0 1px var(--teal)`: doubles the pressed preset's border to 2px without shifting layout.

**The Hairline Rule.** Regions are separated by 1px #d8d8d6 rules, never by fills, cards or shadows. A 1px ink rule marks a stronger break: under table headers and above each finding.

## Shapes

Square corners throughout: canvases, pad, buttons, table, sticky bar. Circles appear only for things that are points in latent space or that you grab: the slider thumbs (18px), the pad handle (r 15 with a 5px paper stroke) and the selection ring (r 20). Test digits are marked with small × crosses, not dots, so they read as plotted samples.

## Components

### Glyph specimen
The hero. An 8 × 8 canvas scaled to clamp(240px, min(34vw, calc(100svh − 400px)), 560px), pixelated, on black. Below it, a 140px 0-to-1 grayscale bar with mono 12px muted captions. Beside it, three readouts (mono label over large mono value).

### Latent pad
Square SVG, white ground, 1px ink border, crosshair cursor, `touch-action: none`. Light grid at whole-number codes, darker z = 0 axes, mono numerals at even values. Test digits as 55%-opacity ink crosses with a 14-unit invisible hit circle and a `<title>`. Teal handle; a selected cross gets a teal ring and a dashed teal stem to the handle. Keyboard: arrows step 0.1, Shift steps 0.5; focus ring offset 4px.

### Axis sliders
Three-column grid (2.2em label, track, 5.5em right-aligned mono output). 2px track, teal fill up to the value and hairline beyond; 18px teal thumb with a 3px paper ring and 1px teal outline.

### Presets
A 2-column grid of four mono buttons for the report's test IDs: paper fill, 1px ink border, square, 8px padding, a muted 11.5px sub-note. Hover fills Pale Surface. Pressed (`aria-pressed=true`) turns the border teal, fills Teal Wash and adds the inset ring. Focus uses the global 2px teal outline.

### Compare strip
Two 60px pixelated canvases (original, d = 2 reconstruction) with mono captions, then mono stats with per-image MSE for d = 2, 8, 16. With no selection it shows a sans hint explaining that a free point has no original.

### Lattice
A 12 × 12 canvas of decoded digits across the plane with 1px #3a3a38 gutters, pixelated, clickable (jumps the code there and scrolls back to the specimen). A side column of two short notes.

### Results table
Full-width, collapsed borders, right-aligned mono figures, left-aligned first column in sans. Mono uppercase muted headers over a 1px ink rule; hairline row rules. In each AE/PCA pair the lower error is set heavier (`td.best`), explained by a note under the table. A reference row (mean-image baseline) is muted at 15px.

### Findings
Three columns (one under 1060px), each a paragraph under a 1px ink top rule with a 19px bold sans heading. All figures are computed from data.js.

### Limits list
A plain bulleted list beside the reconstructions figure; each item leads with a bold phrase ("One seed.", "MSE favours blur.").

### Provenance footer
Muted 14px sans line items: AI-assistance note, the checkpoint's sha256 prefix in mono, and a live JS-vs-PyTorch decoder check in ink (or Fault Red on mismatch).

## Do's and Don'ts

### Do:
- **Do** render every digit on the fixed grayscale (0 = #000000, 1 = #ffffff) with pixelated scaling.
- **Do** keep teal (#086c65) for the live code and interaction states only.
- **Do** set every number in Fragment Mono with tabular figures and a true minus sign.
- **Do** divide regions with 1px #d8d8d6 hairlines and keep corners square.
- **Do** use the single 650ms ease-out glide (1 − 2^(−10t)) when the code jumps to a preset, cross or lattice cell, and jump instantly under `prefers-reduced-motion: reduce`.
- **Do** keep the glyph in view on phones with the sticky glyph bar under 720px.
- **Do** read every displayed number from data.js, never retype it.

### Don't:
- **Don't** add drop shadows, cards, rounded panels or gradient fills.
- **Don't** use a colormap, per-image auto-contrast or tint on any digit canvas.
- **Don't** use teal for headings, decoration or static data.
- **Don't** label regions of the plane or lattice as digit classes; the model never saw labels.
- **Don't** add a second authored animation; dragging and slider input update instantly.
