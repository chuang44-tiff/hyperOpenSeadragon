# hyperOpenSeadragon — Multi-Channel Fluorescence & Hyperspectral Image Viewer

[![Tests](https://github.com/chuang44-tiff/hyperOpenSeadragon/actions/workflows/tests.yml/badge.svg)](https://github.com/chuang44-tiff/hyperOpenSeadragon/actions/workflows/tests.yml)

![hyperOpenSeadragon Logo](image.png)

hyperOpenSeadragon is a browser-based viewer for multi-channel fluorescence and hyperspectral microscopy images. It lets you blend up to 16 channels in real time, assign custom colors to each channel, and adjust gain — all from a single web page with no software to install.

## What It Does

- **Real-time channel blending** — Toggle channels on/off, pick a color for each, and adjust gain to highlight structures of interest. Changes appear instantly.
- **Z-stack navigation** — Switch between focal planes using a slider.
- **H&E and Masson Trichrome rendering** — Apply virtual histology stains as post-processing on top of your fluorescence data [1], with an editable colour for each stain.
- **Tone mapping** — Choose between a knee-curve (preserves intensity ratios) or Reinhard (smooth compression for publication figures).
- **Denoise** — Optional edge-preserving GPU denoise with a 0–100 strength slider. It is display-only: your tile data is never modified.
- **Save snapshots** — Export the current view as a PNG with an optional scale bar.
- **Pan, zoom, and rotate** — Explore your full-resolution image at any magnification, just like a digital slide scanner.
- **Linear spectral unmixing** — Load a spectral unmixing matrix to decompose overlapping fluorescence spectra into pure component channels. The matrix editor is built into the viewer.
- **Spectrum Inspector** — Inspect the spectrum of a pixel by right-clicking the image. Then click "Add to Matrix" to add the spectrum to the unmixing matrix.
- **PICASSO unmixing** — Apply iterative non-negative unmixing [2].
- **Multi-class annotation** — Draw pixel-accurate masks over the image with a polygon or brush tool, and export them as label images for training or downstream analysis.

![Spectrum Inspector panel showing per-channel intensities at a clicked pixel](spectrumInspector.png)

## New in v3.7.1

- **Citation, contributing and the JOSS paper** — documentation only, no code changes. Cite hyperOpenSeadragon with [`CITATION.cff`](CITATION.cff) (GitHub's **Cite this repository** button reads it); the JOSS paper is in [`paper/`](paper/paper.md). Also new: [contributing guide](CONTRIBUTING.md), [code of conduct](CODE_OF_CONDUCT.md), [changelog](CHANGELOG.md) and [third-party notices](THIRD_PARTY_NOTICES.md) for the bundled libraries. See [References](#references) below.

## New in v3.7

- **Editable virtual stains** — H&E and Masson Trichrome now run entirely on the GPU and have their own controls under Post-Processing: k, the stain gains, unmix (H&E) and the hue, saturation and value of each stain, with a live colour swatch and a **Reset** button. Change a stain's colour to switch style or to suit your eye; H&E and Trichrome keep separate settings, and your edits stay when you turn a stain off and on again. The defaults render exactly as before. A dataset can ship its own stain style with `defaultStainHE` / `defaultStainTrichrome` in the DATASET CONFIGURATION block. The old CPU filter code is gone, so the filter script is smaller and stains switch on faster; page loads also no longer log a 404 from the optional PICASSO server check. To use this in an existing dataset folder, regenerate its viewer HTML and replace its `openseadragon/` folder together. See [Viewer Controls](#viewer-controls) below.

## New in v3.6

- **Try it with no data of your own** — the repository now ships a small synthetic demo dataset (`demo_data/`: 16 channels, two z-levels, 8.8 MB), and `zstackHyper.html` opens it as shipped. Its unmixing matrix, `demo_data/unmix_matrix.txt`, can be loaded from the Linear Unmixing panel. `make_demo_data.py` regenerates it. A test suite (`tests/`) now covers the viewer pages, the tile generator, the demo dataset and a headless-browser check of the viewer, and runs on every push and pull request; run it with `python -m unittest discover -s tests -t .` (see [tests/README.md](tests/README.md)). See [Getting Started](#getting-started) below.

## New in v3.5.2

- **Annotation survives a narrow window** — with annotation on, shrinking the browser window until the side panel covered the whole viewer froze the image and the drawn shapes until the page was reloaded. The viewer now keeps drawing and the shapes reappear when the window is widened again. See [Annotation](#annotation) below.

## New in v3.5.1

- **Faster first view, less GPU memory** — the viewer now loads minified copies of the OpenSeadragon and filter scripts (falling back to the full files if a minified copy is missing) and waits until the visible view has finished loading before fetching the neighbouring z-levels. On a slow 5 Mbit/s link the first tile appears about 40% sooner (8.3 s to 4.8 s on the 12-channel demo) and the view is sharp about a third sooner; peak GPU memory drops by 28% (12 channels) to 53% (16 channels). Rendering is pixel-identical to v3.5. The trade-off: on a slow link, switching z-level within roughly the first 20 seconds after the page loads can take a few seconds longer, because the neighbouring z-levels have not been fetched yet. It also fixes a stale image on the first Linear Unmixing Apply with more than 4 outputs and when re-enabling Denoise or H&E. To get the faster scripts in an existing dataset folder, copy the updated `openseadragon/` folder into it. See [Getting Started](#getting-started) below.

## New in v3.5

- **Every channel survives zoom-out** — tile generation no longer drops packed channels at coarse zoom levels. Before, a dataset whose channel count was not a multiple of 4 showed its last tile source black at the home view, and a sparse 4th channel blacked out the other three wherever it was empty. Full-resolution tiles are unchanged, but **packed RGBA datasets generated by older versions should be regenerated** to fix their zoomed-out levels. This release also simplifies the viewer, renderer and tile-generator code, with no intended change to how they look or behave. See [Getting Started](#getting-started) below.

## How It Works

hyperOpenSeadragon runs entirely in your web browser. It uses [OpenSeadragon](https://openseadragon.github.io/) for tiled image display and a custom WebGL renderer for GPU-accelerated channel blending. Your images are pre-processed into tiled pyramids (Deep Zoom Image format), so even very large whole-slide images load smoothly.

**Demo link:** [https://imstore.circ.rochester.edu/hyperOSD/zstackHyper.html](https://imstore.circ.rochester.edu/hyperOSD/zstackHyper.html) - 12-channel hyperspectral image of a mouse knee from the high-throughput hyperspectral imaging paper [4].
The image was acquired using our custom high-speed silicon photomultiplier array [4].

## Getting Started

### 1. Set up the environment

```bash
# Using conda (recommended):
conda env create -f environment.yaml
conda activate hyperOSD

# Or with pip:
pip install flask "pyvips[binary]" pyyaml numpy
```

### 2. Generate tiles with the web app

A **tile generator web app** is included — no command line experience needed:

```bash
python dzi_app.py
```

Open the URL shown in your terminal (typically `http://127.0.0.1:5000`). The app has two modes:

**Generate mode** — Convert your raw images into viewer-ready tiles:

1. Organize your images into folders by z-level:
   ```
   my_dataset/
   ├── 0.0um/
   │   ├── ch01.tif
   │   ├── ch02.tif
   │   └── ...
   └── 4.0um/          ← optional additional z-levels
       └── ...
   ```
   You can also use multi-page TIFF stacks (one file per z-level, each page = one channel).

2. Paste the folder path into the app and click **Scan**
3. Edit z-level names if needed
4. Click **Generate** — the app creates tiled pyramids and a ready-to-open viewer HTML in your dataset folder

The app auto-detects whether your images are grayscale (channel packing), RGB/RGBA (pre-composed), or multi-page TIFF stacks. Output tiles are always RGBA/PNG for maximum quality. For safety, the app refuses to read or write outside the dataset folder you select (including through symlinks) and escapes dataset-supplied text before it reaches the generated viewer.

**Open Viewer mode** — View existing datasets without generating anything. Paste a folder path containing a viewer HTML and DZI tiles, and click **Load**. Useful for sharing datasets with collaborators who don't have a local HTTP server set up.

### 3. Alternative: command-line tool

For scripting or batch workflows, a command-line tool is also available: `--channels` packs single-channel grayscale TIFFs (up to 16 channels), `--rgb` takes pre-composed RGB images, and `--config` reads a multi-z-level dataset from a YAML file:

```bash
python generate_dzi.py --channels ch0.tif ch1.tif ch2.tif ch3.tif -o output_dir
python generate_dzi.py --rgb image1.tif image2.tif -o output_dir
python generate_dzi.py --config example_config.yaml
```

See the `example_config.yaml` file for full configuration options including RGBA vs RGB packing modes.

### 4. Configure the viewer (manual setup only)

If you used the web app, a viewer HTML is generated automatically. For manual setup, open `zstackHyper.html` and update the **DATASET CONFIGURATION** block:

```javascript
var umPerPixel = 0.258;          // your pixel size in micrometers
var zLevelCount = 1;             // number of z-planes
var zLevelValues = [0];          // z-level labels (micrometers)
var channelsPerImage = 4;        // 4 for RGBA tiles, 3 for RGB tiles
var imageSources = [
    "path/to/your/data/0.0um/1/stitch.xml",
    "path/to/your/data/0.0um/2/stitch.xml",
    // ...
];
var defaultStainHE = {};         // optional H&E style, e.g. {k: 3, nucH: 0.6} ({} = built-in)
```

### 5. Open in a browser

Open the viewer HTML in Chrome, Firefox, or Edge. To try the viewer before generating your own tiles, open `zstackHyper.html` as shipped: it loads the demo dataset in `demo_data/`. Viewing works straight from your local file system — no server required. The sole file:// exception is PICASSO's **Generate from current view**, which needs the page served over `http://` (from disk it reports "in-browser optimizer unavailable — serve over http://").

**Sharing a dataset.** Copy the dataset folder (the viewer HTML, its `deepzoom_RGBA/` tiles and the `openseadragon/` folder) to any web server and send collaborators the link; they need only a browser. To share privately without a public server, use a [Tailscale](https://tailscale.com) tailnet. In the dataset folder, start a local web server in one terminal and share it with your tailnet from another:

```bash
python3 -m http.server 8000 --bind 127.0.0.1
tailscale serve --bg 8000
```

Collaborators on your tailnet then open the address `tailscale serve` prints followed by the viewer HTML's file name, for example `https://<machine>.<tailnet>.ts.net/zstackHyper.html`; share the machine with anyone outside your tailnet through Tailscale's node sharing. Keep the web server running and the machine awake while others view. `tailscale serve` needs MagicDNS and HTTPS certificates turned on once in the tailnet's admin console. Stop sharing with `tailscale serve reset`.

## Viewer Controls

| Control | What it does |
|---------|-------------|
| Channel checkboxes | Show/hide individual channels |
| H (hue) spinner | Set the display color for a channel |
| G (gain) spinner | Adjust brightness of a channel |
| Unmixing matrix | Load or edit a spectral unmixing matrix for linear unmixing |
| H&E / Trichrome checkbox | Apply virtual histology staining; its panel sets k, the stain gains and each stain's colour, with **Reset** |
| Reinhard checkbox | Switch to smooth tone mapping for figures |
| Rotation slider | Rotate the image |
| z level slider | Switch between focal planes |
| Denoise (Guided) checkbox | Toggle edge-preserving GPU denoise (display-only; hidden if GPU lacks float-FBO support) |
| Strength slider | Adjust denoise strength 0–100 (higher = more smoothing) |
| Save Current View | Download a PNG snapshot (with optional scale bar) |
| Annotation panel | Draw multi-class pixel masks with the polygon or brush tool (see [Annotation](#annotation)) |

## Linear Spectral Unmixing

hyperOpenSeadragon includes a built-in linear unmixing pipeline for hyperspectral datasets. To use it:

1. Prepare a spectral unmixing matrix as a plain-text file (whitespace-separated, one row per output channel).
2. Either:
   - **Auto-load** — set `matrixFileName` in the DATASET CONFIGURATION block to the path of your matrix file (relative to the viewer HTML). The viewer loads it on startup; if the file is not found, the matrix table is shown empty (zero-filled).
   - **Manual** — toggle the **Linear Unmixing** checkbox in the Post-Processing section, then click **Load** to pick a `.txt` file.
3. Edit cells directly in the matrix table if you want to tweak values. The button row gives you:
   - **Apply** — engagement toggle. First click commits your edits and engages the filter (label flips to **ENGAGED ✓** and the panel header shows a green **ENGAGED** badge); next click disengages. The panel stays open after disengage so you can keep iterating.
   - **Zero** — blank the matrix without disengaging the filter (useful while iterating).
   - **Reload** — discard edits and re-fetch the configured file.
   - **Save** — write the current matrix back to disk as `.txt` (uses the File System Access API in supported browsers, with a download fallback elsewhere).

   To fully disengage AND close the panel, uncheck the **Linear Unmixing** toggle in the Post-Processing section. While engaged, the **Zero**, **Reload**, and output-count dropdown are locked to prevent matrix/GPU state mismatches.

## PICASSO Unmixing

PICASSO applies iterative non-negative unmixing on top of linear unmixing (or as a standalone stage).

To generate a PICASSO matrix from your data, you can generate it directly in the web browser using the built-in optimizer (by clicking the **Generate from current view** button in the PICASSO panel). Alternatively, you can pre-generate it using the [original author's repo](https://github.com/biomicrodev/picasso) and the hyperPICASSO adaptation [3].

![PICASSO matrix generation panel with the in-browser optimizer](PICASSO.png)

**Matrix file format** (plain text, `.txt`):

```
# picasso v1 N=4 K=5
0.97  0.01  0.01  0.01
0.01  0.97  0.01  0.01
0.01  0.01  0.97  0.01
0.01  0.01  0.01  0.97

<repeat for K total N×N blocks, separated by blank lines>
```

- `N` — matrix size (2–8). When chaining with Linear Unmixing, `N` must equal Linear's output count `M`.
- `K` — number of blocks in the file (1–10). The viewer uses the first block only; the panel shows a single N×N matrix.
- Optional header keys: `gamma=…`, `source=…`, `kind=…`, `ch=…`. **Save** writes `ch=` with the channels the matrix was made for (`ch=3,7,11,15`, or `ch=linear` for a matrix made on Linear outputs); if the live channels differ, the panel warns and **Apply** refuses the matrix.

**Load a matrix two ways:**

1. **Auto-load on startup** — set `picassoMatrixFileName` in the DATASET CONFIGURATION block (path relative to the viewer HTML). Optionally set `defaultPicasso = true` to auto-Apply on page load.
2. **Manual** — toggle the **PICASSO** checkbox in the Post-Processing section to open the panel, click **Load**, pick your `.txt` file, then click **Apply**.

The Apply button is an engagement toggle (same UX as Linear — label flips to **ENGAGED ✓**, a green **ENGAGED** badge appears in the panel header, click again to disengage). Reload is locked while engaged.

**Standalone (Linear off):** the matrix applies to the enabled channels in channel order, so enable exactly `N` channels before **Apply**. While PICASSO is engaged or **Generate from current view** is running, the channel list is locked; hue and gain stay editable.

**Chaining with Linear (Mode 3):** enable Linear first, set its output count `M` to match the PICASSO matrix's `N`, click Linear → Apply, then PICASSO → Apply. The Linear panel locks while PICASSO is engaged so the chain dimensions stay consistent.

## Annotation

OSDAnnotator lets you draw multi-class pixel masks on top of the image — useful for marking regions of interest, generating training labels, or flagging artifacts. It's a self-contained plugin (`openseadragon/osd-annotator.js`) built only on the public OpenSeadragon API, with no effect on the blending/PICASSO/denoise pipeline. The deliverable is always the indexed label mask — one pixel, one class id; polygons are an editing affordance on top of that mask, not a second vector format.

1. Open the **Annotation** panel and check **Active (arm painting)** to arm the tool. While active, left-drag draws and right-drag pans the viewer (plain scroll still zooms). While disarmed the controls dim and every click pans and zooms the slide as usual.
2. Use **+ Add class** to create up to 16 classes; each row lets you recolor, rename, or delete a class, and a radio button picks which class is active (everything you draw takes the active class's id).
   - **Overlapping classes** — two classes may cover the same pixels; where they overlap, the colours add (red over green reads as yellow) at the same opacity as everywhere else.
3. Pick a tool — **Polygon (P)** or **Brush (B)**:
   - **Polygon** — click to place vertices; **double-click** or **Enter** closes the ring and fills it with the active class; **Esc** cancels the draft. Click-drag instead draws freehand and closes on release.
   - **Brush** — left-drag paints with the active class, and **hold Alt** to erase for as long as the key is down. The eraser cannot remove pixels inside a closed **hand-drawn** polygon of any class — it only erases brush paint outside them, so a finished region cannot be nibbled away by a stray stroke. Traced polygons (see step 7) are the exception: the brush and eraser edit them, and the polygon follows the pixels. An unclosed draft protects nothing. Set the size with the slider (1–100 px) or **Shift + scroll wheel**; the footprint is screen-space, so it stays the same size on screen regardless of zoom level.
   - **Eraser scope** — the eraser clears only the active class; to clear several classes, switch class and erase again.
4. Closed polygons stay editable. Click inside one of your polygons in the active class to select it — its outline and vertex handles appear — then drag a handle to reshape it, or **drag on an edge** to insert a new handle at the point you grabbed. The mask is rewritten on release and only the pixels that actually changed are touched. With a polygon selected, clicking inside it again starts a new polygon nested within it, **Esc** deselects, and **Backspace** or **Delete** removes it (erasing that class's pixels inside it — a single **Undo** restores both). Click a vertex handle to select it (it highlights); **Backspace** or **Delete** then removes just that vertex (a polygon keeps at least three).
5. Keyboard shortcuts are live while the annotator is armed, and never while you are typing in a text field:
   - **P** / **B** — switch to the Polygon / Brush tool.
   - **1**–**9** — select that class, by position in the class list.
   - **Alt** (hold) — temporarily erase; Brush tool only.
   - **Enter** / **Esc** — close the open polygon / cancel the draft or deselect.
   - **Backspace** / **Delete** — delete the selected polygon.
   - **Ctrl+Z** / **Ctrl+Y** — undo / redo (**Ctrl+Shift+Z** also redoes).
6. **Save Mask** downloads a timestamped set — one binary PNG per class that has pixels (white = that class, black = everywhere else) plus a `<name>.classes.json` that maps each PNG to its class and carries the class names/colors **and the polygons**. The status line tells you how many files will download; if no class has any pixels the save is refused. The **Downscale** setting (Full / 4096 / 2048, default 4096) sets the shorter side of the PNGs. **Load Mask** reopens a set — **select every PNG from that save and its `classes.json` together** in the file dialog — and restores the polygon handles, so you can carry on reshaping where you left off; a downscaled set is scaled back up to the mask as it loads. A single PNG on its own still loads as a legacy label mask (defaulting to auto-named classes), and sidecars written by v3.3 still load.
7. Loading a mask with no `classes.json` traces it for you — every class in it becomes polygons with vertex handles you can reshape as in step 4, one record per connected region, holes kept as holes, and the status line reports what was traced. There is no trace button: a save that includes its `classes.json` is loaded exactly as written, so its polygons stay polygons and its brush paint stays paint. Traced polygons stay editable with the **Brush**: a brush or eraser stroke that touches one re-traces that neighbourhood from the pixels, so you can carve a hole with the eraser, fill one with the brush, split a region in two or bridge two into one — the stroke and its re-trace are a single **Undo** step. Traced pixels are replaced by the outlines, so mask and polygons always agree (edges may move by about 2 px), and a brush-edited polygon can differ from its pixels by about the same until the next stroke touches it. Paint you make here is never traced on its own — it stays paint, and a **Save Mask** / **Load Mask** round trip remembers which is which.
8. **Undo / Redo** (Ctrl+Z / Ctrl+Y) operate at stroke granularity, depth 20 — one polygon fill, one brush stroke (with its re-trace, if any), one reshape, or one trace per step. **Clear Mask** wipes all classes' pixels (not undoable).

## Requirements

- A modern web browser with WebGL support (Chrome, Firefox, or Edge)
- Python 3 with `pyvips` and `pyyaml` for tile generation
- `flask` for the tile generator web app (optional if using CLI only)
- On macOS/Linux without conda: `brew install vips` or `apt install libvips-dev`

## References

- [1] Giacomelli MG, Husvogt L, Vardeh H, Faulkner-Jones BE, Hornegger J, Connolly JL, Fujimoto JG. Virtual Hematoxylin and Eosin Transillumination Microscopy Using Epi-Fluorescence Imaging. PLoS One. 2016 Aug 8;11(8):e0159337. doi: 10.1371/journal.pone.0159337. PMID: 27500636; PMCID: PMC4976978.
- [2] Seo J, Sim Y, Kim J, Kim H, Cho I, Nam H, Yoon YG, Chang JB. PICASSO allows ultra-multiplexed fluorescence imaging of spatially overlapping proteins without reference spectra measurements. Nat Commun. 2022 May 5;13(1):2475. doi: 10.1038/s41467-022-30168-z. PMID: 35513404; PMCID: PMC9072354.
- [3] Huang CZ, Ching-Roa VD, Giacomelli MG. hyperPICASSO: adapting the mutual-information-based unmixing technique PICASSO to hyperspectral datasets. Opt Lett. 2025 Jul 1;50(13):4386-4389. doi: 10.1364/OL.564010. PMID: 40591326; PMCID: PMC12497483.
- [4] Huang CZ, Ching-Roa VD, Heckman CM, Ibrahim SF, Giacomelli MG. High-throughput hyperspectral fluorescence imaging using a high-speed silicon photomultiplier array. Biomed Opt Express. 2025 Sep 5;16(10):3949-3957. doi: 10.1364/BOE.573312. PMID: 41112783; PMCID: PMC12532339.
