---
title: 'hyperOpenSeadragon: a browser-based viewer for multi-channel fluorescence and hyperspectral microscopy'
tags:
  - JavaScript
  - Python
  - WebGL
  - microscopy
  - fluorescence
  - hyperspectral imaging
  - spectral unmixing
  - OpenSeadragon
authors:
  - name: Chi Z. Huang
    orcid: 0009-0002-5555-1232
    affiliation: 1
  - name: Michael G. Giacomelli
    orcid: 0000-0002-2570-0770
    affiliation: 1
affiliations:
  - name: Department of Biomedical Engineering, University of Rochester, Rochester, NY, United States
    index: 1
    ror: 022kthw22
date: 9 November 2026
bibliography: paper.bib
---

# Summary

Fluorescence and hyperspectral microscopes can record a dozen or more spectral channels per focal plane, in gigapixel-scale images. hyperOpenSeadragon (hyperOSD) is a viewer for such images that runs in a web browser. It builds on OpenSeadragon [@gilman2026openseadragon] and adds a WebGL [@khronos2011webgl1] renderer that blends up to 16 channels per z-plane, each with its own hue and gain, and tone-maps the result.

The renderer can also unmix the channels, either linearly, with a matrix editor and a spectrum inspector, or with PICASSO, whose matrix comes from an optimiser running in a browser Web Worker. Optional passes add a virtual H&E stain based on the Beer–Lambert model of @giacomelli2016virtual, a Masson trichrome stain that extends that model, and a guided-filter denoise [@he2013guided] that changes only the display. An annotation tool exports per-class label masks.

Two companion Python tools, a command-line program and a small Flask [@flask] web app, both built on libvips/pyvips [@cupitt2025libvips; @pyvips], convert microscope TIFFs into the Deep Zoom tile pyramids the viewer reads. The web app also writes a ready-to-open viewer page. The resulting folder can be served by any ordinary web server.

# Statement of need

Multi-channel fluorescence datasets are hard to share and inspect. Desktop tools such as Fiji [@schindelin2012fiji], napari [@napari2026] and QuPath [@bankhead2017qupath] must be installed and usually run on local data, so sharing means repeatedly copying full-resolution files (often hundreds of gigabytes) for each collaborator and device. Hyperspectral data adds a second problem: raw channels are spectrally mixed, and structures of interest separate only after unmixing [@dickinson2001multispectral; @zimmermann2003spectral; @keshava2002spectral]. Because unmixing is usually an offline step that writes new files, the unmixing matrix cannot be adjusted while viewing the tissue.

hyperOSD addresses both problems. A dataset becomes a tile folder and one HTML page hosted once on a web server, public or on a private network, so sharing means sending a link rather than copying files. In any WebGL-capable browser, the viewer downloads tiles as needed rather than the whole dataset. Because blending, unmixing, virtual staining and denoising run as GPU passes over those tiles, a user can:

- change a channel's colour or gain;
- edit the unmixing matrix or add a spectrum picked from a pixel;
- generate a PICASSO matrix from the current field of view;
- switch between fluorescence and virtual-histology rendering.

Every change applies at display time without modifying the source tiles.

Intended users are microscopists and their collaborators (biologists, pathologists and clinicians) examining multiplexed or hyperspectral images without installing local software.

# State of the field

Several open-source web tools display multiplexed images. Minerva [@hoffer2020minerva; @rashid2022narrative], an OpenSeadragon-based browser for multiplexed tissue images such as MCMICRO outputs [@schapiro2022mcmicro], centres on authored stories whose channel groups are pre-rendered at publication. Viv [@manz2022viv] renders multiscale OME-TIFF and OME-Zarr images in the browser with WebGL and provides the image-rendering layer of Vitessce [@keller2025vitessce]. Two server-backed OpenSeadragon tools are HistoJS [@masoud2024histojs], for multiplexed immunofluorescence analysis, and Scope2Screen [@jessup2022scope2screen], which adds focus+context lenses for multivariate tissue images. OMERO [@allan2012omero] provides server-backed data management with a web viewer.

On the desktop, napari, QuPath and Fiji offer extensive analysis tools and plugin ecosystems; though locally installed, they can reach remote data via connectors such as OMERO plugins or napari-ome-zarr. Desktop unmixing is available via Fiji plugins such as LUMoS [@mcrae2019robust], some commercial spectral microscope software, and the third-party napari-PICASSO plugin for PICASSO [@seo2022picasso]. Outside napari, PICASSO (originally in MATLAB) and mosaic-PICASSO [@cang2024mosaic] run as offline analysis steps. For virtual staining, FalseColor-Python [@serafin2020falsecolor] is an offline Python package rendering digital H&E from two-channel fluorescence with a Beer–Lambert model.

hyperOSD is a lightweight viewer designed specifically for hyperspectral fluorescence imaging: a dataset is a static folder on a web server, and viewing it needs only a browser. Viv already recolours channels on the GPU; hyperOSD extends live in-browser GPU processing to the full chain, in order: optional unmixing (linear, PICASSO, or linear followed by PICASSO), additive blending with tone mapping, optional denoising and optional virtual staining. Every parameter, including the unmixing matrix and stain colours, can thus be adjusted during viewing.

Because these stages alter the per-pixel shader and tile-compositing path and must re-run on cached GPU tiles when parameters change, we built them as a custom OpenSeadragon drawer rather than a plugin for an existing viewer, keeping OpenSeadragon's tile scheduling and Deep Zoom support unchanged. The drawer, PICASSO module and annotator are separate JavaScript files reusable in other OpenSeadragon applications.

# Software design

**Rendering.** `HyperBlendWebGLDrawer` (\autoref{fig:pipeline}a), an OpenSeadragon `DrawerBase` subclass, caches visible tiles as GPU textures and composites them into one framebuffer per source. Each RGBA source carries four channels, for up to 16 channels per z-plane (12 when the tiles are RGB). A shader multiplies each enabled channel's intensity by its colour and gain, sums the products and tone-maps the result. The knee curve leaves a pixel unchanged while its brightest colour channel is below 0.8 and compresses it above, keeping colour ratios; the Reinhard operator [@reinhard2002photographic] compresses at all intensities. Changes to colour, gain, tone mapping, staining or denoising re-run only the final passes; linear-unmixing and PICASSO matrix changes re-composite the tiles. Adjacent z-planes are prefetched on the first z-slider move, or once the visible plane has loaded and the network is idle. Without WebGL, the viewer falls back to a CPU blend built on the NIST OpenSeadragonFiltering plugin [@vandecreme2024filtering].

**Unmixing and denoising.** The passes run in the order unmixing, blend, denoise, stain; all but the blend are optional. Linear unmixing applies a pseudoinverse computed in JavaScript, for up to 16 inputs and 2–8 outputs. PICASSO applies an N×N matrix with N up to 8. Denoising uses a guided filter with the image as its own guide [@he2013guided].

**Virtual staining.** The stains use the Beer–Lambert transillumination model and the default attenuation k = 2.5 of @giacomelli2016virtual but read the blended, tone-mapped colour channels, not raw fluorescence. H&E takes blue as nuclear density and green as stromal density; our Masson trichrome adds a third stain, with green as nuclear, red as stromal and blue as collagen density. The hues assigned in the blend therefore decide which channels act as which stain. Their default colours are our choice and editable; a dataset can set its own stain style in the configuration block.

**PICASSO in the browser.** "Generate from current view" reads the field of view back from the GPU into a Web Worker running our JavaScript implementation of the mosaic-PICASSO optimiser [@cang2024mosaic], which builds on PICASSO [@seo2022picasso] and which we adapted to hyperspectral data [@huang2025hyperpicasso]. It minimises normalised mutual information, computed from 2-D histograms of the pixels in the tiles with the lowest structural similarity (SSIM) [@wang2004image], using a bounded golden-section line search [@kiefer1953sequential]. The matrix fills the editor to be applied, edited or saved.

**Annotation.** `OSDAnnotator` keeps a multi-class indexed label canvas aligned to the image, with polygon and brush tools and stroke-level undo/redo. It saves and reloads one binary PNG per class plus a JSON class manifest; a single label PNG can also be loaded and traced into polygons, simplified Visvalingam–Whyatt-style [@visvalingam1993line].

**Tiling.** The web app (`dzi_app.py`) accepts single-channel TIFFs, multi-page TIFF stacks and RGB(A) images; the CLI (`generate_dzi.py`) accepts single-channel TIFFs and RGB(A) images. Single channels are packed four per RGBA source, 16-bit data becomes 8-bit, and libvips writes 1024-pixel Deep Zoom pyramids. The web app also writes the viewer page, which needs the `openseadragon/` script folder beside it.

**Quality control.** A deterministic synthetic demo (16 channels, two z-planes) opens as shipped. GitHub Actions tests the tile pipeline, viewer-page generation, the demo data and headless-browser rendering on pushes to `main` and on pull requests.

![hyperOSD rendering pipeline. **(a)** Data flow from microscope TIFFs to screen; dashed boxes are optional GPU passes (off by default). **(b)** The twelve raw spectral channels with signal (of the detector's 16; the first four, empty, hidden) of a mouse knee femoral growth plate [@huang2025highthroughput], contrast-stretched for display; framed channels 2, 5, 7 and 12 (among the twelve) are blended in their assigned hues; the same field is shown as a four-channel composite, virtual H&E and virtual Masson trichrome.\label{fig:pipeline}](figure1.png)

# Research impact statement

Our group used hyperOSD to view and share the hyperspectral data of two published studies: the hyperPICASSO unmixing method [@huang2025hyperpicasso] and high-throughput hyperspectral imaging with a silicon photomultiplier array [@huang2025highthroughput]. A public deployment serves the mouse knee dataset from the second study, the data shown in \autoref{fig:pipeline}b (<https://imstore.circ.rochester.edu/hyperOSD/zstackHyper.html>). So far, all use has been within our group.

# AI usage disclosure

Generative AI tools were used as follows:

- **Claude** (Anthropic), through Claude Code, March to November 2026. Models: Claude Opus 4.6, 4.7, 4.8, 5 and 5.5; Sonnet 4.6; Haiku 4.5 and 5.5; Fable 5 and 5.1. Claude wrote and refactored code, wrote tests and the figure-capture scripts, and drafted documentation. Multi-agent Claude workflows ran proposal, coding and audit rounds.
- **Claude GitHub app** (`claude[bot]`) posted automated review comments on public pull requests.
- **Codex** (OpenAI), mostly with GPT-5.5 and GPT-6, audited code as an independent reviewer.
- **Qwen3.8-27B**, run locally (vLLM, via opencode), ran automated code and documentation checks and some audits.

For this paper, Claude wrote an initial draft. Claude agents then fact-checked each section: claims against the code, citations against Crossref and publisher records, and descriptions of other tools against their documentation. Under the first author's direction, Claude agents redrafted and edited the wording. The first author reviewed and approved every change.

The first author (C.Z.H.) set the scientific and software design, chose and verified the algorithms, reviewed and edited all AI-generated code and text, and validated behaviour with the automated test suite (including pixel-level render tests; the headless-browser tests run in CI) and by visual inspection of real datasets. The authors take full responsibility for the software and this paper.

# Acknowledgements

This work was supported by the National Institutes of Health (R37-CA258376).

# References
