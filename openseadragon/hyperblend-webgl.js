// =========================================================================
//  HYPERBLEND WEBGL DRAWER — MODULE OVERVIEW
//  Custom OpenSeadragon DrawerBase subclass that performs 16-channel
//  fluorescence microscopy HSV-to-RGB blending entirely on the GPU.
//  Slider/checkbox changes push uniforms and trigger immediate re-render
//  without per-tile CPU reprocessing.  Registered as drawer type
//  'hyperblend-webgl' so OSD can instantiate it via { drawer: '...' }.
// =========================================================================
/**
 * HyperBlend WebGL Drawer for OpenSeadragon 6.0.2
 *
 * A custom DrawerBase subclass that performs 16-channel HSV-to-RGB blending
 * entirely on the GPU via a fragment shader.  Slider changes push new uniforms
 * and trigger an immediate re-render — no per-tile CPU reprocessing.
 *
 * Usage:
 *   <script src="openseadragon/hyperblend-webgl.js"></script>
 *   new OpenSeadragon({ drawer: 'hyperblend-webgl', ... });
 */
(function ($) {

    'use strict';

    // =========================================================================
    //  BENCH COUNTERS
    //  Flag-gated instrumentation. Incremented ONLY when window.__hyperBenchEnabled
    //  is truthy — a single property read on `window` guards every increment site,
    //  so the drawer is byte-identical in behavior and allocation-free when off.
    //  frameTimes is a PREALLOCATED 600-sample ring buffer; never reallocated.
    // =========================================================================
    var __bench = {
        drawCalls: 0, fullPathFrames: 0, fastPathFrames: 0, layerComposites: 0,
        linearPassRuns: 0, picassoKernelRuns: 0, picassoPassCount: 0,
        tileUploads: 0, tileCacheHits: 0, tileDropRejections: 0,
        escapeHatchFires: 0, uniformUploadBlocks: 0,
        frameTimes: new Float64Array(600),   // PREALLOCATED ring buffer, never reallocated
        frameTimeIdx: 0, frameTimeCount: 0
    };
    window.__hyperBench = {
        counters: __bench,
        reset: function () {
            __bench.drawCalls = 0; __bench.fullPathFrames = 0; __bench.fastPathFrames = 0;
            __bench.layerComposites = 0; __bench.linearPassRuns = 0; __bench.picassoKernelRuns = 0;
            __bench.picassoPassCount = 0; __bench.tileUploads = 0; __bench.tileCacheHits = 0;
            __bench.tileDropRejections = 0; __bench.escapeHatchFires = 0; __bench.uniformUploadBlocks = 0;
            __bench.frameTimeIdx = 0; __bench.frameTimeCount = 0;
            __bench.frameTimes.fill(0);   // do NOT reallocate the Float64Array
        },
        snapshot: function () {
            // Returns { counters: {...12 keys...}, frameTimes: {n, p50, p95, max} }
            // (the contract consumed by the headless frame-time bench).
            // Copy frameTimes out of the ring buffer (valid samples only), then
            // sort a copy for percentile stats.
            var n = __bench.frameTimeCount;
            var ft = new Array(n);
            if (n < 600) {
                // Buffer not yet wrapped: samples 0..n-1 are already chronological.
                for (var i = 0; i < n; i++) { ft[i] = __bench.frameTimes[i]; }
            } else {
                // Wrapped: oldest sample is at frameTimeIdx.
                for (var j = 0; j < 600; j++) {
                    ft[j] = __bench.frameTimes[(__bench.frameTimeIdx + j) % 600];
                }
            }
            var ftStats = { n: n, p50: null, p95: null, max: null };
            if (n > 0) {
                var sorted = ft.slice().sort(function (a, b) { return a - b; });
                var pct = function (p) {
                    return sorted[Math.min(n - 1, Math.floor(p * (n - 1)))];
                };
                ftStats.p50 = Math.round(pct(0.50) * 1000) / 1000;
                ftStats.p95 = Math.round(pct(0.95) * 1000) / 1000;
                ftStats.max = Math.round(sorted[n - 1] * 1000) / 1000;
            }
            return {
                counters: {
                    drawCalls: __bench.drawCalls, fullPathFrames: __bench.fullPathFrames,
                    fastPathFrames: __bench.fastPathFrames, layerComposites: __bench.layerComposites,
                    linearPassRuns: __bench.linearPassRuns, picassoKernelRuns: __bench.picassoKernelRuns,
                    picassoPassCount: __bench.picassoPassCount, tileUploads: __bench.tileUploads,
                    tileCacheHits: __bench.tileCacheHits, tileDropRejections: __bench.tileDropRejections,
                    escapeHatchFires: __bench.escapeHatchFires, uniformUploadBlocks: __bench.uniformUploadBlocks
                },
                frameTimes: ftStats
            };
        }
    };

    // =========================================================================
    //  GLSL SHADER SOURCES (ES 1.0)
    //  Vertex shader: pass-through for a full-screen quad.
    //  Fragment shader: samples 4 layer textures, processes 16 channels with
    //  pre-computed RGB colors + gain (4 color channels: RGBA), and additively blends.
    // =========================================================================

    // -----------------------------------------------------------------------
    // Shader sources (GLSL ES 1.0 for maximum compatibility)
    // -----------------------------------------------------------------------

    var VERTEX_SHADER_SRC = [
        'attribute vec2 aPosition;',
        'attribute vec2 aTexCoord;',
        'varying vec2 vTexCoord;',
        'void main() {',
        '    vTexCoord = aTexCoord;',
        '    gl_Position = vec4(aPosition, 0.0, 1.0);',
        '}'
    ].join('\n');

    var FRAGMENT_SHADER_SRC = [
        'precision mediump float;',
        '',
        'varying vec2 vTexCoord;',
        '',
        'uniform sampler2D uLayer0;',
        'uniform sampler2D uLayer1;',
        'uniform sampler2D uLayer2;',
        'uniform sampler2D uLayer3;',
        '',
        'uniform vec3  uChannelColor[16];',
        'uniform float uChannelGain[16];',
        'uniform float uChannelEnabled[16];',
        'uniform float uToneMode;',
        '',
        'void main() {',
        '    // Pre-sample all 4 layer textures once (4 fetches total, not 16)',
        '    // FBO compositing with UNPACK_PREMULTIPLY_ALPHA_WEBGL=false preserves',
        '    // all 4 RGBA channels — no unpremultiply needed.',
        '    //',
        '    // The Linear matrix multiply is not inlined here.',
        '    // The drawer is responsible for binding the right textures to',
        '    // units 0..3 BEFORE this shader runs:',
        '    //   Mode 0 (no unmix, no PICASSO): raw layer FBOs',
        '    //   Mode 1 (Linear only):          _linearFBOTextures[0..1] in units 0..1;',
        '    //                                   units 2..3 cleared so r8..r15 = 0',
        '    //   Mode 2 (PICASSO only):         _picassoTex_Out[0..3]',
        '    //   Mode 3 (Linear→PICASSO):       N≤4: _picassoTex_Out[0..3] (chain output);',
        '    //                                   N>4: _picassoOut2[0..1] on units 0+1 (ch0..7),',
        '    //                                   units 2..3 cleared so ch8..15 = 0',
        '    // The HTML side guarantees channels 4..15 are disabled whenever',
        '    // unmixing is active (see _pushUnmixChannelConfig); the drawer also',
        '    // console.asserts the invariant inside updateChannelConfig.',
        '    vec4 L0 = texture2D(uLayer0, vTexCoord);',
        '    vec4 L1 = texture2D(uLayer1, vTexCoord);',
        '    vec4 L2 = texture2D(uLayer2, vTexCoord);',
        '    vec4 L3 = texture2D(uLayer3, vTexCoord);',
        '',
        '    // Pass-through: ch_i is the i-th RGBA component across L0..L3.',
        '    // In Mode 1/2/3 the upstream stage already wrote unmixed values into',
        '    // these textures, so the same line covers both raw and unmixed cases.',
        '    float ch0=L0.r, ch1=L0.g, ch2=L0.b, ch3=L0.a;',
        '    float ch4=L1.r, ch5=L1.g, ch6=L1.b, ch7=L1.a;',
        '    float ch8=L2.r, ch9=L2.g, ch10=L2.b, ch11=L2.a;',
        '    float ch12=L3.r, ch13=L3.g, ch14=L3.b, ch15=L3.a;',
        '',
        '    // Additive blend with pre-computed RGB colors and tone mapping.',
        '    vec3 sum = vec3(0.0);',
        '',
        '    // Blend channels via ch0-ch15 (raw passthrough or unmixed outputs)',
        '    if (uChannelEnabled[0]  > 0.5) { sum += uChannelColor[0]  * ch0  * uChannelGain[0];  }',
        '    if (uChannelEnabled[1]  > 0.5) { sum += uChannelColor[1]  * ch1  * uChannelGain[1];  }',
        '    if (uChannelEnabled[2]  > 0.5) { sum += uChannelColor[2]  * ch2  * uChannelGain[2];  }',
        '    if (uChannelEnabled[3]  > 0.5) { sum += uChannelColor[3]  * ch3  * uChannelGain[3];  }',
        '    if (uChannelEnabled[4]  > 0.5) { sum += uChannelColor[4]  * ch4  * uChannelGain[4];  }',
        '    if (uChannelEnabled[5]  > 0.5) { sum += uChannelColor[5]  * ch5  * uChannelGain[5];  }',
        '    if (uChannelEnabled[6]  > 0.5) { sum += uChannelColor[6]  * ch6  * uChannelGain[6];  }',
        '    if (uChannelEnabled[7]  > 0.5) { sum += uChannelColor[7]  * ch7  * uChannelGain[7];  }',
        '    if (uChannelEnabled[8]  > 0.5) { sum += uChannelColor[8]  * ch8  * uChannelGain[8];  }',
        '    if (uChannelEnabled[9]  > 0.5) { sum += uChannelColor[9]  * ch9  * uChannelGain[9];  }',
        '    if (uChannelEnabled[10] > 0.5) { sum += uChannelColor[10] * ch10 * uChannelGain[10]; }',
        '    if (uChannelEnabled[11] > 0.5) { sum += uChannelColor[11] * ch11 * uChannelGain[11]; }',
        '    if (uChannelEnabled[12] > 0.5) { sum += uChannelColor[12] * ch12 * uChannelGain[12]; }',
        '    if (uChannelEnabled[13] > 0.5) { sum += uChannelColor[13] * ch13 * uChannelGain[13]; }',
        '    if (uChannelEnabled[14] > 0.5) { sum += uChannelColor[14] * ch14 * uChannelGain[14]; }',
        '    if (uChannelEnabled[15] > 0.5) { sum += uChannelColor[15] * ch15 * uChannelGain[15]; }',
        '',
        '    // Tone mapping: uToneMode selects the algorithm.',
        '    // 0 = Knee curve (default): linear below 0.8, soft shoulder above.',
        '    //     Preserves exact intensity ratios below knee for scientific accuracy.',
        '    // 1 = Reinhard: smooth compression everywhere (presentation/printing).',
        '    float lum = max(sum.r, max(sum.g, sum.b));',
        '    if (uToneMode < 0.5) {',
        '        // Knee curve: linear below 0.8, exponential shoulder above',
        '        if (lum > 0.8) {',
        '            float over = lum - 0.8;',
        '            float compressed = 0.8 + 0.2 * (1.0 - exp(-over / 0.2));',
        '            sum *= compressed / lum;',
        '        }',
        '    } else {',
        '        // Reinhard: luminance-preserving compression (all RGB scaled equally)',
        '        if (lum > 0.0) {',
        '            float compressed = lum / (lum + 1.0);',
        '            sum *= compressed / lum;',
        '        }',
        '    }',
        '    gl_FragColor = vec4(clamp(sum, 0.0, 1.0), 1.0);',
        '}'
    ].join('\n');

    // -----------------------------------------------------------------------
    // Beer's law post-process fragment shader (GLSL ES 1.0)
    // Single shader for both H&E (2-stain) and Trichrome (3-stain).
    // u_mode controls channel mapping:
    //   H&E      (u_mode=0): nuclei=B, stroma=G
    //   Trichrome (u_mode=1): nuclei=G, stroma=R, collagen=B
    // -----------------------------------------------------------------------

    var BEERS_LAW_FRAGMENT_SRC = [
        'precision mediump float;',
        'varying vec2 vTexCoord;',
        '',
        'uniform sampler2D uHyperBlendOutput;',
        'uniform float u_k;',
        'uniform float u_k1;',   // 3.3: exp(-u_k), precomputed CPU-side
        'uniform float u_k2;',   // 3.3: 1.0 / (1.0 - u_k1), precomputed CPU-side
        'uniform vec3 u_nucRGB;',
        'uniform vec3 u_strRGB;',
        'uniform vec3 u_colRGB;',
        'uniform float u_unmix;',
        'uniform float u_nucGain;',
        'uniform float u_strGain;',
        'uniform float u_colGain;',
        'uniform float u_mode;',   // 0.0 = H&E, 1.0 = Trichrome
        '',
        'void main() {',
        '    vec4 px = texture2D(uHyperBlendOutput, vTexCoord);',
        '',
        '    // 3.3: ×255 on nuc/str/col and ÷255 in the exp args are an exact',
        '    // identity pair (the unmix step is homogeneous in the 255 scale), so',
        '    // both are dropped; nuc/str/col now carry the [0,1]-scaled values.',
        '    float nuc, str, col;',
        '    if (u_mode < 0.5) {',
        '        // H&E: nuclei from Blue, stroma from Green',
        '        nuc = px.b * u_nucGain;',
        '        str = px.g * u_strGain;',
        '        col = 0.0;',
        '    } else {',
        '        // Trichrome: nuclei from Green, stroma from Red, collagen from Blue',
        '        nuc = px.g * u_nucGain;',
        '        str = px.r * u_strGain;',
        '        col = px.b * u_colGain;',
        '    }',
        '',
        '    // Spectral unmixing (H&E only; for Trichrome u_unmix = 0.0)',
        '    str = max(0.0, str - u_unmix * nuc);',
        '',
        '    // 3.3: u_k1 = exp(-u_k), u_k2 = 1/(1-u_k1) precomputed CPU-side',
        '    // Cascade 1: stroma (eosin)',
        '    // Each factor is clamped at 0: a stain gain above 1 can push the density past 1,',
        '    // making a factor negative, and two negative factors would multiply to a lit pixel.',
        '    vec3 result = max((exp(-u_k * str * u_strRGB) - u_k1) * u_k2, 0.0);',
        '',
        '    // Cascade 2: nuclei (hematoxylin)',
        '    result *= max((exp(-u_k * nuc * u_nucRGB) - u_k1) * u_k2, 0.0);',
        '',
        '    // Cascade 3: collagen (Trichrome only — skipped when u_colGain = 0.0)',
        '    if (u_mode > 0.5) {',
        '        result *= max((exp(-u_k * col * u_colRGB) - u_k1) * u_k2, 0.0);',
        '    }',
        '',
        '    gl_FragColor = vec4(result, 1.0);',
        '}'
    ].join('\n');

    var BLIT_FRAGMENT_SRC = [
        'precision mediump float;',
        'varying vec2 vTexCoord;',
        'uniform sampler2D uTile;',
        'void main() {',
        '    gl_FragColor = texture2D(uTile, vTexCoord);',
        '}'
    ].join('\n');

    // -----------------------------------------------------------------------
    //  GUIDED FILTER v2 — self-guided (guide I == input p == post-blend RGB),
    //  component-wise R/G/B, edge-preserving averaging smoother. Default Pass-2
    //  filter, exposed with a STRENGTH slider (→ ε). Clean-room GLSL ES 1.0.
    //
    //  Algorithm (He et al., self-guided):
    //    meanI = box(I,r); meanII = box(I*I,r); var = meanII - meanI*meanI
    //    a = var/(var+ε);  b = meanI*(1-a)
    //    q = box(a,r)*I + box(b,r)
    //  radius r FIXED ≈4. Box filter SEPARABLE (H then V, unrolled 2r+1=9 taps).
    //  Float FBOs REQUIRED for I*I/mean/var/a/b (small/negative intermediates).
    //
    //  Four shader programs drive the chain (all reuse VERTEX_SHADER_SRC):
    //    GUIDED_SQUARE_SRC   — out = (I*I, 1)         [reads uBoxInput @ unit 5]
    //    GUIDED_BOX_SRC      — separable box, uBoxAxis selects H(1,0)/V(0,1)
    //    GUIDED_COEFF_SRC    — uCoeffMode 0→a, 1→b
    //    GUIDED_RECOMBINE_SRC— q = meanA*I + meanB
    //  INTERMEDIATE ALPHA contract: every guided stage EXCEPT recombine writes
    //  gl_FragColor.a = 1.0 (no undefined float alpha leaks into a later .rgba
    //  read). Recombine copies alpha SOLELY from uInput (matching the median
    //  center-alpha copy).
    // -----------------------------------------------------------------------

    // Square pass: I*I (component-wise). Writes a=1.0 (defined constant).
    var GUIDED_SQUARE_SRC = [
        'precision highp float;',
        'varying vec2 vTexCoord;',
        'uniform sampler2D uBoxInput;',  // unit 5
        'void main() {',
        '    vec3 I = texture2D(uBoxInput, vTexCoord).rgb;',
        '    gl_FragColor = vec4(I * I, 1.0);',
        '}'
    ].join('\n');

    // Separable box filter (radius 4 → 9 taps, unrolled). uBoxAxis = vec2:
    // (1,0) for the horizontal pass, (0,1) for the vertical pass. CLAMP_TO_EDGE
    // replication at borders matches the numpy oracle. Writes a=1.0.
    var GUIDED_BOX_SRC = [
        'precision highp float;',
        'varying vec2 vTexCoord;',
        'uniform sampler2D uBoxInput;',  // unit 5
        'uniform vec2 uTexel;',
        'uniform vec2 uBoxAxis;',
        'void main() {',
        '    vec2 step = uTexel * uBoxAxis;',
        '    vec3 sum = vec3(0.0);',
        '    sum += texture2D(uBoxInput, vTexCoord + step * -4.0).rgb;',
        '    sum += texture2D(uBoxInput, vTexCoord + step * -3.0).rgb;',
        '    sum += texture2D(uBoxInput, vTexCoord + step * -2.0).rgb;',
        '    sum += texture2D(uBoxInput, vTexCoord + step * -1.0).rgb;',
        '    sum += texture2D(uBoxInput, vTexCoord).rgb;',
        '    sum += texture2D(uBoxInput, vTexCoord + step *  1.0).rgb;',
        '    sum += texture2D(uBoxInput, vTexCoord + step *  2.0).rgb;',
        '    sum += texture2D(uBoxInput, vTexCoord + step *  3.0).rgb;',
        '    sum += texture2D(uBoxInput, vTexCoord + step *  4.0).rgb;',
        '    gl_FragColor = vec4(sum / 9.0, 1.0);',
        '}'
    ].join('\n');

    // Coefficient pass. uCoeffMode 0 → output a; 1 → output b. Writes a=1.0.
    //   mode 0: var = meanII - meanI*meanI; a = var/(var+ε)   reads uMeanI(6),uMeanII(7),uEpsilon
    //   mode 1: b = meanI*(1-a)                                reads uMeanI(6),uA(7)
    var GUIDED_COEFF_SRC = [
        'precision highp float;',
        'varying vec2 vTexCoord;',
        'uniform sampler2D uMeanI;',   // unit 6
        'uniform sampler2D uMeanII;',  // unit 7 (mode 0 only)
        'uniform sampler2D uA;',       // unit 7 (mode 1 only)
        'uniform float uEpsilon;',
        'uniform int uCoeffMode;',
        'void main() {',
        '    vec3 meanI = texture2D(uMeanI, vTexCoord).rgb;',
        '    vec3 outRGB;',
        '    if (uCoeffMode == 0) {',
        '        vec3 meanII = texture2D(uMeanII, vTexCoord).rgb;',
        '        vec3 varI = meanII - meanI * meanI;',
        '        outRGB = varI / (varI + uEpsilon);',
        '    } else {',
        '        vec3 a = texture2D(uA, vTexCoord).rgb;',
        '        outRGB = meanI * (1.0 - a);',
        '    }',
        '    gl_FragColor = vec4(outRGB, 1.0);',
        '}'
    ].join('\n');

    // Recombine pass: q = meanA*I + meanB. Alpha copied SOLELY from uInput.
    var GUIDED_RECOMBINE_SRC = [
        'precision highp float;',
        'varying vec2 vTexCoord;',
        'uniform sampler2D uInput;',  // unit 5 — original post-blend I (+ alpha)
        'uniform sampler2D uMeanA;',  // unit 6
        'uniform sampler2D uMeanB;',  // unit 7
        'void main() {',
        '    vec4 inFull = texture2D(uInput, vTexCoord);',
        '    vec3 I = inFull.rgb;',
        '    vec3 meanA = texture2D(uMeanA, vTexCoord).rgb;',
        '    vec3 meanB = texture2D(uMeanB, vTexCoord).rgb;',
        '    gl_FragColor = vec4(meanA * I + meanB, inFull.a);',
        '}'
    ].join('\n');

    // Expose the real shader sources so the Playwright GPU fixture can compile them.
    if (typeof window !== 'undefined') {
        window.__HB_GUIDED_SQUARE_SRC = GUIDED_SQUARE_SRC;
        window.__HB_GUIDED_BOX_SRC = GUIDED_BOX_SRC;
        window.__HB_GUIDED_COEFF_SRC = GUIDED_COEFF_SRC;
        window.__HB_GUIDED_RECOMBINE_SRC = GUIDED_RECOMBINE_SRC;
    }

    // 3.4: module-level constant returned by getSupportedDataFormats() — avoids
    // allocating a fresh array literal on every (frequent) OSD call.
    var SUPPORTED_FORMATS = ['context2d', 'image'];

    // -----------------------------------------------------------------------
    // Linear pre-blend pass.
    // Lifts the 16-input × ≤8-output pseudoinverse multiply out of
    // FRAGMENT_SHADER_SRC so PICASSO can consume Linear's abundance output
    // (Mode 3 — Linear→PICASSO chain).
    //
    // Inputs : uLayer0..3 (raw uint8 layer FBOs; same texture units 0..3
    //          the HyperBlend Pass 1 used to sample).
    // Output : 4 abundance channels per fragment (clamped ≥ 0, ≤ 1).
    //
    // The drawer runs this pass up to twice per frame:
    //   - first invocation writes outputs 0..3 (variant A program)
    //   - second invocation (only when numOutputs > 4) writes outputs 4..7
    //     (variant B program, lazily compiled on first M > 4 use)
    // The matrix layout in uUnmixMatrix is unchanged (row-major 16×8 stored
    // as a flat 128-float array): for input i, output j, the coefficient is at
    // uUnmixMatrix[i * 8 + j]. The shader specializes the output column base
    // (0 or 4) into the compiled shader instead of a uOutputOffset uniform +
    // local-array indexing + 8-way selection chains. This halves the per-
    // fragment ALU (only 4 of the 8 MAD rows are emitted per variant) and
    // removes the file's only local-array indexing.
    //
    // BIT-IDENTICAL CONTRACT (Mode 3 PICASSO consumes Linear's RGBA8 FBO):
    // each emitted MAD row preserves the exact input-major term order
    // r{i}*uUnmixMatrix[i*8 + j] (i = 0→15, plain '+' chain), and the final
    // per-component clamp(x, 0.0, 1.0). Variant A reproduces former outs[0..3];
    // variant B reproduces former outs[4..7].
    //
    // Uint8 quantization on the output FBO is part of the math contract:
    // Mode 3 must hand PICASSO the same precision profile Mode 2 sees from
    // raw layer FBOs.
    // -----------------------------------------------------------------------
    // Build a specialized Linear pre-blend fragment shader for output columns
    // [outputBase, outputBase+3]. outputBase is baked in at build time (0 for
    // variant A, 4 for variant B) — no uOutputOffset uniform.
    function buildLinearPassFragmentSrc(outputBase) {
        // Emit one MAD row for output column j, input-major i = 0..15:
        //   r{i}*uUnmixMatrix[i*8 + j]  joined by ' + '
        function madRow(j) {
            var terms = [];
            for (var i = 0; i < 16; i++) {
                terms.push('r' + i + '*uUnmixMatrix[' + (i * 8 + j) + ']');
            }
            return terms.join(' + ');
        }
        return [
            'precision mediump float;',
            '',
            'varying vec2 vTexCoord;',
            '',
            'uniform sampler2D uLayer0;',
            'uniform sampler2D uLayer1;',
            'uniform sampler2D uLayer2;',
            'uniform sampler2D uLayer3;',
            '',
            'uniform float uUnmixMatrix[128];',
            '',
            'void main() {',
            '    // Sample raw 16-channel mixed inputs (same layout as Pass 1)',
            '    vec4 L0 = texture2D(uLayer0, vTexCoord);',
            '    vec4 L1 = texture2D(uLayer1, vTexCoord);',
            '    vec4 L2 = texture2D(uLayer2, vTexCoord);',
            '    vec4 L3 = texture2D(uLayer3, vTexCoord);',
            '',
            '    float r0=L0.r, r1=L0.g, r2=L0.b, r3=L0.a;',
            '    float r4=L1.r, r5=L1.g, r6=L1.b, r7=L1.a;',
            '    float r8=L2.r, r9=L2.g, r10=L2.b, r11=L2.a;',
            '    float r12=L3.r, r13=L3.g, r14=L3.b, r15=L3.a;',
            '',
            '    // Matrix multiply for output columns ' + outputBase + '..' + (outputBase + 3) + ':',
            '    // out[j] = sum_i(raw[i] * M[i*8 + j]). Term order is input-major',
            '    // (i = 0→15), preserved verbatim from the formerly-inlined outs[j].',
            '    float c0 = ' + madRow(outputBase + 0) + ';',
            '    float c1 = ' + madRow(outputBase + 1) + ';',
            '    float c2 = ' + madRow(outputBase + 2) + ';',
            '    float c3 = ' + madRow(outputBase + 3) + ';',
            '',
            '    // Non-negativity (Linear math contract: max(0, M_p · mixed)) +',
            '    // uint8 saturation (FBO format is RGBA8).',
            '    gl_FragColor = vec4(clamp(c0, 0.0, 1.0), clamp(c1, 0.0, 1.0), clamp(c2, 0.0, 1.0), clamp(c3, 0.0, 1.0));',
            '}'
        ].join('\n');
    }

    // Shared 2-texel block-pass fragment builder. Generalises the
    // "sample input texels -> per-output-column MAD -> epilogue -> write one
    // RGBA texel" shape used by buildLinearPassFragmentSrc. PICASSO N>4 uses it
    // with two mat4 blocks (uPaa*xA + uPab*xB); Linear is NOT routed through it
    // unless the golden-string parity test (Part G.3) confirms a byte-identical
    // emit — until then buildLinearPassFragmentSrc stays verbatim above.
    //
    // The wide PICASSO kernel reads the two input state texels on units 0+1
    // (8 lanes): the gathered enabled channels in Mode 2, or Linear outputs
    // 0..7 in Mode 3.
    //
    // opts: { fused: bool } — the builder reads only `fused`. The same program
    //   serves BOTH output texels: the CALLER picks the block pair it uploads
    //   into uPaa/uPab per output texel — (AA, AB) for rows 0..3 of the 8x8,
    //   (BA, BB) for rows 4..7.
    //   fused=false: plain kernel (float->float mid iteration), gl_FragColor = max(y,0)
    //   fused=true : final/K=1 pass (float|uint8 -> uint8), max->clamp255->/255
    function buildPicassoBlockPassSrc(opts) {
        var fused = !!opts.fused;
        var lines = [
            'precision highp float;',
            'uniform sampler2D uSrcA;',     // input state texel 0 (ch0..3) @ unit 0
            'uniform sampler2D uSrcB;',     // input state texel 1 (ch4..7) @ unit 1
            'uniform mat4 uPaa;',           // this output texel vs input A
            'uniform mat4 uPab;',           // this output texel vs input B
            'varying vec2 vTexCoord;',
            'void main() {',
            '    vec4 xA = texture2D(uSrcA, vTexCoord);',
            '    vec4 xB = texture2D(uSrcB, vTexCoord);',
            '    vec4 y = uPaa * xA + uPab * xB;',  // one output texel = two block-MADs
            '    y = max(y, vec4(0.0));'            // PICASSO non-negativity (always)
        ];
        if (fused) {
            lines.push('    y = clamp(y, 0.0, 255.0);');
            lines.push('    gl_FragColor = (y + vec4(0.5)) / 255.0;');
        } else {
            lines.push('    gl_FragColor = y;');
        }
        lines.push('}');
        return lines.join('\n');
    }

    // PICASSO kernel: vec4 y = uP * x; clamp at ≥0.
    // precision highp is required —
    // mediump would saturate the [0..255]-range float ping-pong.
    var PICASSO_FRAGMENT_SHADER_SRC = [
        'precision highp float;',
        'uniform sampler2D uSrc;',
        'uniform mat4 uP;',
        'varying vec2 vTexCoord;',
        'void main() {',
        '    vec4 x = texture2D(uSrc, vTexCoord);',
        '    vec4 y = uP * x;',
        '    gl_FragColor = max(y, vec4(0.0));',
        '}'
    ].join('\n');

    // PICASSO fused kernel+cast: applies the final kernel matrix AND
    // the uint8 cast in one pass. Used for the K-1 iteration (and the sole pass
    // when K=1), eliminating the dedicated cast pass. precision highp is required
    // — mediump would saturate the [0..255]-range float ping-pong. Carries BOTH
    // uSrc and uP (unlike the plain cast which has only uSrc).
    var PICASSO_KERNEL_CAST_FRAGMENT_SHADER_SRC = [
        'precision highp float;',
        'uniform sampler2D uSrc;',
        'uniform mat4 uP;',
        'varying vec2 vTexCoord;',
        'void main() {',
        '    vec4 x = texture2D(uSrc, vTexCoord);',
        '    vec4 y = max(uP * x, vec4(0.0));',
        '    y = clamp(y, 0.0, 255.0);',
        '    gl_FragColor = (y + vec4(0.5)) / 255.0;',
        '}'
    ].join('\n');

    // PICASSO Mode-2 lane select (public issue #26): one RGBA output texel as a
    // sum of four 0/1 mat4 lane selections, one per source texel. GATHER packs
    // the enabled channels (spread over the layer textures on units 0..3) into
    // 1 or 2 texels in ascending channel order; SCATTER writes kernel output
    // lane j back to lane en[j] of its layer. Exact on uint8 data: each output
    // lane sums at most one 1.0 x input term. Linked lazily by
    // _ensurePicassoSelect (NOT by _initPicassoPrograms).
    var PICASSO_SELECT_SRC = [
        'precision highp float;',
        'uniform sampler2D uS0;',
        'uniform sampler2D uS1;',
        'uniform sampler2D uS2;',
        'uniform sampler2D uS3;',
        'uniform mat4 uG0;',
        'uniform mat4 uG1;',
        'uniform mat4 uG2;',
        'uniform mat4 uG3;',
        'varying vec2 vTexCoord;',
        'void main() {',
        '    gl_FragColor = uG0 * texture2D(uS0, vTexCoord) + uG1 * texture2D(uS1, vTexCoord)',
        '                 + uG2 * texture2D(uS2, vTexCoord) + uG3 * texture2D(uS3, vTexCoord);',
        '}'
    ].join('\n');

    // =========================================================================
    //  CLASS DEFINITION / CONSTRUCTOR
    //  HyperBlendWebGLDrawer extends OpenSeadragon.DrawerBase.
    //  Constructor initialises channel config, off-screen compositing canvases,
    //  WebGL context/program, and fast-path optimisation state.
    // =========================================================================

    // -----------------------------------------------------------------------
    // HyperBlendWebGLDrawer class
    // -----------------------------------------------------------------------

    var HyperBlendWebGLDrawer = class HyperBlendWebGLDrawer extends $.DrawerBase {

        constructor(options) {
            super(options);

            // Channel mode: 'rgba' (16ch) or 'rgb' (12ch — alpha channels locked)
            var channelMode = (options && options.channelMode) ||
                              (typeof window.__hyperBlendChannelMode !== 'undefined' ? window.__hyperBlendChannelMode : 'rgba');
            this._channelsPerImage = (channelMode === 'rgb') ? 3 : 4;

            // Locked channels: in RGB mode, channels 3/7/11/15 (.a slots) are
            // permanently disabled because RGB tiles have alpha=1.0 (not data).
            this._lockedChannels = new Set();
            if (this._channelsPerImage === 3) {
                for (var lc = 0; lc < 4; lc++) this._lockedChannels.add(lc * 4 + 3);
            }

            // Tone mapping mode: 0 = knee curve (default), 1 = Reinhard
            this._toneMode = 0;

            // Channel configuration: 16 channels, each { h, gain, enabled }
            // S is hardcoded 1.0 in _precomputeChannelColors(); V removed (redundant with Gain)
            this._channelConfig = [];
            for (var i = 0; i < 16; i++) {
                this._channelConfig.push({
                    h: Math.round((0.66 - (i / 15) * 0.66) * 100) / 100,
                    gain: 1.0,
                    enabled: false
                });
            }
            // Per-layer FBOs for compositing tiles (bypasses canvas premultiplied alpha)
            this._layerFBOs = [];
            this._layerFBOTextures = [];
            this._layerFBOWidth = 0;
            this._layerFBOHeight = 0;

            // Blit shader resources (for drawing tiles into layer FBOs)
            this._blitProgram = null;
            this._blitUniforms = {};
            this._blitAttribs = {};
            // Tile texture cache: avoids redundant CPU→GPU uploads during pan/zoom
            this._tileCache = new Map();
            this._frameCount = 0;
            // Cache cap sized for 1024×1024 tiles (~4MB VRAM each)
            // 300 entries ≈ ~1.2GB VRAM max — reasonable for modern GPUs
            this._tileCacheCap = 300;
            this._tileCacheBytes = 0;       // running sum of bytes(width*height*4) of cached tile textures
            this._tileCacheByteBudget = 768 * 1024 * 1024; // 768MB post-settle VRAM budget; independent of the 300-entry cap — whichever limit is hit first evicts
            this._evictionInterval = 60;    // check eviction every N frames
            this._evictionMaxAge = 240;     // evict tiles unused for N frames (~4s at 60fps)
            this._inactiveSettleInterval = 30; // settle inactive layers every N frames (not every frame)
            this._blitPosBuffer = null;
            this._clipData = new Float32Array(8);  // pre-allocated for tile blit (avoids per-tile GC)
            this._corners = new Float32Array(8);   // pre-allocated for tile corner computation
            this._lastLayerTileHashes = [];        // per-layer tile hashes for selective re-composite

            // WebGL setup
            this._gl = null;
            this._program = null;
            this._uniformLocations = {};
            this._attribLocations = {};  // cached attribute locations
            this._posBuffer = null;

            // Optimization: skip tile compositing when only uniforms changed
            this._texturesValid = false;   // true when layer textures are up-to-date
            this._lastVpX = NaN;
            this._lastVpY = NaN;
            this._lastVpW = NaN;
            this._lastVpRot = NaN;
            this._lastFlip = -1;
            this._lastZIndex = -1;         // detect z-level changes
            this._lastCanvasW = 0;
            this._lastCanvasH = 0;
            this._lastTileCounts = [];     // per-layer tile count for lightweight change detection
            this._lastTileChecksums = [];  // per-layer XOR checksum of cacheKey hashes
            this._lastTileSumChecksums = [];  // per-layer additive checksum (collision resistance)
            this._tileDropRejectedAge = 0;    // frames since last tile-drop rejection; escape hatch at 60
            this._lastTileAcceptFrame = -1000; // last frame a tile-driven composite was accepted; throttle floods to 1 per ~4 frames
            this._keepAliveScheduled = false; // guards a single pending out-of-draw() forceRedraw for the throttle defer keep-alive

            // Post-process (Beer's law) state
            this._postProcessConfig = {
                active: false,
                mode: 0.0,           // 0.0 = H&E (nuc=B, str=G), 1.0 = Trichrome (nuc=G, str=R, col=B)
                k: 2.5,
                unmix: 0.1,
                nucGain: 1.0,
                strGain: 1.0,
                colGain: 0.0,
                nucRGB: [0.86, 1.0, 0.30],
                strRGB: [0.05, 1.0, 0.544],
                colRGB: [0.2, 0.05, 0.3]
            };
            this._postProcessProgram = null;
            this._postProcessUniforms = {};
            this._postProcessAttribs = {};
            this._fbo = null;
            this._fboTexture = null;
            this._fboWidth = 0;
            this._fboHeight = 0;

            // Runtime denoise state — standalone Pass 2 (Option B).
            // threshold stored NORMALIZED 0..1 (display 0..255 divided by 255).
            // Default filter is 'guided' (shipped flagship); denoise is OFF by
            // default (active:false). strength is the 0..100 slider value (→ ε).
            this._denoiseConfig = { active: false, filter: 'guided', threshold: 8 / 255, strength: 50 };
            // epsilon derived from strength via _strengthToEpsilon (see setDenoiseConfig);
            // seed it so _runGuidedFilter has a valid ε even before any UI push.
            this._denoiseConfig.epsilon = this._strengthToEpsilon(this._denoiseConfig.strength);
            this._fbo2 = null;
            this._fbo2Texture = null;
            this._fbo2Width = 0;
            this._fbo2Height = 0;
            this._filterRegistry = {};          // name -> { program, uniforms, attribs }

            // ---- Guided Filter v2 state (lazy link, units 5/6/7) ----
            // _guidedProgramsLinked is set true at the 4-program link-success site
            // (LAZILY, on first denoise activation). _guidedSupported is resolved by
            // _ensureGuidedReady (the single resolve point) BEFORE the draw()
            // routing decision — never set only inside _runGuidedFilter.
            this._guidedProgramsLinked = false;
            this._guidedSupported = false;
            this._guidedSquareProgram = null;
            this._guidedSquareAttribs = {};
            this._guidedBoxProgram = null;
            this._guidedBoxUniforms = {};
            this._guidedBoxAttribs = {};
            this._guidedCoeffProgram = null;
            this._guidedCoeffUniforms = {};
            this._guidedCoeffAttribs = {};
            this._guidedRecombineProgram = null;
            this._guidedRecombineAttribs = {};
            // Float-FBO ROLE handles. The nine role names alias a four-pair pool
            // (_guidedPairs) — see the liveness schedule in _createGuidedFBOs; the
            // slot column there says which pool pair each role reads. Never allocate
            // a role its own pair: that is what the pool exists to avoid.
            this._guidedPairs = null;                                      // the 4 live pairs
            this._guidedTex_sq = null;     this._guidedFBO_sq = null;     // I*I          slot 0
            this._guidedTex_meanI = null;  this._guidedFBO_meanI = null;  // box(I)       slot 2
            this._guidedTex_meanII = null; this._guidedFBO_meanII = null; // box(I*I)     slot 3
            this._guidedTex_a = null;      this._guidedFBO_a = null;      // coeff a      slot 0
            this._guidedTex_b = null;      this._guidedFBO_b = null;      // coeff b      slot 3
            this._guidedTex_meanA = null;  this._guidedFBO_meanA = null;  // box(a)       slot 0
            this._guidedTex_meanB = null;  this._guidedFBO_meanB = null;  // box(b)       slot 3
            this._guidedTex_ping1 = null;  this._guidedFBO_ping1 = null;  // box H scratch slot 1
            this._guidedTex_ping2 = null;  this._guidedFBO_ping2 = null;  // box H scratch slot 1
            this._guidedFBOsAllocated = false;
            this._guidedFBOWidth = 0;
            this._guidedFBOHeight = 0;

            // Pre-allocated uniform arrays (avoid per-frame GC)
            this._uColor = new Float32Array(48);  // 16 channels × 3 RGB (pre-computed from HSV)
            this._uGain = new Float32Array(16);
            this._uEnabled = new Float32Array(16);
            this._precomputeChannelColors();  // initialize _uColor from default config

            // Context-loss banner
            this._contextBanner = null;

            // Linear unmixing state
            this._unmixEnabled = false;
            this._unmixMatrix = new Float32Array(128);  // 16 inputs x 8 outputs, zero-padded
            this._unmixMatrixDirty = true;
            this._numOutputs = 0;

            // Linear pre-blend FBO stage.
            // Two RGBA8 FBOs cover the full M ∈ [2,8] range — each holds 4
            // outputs, so M ≤ 4 uses only [0], 5 ≤ M ≤ 8 uses both. They are
            // lazy-allocated on the first updateUnmixConfig({active:true}) so
            // users who never enable Linear pay nothing.
            // _linearOutputReady gates the consumers (HyperBlend Pass 1
            // texture binding + PICASSO source-tex switch). draw() derives it
            // every frame from the production key (_linearProducedKey ===
            // _rawFrameSeq:_unmixMatrixVersion:_numOutputs); _runLinearPass
            // publishes the key only when it wrote every required target.
            // Two specialized programs: variant A writes outputs
            // 0..3, variant B writes outputs 4..7. B is compiled lazily on the
            // first M > 4 use. Per-program uniform/attrib caches + matrixUploaded
            // flags (WebGL2-footgun: uniform/attrib state is per-program).
            this._linearProgram = null;          // variant A (outputs 0..3)
            this._linearUniforms = {};
            this._linearAttribs = {};
            this._linearMatrixUploaded = false;
            this._linearProgramB = null;         // variant B (outputs 4..7, lazy)
            this._linearUniformsB = {};
            this._linearAttribsB = {};
            this._linearMatrixUploadedB = false;
            this._linearFBOs = [null, null];
            this._linearFBOTextures = [null, null];
            this._linearFBOWidth_pre = 0;
            this._linearFBOHeight_pre = 0;
            this._linearOutputReady = false;
            // Linear production tracking (issue #26 R8/R5).
            this._rawFrameSeq = 0;              // ++ on every successful layer composite
            this._unmixMatrixVersion = 0;       // ++ on every matrix / numOutputs update
            this._linearProducedKey = null;     // key of the last COMPLETE Linear write
            this._linearRetryFrames = 0;        // consecutive stale-key retry frames (cap 60)
            this._linearRetryWarned = false;

            // PICASSO stage state — lazy alloc on first activation.
            // Ping-pong A/B are now SHARED single scalars (one float fboA + one float fboB),
            // reused per layer because the kernel processes layers strictly sequentially.
            // Out stays PER-LAYER (4 uint8 textures) — units 0..3 need 4 distinct,
            // concurrently-bound textures.
            // Square N×N matrix stacked K times; never rectangular Cout×Cin.
            this._picassoSupported = null;          // null until first probe
            this._picassoActive = false;
            this._picassoMatrices = null;           // Array of K Float32Array(16), row-major
            this._picassoTransposed = null;         // Array of K Float32Array(16), col-major + iter-0 scale
            this._picassoTransposed8 = null;        // N>4: Array of K {AA,AB,BA,BB} col-major mat4 blocks
            this._picassoOut2 = null;               // N>4: 2 uint8 output texels [{fbo,tex}]
            this._picassoFloat2 = null;             // N>4 K>1: {A:[2 {fbo,tex}], B:[2 {fbo,tex}]} float ping-pong
            this._picassoBlockPlain = null;         // N>4 plain block-pass program {program,uniforms,attribs}
            this._picassoBlockFused = null;         // N>4 fused-cast block-pass program {program,uniforms,attribs}
            this._picassoMatricesUploaded = false;
            this._picassoK = 0;
            this._picassoN = 0;
            this._picassoFBOsAllocated = false;
            this._picassoOutputReady = false;      // cached Out textures valid across fast-path frames
            this._picassoFBO_A = null;             // shared float ping-pong A
            this._picassoFBO_B = null;             // shared float ping-pong B
            this._picassoFBO_Out = [];             // per-layer uint8 output (units 0..3)
            this._picassoTex_A = null;             // shared float ping-pong A texture
            this._picassoTex_B = null;             // shared float ping-pong B texture
            this._picassoTex_Out = [];             // per-layer uint8 output textures
            this._picassoFBOWidth = 0;
            this._picassoFBOHeight = 0;
            this._picassoProgram = null;
            this._picassoKernelCastProgram = null;  // fused kernel+cast
            this._picassoUniforms = {};
            this._picassoKernelCastUniforms = {};
            this._picassoAttribs = {};
            this._picassoKernelCastAttribs = {};
            // Mode-2 gather/scatter (public issue #26).
            this._picassoSel = null;               // [2 {fbo,tex}] uint8 NEAREST: gathered input / N<=4 kernel output
            this._picassoSelW = 0;
            this._picassoSelH = 0;
            this._picassoSelectProgram = null;     // PICASSO_SELECT_SRC program (lazy, _ensurePicassoSelect)
            this._picassoSelectInfo = null;        // {program, uniforms, attribs}
            this._picassoZeroTex = null;           // 1x1 zero texture for absent pass-one / select slots
            this._picassoGatherKey = null;         // 'std:<mask>' | 'chain' | null; published by draw() only
            this._picassoChainLinKey = null;       // Linear production key the cached chain output consumed
            this._picassoMaskWarned = -1;          // D3: warn once per mask when popcount != N
            this._picassoBoundMask = null;         // host-set enabled mask bound to an engaged raw-basis matrix (K4)
            this._picassoOrphanMatrices = null;    // C3: matrices engaged over Linear outputs whose Linear went off
            this._picassoFailKind = null;          // last reported stage failure (edge-triggers _onPicassoStateChange)
            this._picassoChainHoleWarned = false;  // A9': one warn per transition into a layer-0 hole
            // Optional host callback (E17/R2): called with 'alloc' | 'unsupported' |
            // 'kernel' when the PICASSO stage fails, or 'orphan' when a Mode-3 matrix
            // lost its Linear stage (C3). Edge-triggered. Never on context loss/restore.
            this._onPicassoStateChange = null;

            try {
                this._initWebGL();
            } catch (e) {
                $.console.error('[HyperBlendWebGLDrawer] _initWebGL threw:', e);
                this._gl = null;
                this._program = null;
            }

            // One-time OSD-internals contract canary flag (1.13)
            this._contractChecked = false;

            // WebGL context loss/restore handling
            this._contextLost = false;
            var self = this;
            this.canvas.addEventListener('webglcontextlost', function(e) {
                e.preventDefault();  // required to allow restoration
                self._contextLost = true;
                $.console.warn('[HyperBlendWebGLDrawer] WebGL context lost');
                if (self.viewer && self.viewer.element) {
                    if (!self._contextBanner) {
                        self._contextBanner = document.createElement('div');
                        self._contextBanner.style.cssText = 'position:absolute;top:0;left:0;right:0;padding:12px 16px;z-index:10000;background:#d32f2f;color:#fff;font:bold 14px/1.4 sans-serif;text-align:center;pointer-events:none;';
                        self.viewer.element.style.position = self.viewer.element.style.position || 'relative';
                        self.viewer.element.appendChild(self._contextBanner);
                    }
                    self._contextBanner.textContent = 'WebGL context lost \u2014 recovering GPU resources\u2026';
                    self._contextBanner.style.display = 'block';
                }
            });
            this.canvas.addEventListener('webglcontextrestored', function() {
                $.console.log('[HyperBlendWebGLDrawer] WebGL context restored, reinitializing');
                self._contextLost = false;
                if (self._contextBanner) self._contextBanner.style.display = 'none';
                self._tileCache.clear();
                self._tileCacheBytes = 0;
                self._layerFBOs = [];
                self._layerFBOTextures = [];
                self._layerFBOWidth = 0;
                self._layerFBOHeight = 0;
                self._fboWidth = 0;
                self._fboHeight = 0;
                // Denoise FBO2 is bound to the lost context too — _initWebGL below
                // re-creates _fbo2/_fbo2Texture at 1x1, so drop the stale handles
                // and reset sizes so the realloc'd texture isn't mistaken for
                // correctly-sized on the next denoise frame.
                self._fbo2 = null;
                self._fbo2Texture = null;
                self._fbo2Width = 0;
                self._fbo2Height = 0;
                // Guided filter resources are bound to the lost context too. Programs
                // re-link in _initWebGL below; the float FBOs re-alloc lazily via
                // _ensureGuidedReady. Note: the float-format fields are re-probed
                // lazily in the guided resolve path because _picassoSupported is reset
                // to null at the PICASSO block below — _ensureGuidedReady re-runs
                // _probePicassoExtensions() before reading _picassoFloatInternalFmt.
                self._guidedSquareProgram = null;
                self._guidedBoxProgram = null;
                self._guidedCoeffProgram = null;
                self._guidedRecombineProgram = null;
                self._guidedPairs = null;
                self._guidedTex_sq = null;     self._guidedFBO_sq = null;
                self._guidedTex_meanI = null;  self._guidedFBO_meanI = null;
                self._guidedTex_meanII = null; self._guidedFBO_meanII = null;
                self._guidedTex_a = null;      self._guidedFBO_a = null;
                self._guidedTex_b = null;      self._guidedFBO_b = null;
                self._guidedTex_meanA = null;  self._guidedFBO_meanA = null;
                self._guidedTex_meanB = null;  self._guidedFBO_meanB = null;
                self._guidedTex_ping1 = null;  self._guidedFBO_ping1 = null;
                self._guidedTex_ping2 = null;  self._guidedFBO_ping2 = null;
                self._guidedFBOsAllocated = false;
                self._guidedFBOWidth = 0;
                self._guidedFBOHeight = 0;
                self._guidedProgramsLinked = false;
                self._guidedSupported = false;
                self._lastTileCounts = [];
                self._lastTileChecksums = [];
                self._lastTileSumChecksums = [];
                self._lastVpX = NaN;
                self._lastVpY = NaN;
                self._lastVpW = NaN;
                self._lastVpRot = NaN;
                self._lastFlip = -1;
                self._lastLayerTileHashes = [];
                self._texturesValid = false;
                self._unmixMatrixDirty = true;
                // PICASSO resources are bound to the lost context — drop and
                // let updatePicassoConfig lazy-realloc on next activation.
                self._picassoFBOsAllocated = false;
                self._picassoOutputReady = false;  // Out textures nulled below
                self._picassoFBO_A = null;         // shared scalar
                self._picassoFBO_B = null;         // shared scalar
                self._picassoFBO_Out = [];
                self._picassoTex_A = null;         // shared scalar
                self._picassoTex_B = null;         // shared scalar
                self._picassoTex_Out = [];
                self._picassoOut2 = null;          // wide-path sets: died with the context;
                self._picassoFloat2 = null;        // _ensureWidePicassoFBOs rebuilds on demand
                self._picassoProgram = null;
                self._picassoKernelCastProgram = null;  // fused program
                self._picassoFBOWidth = 0;
                self._picassoFBOHeight = 0;
                // Mode-2 gather/scatter resources died with the context too;
                // _ensurePicassoSelect / _ensurePicassoZeroTex rebuild lazily.
                self._picassoSel = null;
                self._picassoSelW = 0;
                self._picassoSelH = 0;
                self._picassoSelectProgram = null;
                self._picassoSelectInfo = null;
                self._picassoZeroTex = null;
                self._picassoGatherKey = null;
                self._picassoChainLinKey = null;
                // The lost context invalidated the float-FBO extension objects
                // probed at construction. Reset to null so _ensurePicassoResources
                // re-runs _probePicassoExtensions() before re-creating FBOs —
                // without this the stale `true` lets _createPicassoFBOs hit an
                // incomplete FBO and set _picassoSupported=false permanently.
                self._picassoSupported = null;
                // Linear pre-blend resources are also bound to the lost
                // context — drop and let _ensureLinearResources lazy-realloc.
                self._linearProgram = null;
                self._linearMatrixUploaded = false;
                self._linearProgramB = null;
                self._linearMatrixUploadedB = false;
                self._linearFBOs = [null, null];
                self._linearFBOTextures = [null, null];
                self._linearFBOWidth_pre = 0;
                self._linearFBOHeight_pre = 0;
                self._linearOutputReady = false;
                self._linearProducedKey = null;
                try {
                    self._initWebGL();
                    if (self.viewer) self.viewer.forceRedraw();
                } catch (e) {
                    $.console.error('[HyperBlendWebGLDrawer] Failed to reinit after context restore:', e);
                }
            });

            // Allow tile-drawn events (for filter bundle compatibility)
            try {
                this.viewer.allowEventHandler("tile-drawn");
                this.viewer.allowEventHandler("tile-drawing");
            } catch (e) {
                $.console.warn('[HyperBlendWebGLDrawer] allowEventHandler failed:', e);
            }

            // Probe PICASSO float-FBO extensions. Drawer init succeeds regardless;
            // _picassoSupported just gates updatePicassoConfig({active:true}).
            this._probePicassoExtensions();

        }

        // =====================================================================
        //  DRAWERBASE ABSTRACT METHOD IMPLEMENTATIONS
        //  Required overrides: isSupported, getType, getSupportedDataFormats,
        //  _createDrawingElement, canRotate, setImageSmoothingEnabled, destroy.
        // =====================================================================

        // ---- Abstract method implementations ----

        static isSupported() {
            if (typeof document === 'undefined') { return false; }
            var c = document.createElement('canvas');
            var gl = c.getContext('webgl2') || c.getContext('webgl') || c.getContext('experimental-webgl');
            if (!gl) { return false; }
            // Validate that all shaders compile and FBO works on this GPU/driver
            try {
                // Helper to compile and check a shader
                function testShader(type, src) {
                    var s = gl.createShader(type);
                    gl.shaderSource(s, src);
                    gl.compileShader(s);
                    var ok = gl.getShaderParameter(s, gl.COMPILE_STATUS);
                    return { shader: s, ok: ok };
                }

                // Test main vertex + fragment shaders
                var vs = testShader(gl.VERTEX_SHADER, VERTEX_SHADER_SRC);
                var fs = testShader(gl.FRAGMENT_SHADER, FRAGMENT_SHADER_SRC);
                // Test blit fragment shader
                var blitFs = testShader(gl.FRAGMENT_SHADER, BLIT_FRAGMENT_SRC);
                // Test Beer's law fragment shader
                var beersFs = testShader(gl.FRAGMENT_SHADER, BEERS_LAW_FRAGMENT_SRC);

                var allOk = vs.ok && fs.ok && blitFs.ok && beersFs.ok;

                // Test FBO creation
                var fboOk = false;
                if (allOk) {
                    var tex = gl.createTexture();
                    gl.bindTexture(gl.TEXTURE_2D, tex);
                    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
                    var fbo = gl.createFramebuffer();
                    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
                    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
                    fboOk = (gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE);
                    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
                    gl.deleteFramebuffer(fbo);
                    gl.deleteTexture(tex);
                }

                // Probe PICASSO float-FBO extensions for diagnostic logging only —
                // missing extensions disable the PICASSO stage but do not fail the
                // drawer (HyperBlend/Linear keep working). The authoritative gate
                // lives in the instance probe (_probePicassoExtensions).
                var isWebGL2Static = (typeof WebGL2RenderingContext !== 'undefined' &&
                                       gl instanceof WebGL2RenderingContext);
                var picExtOK;
                if (isWebGL2Static) {
                    picExtOK = !!gl.getExtension('EXT_color_buffer_float');
                    if (!picExtOK) {
                        console.warn('[HyperBlendWebGLDrawer] isSupported: PICASSO disabled — missing EXT_color_buffer_float on WebGL 2.');
                    }
                } else {
                    var hasFloatTex = !!gl.getExtension('OES_texture_float');
                    var hasFloatRT = !!gl.getExtension('WEBGL_color_buffer_float');
                    picExtOK = hasFloatTex && hasFloatRT;
                    if (!picExtOK) {
                        console.warn('[HyperBlendWebGLDrawer] isSupported: PICASSO extensions unavailable (OES_texture_float=' +
                            hasFloatTex + ', WEBGL_color_buffer_float=' + hasFloatRT + '). PICASSO stage will be disabled.');
                    }
                }

                // Cleanup all test shaders
                gl.deleteShader(vs.shader);
                gl.deleteShader(fs.shader);
                gl.deleteShader(blitFs.shader);
                gl.deleteShader(beersFs.shader);
                c.width = 1;
                c.height = 1;

                if (!allOk) {
                    console.warn('[HyperBlendWebGLDrawer] isSupported: shader compilation failed');
                    return false;
                }
                if (!fboOk) {
                    console.warn('[HyperBlendWebGLDrawer] isSupported: FBO creation failed');
                    return false;
                }
            } catch (e) {
                c.width = 1;
                c.height = 1;
                console.warn('[HyperBlendWebGLDrawer] isSupported: exception during capability test:', e);
                return false;
            }
            return true;
        }

        getType() {
            return 'hyperblend-webgl';
        }

        getSupportedDataFormats() {
            return SUPPORTED_FORMATS;
        }

        _createDrawingElement() {
            var canvas = $.makeNeutralElement('canvas');
            var viewportSize = this._calculateCanvasSize();
            canvas.width = viewportSize.x;
            canvas.height = viewportSize.y;
            return canvas;
        }

        canRotate() {
            return true;
        }

        setImageSmoothingEnabled(enabled) {
            // No-op: FBO compositing does not use 2D canvas smoothing
        }

        destroy() {
            if (this._contextBanner && this._contextBanner.parentNode) {
                this._contextBanner.parentNode.removeChild(this._contextBanner);
                this._contextBanner = null;
            }
            var gl = this._gl;
            if (gl) {
                // Layer FBOs
                for (var i = 0; i < this._layerFBOTextures.length; i++) {
                    if (this._layerFBOTextures[i]) gl.deleteTexture(this._layerFBOTextures[i]);
                    if (this._layerFBOs[i]) gl.deleteFramebuffer(this._layerFBOs[i]);
                }
                // Tile texture cache
                if (this._tileCache) {
                    var self = this;
                    this._tileCache.forEach(function(entry) {
                        gl.deleteTexture(entry.texture);
                    });
                    this._tileCache.clear();
                    this._tileCacheBytes = 0;
                }
                // Blit resources
                if (this._blitPosBuffer) gl.deleteBuffer(this._blitPosBuffer);
                if (this._blitProgram) gl.deleteProgram(this._blitProgram);
                // Main resources
                if (this._posBuffer) gl.deleteBuffer(this._posBuffer);
                if (this._texBufferFBO) gl.deleteBuffer(this._texBufferFBO);
                if (this._program) gl.deleteProgram(this._program);
                // Post-process resources
                if (this._postProcessProgram) gl.deleteProgram(this._postProcessProgram);
                if (this._fboTexture) gl.deleteTexture(this._fboTexture);
                if (this._fbo) gl.deleteFramebuffer(this._fbo);
                // Denoise resources (FBO2 — shared denoise/Beer's intermediate)
                if (this._fbo2Texture) gl.deleteTexture(this._fbo2Texture);
                if (this._fbo2) gl.deleteFramebuffer(this._fbo2);
                // Guided filter resources (3+1 programs + the 4-pair float-FBO pool).
                // Free the POOL, not the nine role handles — several roles share one
                // pair, so the handles would double-delete.
                if (this._guidedSquareProgram) gl.deleteProgram(this._guidedSquareProgram);
                if (this._guidedBoxProgram) gl.deleteProgram(this._guidedBoxProgram);
                if (this._guidedCoeffProgram) gl.deleteProgram(this._guidedCoeffProgram);
                if (this._guidedRecombineProgram) gl.deleteProgram(this._guidedRecombineProgram);
                if (this._guidedPairs) {
                    for (var gk = 0; gk < this._guidedPairs.length; gk++) {
                        if (this._guidedPairs[gk].tex) gl.deleteTexture(this._guidedPairs[gk].tex);
                        if (this._guidedPairs[gk].fbo) gl.deleteFramebuffer(this._guidedPairs[gk].fbo);
                    }
                }
                // PICASSO resources (6 FBOs + 6 textures + 2 programs)
                // A/B are shared single scalars; Out stays per-layer.
                if (this._picassoFBO_A) gl.deleteFramebuffer(this._picassoFBO_A);
                if (this._picassoTex_A) gl.deleteTexture(this._picassoTex_A);
                if (this._picassoFBO_B) gl.deleteFramebuffer(this._picassoFBO_B);
                if (this._picassoTex_B) gl.deleteTexture(this._picassoTex_B);
                for (var pk = 0; pk < this._picassoFBO_Out.length; pk++) {
                    if (this._picassoFBO_Out[pk]) gl.deleteFramebuffer(this._picassoFBO_Out[pk]);
                    if (this._picassoTex_Out[pk]) gl.deleteTexture(this._picassoTex_Out[pk]);
                }
                // N>4 wide-path resources (2 uint8 Out2 + up to 4 float ping-pong).
                if (this._picassoOut2) {
                    for (var po2 = 0; po2 < this._picassoOut2.length; po2++) {
                        if (this._picassoOut2[po2]) {
                            if (this._picassoOut2[po2].fbo) gl.deleteFramebuffer(this._picassoOut2[po2].fbo);
                            if (this._picassoOut2[po2].tex) gl.deleteTexture(this._picassoOut2[po2].tex);
                        }
                    }
                }
                if (this._picassoFloat2) {
                    var pf2sides = [this._picassoFloat2.A, this._picassoFloat2.B];
                    for (var ps = 0; ps < pf2sides.length; ps++) {
                        var side = pf2sides[ps] || [];
                        for (var pe = 0; pe < side.length; pe++) {
                            if (side[pe]) {
                                if (side[pe].fbo) gl.deleteFramebuffer(side[pe].fbo);
                                if (side[pe].tex) gl.deleteTexture(side[pe].tex);
                            }
                        }
                    }
                }
                if (this._picassoProgram) gl.deleteProgram(this._picassoProgram);
                if (this._picassoKernelCastProgram) gl.deleteProgram(this._picassoKernelCastProgram);
                // Block-pass programs (plain + fused-cast); freed alongside the N≤4 programs.
                if (this._picassoBlockPlain && this._picassoBlockPlain.program) gl.deleteProgram(this._picassoBlockPlain.program);
                if (this._picassoBlockFused && this._picassoBlockFused.program) gl.deleteProgram(this._picassoBlockFused.program);
                // Mode-2 gather/scatter resources (2 Sel pairs + select program + zero texture).
                if (this._picassoSel) {
                    for (var psl = 0; psl < this._picassoSel.length; psl++) {
                        if (this._picassoSel[psl].fbo) gl.deleteFramebuffer(this._picassoSel[psl].fbo);
                        if (this._picassoSel[psl].tex) gl.deleteTexture(this._picassoSel[psl].tex);
                    }
                }
                if (this._picassoSelectProgram) gl.deleteProgram(this._picassoSelectProgram);
                if (this._picassoZeroTex) gl.deleteTexture(this._picassoZeroTex);
                // Linear pre-blend resources
                for (var lpi = 0; lpi < this._linearFBOs.length; lpi++) {
                    if (this._linearFBOs[lpi]) gl.deleteFramebuffer(this._linearFBOs[lpi]);
                    if (this._linearFBOTextures[lpi]) gl.deleteTexture(this._linearFBOTextures[lpi]);
                }
                if (this._linearProgram) gl.deleteProgram(this._linearProgram);
                if (this._linearProgramB) gl.deleteProgram(this._linearProgramB);
            }
            this._layerFBOs = [];
            this._layerFBOTextures = [];
            this._picassoFBO_A = null;  // shared scalar
            this._picassoFBO_B = null;  // shared scalar
            this._picassoFBO_Out = [];
            this._picassoTex_A = null;  // shared scalar
            this._picassoTex_B = null;  // shared scalar
            this._picassoTex_Out = [];
            this._picassoOut2 = null;
            this._picassoFloat2 = null;
            this._picassoBlockPlain = null;
            this._picassoBlockFused = null;
            this._picassoSel = null;
            this._picassoSelectProgram = null;
            this._picassoSelectInfo = null;
            this._picassoZeroTex = null;
            this._picassoGatherKey = null;
            this._linearFBOs = [null, null];
            this._linearFBOTextures = [null, null];
            this._linearProgram = null;
            this._linearMatrixUploaded = false;
            this._linearProgramB = null;
            this._linearMatrixUploadedB = false;
            this._linearOutputReady = false;
            this._linearProducedKey = null;
            // Guided filter handle reset (post-destroy clean state).
            this._guidedSquareProgram = null;
            this._guidedBoxProgram = null;
            this._guidedCoeffProgram = null;
            this._guidedRecombineProgram = null;
            this._guidedPairs = null;
            this._guidedTex_sq = null;     this._guidedFBO_sq = null;
            this._guidedTex_meanI = null;  this._guidedFBO_meanI = null;
            this._guidedTex_meanII = null; this._guidedFBO_meanII = null;
            this._guidedTex_a = null;      this._guidedFBO_a = null;
            this._guidedTex_b = null;      this._guidedFBO_b = null;
            this._guidedTex_meanA = null;  this._guidedFBO_meanA = null;
            this._guidedTex_meanB = null;  this._guidedFBO_meanB = null;
            this._guidedTex_ping1 = null;  this._guidedFBO_ping1 = null;
            this._guidedTex_ping2 = null;  this._guidedFBO_ping2 = null;
            this._guidedFBOsAllocated = false;
            this._guidedFBOWidth = 0;
            this._guidedFBOHeight = 0;
            this._guidedProgramsLinked = false;
            this._guidedSupported = false;
            this.canvas.width = 1;
            this.canvas.height = 1;
            this.container.removeChild(this.canvas);
            super.destroy();
        }

        // =====================================================================
        //  MAIN DRAW METHOD
        //  Called by OSD each frame.  Two code paths:
        //    FULL PATH — viewport, z-level, or tiles changed: re-composite
        //      tiles onto off-screen canvases, upload as GL textures, then
        //      set uniforms and draw a full-screen quad.
        //    FAST PATH — only channel config (uniforms) changed: skip tile
        //      compositing, rebind cached textures, update uniforms, draw quad.
        // =====================================================================

        // ---- Main draw method ----

        draw(tiledImages) {
            if (this._contextLost) return;  // suppress draws during context loss
            var gl = this._gl;
            if (!gl || !this._program) {
                if (tiledImages && tiledImages.length > 0) {
                    this._raiseDrawerErrorEvent(tiledImages[0],
                        'HyperBlendWebGLDrawer: WebGL context or shader program unavailable.');
                }
                return;
            }

            var __bt0 = 0;
            if (window.__hyperBenchEnabled) { __bench.drawCalls++; __bt0 = performance.now(); }

            // Resize the canvas if the viewport changed
            var viewportSize = this._calculateCanvasSize();
            if (this.canvas.width !== viewportSize.x || this.canvas.height !== viewportSize.y) {
                this.canvas.width = viewportSize.x;
                this.canvas.height = viewportSize.y;
                this._texturesValid = false;
            }

            var canvasW = this.canvas.width;
            var canvasH = this.canvas.height;

            // Detect whether viewport/z-level changed (requires full re-composite)
            this._frameCount++;
            var zIdx = (typeof window.currentZIndex !== 'undefined') ? window.currentZIndex : 0;
            var vpBounds = this.viewport.getBounds(true);
            var vpX = Math.round(vpBounds.x * 1e6);
            var vpY = Math.round(vpBounds.y * 1e6);
            var vpW = Math.round(vpBounds.width * 1e6);
            var vpRot = Math.round(this.viewport.getRotation(true) * 100);
            var vpFlip = this.viewport.getFlip() ? 1 : 0;

            // Check if tiles changed (new tiles loaded, tiles unloaded, etc.)
            // NOTE: Do NOT include _needsDraw in the hash — forceRedraw() sets it
            // on every slider change, which would defeat the fast path entirely.
            var activeLayers = this._getActiveLayers(tiledImages);
            var viewportChanged = (vpX !== this._lastVpX || vpY !== this._lastVpY ||
                                    vpW !== this._lastVpW || vpRot !== this._lastVpRot ||
                                    vpFlip !== this._lastFlip);
            var zChanged = (zIdx !== this._lastZIndex);
            var sizeChanged = (canvasW !== this._lastCanvasW || canvasH !== this._lastCanvasH);

            // Skip expensive string hashing when viewport already forces recomposite.
            // For static viewports, use count + checksum (detects both tile additions
            // and same-count replacements without GC-heavy string concatenation).
            //
            // IMPORTANT: Only trigger re-composite when tiles IMPROVE (count increases).
            // OSD cache eviction can cause tile counts to DROP (fine tiles evicted,
            // coarse fallbacks returned by getTilesToDraw). Re-compositing with fewer
            // tiles would overwrite our good FBO content with blurry coarse tiles.
            // Our GPU _tileCache retains the fine textures independently of OSD's cache.
            var tilesChanged = false;
            var tileDropRejected = false;
            if (!viewportChanged && !zChanged && !sizeChanged) {
                var totalNow = 0, totalPrev = 0;
                var newCounts = [], newChecksums = [], newSumChecksums = [];
                for (var thi = 0; thi < activeLayers.length; thi++) {
                    var ti = activeLayers[thi];
                    var count = 0;
                    var checksum = 0;
                    var sumChecksum = 0;
                    if (ti && ti._tilesToDraw) {
                        for (var thj = 0; thj < ti._tilesToDraw.length; thj++) {
                            var levelTiles = ti._tilesToDraw[thj];
                            if (Array.isArray(levelTiles)) {
                                for (var thk = 0; thk < levelTiles.length; thk++) {
                                    if (levelTiles[thk] && levelTiles[thk].tile) {
                                        count++;
                                        var h = this._hashCacheKey(levelTiles[thk].tile.cacheKey);
                                        checksum = (checksum ^ h) | 0;
                                        sumChecksum = (sumChecksum + h) | 0;
                                    }
                                }
                            }
                        }
                    }
                    totalNow += count;
                    totalPrev += (this._lastTileCounts[thi] || 0);
                    newCounts.push(count);
                    newChecksums.push(checksum);
                    newSumChecksums.push(sumChecksum);
                    if (count !== (this._lastTileCounts[thi] || 0) || checksum !== (this._lastTileChecksums[thi] || 0) || sumChecksum !== (this._lastTileSumChecksums[thi] || 0)) {
                        tilesChanged = true;
                    }
                }
                // Reject tile-change composites when total tile count dropped —
                // OSD cache eviction replaced fine tiles with coarse fallbacks.
                // Keep existing FBO content (which has the fine tiles from GPU cache).
                // Do NOT update tracking on rejection so future frames compare
                // against the last good composite, not the degraded state.
                // Escape hatch: after 60 frames (~1s) of continuous rejection,
                // force-accept to prevent indefinitely stale FBO content.
                if (tilesChanged && totalNow < totalPrev && this._tileDropRejectedAge < 60) {
                    tilesChanged = false;
                    tileDropRejected = true;
                    this._tileDropRejectedAge++;
                    if (window.__hyperBenchEnabled) __bench.tileDropRejections++;
                    // Protect tiles from OSD cache eviction during rejection.
                    // Without this, rejected tiles lose beingDrawn protection
                    // (reset by OSD's _updateLevelsForViewport), OSD evicts them,
                    // causing cascading tile drops (vicious cycle).
                    for (var bdi = 0; bdi < activeLayers.length; bdi++) {
                        var bdTi = activeLayers[bdi];
                        if (bdTi && bdTi._tilesToDraw) {
                            for (var bdj = 0; bdj < bdTi._tilesToDraw.length; bdj++) {
                                var bdLevel = bdTi._tilesToDraw[bdj];
                                if (Array.isArray(bdLevel)) {
                                    for (var bdk = 0; bdk < bdLevel.length; bdk++) {
                                        if (bdLevel[bdk] && bdLevel[bdk].tile && bdLevel[bdk].tile.loaded) {
                                            bdLevel[bdk].tile.beingDrawn = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                } else if (tilesChanged) {
                    // Tile-flood composite throttle: cap tile-driven recomposites
                    // (and the Linear/Beer's-law passes that follow) to one per ~4
                    // frames during streaming floods. Bypassed when the tile-drop
                    // escape hatch is engaged (_tileDropRejectedAge >= 60) so its
                    // exact force-accept semantics and timing are unchanged.
                    // On defer: suppress this frame's composite (tilesChanged=false)
                    // WITHOUT updating tracking or _tileDropRejectedAge — constraint
                    // 4/5 requires drop rejection to keep comparing against the last
                    // GOOD composite. The keep-alive forceRedraw() is scheduled
                    // OUTSIDE draw() (via setTimeout) because OSD 6.0.2's
                    // updateOnce unconditionally clears forceRedraw AFTER drawWorld()
                    // returns — an inline forceRedraw() set during draw() would be
                    // swallowed. The scheduled call guarantees another draw() tick
                    // (advancing _frameCount) so the deferred composite is not
                    // stranded if OSD settles after the flood's last tile.
                    if (this._tileDropRejectedAge < 60 &&
                        (this._frameCount - this._lastTileAcceptFrame) < 4) {
                        tilesChanged = false;
                        if (!this._keepAliveScheduled && this.viewer) {
                            this._keepAliveScheduled = true;
                            setTimeout(() => {
                                this._keepAliveScheduled = false;
                                if (this.viewer) this.viewer.forceRedraw();
                            }, 0);
                        }
                    } else {
                        if (window.__hyperBenchEnabled && totalNow < totalPrev) __bench.escapeHatchFires++;
                        this._lastTileCounts = newCounts;
                        this._lastTileChecksums = newChecksums;
                        this._lastTileSumChecksums = newSumChecksums;
                        this._tileDropRejectedAge = 0;
                        this._lastTileAcceptFrame = this._frameCount;
                    }
                }
            }

            // Fast path: skip composite only when NOTHING changed except uniforms.
            // Viewport/tile/z changes always force a full composite — a slider
            // event coinciding with zoom must not suppress tile uploads.
            var needsComposite = !this._texturesValid || viewportChanged || zChanged || sizeChanged || tilesChanged;

            if (needsComposite) {
                if (window.__hyperBenchEnabled) __bench.fullPathFrames++;
                // ---- FULL PATH: composite tiles into per-layer FBOs ----
                // Unbind layer textures from units 0-3 to prevent feedback loop
                // (they may still be bound from previous frame's Pass 1)
                for (var ub = 0; ub < this._layerFBOTextures.length; ub++) {
                    gl.activeTexture(gl.TEXTURE0 + ub);
                    gl.bindTexture(gl.TEXTURE_2D, null);
                }
                this._resizeLayerFBOs(canvasW, canvasH);
                // Resize PICASSO FBOs alongside layer FBOs so the ping-pong
                // chain shares the canvas dimensions. Skipped when inactive
                // to avoid VRAM cost on users who never enable PICASSO.
                if (this._picassoActive && this._picassoFBOsAllocated) {
                    this._resizePicassoFBOs(canvasW, canvasH);
                }

                // getTilesToDraw() ONCE per TiledImage (OSD rule: once per frame)
                var layerTileInfos = [];
                for (var li = 0; li < activeLayers.length; li++) {
                    var tiledImage = activeLayers[li];
                    if (!tiledImage) {
                        layerTileInfos.push([]);
                        continue;
                    }
                    layerTileInfos.push(tiledImage.getTilesToDraw());
                }

                // Composite tiles into layer FBOs (bypasses 2D canvas premultiplied alpha)
                // Per-layer optimization: skip layers whose tiles haven't changed
                var forceAll = !this._texturesValid || viewportChanged || zChanged || sizeChanged;
                gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
                gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
                for (var li = 0; li < activeLayers.length; li++) {
                    if (!activeLayers[li] || layerTileInfos[li].length === 0) {
                        if (li < this._layerFBOs.length && (forceAll || !this._lastLayerTileHashes[li])) {
                            gl.bindFramebuffer(gl.FRAMEBUFFER, this._layerFBOs[li]);
                            gl.viewport(0, 0, canvasW, canvasH);
                            gl.clearColor(0, 0, 0, 0);
                            gl.clear(gl.COLOR_BUFFER_BIT);
                        }
                        this._lastLayerTileHashes[li] = null;
                        continue;
                    }
                    // Always composite all layers — even those with no enabled channels.
                    // The shader handles enabled/disabled via uniforms; FBOs must contain
                    // raw tile data for both the spectrum inspector (readPixelChannels reads
                    // ALL channels) and unmixing (matrix multiply needs all 16 inputs).
                    // Check if this layer's tiles actually changed (integer count+checksum, no GC)
                    var lhCount = layerTileInfos[li].length;
                    var lhChecksum = 0;
                    var lhSumChecksum = 0;
                    for (var lhi = 0; lhi < lhCount; lhi++) {
                        if (!layerTileInfos[li][lhi] || !layerTileInfos[li][lhi].tile) continue;
                        var lhHash = this._hashCacheKey(layerTileInfos[li][lhi].tile.cacheKey);
                        lhChecksum = (lhChecksum ^ lhHash) | 0;
                        lhSumChecksum = (lhSumChecksum + lhHash) | 0;
                    }
                    var prev = this._lastLayerTileHashes[li];
                    if (!forceAll && prev && prev.count === lhCount && prev.checksum === lhChecksum && prev.sumChecksum === lhSumChecksum) {
                        continue;  // skip — this layer's FBO is still valid
                    }
                    this._compositeTilesToFBO(activeLayers[li], layerTileInfos[li], li, canvasW, canvasH, forceAll);
                    this._lastLayerTileHashes[li] = { count: lhCount, checksum: lhChecksum, sumChecksum: lhSumChecksum };
                }
                // 3.2: UNPACK_PREMULTIPLY_ALPHA_WEBGL is already false (set pre-composite,
                // never set true anywhere) — redundant re-set deleted. FLIP_Y must be
                // reset because it is set true during the pre-composite pass.
                gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);

                // Ensure no layer FBO is bound before sampling layer textures
                // (skip-disabled and empty-layer paths clear FBOs without unbinding)
                gl.bindFramebuffer(gl.FRAMEBUFFER, null);

                // Bind layer FBO textures to units 0-3
                for (var ti = 0; ti < this._layerFBOTextures.length; ti++) {
                    gl.activeTexture(gl.TEXTURE0 + ti);
                    gl.bindTexture(gl.TEXTURE_2D, this._layerFBOTextures[ti]);
                }

                // Update state tracking
                this._lastVpX = vpX;
                this._lastVpY = vpY;
                this._lastVpW = vpW;
                this._lastVpRot = vpRot;
                this._lastFlip = vpFlip;
                this._lastZIndex = zIdx;
                this._lastCanvasW = canvasW;
                this._lastCanvasH = canvasH;

                var totalTilesComposited = 0;
                for (var tc = 0; tc < layerTileInfos.length; tc++) {
                    totalTilesComposited += layerTileInfos[tc].length;
                }
                // After a forced composite (viewport/z/size), reset tile tracking
                // to match the actually-composited state so future tile-change checks
                // compare against this baseline (not a stale "best" from before the change).
                if (forceAll) {
                    this._tileDropRejectedAge = 0;
                    this._lastTileAcceptFrame = this._frameCount; // throttle baseline: viewport/z/size force-composite counts as an accept
                    this._lastTileCounts = [];
                    this._lastTileChecksums = [];
                    this._lastTileSumChecksums = [];
                    // Note: _lastLayerTileHashes are already set per-layer in the
                    // compositing loop above — do NOT reset them here or the next
                    // non-forceAll frame would re-composite all layers unnecessarily.
                    for (var rti = 0; rti < layerTileInfos.length; rti++) {
                        // Reuse per-layer hashes already computed in compositing loop
                        var cached = this._lastLayerTileHashes[rti];
                        this._lastTileCounts.push(cached ? cached.count : 0);
                        this._lastTileChecksums.push(cached ? cached.checksum : 0);
                        this._lastTileSumChecksums.push(cached ? cached.sumChecksum : 0);
                    }
                }
                // An empty composite is valid — FBOs are in correct state (cleared).
                // Setting false when totalTilesComposited=0 caused needsComposite=true
                // every frame, running the full path endlessly doing nothing.
                this._texturesValid = true;
                // R8: a new raw composite makes every derived Linear output stale.
                this._rawFrameSeq++;

                // Raise events for compatibility
                for (var ei = 0; ei < activeLayers.length; ei++) {
                    if (activeLayers[ei] && layerTileInfos[ei].length > 0) {
                        var lastDrawn = layerTileInfos[ei].map(function(info) { return info.tile; });
                        this._raiseTiledImageDrawnEvent(activeLayers[ei], lastDrawn);
                    }
                }
            } else {
                if (window.__hyperBenchEnabled) __bench.fastPathFrames++;
                // ---- FAST PATH: FBO textures still valid, just re-bind them ----
                for (var fti = 0; fti < this._layerFBOTextures.length; fti++) {
                    gl.activeTexture(gl.TEXTURE0 + fti);
                    gl.bindTexture(gl.TEXTURE_2D, this._layerFBOTextures[fti]);
                }
            }

            // Settle inactive TiledImages so OSD's setDrawn() sees non-empty
            // _lastDrawn and stops re-triggering the render loop.
            // Throttled: only runs every _inactiveSettleInterval frames to
            // avoid per-frame CPU cost that scales with total z-level count.
            // Once settled, _lastDrawn persists and setDrawn() returns false
            // until OSD invalidates the layer (z-switch, tile load, etc.).
            if (this._frameCount % this._inactiveSettleInterval === 0) {
                for (var iAll = 0; iAll < tiledImages.length; iAll++) {
                    if (activeLayers.indexOf(tiledImages[iAll]) === -1) {
                        tiledImages[iAll].getTilesToDraw();
                    }
                }
            }

            // Periodic cache eviction (runs on all frames, not just composite frames)
            if (this._frameCount % this._evictionInterval === 0) {
                this._evictStaleTiles(viewportChanged);
            }

            // ---- PICASSO stage teardown (O4) ----
            // updatePicassoConfig is a frozen region, so the toggle-off free lives
            // here: on the first frame after deactivation the float/uint8 targets
            // are released (see _freePicassoFBOs). Runs AFTER this frame's raw
            // layer-texture rebind (units 0..3 no longer reference the Out
            // textures) and BEFORE _ensureGuidedReady below allocates the guided
            // float FBOs, so a picasso→denoise handoff never holds both sets.
            // Re-activation reallocs via updatePicassoConfig's existing lazy path.
            if (!this._picassoActive && this._picassoFBOsAllocated) {
                this._freePicassoFBOs();
            }
            // C3: the orphan marker (set by updateUnmixConfig when Linear goes off
            // under an engaged Mode-3 matrix) only means something while engaged;
            // likewise the edge-trigger state of the failure report, so a later
            // engagement reports its own first failure.
            if (!this._picassoActive) {
                this._picassoOrphanMatrices = null;
                this._picassoFailKind = null;
            }

            // ---- Linear pre-blend stage ----
            // Lifts the matrix multiply that used to live inside Pass 1 into a
            // dedicated FBO write. Runs whenever Linear is enabled — the chain
            // discriminator (_chainAllowed) only affects what consumes the
            // output (PICASSO source in Mode 3; HyperBlend Pass 1 in Mode 1).
            // R8: readiness is a production key, not an inference from the
            // texture handle. The pass re-runs on every full-path frame AND on
            // any frame whose key is stale (a skipped or partial write is retried
            // on the next frame instead of waiting for the next composite).
            // _linearOutputReady stays a plain boolean (the frozen
            // _runPicassoKernel reads it) and is true only on a key match.
            this._linearOutputReady = false;
            if (this._unmixEnabled && this._unmixMatrix) {
                var linKey = this._rawFrameSeq + ':' + this._unmixMatrixVersion + ':' + this._numOutputs;
                if (needsComposite || this._linearProducedKey !== linKey) {
                    this._runLinearPass(canvasW, canvasH);
                }
                this._linearOutputReady = (this._linearProducedKey === linKey);
            }

            // ---- PICASSO stage ----
            // Runs between the composite/bind block and Pass 1. The route is
            // decided on EVERY frame (not only on full-path frames):
            //   'std'   Mode 2 (Linear off): GATHER the enabled channels
            //           (ascending internal index) into 1-2 texels, run the frozen
            //           kernel on them, SCATTER output j back to channel en[j]'s
            //           lane of its layer (_runPicassoStandalone). Disabled lanes
            //           are 0. Cache key 'std:<enabled mask>', so a mask change
            //           re-gathers even on a fast-path frame.
            //   'chain' Mode 3 (Linear on, _chainAllowed, Linear output produced
            //           for this frame, layer 0 present for N<=4): the frozen
            //           kernel reads the Linear output texel(s).
            //   null    nothing valid to run: Linear output stale (retried, R5),
            //           layer-0 hole (A9'), Linear/PICASSO dim mismatch, or a
            //           Mode-3 matrix whose Linear stage went off (C3 orphan). Pass
            //           one then shows the Linear output (Linear on, R6) or the raw
            //           layers (Linear off) — never a silent 'std' re-route.
            // Only draw() publishes _picassoGatherKey, after a run that wrote its
            // outputs; every failure leaves the stage unready with the key null.
            if (this._picassoActive && this._picassoMatricesUploaded) {
                var pRoute = null;
                var pWhy = null;
                if (!this._unmixEnabled) {
                    if (this._picassoOrphanMatrices !== null && this._picassoOrphanMatrices === this._picassoMatrices) {
                        pWhy = 'orphan';
                    } else {
                        pRoute = 'std';
                    }
                } else if (!this._chainAllowed()) {
                    pWhy = 'dims';
                } else if (!this._linearOutputReady) {
                    pWhy = 'stale';
                } else if (this._picassoN <= 4 && !activeLayers[0]) {
                    pWhy = 'hole';
                } else {
                    pRoute = 'chain';
                }
                if (pWhy !== 'stale') {
                    this._linearRetryFrames = 0;
                    this._linearRetryWarned = false;
                }
                if (pWhy !== 'hole') {
                    this._picassoChainHoleWarned = false;
                }
                var pKey = (pRoute === 'std') ? ('std:' + this._picassoEnabledMask()) : pRoute;
                if (pRoute === null) {
                    this._picassoOutputReady = false;
                    this._picassoGatherKey = null;
                    if (this._unmixEnabled) {
                        this._bindLinearOutputsForPassOne(activeLayers);
                    } else {
                        this._bindPassOneUnits(activeLayers, false);
                    }
                    if (pWhy === 'stale') {
                        this._scheduleLinearRetry();
                    } else if (pWhy === 'orphan') {
                        // C3 via a direct updateUnmixConfig({active:false}): tell the
                        // host so it can end the engagement (it needs a fresh Apply).
                        this._reportPicassoFailure('orphan');
                    } else if (pWhy === 'hole' && !this._picassoChainHoleWarned) {
                        this._picassoChainHoleWarned = true;
                        $.console.warn('[HyperBlendWebGLDrawer] Mode-3 PICASSO paused: layer 0 is absent this frame; showing the Linear output without PICASSO.');
                    }
                } else if (needsComposite || !this._picassoOutputReady || pKey !== this._picassoGatherKey ||
                           (pRoute === 'chain' && this._picassoChainLinKey !== this._linearProducedKey)) {
                    this._runPicassoStage(activeLayers, pRoute, pKey, canvasW, canvasH);
                } else if (pRoute === 'std') {
                    // Cached Mode-2 frame: Out[l] for every present layer.
                    if (!this._bindPassOneUnits(activeLayers, true)) {
                        this._picassoStageFailed(activeLayers, pRoute, 'alloc');
                    }
                } else if (this._picassoChainOutputsReady(activeLayers)) {
                    // Cached Mode-3 frame: Out[0] (N<=4) or Out2 (N>4).
                    this._rebindPicassoOutputs(activeLayers, true);
                } else {
                    this._picassoStageFailed(activeLayers, pRoute, 'alloc');
                }
            }

            // ---- Mode 1 texture binding swap ----
            // When PICASSO is engaged the PICASSO stage above has already bound
            // units 0..3 (its outputs, or the R6 / raw fallback). For Mode 1
            // (Linear only), swap unit 0
            // (and unit 1 when M > 4) to point at the Linear pre-blend FBO
            // textures. Units beyond the active output count stay bound to the
            // raw layer FBOs from earlier — the HTML guarantees channels at
            // those indices are disabled, so their contents don't reach the
            // tone-mapped sum. Mode 3 (Linear->PICASSO) is excluded by the `!this._picassoActive` test below; the PICASSO path handles it.
            if (this._linearOutputReady && !this._picassoActive) {
                if (this._linearFBOTextures[0]) {
                    gl.activeTexture(gl.TEXTURE0);
                    gl.bindTexture(gl.TEXTURE_2D, this._linearFBOTextures[0]);
                }
                if (this._numOutputs > 4 && this._linearFBOTextures[1]) {
                    gl.activeTexture(gl.TEXTURE1);
                    gl.bindTexture(gl.TEXTURE_2D, this._linearFBOTextures[1]);
                }
            }

            // ---- Determine if post-processing is active ----
            var postActive = this._postProcessConfig.active && this._postProcessProgram;
            // Resolve guided reachability BEFORE the routing predicate (single
            // resolve point) so a guided no-op can NEVER be discovered later inside the
            // orchestrator — if guided can't run, denoiseActive is false and Pass 1
            // routes straight to canvas (no black canvas, Beer's reads a valid _fbo).
            var dFilter = this._denoiseConfig.filter;
            if (this._denoiseConfig.active && dFilter === 'guided') {
                // Lazy program link + float FBO alloc on first activation (CRASH FIX:
                // nothing linked at init).
                this._ensureGuidedReady(canvasW, canvasH);
            }
            // Guided-only predicate: gates on _guidedSupported (graceful no-op if the
            // guided programs failed to link or float FBOs are unavailable).
            var denoiseActive = this._denoiseConfig.active &&
                dFilter === 'guided' &&
                this._filterRegistry.guided &&
                this._guidedSupported === true;

            // ---- PASS 1: HyperBlend shader ----
            // Render Pass 1 to _fbo whenever any later pass needs its output as
            // input (Beer's law OR denoise). Otherwise Pass 1 goes to canvas.
            if (postActive || denoiseActive) {
                // Render to FBO for post-processing
                this._resizeFBO(canvasW, canvasH);
                gl.bindFramebuffer(gl.FRAMEBUFFER, this._fbo);
            }

            gl.clearColor(0, 0, 0, 1);
            gl.clear(gl.COLOR_BUFFER_BIT);
            gl.viewport(0, 0, canvasW, canvasH);

            gl.useProgram(this._program);
            var loc = this._uniformLocations;

            // 3.2: only re-upload channel uniforms when they actually changed
            // (config push, tone-mode switch, or init/context-restore). useProgram,
            // attrib setup and drawArrays below stay unconditional.
            if (this._channelUniformsDirty) {
                // Fill pre-allocated uniform arrays
                var gArr = this._uGain, eArr = this._uEnabled;
                for (var ci = 0; ci < 16; ci++) {
                    var cfg = this._channelConfig[ci];
                    gArr[ci] = cfg.gain;
                    // RGB mode masks alpha slots (3/7/11/15 carry no input data) — but
                    // NOT the layer-0/1 output lanes (ci<8) under Linear unmixing OR PICASSO,
                    // where they hold genuine output abundances (output 3 = layer-0 alpha,
                    // output 7 = layer-1 alpha). Layer-2/3 alpha (ch11/ch15) stay locked —
                    // they are never unmix/PICASSO outputs. Reactive: a post-push
                    // _unmixEnabled / _picassoActive flip re-evaluates this with no channel re-push.
                    var locked = this._lockedChannels.has(ci) && !((this._unmixEnabled || this._picassoActive) && ci < 8);
                    eArr[ci] = (cfg.enabled && !locked) ? 1.0 : 0.0;
                }
                gl.uniform3fv(loc.uChannelColor, this._uColor);
                gl.uniform1fv(loc.uChannelGain, gArr);
                gl.uniform1fv(loc.uChannelEnabled, eArr);
                gl.uniform1f(loc.uToneMode, this._toneMode);
                this._channelUniformsDirty = false;
                if (window.__hyperBenchEnabled) __bench.uniformUploadBlocks++;
            }

            // Linear pre-blend output (when enabled) is now consumed
            // via the unit 0..1 texture bindings prepared earlier in draw().
            // No uUnmixEnabled / uUnmixMatrix uniforms remain on this program.

            // Draw full-screen quad (Pass 1)
            var aPos = this._attribLocations.aPosition;
            var aTex = this._attribLocations.aTexCoord;
            gl.bindBuffer(gl.ARRAY_BUFFER, this._posBuffer);
            gl.enableVertexAttribArray(aPos);
            gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 0, 0);
            gl.bindBuffer(gl.ARRAY_BUFFER, this._texBufferFBO);
            gl.enableVertexAttribArray(aTex);
            gl.vertexAttribPointer(aTex, 2, gl.FLOAT, false, 0, 0);
            gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

            // ---- PASS 2: Runtime denoise (Guided) — Option B ----
            // Runs on the tone-mapped post-blend RGB written to _fbo by Pass 1.
            // Routing (the four combos):
            //   neither active        -> Pass 1 already went to canvas (skip).
            //   denoise only          -> _fbo -> canvas (dOut = null).
            //   denoise + Beer's law  -> _fbo -> _fbo2; Beer's law reads _fbo2.
            //   Beer's law only       -> Beer's law reads _fbo (skip this block).
            if (denoiseActive) {
                var dOut = postActive ? this._fbo2 : null;  // null = render to canvas
                if (dOut === this._fbo2) {
                    this._resizeFBO2(canvasW, canvasH);
                }
                // Multi-pass guided orchestrator. Pass-2 routing contract:
                // q → _fbo2 when Beer's follows, else → canvas.
                this._runGuidedFilter(
                    this._fboTexture, dOut, canvasW, canvasH,
                    { radius: 4, epsilon: this._denoiseConfig.epsilon }
                );
            }

            // ---- PASS 3: Beer's law post-processing ----
            if (postActive) {
                gl.bindFramebuffer(gl.FRAMEBUFFER, null);
                gl.clearColor(0, 0, 0, 1);
                gl.clear(gl.COLOR_BUFFER_BIT);
                gl.viewport(0, 0, canvasW, canvasH);

                gl.useProgram(this._postProcessProgram);

                // Bind input to texture unit 4: when denoise ran into _fbo2, read
                // its output; otherwise read Pass 1's _fbo directly (byte-identical
                // to pre-denoise behavior when denoise is off).
                gl.activeTexture(gl.TEXTURE4);
                gl.bindTexture(gl.TEXTURE_2D, (postActive && denoiseActive) ? this._fbo2Texture : this._fboTexture);

                var pp = this._postProcessUniforms;
                var ppc = this._postProcessConfig;
                // Mirror the shipped Pass-1 3.2 gate — re-upload the
                // 11-uniform block only when the config changed (or the program
                // was (re)created). useProgram, input binding and the quad draw
                // below stay unconditional. Flag set in updatePostProcessConfig
                // and on Beer's program (re)link in _initWebGL (init + restore).
                if (this._beersUniformsDirty) {
                    gl.uniform1f(pp.u_k, ppc.k);
                    // 3.3: hoist the per-pixel exp(-u_k) / 1/(1-k1) out of the shader
                    var k1 = Math.exp(-ppc.k);
                    gl.uniform1f(pp.u_k1, k1);
                    gl.uniform1f(pp.u_k2, 1.0 / (1.0 - k1));
                    gl.uniform3f(pp.u_nucRGB, ppc.nucRGB[0], ppc.nucRGB[1], ppc.nucRGB[2]);
                    gl.uniform3f(pp.u_strRGB, ppc.strRGB[0], ppc.strRGB[1], ppc.strRGB[2]);
                    gl.uniform3f(pp.u_colRGB, ppc.colRGB[0], ppc.colRGB[1], ppc.colRGB[2]);
                    gl.uniform1f(pp.u_unmix, ppc.unmix);
                    gl.uniform1f(pp.u_nucGain, ppc.nucGain);
                    gl.uniform1f(pp.u_strGain, ppc.strGain);
                    gl.uniform1f(pp.u_colGain, ppc.colGain);
                    gl.uniform1f(pp.u_mode, ppc.mode);
                    this._beersUniformsDirty = false;
                }

                // Draw full-screen quad (Pass 2) — use FBO tex coords (no Y-flip)
                var ppPos = this._postProcessAttribs.aPosition;
                var ppTex = this._postProcessAttribs.aTexCoord;
                gl.bindBuffer(gl.ARRAY_BUFFER, this._posBuffer);
                gl.enableVertexAttribArray(ppPos);
                gl.vertexAttribPointer(ppPos, 2, gl.FLOAT, false, 0, 0);
                gl.bindBuffer(gl.ARRAY_BUFFER, this._texBufferFBO);
                gl.enableVertexAttribArray(ppTex);
                gl.vertexAttribPointer(ppTex, 2, gl.FLOAT, false, 0, 0);
                gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
            }

            // ---- stage free-on-inactive (hooks in draw() stage-skip
            // branches ONLY — updatePicassoConfig/updateUnmixConfig/setDenoiseConfig
            // are untouched) ----
            // (Linear and PICASSO are not handled here: _freeLinearFBOs/_freePicassoFBOs
            // delete those stages' buffers outright on disengage.)
            // A stage disengaged since the LAST draw releases its texture storage to
            // 1x1 immediately: an off-window can be a single draw frame, so any
            // N-frame delay would never fire (and true idle never calls draw() at
            // all — a wall-clock timer is out of contract). Re-enable cost is one
            // realloc through the existing lazy _ensure/_resize gates (advisory
            // hitch). Width resets (in the free methods) unblock the resize
            // early-return gates. _fbo stays bound-and-freeable unless Beer's OR
            // denoise is still using it; _fbo2 unless BOTH are (the four-combo
            // routing contract above).
            if (!this._denoiseConfig.active && this._guidedFBOsAllocated && this._guidedFBOWidth > 1) {
                this._freeGuidedStageStorage();
            }
            if (!postActive && !denoiseActive && this._fboWidth > 1) {
                this._freeTexStorage1x1(gl, this._fboTexture, gl.RGBA, gl.UNSIGNED_BYTE);
                this._fboWidth = 1;
                this._fboHeight = 1;
            }
            if (!(postActive && denoiseActive) && this._fbo2Width > 1) {
                this._freeTexStorage1x1(gl, this._fbo2Texture, gl.RGBA, gl.UNSIGNED_BYTE);
                this._fbo2Width = 1;
                this._fbo2Height = 1;
            }
            gl.activeTexture(gl.TEXTURE0);
            gl.bindTexture(gl.TEXTURE_2D, null);

            if (window.__hyperBenchEnabled && __bt0 !== 0) {
                __bench.frameTimes[__bench.frameTimeIdx] = performance.now() - __bt0;
                __bench.frameTimeIdx = (__bench.frameTimeIdx + 1) % 600;
                if (__bench.frameTimeCount < 600) __bench.frameTimeCount++;
            }

        }

        // =====================================================================
        //  PUBLIC API
        //  updateChannelConfig — push new H/gain/enabled values (fast path)
        //  invalidateTextures  — force full re-composite on next draw
        //  getChannelConfig    — read current channel state
        // =====================================================================

        // ---- Public API ----

        /**
         * Update channel configuration and request a re-draw.
         * @param {Array} config - Array of 16 {h, gain, enabled} objects
         */
        updateChannelConfig(config) {
            if (!config || config.length !== 16) {
                $.console.warn('[HyperBlendWebGLDrawer] updateChannelConfig expects an array of 16 channel objects.');
                return;
            }
            // Check if any channel's enabled state changed — if so, a previously
            // skipped layer's FBO may be empty and needs a full re-composite
            var enabledChanged = false;
            // K4 (issue #26): while PICASSO is engaged with a host-bound raw-basis
            // matrix (the host sets _picassoBoundMask), the enabled set is the
            // matrix's channel set and must not change underneath it. A differing
            // enabled set is refused per bit (h and gain are still accepted). With
            // no bound mask (direct API matrix) the D3 first-N fallback applies.
            var boundMask = (this._picassoActive && typeof this._picassoBoundMask === 'number') ? this._picassoBoundMask : null;
            if (boundMask !== null) {
                var inMask = 0;
                for (var bm = 0; bm < 16; bm++) {
                    if (config[bm] && config[bm].enabled) inMask |= (1 << bm);
                }
                if (inMask !== boundMask) {
                    $.console.warn('[HyperBlendWebGLDrawer] updateChannelConfig: enabled channels differ from the set bound to the engaged PICASSO matrix; keeping the bound channels (turn PICASSO off to change them).');
                }
            }
            for (var i = 0; i < 16; i++) {
                var wantEnabled = (boundMask !== null) ? !!((boundMask >> i) & 1) : !!config[i].enabled;
                if (this._channelConfig[i].enabled !== wantEnabled) {
                    enabledChanged = true;
                }
                this._channelConfig[i].h = config[i].h;
                // S/V no longer stored: S is hardcoded 1.0, V was redundant with Gain
                this._channelConfig[i].gain = config[i].gain;
                this._channelConfig[i].enabled = wantEnabled;
                // NB: RGB-mode alpha-slot locking is NOT applied here. Doing so would
                // destructively clear .enabled during the Apply push that runs BEFORE
                // _unmixEnabled is set, permanently killing genuine unmix outputs. The
                // lock is instead applied reactively at the uniform build in draw(),
                // gated on _unmixEnabled (see eArr fill).
            }
            // Channel-config invariant: when Linear unmixing is engaged, channels
            // 4..15 MUST be disabled.
            // The HTML guarantees this via
            // _pushUnmixChannelConfig in the viewer host; the
            // assert below catches any future caller that bypasses that
            // path. Non-throwing (console.assert) so production users see
            // no visible disruption — the only consequence of a violated
            // invariant is wrong colors when Mode 1/3 has > 4 outputs and
            // the upstream stage didn't write to layers 1/2/3.
            if (this._unmixEnabled) {
                for (var ai = 4; ai < 16; ai++) {
                    console.assert(this._channelConfig[ai].enabled === false,
                        '[HyperBlendWebGLDrawer] Linear-mode invariant violated: ch' + ai +
                        '.enabled must be false when _unmixEnabled === true (HTML guarantee).');
                }
            }
            // enabledChanged: no FBO re-composite needed — all layers are always
            // composited regardless of enabled state (layer-skip optimization was
            // removed). The enabled flag is a shader uniform; FBO content is unaffected.
            // Pre-compute RGB colors from HSV (matches shader's old hsvToRgb, no 0.5 offset)
            this._precomputeChannelColors();
            this._channelUniformsDirty = true;  // 3.2: gain/enabled/color changed
            if (this.viewer) {
                this.viewer.forceRedraw();
            }
        }

        /**
         * Invalidate cached textures (call on z-level switch, viewport change, etc.)
         */
        invalidateTextures() {
            this._texturesValid = false;
            // A state change re-arms the bounded Linear retry (R5).
            this._linearRetryFrames = 0;
            this._linearRetryWarned = false;
        }

        /**
         * Get the current channel configuration.
         * @returns {Array} Array of 16 {h, gain, enabled} objects
         */
        getChannelConfig() {
            // Deep copy: updateChannelConfig() mutates the per-channel objects in
            // place, so a shallow .slice() would let a "saved" snapshot silently
            // mutate. Return fresh {h, gain, enabled} objects to break aliasing.
            return this._channelConfig.map(c => ({ h: c.h, gain: c.gain, enabled: c.enabled }));
        }

        /**
         * Mode-2 PICASSO input set: bit i set iff channel i (0-based internal) is
         * enabled. Deliberately NOT filtered by _lockedChannels — the gather and
         * scatter follow exactly the enabled flags the host pushed.
         * @returns {number} 16-bit mask
         */
        _picassoEnabledMask() {
            var m = 0;
            for (var i = 0; i < 16; i++) {
                var c = this._channelConfig[i];
                if (c && c.enabled) m |= (1 << i);
            }
            return m;
        }

        /**
         * Read raw channel intensities at a given CSS pixel position.
         * Reads 1 pixel from each layer FBO (up to 4 layers × RGBA = 16 channels).
         * @param {number} cssX - X coordinate relative to OSD container (CSS pixels)
         * @param {number} cssY - Y coordinate relative to OSD container (CSS pixels)
         * @returns {Uint8Array|null} 16-element array of channel values (0-255), or null if unavailable
         */
        readPixelChannels(cssX, cssY) {
            var gl = this._gl;
            if (!gl || this._contextLost || this._layerFBOs.length === 0) return null;

            // Ensure FBOs contain current data before reading
            if (!this._texturesValid && this.viewer && this.viewer.world) {
                var tiledImages = [];
                for (var wi = 0; wi < this.viewer.world.getItemCount(); wi++) {
                    tiledImages.push(this.viewer.world.getItemAt(wi));
                }
                this.draw(tiledImages);
            }
            if (!this._texturesValid) return null;

            var dpr = OpenSeadragon.pixelDensityRatio;
            var glX = Math.round(cssX * dpr);
            var glY = this.canvas.height - Math.round(cssY * dpr) - 1;

            if (glX < 0 || glX >= this.canvas.width || glY < 0 || glY >= this.canvas.height) return null;

            var result = new Uint8Array(16);
            var buf = new Uint8Array(4);

            for (var i = 0; i < this._layerFBOs.length; i++) {
                gl.bindFramebuffer(gl.FRAMEBUFFER, this._layerFBOs[i]);
                gl.readPixels(glX, glY, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, buf);
                result[i * 4]     = buf[0];
                result[i * 4 + 1] = buf[1];
                result[i * 4 + 2] = buf[2];
                result[i * 4 + 3] = buf[3];
            }

            gl.bindFramebuffer(gl.FRAMEBUFFER, null);
            return result;
        }

        /**
         * Read a rectangular region of raw channel intensities from the layer FBOs.
         * Strict block generalization of readPixelChannels() — a thin readback only.
         *
         * IMPORTANT (orientation): the returned bytes are in GL framebuffer order,
         * i.e. BOTTOM-UP rows (the first row in each plane is the lower-left of the
         * region). This method does NOT flip pixel rows and does NOT de-interleave
         * into 16 planes — that is intentional so there is a SINGLE Y-flip authority
         * downstream (the Python PNG-render step). Do not add a second flip here.
         *
         * @param {number} x - region origin X relative to OSD container (CSS pixels)
         * @param {number} y - region origin Y relative to OSD container (CSS pixels)
         * @param {number} w - region width (CSS pixels)
         * @param {number} h - region height (CSS pixels)
         * @returns {{width:number, height:number, planes:Uint8Array[]}|null}
         *          planes is a 4-element array (one per layer FBO), each a
         *          Uint8Array(width*height*4) of RGBA bytes, or null if unavailable.
         */
        readChannelRegion(x, y, w, h) {
            var gl = this._gl;
            if (!gl || this._contextLost || this._layerFBOs.length === 0) return null;

            // Ensure FBOs contain current data before reading (identical settle guard)
            if (!this._texturesValid && this.viewer && this.viewer.world) {
                var tiledImages = [];
                for (var wi = 0; wi < this.viewer.world.getItemCount(); wi++) {
                    tiledImages.push(this.viewer.world.getItemAt(wi));
                }
                this.draw(tiledImages);
            }
            if (!this._texturesValid) return null;

            // DPR + integer rect ONCE for the whole block (not per pixel)
            var dpr = OpenSeadragon.pixelDensityRatio;
            var gx = Math.round(x * dpr);
            var gy = Math.round(y * dpr);
            var gw = Math.round(w * dpr);
            var gh = Math.round(h * dpr);

            // CLAMP to canvas bounds BEFORE readPixels. An off-canvas rect makes
            // gl.readPixels emit INVALID_VALUE and silently zero-fill, which would
            // feed all-zeros to the optimizer and converge on garbage.
            var cw = this.canvas.width;
            var ch = this.canvas.height;
            if (gx < 0) { gw += gx; gx = 0; }
            if (gy < 0) { gh += gy; gy = 0; }
            if (gx > cw) gx = cw;
            if (gy > ch) gy = ch;
            if (gw > cw - gx) gw = cw - gx;
            if (gh > ch - gy) gh = ch - gy;
            if (gw <= 0 || gh <= 0) return null;

            // Y-flip the BLOCK ORIGIN once (block lower-left in GL space). No -1:
            // readPixels reads upward gh rows from glY.
            var glY = ch - gy - gh;

            var planes = [];
            for (var i = 0; i < this._layerFBOs.length; i++) {
                var buf = new Uint8Array(gw * gh * 4);
                gl.bindFramebuffer(gl.FRAMEBUFFER, this._layerFBOs[i]);
                gl.readPixels(gx, glY, gw, gh, gl.RGBA, gl.UNSIGNED_BYTE, buf);
                planes.push(buf);
            }

            gl.bindFramebuffer(gl.FRAMEBUFFER, null);
            return { width: gw, height: gh, planes: planes };
        }

        /**
         * Set tone mapping mode.
         * @param {string} mode - 'knee' (default) or 'reinhard'
         */
        setToneMappingMode(mode) {
            this._toneMode = (mode === 'reinhard') ? 1 : 0;
            this._channelUniformsDirty = true;  // 3.2: uToneMode is in the gated block
            if (this.viewer) {
                this.viewer.forceRedraw();
            }
        }

        /**
         * Map the 0..100 guided-filter STRENGTH slider to ε (regularization).
         * Larger ε ⇒ more smoothing. ε is defined on the 0..1 RGB domain.
         *
         * Curve (documented): a smooth EXPONENTIAL interpolation from a gentle
         * floor to a strong ceiling so the slider top is clearly strong:
         *   s=0   → ε ≈ 1e-4  (gentle; preserves nearly all texture)
         *   s=100 → ε ≈ 4e-2  (strong; flattens flat regions hard)
         *   ε(s) = 1e-4 * (4e-2 / 1e-4) ^ (s/100)   [geometric / log-uniform]
         * Geometric interpolation gives perceptually-even steps across the ~400×
         * dynamic range (a linear ramp would crowd all useful change near s=0).
         * @param {Number} strength 0..100 (clamped)
         * @returns {Number} ε on the 0..1 RGB domain
         */
        _strengthToEpsilon(strength) {
            var s = strength;
            if (typeof s !== 'number' || isNaN(s)) { s = 50; }
            if (s < 0) { s = 0; }
            if (s > 100) { s = 100; }
            var EPS_MIN = 1e-4, EPS_MAX = 4e-2;
            return EPS_MIN * Math.pow(EPS_MAX / EPS_MIN, s / 100);
        }

        /**
         * Set runtime denoise config.
         * @param {Object} cfg - { active:bool, filter:string, threshold:Number, strength:Number }
         *   threshold is ALWAYS in display 0–255 units; stored normalized 0..1.
         *   strength is the 0..100 guided slider value; mapped to ε via
         *   _strengthToEpsilon and stored as _denoiseConfig.epsilon (uEpsilon).
         * Uniform-only fast path — does NOT invalidate textures. Each slider
         * 'input' re-applies ε + forceRedraw (acceptable — uniform-only).
         */
        setDenoiseConfig(cfg) {
            cfg = cfg || {};
            if (typeof cfg.active === 'boolean') {
                this._denoiseConfig.active = cfg.active;
            }
            if (typeof cfg.filter === 'string') {
                // 'guided' is the only valid denoise filter (median3/median5 removed).
                this._denoiseConfig.filter = 'guided';
            }
            if (typeof cfg.threshold === 'number') {
                // threshold is ALWAYS display 0–255; clamp then normalize to 0..1.
                var t = cfg.threshold;
                if (t < 0) { t = 0; }
                if (t > 255) { t = 255; }
                this._denoiseConfig.threshold = t / 255;
            }
            if (typeof cfg.strength === 'number') {
                var st = cfg.strength;
                if (st < 0) { st = 0; }
                if (st > 100) { st = 100; }
                this._denoiseConfig.strength = st;
                this._denoiseConfig.epsilon = this._strengthToEpsilon(st);
            }
            // Uniform-only fast path — leaves _texturesValid untouched so no FBO
            // re-composite is forced (mirrors setToneMappingMode).
            if (this.viewer) {
                this.viewer.forceRedraw();
            }
        }

        /**
         * Capture the current WebGL canvas content via readPixels.
         * Works without preserveDrawingBuffer — forces a synchronous
         * draw + readPixels within the same GPU frame.
         * Returns a 2D canvas with the captured image.
         */
        captureCanvas() {
            var gl = this._gl;
            if (!gl) return null;
            var w = this.canvas.width;
            var h = this.canvas.height;
            // Force a synchronous draw so the framebuffer has current content
            if (this.viewer && this.viewer.world) {
                var tiledImages = [];
                for (var i = 0; i < this.viewer.world.getItemCount(); i++) {
                    tiledImages.push(this.viewer.world.getItemAt(i));
                }
                this.draw(tiledImages);
            }
            // Read pixels from the default framebuffer (immediately after draw,
            // before the browser can clear it)
            gl.bindFramebuffer(gl.FRAMEBUFFER, null);
            var pixels = new Uint8Array(w * h * 4);
            gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
            // Create a 2D canvas and flip vertically (WebGL is bottom-up)
            var out = document.createElement('canvas');
            out.width = w;
            out.height = h;
            var ctx = out.getContext('2d');
            var imgData = ctx.createImageData(w, h);
            for (var row = 0; row < h; row++) {
                var srcOff = (h - 1 - row) * w * 4;
                var dstOff = row * w * 4;
                imgData.data.set(pixels.subarray(srcOff, srcOff + w * 4), dstOff);
            }
            ctx.putImageData(imgData, 0, 0);
            return out;
        }

        /**
         * Pre-compute RGB colors from channel H into _uColor Float32Array(48).
         * S is hardcoded to 1.0 (full saturation). V was redundant with Gain and is removed.
         * Matches hsvToRgb(h, 1.0, 1.0) — NO 0.5 hue offset.
         * The 0.5 offset in _hsvToRgb (HTML) is for Beer's Law only.
         */
        // ---- Internal: hash a cacheKey string (djb2) ----
        _hashCacheKey(key) {
            if (typeof key !== 'string') return 0;
            var h = 0;
            for (var i = 0; i < key.length; i++) {
                h = ((h << 5) - h + key.charCodeAt(i)) | 0;
            }
            return h;
        }

        _precomputeChannelColors() {
            for (var i = 0; i < 16; i++) {
                var cfg = this._channelConfig[i];
                var h = cfg.h;
                var fi = Math.floor(h * 6.0);
                var f = h * 6.0 - fi;
                var r, g, b;
                var m = ((fi % 6) + 6) % 6;
                switch (m) {
                    case 0: r = 1.0; g = f;       b = 0.0; break;
                    case 1: r = 1.0 - f; g = 1.0; b = 0.0; break;
                    case 2: r = 0.0; g = 1.0;     b = f;   break;
                    case 3: r = 0.0; g = 1.0 - f; b = 1.0; break;
                    case 4: r = f;   g = 0.0;     b = 1.0; break;
                    default:r = 1.0; g = 0.0;     b = 1.0 - f; break;
                }
                this._uColor[i * 3]     = r;
                this._uColor[i * 3 + 1] = g;
                this._uColor[i * 3 + 2] = b;
            }
        }

        /**
         * Update post-process (Beer's law) configuration and request a re-draw.
         * @param {Object} config - { active, mode, k, unmix, nucGain, strGain, colGain, nucRGB, strRGB, colRGB }
         */
        updatePostProcessConfig(config) {
            if (!config) return;
            var pp = this._postProcessConfig;
            if (typeof config.active !== 'undefined') pp.active = !!config.active;
            if (typeof config.mode !== 'undefined') pp.mode = config.mode;
            if (typeof config.k !== 'undefined') pp.k = config.k;
            if (typeof config.unmix !== 'undefined') pp.unmix = config.unmix;
            if (typeof config.nucGain !== 'undefined') pp.nucGain = config.nucGain;
            if (typeof config.strGain !== 'undefined') pp.strGain = config.strGain;
            if (typeof config.colGain !== 'undefined') pp.colGain = config.colGain;
            if (config.nucRGB) pp.nucRGB = config.nucRGB.slice();
            if (config.strRGB) pp.strRGB = config.strRGB.slice();
            if (config.colRGB) pp.colRGB = config.colRGB.slice();
            // Config merged — Pass-3 uniforms must be re-uploaded on
            // the next draw. Mirrors the updateChannelConfig dirty set (:1834).
            this._beersUniformsDirty = true;
            if (this.viewer) {
                this.viewer.forceRedraw();
            }
        }

        /**
         * Update linear unmixing configuration.
         * @param {Object} config - { active: bool, matrix: Float32Array(128), numOutputs: int }
         *
         * Flag-clear ordering on `active:false`:
         * flip _unmixEnabled FIRST so a racing draw observes the chain
         * gate going false BEFORE _texturesValid invalidates and BEFORE the
         * pre-blend FBO is dereferenced. Matrix is held intact across a
         * disable so a later re-enable can skip the upload until the user
         * actually loads a new pseudoinverse.
         */
        updateUnmixConfig(config) {
            if (!config) return;
            // Forbidden-direction guard: PICASSO → Linear is the
            // illegal cross-feed (PICASSO output must never feed Linear).
            // Engaging Linear while PICASSO is already active would invert the
            // chain direction. The HTML block-on-conflict guard makes this
            // path unreachable in normal use, but the drawer-side throw is
            // defense-in-depth against any future HTML regression that
            // desyncs from drawer state. Symmetric with the Mode 3 throw in
            // updatePicassoConfig above.
            if (config.active === true && this._picassoActive) {
                throw new Error('Cannot engage Linear unmixing while PICASSO is active (forbidden direction). Clear PICASSO first.');
            }
            if (typeof config.active !== 'undefined') {
                var wasEnabled = this._unmixEnabled;
                var wantEnabled = !!config.active;
                if (wantEnabled && !wasEnabled) {
                    // Lazy-alloc Linear pre-blend resources on first activation
                    // (mirrors PICASSO's lazy pattern in updatePicassoConfig).
                    // Sized to the current canvas; _runLinearPass calls
                    // _ensureLinearResources again to handle subsequent resize.
                    this._ensureLinearResources(this.canvas.width, this.canvas.height);
                    // A Linear program that failed to compile or link can never
                    // run: refuse the engage instead of drawing the raw channels
                    // under the output hues. (An FBO that cannot be sized yet,
                    // e.g. a 0x0 canvas, is retried by _runLinearPass.) The host
                    // sees _unmixEnabled stay false and reverts its engaged UI.
                    if (this._gl && !this._contextLost && !this._linearProgram) {
                        $.console.error('[HyperBlendWebGLDrawer] Linear unmixing unavailable: the Linear shader program failed to build; engage refused.');
                        wantEnabled = false;
                    }
                }
                if (wantEnabled !== wasEnabled) {
                    if (wantEnabled) {
                        // Enable path — set the flag, then invalidate so the
                        // next draw runs the pre-blend pass and rebinds units.
                        this._unmixEnabled = true;
                        this._texturesValid = false;
                    } else {
                        // Disable path — ordering chosen to
                        // avoid a torn read where downstream callers see
                        // chainAllowed=true with stale Linear textures.
                        // ORDER (load-bearing):
                        //   1. flip _unmixEnabled = false   (chain gate closes)
                        //   2. mark Linear output unready    (cached FBO no longer valid)
                        //   3. invalidate composite cache    (next draw rebinds raw layer FBOs)
                        // _unmixMatrix and _numOutputs are intentionally LEFT
                        // INTACT (matching earlier behavior) so a follow-up
                        // updateUnmixConfig({active:true}) without a matrix
                        // re-engages Linear with the previous pseudoinverse —
                        // the HTML demote-then-re-Apply flow in the viewer depends
                        // on this. _chainAllowed() therefore relies on
                        // _unmixEnabled (not _unmixMatrix or _numOutputs) as
                        // the definitive on/off signal.
                        this._unmixEnabled = false;
                        this._linearOutputReady = false;
                        this._linearProducedKey = null;
                        this._texturesValid = false;
                        // C3: Linear can only be on together with PICASSO if PICASSO
                        // was engaged AFTER Linear (the enable branch above throws
                        // otherwise), i.e. its matrix is over Linear outputs. Mark
                        // that upload as orphaned: draw() routes it to null (no
                        // silent 'std' re-route onto raw channels) until a fresh
                        // updatePicassoConfig upload replaces the matrices array.
                        if (this._picassoActive) {
                            this._picassoOrphanMatrices = this._picassoMatrices;
                            this._picassoOutputReady = false;
                            this._picassoGatherKey = null;
                        }
                        // O4: free the stage's 2 canvas RGBA8 targets instead of
                        // leaving them resident after a toggle-off. Re-enable
                        // reallocs via the existing lazy path (enable branch calls
                        // _ensureLinearResources → _resizeLinearFBOs), before any
                        // bind or read. Nothing between here and then consumes
                        // them: every consumer gates on _unmixEnabled/_linearOutputReady.
                        this._freeLinearFBOs();
                    }
                }
            }
            if (config.matrix) {
                this._unmixMatrix.set(config.matrix);
                this._unmixMatrixDirty = true;
                this._unmixMatrixVersion++;   // R8: any produced Linear output is now stale
                // Matrix changed mid-session: invalidate the cached pre-blend
                // FBO content so the next draw recomputes via _runLinearPass.
                this._texturesValid = false;
                this._linearOutputReady = false;
            }
            if (typeof config.numOutputs !== 'undefined') {
                this._numOutputs = config.numOutputs;
                this._unmixMatrixVersion++;   // R8: a numOutputs-only update invalidates the chain
                // numOutputs is the one config path that does NOT set
                // _texturesValid=false but can flip _chainAllowed() (which compares
                // _numOutputs === _picassoN). Clear the cache so the next eligible
                // draw re-runs the kernel under the new chain semantics.
                this._picassoOutputReady = false;
            }
            // The draw() locked-channel mask depends on _unmixEnabled; force a uniform
            // rebuild so an unmix on/off toggle re-evaluates it even when no channel
            // config push follows (e.g. Clear restoring raw blending).
            this._channelUniformsDirty = true;
            // A state change re-arms the bounded Linear retry (R5).
            this._linearRetryFrames = 0;
            this._linearRetryWarned = false;
            if (this.viewer) {
                this.viewer.forceRedraw();
            }
        }

        // =====================================================================
        //  PICASSO PUBLIC API
        //  updatePicassoConfig — enable/disable + upload K square N×N matrices.
        //  getPicassoConfig    — read current PICASSO state (test introspection).
        //  readPicassoLayerFull — full-FBO RGBA readback (used by headless test).
        //  runPicassoSelfChecks — eight runtime invariants.
        // =====================================================================

        /**
         * Update PICASSO configuration and request a re-draw.
         * Mirrors updateUnmixConfig's shape: active flag + matrices upload.
         *
         * @param {Object} config
         * @param {boolean} [config.active]
         * @param {Array<Float32Array>} [config.matrices] - K matrices, native N×N (N²
         *        floats), row-major. N<4 is padded to a 4×4 GL uniform internally.
         * @param {number} [config.N] - matrix side, 2..4 (default 4 when absent)
         * @param {number} [config.K] - optional iteration count; must equal matrices.length
         */
        updatePicassoConfig(config) {
            if (!config) return;

            // Validate matrices first so a bad upload never partially mutates state.
            if (config.matrices) {
                var ms = config.matrices;
                if (!Array.isArray(ms)) {
                    throw new Error('PICASSO updatePicassoConfig: matrices must be an Array');
                }
                if (ms.length < 1 || ms.length > 10) {
                    throw new Error('PICASSO K must be in 1..10; got ' + ms.length);
                }
                if (typeof config.K !== 'undefined' && config.K !== ms.length) {
                    throw new Error('PICASSO K=' + config.K + ' declared but ' + ms.length + ' matrices provided');
                }
                // Dynamic N (≤4): matrices are native N×N (N²-element). N comes from
                // config.N (2..4); when absent it defaults to 4 for back-compat with
                // legacy 16-float uploads (e.g. the N=4/K=5 integration harness).
                // The GPU kernel is RGBA-packed (mat4 uP × vec4 x), so N<4 cannot be
                // expressed natively — it is padded block-diagonally into a 4×4 with
                // identity on the unused lanes (see _picassoPadTransposeAndScale). The
                // used N×N block is exact; unused lanes pass through and are never read.
                // N>8 needs >2 RGBA texels — not supported. 5≤N≤8 uses the
                // mirror-Linear 2-texel path (four mat4 blocks); 2≤N≤4 keeps the
                // shipped single-4×4 pad path bit-identical.
                var derivedN = (typeof config.N === 'number') ? config.N : 4;
                if (!Number.isInteger(derivedN) || derivedN < 2 || derivedN > 8) {
                    throw new Error('PICASSO N must be an integer in 2..8 (2-texel kernel supports up to 8 channels); got ' + derivedN);
                }
                // RGB tiles ARE supported for N>4. PICASSO output channels live in
                // ch0..7, which the reactive alpha-slot lock (uChannelEnabled fill,
                // ~L1414) UNLOCKS when PICASSO/unmix output occupies them — the v3.1
                // RGB-tile rule (raw-INPUT alpha lock != unmix-OUTPUT channel). Mode 3
                // feeds clean Linear outputs; Mode 2 standalone reads raw texels exactly
                // as the N<=4 path already does. No RGB reject (mirrors N<=4).
                var elemN = derivedN * derivedN;
                for (var mi = 0; mi < ms.length; mi++) {
                    var m = ms[mi];
                    if (!(m instanceof Float32Array) || m.length !== elemN) {
                        throw new Error('PICASSO block #' + mi + ' has invalid shape; expected ' + elemN + '-element Float32Array (' + derivedN + 'x' + derivedN + ' row-major)');
                    }
                    for (var mj = 0; mj < elemN; mj++) {
                        if (!isFinite(m[mj])) {
                            throw new Error('PICASSO matrix contains NaN or Inf at block ' + mi + ', index ' + mj);
                        }
                    }
                }

                // Stash matrices as native N×N (so the CPU reference kernel and
                // self-check 7 stay correct), and pre-compute the padded/transposed/
                // scaled 4×4 GL uniforms. Trick: bake the [0..1]→[0..255]
                // scale into iter-0's matrix so the first FS pass converts the
                // uint8-sampled source in one step.
                this._picassoMatrices = [];
                this._picassoTransposed = [];     // N≤4: Array of Float32Array(16)
                this._picassoTransposed8 = [];    // N>4 : Array of {AA,AB,BA,BB}
                for (var ki = 0; ki < ms.length; ki++) {
                    var copy = new Float32Array(elemN);
                    copy.set(ms[ki]);
                    this._picassoMatrices.push(copy);
                    var scale = (ki === 0) ? 255.0 : 1.0;
                    if (derivedN <= 4) {
                        this._picassoTransposed.push(this._picassoPadTransposeAndScale(ms[ki], derivedN, scale));
                    } else {
                        this._picassoTransposed8.push(this._picassoPadTransposeAndScale8(ms[ki], derivedN, scale));
                    }
                }
                this._picassoK = ms.length;
                this._picassoN = derivedN;
                this._picassoMatricesUploaded = true;
                // Stale output: matrices changed, recompose downstream.
                if (this._picassoActive) {
                    this._texturesValid = false;
                    this._picassoOutputReady = false;  // cached Out is stale
                }
            }

            if (typeof config.active !== 'undefined') {
                var wasActive = this._picassoActive;
                var want = !!config.active;
                if (want && this._picassoSupported === false) {
                    $.console.warn('[HyperBlendWebGLDrawer] PICASSO unavailable (missing OES_texture_float / WEBGL_color_buffer_float)');
                    return;
                }
                // Mode 3 chain (Linear → PICASSO) is now legal IFF the dimension
                // contract holds: Linear output count must equal PICASSO N. The
                // forbidden direction (PICASSO → Linear) is blocked symmetrically
                // in updateUnmixConfig and at self-check 6. The equality is by
                // design, not coincidence. Uses this._picassoN
                // (not the literal 4) so the message stays accurate if a later
                // version generalises N. The N=4 hard-gate stays intact above where
                // derivedN is rejected on upload. Placed AFTER matrices upload
                // (which sets _picassoN from derivedN) so first-time Mode 3
                // engages cleanly when matrices + active arrive in one call.
                if (want && this._unmixEnabled) {
                    if (this._numOutputs !== this._picassoN) {
                        throw new Error('Mode 3 chain dimension mismatch: Linear outputs ' + this._numOutputs + ' but PICASSO N=' + this._picassoN);
                    }
                    // Dims match — proceed to engage. The chain will route
                    // Linear output to PICASSO input via _runPicassoKernel's
                    // source-tex switch on the next draw.
                }
                if (want && !wasActive) {
                    // Lazy alloc on first activation. Programs link once;
                    // FBOs sized to current canvas (will resize each frame as needed).
                    if (!this._picassoProgram) {
                        this._initPicassoPrograms();
                    }
                    if (!this._picassoFBOsAllocated) {
                        this._createPicassoFBOs(this.canvas.width, this.canvas.height);
                    }
                }
                this._picassoActive = want;
                if (wasActive !== this._picassoActive) {
                    // Toggle forces a re-composite so layer textures rebind correctly:
                    // when entering PICASSO the units 0..3 must hold output textures;
                    // when leaving they must hold the raw layer FBO textures.
                    this._texturesValid = false;
                    this._picassoOutputReady = false;  // re-run kernel on re-engage
                    // The draw() locked-channel mask depends on _picassoActive (RGB mode:
                    // ch0..7 are PICASSO outputs, unlocked at ~L1414). Force a uniform
                    // rebuild so an engage/disengage re-evaluates it even when no channel
                    // config push follows (#picassoApply pushes none) — symmetric with
                    // updateUnmixConfig's _unmixEnabled-toggle rebuild.
                    this._channelUniformsDirty = true;
                }
            }

            if (this.viewer) {
                this.viewer.forceRedraw();
            }
        }

        /**
         * Test-only: get current PICASSO config snapshot.
         * @returns {{active, K, N, matrices, supported, chainAllowed, mode}}
         *
         * Mode 3 additions:
         *   - chainAllowed: result of _chainAllowed() — Mode 3 readiness gate.
         *   - mode: 'mode-0' | 'mode-1' | 'mode-2' | 'mode-3' — convenience
         *           label for the headless tests.
         * The mutex throw is lifted, so 'mode-3' now actually engages on
         * draw() when chainAllowed is true.
         */
        getPicassoConfig() {
            var matricesCopy = null;
            if (this._picassoMatrices) {
                matricesCopy = [];
                for (var i = 0; i < this._picassoMatrices.length; i++) {
                    var c = new Float32Array(this._picassoMatrices[i].length);
                    c.set(this._picassoMatrices[i]);
                    matricesCopy.push(c);
                }
            }
            var chainAllowed = this._chainAllowed();
            var mode;
            if (chainAllowed) {
                mode = 'mode-3';
            } else if (this._unmixEnabled && !this._picassoActive) {
                mode = 'mode-1';
            } else if (this._picassoActive && !this._unmixEnabled) {
                mode = 'mode-2';
            } else {
                mode = 'mode-0';
            }
            return {
                active: this._picassoActive,
                K: this._picassoK,
                N: this._picassoN,
                matrices: matricesCopy,
                supported: this._picassoSupported === true,
                chainAllowed: chainAllowed,
                mode: mode
            };
        }

        /**
         * Full-FBO readback for one PICASSO layer (headless test fast-path).
         * Per-pixel readPixels at 2048² would take >10 minutes — this path is the
         * only way the integration test can dump the recovered image at scale.
         *
         * Which _picassoFBO_Out[layerIdx] is current depends on the route:
         *   - Mode 2 (standalone): Out[l] is valid for every present layer l —
         *     the gather/kernel/scatter writes the outputs back to the enabled
         *     channels' lanes (non-enabled lanes are 0).
         *   - Mode 3 (chained), N<=4: only Out[0] is valid (layers 1..3 are
         *     skipped by the kernel; their Out textures are stale).
         *   - Mode 3 (chained), N>4: Out[*] are stale; the result lives in
         *     _picassoOut2 (not readable through this method).
         * @param {number} layerIdx 0..imagesPerZ-1
         * @returns {Uint8Array|null} length = W*H*4, RGBA flipped to top-down row
         *          order (gl.readPixels is bottom-up; the body flips it)
         */
        readPicassoLayerFull(layerIdx) {
            var gl = this._gl;
            if (!gl || this._contextLost) return null;
            if (!this._picassoActive || !this._picassoFBOsAllocated) return null;
            if (layerIdx < 0 || layerIdx >= this._picassoFBO_Out.length) return null;
            if (!this._picassoFBO_Out[layerIdx]) return null;

            var w = this._picassoFBOWidth;
            var h = this._picassoFBOHeight;
            var raw = new Uint8Array(w * h * 4);
            gl.bindFramebuffer(gl.FRAMEBUFFER, this._picassoFBO_Out[layerIdx]);
            gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, raw);
            gl.bindFramebuffer(gl.FRAMEBUFFER, null);
            // gl.readPixels returns bottom-up; flip to top-down so callers get
            // a standard top-down image orientation.
            var out = new Uint8Array(w * h * 4);
            var rowBytes = w * 4;
            for (var y = 0; y < h; y++) {
                out.set(raw.subarray((h - 1 - y) * rowBytes, (h - y) * rowBytes), y * rowBytes);
            }
            return out;
        }

        /**
         * Eight runtime self-checks.
         * Caller is expected to have already drawn at least one PICASSO frame.
         * @returns {{passed: boolean, checks: Array<{name, result, detail}>}}
         */
        runPicassoSelfChecks() {
            var checks = [];
            var gl = this._gl;

            // [1] Parser shape gate: K in 1..10 AND N in 2..8 (N<=4 one RGBA texel, 5..8 two).
            (function (self) {
                var ok = self._picassoN >= 2 && self._picassoN <= 8 && self._picassoK >= 1 && self._picassoK <= 10;
                checks.push({
                    name: 'parser shape gate (2≤N≤8, 1≤K≤10)',
                    result: ok,
                    detail: 'N=' + self._picassoN + ' K=' + self._picassoK
                });
            })(this);

            // [2] WebGL extension presence — float texture + render-target.
            (function (self) {
                var ok, detail;
                if (self._picassoIsWebGL2) {
                    var cbf2 = gl ? !!gl.getExtension('EXT_color_buffer_float') : false;
                    ok = self._picassoSupported === true && cbf2;
                    detail = '_picassoSupported=' + self._picassoSupported + ' (WebGL2) EXT_color_buffer_float=' + cbf2;
                } else {
                    var fT = gl ? !!gl.getExtension('OES_texture_float') : false;
                    var fR = gl ? !!gl.getExtension('WEBGL_color_buffer_float') : false;
                    ok = self._picassoSupported === true && fT && fR;
                    detail = '_picassoSupported=' + self._picassoSupported + ' OES_texture_float=' + fT + ' WEBGL_color_buffer_float=' + fR;
                }
                checks.push({
                    name: 'WebGL float-FBO extensions',
                    result: ok,
                    detail: detail
                });
            })(this);

            // [3] FBO completeness across all 6 (2 shared float A/B + 4 per-layer Out).
            (function (self) {
                var details = [];
                var ok = true;
                if (!gl || !self._picassoFBOsAllocated) {
                    ok = false;
                    details.push('FBOs not allocated');
                } else if (self._picassoN > 4) {
                    // ---- N>4: wide path uses _picassoOut2 (2 uint8) + (K>1)
                    //      _picassoFloat2.A/B (4 float). Float pair is OPTIONAL —
                    //      null on a float-incapable context is NOT a failure (K=1
                    //      headline path never reads it); only assert it when present. ----
                    function checkOneW(label, fbo) {
                        if (!fbo) { ok = false; details.push(label + '=null'); return; }
                        gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
                        var status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
                        if (status !== gl.FRAMEBUFFER_COMPLETE) { ok = false; details.push(label + '=0x' + status.toString(16)); }
                    }
                    if (!self._picassoOut2 || self._picassoOut2.length < 2) {
                        ok = false; details.push('_picassoOut2 not allocated');
                    } else {
                        checkOneW('Out2[0]', self._picassoOut2[0] && self._picassoOut2[0].fbo);
                        checkOneW('Out2[1]', self._picassoOut2[1] && self._picassoOut2[1].fbo);
                    }
                    if (self._picassoFloat2) {   // present only if float alloc succeeded
                        for (var fi = 0; fi < 2; fi++) {
                            checkOneW('Float2.A[' + fi + ']', self._picassoFloat2.A[fi] && self._picassoFloat2.A[fi].fbo);
                            checkOneW('Float2.B[' + fi + ']', self._picassoFloat2.B[fi] && self._picassoFloat2.B[fi].fbo);
                        }
                    } else {
                        details.push('Float2=null (K=1 OK; K>1 N>4 unavailable)');
                    }
                    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
                } else {
                    // ---- N≤4 path (UNCHANGED, verbatim) ----
                    // A/B are shared single scalars — check individually.
                    function checkOne(label, fbo) {
                        if (!fbo) {
                            ok = false;
                            details.push(label + '=null');
                            return;
                        }
                        gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
                        var status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
                        if (status !== gl.FRAMEBUFFER_COMPLETE) {
                            ok = false;
                            details.push(label + '=0x' + status.toString(16));
                        }
                    }
                    checkOne('A', self._picassoFBO_A);
                    checkOne('B', self._picassoFBO_B);
                    for (var i = 0; i < self._picassoFBO_Out.length; i++) {
                        gl.bindFramebuffer(gl.FRAMEBUFFER, self._picassoFBO_Out[i]);
                        var status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
                        if (status !== gl.FRAMEBUFFER_COMPLETE) {
                            ok = false;
                            details.push('Out' + i + '=0x' + status.toString(16));
                        }
                    }
                    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
                }
                checks.push({
                    name: self._picassoN > 4 ? 'FBO completeness (wide: 2 Out + ≤4 float)' : 'FBO completeness (6 FBOs)',
                    result: ok,
                    detail: ok ? 'all COMPLETE' : details.join(', ')
                });
            })(this);

            // [4] Matrix uniform upload verified — uses iter index min(2, K-1).
            (function (self) {
                var ok = false;
                var detail = 'skipped';
                if (self._picassoN > 4) {
                    if (gl && self._picassoBlockFused && self._picassoTransposed8 && self._picassoTransposed8.length > 0) {
                        var bk = self._picassoTransposed8[self._picassoTransposed8.length - 1];   // final block set
                        gl.useProgram(self._picassoBlockFused.program);
                        gl.uniformMatrix4fv(self._picassoBlockFused.uniforms.uPaa, false, bk.AA);
                        var gotW = gl.getUniform(self._picassoBlockFused.program, self._picassoBlockFused.uniforms.uPaa);
                        var maxDeltaW = 0;
                        for (var iw = 0; iw < 16; iw++) {
                            var dw = Math.abs(gotW[iw] - bk.AA[iw]);
                            if (dw > maxDeltaW) maxDeltaW = dw;
                        }
                        ok = maxDeltaW < 1e-6;
                        detail = 'wide probe uPaa(final) max|Δ|=' + maxDeltaW.toExponential(2);
                    } else {
                        detail = 'wide: block program or _picassoTransposed8 missing';
                    }
                } else if (gl && self._picassoProgram && self._picassoTransposed && self._picassoTransposed.length > 0) {
                    // ---- N≤4 path (UNCHANGED, verbatim) ----
                    var probeK = Math.min(2, self._picassoTransposed.length - 1);
                    gl.useProgram(self._picassoProgram);
                    gl.uniformMatrix4fv(self._picassoUniforms.uP, false, self._picassoTransposed[probeK]);
                    var got = gl.getUniform(self._picassoProgram, self._picassoUniforms.uP);
                    var maxDelta = 0;
                    for (var i = 0; i < 16; i++) {
                        var d = Math.abs(got[i] - self._picassoTransposed[probeK][i]);
                        if (d > maxDelta) maxDelta = d;
                    }
                    ok = maxDelta < 1e-6;
                    detail = 'probe k=' + probeK + ' max|Δ|=' + maxDelta.toExponential(2);
                }
                checks.push({
                    name: 'matrix uniform upload verified',
                    result: ok,
                    detail: detail
                });
            })(this);

            // [5] Ping-pong direction correctness — simulated traversal mirroring
            // the FUSED _runPicassoKernel sequence: iter-0 samples the raw
            // source into FBO A; mid iters (1..K-2) ping-pong A<->B; the final iter
            // (K-1) is the fused kernel+cast pass writing into _picassoFBO_Out[li].
            // dst must never equal src on any iter, and the final dst must be the
            // per-layer Out FBO (not A/B). For K=1 the sole pass is the fused final
            // pass: src=initialSrcTex, dst=Out (no A/B touched).
            (function (self) {
                if (self._picassoN > 4) {
                    var okW = true;
                    var detailW;
                    if (self._picassoK <= 1) {
                        // K=1: two fused draws straight to _picassoOut2[0]/[1]; no ping-pong.
                        okW = !!(self._picassoOut2 && self._picassoOut2[0] && self._picassoOut2[1] &&
                                self._picassoOut2[0].tex !== self._picassoOut2[1].tex);
                        detailW = 'wide K=1: 2 fused draws → Out2[0]/[1] distinct=' + okW;
                    } else if (!self._picassoFloat2) {
                        // K>1 needs the 4 float FBOs; absent ⇒ the wide kernel early-returns
                        // (Part E.5 guard) rather than crashing. Report as a (non-fatal) pass
                        // with a marker — the kernel will refuse to run, not produce garbage.
                        okW = true;
                        detailW = 'wide K>1 but _picassoFloat2=null (kernel will early-return; no run)';
                    } else {
                        // K>1: the 4 float FBOs (A[0],A[1],B[0],B[1]) must be 4 distinct stores.
                        var t = [self._picassoFloat2.A[0], self._picassoFloat2.A[1],
                                 self._picassoFloat2.B[0], self._picassoFloat2.B[1]];
                        for (var a = 0; a < 4 && okW; a++) {
                            if (!t[a] || !t[a].tex) { okW = false; break; }
                            for (var b = a + 1; b < 4; b++) {
                                if (t[b] && t[a].tex === t[b].tex) { okW = false; break; }
                            }
                        }
                        detailW = 'wide K=' + self._picassoK + ': 4 float FBOs distinct=' + okW;
                    }
                    checks.push({
                        name: 'ping-pong direction correctness',
                        result: okW,
                        detail: detailW
                    });
                    return;
                }
                // ---- N≤4 path (UNCHANGED, verbatim) ----
                var violations = 0;
                var finalErrors = 0;
                var trace = [];
                // A/B are shared scalars; Out is per-layer.
                for (var li = 0; li < self._picassoFBO_Out.length; li++) {
                    if (!self._picassoFBO_A || !self._picassoFBO_B) continue;
                    // iter-0 source is the raw layer FBO texture (chained-mode select
                    // is irrelevant to the direction invariant — distinctness is what
                    // matters); mid passes ping-pong starting dst=A.
                    var srcTex = self._layerFBOTextures[li];
                    var dstFbo = self._picassoFBO_A;
                    var dstTex = self._picassoTex_A;
                    var altFbo = self._picassoFBO_B;
                    var altTex = self._picassoTex_B;
                    for (var k = 0; k < self._picassoK; k++) {
                        var isFinal = (k === self._picassoK - 1);
                        if (isFinal) {
                            // Fused final pass: writes into Out[li], samples prior src.
                            if (self._picassoTex_Out[li] === srcTex) violations++;
                            if (self._picassoFBO_Out[li] === null) finalErrors++;
                            // (no swap; loop ends)
                        } else {
                            // Mid pass: float ping-pong A<->B; dst must differ from src.
                            if (dstTex === srcTex || dstFbo === null) violations++;
                            var prevDstTex = dstTex;
                            var prevDstFbo = dstFbo;
                            srcTex = prevDstTex;
                            dstFbo = altFbo;
                            dstTex = altTex;
                            altFbo = prevDstFbo;
                            altTex = prevDstTex;
                        }
                    }
                    trace.push('layer' + li + ' iters=' + self._picassoK + ' final→Out');
                }
                checks.push({
                    name: 'ping-pong direction correctness',
                    result: violations === 0 && finalErrors === 0,
                    detail: trace.join(', ') + '; violations=' + violations + ' finalErrors=' + finalErrors
                });
            })(this);

            // [6] No PICASSO→Linear cross-feed; Linear→PICASSO chain requires N match.
            // Two-part check:
            //   (a) Direction: if both Linear and PICASSO are engaged
            //       simultaneously, the dimension contract must hold
            //       (_numOutputs === _picassoN). This is the only legal
            //       Mode 3 state. PICASSO →
            //       Linear is the forbidden direction; the dim-mismatch
            //       case can only happen via a drawer-side throw bypass
            //       and is reported as a self-check failure.
            //   (b) FBO-aliasing: defense-in-depth against a future refactor
            //       that accidentally shares a WebGLFramebuffer or
            //       WebGLTexture between the Linear pre-blend stage and the
            //       PICASSO stage — that would silently create the
            //       forbidden back-channel.
            (function (self) {
                var pre = !(self._unmixEnabled && self._picassoActive && self._numOutputs !== self._picassoN);
                var chainAllowed = self._chainAllowed();
                var detail = '_unmixEnabled=' + self._unmixEnabled +
                             ' _picassoActive=' + self._picassoActive +
                             ' _numOutputs=' + self._numOutputs +
                             ' _picassoN=' + self._picassoN +
                             ' chainAllowed=' + chainAllowed;

                // FBO-aliasing sub-assert: every Linear FBO/texture must be
                // distinct from every PICASSO FBO/texture across all layers.
                // Null entries are skipped — un-allocated slots cannot alias.
                // A/B are shared single scalars — compare directly;
                // Out stays a per-layer array.
                var aliasViolation = null;
                var lFBOs = self._linearFBOs || [];
                var lTex  = self._linearFBOTextures || [];
                var pFBO_O = self._picassoFBO_Out || [];
                var pTex_O = self._picassoTex_Out || [];
                for (var lfi = 0; lfi < lFBOs.length && !aliasViolation; lfi++) {
                    var lf = lFBOs[lfi];
                    if (!lf) continue;
                    if (self._picassoFBO_A && lf === self._picassoFBO_A) {
                        aliasViolation = '_linearFBOs[' + lfi + '] === _picassoFBO_A';
                    }
                    if (!aliasViolation && self._picassoFBO_B && lf === self._picassoFBO_B) {
                        aliasViolation = '_linearFBOs[' + lfi + '] === _picassoFBO_B';
                    }
                    for (var pi3 = 0; pi3 < pFBO_O.length && !aliasViolation; pi3++) {
                        if (pFBO_O[pi3] && lf === pFBO_O[pi3]) {
                            aliasViolation = '_linearFBOs[' + lfi + '] === _picassoFBO_Out[' + pi3 + ']';
                        }
                    }
                }
                for (var lti = 0; lti < lTex.length && !aliasViolation; lti++) {
                    var lt = lTex[lti];
                    if (!lt) continue;
                    if (self._picassoTex_A && lt === self._picassoTex_A) {
                        aliasViolation = '_linearFBOTextures[' + lti + '] === _picassoTex_A';
                    }
                    if (!aliasViolation && self._picassoTex_B && lt === self._picassoTex_B) {
                        aliasViolation = '_linearFBOTextures[' + lti + '] === _picassoTex_B';
                    }
                    for (var qi3 = 0; qi3 < pTex_O.length && !aliasViolation; qi3++) {
                        if (pTex_O[qi3] && lt === pTex_O[qi3]) {
                            aliasViolation = '_linearFBOTextures[' + lti + '] === _picassoTex_Out[' + qi3 + ']';
                        }
                    }
                }

                // Wide-path (N>4) texel stores must not alias Linear's texels/FBOs.
                // Mode 3 reads Linear texels as INPUT while the wide kernel writes
                // PICASSO Out2 — prove the stores stayed distinct (no feedback alias).
                // Null/absent entries skipped (un-allocated slots cannot alias; the
                // FBO-handle scan mirrors the per-layer loops above on the .tex side).
                // Mirrors the per-layer loops above.
                function collectWideTex(self) {
                    var out = [];
                    if (self._picassoOut2) {
                        for (var i = 0; i < self._picassoOut2.length; i++) {
                            if (self._picassoOut2[i] && self._picassoOut2[i].tex) out.push({ tag: '_picassoOut2[' + i + ']', tex: self._picassoOut2[i].tex });
                        }
                    }
                    if (self._picassoFloat2) {
                        var sides = { A: self._picassoFloat2.A, B: self._picassoFloat2.B };
                        for (var s in sides) {
                            var arr = sides[s] || [];
                            for (var j = 0; j < arr.length; j++) {
                                if (arr[j] && arr[j].tex) out.push({ tag: '_picassoFloat2.' + s + '[' + j + ']', tex: arr[j].tex });
                            }
                        }
                    }
                    return out;
                }
                var wideTex = collectWideTex(self);
                for (var wti = 0; wti < lTex.length && !aliasViolation; wti++) {
                    var wlt = lTex[wti];
                    if (!wlt) continue;
                    for (var wpi = 0; wpi < wideTex.length && !aliasViolation; wpi++) {
                        if (wlt === wideTex[wpi].tex) {
                            aliasViolation = '_linearFBOTextures[' + wti + '] === ' + wideTex[wpi].tag;
                        }
                    }
                }
                // Wide stores must also be internally distinct (4 float FBOs + 2 Out
                // = 6 stores that the K>1 kernel needs simultaneously, Part D.5).
                for (var wa = 0; wa < wideTex.length && !aliasViolation; wa++) {
                    for (var wb = wa + 1; wb < wideTex.length && !aliasViolation; wb++) {
                        if (wideTex[wa].tex === wideTex[wb].tex) {
                            aliasViolation = wideTex[wa].tag + ' === ' + wideTex[wb].tag;
                        }
                    }
                }

                var ok = pre && !aliasViolation;
                if (aliasViolation) {
                    detail += '; FBO_ALIAS_VIOLATION=' + aliasViolation;
                }
                checks.push({
                    name: 'no PICASSO→Linear cross-feed; Linear→PICASSO chain requires N match',
                    result: ok,
                    detail: detail
                });
            })(this);

            // [7] CPU/GPU round-trip at canvas center.
            //   Mode 2 (standalone gather/scatter): en = the gathered channels
            //   (from the published gather key, else the live enabled mask).
            //   x[j] = raw channel en[j] (0 for j >= en.length). The GPU stage
            //   (Sel[1] for N<=4, _picassoOut2 for N>4) must match the CPU oracle
            //   within 1 LSB, AND every scattered Out lane en[j] must equal stage
            //   lane j exactly.
            //   Mode 3 (chained): x = the Linear output texel(s) (_linearFBOs[0],
            //   and [1] for N>4); the output is Out[0] (N<=4) or _picassoOut2.
            (function (self) {
                var ok = true;
                var details = [];
                if (!gl || !self._picassoFBOsAllocated || !self._picassoMatricesUploaded) {
                    ok = false;
                    details.push('preconditions not met');
                } else {
                    var w = self.canvas.width;
                    var h = self.canvas.height;
                    var px = Math.floor(w / 2);
                    var py = Math.floor(h / 2);
                    var N = self._picassoN;
                    var mp = { N: N, K: self._picassoK, P: self._picassoMatrices };
                    var readPx = function (fbo) {
                        if (!fbo) return null;
                        var b = new Uint8Array(4);
                        gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
                        gl.readPixels(px, py, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, b);
                        return b;
                    };
                    var fmt = function (label, x, cpu, gpu, maxD) {
                        return label + ' mixed=[' + Array.from(x).join(',') +
                            '] cpu=[' + Array.from(cpu).join(',') +
                            '] gpu=[' + Array.from(gpu).join(',') + '] max|Δ|=' + maxD;
                    };
                    var out2 = self._picassoOut2;
                    var out2A = (out2 && out2[0]) ? out2[0].fbo : null;
                    var out2B = (out2 && out2[1]) ? out2[1].fbo : null;
                    var x = new Float32Array(N);
                    var stage = new Float32Array(N);
                    var cpu, maxD, c;
                    if (self._chainAllowed()) {
                        // ---- Mode 3: PICASSO input = the Linear output texel(s). ----
                        var linA = readPx(self._linearFBOs[0]);
                        var linB = (N > 4) ? readPx(self._linearFBOs[1]) : null;
                        var outA = (N > 4) ? readPx(out2A) : readPx(self._picassoFBO_Out[0]);
                        var outB = (N > 4) ? readPx(out2B) : null;
                        if (!linA || !outA || (N > 4 && (!linB || !outB))) {
                            ok = false;
                            details.push('Mode-3 chained: Linear output or PICASSO output target missing');
                        } else {
                            for (c = 0; c < N; c++) {
                                x[c] = (c < 4) ? linA[c] : linB[c - 4];
                                stage[c] = (c < 4) ? outA[c] : outB[c - 4];
                            }
                            cpu = self._picassoCPUKernel(x, mp);
                            maxD = 0;
                            for (c = 0; c < N; c++) maxD = Math.max(maxD, Math.abs(stage[c] - cpu[c]));
                            if (maxD > 1) ok = false;
                            details.push(fmt((N > 4 ? 'N=' + N : 'L0') + ' chained', x, cpu, stage, maxD));
                        }
                    } else {
                        // ---- Mode 2: gathered enabled channels -> kernel -> scatter. ----
                        var key = self._picassoGatherKey;
                        var mask = (typeof key === 'string' && key.indexOf('std:') === 0)
                            ? (parseInt(key.slice(4), 10) | 0) : self._picassoEnabledMask();
                        var en = [];
                        for (c = 0; c < 16; c++) if ((mask >> c) & 1) en.push(c);
                        var rawPx = {};
                        for (c = 0; c < N; c++) {
                            if (c >= en.length) { x[c] = 0; continue; }
                            var rl = en[c] >> 2;
                            if (!(rl in rawPx)) rawPx[rl] = readPx(self._layerFBOs[rl]);
                            x[c] = rawPx[rl] ? rawPx[rl][en[c] & 3] : 0;
                        }
                        var stA = (N > 4) ? readPx(out2A)
                            : readPx(self._picassoSel && self._picassoSel[1] ? self._picassoSel[1].fbo : null);
                        var stB = (N > 4) ? readPx(out2B) : null;
                        if (!stA || (N > 4 && !stB)) {
                            ok = false;
                            details.push('Mode-2: kernel stage target missing (' +
                                (N > 4 ? '_picassoOut2' : '_picassoSel[1]') + ')');
                        } else {
                            for (c = 0; c < N; c++) stage[c] = (c < 4) ? stA[c] : stB[c - 4];
                            cpu = self._picassoCPUKernel(x, mp);
                            maxD = 0;
                            for (c = 0; c < N; c++) maxD = Math.max(maxD, Math.abs(stage[c] - cpu[c]));
                            // Scatter exactness: Out[en[j]>>2] lane en[j]&3 === stage lane j.
                            var outPx = {};
                            var bad = [];
                            for (c = 0; c < Math.min(N, en.length); c++) {
                                var ol = en[c] >> 2;
                                if (!(ol in outPx)) outPx[ol] = readPx(self._picassoFBO_Out[ol]);
                                if (!outPx[ol] || outPx[ol][en[c] & 3] !== stage[c]) bad.push(c);
                            }
                            if (maxD > 1 || bad.length > 0) ok = false;
                            details.push(fmt('N=' + N, x, cpu, stage, maxD) +
                                '; scatter ' + (bad.length ? 'MISMATCH at j=' + bad.join(',') : 'exact') +
                                ' en=[' + en.slice(0, N).join(',') + ']');
                        }
                    }
                    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
                }
                checks.push({
                    name: self._picassoN > 4 ? 'CPU/GPU round-trip (wide 2-texel, canvas center)' : 'CPU/GPU round-trip per layer (canvas center)',
                    result: ok,
                    detail: details.join('; ')
                });
            })(this);

            // [8] Row-major → column-major transpose verified at element (0,1).
            (function (self) {
                // K=1 (the single-matrix default) has no 2nd block to probe — the
                // check is not applicable and counts as a pass, not a failure. For
                // K>1 it validates block #1 with the N-aware pad helper (correct N≤4).
                var ok = true;
                var detail = 'skipped (K=1, single matrix)';
                if (self._picassoN <= 4 && self._picassoMatrices && self._picassoMatrices.length > 1) {
                    var N = self._picassoN;
                    var rm = self._picassoMatrices[1];
                    var tr = self._picassoPadTransposeAndScale(rm, N, 1.0);
                    var got00 = tr[0], want00 = rm[0];
                    var got10 = tr[1], want10 = rm[1 * N + 0];   // file row=1 col=0 → uniform col=0 row=1
                    var got01 = tr[4], want01 = rm[1];           // file row=0 col=1 → uniform col=1 row=0
                    ok = (got00 === want00) && (got10 === want10) && (got01 === want01);
                    detail = '(0,0): file=' + want00.toFixed(4) + ' uniform=' + got00.toFixed(4) +
                             '; file[1][0]=' + want10.toFixed(4) + ' → uniform[1]=' + got10.toFixed(4) +
                             '; file[0][1]=' + want01.toFixed(4) + ' → uniform[4]=' + got01.toFixed(4);
                }
                checks.push({
                    name: 'row-major → column-major transpose',
                    result: ok,
                    detail: detail
                });
            })(this);

            var passed = true;
            for (var ck = 0; ck < checks.length; ck++) {
                if (!checks[ck].result) passed = false;
            }
            return { passed: passed, checks: checks };
        }

        // ---- Internal: probe PICASSO extensions on the live GL context ----
        _probePicassoExtensions() {
            var gl = this._gl;
            if (!gl) {
                this._picassoSupported = false;
                return;
            }
            // WebGL 2 names render-to-float as EXT_color_buffer_float and supports
            // float textures natively via RGBA32F. WebGL 1 needs the older pair.
            var isWebGL2 = (typeof WebGL2RenderingContext !== 'undefined' &&
                            gl instanceof WebGL2RenderingContext);
            this._picassoIsWebGL2 = isWebGL2;
            this._picassoFloatInternalFmt = isWebGL2 ? gl.RGBA32F : gl.RGBA;
            if (isWebGL2) {
                var ext2 = gl.getExtension('EXT_color_buffer_float');
                if (!ext2) {
                    this._picassoSupported = false;
                    $.console.warn('[HyperBlendWebGLDrawer] PICASSO disabled: missing EXT_color_buffer_float on WebGL 2');
                    return;
                }
                gl.getExtension('OES_texture_float_linear');
            } else {
                var fT = gl.getExtension('OES_texture_float');
                var fR = gl.getExtension('WEBGL_color_buffer_float');
                gl.getExtension('OES_texture_float_linear');
                if (!fT || !fR) {
                    this._picassoSupported = false;
                    $.console.warn('[HyperBlendWebGLDrawer] PICASSO disabled: missing ' +
                        (!fT ? 'OES_texture_float ' : '') + (!fR ? 'WEBGL_color_buffer_float' : ''));
                    return;
                }
            }
            this._picassoSupported = true;
        }

        // ---- Internal: link PICASSO + cast programs, cache uniform locations ----
        _initPicassoPrograms() {
            var gl = this._gl;
            if (!gl) return;

            // PICASSO kernel program
            var vs = this._compileShader(gl, gl.VERTEX_SHADER, VERTEX_SHADER_SRC);
            var fs = this._compileShader(gl, gl.FRAGMENT_SHADER, PICASSO_FRAGMENT_SHADER_SRC);
            if (vs && fs) {
                var prog = gl.createProgram();
                gl.attachShader(prog, vs);
                gl.attachShader(prog, fs);
                gl.linkProgram(prog);
                if (gl.getProgramParameter(prog, gl.LINK_STATUS)) {
                    this._picassoProgram = prog;
                    this._picassoUniforms = {
                        uSrc: gl.getUniformLocation(prog, 'uSrc'),
                        uP: gl.getUniformLocation(prog, 'uP')
                    };
                    this._picassoAttribs = {
                        aPosition: gl.getAttribLocation(prog, 'aPosition'),
                        aTexCoord: gl.getAttribLocation(prog, 'aTexCoord')
                    };
                } else {
                    $.console.error('[HyperBlendWebGLDrawer] PICASSO program link failed:', gl.getProgramInfoLog(prog));
                    this._picassoSupported = false;
                }
                gl.deleteShader(vs);
                gl.deleteShader(fs);
            }

            // Fused kernel+cast program: final-iteration matrix + uint8
            // cast in one pass. For K=1 this single program replaces blit+kernel+cast.
            var vs3 = this._compileShader(gl, gl.VERTEX_SHADER, VERTEX_SHADER_SRC);
            var fs3 = this._compileShader(gl, gl.FRAGMENT_SHADER, PICASSO_KERNEL_CAST_FRAGMENT_SHADER_SRC);
            if (vs3 && fs3) {
                var kcprog = gl.createProgram();
                gl.attachShader(kcprog, vs3);
                gl.attachShader(kcprog, fs3);
                gl.linkProgram(kcprog);
                if (gl.getProgramParameter(kcprog, gl.LINK_STATUS)) {
                    this._picassoKernelCastProgram = kcprog;
                    this._picassoKernelCastUniforms = {
                        uSrc: gl.getUniformLocation(kcprog, 'uSrc'),
                        uP: gl.getUniformLocation(kcprog, 'uP')
                    };
                    this._picassoKernelCastAttribs = {
                        aPosition: gl.getAttribLocation(kcprog, 'aPosition'),
                        aTexCoord: gl.getAttribLocation(kcprog, 'aTexCoord')
                    };
                } else {
                    $.console.error('[HyperBlendWebGLDrawer] PICASSO fused kernel+cast program link failed:', gl.getProgramInfoLog(kcprog));
                    this._picassoSupported = false;
                }
                gl.deleteShader(vs3);
                gl.deleteShader(fs3);
            }

            // --- N>4 (2-texel) block-pass programs (mirror Linear A/B). ---
            // Two source strings (plain, fused-cast); each is used for BOTH
            // output texels (texel choice is a uniform binding, not a shader).
            // Linked here so first N>4 activation is allocation-only.
            var self = this;
            function linkBlock(srcStr, label) {
                var vs = self._compileShader(gl, gl.VERTEX_SHADER, VERTEX_SHADER_SRC);
                var fs = self._compileShader(gl, gl.FRAGMENT_SHADER, srcStr);
                if (!vs || !fs) { self._picassoSupported = false; return null; }
                var prog = gl.createProgram();
                gl.attachShader(prog, vs);
                gl.attachShader(prog, fs);
                gl.linkProgram(prog);
                var ok = gl.getProgramParameter(prog, gl.LINK_STATUS);
                if (!ok) {
                    $.console.error('[HyperBlendWebGLDrawer] PICASSO block program (' + label + ') link failed:', gl.getProgramInfoLog(prog));
                    self._picassoSupported = false;
                }
                gl.deleteShader(vs);
                gl.deleteShader(fs);
                if (!ok) return null;
                return {
                    program: prog,
                    uniforms: {
                        uSrcA: gl.getUniformLocation(prog, 'uSrcA'),
                        uSrcB: gl.getUniformLocation(prog, 'uSrcB'),
                        uPaa: gl.getUniformLocation(prog, 'uPaa'),
                        uPab: gl.getUniformLocation(prog, 'uPab')
                    },
                    attribs: {
                        aPosition: gl.getAttribLocation(prog, 'aPosition'),
                        aTexCoord: gl.getAttribLocation(prog, 'aTexCoord')
                    }
                };
            }
            this._picassoBlockPlain = linkBlock(buildPicassoBlockPassSrc({ fused: false }), 'plain');
            this._picassoBlockFused = linkBlock(buildPicassoBlockPassSrc({ fused: true }), 'fused-cast');
        }

        // ---- Internal: allocate PICASSO FBOs (2 shared float A/B + 4 uint8 Out = 6 FBOs) ----
        // A/B are shared single scalars (the kernel processes layers
        // sequentially, rewriting A/B each layer); Out stays per-layer (units 0..3).
        // Each FBO gets a
        // completeness probe. On ANY failure free everything and set
        // _picassoSupported=false so the gate in updatePicassoConfig skips PICASSO.
        _createPicassoFBOs(w, h) {
            var gl = this._gl;
            if (!gl || this._picassoSupported === false) return;
            if (w <= 0 || h <= 0) return;

            var created = { textures: [], framebuffers: [] };
            var ok = true;
            var self = this;

            function makeFBO(dtype) {
                var internalFmt = (dtype === gl.FLOAT) ? self._picassoFloatInternalFmt : gl.RGBA;
                var tex = gl.createTexture();
                gl.bindTexture(gl.TEXTURE_2D, tex);
                gl.texImage2D(gl.TEXTURE_2D, 0, internalFmt, w, h, 0, gl.RGBA, dtype, null);
                gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
                gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
                gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
                gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
                var fbo = gl.createFramebuffer();
                gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
                gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
                var status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
                gl.bindFramebuffer(gl.FRAMEBUFFER, null);
                created.textures.push(tex);
                created.framebuffers.push(fbo);
                return { tex: tex, fbo: fbo, ok: status === gl.FRAMEBUFFER_COMPLETE, status: status };
            }

            this._picassoFBO_A = null;
            this._picassoFBO_B = null;
            this._picassoFBO_Out = [];
            this._picassoTex_A = null;
            this._picassoTex_B = null;
            this._picassoTex_Out = [];

            // Allocate the two SHARED float ping-pong FBOs once (not per layer).
            var a = makeFBO(gl.FLOAT);
            var b = makeFBO(gl.FLOAT);
            if (!a.ok || !b.ok) {
                ok = false;
                $.console.error('[HyperBlendWebGLDrawer] PICASSO shared float FBO incomplete: A=0x' +
                    a.status.toString(16) + ' B=0x' + b.status.toString(16));
            } else {
                this._picassoFBO_A = a.fbo;
                this._picassoTex_A = a.tex;
                this._picassoFBO_B = b.fbo;
                this._picassoTex_B = b.tex;
            }

            // Per-layer uint8 Out FBOs (units 0..3 bound concurrently — must persist).
            // Size to imagesPerZ (fallback 4) — only imagesPerZ layers
            // are ever blit-seeded or kernel-written; the rebind (length-guarded)
            // leaves units >= imagesPerZ on their cleared raw layer textures
            // (zero-identical to never-written Out textures). Same typeof-guard
            // idiom as _getActiveLayers.
            if (ok) {
                var nOut = (typeof window.imagesPerZ !== 'undefined') ? window.imagesPerZ : 4;
                nOut = Math.max(1, Math.min(4, nOut | 0));
                for (var i = 0; i < nOut; i++) {
                    var o = makeFBO(gl.UNSIGNED_BYTE);
                    if (!o.ok) {
                        ok = false;
                        $.console.error('[HyperBlendWebGLDrawer] PICASSO Out FBO incomplete (layer ' + i + '): Out=0x' +
                            o.status.toString(16));
                        break;
                    }
                    this._picassoFBO_Out.push(o.fbo);
                    this._picassoTex_Out.push(o.tex);
                }
            }

            // --- N>4 (2-texel) extra FBOs: 2 uint8 output texels + (for K>1)
            //     4 float ping-pong FBOs. Allocated ONLY when the current
            //     config needs them: Out2 is read only by the N>4 wide kernel,
            //     Float2 only by that kernel with K>1 — the K=1,N<=4 headline
            //     path never touches either, and skipping them keeps six
            //     canvas-size targets off the GPU (VRAM). A later engage of
            //     N>4 / K>1 lazy-allocates the missing set via
            //     _ensureWidePicassoFBOs (called by _ensurePicassoResources on
            //     every PICASSO draw; updatePicassoConfig is a frozen region).
            //     Uses the _allocTexelFBO factory (PICASSO-internal; Linear stays frozen). ---
            this._picassoOut2 = null;
            this._picassoFloat2 = null;
            if (ok && this._picassoN > 4) {
                this._picassoOut2 = [];
                for (var oi = 0; oi < 2; oi++) {
                    var ot = this._allocTexelFBO(created, w, h, gl.UNSIGNED_BYTE, gl.NEAREST);
                    if (!ot.ok) { ok = false; $.console.error('[HyperBlendWebGLDrawer] PICASSO Out2 FBO ' + oi + ' incomplete: 0x' + ot.status.toString(16)); break; }
                    this._picassoOut2.push({ fbo: ot.fbo, tex: ot.tex });
                }
            }
            if (ok && this._picassoSupported !== false && this._picassoN > 4 && this._picassoK > 1) {
                this._picassoFloat2 = { A: [], B: [] };
                var floatOk = true;
                for (var fi2 = 0; fi2 < 2; fi2++) {
                    var fa = this._allocTexelFBO(created, w, h, gl.FLOAT, gl.NEAREST);
                    var fb = this._allocTexelFBO(created, w, h, gl.FLOAT, gl.NEAREST);
                    if (!fa.ok || !fb.ok) { floatOk = false; break; }
                    this._picassoFloat2.A.push({ fbo: fa.fbo, tex: fa.tex });
                    this._picassoFloat2.B.push({ fbo: fb.fbo, tex: fb.tex });
                }
                if (!floatOk) {
                    // K>1,N>4 unavailable on this context; K=1,N>4 still works
                    // (fused-cast path never reads _picassoFloat2). Leave a marker.
                    this._picassoFloat2 = null;
                }
            }

            if (!ok) {
                // Free everything created so far (makeFBO recorded shared A/B + any
                // Out into `created`) — leave the drawer in a clean state where
                // _picassoActive cannot be true.
                for (var fi = 0; fi < created.framebuffers.length; fi++) {
                    gl.deleteFramebuffer(created.framebuffers[fi]);
                }
                for (var ti = 0; ti < created.textures.length; ti++) {
                    gl.deleteTexture(created.textures[ti]);
                }
                self._picassoFBO_A = null;
                self._picassoFBO_B = null;
                self._picassoFBO_Out = [];
                self._picassoTex_A = null;
                self._picassoTex_B = null;
                self._picassoTex_Out = [];
                self._picassoOut2 = null;
                self._picassoFloat2 = null;
                self._picassoSupported = false;
                self._picassoActive = false;
                return;
            }

            this._picassoFBOsAllocated = true;
            this._picassoFBOWidth = w;
            this._picassoFBOHeight = h;
        }

        // ---- Internal: allocate one texel FBO+texture (PICASSO-internal, D.1). ----
        // `created` (optional) accumulates resources for rollback on failure.
        // Linear's _resizeLinearFBOs does NOT route through this (it reuses
        // textures + sets UNPACK_PREMULTIPLY_ALPHA — behaviours not replicated here,
        // see Part D.1); this is the PICASSO A/B/Out + wide Out2/Float2 allocator.
        _allocTexelFBO(created, w, h, dtype, filter) {
            var gl = this._gl;
            var internalFmt = (dtype === gl.FLOAT) ? this._picassoFloatInternalFmt : gl.RGBA;
            var tex = gl.createTexture();
            gl.bindTexture(gl.TEXTURE_2D, tex);
            gl.texImage2D(gl.TEXTURE_2D, 0, internalFmt, w, h, 0, gl.RGBA, dtype, null);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
            var fbo = gl.createFramebuffer();
            gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
            gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
            var status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
            gl.bindFramebuffer(gl.FRAMEBUFFER, null);
            if (created) { created.textures.push(tex); created.framebuffers.push(fbo); }
            return { tex: tex, fbo: fbo, ok: status === gl.FRAMEBUFFER_COMPLETE, status: status };
        }

        // ---- Internal: lazy-allocate the N>4 wide-path FBO sets on demand ----
        // _createPicassoFBOs only builds _picassoOut2 when _picassoN > 4 and
        // _picassoFloat2 when _picassoN > 4 && _picassoK > 1 (the K=1,N<=4
        // headline path never reads either). updatePicassoConfig is a frozen
        // region, so the re-alloc hook lives here instead: _ensurePicassoResources
        // runs on every PICASSO draw that can reach _runPicassoKernel, so any
        // frame whose config first needs a missing wide set gets it allocated
        // (at the just-resized FBO dims) before the kernel inspects it. Mirrors
        // the first-activation lazy alloc in updatePicassoConfig. On failure the
        // set stays null and partials are freed: every consumer
        // (_runPicassoKernelWide, _rebindPicassoOutputs, readPicassoLayerFull,
        // self-checks 3/5/7) is null-guarded and degrades to "kernel will not
        // run" — the same policy _createPicassoFBOs applies to a float pair that
        // fails to allocate. Failed sets are retried on a later draw.
        _ensureWidePicassoFBOs(w, h) {
            var gl = this._gl;
            if (!gl || !this._picassoFBOsAllocated) return;
            if (w <= 0 || h <= 0) return;
            var needOut2 = this._picassoN > 4 && (!this._picassoOut2 || this._picassoOut2.length < 2);
            var needFloat2 = this._picassoN > 4 && this._picassoK > 1 && (!this._picassoFloat2 ||
                    !this._picassoFloat2.A || !this._picassoFloat2.B ||
                    this._picassoFloat2.A.length < 2 || this._picassoFloat2.B.length < 2);
            if (!needOut2 && !needFloat2) return;
            // This runs mid-draw, and _allocTexelFBO leaves each new texture bound on
            // the active unit and FRAMEBUFFER at null: restore the caller's bindings
            // on every exit below.
            var prevTex = gl.getParameter(gl.TEXTURE_BINDING_2D);
            var prevFbo = gl.getParameter(gl.FRAMEBUFFER_BINDING);
            // 2 uint8 output texels — required by any N>4 kernel run.
            if (needOut2) {
                var createdO = { textures: [], framebuffers: [] };
                var out2 = [];
                var outOk = true;
                for (var oi = 0; oi < 2; oi++) {
                    var ot = this._allocTexelFBO(createdO, w, h, gl.UNSIGNED_BYTE, gl.NEAREST);
                    if (!ot.ok) { outOk = false; break; }
                    out2.push({ fbo: ot.fbo, tex: ot.tex });
                }
                if (!outOk) {
                    for (var oi2 = 0; oi2 < createdO.framebuffers.length; oi2++) gl.deleteFramebuffer(createdO.framebuffers[oi2]);
                    for (var ot2 = 0; ot2 < createdO.textures.length; ot2++) gl.deleteTexture(createdO.textures[ot2]);
                    $.console.error('[HyperBlendWebGLDrawer] PICASSO Out2 lazy alloc incomplete: 0x' + ot.status.toString(16) + ' — wide kernel will not run.');
                    gl.bindFramebuffer(gl.FRAMEBUFFER, prevFbo);
                    gl.bindTexture(gl.TEXTURE_2D, prevTex);
                    return; // Float2 is only used alongside Out2; a later draw retries.
                }
                this._picassoOut2 = out2;
            }
            // 4 float ping-pong FBOs — read only by the wide kernel when K>1.
            if (needFloat2) {
                var createdF = { textures: [], framebuffers: [] };
                var f2 = { A: [], B: [] };
                var floatOk = true;
                for (var fi2 = 0; fi2 < 2; fi2++) {
                    var fa = this._allocTexelFBO(createdF, w, h, gl.FLOAT, gl.NEAREST);
                    var fb = this._allocTexelFBO(createdF, w, h, gl.FLOAT, gl.NEAREST);
                    if (!fa.ok || !fb.ok) { floatOk = false; break; }
                    f2.A.push({ fbo: fa.fbo, tex: fa.tex });
                    f2.B.push({ fbo: fb.fbo, tex: fb.tex });
                }
                if (!floatOk) {
                    for (var fi3 = 0; fi3 < createdF.framebuffers.length; fi3++) gl.deleteFramebuffer(createdF.framebuffers[fi3]);
                    for (var ti3 = 0; ti3 < createdF.textures.length; ti3++) gl.deleteTexture(createdF.textures[ti3]);
                    // K=1,N>4 stays available (fused-cast path never reads _picassoFloat2).
                    $.console.error('[HyperBlendWebGLDrawer] PICASSO Float2 lazy alloc incomplete — K>1,N>4 will not run.');
                } else {
                    this._picassoFloat2 = f2;
                }
            }
            gl.bindFramebuffer(gl.FRAMEBUFFER, prevFbo);
            gl.bindTexture(gl.TEXTURE_2D, prevTex);
        }

        // ---- Internal: resize PICASSO FBO textures to match canvas ----
        _resizePicassoFBOs(w, h) {
            if (w === this._picassoFBOWidth && h === this._picassoFBOHeight) return;
            var gl = this._gl;
            if (!gl || !this._picassoFBOsAllocated) return;
            // A real resize re-allocates _picassoTex_Out storage below
            // (texImage2D with null wipes content) — cached Out is now invalid.
            this._picassoOutputReady = false;
            var floatFmt = this._picassoFloatInternalFmt;
            // Shared A/B resize once (scalar, null-guarded).
            if (this._picassoTex_A) {
                gl.bindTexture(gl.TEXTURE_2D, this._picassoTex_A);
                gl.texImage2D(gl.TEXTURE_2D, 0, floatFmt, w, h, 0, gl.RGBA, gl.FLOAT, null);
            }
            if (this._picassoTex_B) {
                gl.bindTexture(gl.TEXTURE_2D, this._picassoTex_B);
                gl.texImage2D(gl.TEXTURE_2D, 0, floatFmt, w, h, 0, gl.RGBA, gl.FLOAT, null);
            }
            // Per-layer Out uint8 resize.
            for (var i = 0; i < this._picassoTex_Out.length; i++) {
                gl.bindTexture(gl.TEXTURE_2D, this._picassoTex_Out[i]);
                gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
            }
            // --- N>4 wide-path FBOs (mirror the A/B + Out resize above). ---
            if (this._picassoOut2) {
                for (var oi = 0; oi < this._picassoOut2.length; oi++) {
                    if (this._picassoOut2[oi] && this._picassoOut2[oi].tex) {
                        gl.bindTexture(gl.TEXTURE_2D, this._picassoOut2[oi].tex);
                        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
                    }
                }
            }
            if (this._picassoFloat2) {
                for (var ri = 0; ri < 2; ri++) {
                    if (this._picassoFloat2.A[ri] && this._picassoFloat2.A[ri].tex) {
                        gl.bindTexture(gl.TEXTURE_2D, this._picassoFloat2.A[ri].tex);
                        gl.texImage2D(gl.TEXTURE_2D, 0, floatFmt, w, h, 0, gl.RGBA, gl.FLOAT, null);
                    }
                    if (this._picassoFloat2.B[ri] && this._picassoFloat2.B[ri].tex) {
                        gl.bindTexture(gl.TEXTURE_2D, this._picassoFloat2.B[ri].tex);
                        gl.texImage2D(gl.TEXTURE_2D, 0, floatFmt, w, h, 0, gl.RGBA, gl.FLOAT, null);
                    }
                }
            }
            gl.bindTexture(gl.TEXTURE_2D, null);
            this._picassoFBOWidth = w;
            this._picassoFBOHeight = h;
        }

        // ---- Internal: free PICASSO stage targets when the stage is off (O4) ----
        // draw() calls this on the first frame after deactivation (updatePicassoConfig
        // is a frozen region, so the free cannot live there). Releases the 2 shared
        // float ping-pong + 4 per-layer uint8 Out (+ the N>4 Out2/Float2 extras,
        // ~120 B/px total) that would otherwise stay resident for the session and
        // inflate the peak of every later stage (e.g. guided's 9 float FBOs).
        // Programs, matrices and the capability probe stay; re-activation reallocs
        // through updatePicassoConfig's existing lazy alloc path (want && !wasActive
        // → _createPicassoFBOs when !_picassoFBOsAllocated) or _ensurePicassoResources
        // in draw — both run before any bind/read of these handles. Safe to call
        // with everything already null (double-free and context-loss idempotent).
        _freePicassoFBOs() {
            var gl = this._gl;
            if (gl) {
                if (this._picassoFBO_A) gl.deleteFramebuffer(this._picassoFBO_A);
                if (this._picassoTex_A) gl.deleteTexture(this._picassoTex_A);
                if (this._picassoFBO_B) gl.deleteFramebuffer(this._picassoFBO_B);
                if (this._picassoTex_B) gl.deleteTexture(this._picassoTex_B);
                for (var i = 0; i < this._picassoFBO_Out.length; i++) {
                    if (this._picassoFBO_Out[i]) gl.deleteFramebuffer(this._picassoFBO_Out[i]);
                    if (this._picassoTex_Out[i]) gl.deleteTexture(this._picassoTex_Out[i]);
                }
                if (this._picassoOut2) {
                    for (var oi = 0; oi < this._picassoOut2.length; oi++) {
                        if (this._picassoOut2[oi]) {
                            if (this._picassoOut2[oi].fbo) gl.deleteFramebuffer(this._picassoOut2[oi].fbo);
                            if (this._picassoOut2[oi].tex) gl.deleteTexture(this._picassoOut2[oi].tex);
                        }
                    }
                }
                if (this._picassoFloat2) {
                    var sides = [this._picassoFloat2.A, this._picassoFloat2.B];
                    for (var si = 0; si < sides.length; si++) {
                        var side = sides[si] || [];
                        for (var ei = 0; ei < side.length; ei++) {
                            if (side[ei]) {
                                if (side[ei].fbo) gl.deleteFramebuffer(side[ei].fbo);
                                if (side[ei].tex) gl.deleteTexture(side[ei].tex);
                            }
                        }
                    }
                }
            }
            this._picassoFBO_A = null;
            this._picassoFBO_B = null;
            this._picassoFBO_Out = [];
            this._picassoTex_A = null;
            this._picassoTex_B = null;
            this._picassoTex_Out = [];
            this._picassoOut2 = null;
            this._picassoFloat2 = null;
            this._picassoFBOsAllocated = false;
            this._picassoFBOWidth = 0;
            this._picassoFBOHeight = 0;
            this._picassoOutputReady = false;
            // Mode-2 gather targets go with the stage; the select program and the
            // 1x1 zero texture stay (a few bytes), like the kernel programs.
            this._freePicassoSel();
            this._picassoGatherKey = null;
            this._picassoChainLinKey = null;
        }

        // ---- Internal: run K iterations of max(0, P^(k) @ x) per active layer ----
        // Per-layer flow (K+2→K passes): iteration 0 samples the raw
        // source texture directly (blit folded in — its ×255 promotion is baked
        // into _picassoTransposed[0]); mid iterations ping-pong A↔B with
        // _picassoProgram; the FINAL iteration (k===K-1) uses the fused
        // _picassoKernelCastProgram (kernel matrix + clamp + uint8 cast) writing
        // straight into Out (uint8) → rebind Out to texture unit i. For K=1 the
        // fused program is the sole pass.
        // The work is split across layers.
        _runPicassoKernel(activeLayers) {
            var gl = this._gl;
            // Return false on every early-return so draw() does NOT
            // mark _picassoOutputReady when the body did not execute.
            if (!gl || !this._picassoFBOsAllocated || !this._picassoProgram || !this._picassoKernelCastProgram) return false;
            if (this._picassoN > 4) {
                return this._runPicassoKernelWide(activeLayers);
            }
            // ---- N≤4: existing single-4×4 path below (UNCHANGED, bit-identical). ----
            if (!this._picassoTransposed || this._picassoK <= 0) return false;
            if (window.__hyperBenchEnabled) __bench.picassoKernelRuns++;

            var w = this._picassoFBOWidth;
            var h = this._picassoFBOHeight;
            var aPosKernel = this._picassoAttribs.aPosition;
            var aTexKernel = this._picassoAttribs.aTexCoord;
            // Fused kernel+cast attribs (blit attribs retired — the blit
            // pass is folded into iteration 0; the dedicated cast pass into K-1).
            var aPosKC = this._picassoKernelCastAttribs.aPosition;
            var aTexKC = this._picassoKernelCastAttribs.aTexCoord;

            // Bind the static full-screen quad geometry shared with Pass 1.
            gl.bindBuffer(gl.ARRAY_BUFFER, this._posBuffer);
            // (per-program attribute setup happens below — locations differ per program)

            // Mode 3 source-tex selection. When the Linear→PICASSO
            // chain is allowed (see _chainAllowed), the initial blit feeds
            // PICASSO from the Linear pre-blend FBO instead of the raw layer
            // FBO. The chain hard-gates N=4, which also implies the Linear
            // pre-blend wrote into _linearFBOTextures[0] (channels 0..3);
            // layers 1..3 fall through to their raw FBO inputs and the
            // resulting PICASSO outputs feed the disabled ch4..15 channels in
            // Pass 1, which are masked off via uChannelEnabled (HTML guarantee
            // + console.assert in updateChannelConfig).
            // The draw() PICASSO gate permits chained execution, so this branch
            // is reachable whenever Mode 3 is engaged (Linear apply +
            // dim-matching PICASSO apply).
            var chained = this._chainAllowed() && this._linearOutputReady;

            for (var li = 0; li < activeLayers.length; li++) {
                // Out is the per-layer array (length 4); A/B are shared scalars.
                if (!activeLayers[li] || li >= this._picassoFBO_Out.length ||
                    !this._picassoFBO_A || !this._picassoFBO_B) continue;
                if (!this._layerFBOTextures[li]) continue;
                // Skip provably-inert layers 1..3 in Mode-3 chained
                // PICASSO. Only layer 0's output (ch0..3) feeds enabled HyperBlend
                // channels — the N=4 hard gate (_chainAllowed) guarantees layers
                // 1..3 produce ch4..15, all disabled via uChannelEnabled. Skipping
                // them is bit-identical. Driven by the SINGLE `chained` boolean
                // computed once above (no re-eval). chained===false (Mode 2, or
                // Mode 3 with _linearOutputReady false) still runs all 4 layers.
                if (chained && li > 0) continue;

                // Blit + cast are fused into the kernel iterations.
                // Iteration 0 samples the raw source texture directly (the old
                // dedicated no-scale blit is gone — its ×255 promotion was always
                // baked into _picassoTransposed[0] via transposeAndScale(ms[0],255)).
                // The final iteration (k===K-1) uses the fused kernel+cast program,
                // writing the uint8 result straight into _picassoFBO_Out[li].
                //
                // N=4 hard-gate: chained PICASSO reads from
                // _linearFBOTextures[0] for layer 0 only. Layers 1..3 still
                // sample their raw FBO inputs (their PICASSO outputs land in
                // ch4..15 which Pass 1 has disabled). When chained === false
                // (Mode 2 standalone) all 4 layers come from raw FBOs.
                var initialSrcTex;
                if (chained && li === 0 && this._linearFBOTextures[0]) {
                    initialSrcTex = this._linearFBOTextures[0];
                } else {
                    initialSrcTex = this._layerFBOTextures[li];
                }

                // Ping-pong bookkeeping for the float A/B passes (iters 0..K-2).
                // A/B are shared scalars (only one layer is in flight at a time).
                // iter-0 writes into FBO A sampling initialSrcTex; subsequent mid
                // iters alternate A<->B sampling the previous dst. The final fused
                // iter writes into Out[li] sampling whatever the prior pass produced
                // (initialSrcTex when K===1).
                var dstFbo = this._picassoFBO_A;
                var dstTex = this._picassoTex_A;
                var altFbo = this._picassoFBO_B;
                var altTex = this._picassoTex_B;
                var srcTex = initialSrcTex;

                for (var k = 0; k < this._picassoK; k++) {
                    if (k < this._picassoK - 1) {
                        // --- Mid iteration: plain PICASSO kernel into float ping-pong. ---
                        gl.useProgram(this._picassoProgram);
                        gl.uniform1i(this._picassoUniforms.uSrc, 0);
                        gl.bindBuffer(gl.ARRAY_BUFFER, this._posBuffer);
                        gl.enableVertexAttribArray(aPosKernel);
                        gl.vertexAttribPointer(aPosKernel, 2, gl.FLOAT, false, 0, 0);
                        gl.bindBuffer(gl.ARRAY_BUFFER, this._texBufferFBO);
                        gl.enableVertexAttribArray(aTexKernel);
                        gl.vertexAttribPointer(aTexKernel, 2, gl.FLOAT, false, 0, 0);
                        gl.bindFramebuffer(gl.FRAMEBUFFER, dstFbo);
                        gl.viewport(0, 0, w, h);
                        gl.activeTexture(gl.TEXTURE0);
                        gl.bindTexture(gl.TEXTURE_2D, srcTex);
                        gl.uniformMatrix4fv(this._picassoUniforms.uP, false, this._picassoTransposed[k]);
                        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
                        if (window.__hyperBenchEnabled) __bench.picassoPassCount++;
                        // Swap: next src = current dst; next dst = the other FBO/tex.
                        var prevDstFbo = dstFbo;
                        var prevDstTex = dstTex;
                        srcTex = prevDstTex;
                        dstFbo = altFbo;
                        dstTex = altTex;
                        altFbo = prevDstFbo;
                        altTex = prevDstTex;
                    } else {
                        // --- Final iteration (k===K-1): fused kernel+cast into uint8 Out. ---
                        // For K===1 srcTex is still initialSrcTex (no mid passes ran).
                        gl.useProgram(this._picassoKernelCastProgram);
                        gl.uniform1i(this._picassoKernelCastUniforms.uSrc, 0);
                        gl.bindBuffer(gl.ARRAY_BUFFER, this._posBuffer);
                        gl.enableVertexAttribArray(aPosKC);
                        gl.vertexAttribPointer(aPosKC, 2, gl.FLOAT, false, 0, 0);
                        gl.bindBuffer(gl.ARRAY_BUFFER, this._texBufferFBO);
                        gl.enableVertexAttribArray(aTexKC);
                        gl.vertexAttribPointer(aTexKC, 2, gl.FLOAT, false, 0, 0);
                        gl.bindFramebuffer(gl.FRAMEBUFFER, this._picassoFBO_Out[li]);
                        gl.viewport(0, 0, w, h);
                        gl.activeTexture(gl.TEXTURE0);
                        gl.bindTexture(gl.TEXTURE_2D, srcTex);
                        gl.uniformMatrix4fv(this._picassoKernelCastUniforms.uP, false, this._picassoTransposed[k]);
                        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
                        if (window.__hyperBenchEnabled) __bench.picassoPassCount++;
                    }
                }
            }

            // Unbind FBO so subsequent Pass 1 hits the default framebuffer.
            gl.bindFramebuffer(gl.FRAMEBUFFER, null);

            // Rebind PICASSO output textures to units 0..3 in place of the raw
            // layer FBOs (extracted so cached fast-path frames can reuse it).
            // Pass the SAME `chained` boolean computed above so the
            // rebind restriction stays in lockstep with the loop skip.
            this._rebindPicassoOutputs(activeLayers, chained);
            return true;
        }

        // ---- Internal: N>4 (5..8) 2-texel kernel — mirror Linear A/B. ----
        // 8 channels = 2 RGBA texels. K=1 => 2 draws (one fused-cast pass per
        // output texel). K>1 => 2 plain draws/iter through 4 float FBOs, final
        // iter fused-cast to the 2 uint8 Out texels. Input texels:
        //   Mode 2 (standalone): the two GATHERED texels _picassoSel[0]/[1]
        //                        (enabled channels in ascending order), passed
        //                        explicitly as (inA, inB) by _runPicassoStandalone.
        //   Mode 3 (chained):    _linearFBOTextures[0] AND [1] (Pass B ran
        //                        because _numOutputs===_picassoN>4 ⇒ >4); called
        //                        by the frozen _runPicassoKernel with no inputs.
        // Output texels -> _picassoOut2[0] (lanes 0..3), _picassoOut2[1] (lanes
        // 4..7). Mode 3 rebinds them to units 0+1 for HyperBlend Pass 1; Mode 2
        // scatters them back to the enabled channels' Out[l] lanes afterwards.
        _runPicassoKernelWide(activeLayers, explicitA, explicitB) {
            var gl = this._gl;
            if (!this._picassoBlockPlain || !this._picassoBlockFused) return false;
            if (!this._picassoOut2 || this._picassoOut2.length < 2) return false;
            if (!this._picassoTransposed8 || this._picassoK <= 0) return false;
            // K>1 requires the 4 float ping-pong FBOs; _createPicassoFBOs (Part E.6)
            // sets _picassoFloat2 = null on a float-incapable context. The mid-iter
            // loop below reads _picassoFloat2.A[ping]/.B[ping] with no per-access null
            // check, so bail HERE rather than null-deref mid-draw. K=1 never reads
            // _picassoFloat2 (the two fused-cast passes write straight to uint8 Out),
            // so K=1,N>4 survives float-incapable contexts (Part C float-capability note).
            if (this._picassoK > 1 && (!this._picassoFloat2 || !this._picassoFloat2.A || !this._picassoFloat2.B ||
                this._picassoFloat2.A.length < 2 || this._picassoFloat2.B.length < 2)) {
                $.console.warn('[HyperBlendWebGLDrawer] PICASSO K>1, N>4 needs float FBOs (_picassoFloat2) — unavailable on this context; skipping kernel.');
                return false;
            }
            if (window.__hyperBenchEnabled) __bench.picassoKernelRuns++;
            var w = this._picassoFBOWidth, h = this._picassoFBOHeight;

            var chained = this._chainAllowed() && this._linearOutputReady;
            // Select the two input state texels (units 0 + 1). Explicit inputs
            // (the Mode-2 gathered texels) bypass the chained/raw selection.
            var inA, inB;
            if (explicitA && explicitB) {
                inA = explicitA;
                inB = explicitB;
            } else if (chained && this._linearFBOTextures[0] && this._linearFBOTextures[1]) {
                inA = this._linearFBOTextures[0];   // Linear ch0..3
                inB = this._linearFBOTextures[1];   // Linear ch4..7
            } else {
                inA = this._layerFBOTextures[0];    // raw ch0..3
                inB = this._layerFBOTextures[1];    // raw ch4..7
            }
            if (!inA || !inB) return false;

            // Bind a {plain|fused} block program for ONE output texel, feeding
            // (srcA,srcB) on units 0,1 and the (Paa,Pab) blocks for that texel.
            var self = this;
            function pass(progInfo, srcA, srcB, Paa, Pab, dstFbo) {
                gl.useProgram(progInfo.program);
                gl.uniform1i(progInfo.uniforms.uSrcA, 0);
                gl.uniform1i(progInfo.uniforms.uSrcB, 1);
                gl.bindBuffer(gl.ARRAY_BUFFER, self._posBuffer);
                gl.enableVertexAttribArray(progInfo.attribs.aPosition);
                gl.vertexAttribPointer(progInfo.attribs.aPosition, 2, gl.FLOAT, false, 0, 0);
                gl.bindBuffer(gl.ARRAY_BUFFER, self._texBufferFBO);
                gl.enableVertexAttribArray(progInfo.attribs.aTexCoord);
                gl.vertexAttribPointer(progInfo.attribs.aTexCoord, 2, gl.FLOAT, false, 0, 0);
                gl.uniformMatrix4fv(progInfo.uniforms.uPaa, false, Paa);
                gl.uniformMatrix4fv(progInfo.uniforms.uPab, false, Pab);
                gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, srcA);
                gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, srcB);
                gl.bindFramebuffer(gl.FRAMEBUFFER, dstFbo);
                gl.viewport(0, 0, w, h);
                gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
                if (window.__hyperBenchEnabled) __bench.picassoPassCount++;
            }

            var srcA = inA, srcB = inB;
            // Mid iterations (k < K-1): plain kernel, 4-FBO ping-pong.
            // src{A,B} and dst{A,B} must be 4 DISTINCT float FBOs (off-diagonal
            // blocks couple the two output texels; cannot overwrite src before
            // both dst computed). Ping index alternates per iteration.
            var ping = 0;
            for (var k = 0; k < this._picassoK - 1; k++) {
                var dstA = this._picassoFloat2.A[ping];
                var dstB = this._picassoFloat2.B[ping];
                var b = this._picassoTransposed8[k];
                pass(this._picassoBlockPlain, srcA, srcB, b.AA, b.AB, dstA.fbo);
                pass(this._picassoBlockPlain, srcA, srcB, b.BA, b.BB, dstB.fbo);
                srcA = dstA.tex; srcB = dstB.tex;
                ping = 1 - ping;
            }
            // Final iteration (k===K-1; sole pass when K=1): fused-cast to uint8.
            var bf = this._picassoTransposed8[this._picassoK - 1];
            pass(this._picassoBlockFused, srcA, srcB, bf.AA, bf.AB, this._picassoOut2[0].fbo);
            pass(this._picassoBlockFused, srcA, srcB, bf.BA, bf.BB, this._picassoOut2[1].fbo);

            gl.bindFramebuffer(gl.FRAMEBUFFER, null);
            // Rebind both output texels to units 0+1 (the Mode-3 consumer; units
            // 2,3 keep their earlier bindings, ch8..15 disabled in Pass 1). Mode 2
            // re-binds all four units itself in the scatter that follows.
            gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this._picassoOut2[0].tex);
            gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, this._picassoOut2[1].tex);
            return true;
        }

        // ---- Internal: rebind cached PICASSO Out textures to units 0..3 ----
        // CHAINED (Mode 3) route only: Mode 2 binds its scattered Out[l] through
        // _bindPassOneUnits. The frozen _runPicassoKernel still calls this with
        // chained=false at the end of a Mode-2 run (on the swapped single-layer
        // job); that binding is transient — the scatter rebinds all four units.
        // Extracted from _runPicassoKernel. On cached fast-path frames
        // the kernel is skipped but the fast path rebinds the RAW layer FBO
        // textures to units 0..3 — those must be overridden by the cached PICASSO
        // output textures, so this runs at the same draw() slot as the kernel.
        // Absent layers keep their cleared raw FBO texture bound from the earlier
        // composite path (no rebind here). Same guards as the kernel's loop.
        //
        // When `chained` (Mode-3 chained PICASSO), only unit 0 is
        // rebound to _picassoTex_Out[0]. Unit-0 rebind is MANDATORY — the kernel
        // (and this rebind on cached frames) clobbers TEXTURE0. Units 1..3 are
        // deliberately LEFT bound to the RAW layer FBO textures that both the
        // full path (composite → bind units 0..3) and the fast path rebind every
        // single frame before the PICASSO stage; _runLinearPass's exit contract
        // also preserves units 1..3. This is SAFE because in Mode 3 the kernel
        // skips layers 1..3 (their Out textures are never written / are stale),
        // and HyperBlend Pass 1 has ch4..15 disabled — so units 1..3 contents
        // do not reach the tone-mapped sum. The cached-path caller must pass the
        // same `chained` value the kernel last ran with so Out[1..3] (which are
        // stale under chained) are never bound.
        _rebindPicassoOutputs(activeLayers, chained) {
            var gl = this._gl;
            if (!gl) return;
            if (this._picassoN > 4 && chained) {
                // N>4 chained: the 2 output texels live in _picassoOut2 (units 0+1).
                if (this._picassoOut2 && this._picassoOut2[0] && this._picassoOut2[1]) {
                    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this._picassoOut2[0].tex);
                    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, this._picassoOut2[1].tex);
                }
                return;
            }
            // ---- N≤4 path (UNCHANGED) ----
            for (var bi = 0; bi < activeLayers.length; bi++) {
                if (!activeLayers[bi] || bi >= this._picassoTex_Out.length) continue;
                // In chained Mode 3 only unit 0 is meaningful; units
                // 1..3 keep the raw layer FBO textures bound earlier this frame.
                if (chained && bi > 0) break;
                if (!this._picassoTex_Out[bi]) continue;
                gl.activeTexture(gl.TEXTURE0 + bi);
                gl.bindTexture(gl.TEXTURE_2D, this._picassoTex_Out[bi]);
            }
        }

        // =====================================================================
        //  PICASSO MODE-2 GATHER / SCATTER (public issue #26)
        //  In Mode 2 the N×N matrix applies to the ENABLED channels: matrix
        //  index j = the j-th enabled channel in ascending internal index (the
        //  worker's buildRoute1Stack order). The GPU gathers those channels into
        //  1 (N<=4) or 2 (N 5..8) texels, runs the unchanged frozen kernel on
        //  them, and scatters output j back to channel en[j]'s lane. If the
        //  enabled count differs from N (direct API callers only — the host
        //  refuses that at Apply), the first N enabled channels are used and
        //  missing inputs are 0 (warned once per mask).
        // =====================================================================

        // ---- Internal: pure lane-select matrices for the gather/scatter passes ----
        // No `this`, no GL (tests/test_picasso_lane_select.mjs extracts the body).
        // enabledIdx: ascending 0-based internal channel ids; only the first N used.
        // Returns gather[T][4] and scatter[4][2] GL column-major mat4 uniforms
        // (entry (row r, col c) at index c*4 + r), T = N > 4 ? 2 : 1:
        //   gather[t][l](r, c)  = 1 iff j = 4t+r < en.length and en[j] = 4l+c
        //   scatter[l][s](c, r) = 1 iff j = 4s+r < en.length and en[j] = 4l+c
        _picassoLaneSelect(enabledIdx, N) {
            var en = enabledIdx.slice(0, N);
            var T = N > 4 ? 2 : 1;
            var gather = [];
            var scatter = [];
            var t, l, j;
            for (t = 0; t < T; t++) {
                var gt = [];
                for (l = 0; l < 4; l++) gt.push(new Float32Array(16));
                gather.push(gt);
            }
            for (l = 0; l < 4; l++) scatter.push([new Float32Array(16), new Float32Array(16)]);
            for (j = 0; j < en.length; j++) {
                var ch = en[j];
                if (!(ch >= 0 && ch < 16)) continue;
                var layer = ch >> 2;
                var lane = ch & 3;
                var tex = j >> 2;
                var row = j & 3;
                if (tex >= T) continue;
                gather[tex][layer][lane * 4 + row] = 1;
                scatter[layer][tex][row * 4 + lane] = 1;
            }
            return { gather: gather, scatter: scatter };
        }

        // ---- Internal: lazy 1x1 zero texture (absent pass-one / select slots) ----
        // Absent layer slots bind this instead of a raw layer FBO whose stale
        // contents could leak (A6'). Restores the active unit's binding.
        _ensurePicassoZeroTex() {
            var gl = this._gl;
            if (!gl) return null;
            if (this._picassoZeroTex) return this._picassoZeroTex;
            var prevTex = gl.getParameter(gl.TEXTURE_BINDING_2D);
            var tex = gl.createTexture();
            gl.bindTexture(gl.TEXTURE_2D, tex);
            gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(4));
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
            gl.bindTexture(gl.TEXTURE_2D, prevTex);
            this._picassoZeroTex = tex;
            return tex;
        }

        // ---- Internal: bind all four Pass-1 layer units (Mode 2 / Linear-off) ----
        // u = 0..3: a PRESENT layer (activeLayers[u]) binds its PICASSO Out
        // texture when useOut, else its raw layer FBO texture; an ABSENT slot
        // binds the 1x1 zero texture. Returns false when useOut and a present
        // layer has no Out texture (the caller treats that as a stage failure;
        // the raw texture is bound meanwhile so the GL state stays valid).
        _bindPassOneUnits(activeLayers, useOut) {
            var gl = this._gl;
            if (!gl) return false;
            var zero = this._ensurePicassoZeroTex();
            var complete = true;
            for (var u = 0; u < 4; u++) {
                var present = !!(activeLayers && activeLayers[u]);
                var tex = null;
                if (present && useOut) {
                    tex = this._picassoTex_Out[u] || null;
                    if (!tex) complete = false;
                }
                if (!tex) tex = present ? (this._layerFBOTextures[u] || zero) : zero;
                gl.activeTexture(gl.TEXTURE0 + u);
                gl.bindTexture(gl.TEXTURE_2D, tex);
            }
            return complete;
        }

        // ---- Internal: Pass-1 units when PICASSO is engaged but its Mode-3 route
        //      is unavailable this frame (R6). Mirrors the Mode-1 swap in draw(),
        //      which is gated on !_picassoActive and so never runs here: unit 0 =
        //      Linear outputs 0..3, unit 1 = outputs 4..7 when M > 4, the rest the
        //      raw layer textures (zero texture for absent slots). ----
        _bindLinearOutputsForPassOne(activeLayers) {
            var gl = this._gl;
            if (!gl) return;
            var zero = this._ensurePicassoZeroTex();
            for (var u = 0; u < 4; u++) {
                var tex;
                if (u === 0) {
                    tex = this._linearFBOTextures[0] || zero;
                } else if (u === 1 && this._numOutputs > 4) {
                    tex = this._linearFBOTextures[1] || zero;
                } else {
                    tex = (activeLayers && activeLayers[u]) ? (this._layerFBOTextures[u] || zero) : zero;
                }
                gl.activeTexture(gl.TEXTURE0 + u);
                gl.bindTexture(gl.TEXTURE_2D, tex);
            }
        }

        // ---- Internal: does the Mode-3 chain have every target it writes/reads? ----
        // The frozen kernel returns true even when it skipped every layer, so the
        // write preconditions are checked here (A9'): N<=4 needs layer 0 present
        // with its raw and Out targets plus Linear output 0; N>4 needs both Linear
        // output texels (else the wide kernel silently reads raw layers) and Out2.
        _picassoChainOutputsReady(activeLayers) {
            if (!this._linearFBOTextures[0]) return false;
            if (this._picassoN > 4) {
                return !!(this._linearFBOTextures[1] && this._picassoOut2 &&
                          this._picassoOut2[0] && this._picassoOut2[1]);
            }
            return !!(activeLayers && activeLayers[0] && this._layerFBOTextures[0] &&
                      this._picassoFBO_Out[0] && this._picassoTex_Out[0] &&
                      this._picassoFBO_A && this._picassoFBO_B);
        }

        // ---- Internal: deferred redraw for the stale-Linear retry (R5) ----
        // A forceRedraw() issued inside draw() is lost (OSD clears forceRedraw
        // and recomputes needsDraw right after drawer.draw), so kick the next
        // frame from a rAF/timeout instead. Bounded to 60 consecutive frames,
        // then one warning; re-armed by the next state change.
        _scheduleLinearRetry() {
            if (this._linearRetryFrames >= 60) {
                if (!this._linearRetryWarned) {
                    this._linearRetryWarned = true;
                    $.console.warn('[HyperBlendWebGLDrawer] Linear output still not produced after 60 retry frames; Mode-3 PICASSO waits for the next state change.');
                }
                return;
            }
            this._linearRetryFrames++;
            var self = this;
            var kick = function () {
                if (!self._contextLost && self.viewer && typeof self.viewer.forceRedraw === 'function') {
                    self.viewer.forceRedraw();
                }
            };
            if (typeof window.requestAnimationFrame === 'function') {
                window.requestAnimationFrame(kick);
            } else {
                setTimeout(kick, 16);
            }
        }

        // ---- Internal: edge-triggered stage-failure report (E17 / R2) ----
        // Calls the optional host callback once per failure transition, never on
        // context loss (draw() returns before the stage while the context is lost).
        // kind: 'alloc' | 'unsupported' | 'kernel', plus 'orphan' when a Mode-3
        // matrix lost its Linear stage (C3 — the host ends the engagement).
        _reportPicassoFailure(kind) {
            if (!kind || kind === this._picassoFailKind) return;
            this._picassoFailKind = kind;
            if (kind === 'alloc' || kind === 'unsupported') {
                $.console.warn('[HyperBlendWebGLDrawer] PICASSO resources unavailable (' + kind + ') — skipping kernel.');
            }
            if (typeof this._onPicassoStateChange === 'function') {
                try {
                    this._onPicassoStateChange(kind);
                } catch (e) {
                    $.console.error('[HyperBlendWebGLDrawer] _onPicassoStateChange threw:', e);
                }
            }
        }

        // ---- Internal: the single PICASSO failure exit (A7') ----
        // Default framebuffer, canvas viewport, valid non-target textures on all
        // four Pass-1 units, stage unready and unpublished. The chain route falls
        // back to the Linear output (R6) rather than raw lanes, which mean nothing
        // in Mode 3.
        _picassoStageFailed(activeLayers, route, kind) {
            var gl = this._gl;
            if (gl) {
                gl.bindFramebuffer(gl.FRAMEBUFFER, null);
                gl.viewport(0, 0, this.canvas.width, this.canvas.height);
            }
            if (route === 'chain' && this._unmixEnabled) {
                this._bindLinearOutputsForPassOne(activeLayers);
            } else {
                this._bindPassOneUnits(activeLayers, false);
            }
            this._picassoOutputReady = false;
            this._picassoGatherKey = null;
            this._picassoChainLinKey = null;
            this._reportPicassoFailure(kind);
        }

        // ---- Internal: one PICASSO recompute attempt (ensure -> run) ----
        // Wraps ensure, gather, kernel and scatter (std) or the chained kernel in
        // one failure exit. A throw is caught and logged, not rethrown: an
        // exception escaping draw() ends OSD's render loop (updateMulti only
        // reschedules after updateOnce returns). The next draw retries: any redraw
        // (pan, zoom, a config change) re-enters this stage while the output is
        // not ready. No retry is self-scheduled for a failure kept engaged.
        _runPicassoStage(activeLayers, route, key, w, h) {
            this._picassoOutputReady = false;
            this._picassoGatherKey = null;
            var ran = false;
            var fail = null;
            try {
                if (!this._ensurePicassoResources(w, h)) {
                    fail = (this._picassoSupported === false) ? 'unsupported' : 'alloc';
                } else if (route === 'std') {
                    var sr = this._runPicassoStandalone(activeLayers);
                    ran = sr === true;
                    // A missing Mode-2 target is a resource failure ('alloc', the
                    // host ends the engagement); a false from the kernel is 'kernel'.
                    if (!ran) fail = (sr === 'alloc') ? 'alloc' : 'kernel';
                } else if (!this._picassoChainOutputsReady(activeLayers)) {
                    fail = 'alloc';
                } else {
                    ran = this._runPicassoKernel(activeLayers) === true;
                    if (!ran) fail = 'kernel';
                }
            } catch (e) {
                ran = false;
                fail = 'kernel';
                $.console.error('[HyperBlendWebGLDrawer] PICASSO stage threw; showing the unprocessed input this frame:', e);
            }
            if (!ran) {
                this._picassoStageFailed(activeLayers, route, fail || 'kernel');
                return false;
            }
            this._picassoOutputReady = true;
            this._picassoGatherKey = key;
            this._picassoChainLinKey = (route === 'chain') ? this._linearProducedKey : null;
            this._picassoFailKind = null;
            return true;
        }

        // ---- Internal: lazily link the select program and size the 2 Sel targets ----
        // Sel = 2 uint8 NEAREST {fbo, tex} pairs at the PICASSO FBO size:
        //   N<=4: Sel[0] = gathered input, Sel[1] = kernel output (scatter source).
        //   N>4 : Sel[0], Sel[1] = the two gathered input texels (output -> Out2).
        // Saves/restores TEXTURE_BINDING_2D (active unit) and FRAMEBUFFER_BINDING.
        _ensurePicassoSelect(w, h) {
            var gl = this._gl;
            if (!gl || w <= 0 || h <= 0) return false;
            if (!this._picassoSelectProgram) {
                var vs = this._compileShader(gl, gl.VERTEX_SHADER, VERTEX_SHADER_SRC);
                var fs = this._compileShader(gl, gl.FRAGMENT_SHADER, PICASSO_SELECT_SRC);
                if (!vs || !fs) {
                    if (vs) gl.deleteShader(vs);
                    if (fs) gl.deleteShader(fs);
                    $.console.error('[HyperBlendWebGLDrawer] PICASSO select shader compilation failed');
                    return false;
                }
                var prog = gl.createProgram();
                gl.attachShader(prog, vs);
                gl.attachShader(prog, fs);
                gl.linkProgram(prog);
                gl.deleteShader(vs);
                gl.deleteShader(fs);
                if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
                    $.console.error('[HyperBlendWebGLDrawer] PICASSO select program link failed:', gl.getProgramInfoLog(prog));
                    gl.deleteProgram(prog);
                    return false;
                }
                var info = {
                    program: prog,
                    uniforms: {
                        uS: [gl.getUniformLocation(prog, 'uS0'), gl.getUniformLocation(prog, 'uS1'),
                             gl.getUniformLocation(prog, 'uS2'), gl.getUniformLocation(prog, 'uS3')],
                        uG: [gl.getUniformLocation(prog, 'uG0'), gl.getUniformLocation(prog, 'uG1'),
                             gl.getUniformLocation(prog, 'uG2'), gl.getUniformLocation(prog, 'uG3')]
                    },
                    attribs: {
                        aPosition: gl.getAttribLocation(prog, 'aPosition'),
                        aTexCoord: gl.getAttribLocation(prog, 'aTexCoord')
                    }
                };
                // Static sampler bindings: uS0..3 -> units 0..3.
                gl.useProgram(prog);
                for (var su = 0; su < 4; su++) gl.uniform1i(info.uniforms.uS[su], su);
                this._picassoSelectProgram = prog;
                this._picassoSelectInfo = info;
            }
            if (this._picassoSel && this._picassoSelW === w && this._picassoSelH === h) return true;
            var prevTex = gl.getParameter(gl.TEXTURE_BINDING_2D);
            var prevFbo = gl.getParameter(gl.FRAMEBUFFER_BINDING);
            this._freePicassoSel();
            var created = { textures: [], framebuffers: [] };
            var a = this._allocTexelFBO(created, w, h, gl.UNSIGNED_BYTE, gl.NEAREST);
            var b = this._allocTexelFBO(created, w, h, gl.UNSIGNED_BYTE, gl.NEAREST);
            var ok = a.ok && b.ok;
            if (ok) {
                this._picassoSel = [{ fbo: a.fbo, tex: a.tex }, { fbo: b.fbo, tex: b.tex }];
                this._picassoSelW = w;
                this._picassoSelH = h;
            } else {
                for (var fi = 0; fi < created.framebuffers.length; fi++) gl.deleteFramebuffer(created.framebuffers[fi]);
                for (var ti = 0; ti < created.textures.length; ti++) gl.deleteTexture(created.textures[ti]);
                $.console.error('[HyperBlendWebGLDrawer] PICASSO select targets incomplete — Mode-2 PICASSO will not run.');
            }
            gl.bindFramebuffer(gl.FRAMEBUFFER, prevFbo);
            gl.bindTexture(gl.TEXTURE_2D, prevTex);
            return ok;
        }

        // ---- Internal: delete the 2 Sel pairs (program kept) ----
        _freePicassoSel() {
            var gl = this._gl;
            if (gl && this._picassoSel) {
                for (var i = 0; i < this._picassoSel.length; i++) {
                    if (this._picassoSel[i].fbo) gl.deleteFramebuffer(this._picassoSel[i].fbo);
                    if (this._picassoSel[i].tex) gl.deleteTexture(this._picassoSel[i].tex);
                }
            }
            this._picassoSel = null;
            this._picassoSelW = 0;
            this._picassoSelH = 0;
        }

        // ---- Internal: one select pass: dst = sum_k mats[k] * texel(srcTexes[k]) ----
        // Binds all four units on every call. Callers guarantee no source is
        // the destination's texture (A13'); absent sources are the zero texture
        // with an all-zero matrix.
        _picassoSelectPass(srcTexes, mats, dstFbo, w, h) {
            var gl = this._gl;
            var info = this._picassoSelectInfo;
            gl.useProgram(info.program);
            gl.bindBuffer(gl.ARRAY_BUFFER, this._posBuffer);
            gl.enableVertexAttribArray(info.attribs.aPosition);
            gl.vertexAttribPointer(info.attribs.aPosition, 2, gl.FLOAT, false, 0, 0);
            gl.bindBuffer(gl.ARRAY_BUFFER, this._texBufferFBO);
            gl.enableVertexAttribArray(info.attribs.aTexCoord);
            gl.vertexAttribPointer(info.attribs.aTexCoord, 2, gl.FLOAT, false, 0, 0);
            for (var k = 0; k < 4; k++) {
                gl.activeTexture(gl.TEXTURE0 + k);
                gl.bindTexture(gl.TEXTURE_2D, srcTexes[k]);
                gl.uniformMatrix4fv(info.uniforms.uG[k], false, mats[k]);
            }
            gl.bindFramebuffer(gl.FRAMEBUFFER, dstFbo);
            gl.viewport(0, 0, w, h);
            gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
            if (window.__hyperBenchEnabled) __bench.picassoPassCount++;
        }

        // ---- Internal: Mode-2 gather -> frozen kernel -> scatter ----
        // Returns true only when the whole pipeline ran and every present
        // layer's Out[l] was written. Never publishes _picassoGatherKey (draw()
        // owns publication). Returns 'alloc' when a target or program it needs is
        // missing, false when the kernel itself declined. On either, or on a
        // throw, the caller runs the A7' failure exit.
        _runPicassoStandalone(activeLayers) {
            var gl = this._gl;
            if (!gl) return false;
            if (!this._picassoFBOsAllocated || !this._picassoProgram || !this._picassoKernelCastProgram) return 'alloc';
            var N = this._picassoN;
            if (N > 4) {
                if (!this._picassoOut2 || !this._picassoOut2[0] || !this._picassoOut2[1]) return 'alloc';
            } else if (!this._picassoFBO_A || !this._picassoFBO_B || !this._picassoTransposed || this._picassoK <= 0) {
                // The frozen kernel would silently skip its only layer and still return true.
                return 'alloc';
            }
            var w = this._picassoFBOWidth;
            var h = this._picassoFBOHeight;
            if (!this._ensurePicassoSelect(w, h)) return 'alloc';
            var zero = this._ensurePicassoZeroTex();
            if (!zero) return 'alloc';
            // Every present layer needs its Out target before anything is written.
            var nL0 = Math.min(activeLayers.length, 4);
            for (var ol = 0; ol < nL0; ol++) {
                if (activeLayers[ol] && (ol >= this._picassoFBO_Out.length || !this._picassoFBO_Out[ol] || !this._picassoTex_Out[ol])) {
                    return 'alloc';  // A6': a present layer without an Out target
                }
            }

            var mask = this._picassoEnabledMask();
            var en = [];
            for (var i = 0; i < 16; i++) if ((mask >> i) & 1) en.push(i);
            if (en.length !== N && mask !== this._picassoMaskWarned) {
                this._picassoMaskWarned = mask;
                $.console.warn('[HyperBlendWebGLDrawer] PICASSO: ' + N + ' matrix channels vs ' + en.length +
                    ' enabled channels; using the first ' + N + ' enabled, missing inputs = 0.');
            }
            var sel = this._picassoLaneSelect(en, N);
            var Z = new Float32Array(16);
            var sel0 = this._picassoSel[0];
            var sel1 = this._picassoSel[1];

            // GATHER: units 0..3 = the raw layer textures (zero texture + zero
            // matrix for absent layers); targets are Sel textures, never sampled here.
            var srcs = [];
            var present = [];
            for (var l = 0; l < 4; l++) {
                present[l] = !!(activeLayers[l] && this._layerFBOTextures[l]);
                srcs[l] = present[l] ? this._layerFBOTextures[l] : zero;
            }
            for (var t = 0; t < sel.gather.length; t++) {
                var g = sel.gather[t];
                this._picassoSelectPass(srcs,
                    [present[0] ? g[0] : Z, present[1] ? g[1] : Z, present[2] ? g[2] : Z, present[3] ? g[3] : Z],
                    this._picassoSel[t].fbo, w, h);
            }

            // KERNEL (unchanged frozen code).
            var ran;
            var stage;
            if (N > 4) {
                ran = this._runPicassoKernelWide(activeLayers, sel0.tex, sel1.tex);
                stage = [this._picassoOut2[0].tex, this._picassoOut2[1].tex];
            } else {
                // Present the gathered texel as the kernel's only layer: input
                // Sel[0], output Sel[1]. Restored by reference in finally.
                var savedTex = this._layerFBOTextures;
                var savedOut = this._picassoFBO_Out;
                this._layerFBOTextures = [sel0.tex];
                this._picassoFBO_Out = [sel1.fbo];
                try {
                    ran = this._runPicassoKernel([true]);
                } finally {
                    this._layerFBOTextures = savedTex;
                    this._picassoFBO_Out = savedOut;
                }
                stage = [sel1.tex];
            }
            if (!ran) return false;

            // SCATTER: output lane j -> lane en[j] of layer en[j]>>2; lanes of
            // non-enabled channels are written 0. Units 0..3 are rebound here
            // (the kernel tail bound a real Out texture to unit 0).
            var s1 = stage.length > 1 ? stage[1] : zero;
            var nL = Math.min(activeLayers.length, 4);
            for (var sl = 0; sl < nL; sl++) {
                if (!activeLayers[sl]) continue;
                if (sl >= this._picassoFBO_Out.length || !this._picassoFBO_Out[sl] || !this._picassoTex_Out[sl]) {
                    return 'alloc';  // checked above; kept so a mid-run loss still fails
                }
                var sc = sel.scatter[sl];
                this._picassoSelectPass([stage[0], s1, zero, zero],
                    [sc[0], stage.length > 1 ? sc[1] : Z, Z, Z],
                    this._picassoFBO_Out[sl], w, h);
            }
            gl.bindFramebuffer(gl.FRAMEBUFFER, null);
            gl.viewport(0, 0, this.canvas.width, this.canvas.height);
            return this._bindPassOneUnits(activeLayers, true);
        }

        // ---- Internal: pad a native N×N (N≤4) row-major matrix into the 4×4
        //      column-major GL uniform the RGBA-packed kernel expects. ----
        // The used N×N block is transposed (row-major → GL column-major) and scaled;
        // the unused i≥N diagonal is set to identity (1.0, NOT scaled) so the unused
        // RGBA lanes pass through unchanged. Off-block entries stay 0, so the used
        // output lanes depend only on the used input lanes — the N×N math is exact
        // and unused lanes are inert (never read downstream).
        _picassoPadTransposeAndScale(rowMajor, N, scale) {
            var out = new Float32Array(16);
            for (var d = N; d < 4; d++) {
                out[d * 4 + d] = 1.0;   // identity passthrough on unused lanes
            }
            for (var i = 0; i < N; i++) {
                for (var j = 0; j < N; j++) {
                    out[j * 4 + i] = rowMajor[i * N + j] * scale;
                }
            }
            return out;
        }

        // ---- Internal: pad a native N×N (5≤N≤8) row-major matrix into the four
        //      4×4 column-major mat4 blocks the 2-texel kernel expects. ----
        // Builds a logical 8×8 (used N×N block top-left, identity on the i≥N
        // diagonal so unused lanes pass through, zeros off-block), then slices
        // it into AA/AB/BA/BB and transposes each row-major 4×4 -> GL col-major,
        // scaling the USED entries by `scale` (×255 on iter-0). The identity-pad
        // diagonal is set to 1.0 and NOT scaled (mirrors _picassoPadTransposeAndScale
        // L2824–2826). Padded lanes (index ≥ N) only ever feed disabled HyperBlend
        // channels (guaranteed by _numOutputs===_picassoN), so their inert value
        // never reaches the tone-mapped sum. Returns {AA, AB, BA, BB}, each
        // Float32Array(16) col-major. N=8 has no identity pad. Clean-room: standard
        // block partition of an 8×8 — derived from the algorithm alone.
        _picassoPadTransposeAndScale8(rowMajor, N, scale) {
            // 1. Build logical 8×8 row-major.
            var M8 = new Float32Array(64);
            for (var d = N; d < 8; d++) {
                M8[d * 8 + d] = 1.0;                 // identity passthrough (unscaled)
            }
            for (var i = 0; i < N; i++) {
                for (var j = 0; j < N; j++) {
                    M8[i * 8 + j] = rowMajor[i * N + j] * scale;
                }
            }
            // 2. Slice into four 4×4 blocks and transpose each to col-major.
            //    block(rBase,cBase)[colMajor j*4+i] = M8[(rBase+i)*8 + (cBase+j)]
            function block(rBase, cBase) {
                var out = new Float32Array(16);
                for (var ii = 0; ii < 4; ii++) {
                    for (var jj = 0; jj < 4; jj++) {
                        out[jj * 4 + ii] = M8[(rBase + ii) * 8 + (cBase + jj)];
                    }
                }
                return out;
            }
            return {
                AA: block(0, 0), AB: block(0, 4),
                BA: block(4, 0), BB: block(4, 4)
            };
        }

        // ---- Internal: CPU reference kernel (used by self-check 7) ----
        // CPU port of the PICASSO kernel.
        _picassoCPUKernel(pixel, mpInfo) {
            var N = mpInfo.N, K = mpInfo.K, P = mpInfo.P;
            var v = new Float32Array(N), w = new Float32Array(N);
            for (var c = 0; c < N; c++) v[c] = pixel[c];
            for (var k = 0; k < K; k++) {
                var Pk = P[k];
                for (var i = 0; i < N; i++) {
                    var acc = 0.0;
                    var rowOff = i * N;
                    for (var j = 0; j < N; j++) acc += Pk[rowOff + j] * v[j];
                    w[i] = acc < 0.0 ? 0.0 : acc;
                }
                for (var c2 = 0; c2 < N; c2++) v[c2] = w[c2];
            }
            var out = new Uint8Array(N);
            for (var c3 = 0; c3 < N; c3++) {
                var r = v[c3];
                if (r < 0) r = 0; else if (r > 255) r = 255;
                out[c3] = Math.round(r) | 0;
            }
            return out;
        }

        // =====================================================================
        //  LINEAR PRE-BLEND STAGE
        //  _chainAllowed         — Mode 3 dim-contract predicate (used by
        //                          _runPicassoKernel / _runPicassoKernelWide for
        //                          source-tex selection and by draw()'s route).
        //  _ensureLinearResources — lazy-allocates programs + FBOs.
        //  _buildLinearProgram    — compile/link one specialized variant.
        //  _initLinearProgram     — build variant A (outputs 0..3).
        //  _initLinearProgramB    — build variant B (outputs 4..7, lazy).
        //  _resizeLinearFBOs      — re-allocate FBO textures on canvas resize.
        //  _runLinearPass         — writes M abundance outputs into
        //                           _linearFBOTextures[0..1] (uint8 RGBA).
        // =====================================================================

        /**
         * Mode 3 chain-allowed predicate.
         * Returns true iff Linear→PICASSO chain may execute on the next draw.
         *
         * Consumers: _runPicassoKernel's initial source-tex switch,
         * _runPicassoKernelWide's input-texel selection, draw()'s PICASSO route
         * ('chain' vs null), getPicassoConfig's mode label and self-checks 6/7.
         * Also: throw text + self-check 6 rephrasing, HTML status
         * branches. Document inline so a future reader can find the contract.
         *
         * PICASSO supports N in 2..8 (see updatePicassoConfig): N≤4 uses the
         * single-RGBA-texel kernel, N=5..8 the 2-RGBA-texel wide kernel. The
         * numOutputs === _picassoN equality holds for every N and is the Mode-3
         * dimension contract. The equality is design,
         * not coincidence.
         *
         * DEPENDENCY (N≤4 ONLY): the Mode-3 layer-skip optimization in
         * _runPicassoKernel (skip li>0) and the unit-0-only rebind in
         * _rebindPicassoOutputs BOTH rely on the N≤4 implication that only layer
         * 0's PICASSO output (ch0..3) feeds enabled HyperBlend channels; layers
         * 1..3 produce ch4..15 which are disabled. The N>4 wide path is SEPARATE:
         * _runPicassoKernelWide has NO li loop — it reads input texels 0+1 and
         * writes both output texels into _picassoOut2[0]/[1] (ch0..7), rebound to
         * units 0+1 (so ch4..7 ARE enabled there). The N≤4 skip conditions do not
         * apply to the wide path and are not reached when _picassoN > 4.
         */
        _chainAllowed() {
            // A matrix check could be phrased as `_unmixMatrix != null`.
            // In this codebase _unmixMatrix is a pre-allocated Float32Array(128)
            // that is never reset to null; instead, disable paths zero it and
            // set _numOutputs to 0, so checking numOutputs > 0 is the practical
            // equivalent of "a valid Linear matrix is loaded".
            return !!(this._unmixEnabled
                   && this._picassoActive
                   && this._unmixMatrix
                   && this._numOutputs > 0
                   && this._numOutputs === this._picassoN);
        }

        // ---- Internal: lazy-create Linear pre-blend program + FBOs ----
        _ensureLinearResources(w, h) {
            var gl = this._gl;
            if (!gl) return false;
            if (!this._linearProgram) {
                this._initLinearProgram();
                if (!this._linearProgram) return false;
            }
            // Variant B (outputs 4..7) is compiled lazily on the first M > 4 use.
            if (this._numOutputs > 4 && !this._linearProgramB) {
                this._initLinearProgramB();
                if (!this._linearProgramB) return false;
            }
            // Grow when index 1 is needed (M>4) but not yet allocated
            // — _resizeLinearFBOs now leaves index 1 null for M<=4.
            if (!this._linearFBOs[0] || w !== this._linearFBOWidth_pre || h !== this._linearFBOHeight_pre
                || (this._numOutputs > 4 && !this._linearFBOs[1])) {
                this._resizeLinearFBOs(w, h);
            }
            return !!this._linearFBOs[0];
        }

        // ---- Internal: lazy-(re)create PICASSO programs + FBOs on demand ----
        // Mirrors _ensureLinearResources. Critical for context-restore recovery:
        // the restore handler sets _picassoSupported=null (extension objects are
        // invalidated by context loss), so re-run _probePicassoExtensions() when
        // null BEFORE _createPicassoFBOs — otherwise the FLOAT FBO is incomplete
        // and _createPicassoFBOs sets _picassoSupported=false + _picassoActive=false
        // permanently, disabling PICASSO on capable hardware. The re-probe also
        // refreshes _picassoIsWebGL2 / _picassoFloatInternalFmt (WebGL1-vs-2 ext
        // naming + RGBA32F internal-format differences).
        _ensurePicassoResources(w, h) {
            var gl = this._gl;
            if (!gl) return false;
            if (w <= 0 || h <= 0) return false;
            if (this._picassoSupported === null) {
                this._probePicassoExtensions();
            }
            if (this._picassoSupported === false) return false;
            if (!this._picassoProgram || !this._picassoKernelCastProgram) {
                this._initPicassoPrograms();
                if (!this._picassoProgram || !this._picassoKernelCastProgram) return false;
            }
            if (!this._picassoFBOsAllocated) {
                this._createPicassoFBOs(w, h);
            } else {
                this._resizePicassoFBOs(w, h);
            }
            // Wide-path (N>4 / K>1) FBO sets are allocated lazily — no-op when
            // _createPicassoFBOs already built them (or they are not needed).
            this._ensureWidePicassoFBOs(w, h);
            return !!this._picassoFBOsAllocated;
        }

        // ---- Internal: compile/link one specialized Linear pre-blend program ----
        // Shared by both variants. Returns {program, uniforms, attribs} on
        // success or null on failure. Sets static sampler bindings uLayer0..3 →
        // units 0..3 at link time (per-program state — must run for BOTH
        // variants, item (b)).
        _buildLinearProgram(outputBase) {
            var gl = this._gl;
            if (!gl) return null;
            var vs = this._compileShader(gl, gl.VERTEX_SHADER, VERTEX_SHADER_SRC);
            var fs = this._compileShader(gl, gl.FRAGMENT_SHADER, buildLinearPassFragmentSrc(outputBase));
            if (!vs || !fs) {
                $.console.error('[HyperBlendWebGLDrawer] Linear pre-blend shader compilation failed (outputs ' + outputBase + '..' + (outputBase + 3) + ')');
                if (vs) gl.deleteShader(vs);
                if (fs) gl.deleteShader(fs);
                return null;
            }
            var prog = gl.createProgram();
            gl.attachShader(prog, vs);
            gl.attachShader(prog, fs);
            gl.linkProgram(prog);
            if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
                $.console.error('[HyperBlendWebGLDrawer] Linear pre-blend program link failed (outputs ' + outputBase + '..' + (outputBase + 3) + '):', gl.getProgramInfoLog(prog));
                gl.deleteShader(vs);
                gl.deleteShader(fs);
                gl.deleteProgram(prog);
                return null;
            }
            var uniforms = {
                uLayer0: gl.getUniformLocation(prog, 'uLayer0'),
                uLayer1: gl.getUniformLocation(prog, 'uLayer1'),
                uLayer2: gl.getUniformLocation(prog, 'uLayer2'),
                uLayer3: gl.getUniformLocation(prog, 'uLayer3'),
                uUnmixMatrix: gl.getUniformLocation(prog, 'uUnmixMatrix[0]')
            };
            var attribs = {
                aPosition: gl.getAttribLocation(prog, 'aPosition'),
                aTexCoord: gl.getAttribLocation(prog, 'aTexCoord')
            };
            // Static sampler bindings (units 0..3 match the raw layer FBO bindings)
            gl.useProgram(prog);
            gl.uniform1i(uniforms.uLayer0, 0);
            gl.uniform1i(uniforms.uLayer1, 1);
            gl.uniform1i(uniforms.uLayer2, 2);
            gl.uniform1i(uniforms.uLayer3, 3);
            gl.deleteShader(vs);
            gl.deleteShader(fs);
            return { program: prog, uniforms: uniforms, attribs: attribs };
        }

        // ---- Internal: compile/link the Linear pre-blend variant A (outputs 0..3) ----
        _initLinearProgram() {
            var built = this._buildLinearProgram(0);
            if (!built) return;
            this._linearProgram = built.program;
            this._linearUniforms = built.uniforms;
            this._linearAttribs = built.attribs;
            this._linearMatrixUploaded = false;
        }

        // ---- Internal: compile/link the Linear pre-blend variant B (outputs 4..7) ----
        // Lazily invoked on the first M > 4 use. Per item (c), B uploads the
        // matrix at the next _runLinearPass via its own matrixUploaded flag
        // (reset false here) — it does not depend on the global dirty flag.
        _initLinearProgramB() {
            var built = this._buildLinearProgram(4);
            if (!built) return;
            this._linearProgramB = built.program;
            this._linearUniformsB = built.uniforms;
            this._linearAttribsB = built.attribs;
            this._linearMatrixUploadedB = false;
        }

        // ---- Internal: (re)allocate the two RGBA8 Linear pre-blend FBOs ----
        // Two FBOs cover M ≤ 8: each carries 4 output components. For M ≤ 4
        // only [0] is allocated — [1] is deleted (and stays null) until a
        // later M > 4 regrows it. Each is an RGBA8 texture at canvas size
        // (16 MiB at 2048×2048; ~32 MiB with both) — small next to the
        // existing layer FBOs.
        _resizeLinearFBOs(w, h) {
            var gl = this._gl;
            if (!gl) return;
            if (w <= 0 || h <= 0) return;
            // This can run INSIDE draw() (via _ensureLinearResources in _runLinearPass,
            // e.g. the first M>4 Apply grows index 1, or a canvas resize) after the
            // raw layer textures were bound to units 0..3. bindTexture below acts on
            // whatever unit is active, so restore that unit's binding on exit -- a
            // bare bindTexture(null) unbinds a Linear input for this frame and the
            // stale result is then reused by fast-path frames.
            var prevTex = gl.getParameter(gl.TEXTURE_BINDING_2D);

            // Ensure the uint8 abundance handoff to
            // PICASSO is NOT alpha-premultiplied. The Linear FBO is rendered
            // to (not uploaded from external pixel data), so this only
            // affects any subsequent texImage2D calls — keep the pack/unpack
            // state defensive in case a later code path uploads into the
            // texture directly.
            gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);

            // FBO[1]/Texture[1] hold outputs 4..7 (variant B, Pass B).
            // When M<=4 Pass B is skipped and NO consumer reads index 1 (the
            // fast-path rebind is gated on _numOutputs>4), so don't allocate it.
            // A later matrix load with M>4 grows index 1 via _ensureLinearResources
            // / _runLinearPass's before-Pass-B check.
            for (var i = 0; i < 2; i++) {
                if (i === 1 && this._numOutputs <= 4) {
                    // A stale index 1 from a previous
                    // M>4 excursion is neither the new size nor size-trackable
                    // (width_pre belongs to index 0) — DELETE it so the
                    // existence-based grow checks stay correct and the VRAM is
                    // reclaimed. All consumers/destroy/restore are null-safe;
                    // M>4 re-grow recreates it at the CURRENT size via
                    // _ensureLinearResources / the Pass-B defensive grow.
                    if (this._linearFBOs[1]) {
                        gl.deleteFramebuffer(this._linearFBOs[1]);
                        this._linearFBOs[1] = null;
                    }
                    if (this._linearFBOTextures[1]) {
                        gl.deleteTexture(this._linearFBOTextures[1]);
                        this._linearFBOTextures[1] = null;
                    }
                    continue;
                }
                if (!this._linearFBOTextures[i]) {
                    this._linearFBOTextures[i] = gl.createTexture();
                }
                gl.bindTexture(gl.TEXTURE_2D, this._linearFBOTextures[i]);
                gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
                gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
                gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
                gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
                gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);

                if (!this._linearFBOs[i]) {
                    this._linearFBOs[i] = gl.createFramebuffer();
                }
                gl.bindFramebuffer(gl.FRAMEBUFFER, this._linearFBOs[i]);
                gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this._linearFBOTextures[i], 0);
                var status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
                if (status !== gl.FRAMEBUFFER_COMPLETE) {
                    $.console.error('[HyperBlendWebGLDrawer] Linear FBO ' + i + ' incomplete: 0x' + status.toString(16));
                }
            }
            gl.bindFramebuffer(gl.FRAMEBUFFER, null);
            gl.bindTexture(gl.TEXTURE_2D, prevTex);
            this._linearFBOWidth_pre = w;
            this._linearFBOHeight_pre = h;
        }

        // ---- Internal: free Linear stage FBOs on deactivate (O4) ----
        // Programs, matrix upload flags and the capability state stay (releasing
        // them would force a recompile/re-upload on re-engage; they are a few KB).
        // _ensureLinearResources lazy-recreates the targets on the next enable
        // (_resizeLinearFBOs creates missing handles), so no freed handle is ever
        // bound or read. destroy()'s null-guards cover the freed state.
        _freeLinearFBOs() {
            var gl = this._gl;
            if (gl) {
                for (var i = 0; i < 2; i++) {
                    if (this._linearFBOs[i]) gl.deleteFramebuffer(this._linearFBOs[i]);
                    if (this._linearFBOTextures[i]) gl.deleteTexture(this._linearFBOTextures[i]);
                }
            }
            this._linearFBOs = [null, null];
            this._linearFBOTextures = [null, null];
            this._linearFBOWidth_pre = 0;
            this._linearFBOHeight_pre = 0;
            this._linearOutputReady = false;
            this._linearProducedKey = null;
        }

        // ---- Internal: run the Linear pre-blend matrix multiply ----
        // Reads units 0..3 (raw layer FBOs as bound by the composite path or
        // FAST-PATH rebind), runs the 16×M pseudoinverse multiply once or
        // twice (once for M ≤ 4, twice for M > 4), and leaves the result in
        // _linearFBOTextures[0..1]. The caller (draw) then optionally rebinds
        // those textures to units 0/1 before HyperBlend Pass 1 runs.
        //
        // GL state on entry: assumes _layerFBOTextures[0..3] are bound to
        // units 0..3, current framebuffer is default (null), current program
        // is undefined. On exit: framebuffer rebound to default; the layer
        // textures stay bound to units 0..3 (caller may overwrite unit 0/1).
        _runLinearPass(w, h) {
            var gl = this._gl;
            if (!gl) return;
            if (!this._unmixEnabled || !this._unmixMatrix) return;
            if (!this._ensureLinearResources(w, h)) return;
            if (window.__hyperBenchEnabled) __bench.linearPassRuns++;

            // Dirty-gate the 128-float matrix upload (item (c)). When the matrix
            // data changed, both per-program copies are stale: reset their
            // upload flags and clear the global flag once. Each variant then
            // re-uploads only if its own copy is stale (the lazily-compiled B
            // starts with _linearMatrixUploadedB = false, so it uploads on its
            // first run regardless of the global flag's state).
            if (this._unmixMatrixDirty) {
                this._linearMatrixUploaded = false;
                this._linearMatrixUploadedB = false;
                this._unmixMatrixDirty = false;
            }

            // Pass A: outputs 0..3 → _linearFBOs[0]
            gl.useProgram(this._linearProgram);
            // Per-program attrib re-bind (item (b)): bind the static full-screen
            // quad shared with Pass 1 against THIS program's attrib locations.
            var aPos = this._linearAttribs.aPosition;
            var aTex = this._linearAttribs.aTexCoord;
            gl.bindBuffer(gl.ARRAY_BUFFER, this._posBuffer);
            gl.enableVertexAttribArray(aPos);
            gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 0, 0);
            gl.bindBuffer(gl.ARRAY_BUFFER, this._texBufferFBO);
            gl.enableVertexAttribArray(aTex);
            gl.vertexAttribPointer(aTex, 2, gl.FLOAT, false, 0, 0);
            if (!this._linearMatrixUploaded) {
                gl.uniform1fv(this._linearUniforms.uUnmixMatrix, this._unmixMatrix);
                this._linearMatrixUploaded = true;
            }
            gl.bindFramebuffer(gl.FRAMEBUFFER, this._linearFBOs[0]);
            gl.viewport(0, 0, w, h);
            gl.clearColor(0, 0, 0, 1);
            gl.clear(gl.COLOR_BUFFER_BIT);
            gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

            // Pass B: outputs 4..7 → _linearFBOs[1] (skip when M ≤ 4 to save
            // a draw call; the texture exists but doesn't need refreshing
            // because no consumer reads from it when numOutputs ≤ 4).
            // Defensive grow: _resizeLinearFBOs only allocates index 1
            // when M>4, so if a matrix raised M>4 without a size change, grow it
            // here before consuming it. No-op once _ensureLinearResources grew it.
            if (this._numOutputs > 4 && !this._linearFBOs[1]) {
                this._resizeLinearFBOs(w, h);
            }
            var passBRan = false;
            if (this._numOutputs > 4 && this._linearFBOs[1] && this._linearProgramB) {
                passBRan = true;
                gl.useProgram(this._linearProgramB);
                // Per-program attrib re-bind against variant B's locations.
                var aPosB = this._linearAttribsB.aPosition;
                var aTexB = this._linearAttribsB.aTexCoord;
                gl.bindBuffer(gl.ARRAY_BUFFER, this._posBuffer);
                gl.enableVertexAttribArray(aPosB);
                gl.vertexAttribPointer(aPosB, 2, gl.FLOAT, false, 0, 0);
                gl.bindBuffer(gl.ARRAY_BUFFER, this._texBufferFBO);
                gl.enableVertexAttribArray(aTexB);
                gl.vertexAttribPointer(aTexB, 2, gl.FLOAT, false, 0, 0);
                if (!this._linearMatrixUploadedB) {
                    gl.uniform1fv(this._linearUniformsB.uUnmixMatrix, this._unmixMatrix);
                    this._linearMatrixUploadedB = true;
                }
                gl.bindFramebuffer(gl.FRAMEBUFFER, this._linearFBOs[1]);
                gl.viewport(0, 0, w, h);
                gl.clearColor(0, 0, 0, 1);
                gl.clear(gl.COLOR_BUFFER_BIT);
                gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
            }

            // Restore default framebuffer + the canvas viewport for Pass 1.
            gl.bindFramebuffer(gl.FRAMEBUFFER, null);
            gl.viewport(0, 0, this.canvas.width, this.canvas.height);

            // R8: publish the production key only when EVERY required target was
            // written (Pass A always; Pass B too when M > 4 — the guard above can
            // skip it silently). draw() derives _linearOutputReady from the key.
            var complete = this._numOutputs <= 4 || passBRan;
            if (complete) {
                this._linearProducedKey = this._rawFrameSeq + ':' + this._unmixMatrixVersion + ':' + this._numOutputs;
            }
            this._linearOutputReady = complete;
        }

        // =====================================================================
        //  WEBGL INITIALIZATION (_initWebGL)
        //  Acquires a WebGL context on the main canvas, compiles and links the
        //  shader program, caches uniform/attribute locations, creates the
        //  full-screen quad geometry buffers, and initialises 4 layer textures.
        // =====================================================================

        // ---- Internal: WebGL init ----

        _initWebGL() {
            // Get a WebGL context on a hidden off-screen canvas.
            // We render to this, then draw the result to the visible canvas.
            // Actually, we can get WebGL directly on the main canvas.
            // depth:false — the drawer never enables DEPTH_TEST or SCISSOR (zero
            // sites), so the default depth attachment on the canvas backbuffer is
            // dead framebuffer memory/bandwidth. stencil already defaults to false
            // and alpha is left at its default true (channel 4/8/12/16 data).
            var gl = this.canvas.getContext('webgl2', { premultipliedAlpha: false, depth: false });
            if (!gl) {
                gl = this.canvas.getContext('webgl', { premultipliedAlpha: false, depth: false });
            }
            if (!gl) {
                gl = this.canvas.getContext('experimental-webgl', { premultipliedAlpha: false, depth: false });
            }
            if (!gl) {
                $.console.error('[HyperBlendWebGLDrawer] Could not create WebGL context.');
                return;
            }
            this._gl = gl;

            // Compile shaders
            var vertShader = this._compileShader(gl, gl.VERTEX_SHADER, VERTEX_SHADER_SRC);
            var fragShader = this._compileShader(gl, gl.FRAGMENT_SHADER, FRAGMENT_SHADER_SRC);
            if (!vertShader || !fragShader) {
                $.console.error('[HyperBlendWebGLDrawer] Shader compilation failed.');
                this._gl = null;
                return;
            }

            // Link program
            var program = gl.createProgram();
            gl.attachShader(program, vertShader);
            gl.attachShader(program, fragShader);
            gl.linkProgram(program);
            if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
                $.console.error('[HyperBlendWebGLDrawer] Program link failed:', gl.getProgramInfoLog(program));
                this._gl = null;
                return;
            }
            this._program = program;

            // Get uniform locations.
            // uUnmixEnabled / uUnmixMatrix removed from this program;
            // the Linear matrix multiply now lives in its own pre-blend pass
            // (see _runLinearPass + buildLinearPassFragmentSrc).
            this._uniformLocations = {
                uLayer0: gl.getUniformLocation(program, 'uLayer0'),
                uLayer1: gl.getUniformLocation(program, 'uLayer1'),
                uLayer2: gl.getUniformLocation(program, 'uLayer2'),
                uLayer3: gl.getUniformLocation(program, 'uLayer3'),
                uChannelColor: gl.getUniformLocation(program, 'uChannelColor[0]'),
                uChannelGain: gl.getUniformLocation(program, 'uChannelGain[0]'),
                uChannelEnabled: gl.getUniformLocation(program, 'uChannelEnabled[0]'),
                uToneMode: gl.getUniformLocation(program, 'uToneMode')
            };

            // Validate uniform locations
            var uloc = this._uniformLocations;
            var nullUniforms = Object.keys(uloc).filter(function(k) { return uloc[k] === null; });
            if (nullUniforms.length > 0) {
                $.console.warn('[HyperBlendWebGLDrawer] Null uniform locations:', nullUniforms.join(', '));
            }

            // Static sampler bindings (never change)
            gl.useProgram(program);
            gl.uniform1i(this._uniformLocations.uLayer0, 0);
            gl.uniform1i(this._uniformLocations.uLayer1, 1);
            gl.uniform1i(this._uniformLocations.uLayer2, 2);
            gl.uniform1i(this._uniformLocations.uLayer3, 3);

            // 3.2: force a Pass-1 channel-uniform upload on the next draw. Set here
            // (after program link + location lookup) so it covers BOTH initial
            // construction and the webglcontextrestored re-init path (which re-calls
            // _initWebGL) — otherwise channels render black after context restore.
            this._channelUniformsDirty = true;

            // Cache attribute locations (avoids per-frame getAttribLocation calls)
            this._attribLocations = {
                aPosition: gl.getAttribLocation(program, 'aPosition'),
                aTexCoord: gl.getAttribLocation(program, 'aTexCoord')
            };
            if (this._attribLocations.aPosition < 0 || this._attribLocations.aTexCoord < 0) {
                $.console.warn('[HyperBlendWebGLDrawer] Attribute location not found: aPosition=' +
                    this._attribLocations.aPosition + ' aTexCoord=' + this._attribLocations.aTexCoord);
            }

            // Full-screen quad geometry
            // Positions: clip space (-1,-1) to (1,1)
            this._posBuffer = gl.createBuffer();
            gl.bindBuffer(gl.ARRAY_BUFFER, this._posBuffer);
            gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([
                -1, -1,
                 1, -1,
                -1,  1,
                 1,  1
            ]), gl.STATIC_DRAW);

            // Tex coords for Pass 2 (FBO read): standard GL coords, no Y-flip
            // FBO textures are already in GL coordinate space (Y-up)
            this._texBufferFBO = gl.createBuffer();
            gl.bindBuffer(gl.ARRAY_BUFFER, this._texBufferFBO);
            gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([
                0, 0,
                1, 0,
                0, 1,
                1, 1
            ]), gl.STATIC_DRAW);

            // ---- Per-layer FBOs for tile compositing ----
            for (var i = 0; i < 4; i++) {
                var fboTex = gl.createTexture();
                gl.activeTexture(gl.TEXTURE0 + i);
                gl.bindTexture(gl.TEXTURE_2D, fboTex);
                gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
                gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
                gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
                gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
                gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE,
                    new Uint8Array([0, 0, 0, 0]));

                var fbo = gl.createFramebuffer();
                gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
                gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, fboTex, 0);
                var status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
                if (status !== gl.FRAMEBUFFER_COMPLETE) {
                    $.console.error('[HyperBlendWebGLDrawer] Layer FBO ' + i + ' incomplete: 0x' + status.toString(16));
                }
                gl.bindFramebuffer(gl.FRAMEBUFFER, null);

                this._layerFBOs.push(fbo);
                this._layerFBOTextures.push(fboTex);
            }

            // ---- Blit shader for drawing tiles into layer FBOs ----
            var blitVertShader = this._compileShader(gl, gl.VERTEX_SHADER, VERTEX_SHADER_SRC);
            var blitFragShader = this._compileShader(gl, gl.FRAGMENT_SHADER, BLIT_FRAGMENT_SRC);
            if (blitVertShader && blitFragShader) {
                var blitProgram = gl.createProgram();
                gl.attachShader(blitProgram, blitVertShader);
                gl.attachShader(blitProgram, blitFragShader);
                gl.linkProgram(blitProgram);
                if (gl.getProgramParameter(blitProgram, gl.LINK_STATUS)) {
                    this._blitProgram = blitProgram;
                    this._blitUniforms = {
                        uTile: gl.getUniformLocation(blitProgram, 'uTile')
                    };
                    this._blitAttribs = {
                        aPosition: gl.getAttribLocation(blitProgram, 'aPosition'),
                        aTexCoord: gl.getAttribLocation(blitProgram, 'aTexCoord')
                    };
                }
                gl.useProgram(blitProgram);
                gl.uniform1i(this._blitUniforms.uTile, 5);
                gl.deleteShader(blitVertShader);
                gl.deleteShader(blitFragShader);
            }

            // Tile textures are now cached per-tile in this._tileCache (created on demand)

            // Dynamic position buffer for tile quads (updated per tile)
            this._blitPosBuffer = gl.createBuffer();
            gl.bindBuffer(gl.ARRAY_BUFFER, this._blitPosBuffer);
            gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(8), gl.DYNAMIC_DRAW);

            // Cleanup shader objects (they are attached to program)
            gl.deleteShader(vertShader);
            gl.deleteShader(fragShader);

            // ---- Beer's law post-process shader program ----
            var beersVertShader = this._compileShader(gl, gl.VERTEX_SHADER, VERTEX_SHADER_SRC);
            var beersFragShader = this._compileShader(gl, gl.FRAGMENT_SHADER, BEERS_LAW_FRAGMENT_SRC);
            if (beersVertShader && beersFragShader) {
                var beersProgram = gl.createProgram();
                gl.attachShader(beersProgram, beersVertShader);
                gl.attachShader(beersProgram, beersFragShader);
                gl.linkProgram(beersProgram);
                if (gl.getProgramParameter(beersProgram, gl.LINK_STATUS)) {
                    this._postProcessProgram = beersProgram;
                    this._postProcessUniforms = {
                        uHyperBlendOutput: gl.getUniformLocation(beersProgram, 'uHyperBlendOutput'),
                        u_k: gl.getUniformLocation(beersProgram, 'u_k'),
                        u_k1: gl.getUniformLocation(beersProgram, 'u_k1'),
                        u_k2: gl.getUniformLocation(beersProgram, 'u_k2'),
                        u_nucRGB: gl.getUniformLocation(beersProgram, 'u_nucRGB'),
                        u_strRGB: gl.getUniformLocation(beersProgram, 'u_strRGB'),
                        u_colRGB: gl.getUniformLocation(beersProgram, 'u_colRGB'),
                        u_unmix: gl.getUniformLocation(beersProgram, 'u_unmix'),
                        u_nucGain: gl.getUniformLocation(beersProgram, 'u_nucGain'),
                        u_strGain: gl.getUniformLocation(beersProgram, 'u_strGain'),
                        u_colGain: gl.getUniformLocation(beersProgram, 'u_colGain'),
                        u_mode: gl.getUniformLocation(beersProgram, 'u_mode')
                    };
                    this._postProcessAttribs = {
                        aPosition: gl.getAttribLocation(beersProgram, 'aPosition'),
                        aTexCoord: gl.getAttribLocation(beersProgram, 'aTexCoord')
                    };
                    gl.useProgram(beersProgram);
                    gl.uniform1i(this._postProcessUniforms.uHyperBlendOutput, 4);
                    // Fresh program => its uniform store is empty;
                    // force a re-upload on the next Pass-3 draw (covers init and
                    // context-restore relink, mirroring _channelUniformsDirty).
                    this._beersUniformsDirty = true;
                } else {
                    $.console.error('[HyperBlendWebGLDrawer] Beer\'s law program link failed:',
                        gl.getProgramInfoLog(beersProgram));
                }
                gl.deleteShader(beersVertShader);
                gl.deleteShader(beersFragShader);
            } else {
                $.console.warn('[HyperBlendWebGLDrawer] Beer\'s law shader compilation failed');
                if (beersVertShader) gl.deleteShader(beersVertShader);
                if (beersFragShader) gl.deleteShader(beersFragShader);
            }

            // ---- Guided Filter denoise: LAZY program linking ----
            // CRASH FIX (GPU TDR on load): the guided shader programs are NOT
            // compiled+linked here at init. Eagerly linking a heavy, data-dependent
            // denoise program made the real NVIDIA/ANGLE->D3D shader compiler stall
            // >2s at linkProgram, tripping the Windows GPU TDR watchdog and crashing
            // the browser AND every other GPU client (e.g. VSCode) on page load —
            // even though denoise defaults OFF. (Headless SwiftShader has no D3D/TDR
            // path, so it linked cleanly and masked the bug.) The guided programs now
            // link on the FIRST denoise activation via _ensureGuidedReady(), exactly
            // as PICASSO/Linear programs already defer. Here we set only the cheap
            // flags — NO compile/link at init.
            this._guidedProgramsLinked = false;
            this._guidedSquareProgram = null;
            this._guidedBoxProgram = null;
            this._guidedCoeffProgram = null;
            this._guidedRecombineProgram = null;
            // Drop any denoise registry entry carried from a previous context (this
            // path also runs on webglcontextrestored) so the lazy linker re-links.
            delete this._filterRegistry.guided;
            // Guided CAPABILITY (_guidedSupported) for the UI label is resolved by the
            // host's init call to the guided-support resolver and by the guided-ready
            // path on first activation — both capability-only now (no link needed). We
            // do NOT call the resolver here so its first textual occurrence stays its
            // own definition (keeps the static-scan extract-by-header guard valid).

            // (guided programs now link LAZILY on first denoise activation —
            //  see _ensureGuidedReady().)

            // ---- FBO for post-process intermediate render target ----
            this._fbo = gl.createFramebuffer();
            this._fboTexture = gl.createTexture();
            gl.bindTexture(gl.TEXTURE_2D, this._fboTexture);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
            gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
            gl.bindFramebuffer(gl.FRAMEBUFFER, this._fbo);
            gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this._fboTexture, 0);
            var ppFboStatus = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
            if (ppFboStatus !== gl.FRAMEBUFFER_COMPLETE) {
                $.console.error('[HyperBlendWebGLDrawer] Post-process FBO incomplete: 0x' + ppFboStatus.toString(16));
            }
            gl.bindFramebuffer(gl.FRAMEBUFFER, null);
            gl.bindTexture(gl.TEXTURE_2D, null);

            // ---- FBO2 for denoise intermediate render target (Option B Pass 2) ----
            // Mirrors _fbo. The handles are created here unconditionally, at 1x1;
            // _resizeFBO2 grows the storage only when denoise + Beer's law are both
            // active (denoise renders into _fbo2, Beer's law reads it).
            this._fbo2 = gl.createFramebuffer();
            this._fbo2Texture = gl.createTexture();
            gl.bindTexture(gl.TEXTURE_2D, this._fbo2Texture);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
            gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
            gl.bindFramebuffer(gl.FRAMEBUFFER, this._fbo2);
            gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this._fbo2Texture, 0);
            var fbo2Status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
            if (fbo2Status !== gl.FRAMEBUFFER_COMPLETE) {
                $.console.error('[HyperBlendWebGLDrawer] Denoise FBO2 incomplete: 0x' + fbo2Status.toString(16));
            }
            gl.bindFramebuffer(gl.FRAMEBUFFER, null);
            gl.bindTexture(gl.TEXTURE_2D, null);
            this._fbo2Width = 1;
            this._fbo2Height = 1;
        }

        // =====================================================================
        //  INTERNAL HELPERS
        //  _compileShader        — compile a single GLSL shader, return handle or null
        //  _getActiveLayers      — resolve the window.imagesPerZ (1..4, default 4)
        //                          TiledImage layers for the current z-level from
        //                          window.allLayers or the draw call
        //  _resizeLayerFBOs      — resize per-layer FBO textures to match canvas
        //  _compositeTilesToFBO  — blit tiles for one TiledImage into its FBO
        //                          (bypasses 2D canvas premultiplied alpha)
        // =====================================================================

        _compileShader(gl, type, source) {
            var shader = gl.createShader(type);
            gl.shaderSource(shader, source);
            gl.compileShader(shader);
            if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
                $.console.error('[HyperBlendWebGLDrawer] Shader compile error:',
                    gl.getShaderInfoLog(shader), '\nSource:\n', source);
                gl.deleteShader(shader);
                return null;
            }
            return shader;
        }

        // ---- Internal: resize FBO texture to match canvas ----

        _resizeFBO(width, height) {
            if (width === this._fboWidth && height === this._fboHeight) return;
            var gl = this._gl;
            if (!gl || !this._fboTexture) return;
            var prevTex = gl.getParameter(gl.TEXTURE_BINDING_2D);
            gl.bindTexture(gl.TEXTURE_2D, this._fboTexture);
            gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
            // Restore the caller's TEXTURE_2D binding on the ACTIVE unit, never bindTexture(null):
            // this runs inside draw() after the layer textures are bound to units 0-3 (the
            // bug class: a null here unbinds a layer input for that frame).
            gl.bindTexture(gl.TEXTURE_2D, prevTex);
            this._fboWidth = width;
            this._fboHeight = height;
        }

        // ---- Internal: resize denoise FBO2 texture to match canvas ----
        // Mirrors _resizeFBO exactly (size-checked early-return + RGBA8 realloc).

        _resizeFBO2(width, height) {
            if (width === this._fbo2Width && height === this._fbo2Height) return;
            var gl = this._gl;
            if (!gl || !this._fbo2Texture) return;
            var prevTex = gl.getParameter(gl.TEXTURE_BINDING_2D);
            gl.bindTexture(gl.TEXTURE_2D, this._fbo2Texture);
            gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
            // Restore the caller's TEXTURE_2D binding on the ACTIVE unit, never bindTexture(null):
            // this runs inside draw() after the layer textures are bound to units 0-3 (the
            // bug class: a null here unbinds a layer input for that frame).
            gl.bindTexture(gl.TEXTURE_2D, prevTex);
            this._fbo2Width = width;
            this._fbo2Height = height;
        }

        // ---- free a texture's storage to 1x1 (handle + FBO binding kept) ----
        // texImage2D to 1x1 releases the VRAM while the owning FBO stays FRAMEBUFFER_COMPLETE
        // against the 1x1 attachment — no dangling handle for destroy()/restore.
        // The caller MUST reset its stage width/height fields: every _resize* helper
        // early-returns when (w,h) match those fields, so a stale full-size record
        // would block the next frame from re-growing (the :4227-class hazard).
        _freeTexStorage1x1(gl, tex, internalFmt, type) {
            if (!gl || !tex) return;
            var prevTex = gl.getParameter(gl.TEXTURE_BINDING_2D);
            gl.bindTexture(gl.TEXTURE_2D, tex);
            gl.texImage2D(gl.TEXTURE_2D, 0, internalFmt, 1, 1, 0, gl.RGBA, type, null);
            gl.bindTexture(gl.TEXTURE_2D, prevTex === tex ? null : prevTex);
        }

        // ---- guided stage free: the 7 names below cover all 4 pool slots (sq/a
        // share slot 0, ping1/ping2 slot 1, meanI is slot 2, meanII/b slot 3), so
        // aliased slots are shrunk twice (harmless). meanA/meanB (slots 0/3) are
        // left out of the list — their slots are already covered. ----
        _freeGuidedStageStorage() {
            var gl = this._gl;
            if (!gl) return;
            var fmt = this._picassoFloatInternalFmt || gl.RGBA;
            var names = ['sq', 'meanI', 'meanII', 'a', 'b', 'ping1', 'ping2'];
            for (var i = 0; i < names.length; i++) {
                this._freeTexStorage1x1(gl, this['_guidedTex_' + names[i]], fmt, gl.FLOAT);
            }
            this._guidedFBOWidth = 1;
            this._guidedFBOHeight = 1;
        }

        // ---- Lazy denoise-program linker (CRASH FIX: never compiled at init) ----
        // Compile+link the 4 guided programs (square/box/coeff/recombine) on FIRST
        // guided activation, binding the static 5/6/7 sampler units (units 0-3=layers,
        // 4=Beer's, 5=denoise). Idempotent. On any failure frees partials, leaves
        // _guidedProgramsLinked=false / guided unregistered, returns false (no throw).
        _ensureGuidedPrograms() {
            var gl = this._gl;
            if (!gl) { return false; }
            if (this._guidedProgramsLinked === true) { return true; }   // already linked
            var self_g = this;
            function buildGuidedProgram(fragSrc, uniformNames) {
                var vs = self_g._compileShader(gl, gl.VERTEX_SHADER, VERTEX_SHADER_SRC);
                var fs = self_g._compileShader(gl, gl.FRAGMENT_SHADER, fragSrc);
                if (!vs || !fs) {
                    if (vs) { gl.deleteShader(vs); }
                    if (fs) { gl.deleteShader(fs); }
                    return null;
                }
                var prog = gl.createProgram();
                gl.attachShader(prog, vs);
                gl.attachShader(prog, fs);
                gl.linkProgram(prog);
                var linked = gl.getProgramParameter(prog, gl.LINK_STATUS);
                gl.deleteShader(vs);
                gl.deleteShader(fs);
                if (!linked) {
                    $.console.warn('[HyperBlendWebGLDrawer] Guided program link failed:',
                        gl.getProgramInfoLog(prog));
                    gl.deleteProgram(prog);
                    return null;
                }
                var uniforms = {};
                for (var ui = 0; ui < uniformNames.length; ui++) {
                    uniforms[uniformNames[ui]] = gl.getUniformLocation(prog, uniformNames[ui]);
                }
                var attribs = {
                    aPosition: gl.getAttribLocation(prog, 'aPosition'),
                    aTexCoord: gl.getAttribLocation(prog, 'aTexCoord')
                };
                return { program: prog, uniforms: uniforms, attribs: attribs };
            }
            var gSq = buildGuidedProgram(GUIDED_SQUARE_SRC, ['uBoxInput']);
            var gBox = buildGuidedProgram(GUIDED_BOX_SRC, ['uBoxInput', 'uTexel', 'uBoxAxis']);
            var gCoeff = buildGuidedProgram(GUIDED_COEFF_SRC,
                ['uMeanI', 'uMeanII', 'uA', 'uEpsilon', 'uCoeffMode']);
            var gRecomb = buildGuidedProgram(GUIDED_RECOMBINE_SRC,
                ['uInput', 'uMeanA', 'uMeanB']);
            if (!gSq || !gBox || !gCoeff || !gRecomb) {
                if (gSq) { gl.deleteProgram(gSq.program); }
                if (gBox) { gl.deleteProgram(gBox.program); }
                if (gCoeff) { gl.deleteProgram(gCoeff.program); }
                if (gRecomb) { gl.deleteProgram(gRecomb.program); }
                $.console.warn('[HyperBlendWebGLDrawer] Guided filter disabled (one or more programs failed)');
                return false;
            }
            this._guidedSquareProgram = gSq.program;
            this._guidedSquareAttribs = gSq.attribs;
            this._guidedBoxProgram = gBox.program;
            this._guidedBoxUniforms = gBox.uniforms;
            this._guidedBoxAttribs = gBox.attribs;
            this._guidedCoeffProgram = gCoeff.program;
            this._guidedCoeffUniforms = gCoeff.uniforms;
            this._guidedCoeffAttribs = gCoeff.attribs;
            this._guidedRecombineProgram = gRecomb.program;
            this._guidedRecombineAttribs = gRecomb.attribs;
            // Static sampler binds — units 5/6/7 ONLY (never >7).
            gl.useProgram(gSq.program);
            gl.uniform1i(gSq.uniforms.uBoxInput, 5);
            gl.useProgram(gBox.program);
            gl.uniform1i(gBox.uniforms.uBoxInput, 5);
            gl.useProgram(gCoeff.program);
            gl.uniform1i(gCoeff.uniforms.uMeanI, 6);
            gl.uniform1i(gCoeff.uniforms.uMeanII, 7);  // mode 0
            gl.uniform1i(gCoeff.uniforms.uA, 7);       // mode 1 (unit 7 reused; uMeanII unused in mode 1)
            gl.useProgram(gRecomb.program);
            gl.uniform1i(gRecomb.uniforms.uInput, 5);
            gl.uniform1i(gRecomb.uniforms.uMeanA, 6);
            gl.uniform1i(gRecomb.uniforms.uMeanB, 7);
            this._guidedProgramsLinked = true;
            this._filterRegistry.guided = {
                program: gSq.program  // sentinel for registry presence; the orchestrator
                // uses the named program handles, not this entry's .program. Kept so
                // _filterRegistry['guided'] is truthy for the draw() predicate and the
                // HTML unsupported-guard.
            };
            return true;
        }

        _resolveGuidedSupport() {
            var gl = this._gl;
            if (!gl) { this._guidedSupported = false; return false; }
            // Re-probe float capability after a context restore (which nulls
            // _picassoSupported). READ-ONLY reuse — _probePicassoExtensions writes
            // only _picasso* fields.
            if (this._picassoSupported === null) {
                this._probePicassoExtensions();
            }
            // Defensive pre-gate: WebGL1 guarantees only units 0-7; guided needs
            // 5/6/7. Disable if the driver reports fewer than 8.
            // CAPABILITY ONLY: programs link lazily via _ensureGuidedPrograms(), so this
            // (called at init for the UI label) must NOT require _guidedProgramsLinked.
            var maxUnits = gl.getParameter(gl.MAX_TEXTURE_IMAGE_UNITS);
            this._guidedSupported = (this._picassoSupported === true &&
                maxUnits >= 8);
            return this._guidedSupported === true;
        }

        _ensureGuidedReady(w, h) {
            var gl = this._gl;
            if (!gl || w <= 0 || h <= 0) { this._guidedSupported = false; return false; }
            // Resolve capability (probe-only, shared with the init/labeling path), link
            // the guided programs lazily (CRASH FIX), then allocate the float FBOs —
            // all only reached when guided is active.
            if (!this._resolveGuidedSupport()) { return false; }
            if (!this._ensureGuidedPrograms()) { this._guidedSupported = false; return false; }
            if (!this._guidedFBOsAllocated) {
                this._createGuidedFBOs(w, h);
            } else {
                this._resizeGuidedFBOs(w, h);
            }
            return this._guidedSupported === true && this._guidedFBOsAllocated;
        }

        // ---- Internal: allocate guided float FBOs (clone of _createPicassoFBOs) ----
        // FBO-LIFECYCLE ISOLATION: failure sets ONLY this._guidedSupported=false and
        // MUST NOT write any _picasso* state/handle. Reuses _picassoFloatInternalFmt
        // + _picassoIsWebGL2 READ-ONLY. NEAREST + CLAMP_TO_EDGE matches the numpy
        // CLAMP_TO_EDGE oracle for deterministic GPU≈oracle parity.
        //
        // FOUR-SLOT POOL, NINE ROLE HANDLES — the nine targets the guided pass
        // sequence names are never more than four live at once, so a role shares a
        // slot with earlier roles whose LAST reads are behind it:
        //   slot 0: sq   -> a    -> meanA (sq dies as the pass-3 box-H source; a is
        //           written pass 4 and dies as the pass-6 box-H source; meanA is
        //           written pass 6 after that last read)
        //   slot 1: box-H scratch for ALL FOUR box passes — H then V is strictly
        //           sequential, so the scratch is dead the moment its own V pass reads
        //           it: ping1 and ping2 are ONE buffer, never two simultaneously live
        //   slot 2: meanI (live from pass 2-V to its last read at pass 5)
        //   slot 3: meanII -> b -> meanB (meanII dies at pass 4 where coeff-a reads it;
        //           b is written pass 5 and dies as the pass-7 box-H source; meanB is
        //           written pass 7 after that last read)
        // This is the minimal map: an exhaustive search over every assignment of the
        // nine frozen role handles to three or fewer slots (liveness + feedback under
        // the frozen call order) finds NO valid 3-slot map — meanI [written pass 2-V,
        // read through pass 5] and coeff-a [written pass 4, read at pass 6-H] each
        // collide with every surviving candidate slot.
        // No aliasing hazard: with this map each pass's render target is bound to NO
        // sampler unit its program samples (box/square: unit 5; coeff: units 6+7) at
        // its own draw call, and no box pass ever sees srcTex === pingTex — so nothing
        // samples a texture it is rendering into. Stale bindings on units the program
        // does not sample are inert (WebGL feedback detection follows the program's
        // sampler set; the same aliasing class as the accepted pass-3 meanII write).
        // COUPLING: the pass order this schedule derives from is the FROZEN
        // _runGuidedFilter(...) orchestrator, so it cannot drift silently; re-baselining
        // that region means re-deriving this map.
        _createGuidedFBOs(w, h) {
            var gl = this._gl;
            if (!gl) { this._guidedSupported = false; return; }
            if (w <= 0 || h <= 0) { this._guidedSupported = false; return; }
            // Ensure float-format fields are fresh (context-restore nulls the probe).
            if (this._picassoSupported === null) {
                this._probePicassoExtensions();
            }
            if (this._picassoSupported === false) { this._guidedSupported = false; return; }

            var created = { textures: [], framebuffers: [] };
            var ok = true;
            var self = this;
            // Called from draw() (via _ensureGuidedReady): keep the caller's TEXTURE_2D
            // binding on the active unit (see _resizeFBO).
            var prevTex = gl.getParameter(gl.TEXTURE_BINDING_2D);

            function makeFloatFBO() {
                var internalFmt = self._picassoFloatInternalFmt;  // RGBA32F (WebGL2) or RGBA (WebGL1+float ext)
                var tex = gl.createTexture();
                gl.bindTexture(gl.TEXTURE_2D, tex);
                gl.texImage2D(gl.TEXTURE_2D, 0, internalFmt, w, h, 0, gl.RGBA, gl.FLOAT, null);
                gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
                gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
                gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
                gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
                var fbo = gl.createFramebuffer();
                gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
                gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
                var status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
                gl.bindFramebuffer(gl.FRAMEBUFFER, null);
                created.textures.push(tex);
                created.framebuffers.push(fbo);
                return { tex: tex, fbo: fbo, ok: status === gl.FRAMEBUFFER_COMPLETE, status: status };
            }

            // Allocate the four-slot float-FBO pool (see the schedule above).
            var slotCount = 4;
            var pool = [];
            for (var si = 0; si < slotCount; si++) {
                var f = makeFloatFBO();
                if (!f.ok) {
                    ok = false;
                    $.console.error('[HyperBlendWebGLDrawer] Guided float FBO incomplete (slot ' +
                        si + '): 0x' + f.status.toString(16));
                    break;
                }
                pool.push(f);
            }
            gl.bindTexture(gl.TEXTURE_2D, prevTex);

            if (!ok) {
                // Free everything created so far. ISOLATION: set ONLY _guidedSupported.
                for (var fi = 0; fi < created.framebuffers.length; fi++) {
                    gl.deleteFramebuffer(created.framebuffers[fi]);
                }
                for (var ti = 0; ti < created.textures.length; ti++) {
                    gl.deleteTexture(created.textures[ti]);
                }
                this._guidedSupported = false;
                this._guidedFBOsAllocated = false;
                return;
            }

            // Role handles → pool slots (the aliases are load-bearing; see above).
            this._guidedPairs = pool;
            this._guidedTex_sq = pool[0].tex;      this._guidedFBO_sq = pool[0].fbo;
            this._guidedTex_a = pool[0].tex;       this._guidedFBO_a = pool[0].fbo;
            this._guidedTex_meanA = pool[0].tex;   this._guidedFBO_meanA = pool[0].fbo;
            this._guidedTex_ping1 = pool[1].tex;   this._guidedFBO_ping1 = pool[1].fbo;
            this._guidedTex_ping2 = pool[1].tex;   this._guidedFBO_ping2 = pool[1].fbo;
            this._guidedTex_meanI = pool[2].tex;   this._guidedFBO_meanI = pool[2].fbo;
            this._guidedTex_meanII = pool[3].tex;  this._guidedFBO_meanII = pool[3].fbo;
            this._guidedTex_b = pool[3].tex;       this._guidedFBO_b = pool[3].fbo;
            this._guidedTex_meanB = pool[3].tex;   this._guidedFBO_meanB = pool[3].fbo;
            this._guidedFBOsAllocated = true;
            this._guidedFBOWidth = w;
            this._guidedFBOHeight = h;
        }

        // ---- Internal: resize guided float FBOs (clone of _resizePicassoFBOs) ----
        // ISOLATION: touches only guided state. Reuses _picassoFloatInternalFmt READ-ONLY.
        // Honest degradation: a resize allocation can fail (out of
        // VRAM, driver float-FBO limits). After reallocating, REVALIDATE every
        // tex/FBO pair with checkFramebufferStatus + getError; on ANY failure set
        // _guidedSupported=false (so the next draw() routing predicate routes Pass 1
        // straight to canvas instead of an invalid off-screen target) and DO NOT
        // record the new size. Touches only guided state — never any _picasso* field.
        _resizeGuidedFBOs(w, h) {
            if (w === this._guidedFBOWidth && h === this._guidedFBOHeight) return;
            var gl = this._gl;
            if (!gl || !this._guidedFBOsAllocated) return;
            var floatFmt = this._picassoFloatInternalFmt;
            // The live pool pairs (tex, fbo) — role handles alias these four, so the
            // pool is the only thing that must be resized/validated (see the slot
            // schedule in _createGuidedFBOs).
            var pairs = this._guidedPairs || [];
            var prevTex = gl.getParameter(gl.TEXTURE_BINDING_2D);  // restored below (see _resizeFBO)
            gl.getError(); // clear any pre-existing error so our check is meaningful
            // An empty pool with the allocated flag set is inconsistent state — treat
            // it as a failed resize (honest degradation) rather than a silent no-op.
            var ok = pairs.length > 0;
            for (var i = 0; i < pairs.length; i++) {
                var tex = pairs[i].tex;
                var fbo = pairs[i].fbo;
                if (!tex || !fbo) { ok = false; break; }
                gl.bindTexture(gl.TEXTURE_2D, tex);
                gl.texImage2D(gl.TEXTURE_2D, 0, floatFmt, w, h, 0, gl.RGBA, gl.FLOAT, null);
                if (gl.getError() !== gl.NO_ERROR) { ok = false; break; }
                gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
                if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
                    ok = false;
                    break;
                }
            }
            gl.bindTexture(gl.TEXTURE_2D, prevTex);
            gl.bindFramebuffer(gl.FRAMEBUFFER, null);
            if (!ok) {
                // ISOLATION: set ONLY guided state. Do NOT record the new size so a
                // later successful realloc is re-attempted; mark unsupported so the
                // draw routing predicate degrades honestly before the next frame.
                $.console.error('[HyperBlendWebGLDrawer] Guided float FBO resize incomplete ' +
                    '(' + w + 'x' + h + ') — disabling guided (honest degradation).');
                this._guidedSupported = false;
                return;
            }
            this._guidedFBOWidth = w;
            this._guidedFBOHeight = h;
        }

        // ---- Internal: guided-filter multi-pass orchestrator ----
        // Self-guided guided filter; writes q to outputFBO (null=canvas, _fbo2 when
        // Beer's follows — SAME Pass-2 routing contract as median).
        //
        // DRAW ORDER (separable, radius 4):
        //   1. square:    sq      = I*I                       [in=inputTex@5 → _guidedFBO_sq]
        //   2. box(I):    meanI   = boxV(boxH(I))             [ping1=H, meanI=V]
        //   3. box(I*I):  meanII  = boxV(boxH(sq))            [ping2=H, meanII=V]
        //   4. coeff a:   a       = var/(var+ε)               [meanI@6,meanII@7 → _guidedFBO_a]
        //   5. coeff b:   b       = meanI*(1-a)               [meanI@6,a@7 → _guidedFBO_b]
        //   6. box(a):    meanA   = boxV(boxH(a))             [ping1=H, meanA=V]
        //   7. box(b):    meanB   = boxV(boxH(b))             [ping2=H, meanB=V]
        //   8. recombine: q       = meanA*I + meanB           [in@5,meanA@6,meanB@7 → outputFBO]
        // BUFFERS: the nine role names alias FOUR canvas-size float pairs — the four
        // box passes share one scratch pair (H→V is strictly sequential, so ping1 and
        // ping2 are the same pair) and the rest reuse dead roles. See the liveness
        // schedule in _createGuidedFBOs; changing this DRAW ORDER means re-deriving it.
        // UNIT MAP: box.uBoxInput=5; coeff uMeanI=6,uMeanII/uA=7; recombine
        // uInput=5,uMeanA=6,uMeanB=7. NEVER bind a sampler unit > 7.
        _runGuidedFilter(inputTex, outputFBO, w, h, opts) {
            var gl = this._gl;
            if (!gl) return;
            // Defensive: if FBOs/programs are somehow not ready, blit pass-through
            // (NEVER no-op) so canvas/Beer's input is never stale.
            if (!this._guidedFBOsAllocated || !this._guidedProgramsLinked) {
                this._runGuidedPassthrough(inputTex, outputFBO, w, h);
                return;
            }
            var epsilon = (opts && typeof opts.epsilon === 'number') ? opts.epsilon : 1e-3;
            var texel = [1 / w, 1 / h];
            var self = this;

            // Bind the shared full-screen quad geometry once; per-program attrib
            // pointers are set inside _guidedDrawQuad (locations differ per program).
            function pass(program, attribs, fbo, setup) {
                gl.bindFramebuffer(gl.FRAMEBUFFER, fbo || null);
                gl.viewport(0, 0, w, h);
                gl.useProgram(program);
                if (setup) setup();
                self._guidedDrawQuad(attribs);
            }

            // --- 1. square: I*I (input @ unit 5) ---
            gl.activeTexture(gl.TEXTURE5);
            gl.bindTexture(gl.TEXTURE_2D, inputTex);
            pass(this._guidedSquareProgram, this._guidedSquareAttribs, this._guidedFBO_sq, null);

            // --- 2. box(I): meanI = V(H(I)) ---
            this._guidedBoxSeparable(inputTex, this._guidedFBO_ping1, this._guidedTex_ping1,
                this._guidedFBO_meanI, texel);
            // --- 3. box(I*I): meanII = V(H(sq)) ---
            this._guidedBoxSeparable(this._guidedTex_sq, this._guidedFBO_ping2, this._guidedTex_ping2,
                this._guidedFBO_meanII, texel);

            // --- 4. coeff a: var=meanII-meanI^2; a=var/(var+ε) (meanI@6, meanII@7) ---
            gl.activeTexture(gl.TEXTURE6);
            gl.bindTexture(gl.TEXTURE_2D, this._guidedTex_meanI);
            gl.activeTexture(gl.TEXTURE7);
            gl.bindTexture(gl.TEXTURE_2D, this._guidedTex_meanII);
            pass(this._guidedCoeffProgram, this._guidedCoeffAttribs, this._guidedFBO_a, function () {
                gl.uniform1i(self._guidedCoeffUniforms.uCoeffMode, 0);
                gl.uniform1f(self._guidedCoeffUniforms.uEpsilon, epsilon);
            });

            // --- 5. coeff b: b=meanI*(1-a) (meanI@6, a@7) ---
            gl.activeTexture(gl.TEXTURE6);
            gl.bindTexture(gl.TEXTURE_2D, this._guidedTex_meanI);
            gl.activeTexture(gl.TEXTURE7);
            gl.bindTexture(gl.TEXTURE_2D, this._guidedTex_a);
            pass(this._guidedCoeffProgram, this._guidedCoeffAttribs, this._guidedFBO_b, function () {
                gl.uniform1i(self._guidedCoeffUniforms.uCoeffMode, 1);
            });

            // --- 6. box(a): meanA = V(H(a)) ---
            this._guidedBoxSeparable(this._guidedTex_a, this._guidedFBO_ping1, this._guidedTex_ping1,
                this._guidedFBO_meanA, texel);
            // --- 7. box(b): meanB = V(H(b)) ---
            this._guidedBoxSeparable(this._guidedTex_b, this._guidedFBO_ping2, this._guidedTex_ping2,
                this._guidedFBO_meanB, texel);

            // --- 8. recombine: q = meanA*I + meanB (input@5, meanA@6, meanB@7) ---
            gl.activeTexture(gl.TEXTURE5);
            gl.bindTexture(gl.TEXTURE_2D, inputTex);
            gl.activeTexture(gl.TEXTURE6);
            gl.bindTexture(gl.TEXTURE_2D, this._guidedTex_meanA);
            gl.activeTexture(gl.TEXTURE7);
            gl.bindTexture(gl.TEXTURE_2D, this._guidedTex_meanB);
            gl.bindFramebuffer(gl.FRAMEBUFFER, outputFBO || null);
            gl.clearColor(0, 0, 0, 1);
            gl.clear(gl.COLOR_BUFFER_BIT);
            gl.viewport(0, 0, w, h);
            gl.useProgram(this._guidedRecombineProgram);
            this._guidedDrawQuad(this._guidedRecombineAttribs);
        }

        // ---- Internal: separable box (H into ping, V into dstFBO), unit 5 ----
        // srcTex → boxH → pingTex (pingFBO) → boxV → dstFBO.
        _guidedBoxSeparable(srcTex, pingFBO, pingTex, dstFBO, texel) {
            var gl = this._gl;
            // Horizontal pass: src @ unit 5 → pingFBO.
            gl.activeTexture(gl.TEXTURE5);
            gl.bindTexture(gl.TEXTURE_2D, srcTex);
            gl.bindFramebuffer(gl.FRAMEBUFFER, pingFBO);
            gl.viewport(0, 0, this._guidedFBOWidth, this._guidedFBOHeight);
            gl.useProgram(this._guidedBoxProgram);
            gl.uniform2f(this._guidedBoxUniforms.uTexel, texel[0], texel[1]);
            gl.uniform2f(this._guidedBoxUniforms.uBoxAxis, 1.0, 0.0);
            this._guidedDrawQuad(this._guidedBoxAttribs);
            // Vertical pass: ping @ unit 5 → dstFBO.
            gl.activeTexture(gl.TEXTURE5);
            gl.bindTexture(gl.TEXTURE_2D, pingTex);
            gl.bindFramebuffer(gl.FRAMEBUFFER, dstFBO);
            gl.viewport(0, 0, this._guidedFBOWidth, this._guidedFBOHeight);
            gl.useProgram(this._guidedBoxProgram);
            gl.uniform2f(this._guidedBoxUniforms.uTexel, texel[0], texel[1]);
            gl.uniform2f(this._guidedBoxUniforms.uBoxAxis, 0.0, 1.0);
            this._guidedDrawQuad(this._guidedBoxAttribs);
        }

        // ---- Internal: bind the shared quad + draw (per-program attribs) ----
        _guidedDrawQuad(attribs) {
            var gl = this._gl;
            gl.bindBuffer(gl.ARRAY_BUFFER, this._posBuffer);
            gl.enableVertexAttribArray(attribs.aPosition);
            gl.vertexAttribPointer(attribs.aPosition, 2, gl.FLOAT, false, 0, 0);
            gl.bindBuffer(gl.ARRAY_BUFFER, this._texBufferFBO);
            gl.enableVertexAttribArray(attribs.aTexCoord);
            gl.vertexAttribPointer(attribs.aTexCoord, 2, gl.FLOAT, false, 0, 0);
            gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
        }

        // ---- Internal: guided pass-through (never leave canvas/_fbo2 stale/black) ----
        // If the guided chain cannot run at draw time (should not happen — the
        // _ensureGuidedReady gate makes denoiseActive false when guided can't run —
        // but defensive), copy inputTex → outputFBO so canvas/Beer's input is never
        // stale. This must be a TRUE inputTex→outputFBO
        // pass-through, never a black/no-op output: a black clear must
        // NEVER be the terminal state of this method.
        //
        // Identity copy = _blitProgram (BLIT_FRAGMENT_SRC: samples uTile@unit5 with
        // vTexCoord — a true identity full-screen copy). _blitProgram is a CORE program
        // built unconditionally in _initWebGL (it is the tile compositor); it is always
        // present whenever the drawer has rendered a single frame, so it links/exists
        // independently of the guided/median programs. Each program path draws a
        // full-screen quad that OVERWRITES every destination texel — NO gl.clear is
        // issued anywhere in this method, because this explicitly forbids a black clear
        // (it could become the terminal output if a draw ever failed). Fallback:
        // guided box program with step=0 (mean(I)==I identity) if _blitProgram is
        // somehow unavailable. If NEITHER program exists the WebGL context is unusable
        // (no core program means no prior frame could have rendered); we leave the
        // existing destination content untouched and return false so the caller can
        // re-route Pass-1 — we never clear to black.
        _runGuidedPassthrough(inputTex, outputFBO, w, h) {
            var gl = this._gl;
            if (!gl) return false;
            if (this._blitProgram && this._blitAttribs &&
                this._blitAttribs.aPosition >= 0 && this._blitAttribs.aTexCoord >= 0) {
                // Independently-available identity copy (uTile bound to unit 5).
                // The full-screen quad overwrites every destination texel, so NO
                // gl.clear is performed — a black clear is forbidden here (it could
                // become the terminal output if the draw ever failed).
                gl.bindFramebuffer(gl.FRAMEBUFFER, outputFBO || null);
                gl.viewport(0, 0, w, h);
                gl.activeTexture(gl.TEXTURE5);
                gl.bindTexture(gl.TEXTURE_2D, inputTex);
                gl.useProgram(this._blitProgram);
                gl.uniform1i(this._blitUniforms.uTile, 5);
                this._guidedDrawQuad(this._blitAttribs);
                return true;
            } else if (this._guidedBoxProgram && this._guidedBoxAttribs &&
                this._guidedBoxAttribs.aPosition >= 0 && this._guidedBoxAttribs.aTexCoord >= 0) {
                // Fallback: guided box with step=0 → all taps read vTexCoord → identity.
                // Same as the _blitProgram path: the quad overwrites every texel, so
                // NO gl.clear (a black terminal output is forbidden).
                gl.bindFramebuffer(gl.FRAMEBUFFER, outputFBO || null);
                gl.viewport(0, 0, w, h);
                gl.activeTexture(gl.TEXTURE5);
                gl.bindTexture(gl.TEXTURE_2D, inputTex);
                gl.useProgram(this._guidedBoxProgram);
                gl.uniform2f(this._guidedBoxUniforms.uTexel, 1 / w, 1 / h);
                gl.uniform2f(this._guidedBoxUniforms.uBoxAxis, 0.0, 0.0);
                this._guidedDrawQuad(this._guidedBoxAttribs);
                return true;
            }
            // No identity-copy program available — the context is unusable. Do NOT
            // clear to black (a black terminal output is forbidden); leave the existing
            // destination content untouched. Report failure so the caller can route
            // Pass 1 straight to the destination if it wishes.
            return false;
        }

        // ---- Internal: determine active layers ----

        _getActiveLayers(tiledImages) {
            // Try to use the global allLayers array from zstackHyper.html
            var zIdx = (typeof window.currentZIndex !== 'undefined') ? window.currentZIndex : 0;
            var layerCount = (typeof window.imagesPerZ !== 'undefined') ? window.imagesPerZ : 4;
            if (typeof window.allLayers !== 'undefined' && window.allLayers[zIdx]) {
                var layers = [];
                for (var i = 0; i < layerCount; i++) {
                    layers.push(window.allLayers[zIdx][i] || null);
                }
                return layers;
            }
            // Fallback: use first layerCount tiledImages from the draw call
            var result = [];
            for (var j = 0; j < layerCount; j++) {
                result.push(j < tiledImages.length ? tiledImages[j] : null);
            }
            return result;
        }

        // ---- Internal: resize all layer FBO textures to match canvas ----
        _resizeLayerFBOs(width, height) {
            if (width === this._layerFBOWidth && height === this._layerFBOHeight) return;
            var gl = this._gl;
            for (var i = 0; i < this._layerFBOTextures.length; i++) {
                gl.bindTexture(gl.TEXTURE_2D, this._layerFBOTextures[i]);
                gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
            }
            gl.bindTexture(gl.TEXTURE_2D, null);
            this._layerFBOWidth = width;
            this._layerFBOHeight = height;
        }

        // ---- Internal: composite tiles for one layer into its FBO ----
        // Uploads each tile directly to WebGL with UNPACK_PREMULTIPLY_ALPHA_WEBGL=false,
        // preserving all 4 RGBA channels perfectly.  Replaces the old canvas-based path.
        _compositeTilesToFBO(tiledImage, tilesToDraw, layerIndex, canvasW, canvasH, clearFBO) {
            var gl = this._gl;
            if (window.__hyperBenchEnabled) __bench.layerComposites++;
            var viewport = this.viewport;

            // Bind this layer's FBO
            gl.bindFramebuffer(gl.FRAMEBUFFER, this._layerFBOs[layerIndex]);
            gl.viewport(0, 0, canvasW, canvasH);
            // Only clear when forced (viewport/z/size change). During progressive tile
            // loading, skip clear so old tile content remains visible in gaps where
            // new tiles haven't loaded yet — prevents black flicker during transitions.
            if (clearFBO !== false) {
                gl.clearColor(0, 0, 0, 0);
                gl.clear(gl.COLOR_BUFFER_BIT);
            }

            gl.useProgram(this._blitProgram);
            // PICASSO no longer touches _blitProgram (blit folded into the
            // fused kernel pass), so the only uTile=0 writer is gone — uTile stays at
            // its link-time default of 5 (set once at program-link). The former
            // defensive reset here is now dead and removed.
            gl.activeTexture(gl.TEXTURE5);  // temp unit (0-3 = layers, 4 = post-process FBO)

            // Blit tex coords: full tile (static buffer)
            // Reuse _texBufferFBO (0,0 → 1,1) for tile texture sampling
            gl.bindBuffer(gl.ARRAY_BUFFER, this._texBufferFBO);
            gl.enableVertexAttribArray(this._blitAttribs.aTexCoord);
            gl.vertexAttribPointer(this._blitAttribs.aTexCoord, 2, gl.FLOAT, false, 0, 0);

            // Position buffer (dynamic, updated per tile)
            gl.bindBuffer(gl.ARRAY_BUFFER, this._blitPosBuffer);
            gl.enableVertexAttribArray(this._blitAttribs.aPosition);
            gl.vertexAttribPointer(this._blitAttribs.aPosition, 2, gl.FLOAT, false, 0, 0);

            // Pre-compute rotation
            var rotation = viewport.getRotation(true);
            var flipped = viewport.getFlip();
            var cos_r = 1, sin_r = 0;
            if (rotation !== 0) {
                var rad = rotation * Math.PI / 180;
                cos_r = Math.cos(rad);
                sin_r = Math.sin(rad);
            }
            var tiRotation = tiledImage.getRotation(true);
            var cos_ti = 1, sin_ti = 0;
            if (tiRotation !== 0) {
                var tiRad = tiRotation * Math.PI / 180;
                cos_ti = Math.cos(tiRad);
                sin_ti = Math.sin(tiRad);
            }

            var pdr = $.pixelDensityRatio;

            // Pre-compute TiledImage rotation point (same for all tiles in this layer)
            var rpx = 0, rpy = 0;
            if (tiRotation !== 0) {
                var rotPoint = tiledImage._getRotationPoint(true);
                var rpPixel = viewport.pixelFromPointNoRotate(rotPoint, true);
                rpx = rpPixel.x * pdr;
                rpy = rpPixel.y * pdr;
            }

            for (var i = 0; i < tilesToDraw.length; i++) {
                var tile = tilesToDraw[i].tile;
                // One-time OSD-internals contract canary (1.13): the hot path relies
                // on tile.cacheKey being a string, tile.beingDrawn existing, and
                // ti._tilesToDraw being an array. If a future OSD changes these,
                // emit ONE loud error instead of failing silently frame after frame.
                if (!this._contractChecked) {
                    this._contractChecked = true;
                    if (!(typeof tile.cacheKey === 'string' && 'beingDrawn' in tile && Array.isArray(tiledImage._tilesToDraw))) {
                        $.console.error('[HyperBlendWebGLDrawer] OSD internals contract changed: ' +
                            'expected typeof tile.cacheKey === "string", "beingDrawn" in tile, ' +
                            'and Array.isArray(tiledImage._tilesToDraw)');
                    }
                }
                if (!tile.loaded) continue;

                // 3.4: cache lookup FIRST — a hit skips getDataToDraw + the instanceof
                // checks entirely (GPU→GPU rebind). getDataToDraw/instanceof and their
                // continues only run in the miss branch.
                var cacheKey = tile.cacheKey;
                var cached = this._tileCache.get(cacheKey);
                if (cached) {
                    // Cache hit — bind existing GPU texture (GPU→GPU, fast)
                    gl.bindTexture(gl.TEXTURE_2D, cached.texture);
                    cached.lastUsed = this._frameCount;
                    if (window.__hyperBenchEnabled) __bench.tileCacheHits++;
                } else {
                    // Cache miss — fetch source pixels, validate, then upload to GPU
                    var rendered = this.getDataToDraw(tile);
                    if (!rendered) continue;

                    var sourceEl = rendered.canvas || rendered;
                    if (!(sourceEl instanceof HTMLCanvasElement ||
                          sourceEl instanceof HTMLImageElement ||
                          sourceEl instanceof Image)) continue;

                    var tex = gl.createTexture();
                    gl.bindTexture(gl.TEXTURE_2D, tex);
                    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
                    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
                    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
                    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
                    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, sourceEl);
                    var bytes = (sourceEl.naturalWidth || sourceEl.width) * (sourceEl.naturalHeight || sourceEl.height) * 4;
                    this._tileCache.set(cacheKey, { texture: tex, lastUsed: this._frameCount, bytes: bytes });
                    this._tileCacheBytes += bytes;
                    if (window.__hyperBenchEnabled) __bench.tileUploads++;
                }

                // Tile position in viewport pixels — round to integers to prevent
                // sub-pixel gaps/overlaps between adjacent tiles (jitter fix)
                var px = Math.round(tile.position.x * pdr);
                var py = Math.round(tile.position.y * pdr);
                var pw = Math.round(tile.size.x * pdr);
                var ph = Math.round(tile.size.y * pdr);

                // 4 corners: TL, TR, BL, BR in pixel space (pre-allocated)
                var corners = this._corners;
                corners[0] = px;       corners[1] = py;        // TL
                corners[2] = px + pw;  corners[3] = py;        // TR
                corners[4] = px;       corners[5] = py + ph;   // BL
                corners[6] = px + pw;  corners[7] = py + ph;   // BR

                // Tile flip (mirror X around tile center)
                if (tile.flipped) {
                    var cx = px + pw / 2;
                    corners[0] = 2 * cx - corners[0];  // TL.x
                    corners[2] = 2 * cx - corners[2];  // TR.x
                    corners[4] = 2 * cx - corners[4];  // BL.x
                    corners[6] = 2 * cx - corners[6];  // BR.x
                }

                // TiledImage rotation around rotation point (pre-computed above loop)
                if (tiRotation !== 0) {
                    for (var c = 0; c < 8; c += 2) {
                        var dx = corners[c] - rpx;
                        var dy = corners[c+1] - rpy;
                        corners[c]   = rpx + dx * cos_ti - dy * sin_ti;
                        corners[c+1] = rpy + dx * sin_ti + dy * cos_ti;
                    }
                }

                // Viewport rotation around canvas center
                if (rotation !== 0) {
                    var ccx = canvasW / 2;
                    var ccy = canvasH / 2;
                    for (var c = 0; c < 8; c += 2) {
                        var dx = corners[c] - ccx;
                        var dy = corners[c+1] - ccy;
                        corners[c]   = ccx + dx * cos_r - dy * sin_r;
                        corners[c+1] = ccy + dx * sin_r + dy * cos_r;
                    }
                }

                // Viewport flip (mirror X)
                if (flipped) {
                    for (var c = 0; c < 8; c += 2) {
                        corners[c] = canvasW - corners[c];
                    }
                }

                // Reorder: corners is [TL, TR, BL, BR] → clipData needs [BL, BR, TL, TR]
                // to match _texBufferFBO vertex order (0,0  1,0  0,1  1,1)
                // Convert to clip space: pixel(0,0)=top → clip(-1,1)=top
                var cd = this._clipData;  // pre-allocated Float32Array(8)
                // BL
                cd[0] = (corners[4] / canvasW) * 2.0 - 1.0;
                cd[1] = 1.0 - (corners[5] / canvasH) * 2.0;
                // BR
                cd[2] = (corners[6] / canvasW) * 2.0 - 1.0;
                cd[3] = 1.0 - (corners[7] / canvasH) * 2.0;
                // TL
                cd[4] = (corners[0] / canvasW) * 2.0 - 1.0;
                cd[5] = 1.0 - (corners[1] / canvasH) * 2.0;
                // TR
                cd[6] = (corners[2] / canvasW) * 2.0 - 1.0;
                cd[7] = 1.0 - (corners[3] / canvasH) * 2.0;

                // Upload position data and draw
                gl.bufferSubData(gl.ARRAY_BUFFER, 0, cd);
                gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
            }

            gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        }

        // ---- DrawerBase helpers we inherit ----
        // _calculateCanvasSize, viewportToDrawerRectangle, viewportCoordToDrawerCoord
        // are all defined on DrawerBase and work as-is.

        // ---- Internal: evict stale tile textures from GPU cache ----
        _evictStaleTiles(viewportChanged) {
            // Skip eviction during active viewport changes (zoom/pan) to prevent
            // thrashing tiles that were just uploaded for the new viewport
            if (viewportChanged) {
                return;  // viewport is changing — defer eviction
            }

            var gl = this._gl;
            var maxAge = this._evictionMaxAge;
            var frame = this._frameCount;
            var cap = this._tileCacheCap;

            // Age-based eviction (collect keys first, then delete)
            var staleKeys = [];
            this._tileCache.forEach(function(entry, key) {
                if (frame - entry.lastUsed > maxAge) {
                    staleKeys.push(key);
                }
            });
            for (var si = 0; si < staleKeys.length; si++) {
                var stale = this._tileCache.get(staleKeys[si]);
                if (stale) {
                    gl.deleteTexture(stale.texture);
                    this._tileCacheBytes -= (stale.bytes || 0);
                }
                this._tileCache.delete(staleKeys[si]);
            }

            // Byte-budget + cap eviction (post-settle only — viewportChanged returns above).
            // Evict oldest LRU iteratively while over the byte budget OR over the entry cap.
            // Tiles bound this frame (lastUsed === _frameCount) are exempt so they are not
            // evicted out from under the current composite.
            var budget = this._tileCacheByteBudget;
            if (this._tileCacheBytes > budget || this._tileCache.size > cap) {
                var entries = [];
                this._tileCache.forEach(function(entry, key) {
                    entries.push({ key: key, lastUsed: entry.lastUsed });
                });
                entries.sort(function(a, b) { return a.lastUsed - b.lastUsed; });
                for (var i = 0; i < entries.length; i++) {
                    if (this._tileCacheBytes <= budget && this._tileCache.size <= cap) break;
                    var e = this._tileCache.get(entries[i].key);
                    if (!e) continue;
                    if (e.lastUsed === frame) continue; // exempt tiles bound this frame
                    gl.deleteTexture(e.texture);
                    this._tileCacheBytes -= (e.bytes || 0);
                    this._tileCache.delete(entries[i].key);
                }
            }
        }

        /**
         * Draw a debugging rectangle (optional, for compatibility)
         */
        drawDebuggingRect(rect) {
            // No-op: debugging is not supported in the WebGL blending drawer
        }
    };

    // =========================================================================
    //  OSD REGISTRATION
    //  Attach to the OpenSeadragon namespace so that OSD's determineDrawer()
    //  finds this class when the user specifies { drawer: 'hyperblend-webgl' }.
    // =========================================================================

    // -----------------------------------------------------------------------
    // Register with OpenSeadragon so that drawer: 'hyperblend-webgl' works.
    // determineDrawer() iterates OpenSeadragon.* looking for DrawerBase
    // subclasses whose getType() matches the requested string.
    // -----------------------------------------------------------------------
    $.HyperBlendWebGLDrawer = HyperBlendWebGLDrawer;

    // Also expose globally for convenience
    window.HyperBlendWebGLDrawer = HyperBlendWebGLDrawer;

}(OpenSeadragon));
