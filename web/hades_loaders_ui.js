import {
    HADES_THEME,
    setWidgetValue,
    drawRoundedRect,
    hideBackingWidget,
    applyNodeFrameStyle,
    createSpectralBannerWidget,
    createSpectralSliderWidget,
    createStyledComboWidget,
    createStyledToggleWidget,
    createAdvancedFoldRow,
    foldWhenAdvanced,
    finalizeHadesNode,
} from "./hades_widgets.js";

// =============================================================================
// HADES ANIMA LOADERS & SMART VAE DECODE UI (NODES 14 - 17)
// =============================================================================

function drawPill(ctx, x, y, text, color, tooltip = "", pillBounds = null) {
    ctx.font = "600 9px ui-monospace, Consolas, monospace";
    const tw = ctx.measureText(text).width + 12;
    drawRoundedRect(ctx, x, y, tw, 16, 4);
    ctx.fillStyle = `${color}22`;
    ctx.fill();
    ctx.strokeStyle = `${color}77`;
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.fillStyle = color;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(text, x + tw * 0.5, y + 8.5);
    if (pillBounds && tooltip) {
        pillBounds.push({ x, y, w: tw, h: 16, tooltip, color });
    }
    return tw + 5;
}

function migrateOutputSlot(node, oldName, newName) {
    if (!node || !Array.isArray(node.outputs)) return;
    const slot = node.outputs.find((o) => o && o.name === oldName);
    if (slot) {
        slot.name = newName;
        slot.localized_name = newName;
        slot.label = newName;
    }
}

const TAG_W = 66;

export function setupAnimaModelLoaderUI(node) {
    applyNodeFrameStyle(node);
    const wUnet = node.widgets?.find((w) => w.name === "unet_name");
    const wDtype = node.widgets?.find((w) => w.name === "weight_dtype");
    const wShift = node.widgets?.find((w) => w.name === "flow_shift");
    const wRemap = node.widgets?.find((w) => w.name === "auto_remap_diffusers");
    const wAdapter = node.widgets?.find((w) => w.name === "external_llm_adapter");

    [wUnet, wDtype, wShift, wRemap, wAdapter].forEach(hideBackingWidget);

    const bannerWidget = node.addCustomWidget(
        createSpectralBannerWidget(node, {
            title: "",
            accentColor: HADES_THEME.blue,
            customHeight: 52,
            actions: [
                {
                    label: "Reset 3.0",
                    tooltip: `<strong>Reset Model Parameters</strong><br>Restores default Flow Shift (3.00), Weight Precision (default), and enables 24-Rule Auto-Remap.`,
                    onClick: (n) => {
                        setWidgetValue(wShift, 3.0, n);
                        setWidgetValue(wDtype, "default", n);
                        setWidgetValue(wRemap, true, n);
                    },
                },
                {
                    label: "Default",
                    tooltip: `<strong>Native Checkpoint Precision</strong><br>Loads model weights with their original precision (bfloat16, fp16, or fp8).`,
                    onClick: (n) => setWidgetValue(wDtype, "default", n),
                    isActive: () => wDtype?.value === "default",
                },
                {
                    label: "BF16",
                    tooltip: `<strong>Bfloat16 Precision</strong><br>16-bit brain float for high dynamic range and numerical stability.`,
                    onClick: (n) => setWidgetValue(wDtype, "bfloat16", n),
                    isActive: () => wDtype?.value === "bfloat16",
                },
                {
                    label: "FP8",
                    tooltip: `<strong>FP8 e4m3fn Quantization</strong><br>8-bit floating point format for ultra-low VRAM GPUs.`,
                    onClick: (n) => setWidgetValue(wDtype, "fp8_e4m3fn", n),
                    isActive: () => wDtype?.value === "fp8_e4m3fn",
                },
            ],
            drawCustomHUD: (ctx, rect, n, pillBounds) => {
                const isNarrow = rect.w < 270;
                let cx = rect.x + 6;
                const cy = rect.y + (rect.h - 16) * 0.5;
                const dtypeVal = String(wDtype?.value || "default").toUpperCase();
                const shiftVal = Number(wShift?.value ?? 3.0).toFixed(2);
                cx += drawPill(
                    ctx,
                    cx,
                    cy,
                    isNarrow ? dtypeVal : `DTYPE: ${dtypeVal}`,
                    HADES_THEME.cyan,
                    `<strong>Active Weight Precision</strong><br>Current precision format for the loaded DiT weights in VRAM.`,
                    pillBounds
                );
                cx += drawPill(
                    ctx,
                    cx,
                    cy,
                    isNarrow ? `S: ${shiftVal}` : `SHIFT: ${shiftVal} (m=1.0)`,
                    HADES_THEME.blue,
                    `<strong>Active Flow Shift</strong><br>Time-step density warping multiplier (calibrated native = 3.00).`,
                    pillBounds
                );
                cx += drawPill(
                    ctx,
                    cx,
                    cy,
                    wRemap?.value ? (isNarrow ? "24-REMAP" : "24-RULE REMAP") : "RAW KEYS",
                    wRemap?.value ? HADES_THEME.emerald : HADES_THEME.amber,
                    `<strong>Diffusers Key Converter</strong><br>Active: on-the-fly 24-rule key translation for official Diffusers checkpoints.`,
                    pillBounds
                );
                if (wAdapter?.value && wAdapter.value !== "None") {
                    drawPill(
                        ctx,
                        cx,
                        cy,
                        isNarrow ? "ADPT" : "EXT ADAPTER",
                        HADES_THEME.purple,
                        `<strong>External llm_adapter</strong><br>Conditioner layer injection for Anima 3.8B or hybrid text conditioning.`,
                        pillBounds
                    );
                }
            },
        })
    );

    const unetWidget = wUnet
        ? node.addCustomWidget(
              createStyledComboWidget(node, wUnet, {
                  tag: "MODEL",
                  tagColor: HADES_THEME.blue,
                  tagWidth: TAG_W,
                  label: "",
                  cleanFileNames: true,
                  tooltip: `<strong>Anima Diffusion Transformer</strong><br>Select an Anima DiT model checkpoint (Base 2B, Aesthetic, Turbo, Lightning, 2.9B, or 3.8B).`,
              })
          )
        : null;

    const dtypeWidget = wDtype
        ? node.addCustomWidget(
              createStyledComboWidget(node, wDtype, {
                  tag: "DTYPE",
                  tagColor: HADES_THEME.cyan,
                  tagWidth: TAG_W,
                  label: "",
                  tooltip: `<strong>Weight Precision</strong><br>Precision for loading the DiT weights into VRAM.<br><span style="color:#8fb4f0">• default:</span> Preserves checkpoint native precision.<br><span style="color:#8fb4f0">• bfloat16:</span> Native 16-bit brain float.<br><span style="color:#8fb4f0">• fp8_e4m3fn:</span> Low-VRAM 8-bit quantization.`,
              })
          )
        : null;

    const shiftWidget = wShift
        ? node.addCustomWidget(
              createSpectralSliderWidget(node, wShift, {
                  tag: "SHIFT",
                  color: HADES_THEME.amber,
                  tagWidth: TAG_W,
                  label: "",
                  min: 0.5,
                  max: 10.0,
                  visMin: 1.0,
                  visMax: 10.0,
                  step: 0.05,
                  defaultVal: 3.0,
                  tooltip: `<strong>Rectified Flow Shift (multiplier=1.0)</strong><br>Time-step density warping for Anima's continuous flow formulation.<br><span style="color:#8fb4f0">• Default: 3.00</span> calibrated baseline for optimal contrast and anatomy.`,
              })
          )
        : null;

    const remapWidget = wRemap
        ? node.addCustomWidget(
              createStyledToggleWidget(node, wRemap, {
                  tag: "CONV",
                  color: HADES_THEME.emerald,
                  tagWidth: TAG_W,
                  label: "",
                  onText: "AUTO REMAP",
                  offText: "BYPASS",
                  tooltip: `<strong>24-Rule Diffusers Auto-Remap</strong><br>Automatically converts official Diffusers DiT key format to ComfyUI native format on-the-fly, preventing missing block errors.`,
              })
          )
        : null;

    const adapterWidget = wAdapter
        ? node.addCustomWidget(
              createStyledComboWidget(node, wAdapter, {
                  tag: "ADPT",
                  tagColor: HADES_THEME.purple,
                  tagWidth: TAG_W,
                  label: "",
                  cleanFileNames: true,
                  tooltip: `<strong>External llm_adapter Injection</strong><br>Optional llm_adapter layer injection for Anima 3.8B or hybrid text conditioning architectures.`,
              })
          )
        : null;

    node.widgets = [
        bannerWidget,
        unetWidget,
        dtypeWidget,
        shiftWidget,
        remapWidget,
        adapterWidget,
        wUnet,
        wDtype,
        wShift,
        wRemap,
        wAdapter,
    ].filter(Boolean);

    migrateOutputSlot(node, "model_info", "info");

    const origConfigure = node.configure;
    node.configure = function (info) {
        if (origConfigure) origConfigure.apply(this, arguments);
        migrateOutputSlot(this, "model_info", "info");
        this.setDirtyCanvas?.(true, true);
    };

    const origOnConfigure = node.onConfigure;
    node.onConfigure = function () {
        if (origOnConfigure) origOnConfigure.apply(this, arguments);
        migrateOutputSlot(this, "model_info", "info");
        this.setDirtyCanvas?.(true, true);
    };

    finalizeHadesNode(node, 420);
}

export function setupAnimaCLIPLoaderUI(node) {
    applyNodeFrameStyle(node);
    const wClip = node.widgets?.find((w) => w.name === "clip_name");
    const wDevice = node.widgets?.find((w) => w.name === "device_mode");
    const wPrec = node.widgets?.find((w) => w.name === "precision");
    const wGuard = node.widgets?.find((w) => w.name === "strict_qwen3_guard");

    [wClip, wDevice, wPrec, wGuard].forEach(hideBackingWidget);

    const bannerWidget = node.addCustomWidget(
        createSpectralBannerWidget(node, {
            title: "",
            accentColor: HADES_THEME.cyan,
            customHeight: 52,
            actions: [
                {
                    label: "GPU Dyn",
                    tooltip: `<strong>GPU Dynamic Offload</strong><br>Loads Qwen3 into GPU VRAM for conditioning and offloads when idle.`,
                    onClick: (n) => setWidgetValue(wDevice, "default (GPU Dynamic)", n),
                    isActive: () => wDevice?.value === "default (GPU Dynamic)",
                },
                {
                    label: "CPU Safe",
                    tooltip: `<strong>CPU Low-VRAM Safe</strong><br>Keeps Qwen3 in system RAM to preserve maximum GPU memory for generation.`,
                    onClick: (n) => setWidgetValue(wDevice, "cpu (Low-VRAM 6GB Safe)", n),
                    isActive: () => wDevice?.value === "cpu (Low-VRAM 6GB Safe)",
                },
                {
                    label: "Auto Prec",
                    tooltip: `<strong>Auto Precision</strong><br>Automatically matches text encoder precision to GPU hardware capability.`,
                    onClick: (n) => setWidgetValue(wPrec, "auto", n),
                    isActive: () => wPrec?.value === "auto",
                },
                {
                    label: "BF16",
                    tooltip: `<strong>Bfloat16 Precision</strong><br>Computes embeddings in 16-bit brain float.`,
                    onClick: (n) => setWidgetValue(wPrec, "bfloat16", n),
                    isActive: () => wPrec?.value === "bfloat16",
                },
            ],
            drawCustomHUD: (ctx, rect, n, pillBounds) => {
                const isNarrow = rect.w < 270;
                let cx = rect.x + 6;
                const cy = rect.y + (rect.h - 16) * 0.5;
                const isCpu = String(wDevice?.value || "").startsWith("cpu");
                const precVal = String(wPrec?.value || "auto").toUpperCase();
                cx += drawPill(
                    ctx,
                    cx,
                    cy,
                    wGuard?.value ? (isNarrow ? "1024d GUARD" : "QWEN3 (1024d) GUARD") : "GUARD OFF",
                    wGuard?.value ? HADES_THEME.emerald : HADES_THEME.amber,
                    `<strong>Qwen3-0.6B Dimension Guard</strong><br>Active: validates 1024-dim hidden size to prevent mismatch crashes.`,
                    pillBounds
                );
                cx += drawPill(
                    ctx,
                    cx,
                    cy,
                    isCpu ? "CPU SAFE" : (isNarrow ? "GPU DYN" : "GPU DYNAMIC"),
                    isCpu ? HADES_THEME.purple : HADES_THEME.blue,
                    `<strong>Active Execution Device</strong><br>Device where prompt embeddings are currently calculated.`,
                    pillBounds
                );
                drawPill(
                    ctx,
                    cx,
                    cy,
                    isNarrow ? precVal : `PREC: ${precVal}`,
                    HADES_THEME.cyan,
                    `<strong>Text Encoder Precision</strong><br>Numerical precision for text encoder inference.`,
                    pillBounds
                );
            },
        })
    );

    const clipWidget = wClip
        ? node.addCustomWidget(
              createStyledComboWidget(node, wClip, {
                  tag: "QWEN",
                  tagColor: HADES_THEME.cyan,
                  tagWidth: TAG_W,
                  label: "",
                  cleanFileNames: true,
                  tooltip: `<strong>Qwen3-0.6B Text Encoder</strong><br>Anima's native 1024-dim text encoder model file.`,
              })
          )
        : null;

    const deviceWidget = wDevice
        ? node.addCustomWidget(
              createStyledComboWidget(node, wDevice, {
                  tag: "DEV",
                  tagColor: HADES_THEME.blue,
                  tagWidth: TAG_W,
                  label: "",
                  tooltip: `<strong>Execution Device Mode</strong><br><span style="color:#8fb4f0">• default (GPU Dynamic):</span> Moves text encoder to GPU during prompt conditioning, then offloads when idle.<br><span style="color:#8fb4f0">• cpu:</span> Keeps text encoder in system RAM to preserve maximum GPU VRAM.`,
              })
          )
        : null;

    const precWidget = wPrec
        ? node.addCustomWidget(
              createStyledComboWidget(node, wPrec, {
                  tag: "PREC",
                  tagColor: HADES_THEME.purple,
                  tagWidth: TAG_W,
                  label: "",
                  tooltip: `<strong>Compute Precision</strong><br>Calculation precision for prompt conditioning embeddings (auto, bfloat16, fp16, fp32).`,
              })
          )
        : null;

    const guardWidget = wGuard
        ? node.addCustomWidget(
              createStyledToggleWidget(node, wGuard, {
                  tag: "SHLD",
                  color: HADES_THEME.emerald,
                  tagWidth: TAG_W,
                  label: "",
                  onText: "1024d LOCKED",
                  offText: "UNCHECKED",
                  tooltip: `<strong>Strict Qwen3-0.6B (1024d) Guard</strong><br>Blocks incompatible CLIP, T5, or Qwen2.5-7B models that would cause shape mismatch crashes in Anima.`,
              })
          )
        : null;

    node.widgets = [
        bannerWidget,
        clipWidget,
        deviceWidget,
        precWidget,
        guardWidget,
        wClip,
        wDevice,
        wPrec,
        wGuard,
    ].filter(Boolean);

    migrateOutputSlot(node, "clip_info", "info");

    const origConfigure = node.configure;
    node.configure = function (info) {
        if (origConfigure) origConfigure.apply(this, arguments);
        migrateOutputSlot(this, "clip_info", "info");
        this.setDirtyCanvas?.(true, true);
    };

    const origOnConfigure = node.onConfigure;
    node.onConfigure = function () {
        if (origOnConfigure) origOnConfigure.apply(this, arguments);
        migrateOutputSlot(this, "clip_info", "info");
        this.setDirtyCanvas?.(true, true);
    };

    finalizeHadesNode(node, 420);
}

export function setupAnimaVAELoaderUI(node) {
    applyNodeFrameStyle(node);
    const wVae = node.widgets?.find((w) => w.name === "vae_name");
    const wPrec = node.widgets?.find((w) => w.name === "vae_precision");

    [wVae, wPrec].forEach(hideBackingWidget);

    const bannerWidget = node.addCustomWidget(
        createSpectralBannerWidget(node, {
            title: "",
            accentColor: HADES_THEME.emerald,
            customHeight: 52,
            actions: [
                {
                    label: "BF16 (Rec)",
                    tooltip: `<strong>Bfloat16 Native Precision</strong><br>Officially recommended native precision for 16-channel Wan2.1 VAE.`,
                    onClick: (n) => setWidgetValue(wPrec, "bfloat16 (Recommended Wan21)", n),
                    isActive: () => wPrec?.value === "bfloat16 (Recommended Wan21)",
                },
                {
                    label: "FP32",
                    tooltip: `<strong>Float32 High Precision</strong><br>Forces 32-bit floating point to eliminate potential rounding artifacts.`,
                    onClick: (n) => setWidgetValue(wPrec, "float32", n),
                    isActive: () => wPrec?.value === "float32",
                },
                {
                    label: "FP16",
                    tooltip: `<strong>Float16 Precision</strong><br>Standard 16-bit half precision.`,
                    onClick: (n) => setWidgetValue(wPrec, "float16", n),
                    isActive: () => wPrec?.value === "float16",
                },
            ],
            drawCustomHUD: (ctx, rect, n, pillBounds) => {
                const isNarrow = rect.w < 270;
                const isTiny = rect.w < 240;
                let cx = rect.x + 6;
                const cy = rect.y + (rect.h - 16) * 0.5;
                const rawPrec = String(wPrec?.value || "bfloat16").split(" ")[0].toUpperCase();
                const precPill =
                    rawPrec === "BFLOAT16" ? "BF16" : rawPrec === "FLOAT32" ? "FP32" : rawPrec === "FLOAT16" ? "FP16" : rawPrec;
                const wanPill = isTiny ? "16CH" : isNarrow ? "16CH WAN21" : "16CH WAN2.1 ONLY";
                const spPill = isTiny ? "8x" : "8x SPATIAL";
                cx += drawPill(
                    ctx,
                    cx,
                    cy,
                    wanPill,
                    HADES_THEME.emerald,
                    `<strong>16-Channel Wan2.1 Architecture</strong><br>Anima requires 16-channel latents. Prevents 64-channel Qwen-Image 2.1 mismatch crashes.`,
                    pillBounds
                );
                cx += drawPill(
                    ctx,
                    cx,
                    cy,
                    spPill,
                    HADES_THEME.cyan,
                    `<strong>8x Spatial Downsampling</strong><br>Wan2.1 VAE downsamples latents by 8x spatially (e.g. 1024px -> 128px latent).`,
                    pillBounds
                );
                drawPill(
                    ctx,
                    cx,
                    cy,
                    precPill,
                    HADES_THEME.blue,
                    `<strong>Active RMSNorm Precision</strong><br>Current precision used for VAE decoding operations.`,
                    pillBounds
                );
            },
        })
    );

    const vaeWidget = wVae
        ? node.addCustomWidget(
              createStyledComboWidget(node, wVae, {
                  tag: "VAE",
                  tagColor: HADES_THEME.emerald,
                  tagWidth: TAG_W,
                  label: "",
                  cleanFileNames: true,
                  tooltip: `<strong>16-Channel Wan2.1 VAE Checkpoint</strong><br>Anima requires the Wan2.1 16-channel VAE. Incompatible 64-channel Qwen2.1 VAEs are blocked automatically.`,
              })
          )
        : null;

    const precWidget = wPrec
        ? node.addCustomWidget(
              createStyledComboWidget(node, wPrec, {
                  tag: "PREC",
                  tagColor: HADES_THEME.blue,
                  tagWidth: TAG_W,
                  label: "",
                  tooltip: `<strong>Wan2.1 RMSNorm Precision</strong><br>Precision for VAE RMSNorm and convolutional layers.<br><span style="color:#8fb4f0">• bfloat16:</span> Officially recommended native precision for Wan2.1 VAE.`,
              })
          )
        : null;

    node.widgets = [
        bannerWidget,
        vaeWidget,
        precWidget,
        wVae,
        wPrec,
    ].filter(Boolean);

    migrateOutputSlot(node, "vae_info", "info");

    const origConfigure = node.configure;
    node.configure = function (info) {
        if (origConfigure) origConfigure.apply(this, arguments);
        migrateOutputSlot(this, "vae_info", "info");
        this.setDirtyCanvas?.(true, true);
    };

    const origOnConfigure = node.onConfigure;
    node.onConfigure = function () {
        if (origOnConfigure) origOnConfigure.apply(this, arguments);
        migrateOutputSlot(this, "vae_info", "info");
        this.setDirtyCanvas?.(true, true);
    };

    finalizeHadesNode(node, 420);
}

export function setupAnimaVAEDecodeUI(node) {
    applyNodeFrameStyle(node);
    const wMode = node.widgets?.find((w) => w.name === "decode_mode");
    const wTile = node.widgets?.find((w) => w.name === "tile_size_px");
    const wOverlap = node.widgets?.find((w) => w.name === "tile_overlap_px");
    const wThresh = node.widgets?.find((w) => w.name === "auto_tile_mp_threshold");

    [wMode, wTile, wOverlap, wThresh].forEach(hideBackingWidget);

    const bannerWidget = node.addCustomWidget(
        createSpectralBannerWidget(node, {
            title: "",
            accentColor: HADES_THEME.emerald,
            customHeight: 52,
            actions: [
                {
                    label: "Auto",
                    onClick: (n) => {
                        setWidgetValue(wMode, "Auto Smart-Tile (VRAM & HiRes Aware)", n);
                    },
                },
                {
                    label: "6GB Safe",
                    onClick: (n) => {
                        setWidgetValue(wMode, "Force Seamless Tiled (Low-VRAM 6GB Safe)", n);
                        setWidgetValue(wTile, 512, n);
                        setWidgetValue(wOverlap, 64, n);
                    },
                },
                {
                    label: "Direct",
                    onClick: (n) => {
                        setWidgetValue(wMode, "Direct Full Decode (Max Speed)", n);
                    },
                },
            ],
            drawCustomHUD: (ctx, rect) => {
                const isNarrow = rect.w < 260;
                let cx = rect.x + 6;
                const cy = rect.y + (rect.h - 16) * 0.5;
                const tileVal = wTile?.value ?? 512;
                const ovlVal = wOverlap?.value ?? 64;
                const mpVal = Number(wThresh?.value ?? 1.35).toFixed(2);
                cx += drawPill(ctx, cx, cy, isNarrow ? `${tileVal}/${ovlVal}px` : `TILE: ${tileVal}px / ${ovlVal}px`, HADES_THEME.cyan);
                drawPill(ctx, cx, cy, isNarrow ? `>${mpVal} MP` : `AUTO > ${mpVal} MP`, HADES_THEME.blue);
            },
        })
    );

    const TAG_W = 66;

    const modeWidget = wMode
        ? node.addCustomWidget(
              createStyledComboWidget(node, wMode, {
                  tag: "MODE",
                  tagColor: HADES_THEME.emerald,
                  tagWidth: TAG_W,
                  label: "",
                  tooltip: `<strong>Decode Mode (Strategy)</strong><br>• <strong>Auto Smart-Tile:</strong> Automatically enables seamless tiling only when image exceeds AUTO-MP threshold.<br>• <strong>6GB Safe:</strong> Forces tiling on all resolutions to prevent VRAM spikes.<br>• <strong>Direct Full Decode:</strong> Decodes in a single un-tiled pass for maximum speed.`,
              })
          )
        : null;

    const tileWidget = wTile
        ? node.addCustomWidget(
              createSpectralSliderWidget(node, wTile, {
                  tag: "TILE",
                  rangeTag: "TILE",
                  tagWidth: TAG_W,
                  label: "",
                  color: HADES_THEME.cyan,
                  min: 256,
                  max: 2048,
                  visMin: 256,
                  visMax: 2048,
                  step: 64,
                  defaultVal: 512,
                  decimals: 0,
                  isInt: true,
                  tooltip: `<strong>Spatial Tile Size (px)</strong><br>Pixel dimension of each square patch decoded independently.<br><span style="color:#8fb4f0">• Smaller (256–512px):</span> Drastically reduces VRAM usage (safe for 6GB–8GB GPUs).<br><span style="color:#8fb4f0">• Larger (768–1024px):</span> Faster decoding and fewer tile boundaries if VRAM permits.`,
              })
          )
        : null;

    const overlapWidget = wOverlap
        ? node.addCustomWidget(
              createSpectralSliderWidget(node, wOverlap, {
                  tag: "OVERLAP",
                  rangeTag: "OVERLAP",
                  tagWidth: TAG_W,
                  label: "",
                  color: HADES_THEME.blue,
                  min: 32,
                  max: 512,
                  visMin: 32,
                  visMax: 512,
                  step: 32,
                  defaultVal: 64,
                  decimals: 0,
                  isInt: true,
                  tooltip: `<strong>Tile Blend Overlap (px)</strong><br>Margin of overlapping pixels between adjacent tiles.<br><span style="color:#8fb4f0">• Edge Feathering:</span> Blends boundaries with smooth cosine/linear weighting.<br>Prevents visible seams, grid artifacts, or luminance lines across tile borders.`,
              })
          )
        : null;

    const threshWidget = wThresh
        ? node.addCustomWidget(
              createSpectralSliderWidget(node, wThresh, {
                  tag: "AUTO-MP",
                  rangeTag: "AUTO-MP",
                  tagWidth: TAG_W,
                  label: "",
                  color: HADES_THEME.emerald,
                  min: 0.5,
                  max: 4.0,
                  visMin: 0.5,
                  visMax: 4.0,
                  step: 0.05,
                  defaultVal: 1.35,
                  tooltip: `<strong>Auto-Tile Resolution Threshold (Megapixels)</strong><br>Resolution cutoff (W × H / 1M) triggering tiled decoding in Auto mode.<br><span style="color:#8fb4f0">• Below threshold (e.g. 1024×1024 = 1.05 MP):</span> Direct fast decode.<br><span style="color:#8fb4f0">• Above threshold (e.g. 1536×1536 = 2.36 MP):</span> Activates seamless tiling to prevent VRAM OOM.`,
              })
          )
        : null;

    node.widgets = [
        bannerWidget,
        modeWidget,
        tileWidget,
        overlapWidget,
        threshWidget,
        wMode,
        wTile,
        wOverlap,
        wThresh,
    ].filter(Boolean);

    finalizeHadesNode(node, 420);
}

export function setupAnimaLoaderUI(node) {
    applyNodeFrameStyle(node);
    const names = ["model_name", "clip_name", "vae_name", "weight_dtype", "flow_shift", "clip_device"];
    const [wModel, wClip, wVae, wDtype, wShift, wDevice] = names.map((name) => node.widgets.find((w) => w.name === name));
    [wModel, wClip, wVae, wDtype, wShift, wDevice].forEach(hideBackingWidget);

    // The registered definition, not the node's: ComfyUI's refresh (R) registers a new one
    const includes = (part) => {
        const options = LiteGraph.registered_node_types[node.type]?.nodeData?.input?.required?.model_name?.[1];
        return Boolean(options?.included?.[wModel.value]?.includes(part));
    };
    const fileRow = (widget, tag, part) =>
        createStyledComboWidget(node, widget, {
            tag,
            tagWidth: TAG_W,
            cleanFileNames: true,
            isDisabled: part ? () => includes(part) : null,
            disabledText: "included in the model file",
        });
    node.addCustomWidget(fileRow(wModel, "MODEL"));
    node.addCustomWidget(fileRow(wClip, "TEXT ENC", "clip"));
    node.addCustomWidget(fileRow(wVae, "VAE", "vae"));

    const advanced = [
        createStyledComboWidget(node, wDtype, { tag: "DTYPE", tagWidth: TAG_W }),
        createSpectralSliderWidget(node, wShift, {
            tag: "SHIFT", tagWidth: TAG_W, label: "", min: 0.5, max: 10.0, visMin: 1.0, visMax: 10.0, step: 0.05, defaultVal: 3.0,
        }),
        createStyledComboWidget(node, wDevice, { tag: "TE DEVICE", tagWidth: TAG_W }),
    ];
    advanced.forEach((row) => node.addCustomWidget(foldWhenAdvanced(node, row)));
    node.addCustomWidget(createAdvancedFoldRow(advanced.length));
    finalizeHadesNode(node, 420);
}

export const LOADER_NODE_DISPATCH = {
    HaDeSAnimaLoader: setupAnimaLoaderUI,
    HaDeSAnimaModelLoader: setupAnimaModelLoaderUI,
    HaDeSAnimaCLIPLoader: setupAnimaCLIPLoaderUI,
    HaDeSAnimaVAELoader: setupAnimaVAELoaderUI,
    HaDeSAnimaVAEDecode: setupAnimaVAEDecodeUI,
};
