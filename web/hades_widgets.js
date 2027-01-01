import { app } from "../../scripts/app.js";

// =============================================================================
// HADES UI - DESIGN TOKENS & CORE CANVAS HELPERS
// =============================================================================
// One neutral surface scale and a single accent. Green / amber / red are reserved for state (ok / warning / error);
// the legacy hue names map onto that small palette so every node shares the same restrained look.
const ACCENT = "#6d9eeb";
export const HADES_THEME = {
    bgNode: "#17191e",
    bgPanel: "#1e2127",
    bgControl: "#15171b",
    bgControlHover: "#24282f",
    borderSubtle: "#2a2e36",
    borderActive: "#6d9eeb66",
    textPrimary: "#e4e7ec",
    textSecondary: "#a0a7b3",
    textMuted: "#6b717c",
    accent: ACCENT,
    ok: "#62b58f",
    warn: "#d6a24e",
    danger: "#d9706a",
    blue: ACCENT,
    cyan: ACCENT,
    purple: ACCENT,
    emerald: "#62b58f",
    amber: "#d6a24e",
    rose: "#d9706a",
};

export const HADES_FONT = {
    label: "600 9px Inter, system-ui, -apple-system, 'Segoe UI', sans-serif",
    text: "11px Inter, system-ui, -apple-system, 'Segoe UI', sans-serif",
    value: "11px ui-monospace, 'SFMono-Regular', Consolas, 'Liberation Mono', monospace",
    small: "500 9.5px Inter, system-ui, -apple-system, 'Segoe UI', sans-serif",
};

// Block-group hues encode data (they match the 34-block bar chart), so they stay distinct but desaturated.
export const GROUP_META = {
    base_ratio:                { tag: "BASE", range: "GLOBAL", color: "#8b93a1", indices: [] },
    BLOCKS_Layout_Geometry:    { tag: "GEOM", range: "B00–04", color: "#6d8fd6", indices: [0, 1, 2, 3, 4] },
    BLOCKS_Global_Composition: { tag: "COMP", range: "B05–09", color: "#5fa3b5", indices: [5, 6, 7, 8, 9] },
    BLOCKS_Subject_Identity:   { tag: "IDEN", range: "B10–14", color: "#8a84cf", indices: [10, 11, 12, 13, 14] },
    BLOCKS_Material_Substance: { tag: "MATS", range: "B15–19", color: "#62a88a", indices: [15, 16, 17, 18, 19] },
    BLOCKS_Art_Style_Medium:   { tag: "STYL", range: "B20–23", color: "#a786c4", indices: [20, 21, 22, 23] },
    BLOCKS_Lighting_Sharpness: { tag: "LIGH", range: "B24–27", color: "#c49a5a", indices: [24, 25, 26, 27] },
    ADAPTER_Text_Alignment:    { tag: "ADPT", range: "B28–33", color: "#c07a98", indices: [28, 29, 30, 31, 32, 33] },
};

export const CLIP_GROUP_META = {
    base_ratio:        { tag: "BASE", range: "GLOBAL", label: "Base Fallback Ratio", color: "#8b93a1" },
    vocab_embeddings:  { tag: "TOKS", range: "EMBED",  label: "Token Embeddings", color: "#6d8fd6" },
    syntax_rigidity:   { tag: "EARL", range: "0–35%",  label: "Early Layers", color: "#5fa3b5" },
    semantic_focus:    { tag: "MIDL", range: "35–72%", label: "Middle Layers", color: "#62a88a" },
    style_abstraction: { tag: "LATE", range: "72%+",   label: "Late Layers (strongest)", color: "#a786c4" },
    final_projections: { tag: "NORM", range: "OUT",    label: "Final Norm", color: "#c49a5a" },
};

// Shared row furniture: flat row surface + quiet uppercase label column (+ optional data-color marker).
function drawRowSurface(ctx, x, y, w, h) {
    drawRoundedRect(ctx, x, y, w, h, 4);
    ctx.fillStyle = HADES_THEME.bgPanel;
    ctx.fill();
    ctx.strokeStyle = HADES_THEME.borderSubtle;
    ctx.lineWidth = 1;
    ctx.stroke();
}

function drawRowLabel(ctx, x, y, h, labelW, text, marker = null) {
    if (marker) {
        drawRoundedRect(ctx, x + 4, y + 6, 3, h - 12, 1.5);
        ctx.fillStyle = marker;
        ctx.fill();
    }
    ctx.save();
    ctx.beginPath();
    ctx.rect(x, y, labelW, h);
    ctx.clip();
    ctx.font = HADES_FONT.label;
    if ("letterSpacing" in ctx) ctx.letterSpacing = "0.6px";
    ctx.fillStyle = HADES_THEME.textMuted;
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(String(text).toUpperCase(), x + (marker ? 12 : 9), y + h * 0.5 + 0.5);
    ctx.restore();
}

// Snap a free-form drag value onto the widget step grid (relative to min) before clamping.
function snapToStep(value, min, step) {
    if (!step) return value;
    return min + Math.round((value - min) / step) * step;
}

// Shared layout finalizer: enforce a real minimum width (computeSize drives LiteGraph's resize handle),
// keep saved workflow sizes, and never shrink below the content height. Call after all widgets are added.
export function finalizeHadesNode(node, minW) {
    const origComputeSize = node.computeSize;
    node.computeSize = function () {
        const sz = origComputeSize.apply(this, arguments);
        sz[0] = Math.max(sz[0], minW);
        return sz;
    };
    const origOnResize = node.onResize;
    node.onResize = function (size) {
        origOnResize?.apply(this, arguments);
        size[0] = Math.max(size[0], minW);
    };
    const origOnConfigure = node.onConfigure;
    node.onConfigure = function () {
        origOnConfigure?.apply(this, arguments);
        this.size[0] = Math.max(this.size[0], minW);
        this.size[1] = Math.max(this.size[1], this.computeSize()[1]);
    };
    // Frontend-driven value changes (control_after_generate, links) only fire the backing widget callback.
    for (const w of node.widgets || []) {
        if (!w._isHadesBacking) continue;
        const origCallback = w.callback;
        w.callback = function () {
            const r = origCallback?.apply(this, arguments);
            redrawVueWidgets(node);
            return r;
        };
    }
    const sz = node.computeSize();
    node.setSize([Math.max(minW, node.size?.[0] || 0), sz[1] + 8]);
}

export function formatCleanLabel(rawName, emptyText = "— None —") {
    if (!rawName || rawName === "None") return emptyText;
    const base = String(rawName).split(/[\\/]/).pop();
    return base.replace(/\.(safetensors|ckpt|pt|bin)$/i, "");
}

export function clampNum(val, min, max, decimals = 2) {
    const num = Number(val);
    if (Number.isNaN(num)) return min;
    const clamped = Math.max(min, Math.min(max, num));
    const factor = 10 ** decimals;
    return Math.round(clamped * factor) / factor;
}

// A row whose input is linked: since frontend 1.59 a widget suppressed by its connection is not drawn if it is a custom one,
// which left a blank row where the cable came in. The row stays, faded by the frontend, and says where its value comes from.
function drawLinkedRows(widget) {
    if (!widget._hadesBackingWidget) return;
    Object.defineProperty(widget, "connectionSuppressed", { get: () => false, set() {}, configurable: true });
    const { draw, mouse } = widget;
    const isLinked = (w, node) => node?.getSlotFromWidget?.(w)?.link != null;
    // Nodes 2.0 still sends the pointer to a linked row
    if (mouse) widget.mouse = function (event, pos, node) { return isLinked(this, node) ? false : mouse.call(this, event, pos, node); };
    widget.draw = function (ctx, node, width, y, ...rest) {
        if (!isLinked(this, node)) return draw.call(this, ctx, node, width, y, ...rest);
        const x = 12, w = width - 24, h = 24;
        const tag = String(this._hadesTag).toUpperCase();
        ctx.save();
        drawRowSurface(ctx, x, y + 2, w, h);
        ctx.font = HADES_FONT.label;
        const tagW = Math.max(w < 280 ? 48 : 56, ctx.measureText(tag).width + tag.length * 0.6 + 14);  // 0.6: the label's letter spacing
        drawRowLabel(ctx, x, y + 2, h, tagW, tag);
        ctx.font = `italic ${HADES_FONT.text}`;
        ctx.fillStyle = HADES_THEME.textSecondary;
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText(this._linkedText?.() ?? "from the linked input", x + tagW + 10, y + 2 + h / 2 + 0.5);
        ctx.restore();
    };
}

// Vue nodes paint each legacy widget into its own <canvas> (WidgetLegacy), sized from getBoundingClientRect(),
// which includes the graph zoom. Re-fit it to its CSS layout width so drawn bounds match pointer offsets at any zoom.
// ComfyUI's side panel paints the same widget into one more canvas, in both renderers. A row's click areas belong to the
// canvas that painted it last, and triggerDraw only repaints the last one mounted (none once the panel closes).
const measureCtx = document.createElement("canvas").getContext("2d");

function wrapVueWidgetDraw(widget) {
    const { draw, mouse } = widget;
    const painted = new Map();
    const tops = new WeakMap();
    let lastCanvas = null;
    // Since frontend 1.62 a row is drawn at its height in the node, on a canvas moved up by as much: canvas y = row y + this
    widget._canvasTop = (el) => tops.get(el) ?? 0;
    widget._repaintCanvases = function (node) {
        for (const [el, args] of painted) {
            if (el === app.canvas?.canvas) continue;
            if (!el.isConnected) {
                painted.delete(el);
                continue;
            }
            const ratio = el.width / args[0];
            const height = Math.max(0, this.computedHeight ?? this.computeSize(args[0])[1]);
            if (height !== args[2]) {
                args[2] = height;
                el.height = height && (height + 2) * ratio;
                el.parentElement.style.minHeight = `${height}px`;
            }
            el.width = el.width;  // clears it and its transform
            const ctx = el.getContext("2d");
            ctx.setTransform(ratio, 0, 0, ratio, 0, this._canvasTop(el) * ratio);
            lastCanvas = el;
            draw.call(this, ctx, node, ...args);
        }
    };
    widget._useCanvas = function (el, node) {
        const args = painted.get(el);
        if (!args || el === lastCanvas) return;
        lastCanvas = el;
        draw.call(this, measureCtx, node, ...args);
    };
    if (mouse) widget.mouse = function (event, pos, node) {
        // Nodes 2.0 also sends the right click, which opens the node's menu
        if (event.button === 2) return false;
        this._useCanvas(event.target, node);
        return mouse.call(this, event, pos, node);
    };
    widget.draw = function (ctx, node, width, y, height) {
        const el = ctx.canvas;
        if (LiteGraph.vueNodesMode && el !== app.canvas?.canvas) {
            el._hadesWidget = this;
            const { d, f } = ctx.getTransform();
            tops.set(el, f / d);
            if (el.clientWidth && Math.abs(el.clientWidth - width) > 1) {
                const ratio = el.width / width;
                width = el.clientWidth;
                el.width = width * ratio;
                ctx.setTransform(ratio, 0, 0, ratio, 0, this._canvasTop(el) * ratio);
            }
        }
        painted.set(el, [width, y, height]);
        lastCanvas = el;
        return draw.call(this, ctx, node, width, y, height);
    };
}

// WidgetLegacy only repaints on resize or the widget's own callback; our rows read hidden backing widgets.
function redrawVueWidgets(node) {
    for (const w of node.widgets || []) {
        if (!w._repaintCanvases) continue;
        // The height of the last layout, which these canvases use: out of date for a row that has just grown or shrunk
        if (w.computedHeight != null && w.computeSize) w.computedHeight = w.computeSize(node.size[0])[1] + 4;
        w.triggerDraw?.();
        w._repaintCanvases(node);
    }
}

export function setWidgetValue(widget, value, node) {
    if (!widget) return;
    const old = widget.value;
    widget.value = value;
    widget.callback?.(value, app.canvas, node, [0, 0], null);
    // as LiteGraph does for its own widgets: the frontend clears a node's errors (a missing model's red frame) from this hook
    node?.onWidgetChanged?.(widget.name, value, old, widget);
    if (node?.graph) {
        node.graph._version = (node.graph._version || 0) + 1;
    }
    node?.setDirtyCanvas?.(true, true);
}

export function drawRoundedRect(ctx, x, y, w, h, r) {
    const radius = Math.max(0, Math.min(r, w * 0.5, h * 0.5));  // arcTo throws on a negative one
    ctx.beginPath();
    ctx.moveTo(x + radius, y);
    ctx.arcTo(x + w, y, x + w, y + h, radius);
    ctx.arcTo(x + w, y + h, x, y + h, radius);
    ctx.arcTo(x, y + h, x, y, radius);
    ctx.arcTo(x, y, x + w, y, radius);
    ctx.closePath();
}

// =============================================================================
// FLOATING HUD TOOLTIP ENGINE
// =============================================================================
// Rows, banner buttons and pills. The rows leave ComfyUI's own tooltip empty: it opens on top of the pointer.
let _hadesTooltipEl = null;
let _tooltipOwner = null;  // what the pointer is on
let _tooltipQuiet = null;  // pressed: no tooltip on it until the pointer goes elsewhere

// a node's Python tooltip is plain text: a "<" in it is shown, not read as HTML
function escapeTooltip(text) {
    return String(text)
        .replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c])
        .replace(/\n/g, "<br>");
}

function hoverTooltip(owner, html, e, color) {
    _tooltipOwner = owner;
    if (_tooltipQuiet === owner) return;
    _tooltipQuiet = null;
    showHadesTooltip(html, e.clientX, e.clientY, color);
}

if (typeof window !== "undefined" && !window._hadesTooltipGlobalInit) {
    window._hadesTooltipGlobalInit = true;
    // Capture phase: Vue node widget canvases stop pointer event propagation.
    window.addEventListener("pointerdown", () => {
        _tooltipQuiet = _tooltipOwner;
        hideHadesTooltip();
    }, { passive: true, capture: true });
    window.addEventListener("wheel", () => hideHadesTooltip(), { passive: true });

    window.addEventListener(
        "pointermove",
        (e) => {
            const canvas = app?.canvas;
            if (!canvas) return;
            if (e.buttons) {
                hideHadesTooltip();
                return;
            }
            let widgets, localX, localY, hoveredNode;
            if (LiteGraph.vueNodesMode) {
                // Each widget has its own canvas there, drawn at y = 0, so bounds are canvas-local.
                const vueWidget = e.target?._hadesWidget;
                if (!vueWidget) {
                    hideHadesTooltip();
                    return;
                }
                widgets = [vueWidget];
                localX = e.offsetX;
                localY = e.offsetY - vueWidget._canvasTop(e.target);
            } else {
                // canvas.graph_mouse still holds the previous position here (capture phase)
                const graphMouse = e.target === canvas.canvas ? canvas.convertEventToCanvasOffset(e) : null;
                const node = graphMouse && canvas.graph?.getNodeOnPos(graphMouse[0], graphMouse[1]);
                if (!node?.widgets || !node.type?.startsWith("HaDeSAnima")) {
                    hideHadesTooltip();
                    return;
                }
                hoveredNode = node;
                widgets = node.widgets;
                localX = graphMouse[0] - node.pos[0];
                localY = graphMouse[1] - node.pos[1];
            }

            for (const w of widgets) {
                if (w.hidden) continue;
                w._useCanvas?.(e.target, hoveredNode ?? w.node);

                // 1. Check banner action buttons
                if (Array.isArray(w._btnBounds)) {
                    for (const btn of w._btnBounds) {
                        if (
                            btn.tooltip &&
                            localX >= btn.x &&
                            localX <= btn.x + btn.w &&
                            localY >= btn.y &&
                            localY <= btn.y + btn.h
                        ) {
                            hoverTooltip(btn.tooltip, btn.tooltip, e, btn.color || HADES_THEME.emerald);
                            return;
                        }
                    }
                }

                // 2. Check banner HUD pills
                if (Array.isArray(w._pillBounds)) {
                    for (const pill of w._pillBounds) {
                        if (
                            pill.tooltip &&
                            localX >= pill.x &&
                            localX <= pill.x + pill.w &&
                            localY >= pill.y &&
                            localY <= pill.y + pill.h
                        ) {
                            hoverTooltip(pill.tooltip, pill.tooltip, e, pill.color || HADES_THEME.cyan);
                            return;
                        }
                    }
                }

                // 2b. Check banner HUD box / entire banner box
                if (w.tooltipHtml && w._bannerBounds) {
                    const bb = w._hudBounds || w._bannerBounds;
                    if (localX >= bb.x && localX <= bb.x + bb.w && localY >= bb.y && localY <= bb.y + bb.h) {
                        hoverTooltip(w, w.tooltipHtml, e, w.accentColor || HADES_THEME.emerald);
                        return;
                    }
                }

                // 3. Rows
                const row = w._rowBounds || w._bounds;
                if (w.tooltipHtml && row) {
                    if (localX >= row.x && localX <= row.x + row.w && localY >= row.y && localY <= row.y + row.h) {
                        hoverTooltip(w, w.tooltipHtml, e);
                        return;
                    }
                }
            }

            _tooltipOwner = _tooltipQuiet = null;
            hideHadesTooltip();
        },
        { passive: true, capture: true }
    );
}

export function showHadesTooltip(htmlContent, clientX, clientY, accentColor = HADES_THEME.emerald) {
    if (!htmlContent || typeof document === "undefined") return;
    if (!_hadesTooltipEl) {
        _hadesTooltipEl = document.createElement("div");
        _hadesTooltipEl.id = "hades-floating-tooltip";
        Object.assign(_hadesTooltipEl.style, {
            position: "fixed",
            zIndex: "99999",
            pointerEvents: "none",
            backgroundColor: "#1b1e23",
            color: "#e4e7ec",
            padding: "8px 12px",
            borderRadius: "6px",
            fontFamily: "Inter, system-ui, -apple-system, 'Segoe UI', sans-serif",
            fontSize: "11px",
            lineHeight: "1.45",
            maxWidth: "320px",
            boxShadow: "0 8px 24px rgba(0,0,0,0.65), 0 0 0 1px rgba(255,255,255,0.08)",
            transition: "opacity 0.12s ease-out, transform 0.12s ease-out",
            opacity: "0",
            transform: "translateY(4px)",
            display: "none",
        });
        document.body.appendChild(_hadesTooltipEl);
    }
    _hadesTooltipEl.innerHTML = htmlContent;
    _hadesTooltipEl.style.borderLeft = `2px solid ${HADES_THEME.accent}`;
    _hadesTooltipEl.style.display = "block";

    const pad = 14;
    const vpW = window.innerWidth || 1920;
    const vpH = window.innerHeight || 1080;
    let targetX = clientX + 14;
    let targetY = clientY + 14;
    const { offsetWidth: tipW, offsetHeight: tipH } = _hadesTooltipEl;
    if (targetX + tipW + pad > vpW) {
        targetX = Math.max(pad, clientX - tipW - pad);
    }
    if (targetY + tipH + pad > vpH) {
        targetY = Math.max(pad, clientY - tipH - pad);
    }

    _hadesTooltipEl.style.left = `${targetX}px`;
    _hadesTooltipEl.style.top = `${targetY}px`;
    requestAnimationFrame(() => {
        if (_hadesTooltipEl) {
            _hadesTooltipEl.style.opacity = "1";
            _hadesTooltipEl.style.transform = "translateY(0)";
        }
    });
}

export function hideHadesTooltip() {
    if (_hadesTooltipEl && _hadesTooltipEl.style.display !== "none") {
        _hadesTooltipEl.style.opacity = "0";
        _hadesTooltipEl.style.transform = "translateY(4px)";
        setTimeout(() => {
            if (_hadesTooltipEl && _hadesTooltipEl.style.opacity === "0") {
                _hadesTooltipEl.style.display = "none";
            }
        }, 120);
    }
}

// =============================================================================
// CLASSIC COMFYUI THEME / VANILLA TOGGLE ENGINE
// =============================================================================
// The HaDeS.ClassicUI setting calls setGlobalClassicUI with its stored value when it is registered, before any node exists
export function isNodeClassicUI(node) {
    if (window._hadesGlobalClassicUI) return true;
    return Boolean(node?.flags?.classic_ui);
}

export function setNodeClassicUI(node, enableClassic, skipResize = false, isUserOverride = false) {
    if (!node) return;
    
    // Only persist on node.flags if explicitly triggered by user context menu on this node
    if (isUserOverride) {
        node.flags = node.flags || {};
        if (enableClassic) {
            node.flags.classic_ui = true;
        } else {
            delete node.flags.classic_ui;
        }
    }

    const isClassic = Boolean(enableClassic);

    // Save previous spectral size before shrinking to classic
    if (isClassic && !node._hadesSavedSpectralSize && node.size) {
        node._hadesSavedSpectralSize = [node.size[0], node.size[1]];
    }

    // 1. Toggle custom widgets (banners, styled combos, sliders)
    for (const cw of node._hadesCustomWidgets || []) {
        if (isClassic) {
            cw.hidden = true;
            if (cw.computeSize && !cw._origComputeSize) cw._origComputeSize = cw.computeSize;
            if (cw.draw && !cw._origDraw) cw._origDraw = cw.draw;
            cw.computeSize = () => [0, -4];
            cw.draw = () => {};
        } else {
            cw.hidden = false;
            if (cw._origComputeSize) cw.computeSize = cw._origComputeSize;
            if (cw._origDraw) cw.draw = cw._origDraw;
        }
    }

    // 2. Toggle backing widgets (standard ComfyUI inputs)
    for (const w of node.widgets || []) {
        if (w._isHadesBacking) {
            if (isClassic) {
                w.hidden = false;
                if (w._origComputeSize) w.computeSize = w._origComputeSize;
                else delete w.computeSize;
                if (w._origDraw) w.draw = w._origDraw;
                else delete w.draw;
            } else {
                w.hidden = true;
                w.computeSize = () => [0, -4];
                w.draw = () => {};
            }
        }
    }

    node._hadesSyncView?.();

    // 3. Node frame styling
    if (isClassic) {
        node.color = node._defaultHadesColor || undefined;
        node.bgcolor = node._defaultHadesBgcolor || undefined;
    } else {
        node.color = "#1f2228";
        node.bgcolor = "#17191e";
    }

    // 4. Resize and repaint
    if (!skipResize) {
        const sz = node.computeSize();
        if (isClassic) {
            node.setSize(node._hadesKeepsHeight ? [Math.max(sz[0], node.size[0]), Math.max(sz[1], node.size[1])] : [Math.max(sz[0], 240), sz[1] + 6]);
        } else {
            const targetW = node._hadesSavedSpectralSize ? Math.max(node._hadesSavedSpectralSize[0], sz[0]) : Math.max(sz[0], 260);
            const targetH = node._hadesSavedSpectralSize ? Math.max(node._hadesSavedSpectralSize[1], sz[1] + 8) : sz[1] + 8;
            node.setSize([targetW, targetH]);
            node._hadesSavedSpectralSize = null;
        }
        node.setDirtyCanvas?.(true, true);
        app?.canvas?.setDirty?.(true, true);
    }
}

export function setGlobalClassicUI(enableGlobalClassic) {
    window._hadesGlobalClassicUI = Boolean(enableGlobalClassic);

    const graph = app?.graph || window?.app?.graph;
    if (graph?._nodes) {
        for (const n of graph._nodes) {
            if (n._hadesCustomWidgets || n._hasHadesFrameStyle || (n.type && n.type.startsWith("HaDeSAnima"))) {
                if (!enableGlobalClassic && n.flags?.classic_ui) {
                    delete n.flags.classic_ui;
                }
                const shouldBeClassic = enableGlobalClassic ? true : Boolean(n.flags?.classic_ui);
                setNodeClassicUI(n, shouldBeClassic, false, false);
            }
        }
    }
    app?.canvas?.setDirty?.(true, true);
    graph?.setDirtyCanvas?.(true, true);
}

export function hideBackingWidget(widget) {
    // A second call would save the hidden stubs as the originals and break the vanilla toggle
    if (!widget || widget._isHadesBacking) return;
    if (widget.computeSize && !widget._origComputeSize) widget._origComputeSize = widget.computeSize;
    if (widget.draw && !widget._origDraw) widget._origDraw = widget.draw;
    widget._isHadesBacking = true;
    widget.hidden = true;
    widget.computeSize = () => [0, -4];
    widget.draw = () => {};
}

// Inputs marked advanced in Python: Nodes 2.0 folds them behind the node's own "Show advanced inputs" button, the classic canvas
// behind a SHOW ADVANCED row. Both use node.showAdvanced (saved with the workflow); ComfyUI's "always show advanced" setting wins.
const alwaysShowAdvanced = () => app.extensionManager?.setting?.get?.("Comfy.Node.AlwaysShowAdvancedWidgets") === true;

export function foldWhenAdvanced(node, row) {
    const isFolded = () => !node.showAdvanced && !alwaysShowAdvanced();
    row.options = { ...row.options, advanced: true };
    const { computeSize, draw, mouse } = row;
    row.computeSize = function (width) {
        return isFolded() ? [0, -4] : computeSize.call(this, width);
    };
    row.draw = function (...args) {
        if (isFolded()) {
            this._bounds = this._rowBounds = null;  // no tooltip on a folded row
            return;
        }
        draw.apply(this, args);
    };
    row.mouse = function (...args) {
        return isFolded() ? false : mouse.apply(this, args);
    };
    return row;
}

export function createAdvancedFoldRow(count) {
    const isNative = () => LiteGraph.vueNodesMode || alwaysShowAdvanced();
    return {
        name: "hades_advanced_fold",
        type: "custom",
        value: "",
        options: { serialize: false },
        serialize: false,
        computeSize: (width) => (isNative() ? [0, -4] : [width, 22]),
        draw(ctx, node, width, y) {
            if (isNative()) return;
            ctx.save();
            drawRowSurface(ctx, 12, y + 2, width - 24, 18);
            ctx.font = HADES_FONT.label;
            ctx.fillStyle = HADES_THEME.textMuted;
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText(`${node.showAdvanced ? "▾ HIDE" : "▸ SHOW"} ${count} ADVANCED`, width / 2, y + 11.5);
            ctx.restore();
        },
        mouse(event, pos, node) {
            if (isNative() || (event.type !== "pointerdown" && event.type !== "mousedown")) return false;
            resizeAround(node, () => {
                node.showAdvanced = !node.showAdvanced;
            });
            return true;
        },
    };
}

// Apply a change that shows or hides rows: the node grows or shrinks by exactly that much, so boxes the user enlarged keep their size.
// Without an open text box nothing can fill spare height, so the node fits its rows.
export function resizeAround(node, change) {
    const before = node.computeSize()[1];
    change();
    const after = node.computeSize()[1];
    const hasOpenBox = node.widgets.some((w) => w.element && !w.hidden);
    const height = hasOpenBox ? Math.max(after, node.size[1] + after - before) : after + 8;
    if (height !== node.size[1]) node.setSize([node.size[0], height]);
    if (node.graph) node.graph._version = (node.graph._version || 0) + 1;
    node.setDirtyCanvas(true, true);
}

// Title row of a multiline text box: a click folds the box, and the folded row previews its text.
export function createTextBoxRow(node, box, { tag, color, onToggle }) {
    const isFolded = () => (node.properties?.folded_boxes || []).includes(box.name);
    return {
        name: `hades_box_${box.name}`,
        _hadesBackingWidget: box,
        _hadesTag: tag,
        type: "custom",
        value: "",
        options: { serialize: false },
        serialize: false,
        isFolded,
        computeSize: (width) => [width, 28],
        draw(ctx, n, width, y) {
            const x = 12, w = width - 24, h = 24, rowY = y + 2;
            const folded = isFolded();
            ctx.save();
            drawRowSurface(ctx, x, rowY, w, h);
            drawRowLabel(ctx, x, rowY, h, 84, tag, color);
            ctx.textBaseline = "middle";
            ctx.font = HADES_FONT.text;
            ctx.fillStyle = HADES_THEME.textMuted;
            ctx.textAlign = "right";
            ctx.fillText(folded ? "▸" : "▾", x + w - 9, rowY + h / 2 + 0.5);
            if (folded) {
                ctx.beginPath();
                ctx.rect(x + 88, rowY, w - 112, h);
                ctx.clip();
                const text = String(box.value || "").replace(/\s+/g, " ").trim();
                if (text) ctx.fillStyle = HADES_THEME.textSecondary;
                ctx.textAlign = "left";
                ctx.fillText(text || "empty", x + 88, rowY + h / 2 + 0.5);
            }
            ctx.restore();
        },
        mouse(event) {
            if (event.type !== "pointerdown" && event.type !== "mousedown") return false;
            const closed = node.properties.folded_boxes || [];
            node.properties.folded_boxes = isFolded() ? closed.filter((name) => name !== box.name) : [...closed, box.name];
            onToggle();
            return true;
        },
    };
}

const HADES_ICON_IMG = new Image();
HADES_ICON_IMG.src = new URL("./icon.png", import.meta.url).href;
HADES_ICON_IMG.onload = () => {
    app?.canvas?.setDirty?.(true, true);
};

export function enableNodeHeaderIcon(node, options = {}) {
    if (!node) return;
    if (!node._default_hades_title) {
        node._default_hades_title = node.title || node.constructor?.title || "";
    }
    const stripPrefix = options.stripPrefix ?? true;

    // 1. Right-click context menu option to show/hide icon on demand
    const origGetExtraMenuOptions = node.getExtraMenuOptions;
    node.getExtraMenuOptions = function (canvas, menuOptions) {
        if (typeof origGetExtraMenuOptions === "function") {
            origGetExtraMenuOptions.call(this, canvas, menuOptions);
        }
        const currentFlags = this.flags || {};
        const defTitle = this._default_hades_title || this.constructor?.title || "";
        const curTitle = this.getTitle?.() ?? this.title ?? "";
        const isDefault = (
            curTitle.replace(/^HaDeS\s+/i, "").trim() === defTitle.replace(/^HaDeS\s+/i, "").trim()
        );
        const isVisible = currentFlags.show_hades_icon !== undefined
            ? Boolean(currentFlags.show_hades_icon)
            : isDefault;

        if (Array.isArray(menuOptions)) {
            const isClassic = isNodeClassicUI(this);
            const subOptions = [
                {
                    content: isClassic ? "Use HaDeS widgets" : "Use standard ComfyUI widgets",
                    callback: () => {
                        setNodeClassicUI(this, !isClassic, false, true);
                    },
                },
                {
                    content: isVisible ? "Hide Header Icon" : "Show Header Icon",
                    callback: () => {
                        this.flags = this.flags || {};
                        this.flags.show_hades_icon = !isVisible;
                        this.setDirtyCanvas?.(true, true);
                    },
                },
            ];

            menuOptions.push({
                content: "HaDeS Suite",
                has_submenu: true,
                submenu: {
                    options: subOptions,
                },
                callback: (value, options, event, parentMenu) => {
                    if (parentMenu && parentMenu.current_submenu) return;
                    const ContextMenu = window.LiteGraph?.ContextMenu || parentMenu?.constructor;
                    if (ContextMenu) {
                        new ContextMenu(subOptions, { event, parentMenu });
                    }
                },
            });
        }
    };

    // 2. Custom header text & icon rendering
    const origOnDrawTitleText = node.onDrawTitleText;
    node.onDrawTitleText = function (ctx, title_height, size, scale, titleFontStyle, selected) {
        if (isNodeClassicUI(this)) {
            if (typeof origOnDrawTitleText === "function") {
                origOnDrawTitleText.call(this, ctx, title_height, size, scale, titleFontStyle, selected);
                return;
            }
            const h = title_height || 30;
            ctx.font = titleFontStyle || this.titleFontStyle || "600 12px Inter, system-ui, sans-serif";
            ctx.fillStyle = selected ? "#ffffff" : (this.constructor.title_text_color || "#e5e7eb");
            ctx.textAlign = "left";
            ctx.textBaseline = "middle";
            ctx.fillText(this.title || this.type, h, Math.round(-h * 0.5));
            return;
        }

        if (typeof origOnDrawTitleText === "function") {
            origOnDrawTitleText.call(this, ctx, title_height, size, scale, titleFontStyle, selected);
            return;
        }

        ctx.font = titleFontStyle || this.titleFontStyle || "600 12px Inter, system-ui, sans-serif";
        let rawTitle = this.getTitle?.() ?? this.title ?? `❌ ${this.type}`;
        if (stripPrefix) {
            rawTitle = String(rawTitle).replace(/^HaDeS\s+/i, "");
        }
        if (this.pinned) rawTitle += " 📌";

        const defTitle = this._default_hades_title || this.constructor?.title || "";
        const isDefaultName = (
            rawTitle.trim() === defTitle.replace(/^HaDeS\s+/i, "").trim()
            || rawTitle.trim() === defTitle.trim()
        );

        const currentFlags = this.flags || {};
        const showIcon = currentFlags.show_hades_icon !== undefined
            ? Boolean(currentFlags.show_hades_icon)
            : isDefaultName;

        const h = title_height || 30;
        const iconSize = Math.max(14, Math.min(20, Math.round(h * 0.6)));
        const iconY = Math.round(-h + (h - iconSize) * 0.5);
        const iconX = Math.round(h * 0.75);

        let textX = iconX;
        if (showIcon) {
            if (HADES_ICON_IMG.complete && HADES_ICON_IMG.naturalWidth > 0) {
                ctx.drawImage(HADES_ICON_IMG, iconX, iconY, iconSize, iconSize);
            }
            textX = iconX + iconSize + 6;
        }

        const maxTextW = size[0] - textX - 10;
        let displayTitle = rawTitle;

        if (this.collapsed) {
            displayTitle = rawTitle.substring(0, 18);
        } else if (maxTextW > 20 && ctx.measureText(displayTitle).width > maxTextW) {
            while (displayTitle.length > 2 && ctx.measureText(displayTitle + "…").width > maxTextW) {
                displayTitle = displayTitle.slice(0, -1);
            }
            displayTitle += "…";
        }

        ctx.fillStyle = selected
            ? "#ffffff"
            : (this.constructor.title_text_color || "#e5e7eb");
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText(displayTitle, textX, Math.round(-h * 0.5));
    };
}

export function applyNodeFrameStyle(node) {
    if (!node) return;
    node._hasHadesFrameStyle = true;
    if (!node._defaultHadesColor && node.color !== "#1f2228") {
        node._defaultHadesColor = node.color;
    }
    if (!node._defaultHadesBgcolor && node.bgcolor !== "#17191e") {
        node._defaultHadesBgcolor = node.bgcolor;
    }

    if (!node._hadesCustomWidgetHooked) {
        node._hadesCustomWidgetHooked = true;
        const origAddCustomWidget = node.addCustomWidget;
        node.addCustomWidget = function (widget) {
            if (widget) {
                widget._isHadesCustom = true;
                drawLinkedRows(widget);
                if (widget.draw) wrapVueWidgetDraw(widget);
                if (!widget._origComputeSize) widget._origComputeSize = widget.computeSize;
                if (!widget._origDraw) widget._origDraw = widget.draw;
                this._hadesCustomWidgets = this._hadesCustomWidgets || [];
                this._hadesCustomWidgets.push(widget);
            }
            const added = origAddCustomWidget.apply(this, arguments);
            // The side panel leaves its own width on the row, and the graph canvas would paint the row that wide
            if (widget?.draw) Object.defineProperty(added, "width", { get: () => undefined, set() {}, configurable: true });
            return added;
        };
        const origSetDirtyCanvas = node.setDirtyCanvas;
        node.setDirtyCanvas = function () {
            redrawVueWidgets(this);
            return origSetDirtyCanvas.apply(this, arguments);
        };
        // A link dropped on a styled row targets its hidden backing widget's input, not the first input of that type
        const origGetSlotFromWidget = node.getSlotFromWidget;
        node.getSlotFromWidget = function (widget) {
            return origGetSlotFromWidget.call(this, widget?._hadesBackingWidget ?? widget);
        };
        // Hidden backing widgets are skipped by the layout, so their input sockets sat at the top of the node.
        // Give them their styled row's position (centered on the 24px row surface) and re-place the sockets.
        const origArrange = node.arrange;
        node.arrange = function () {
            origArrange.apply(this, arguments);
            let moved = false;
            for (const w of this.widgets || []) {
                const backing = w._hadesBackingWidget;
                if (!backing?.hidden || w.hidden || w.y == null || backing.y === w.y + 4) continue;
                backing.y = w.y + 4;
                moved = true;
            }
            if (moved) origArrange.apply(this, arguments);
        };
    }

    node.color = "#1f2228";
    node.bgcolor = "#17191e";
    enableNodeHeaderIcon(node);

    if (isNodeClassicUI(node)) {
        setTimeout(() => {
            setNodeClassicUI(node, true);
        }, 1);
    }

    const origOnConfigure = node.onConfigure;
    node.onConfigure = function () {
        if (typeof origOnConfigure === "function") origOnConfigure.apply(this, arguments);
        if (isNodeClassicUI(this)) {
            setNodeClassicUI(this, true);
        }
    };
}

export function parseClientRecipePreview(recipeStr) {
    if (!recipeStr || !String(recipeStr).trim()) return null;
    const text = String(recipeStr).trim();
    try {
        if (text.startsWith("{")) {
            const obj = JSON.parse(text);
            if (Array.isArray(obj.predicted_ratios_34) && obj.predicted_ratios_34.length === 34) {
                return obj.predicted_ratios_34.map(Number);
            }
            // Mirrors parse_recipe_override: groups-only recipes start from 0.5 DiT / 0.0 adapter
            if (obj.groups && typeof obj.groups === "object") {
                const ratios = new Array(28).fill(0.5).concat(new Array(6).fill(0.0));
                for (const [name, meta] of Object.entries(GROUP_META)) {
                    if (name in obj.groups) {
                        for (const idx of meta.indices) ratios[idx] = Number(obj.groups[name]);
                    }
                }
                return ratios;
            }
        }
        const parts = text.split(",").map((s) => s.trim()).filter(Boolean);
        if (parts.length === 34) {
            const nums = parts.map(Number);
            if (nums.every((n) => !Number.isNaN(n))) return nums;
        }
    } catch {
        return null;
    }
    return null;
}

export function estimatePredictiveCurve(preset, targetInfluence, aggressiveness, protectAdapter = true) {
    const bars = [];
    const blockColors = new Array(34).fill(HADES_THEME.blue);
    for (const meta of Object.values(GROUP_META)) {
        for (const idx of meta.indices) blockColors[idx] = meta.color;
    }

    const p = String(preset || "");
    const sampleDiv = 0.35;
    for (let b = 0; b < 34; b++) {
        if (protectAdapter && b >= 28) {
            bars.push({ ratio: 0.02, color: "#4b5563" });
            continue;
        }
        let r = targetInfluence;
        if (p.includes("Style Transfer") || p.includes("Character + Style")) {
            if (b < 15) r = targetInfluence * 0.15 * Math.max(0.05, 1.0 - sampleDiv * 0.7 * aggressiveness);
            else if (b < 20) r = targetInfluence * 0.65;
            else if (b < 28) r = Math.min(1.2, targetInfluence * (1.0 + sampleDiv * 0.65 * aggressiveness));
            else r = targetInfluence * 0.70;
        } else if (p.includes("Interference") || p.includes("Anti-Overcook")) {
            r = targetInfluence * Math.max(0.15, 1.0 - sampleDiv * 0.55 * aggressiveness);
        } else if (p.includes("Complementary") || p.includes("Orthogonal")) {
            r = Math.min(1.2, targetInfluence * (0.75 + sampleDiv * 0.65 * aggressiveness));
        } else {
            r = targetInfluence * Math.max(0.2, 1.0 - sampleDiv * 0.35 * aggressiveness);
        }
        bars.push({ ratio: Math.max(0.03, Math.min(1.0, r)), color: blockColors[b] });
    }
    return bars;
}

// =============================================================================
// REUSABLE HADES CANVAS WIDGET COMPONENTS
// =============================================================================

export function createSpectralBannerWidget(node, config) {
    const {
        title,
        accentColor = HADES_THEME.blue,
        getStatusText = null,
        getStatusColor = null,
        getBars = null,
        drawCustomHUD = null,
        customHeight = null,
        actions = [],
        actionsDisabled = null,
        tooltip = config.tooltip || "",
    } = config;

    const hasGraph = typeof getBars === "function" || typeof drawCustomHUD === "function";
    const widgetHeight = customHeight || (hasGraph ? 62 : 28);

    return {
        name: `hades_banner_${title}`,
        type: "custom",
        value: "",
        tooltipHtml: tooltip,
        accentColor,
        options: { serialize: false },
        serialize: false,
        _btnBounds: [],
        _pillBounds: [],
        _hudBounds: null,
        _bannerBounds: null,

        computeSize(width) {
            return [width, widgetHeight];
        },

        draw(ctx, n, widgetWidth, y) {
            const margin = 12;
            const x = margin;
            const w = widgetWidth - margin * 2;
            const h = widgetHeight - 4;
            const topY = y + 2;

            this._bannerBounds = { x, y: topY, w, h };

            ctx.save();

            drawRoundedRect(ctx, x, topY, w, h, 6);
            ctx.fillStyle = HADES_THEME.bgPanel;
            ctx.fill();
            ctx.strokeStyle = HADES_THEME.borderSubtle;
            ctx.lineWidth = 1;
            ctx.stroke();

            const labelText = getStatusText ? getStatusText() : title;
            if (labelText) {
                const ledColor = getStatusColor ? getStatusColor() : accentColor;
                ctx.beginPath();
                ctx.arc(x + 11, topY + 12, 3, 0, Math.PI * 2);
                ctx.fillStyle = ledColor;
                ctx.fill();

                ctx.font = HADES_FONT.small;
                ctx.fillStyle = HADES_THEME.textSecondary;
                ctx.textAlign = "left";
                ctx.textBaseline = "middle";
                ctx.fillText(labelText, x + 20, topY + 12);
            }

            const btnH = 16;
            const btnGap = 4;
            this._btnBounds = [];

            ctx.font = HADES_FONT.small;
            ctx.textAlign = "center";
            if (actionsDisabled?.()) ctx.globalAlpha = 0.45;

            if (!labelText && actions.length > 0) {
                const maxAvailableW = w - 8;
                const isNarrow = w < 280;
                const btnGap = isNarrow ? 2 : 4;
                ctx.font = isNarrow ? "500 9px Inter, system-ui, sans-serif" : HADES_FONT.small;

                let naturalTotal = 0;
                const naturalWidths = actions.map((act) => {
                    const baseW = Math.round(ctx.measureText(act.label).width + (isNarrow ? 6 : 8));
                    const nw = Math.max(isNarrow ? 22 : 28, baseW);
                    naturalTotal += nw;
                    return nw;
                });

                const totalGaps = (actions.length - 1) * btnGap;
                const availableForButtons = maxAvailableW - totalGaps;
                const scale = naturalTotal > availableForButtons ? availableForButtons / naturalTotal : 1.0;

                let cursorLeft = x + 4;
                for (let i = 0; i < actions.length; i++) {
                    const act = actions[i];
                    const btnW = Math.max(20, Math.floor(naturalWidths[i] * scale));
                    const bx = cursorLeft;
                    const by = topY + 4;

                    const isActive = Boolean(act.isActive?.(n));
                    drawRoundedRect(ctx, bx, by, btnW, btnH, 3);
                    ctx.fillStyle = isActive ? `${HADES_THEME.accent}26` : HADES_THEME.bgControl;
                    ctx.fill();
                    ctx.strokeStyle = isActive ? HADES_THEME.borderActive : HADES_THEME.borderSubtle;
                    ctx.stroke();

                    let lbl = act.label;
                    if (ctx.measureText(lbl).width > btnW - 3) {
                        if (lbl === "Base/Rae") lbl = "Base";
                        else if (lbl === "Aesthetic") lbl = "Aesth";
                        else if (lbl === "Beta57") lbl = "B57";
                        else if (lbl === "Turbo") lbl = "Turb";
                        else if (lbl === "TDM 4s") lbl = "4s";
                        else if (lbl === "HiRes 1.5x") lbl = "1.5x";
                        else if (lbl === "Painterly") lbl = "Paint";
                        else if (lbl === "Base→Turbo") lbl = "B→T";
                        else if (lbl === "1.0x Polish") lbl = "1.0x";
                        else if (lbl === "Safe 1.75x") lbl = "Safe";
                        else if (lbl === "1.35→1.75x") lbl = "1.75x";
                        else if (lbl === "1.5→2.0x") lbl = "2.0x";
                        else if (lbl === "1.5x Lock") lbl = "Lock";
                        else if (lbl === "Turbo S3") lbl = "Turbo";
                        else if (lbl === "BF16 Master") lbl = "BF16";
                        else if (lbl === "ConvRot INT8") lbl = btnW < 52 ? "INT8" : "CR-INT8";
                        else if (lbl === "ConvRot INT4") lbl = btnW < 52 ? "INT4" : "CR-INT4";
                        else if (lbl === "Diffusers HF") lbl = btnW < 54 ? "HF" : "Diffusers";
                    }

                    ctx.save();
                    ctx.beginPath();
                    ctx.rect(bx + 1, by, btnW - 2, btnH);
                    ctx.clip();
                    ctx.fillStyle = isActive ? HADES_THEME.textPrimary : HADES_THEME.textSecondary;
                    ctx.fillText(lbl, bx + btnW * 0.5, by + btnH * 0.5 + 0.5);
                    ctx.restore();

                    this._btnBounds.push({ x: bx, y: by, w: btnW, h: btnH, onClick: act.onClick, tooltip: act.tooltip, color: act.color });
                    cursorLeft = bx + btnW + btnGap;
                }
            } else {
                let cursorRight = x + w - 5;
                for (let i = actions.length - 1; i >= 0; i--) {
                    const act = actions[i];
                    const btnW = Math.max(32, ctx.measureText(act.label).width + 10);
                    const bx = cursorRight - btnW;
                    const by = topY + 4;

                    const isActive = Boolean(act.isActive?.(n));
                    drawRoundedRect(ctx, bx, by, btnW, btnH, 3);
                    ctx.fillStyle = isActive ? `${HADES_THEME.accent}26` : HADES_THEME.bgControl;
                    ctx.fill();
                    ctx.strokeStyle = isActive ? HADES_THEME.borderActive : HADES_THEME.borderSubtle;
                    ctx.stroke();
                    ctx.fillStyle = isActive ? HADES_THEME.textPrimary : HADES_THEME.textSecondary;
                    ctx.fillText(act.label, bx + btnW * 0.5, by + btnH * 0.5 + 0.5);

                    this._btnBounds.push({ x: bx, y: by, w: btnW, h: btnH, onClick: act.onClick, tooltip: act.tooltip, color: act.color });
                    cursorRight = bx - btnGap;
                }
            }

            ctx.globalAlpha = 1;
            const hasTopRow = Boolean(labelText) || actions.length > 0;
            if (hasGraph) {
                const graphX = x + 6;
                const graphY = hasTopRow ? topY + 24 : topY + 4;
                const graphW = w - 12;
                const graphH = hasTopRow ? h - 28 : h - 8;

                drawRoundedRect(ctx, graphX, graphY, graphW, graphH, 4);
                ctx.fillStyle = HADES_THEME.bgControl;
                ctx.fill();

                this._hudBounds = { x: graphX, y: graphY, w: graphW, h: graphH };
                this._pillBounds = [];
                if (typeof drawCustomHUD === "function") {
                    ctx.save();
                    ctx.beginPath();
                    ctx.rect(graphX, graphY, graphW, graphH);
                    ctx.clip();
                    drawCustomHUD(ctx, { x: graphX, y: graphY, w: graphW, h: graphH }, n, this._pillBounds);
                    ctx.restore();
                } else if (typeof getBars === "function") {
                    const bars = getBars() || [];
                    const midY = graphY + graphH * 0.5;
                    ctx.strokeStyle = HADES_THEME.borderSubtle;
                    ctx.beginPath();
                    ctx.moveTo(graphX + 2, midY);
                    ctx.lineTo(graphX + graphW - 2, midY);
                    ctx.stroke();

                    if (bars.length > 0) {
                        const pad = 4;
                        const availW = graphW - pad * 2;
                        const stepW = availW / bars.length;
                        const barW = Math.max(2, stepW - 1.5);

                        for (let i = 0; i < bars.length; i++) {
                            const b = bars[i];
                            const norm = Math.max(0, Math.min(1, Number(b.ratio) || 0));
                            const bh = Math.max(2, norm * (graphH - 6));
                            const bx = graphX + pad + i * stepW;
                            const by = graphY + graphH - 3 - bh;

                            ctx.fillStyle = b.color || accentColor;
                            ctx.fillRect(bx, by, barW, bh);
                        }
                    }
                }
            }

            ctx.restore();
        },

        mouse(event, pos, n) {
            if (event.type !== "pointerdown" && event.type !== "mousedown") return false;
            const [mx, my] = pos;
            for (const btn of this._btnBounds) {
                if (mx >= btn.x && mx <= btn.x + btn.w && my >= btn.y && my <= btn.y + btn.h) {
                    if (!actionsDisabled?.()) btn.onClick?.(n);
                    n.setDirtyCanvas(true, true);
                    return true;
                }
            }
            return false;
        },
    };
}

export function createStyledComboWidget(node, backingWidget, config = {}) {
    const {
        tag = "MODE",
        tagColor = config.color || HADES_THEME.purple,
        tagWidth = null,
        label = "",
        cleanFileNames = false,
        marker = null,
        // stored value -> shown text; the backing widget keeps the stored value so workflows stay compatible
        displayNames = null,
        isDisabled = null,
        disabledText = "",
        // a value another node imposes: the row shows it dimmed and does not open
        override = null,
        tooltip = config.tooltip || escapeTooltip(backingWidget?.tooltip || backingWidget?.options?.tooltip || ""),
    } = config;

    return {
        name: `hades_combo_${backingWidget?.name || label}`,
        _hadesBackingWidget: backingWidget,
        _hadesTag: tag,
        type: "custom",
        value: "",
        tooltip: "",
        tooltipHtml: tooltip,
        options: { serialize: false, tooltip: "" },
        serialize: false,
        _bounds: null,

        computeSize(width) {
            return [width, 28];
        },

        draw(ctx, n, widgetWidth, y) {
            const margin = 12;
            const x = margin;
            const w = widgetWidth - margin * 2;
            const h = 24;
            const rowY = y + 2;

            ctx.save();
            const imposed = override?.() ?? null;
            if (isDisabled?.() || imposed !== null) ctx.globalAlpha = 0.45;
            drawRowSurface(ctx, x, rowY, w, h);
            ctx.font = HADES_FONT.label;
            const tagW = tagWidth || Math.max(52, Math.round(ctx.measureText(tag).width + 18));
            drawRowLabel(ctx, x, rowY, h, tagW, tag, marker);
            ctx.textBaseline = "middle";

            const rawVal = imposed ?? backingWidget?.value ?? "";
            const note = isDisabled?.() ? disabledText : "";
            const valText = note || (cleanFileNames ? formatCleanLabel(rawVal) : String(displayNames?.[rawVal] ?? rawVal));

            const textStartX = x + tagW + 10;
            const textMaxW = w - tagW - 26;

            ctx.save();
            ctx.beginPath();
            ctx.rect(textStartX, rowY, textMaxW, h);
            ctx.clip();

            ctx.font = note ? `italic ${HADES_FONT.text}` : HADES_FONT.text;
            ctx.textAlign = "left";
            if (label) {
                ctx.fillStyle = HADES_THEME.textSecondary;
                ctx.fillText(`${label}: `, textStartX, rowY + h * 0.5 + 0.5);
                const lw = ctx.measureText(`${label}: `).width;
                ctx.fillStyle = HADES_THEME.textPrimary;
                ctx.fillText(valText, textStartX + lw, rowY + h * 0.5 + 0.5);
            } else {
                ctx.fillStyle = HADES_THEME.textPrimary;
                ctx.fillText(valText, textStartX, rowY + h * 0.5 + 0.5);
            }
            ctx.restore();

            ctx.fillStyle = HADES_THEME.textMuted;
            ctx.font = HADES_FONT.small;
            ctx.textAlign = "center";
            ctx.fillText("▾", x + w - 10, rowY + h * 0.5 + 0.5);

            this._bounds = { x, y: rowY, w, h };
            ctx.restore();
        },

        mouse(event, pos, n) {
            if (!this._bounds || !backingWidget) {
                return false;
            }
            const [mx, my] = pos;
            const b = this._bounds;
            const isInside = mx >= b.x && mx <= b.x + b.w && my >= b.y && my <= b.y + b.h;

            if ((event.type === "pointerdown" || event.type === "mousedown") && isInside) {
                if (isDisabled?.() || (override?.() ?? null) !== null) return true;
                const values = backingWidget.options?.values || [];
                const entries = displayNames ? values.map((v) => ({ content: displayNames[v] ?? v, value: v })) : values;
                new LiteGraph.ContextMenu(entries, {
                    event,
                    title: label || backingWidget.name,
                    className: "dark",
                    scale: Math.max(1, app.canvas?.ds?.scale || 1),
                    callback: (selected) => {
                        if (selected !== undefined) {
                            setWidgetValue(backingWidget, displayNames ? selected.value : selected, n);
                        }
                    },
                });
                return true;
            }
            return false;
        },
    };
}

export function createSpectralSliderWidget(node, backingWidget, config = {}) {
    const {
        tag = "VAL",
        rangeTag = config.range || "",
        label = backingWidget?.name || "",
        color = HADES_THEME.blue,
        tagWidth = null,
        min = -10.0,
        max = 10.0,
        visMin = config.min ?? 0.0,
        visMax = config.max ?? 1.0,
        step = 0.05,
        defaultVal = config.defVal ?? 0.5,
        decimals = 2,
        isInt = false,
        zeroLabel = null, // text, or a function that returns it
        zeroValue = null, // function: the number 0 stands for, when the interface knows it
        override = null, // as in the combo rows
        marker = null,
        tooltip = config.tooltip || escapeTooltip(backingWidget?.tooltip || backingWidget?.options?.tooltip || ""),
    } = config;

    const effectiveValue = () => Number(backingWidget?.value) || zeroValue?.() || 0;

    return {
        name: `hades_slider_${backingWidget?.name || label}`,
        _hadesBackingWidget: backingWidget,
        _hadesTag: rangeTag || tag,
        type: "custom",
        value: "",
        tooltip: "",
        tooltipHtml: tooltip,
        options: { serialize: false, tooltip: "" },
        serialize: false,
        _zones: null,
        _rowBounds: null,
        _dragStartX: null,
        _dragStartVal: null,
        _didDrag: false,
        _dragRail: false,

        computeSize(width) {
            return [width, 28];
        },

        draw(ctx, n, widgetWidth, y) {
            const margin = 12;
            const x = margin;
            const w = widgetWidth - margin * 2;
            const h = 24;
            const rowY = y + 2;

            const imposed = override?.() ?? null;
            const isUnknown = typeof imposed === "string"; // e.g. "auto": imposed, but the interface cannot tell the number
            const curVal = isUnknown ? visMin : clampNum(imposed ?? backingWidget?.value ?? defaultVal, min, max, isInt ? 0 : decimals);
            const zeroText = typeof zeroLabel === "function" ? zeroLabel() : zeroLabel;

            ctx.save();
            if (imposed !== null) ctx.globalAlpha = 0.45;
            drawRowSurface(ctx, x, rowY, w, h);

            const isNarrow = w < 280;
            const hasLabel = Boolean(label);
            ctx.font = HADES_FONT.label;
            const tagW = tagWidth || Math.max(isNarrow ? 44 : 52, Math.round(ctx.measureText(rangeTag || tag).width + 18));
            drawRowLabel(ctx, x, rowY, h, tagW, rangeTag || tag, marker);
            ctx.textBaseline = "middle";

            // Right numeric box [ −  val  + ]
            const ctrlW = hasLabel ? (isNarrow ? 96 : 114) : (isNarrow ? 74 : 82);
            const ctrlX = x + w - ctrlW - 3;
            const ctrlY = rowY + 3;
            const ctrlH = h - 6;
            const btnW = isNarrow ? 15 : 17;

            drawRoundedRect(ctx, ctrlX, ctrlY, ctrlW, ctrlH, 3);
            ctx.fillStyle = HADES_THEME.bgControl;
            ctx.fill();
            ctx.strokeStyle = HADES_THEME.borderSubtle;
            ctx.stroke();

            const trackX = ctrlX + btnW;
            const trackW = ctrlW - btnW * 2;
            const norm = Math.max(0, Math.min(1, ((curVal || zeroValue?.() || 0) - visMin) / (visMax - visMin || 1)));


            ctx.font = HADES_FONT.text;
            ctx.textAlign = "center";
            ctx.fillStyle = HADES_THEME.textMuted;
            ctx.fillText("−", ctrlX + btnW * 0.5, ctrlY + ctrlH * 0.5 + 0.5);
            ctx.fillText("+", ctrlX + ctrlW - btnW * 0.5, ctrlY + ctrlH * 0.5 + 0.5);

            ctx.font = HADES_FONT.value;
            ctx.fillStyle = HADES_THEME.textPrimary;
            const valStr = isUnknown ? imposed : zeroText && curVal === 0 ? zeroText : (isInt ? String(Math.round(curVal)) : curVal.toFixed(decimals));
            ctx.fillText(valStr, trackX + trackW * 0.5, ctrlY + ctrlH * 0.5 + 0.5);

            let railStartX = 0;
            let railW = 0;

            if (hasLabel) {
                const labelX = x + tagW + 7;
                const labelMaxW = ctrlX - labelX - 5;
                ctx.save();
                ctx.beginPath();
                ctx.rect(labelX, rowY, Math.max(0, labelMaxW), h);
                ctx.clip();
                ctx.font = HADES_FONT.text;
                ctx.fillStyle = HADES_THEME.textPrimary;
                ctx.textAlign = "left";

                let displayLabel = label;
                if (labelMaxW > 12 && ctx.measureText(displayLabel).width > labelMaxW) {
                    if (displayLabel.includes("ModelSpec")) {
                        displayLabel = "ModelSpec Header";
                        if (ctx.measureText(displayLabel).width > labelMaxW) displayLabel = "ModelSpec";
                    }
                    if (ctx.measureText(displayLabel).width > labelMaxW) {
                        while (displayLabel.length > 2 && ctx.measureText(displayLabel + "…").width > labelMaxW) {
                            displayLabel = displayLabel.slice(0, -1);
                        }
                        displayLabel += "…";
                    }
                }
                ctx.fillText(displayLabel, labelX, rowY + h * 0.5 + 0.5);
                ctx.restore();
            } else {
                // Precision Rail in center
                railStartX = x + tagW + 8;
                const railEndX = ctrlX - 8;
                railW = railEndX - railStartX;

                if (railW > 14) {
                    const railH = 3;
                    const railY = rowY + Math.round((h - railH) * 0.5);

                    // Track background rail
                    drawRoundedRect(ctx, railStartX, railY, railW, railH, 1.5);
                    ctx.fillStyle = HADES_THEME.borderSubtle;
                    ctx.fill();

                    // Active progress fill
                    const fillRailW = norm * railW;
                    if (fillRailW > 0.5) {
                        drawRoundedRect(ctx, railStartX, railY, fillRailW, railH, 1.5);
                        ctx.fillStyle = HADES_THEME.accent;
                        ctx.fill();
                    }

                    // Precision thumb indicator
                    const thumbX = Math.round(railStartX + fillRailW);
                    const thumbY = rowY + h * 0.5;
                    ctx.beginPath();
                    ctx.arc(thumbX, thumbY, 4.5, 0, Math.PI * 2);
                    ctx.fillStyle = HADES_THEME.textPrimary;
                    ctx.fill();
                    ctx.strokeStyle = HADES_THEME.bgControl;
                    ctx.lineWidth = 1.5;
                    ctx.stroke();
                }
            }

            this._rowBounds = { x, y: rowY, w, h };
            this._zones = {
                rowY,
                h,
                hasRail: !hasLabel && railW > 14,
                rail: (!hasLabel && railW > 14) ? { x: railStartX, w: railW } : null,
                dec: { x: ctrlX, w: btnW },
                numBox: { x: trackX, w: trackW },
                inc: { x: ctrlX + ctrlW - btnW, w: btnW },
            };

            ctx.restore();
        },

        mouse(event, pos, n) {
            if (!this._zones || !backingWidget) return false;
            const [mx, my] = pos;
            const z = this._zones;

            if (event.type === "pointerdown" || event.type === "mousedown") {
                if (my < z.rowY || my > z.rowY + z.h) return false;
                if ((override?.() ?? null) !== null) return true;

                if (mx >= z.dec.x && mx <= z.dec.x + z.dec.w) {
                    const next = clampNum(effectiveValue() - step, min, max, isInt ? 0 : decimals);
                    setWidgetValue(backingWidget, next, n);
                    return true;
                }

                if (mx >= z.inc.x && mx <= z.inc.x + z.inc.w) {
                    const next = clampNum(effectiveValue() + step, min, max, isInt ? 0 : decimals);
                    setWidgetValue(backingWidget, next, n);
                    return true;
                }

                if (z.hasRail && z.rail && mx >= z.rail.x - 3 && mx <= z.rail.x + z.rail.w + 3) {
                    this._dragRail = true;
                    const ratio = Math.max(0, Math.min(1, (mx - z.rail.x) / z.rail.w));
                    const rawVal = visMin + ratio * (visMax - visMin);
                    const stepped = snapToStep(rawVal, min, step);
                    const next = clampNum(stepped, min, max, isInt ? 0 : decimals);
                    setWidgetValue(backingWidget, next, n);
                    return true;
                }

                if (mx >= z.numBox.x && mx <= z.numBox.x + z.numBox.w) {
                    this._dragStartX = mx;
                    this._dragStartVal = effectiveValue();
                    this._didDrag = false;
                    return true;
                }
            } else if (event.type === "pointermove" || event.type === "mousemove") {
                if (this._dragRail && z?.rail) {
                    const ratio = Math.max(0, Math.min(1, (mx - z.rail.x) / z.rail.w));
                    const rawVal = visMin + ratio * (visMax - visMin);
                    const stepped = snapToStep(rawVal, min, step);
                    const next = clampNum(stepped, min, max, isInt ? 0 : decimals);
                    setWidgetValue(backingWidget, next, n);
                    return true;
                }

                if (this._dragStartX !== null) {
                    const dx = mx - this._dragStartX;
                    // rows with a rail are dragged there: on the number, a click with a shaky hand still opens the text box
                    if (!z.hasRail && Math.abs(dx) > 2) {
                        this._didDrag = true;
                        const sensitivity = isInt ? (visMax - visMin) / 160 : (visMax - visMin) / 140;
                        const rawNext = this._dragStartVal + dx * sensitivity;
                        const stepped = snapToStep(rawNext, min, step);
                        const next = clampNum(stepped, min, max, isInt ? 0 : decimals);
                        setWidgetValue(backingWidget, next, n);
                    }
                    return true;
                }
            } else if (event.type === "pointerup" || event.type === "mouseup") {
                this._dragRail = false;
                if (this._dragStartX !== null) {
                    const wasDrag = this._didDrag;
                    this._dragStartX = null;
                    this._dragStartVal = null;
                    this._didDrag = false;

                    if (!wasDrag && app.canvas) {
                        app.canvas.prompt(
                            `${rangeTag || tag} (${min} to ${max})`,
                            String(backingWidget.value),
                            (val) => {
                                const parsed = isInt ? parseInt(val, 10) : parseFloat(val);
                                if (!Number.isNaN(parsed)) {
                                    const next = clampNum(parsed, min, max, isInt ? 0 : decimals);
                                    setWidgetValue(backingWidget, next, n);
                                }
                            },
                            event
                        );
                    }
                    return true;
                }
            }
            return false;
        },
    };
}

export function createStyledTextRowWidget(node, backingWidget, config = {}) {
    const {
        tag = "FILE",
        tagWidth = null,
        color = HADES_THEME.emerald,
        promptTitle = "Enter Value",
        suffix = "",
        emptyPlaceholder = "— None —",
        numeric = false,
        onEdit = null,
        displayValue = null,
        isDisabled = null,
        disabledText = () => "",
        tooltip = config.tooltip || escapeTooltip(backingWidget?.tooltip || backingWidget?.options?.tooltip || ""),
    } = config;

    return {
        name: `hades_text_${backingWidget?.name || tag}`,
        _hadesBackingWidget: backingWidget,
        _hadesTag: tag,
        type: "custom",
        value: "",
        tooltip: "",
        tooltipHtml: tooltip,
        tagColor: color,
        options: { serialize: false, tooltip: "" },
        serialize: false,
        _bounds: null,

        computeSize(width) {
            return [width, 28];
        },

        draw(ctx, n, widgetWidth, y) {
            const margin = 12;
            const x = margin;
            const w = widgetWidth - margin * 2;
            const h = 24;
            const rowY = y + 2;
            const disabled = Boolean(isDisabled?.());

            ctx.save();
            if (disabled) ctx.globalAlpha = 0.45;
            drawRowSurface(ctx, x, rowY, w, h);

            const isNarrow = w < 280;
            const tagW = tagWidth || (isNarrow ? 48 : 56);
            drawRowLabel(ctx, x, rowY, h, tagW, tag);
            ctx.textBaseline = "middle";

            let sfxW = 0;
            if (suffix) {
                ctx.font = HADES_FONT.small;
                sfxW = ctx.measureText(suffix).width + 10;
                ctx.fillStyle = HADES_THEME.textMuted;
                ctx.textAlign = "right";
                ctx.fillText(suffix, x + w - 6, rowY + h * 0.5 + 0.5);
            }

            const rawVal = String(backingWidget?.value ?? "").trim();
            const displayVal = displayValue ? displayValue(rawVal) : suffix && rawVal.toLowerCase().endsWith(suffix.toLowerCase()) ? rawVal.slice(0, -suffix.length) : rawVal;

            ctx.save();
            ctx.beginPath();
            ctx.rect(x + tagW + 8, rowY, w - tagW - sfxW - 14, h);
            ctx.clip();
            const shown = disabled ? disabledText() : displayVal;
            ctx.font = shown && !disabled ? HADES_FONT.text : `italic ${HADES_FONT.text}`;
            ctx.fillStyle = shown && !disabled ? HADES_THEME.textPrimary : HADES_THEME.textMuted;
            ctx.textAlign = "left";
            ctx.fillText(shown || emptyPlaceholder, x + tagW + 10, rowY + h * 0.5 + 0.5);
            ctx.restore();

            this._bounds = { x, y: rowY, w, h };
            ctx.restore();
        },

        mouse(event, pos, n) {
            if ((event.type !== "pointerdown" && event.type !== "mousedown") || !this._bounds || !backingWidget) {
                return false;
            }
            const [mx, my] = pos;
            const b = this._bounds;
            if (mx >= b.x && mx <= b.x + b.w && my >= b.y && my <= b.y + b.h) {
                if (isDisabled?.()) return true;
                if (onEdit) {
                    onEdit(event, n);
                    return true;
                }
                if (app.canvas) {
                    app.canvas.prompt(
                        promptTitle,
                        String(backingWidget.value || ""),
                        (val) => {
                            if (numeric) {
                                const parsed = Number.parseInt(String(val ?? "").trim(), 10);
                                if (!Number.isNaN(parsed)) setWidgetValue(backingWidget, Math.max(0, parsed), n);
                                return;
                            }
                            setWidgetValue(backingWidget, String(val ?? "").trim(), n);
                        },
                        event
                    );
                }
                return true;
            }
            return false;
        },
    };
}

export function createStyledToggleWidget(node, backingWidget, config = {}) {
    const {
        tag = "FLAG",
        tagWidth = null,
        color = HADES_THEME.emerald,
        label = backingWidget?.name || "",
        onText = "ENABLED",
        offText = "DISABLED",
        tooltip = config.tooltip || escapeTooltip(backingWidget?.tooltip || backingWidget?.options?.tooltip || ""),
    } = config;

    return {
        name: `hades_toggle_${backingWidget?.name || label}`,
        _hadesBackingWidget: backingWidget,
        _hadesTag: tag,
        type: "custom",
        value: "",
        tooltip: "",
        tooltipHtml: tooltip,
        options: { serialize: false, tooltip: "" },
        serialize: false,
        _bounds: null,

        computeSize(width) {
            return [width, 28];
        },

        draw(ctx, n, widgetWidth, y) {
            const margin = 12;
            const x = margin;
            const w = widgetWidth - margin * 2;
            const h = 24;
            const rowY = y + 2;
            const isOn = Boolean(backingWidget?.value);

            ctx.save();
            drawRowSurface(ctx, x, rowY, w, h);

            const isNarrow = w < 280;
            ctx.font = HADES_FONT.label;
            const tagW = tagWidth || Math.max(isNarrow ? 44 : 52, Math.round(ctx.measureText(tag).width + 18));
            drawRowLabel(ctx, x, rowY, h, tagW, tag);
            ctx.textBaseline = "middle";

            ctx.font = HADES_FONT.label;
            const currentPillText = isOn ? onText : offText;
            const naturalPillW = Math.round(ctx.measureText(currentPillText).width + (isNarrow ? 10 : 14));
            const pillW = Math.max(isNarrow ? 66 : 76, naturalPillW);
            const pillX = x + w - pillW - 3;
            const pillY = rowY + 3;
            const pillH = h - 6;

            if (label) {
                const labelStartX = x + tagW + (isNarrow ? 6 : 10);
                const labelMaxW = Math.max(0, pillX - labelStartX - 6);

                if (labelMaxW > 8) {
                    ctx.save();
                    ctx.beginPath();
                    ctx.rect(labelStartX, rowY, labelMaxW, h);
                    ctx.clip();

                    ctx.font = HADES_FONT.text;
                    ctx.fillStyle = HADES_THEME.textPrimary;
                    ctx.textAlign = "left";
                    ctx.textBaseline = "middle";

                    let displayLabel = label;
                    if (ctx.measureText(displayLabel).width > labelMaxW && displayLabel.includes(" (")) {
                        const simplified = displayLabel.replace(/\s*\([^)]*\)/, "");
                        if (ctx.measureText(simplified).width <= labelMaxW) {
                            displayLabel = simplified;
                        }
                    }

                    if (ctx.measureText(displayLabel).width > labelMaxW) {
                        while (displayLabel.length > 2 && ctx.measureText(displayLabel + "...").width > labelMaxW) {
                            displayLabel = displayLabel.slice(0, -1);
                        }
                        displayLabel += "...";
                    }

                    ctx.fillText(displayLabel, labelStartX, rowY + h * 0.5 + 0.5);
                    ctx.restore();
                }
            }

            drawRoundedRect(ctx, pillX, pillY, pillW, pillH, 3);
            ctx.fillStyle = isOn ? `${HADES_THEME.accent}26` : HADES_THEME.bgControl;
            ctx.fill();
            ctx.strokeStyle = isOn ? HADES_THEME.borderActive : HADES_THEME.borderSubtle;
            ctx.stroke();

            ctx.font = HADES_FONT.label;
            ctx.fillStyle = isOn ? HADES_THEME.textPrimary : HADES_THEME.textMuted;
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText(currentPillText, pillX + pillW * 0.5, pillY + pillH * 0.5 + 0.5);

            this._bounds = { x, y: rowY, w, h };
            ctx.restore();
        },

        mouse(event, pos, n) {
            if (!this._bounds) return false;
            const [mx, my] = pos;
            const b = this._bounds;
            const isInside = mx >= b.x && mx <= b.x + b.w && my >= b.y && my <= b.y + b.h;

            if ((event.type === "pointerdown" || event.type === "mousedown") && isInside && backingWidget) {
                setWidgetValue(backingWidget, !backingWidget.value, n);
                return true;
            }
            return false;
        },
    };
}

export function createSlotRowWidget(node, slotIndex, wOn, wLora, wStrength, wEnableAll) {
    return {
        name: `hades_lora_slot_ui_${slotIndex}`,
        type: "custom",
        value: "",
        options: { serialize: false },
        serialize: false,
        _hitZones: null,
        _dragStartX: null,
        _dragStartVal: null,
        _didDrag: false,

        computeSize(width) {
            return [width, 30];
        },

        draw(ctx, n, widgetWidth, y) {
            const margin = 12;
            const x = margin;
            const w = widgetWidth - margin * 2;
            const h = 26;
            const rowY = y + 2;

            const masterOn = wEnableAll ? Boolean(wEnableAll.value) : true;
            const isOn = Boolean(wOn?.value);
            const loraVal = wLora?.value ?? "None";
            const hasLora = loraVal !== "None";
            const strength = clampNum(wStrength?.value ?? 1.0, -10.0, 10.0, 2);
            const effectiveActive = masterOn && isOn && hasLora && strength !== 0;

            ctx.save();

            drawRowSurface(ctx, x, rowY, w, h, effectiveActive);

            const toggleX = x + 6;
            const toggleY = rowY + 5;
            const toggleW = 30;
            const toggleH = 16;

            drawRoundedRect(ctx, toggleX, toggleY, toggleW, toggleH, 8);
            ctx.fillStyle = isOn && masterOn ? HADES_THEME.accent : HADES_THEME.borderSubtle;
            ctx.fill();

            const knobR = 6;
            const knobX = isOn ? toggleX + toggleW - knobR - 2 : toggleX + knobR + 2;
            const knobY = toggleY + toggleH * 0.5;
            ctx.beginPath();
            ctx.arc(knobX, knobY, knobR, 0, Math.PI * 2);
            ctx.fillStyle = isOn && masterOn ? HADES_THEME.textPrimary : HADES_THEME.textMuted;
            ctx.fill();

            ctx.font = HADES_FONT.label;
            ctx.fillStyle = effectiveActive ? HADES_THEME.textSecondary : HADES_THEME.textMuted;
            ctx.textAlign = "left";
            ctx.textBaseline = "middle";
            ctx.fillText(slotIndex === 1 ? "PRI" : `S${slotIndex}`, toggleX + toggleW + 5, rowY + h * 0.5);

            const strZoneW = 100;
            const strZoneX = x + w - strZoneW - 4;
            const strZoneY = rowY + 3;
            const strZoneH = h - 6;
            const btnW = 18;

            drawRoundedRect(ctx, strZoneX, strZoneY, strZoneW, strZoneH, 4);
            ctx.fillStyle = HADES_THEME.bgControl;
            ctx.fill();
            ctx.strokeStyle = HADES_THEME.borderSubtle;
            ctx.stroke();

            const centerX = strZoneX + btnW;
            const centerW = strZoneW - btnW * 2;
            const norm = Math.max(-1, Math.min(1, strength / 2.0));
            const midX = centerX + centerW * 0.5;
            const barW = Math.abs(norm) * (centerW * 0.5);
            if (barW > 0.5 && isOn && hasLora) {
                ctx.fillStyle = strength >= 0 ? `${HADES_THEME.accent}33` : `${HADES_THEME.danger}33`;
                ctx.fillRect(strength >= 0 ? midX : midX - barW, strZoneY + 1, barW, strZoneH - 2);
            }

            ctx.font = HADES_FONT.text;
            ctx.textAlign = "center";
            ctx.fillStyle = isOn ? HADES_THEME.textMuted : HADES_THEME.borderSubtle;
            ctx.fillText("−", strZoneX + btnW * 0.5, strZoneY + strZoneH * 0.5 + 0.5);
            ctx.fillText("+", strZoneX + strZoneW - btnW * 0.5, strZoneY + strZoneH * 0.5 + 0.5);

            ctx.font = HADES_FONT.value;
            ctx.fillStyle = effectiveActive ? HADES_THEME.textPrimary : HADES_THEME.textMuted;
            const strText = (strength >= 0 ? "+" : "") + strength.toFixed(2);
            ctx.fillText(strText, centerX + centerW * 0.5, strZoneY + strZoneH * 0.5 + 0.5);

            const comboX = x + 62;
            const comboW = Math.max(40, strZoneX - comboX - 6);
            const comboY = rowY + 3;
            const comboH = h - 6;

            drawRoundedRect(ctx, comboX, comboY, comboW, comboH, 4);
            ctx.fillStyle = HADES_THEME.bgControl;
            ctx.fill();
            ctx.strokeStyle = HADES_THEME.borderSubtle;
            ctx.stroke();

            ctx.save();
            ctx.beginPath();
            ctx.rect(comboX + 6, comboY, comboW - 20, comboH);
            ctx.clip();

            ctx.font = hasLora ? HADES_FONT.text : `italic ${HADES_FONT.text}`;
            ctx.fillStyle = !isOn || !masterOn ? HADES_THEME.textMuted : hasLora ? HADES_THEME.textPrimary : HADES_THEME.textMuted;
            ctx.textAlign = "left";
            ctx.fillText(formatCleanLabel(loraVal), comboX + 7, comboY + comboH * 0.5 + 0.5);
            ctx.restore();

            ctx.fillStyle = HADES_THEME.textMuted;
            ctx.font = HADES_FONT.small;
            ctx.textAlign = "center";
            ctx.fillText("▾", comboX + comboW - 9, comboY + comboH * 0.5 + 0.5);

            this._hitZones = {
                rowY,
                h,
                toggle: { x: toggleX, w: 54 },
                combo: { x: comboX, w: comboW },
                decBtn: { x: strZoneX, w: btnW },
                strCenter: { x: centerX, w: centerW },
                incBtn: { x: strZoneX + strZoneW - btnW, w: btnW },
            };

            ctx.restore();
        },

        mouse(event, pos, n) {
            const zones = this._hitZones;
            if (!zones) return false;
            const [mx, my] = pos;

            if (event.type === "pointerdown" || event.type === "mousedown") {
                if (my < zones.rowY || my > zones.rowY + zones.h) return false;

                if (mx >= zones.toggle.x && mx <= zones.toggle.x + zones.toggle.w) {
                    if (wOn) setWidgetValue(wOn, !wOn.value, n);
                    return true;
                }

                if (mx >= zones.combo.x && mx <= zones.combo.x + zones.combo.w) {
                    const values = wLora?.options?.values || ["None"];
                    new LiteGraph.ContextMenu(values, {
                        event,
                        title: `Slot ${slotIndex} LoRA`,
                        className: "dark",
                        scale: Math.max(1, app.canvas?.ds?.scale || 1),
                        callback: (selected) => {
                            if (wLora && selected !== undefined) {
                                setWidgetValue(wLora, selected, n);
                                if (selected !== "None" && wOn && !wOn.value) {
                                    setWidgetValue(wOn, true, n);
                                }
                            }
                        },
                    });
                    return true;
                }

                if (mx >= zones.decBtn.x && mx <= zones.decBtn.x + zones.decBtn.w) {
                    if (wStrength) {
                        setWidgetValue(wStrength, clampNum(Number(wStrength.value) - 0.05, -10.0, 10.0, 2), n);
                    }
                    return true;
                }

                if (mx >= zones.incBtn.x && mx <= zones.incBtn.x + zones.incBtn.w) {
                    if (wStrength) {
                        setWidgetValue(wStrength, clampNum(Number(wStrength.value) + 0.05, -10.0, 10.0, 2), n);
                    }
                    return true;
                }

                if (mx >= zones.strCenter.x && mx <= zones.strCenter.x + zones.strCenter.w) {
                    this._dragStartX = mx;
                    this._dragStartVal = clampNum(wStrength?.value ?? 1.0, -10.0, 10.0, 2);
                    this._didDrag = false;
                    return true;
                }
            } else if (event.type === "pointermove" || event.type === "mousemove") {
                if (this._dragStartX !== null && wStrength) {
                    const dx = mx - this._dragStartX;
                    if (Math.abs(dx) > 2) {
                        this._didDrag = true;
                        setWidgetValue(wStrength, clampNum(this._dragStartVal + dx * 0.01, -10.0, 10.0, 2), n);
                    }
                    return true;
                }
            } else if (event.type === "pointerup" || event.type === "mouseup") {
                if (this._dragStartX !== null) {
                    const wasDrag = this._didDrag;
                    this._dragStartX = null;
                    this._dragStartVal = null;
                    this._didDrag = false;

                    if (!wasDrag && wStrength && app.canvas) {
                        app.canvas.prompt(
                            `Slot ${slotIndex} Strength (-10.0 to 10.0)`,
                            String(wStrength.value),
                            (val) => {
                                const parsed = parseFloat(val);
                                if (!Number.isNaN(parsed)) {
                                    setWidgetValue(wStrength, clampNum(parsed, -10.0, 10.0, 2), n);
                                }
                            },
                            event
                        );
                    }
                    return true;
                }
            }
            return false;
        },
    };
}
