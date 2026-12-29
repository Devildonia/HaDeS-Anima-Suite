import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import {
    HADES_THEME,
    HADES_FONT,
    GROUP_META,
    applyNodeFrameStyle,
    clampNum,
    createAdvancedFoldRow,
    createSpectralBannerWidget,
    createStyledToggleWidget,
    drawRoundedRect,
    finalizeHadesNode,
    foldWhenAdvanced,
    formatCleanLabel,
    hideBackingWidget,
    resizeAround,
    setWidgetValue,
} from "./hades_widgets.js";

// =============================================================================
// ANIMA MULTI-LORA: a list of LoRA rows, stored as JSON in the node's hidden `loras` widget
// =============================================================================
const ROW_H = 30;
const PANEL_H = 42;
const ADD_H = 30;
const STRENGTH = { min: -10, max: 10, perPixel: 0.01 };
const GROUP_WEIGHT = { min: -2, max: 3, perPixel: 0.02 };
const GROUPS = [
    ["blocks_00_04", "BLOCKS_Layout_Geometry"],
    ["blocks_05_09", "BLOCKS_Global_Composition"],
    ["blocks_10_14", "BLOCKS_Subject_Identity"],
    ["blocks_15_19", "BLOCKS_Material_Substance"],
    ["blocks_20_23", "BLOCKS_Art_Style_Medium"],
    ["blocks_24_27", "BLOCKS_Lighting_Sharpness"],
]
    .map(([key, meta]) => ({ key, label: `${Number(key.slice(7, 9))}–${Number(key.slice(10))}`, color: GROUP_META[meta].color }))
    .concat({ key: "other_layers", label: "other", color: GROUP_META.base_ratio.color });

// LoRA names come from the workflow, which may be someone else's: never put them in HTML unescaped
const escapeHtml = (s) => String(s).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
const samePath = (s) => String(s).replace(/\\/g, "/");

// The Turbo LoRA node's list already holds every LoRA name and the few-step settings ComfyUI read from the files
const turboListSpec = () => LiteGraph.registered_node_types.HaDeSAnimaTurbo?.nodeData?.input?.required?.lora_name;
let fetchedNames = [];

function isMissing(name) {
    const known = turboListSpec()?.[0];
    return Array.isArray(known) && ![...known, ...fetchedNames].some((n) => samePath(n) === samePath(name));
}

// ---- searchable LoRA list ----
let closePicker = () => {};

async function openLoraPicker(event, onPick) {
    closePicker();
    const box = document.createElement("div");
    box.id = "hades-lora-search";
    Object.assign(box.style, {
        position: "fixed", zIndex: "100000", width: "420px", boxSizing: "border-box", padding: "8px",
        background: "#1b1e23", color: HADES_THEME.textPrimary, border: "1px solid #343a44", borderRadius: "6px",
        boxShadow: "0 8px 24px rgba(0,0,0,0.45)", font: "12px Inter, system-ui, -apple-system, 'Segoe UI', sans-serif",
        left: `${Math.max(8, Math.min(event.clientX - 20, window.innerWidth - 436))}px`,
        top: `${Math.max(8, Math.min(event.clientY + 8, window.innerHeight - 380))}px`,
    });
    const input = document.createElement("input");
    input.placeholder = "Loading LoRAs…";
    Object.assign(input.style, {
        width: "100%", boxSizing: "border-box", padding: "6px 8px", background: HADES_THEME.bgControl, color: "inherit",
        border: "1px solid #343a44", borderRadius: "4px", font: "inherit", outline: "none",
    });
    const list = document.createElement("div");
    Object.assign(list.style, { maxHeight: "300px", overflowY: "auto", marginTop: "6px" });
    box.append(input, list);
    document.body.append(box);
    for (const type of ["pointerdown", "wheel", "keydown"]) box.addEventListener(type, (e) => e.stopPropagation());

    const outside = (e) => {
        if (!box.contains(e.target)) close();
    };
    const close = () => {
        box.remove();
        document.removeEventListener("pointerdown", outside, true);
    };
    closePicker = close;
    document.addEventListener("pointerdown", outside, true);

    let names = [];
    let shown = [];
    let active = 0;
    const choose = (i) => {
        if (!shown[i]) return;
        close();
        onPick(shown[i]);
    };
    const highlight = (i, scroll) => {
        list.children[active]?.style.setProperty("background", "transparent");
        active = i;
        list.children[active]?.style.setProperty("background", "#2a3140");
        if (scroll) list.children[active]?.scrollIntoView({ block: "nearest" });
    };
    const render = () => {
        const words = input.value.toLowerCase().split(/\s+/).filter(Boolean);
        shown = names.filter((n) => words.every((w) => n.toLowerCase().includes(w))).slice(0, 300);
        list.replaceChildren(
            ...shown.map((name, i) => {
                const row = document.createElement("div");
                Object.assign(row.style, {
                    padding: "4px 6px", borderRadius: "4px", cursor: "pointer", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap",
                });
                const cut = samePath(name).lastIndexOf("/") + 1;
                const folder = document.createElement("span");
                folder.style.color = "#7d8592";
                folder.textContent = samePath(name).slice(0, cut);
                row.append(folder, name.slice(cut).replace(/\.safetensors$/i, ""));
                row.title = name;
                // pointermove, not pointerenter: rows rendered under a resting cursor must not steal the highlight from typing
                row.addEventListener("pointermove", () => {
                    if (active !== i) highlight(i, false);
                });
                row.addEventListener("pointerdown", (e) => {
                    if (e.button === 0) choose(i);
                });
                return row;
            })
        );
        highlight(0, true);
    };
    input.addEventListener("input", render);
    input.addEventListener("keydown", (e) => {
        if (e.key === "Escape") close();
        else if (e.key === "Enter") choose(active);
        else if (e.key === "ArrowDown" || e.key === "ArrowUp") {
            e.preventDefault();
            highlight(Math.max(0, Math.min(shown.length - 1, active + (e.key === "ArrowDown" ? 1 : -1))), true);
        }
    });
    input.focus();
    // Vue nodes take focus in the default action of the press that opened the list; take it back afterwards
    setTimeout(() => input.focus(), 0);

    const response = await api.fetchApi("/models/loras").catch(() => null);
    if (!response?.ok) {
        input.placeholder = "Could not read the LoRA list: is ComfyUI running?";
        return;
    }
    names = fetchedNames = await response.json();
    input.placeholder = `Search ${names.length.toLocaleString()} LoRAs…`;
    render();
}

// ---- the list ----
function readRows(backing) {
    try {
        const rows = JSON.parse(backing.value || "[]");
        return Array.isArray(rows) ? rows : [];
    } catch {
        return []; // a half-typed list in the standard ComfyUI view; the node reports it when it runs
    }
}

const isOn = (row) => row.on !== false;
const strengthOf = (row) => Number(row.strength ?? 1);
const weightOf = (row, key) => Number(row.groups?.[key] ?? 1);

function createLoraListWidget(node, backing, isEnabled) {
    const open = new Set(); // rows showing their block weights
    const write = (rows) => resizeAround(node, () => setWidgetValue(backing, JSON.stringify(rows), node));
    const edit = (i, change) => {
        const rows = readRows(backing);
        if (!rows[i]) return;
        change(rows[i]);
        write(rows);
    };
    // The strength of a row, or one of its block weights when `key` is given
    const setNumber = (i, key, value) => {
        const { min, max } = key ? GROUP_WEIGHT : STRENGTH;
        const v = clampNum(value, min, max, 2);
        edit(i, (row) => {
            if (key) row.groups = { ...row.groups, [key]: v };
            else row.strength = v;
        });
    };
    const getNumber = (row, key) => (key ? weightOf(row, key) : strengthOf(row));

    return {
        name: "hades_lora_list",
        _hadesBackingWidget: backing,
        _hadesTag: "LORAS",
        type: "custom",
        value: "",
        options: { serialize: false },
        serialize: false,
        _pillBounds: [], // click areas; the shared tooltip reads their `tooltip`
        _drag: null,

        computeSize(width) {
            const count = readRows(backing).length;
            return [width, count * ROW_H + [...open].filter((i) => i < count).length * PANEL_H + ADD_H];
        },

        draw(ctx, n, widgetWidth, y) {
            const T = HADES_THEME;
            const x = 12;
            const w = widgetWidth - 24;
            const zones = [];
            const zone = (kind, i, zx, zy, zw, zh, tooltip, key) => zones.push({ kind, i, key, x: zx, y: zy, w: zw, h: zh, tooltip });
            const recipes = turboListSpec()?.[1]?.recipes ?? {};
            const isNarrow = w < 300; // ComfyUI's side panel: the name gets the room of the − and + buttons and the tag
            let top = y + 2;
            ctx.save();
            ctx.textBaseline = "middle";

            readRows(backing).forEach((row, i) => {
                const h = 26;
                const mid = top + h / 2 + 0.5;
                const isActive = isEnabled() && isOn(row) && strengthOf(row) !== 0;
                drawRoundedRect(ctx, x, top, w, h, 5);
                ctx.fillStyle = T.bgPanel;
                ctx.fill();
                ctx.strokeStyle = T.borderSubtle;
                ctx.stroke();

                drawRoundedRect(ctx, x + 6, top + 5, 30, 16, 8);
                ctx.fillStyle = isOn(row) && isEnabled() ? T.accent : T.borderSubtle;
                ctx.fill();
                ctx.beginPath();
                ctx.arc(isOn(row) ? x + 28 : x + 14, top + 13, 6, 0, Math.PI * 2);
                ctx.fillStyle = isOn(row) && isEnabled() ? T.textPrimary : T.textMuted;
                ctx.fill();
                zone("toggle", i, x, top, 40, h);

                const removeX = x + w - 20;
                ctx.font = HADES_FONT.text;
                ctx.textAlign = "center";
                ctx.fillStyle = T.textMuted;
                ctx.fillText("×", removeX + 8, mid);
                zone("remove", i, removeX, top, 20, h, "Remove from the list");

                const barsX = removeX - 28;
                const hasWeights = GROUPS.some((g) => weightOf(row, g.key) !== 1);
                drawRoundedRect(ctx, barsX, top + 3, 26, h - 6, 4);
                ctx.fillStyle = open.has(i) ? T.bgControlHover : T.bgControl;
                ctx.fill();
                ctx.strokeStyle = open.has(i) ? T.borderActive : T.borderSubtle;
                ctx.stroke();
                GROUPS.forEach((g, k) => {
                    const barH = Math.max(1, (Math.min(2, Math.abs(weightOf(row, g.key))) / 2) * (h - 12));
                    ctx.fillStyle = hasWeights && isActive ? g.color : T.textMuted;
                    ctx.fillRect(barsX + 3 + k * 3, top + h - 6 - barH, 2, barH);
                });
                zone("weights", i, barsX, top, 26, h, "<strong>Strength per block group</strong><br>For LoRAs you only want in part of the model.");

                const numW = isNarrow ? 44 : 88;
                const stepW = isNarrow ? 0 : 18;
                const numX = barsX - numW - 4;
                const strength = strengthOf(row);
                drawRoundedRect(ctx, numX, top + 3, numW, h - 6, 4);
                ctx.fillStyle = T.bgControl;
                ctx.fill();
                ctx.strokeStyle = T.borderSubtle;
                ctx.stroke();
                ctx.font = HADES_FONT.text;
                ctx.fillStyle = T.textMuted;
                if (stepW) {
                    ctx.fillText("−", numX + 9, mid);
                    ctx.fillText("+", numX + numW - 9, mid);
                    zone("minus", i, numX, top, stepW, h);
                    zone("plus", i, numX + numW - stepW, top, stepW, h);
                }
                ctx.font = HADES_FONT.value;
                ctx.fillStyle = isActive ? (strength < 0 ? T.danger : T.textPrimary) : T.textMuted;
                ctx.fillText(strength.toFixed(2), numX + numW / 2, mid);
                zone("number", i, numX + stepW, top, numW - stepW * 2, h, "Drag, or click to type");

                const nameX = x + 44;
                let nameEnd = numX - 6;
                const recipe = recipes[row.name];
                if (recipe && !isNarrow) {
                    ctx.font = HADES_FONT.label;
                    const tagW = ctx.measureText("TURBO").width + 10;
                    nameEnd -= tagW;
                    drawRoundedRect(ctx, nameEnd, top + 6, tagW, h - 12, 3);
                    ctx.strokeStyle = T.warn;
                    ctx.stroke();
                    ctx.fillStyle = T.warn;
                    ctx.fillText("TURBO", nameEnd + tagW / 2, mid);
                    zone("name", i, nameEnd, top, tagW, h,
                        `<strong>Few-step LoRA: ${recipe.steps} steps, CFG ${recipe.cfg}</strong><br>In an Anima Turbo LoRA node it also sets the KSampler.`);
                    nameEnd -= 6;
                }
                const missing = row.name && isMissing(row.name);
                const nameW = Math.max(0, nameEnd - nameX);
                ctx.font = HADES_FONT.text;
                ctx.textAlign = "left";
                ctx.fillStyle = missing ? T.danger : isActive ? T.textPrimary : T.textMuted;
                let label = formatCleanLabel(row.name, "Pick a LoRA");
                if (ctx.measureText(label).width > nameW) {
                    while (label.length > 1 && ctx.measureText(`${label}…`).width > nameW) label = label.slice(0, -1);
                    label += "…";
                }
                ctx.fillText(label, nameX, mid);
                zone("name", i, nameX, top, nameW, h, `${escapeHtml(row.name)}${missing ? "<br><strong>Not found in models/loras</strong>" : ""}`);
                top += ROW_H;

                if (!open.has(i)) return;
                const cellW = (w - 12) / GROUPS.length;
                GROUPS.forEach((g, k) => {
                    const cellX = x + 12 + k * cellW;
                    const value = weightOf(row, g.key);
                    drawRoundedRect(ctx, cellX, top - 2, cellW - 3, PANEL_H - 6, 4);
                    ctx.fillStyle = T.bgControl;
                    ctx.fill();
                    ctx.fillStyle = g.color;
                    ctx.fillRect(cellX + 4, top, cellW - 11, 2);
                    ctx.textAlign = "center";
                    ctx.font = HADES_FONT.label;
                    ctx.fillStyle = T.textMuted;
                    ctx.fillText(isNarrow ? g.label.split("–")[0] : g.label, cellX + (cellW - 3) / 2, top + 10);
                    ctx.font = HADES_FONT.value;
                    ctx.fillStyle = value === 1 ? T.textSecondary : T.textPrimary;
                    ctx.fillText(value.toFixed(isNarrow ? 1 : 2), cellX + (cellW - 3) / 2, top + 24);
                    const where = g.key === "other_layers" ? "Everything outside the blocks" : `Blocks ${g.label}`;
                    zone("number", i, cellX, top - 2, cellW - 3, PANEL_H - 6, `<strong>${where}</strong><br>Multiplies the LoRA's strength. Drag, or click to type.`, g.key);
                });
                top += PANEL_H;
            });

            drawRoundedRect(ctx, x, top, w, 26, 5);
            ctx.setLineDash([3, 3]);
            ctx.strokeStyle = T.textMuted;
            ctx.stroke();
            ctx.setLineDash([]);
            ctx.font = HADES_FONT.label;
            ctx.textAlign = "center";
            ctx.fillStyle = T.textSecondary;
            ctx.fillText("+ ADD LORA", x + w / 2, top + 13.5);
            zone("add", -1, x, top, w, 26);
            ctx.restore();
            this._pillBounds = zones;
        },

        mouse(event, pos) {
            const [mx, my] = pos;
            if (event.type === "pointermove" || event.type === "mousemove") {
                const drag = this._drag;
                if (!drag) return false;
                if (Math.abs(mx - drag.x) > 2) drag.moved = true;
                if (drag.moved) setNumber(drag.i, drag.key, drag.value + (mx - drag.x) * (drag.key ? GROUP_WEIGHT : STRENGTH).perPixel);
                return true;
            }
            if (event.type === "pointerup" || event.type === "mouseup") {
                const drag = this._drag;
                this._drag = null;
                if (drag && !drag.moved) {
                    const { min, max } = drag.key ? GROUP_WEIGHT : STRENGTH;
                    app.canvas.prompt(`${drag.key ? "Block weight" : "Strength"} (${min} to ${max})`, String(drag.value), (text) => {
                        const value = parseFloat(text);
                        if (!Number.isNaN(value)) setNumber(drag.i, drag.key, value);
                    }, event);
                }
                return Boolean(drag);
            }
            if ((event.type !== "pointerdown" && event.type !== "mousedown") || event.button === 2) return false;
            const hit = this._pillBounds.find((z) => mx >= z.x && mx <= z.x + z.w && my >= z.y && my <= z.y + z.h);
            if (!hit) return false;
            const { kind, i, key } = hit;
            const row = readRows(backing)[i];
            if (kind === "add") openLoraPicker(event, (name) => write([...readRows(backing), { name, on: true, strength: 1 }]));
            else if (kind === "name") openLoraPicker(event, (name) => edit(i, (r) => (r.name = name)));
            else if (kind === "toggle") edit(i, (r) => (r.on = !isOn(r)));
            else if (kind === "minus" || kind === "plus") setNumber(i, null, strengthOf(row) + (kind === "plus" ? 0.05 : -0.05));
            else if (kind === "weights") resizeAround(node, () => (open.has(i) ? open.delete(i) : open.add(i)));
            else if (kind === "remove") {
                const stillOpen = [...open].filter((k) => k !== i).map((k) => (k > i ? k - 1 : k));
                open.clear();
                stillOpen.forEach((k) => open.add(k));
                write(readRows(backing).filter((_, k) => k !== i));
            } else this._drag = { i, key, x: mx, value: getNumber(row, key), moved: false };
            return true;
        },
    };
}

function setupMultiLoraUI(node) {
    applyNodeFrameStyle(node);
    const findW = (name) => node.widgets?.find((w) => w.name === name);
    const wEnabled = findW("enabled");
    const wLoras = findW("loras");
    const wProtect = findW("protect_llm_adapter");
    [wEnabled, wLoras, wProtect].forEach(hideBackingWidget);
    const isEnabled = () => Boolean(wEnabled.value);

    node.addCustomWidget(
        createSpectralBannerWidget(node, {
            title: "",
            getStatusText() {
                const rows = readRows(wLoras);
                if (!isEnabled()) return "OFF: the model passes through";
                return rows.length ? `${rows.filter((r) => isOn(r) && strengthOf(r) !== 0).length} OF ${rows.length} ON` : "NO LORAS YET";
            },
            getStatusColor: () => (isEnabled() && readRows(wLoras).some(isOn) ? HADES_THEME.ok : HADES_THEME.textMuted),
            actions: [
                {
                    label: "Mute all",
                    isActive: () => !isEnabled(),
                    tooltip: "Turns the whole node off and keeps the list",
                    onClick: () => setWidgetValue(wEnabled, !wEnabled.value, node),
                },
            ],
        })
    );
    node.addCustomWidget(createLoraListWidget(node, wLoras, isEnabled));
    node.addCustomWidget(createAdvancedFoldRow(1));
    node.addCustomWidget(
        foldWhenAdvanced(
            node,
            createStyledToggleWidget(node, wProtect, {
                tag: "ADAPTER",
                label: "Text adapter weights",
                onText: "LEFT OUT",
                offText: "APPLIED",
                tooltip: "Some LoRAs also carry weights for Anima's text adapter (llm_adapter). The suite leaves them out by default.",
            })
        )
    );

    const origOnRemoved = node.onRemoved;
    node.onRemoved = function () {
        closePicker();
        return origOnRemoved?.apply(this, arguments);
    };
    finalizeHadesNode(node, 420);
}

export const MULTILORA_NODE_DISPATCH = {
    HaDeSAnimaMultiLora: setupMultiLoraUI,
};
