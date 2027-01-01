import { api } from "../../scripts/api.js";
import { app } from "../../scripts/app.js";
import { HADES_FONT, HADES_THEME, applyNodeFrameStyle, createStyledTextRowWidget, drawRoundedRect, finalizeHadesNode, hideBackingWidget } from "./hades_widgets.js";

// =============================================================================
// ANIMA IMAGE COMPARE: slider or side by side, a stop at each part that changed, and a blind vote
// =============================================================================
const ROW_H = 28;
const MIN_VIEW_H = 160;
const FIRST_VIEW_H = 760; // at most, when the node takes the shape of its first images
const GAP = 6;
const CLICK_ZOOM = 0.3; // of the image, what a click on it shows

const viewUrl = (f) => api.apiURL(`/view?filename=${encodeURIComponent(f.filename)}&type=${f.type}&subfolder=${encodeURIComponent(f.subfolder || "")}`);

function shuffled(count) {
    const order = [...Array(count).keys()];
    for (let i = count - 1; i > 0; i--) {
        const j = Math.floor(Math.random() * (i + 1));
        [order[i], order[j]] = [order[j], order[i]];
    }
    return order;
}

// The square view (from 0 to 1) of side `side` around a point, kept inside the image
function viewAround(x, y, side) {
    const place = (c) => Math.max(0, Math.min(1 - side, c - side / 2));
    return { x: place(x), y: place(y), side };
}

export function createCompareViewer(node, names) {
    const state = { pictures: [], letters: [], at: 0, mode: "slider", left: 0, right: 1, view: null, change: -1, split: 1, blind: false, rounds: [] };
    const loaded = new Map();
    let zones = [];

    const picture = () => state.pictures[state.at];
    const count = () => state.letters.length;
    const round = () => (state.blind ? (state.rounds[state.at] ??= { order: shuffled(count()), choice: null }) : null);
    const order = () => round()?.order ?? [...Array(count()).keys()];
    const nameOf = (i) => names()[i] || state.letters[i];
    const label = (position) => (state.blind && round().choice === null ? String(position + 1) : nameOf(order()[position]));
    const votes = () => (node.properties.hades_votes ??= {});

    const load = (i) => {
        const url = viewUrl(picture().images[i]);
        if (!loaded.has(url)) {
            const img = new Image();
            img.onload = refit;
            img.src = url;
            loaded.set(url, img);
        }
        const img = loaded.get(url);
        return img.complete && img.naturalWidth ? img : null;
    };
    const imageAt = (position) => load(order()[position]);
    const changes = () => {
        const all = picture().changes;
        if (state.mode === "side" || count() < 2) return all.all;
        const [a, b] = [order()[state.left], order()[state.right]].sort();
        return a === b ? [] : all[`${a}${b}`];
    };
    const repaint = () => node.setDirtyCanvas(true, true);
    // The size is the user's: the node only grows, for a new row of buttons or, once, for the shape of its first images
    const refit = () => {
        let height = node.computeSize()[1];
        const view = picture() && !node.properties.hades_fitted && frames(node.size[0], 0, FIRST_VIEW_H);
        if (view) {
            node.properties.hades_fitted = true;
            height += view.height - MIN_VIEW_H;
        }
        if (height > node.size[1]) node.setSize([node.size[0], height]);
        repaint();
    };
    const goTo = (change) => {
        state.change = change;
        const part = changes()?.[change];
        state.view = part ? viewAround((part[0] + part[2]) / 2, (part[1] + part[3]) / 2, Math.min(1, Math.max(0.12, 1.8 * Math.max(part[2] - part[0], part[3] - part[1])))) : null;
    };
    const show = (values) => {
        Object.assign(state, values);
        goTo(-1);
        refit();
    };
    const step = (by) => {
        const stops = changes().length + 1; // the whole image is one of them
        goTo(((state.change + 1 + by + stops) % stops) - 1);
        repaint();
    };
    const vote = (position) => {
        const key = position === null ? "=" : state.letters[order()[position]];
        round().choice = key;
        votes()[key] = (votes()[key] || 0) + 1;
        refit();
    };

    const buttonRows = () => {
        const button = (text, onClick, on = false, width = 1, hint = false) => ({ text, onClick, on, width, hint });
        const text = (value, width) => button(value, null, false, width, true);
        const rows = [[
            button("SLIDER", () => show({ mode: "slider" }), state.mode === "slider"),
            button("SIDE BY SIDE", () => show({ mode: "side" }), state.mode === "side"),
            button("BLIND", () => show({ blind: !state.blind, rounds: [] }), state.blind),
        ]];
        if (!picture()) return { above: rows, below: [] };
        const several = (way, n, width) => [button("◀", () => way(-1), false, 0.25), text(n, width), button("▶", () => way(1), false, 0.25)];
        if (state.pictures.length > 1) {
            rows.push(several((by) => show({ at: (state.at + by + state.pictures.length) % state.pictures.length }), `IMAGE ${state.at + 1} OF ${state.pictures.length}`, 2));
        }
        if (count() > 2 && state.mode === "slider") {
            const pick = (side) => state.letters.map((_, i) => button(label(i), () => show({ [side]: i }), state[side] === i));
            rows.push([...pick("left"), text("|", 0.2), ...pick("right")]);
        }
        const parts = changes();
        if (count() > 1) {
            if (parts?.length) rows.push(several(step, state.change < 0 ? (state.view ? "ZOOM: CLICK TO GO BACK" : `${parts.length} CHANGE${parts.length > 1 ? "S" : ""}`) : `CHANGE ${state.change + 1} OF ${parts.length}`, 2));
            else rows.push([text(state.view ? "ZOOM: CLICK TO GO BACK" : parts ? "NO VISIBLE CHANGES" : "CHANGED ALL OVER: CLICK TO ZOOM IN")]);
        }
        const below = [];
        if (state.blind && count() > 1) {
            const { choice } = round();
            if (choice === null) below.push([...state.letters.map((_, i) => button(`${i + 1} IS BETTER`, () => vote(i))), button("TIE", () => vote(null), false, 0.6)]);
            else below.push([text(choice === "=" ? "TIE" : `YOU CHOSE: ${nameOf(state.letters.indexOf(choice))}`)]);
            const cast = votes();
            if (choice !== null && Object.keys(cast).length) {
                const score = [...state.letters.map((x, i) => `${nameOf(i)} ${cast[x] || 0}`), `tie ${cast["="] || 0}`].join("   ·   ");
                below.push([text(score, 3), button("RESET", () => {
                    node.properties.hades_votes = {};
                    refit();
                }, false, 0.5)]);
            }
        }
        return { above: rows, below };
    };

    // The frames of the images, as large as they fit in the room the node leaves
    const frames = (width, top, room) => {
        const first = load(0);
        if (!first) return null;
        const shown = state.mode === "side" ? count() : 1;
        const columns = shown === 4 ? 2 : shown;
        const lines = Math.ceil(shown / columns);
        const ratio = first.naturalHeight / first.naturalWidth;
        const w = Math.min((width - 24 - GAP * (columns - 1)) / columns, (room - GAP * (lines - 1)) / lines / ratio);
        const h = w * ratio;
        const x = (width - w * columns - GAP * (columns - 1)) / 2;
        const list = [...Array(shown).keys()].map((i) => ({ x: x + (i % columns) * (w + GAP), y: top + Math.floor(i / columns) * (h + GAP), w, h }));
        return { list, height: lines * h + GAP * (lines - 1) };
    };

    const drawRow = (ctx, row, width, y) => {
        const total = row.reduce((sum, b) => sum + b.width, 0);
        const unit = (width - 24 - GAP * (row.length - 1)) / total;
        let x = 12;
        for (const b of row) {
            const w = unit * b.width;
            if (!b.hint) {
                drawRoundedRect(ctx, x, y + 2, w, 22, 4);
                ctx.fillStyle = b.on ? `${HADES_THEME.accent}30` : HADES_THEME.bgControl;
                ctx.fill();
                ctx.strokeStyle = b.on ? HADES_THEME.accent : HADES_THEME.borderSubtle;
                ctx.lineWidth = 1;
                ctx.stroke();
                zones.push({ x, y: y + 2, w, h: 22, onClick: b.onClick });
            }
            ctx.save();
            ctx.beginPath();
            ctx.rect(x, y, w, ROW_H);
            ctx.clip();
            ctx.font = HADES_FONT.label;
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillStyle = b.on ? HADES_THEME.textPrimary : HADES_THEME.textSecondary;
            ctx.fillText(b.text, x + w / 2, y + 13.5);
            ctx.restore();
            x += w + GAP;
        }
    };

    const drawImageIn = (ctx, img, f, fromX = f.x) => {
        const { x, y, side } = state.view ?? { x: 0, y: 0, side: 1 };
        // An image of another shape is shown whole inside the frame; a few pixels of rounding are not another shape
        const shape = img.naturalWidth / img.naturalHeight / (f.w / f.h);
        const same = Math.abs(shape - 1) < 0.02;
        const w = same || shape > 1 ? f.w : f.w * shape;
        const h = same || shape < 1 ? f.h : f.h / shape;
        ctx.save();
        ctx.beginPath();
        ctx.rect(fromX, f.y, f.x + f.w - fromX, f.h);
        ctx.clip();
        ctx.fillStyle = HADES_THEME.bgControl;
        ctx.fillRect(fromX, f.y, f.x + f.w - fromX, f.h);
        ctx.drawImage(img, f.x + ((f.w - w) / 2 - x * f.w) / side, f.y + ((f.h - h) / 2 - y * f.h) / side, w / side, h / side);
        ctx.restore();
    };

    const drawName = (ctx, text, f, right = false) => {
        ctx.font = HADES_FONT.label;
        ctx.textBaseline = "middle";
        ctx.textAlign = "left";
        const w = Math.min(f.w / 2 - 8, ctx.measureText(text).width + 10);
        const x = right ? f.x + f.w - w - 5 : f.x + 5;
        ctx.fillStyle = "#000000aa";
        ctx.fillRect(x, f.y + 5, w, 16);
        ctx.fillStyle = "#ffffff";
        ctx.fillText(text, x + 5, f.y + 13.5, w - 10);
    };

    const widget = {
        name: "hades_image_compare",
        type: "custom",
        value: "",
        options: { serialize: false },
        serialize: false,
        state, // read by the tests
        zones: () => zones,

        setOutput(output) {
            const same = output.letters.length === count();
            Object.assign(state, { letters: output.letters, pictures: output.pictures, rounds: [] });
            loaded.clear();
            show({ at: Math.min(state.at, state.pictures.length - 1), ...(same ? {} : { left: 0, right: Math.max(0, count() - 1) }) });
        },

        // Without a computeSize, both renderers give the widget all the height the node has left
        computeLayoutSize() {
            const { above, below } = buttonRows();
            return { minHeight: (above.length + below.length) * ROW_H + MIN_VIEW_H + 12, minWidth: 1 };
        },

        draw(ctx, n, width, y) {
            followPointer(ctx.canvas);
            zones = [];
            const { above, below } = buttonRows();
            const room = Math.max(MIN_VIEW_H, fillRow(ctx, width) - (above.length + below.length) * ROW_H - 12);
            for (const row of above) {
                drawRow(ctx, row, width, y);
                y += ROW_H;
            }
            const view = picture() && frames(width, y + 2, room);
            if (!view) {
                drawRow(ctx, [{ text: picture() ? "LOADING" : "RUN THE WORKFLOW TO COMPARE THE IMAGES", width: 1, hint: true }], width, y);
                return;
            }
            if (state.mode === "side") {
                view.list.forEach((f, i) => {
                    const img = imageAt(i);
                    if (img) drawImageIn(ctx, img, f);
                    drawName(ctx, label(i), f);
                });
            } else {
                const [f] = view.list;
                const [left, right] = [imageAt(count() > 1 ? state.left : 0), count() > 1 ? imageAt(state.right) : null];
                if (left) drawImageIn(ctx, left, f);
                const cut = f.x + f.w * state.split;
                if (right && state.split < 1) {
                    drawImageIn(ctx, right, f, cut);
                    ctx.fillStyle = "#ffffffcc";
                    ctx.fillRect(cut, f.y, 1, f.h);
                }
                drawName(ctx, label(count() > 1 ? state.left : 0), f);
                if (count() > 1) drawName(ctx, label(state.right), f, true);
            }
            for (const f of view.list) zones.push({ ...f, view: true });
            y += view.height + 4;
            for (const row of below) {
                drawRow(ctx, row, width, y);
                y += ROW_H;
            }
        },

        // Over the image the slider is where the pointer is; anywhere else the left image is shown whole
        follow(x, y) {
            const f = state.mode === "slider" && zones.find((z) => z.view && x >= z.x && x <= z.x + z.w && y >= z.y && y <= z.y + z.h);
            const split = f ? (x - f.x) / f.w : 1;
            if (split === state.split) return;
            state.split = split;
            repaint();
        },

        mouse(event, [x, y]) {
            if (event.type !== "pointerdown" && event.type !== "mousedown") return false;
            const zone = zones.find((z) => x >= z.x && x <= z.x + z.w && y >= z.y && y <= z.y + z.h);
            if (!zone) return false;
            if (zone.view) {
                state.change = -1;
                state.view = state.view ? null : viewAround((x - zone.x) / zone.w, (y - zone.y) / zone.h, CLICK_ZOOM);
                repaint();
            } else {
                zone.onClick();
            }
            return true;
        },
    };

    // Nodes 2.0 draws the widget on a canvas of its own and passes it only clicks: the pointer over it is read here
    const followPointer = (el) => {
        if (!el || el === app.canvas?.canvas || el._hadesCompare) return;
        el._hadesCompare = true;
        el.addEventListener("pointermove", (e) => !e.buttons && widget.follow(e.offsetX, e.offsetY - widget._canvasTop(el)));
        el.addEventListener("pointerleave", () => widget.follow(-1, -1));
    };
    // Nodes 2.0 stretches the row of the widget but leaves its canvas at the least height
    const rows = new ResizeObserver(() => repaint());
    const fillRow = (ctx, width) => {
        const el = ctx.canvas;
        const row = el !== app.canvas?.canvas && el.parentElement;
        if (!row) return widget.computedHeight ?? 0;
        rows.observe(row);
        const pixels = Math.round((row.clientHeight + 2) * (el.width / width));
        if (el.height !== pixels) {
            const transform = ctx.getTransform();
            el.height = pixels;
            ctx.setTransform(transform);
        }
        return row.clientHeight;
    };
    // LiteGraph stores here the height it gave the widget; as the least height of a row in Nodes 2.0, it would never shrink back
    let given;
    Object.defineProperty(widget, "computedHeight", { get: () => (LiteGraph.vueNodesMode ? widget.computeLayoutSize().minHeight : given), set: (h) => { given = h; }, configurable: true });
    return widget;
}

export function setupImageCompareUI(node) {
    applyNodeFrameStyle(node);
    const wNames = node.widgets.find((w) => w.name === "names");
    hideBackingWidget(wNames);
    node.addCustomWidget(createStyledTextRowWidget(node, wNames, { tag: "NAMES", color: HADES_THEME.accent, promptTitle: "What to call each image, separated by commas", emptyPlaceholder: "before, after" }));

    const viewer = createCompareViewer(node, () => String(wNames.value ?? "").split(",").map((x) => x.trim()));
    node.addCustomWidget(viewer);
    // It is the content of the node, not a HaDeS version of an input: it stays in the vanilla view
    viewer._isHadesCustom = false;
    node._hadesCustomWidgets = node._hadesCustomWidgets.filter((w) => w !== viewer);
    node._hadesKeepsHeight = true;

    const { onMouseMove, onMouseLeave, onExecuted } = node;
    node.onMouseMove = function (event, pos) {
        onMouseMove?.apply(this, arguments);
        viewer.follow(pos[0], pos[1]);
    };
    node.onMouseLeave = function () {
        onMouseLeave?.apply(this, arguments);
        viewer.follow(-1, -1);
    };
    node.onExecuted = function (output) {
        onExecuted?.apply(this, arguments);
        if (output?.pictures) viewer.setOutput(output);
    };
    finalizeHadesNode(node, 420);
}

export const COMPARE_NODE_DISPATCH = {
    HaDeSAnimaImageCompare: setupImageCompareUI,
};
