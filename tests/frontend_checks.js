// In-page checks for tests/frontend_test.py. They pin the LiteGraph internals the HaDeS widgets rely on, so a
// ComfyUI frontend update that changes them fails CI instead of reaching users. Returns a list of failure strings.
async (mode) => {
    const app = window.comfyAPI.app.app;
    const failures = [];
    const fail = (msg) => failures.push(`[${mode}] ${msg}`);
    const tick = (ms) => new Promise((r) => setTimeout(r, ms));

    await app.extensionManager.setting.set("Comfy.VueNodes.Enabled", mode === "vue");
    await tick(500);
    app.graph.clear();
    LGraphCanvas.active_canvas = app.canvas;

    const types = Object.keys(LiteGraph.registered_node_types).filter((t) => t.startsWith("HaDeSAnima")).sort();
    if (types.length !== 35) fail(`expected 35 HaDeS node types, got ${types.length}`);

    const nodes = [];
    let x = 0;
    for (const type of types) {
        try {
            const node = LiteGraph.createNode(type);
            app.graph.add(node);
            node.pos = [x, 0];
            x += 600;
            nodes.push(node);
        } catch (e) {
            fail(`${type}: createNode threw ${e}`);
        }
    }
    app.canvas.ds.offset = [0, 0];
    app.canvas.setDirty(true, true);
    try {
        app.canvas.draw(true, true);
    } catch (e) {
        fail(`canvas draw threw ${e}`);
    }
    await tick(mode === "vue" ? 1500 : 200);

    const widgetsModule = await import((await (await fetch("/extensions")).json()).find((u) => u.endsWith("/hades_widgets.js")));

    for (const node of nodes) {
        const t = node.type;
        const styled = (node.widgets || []).filter((w) => w._hadesBackingWidget);
        const backing = (node.widgets || []).filter((w) => w._isHadesBacking);
        if (!node._hasHadesFrameStyle || !node._hadesCustomWidgets?.length) {
            fail(`${t}: HaDeS UI was not installed`);
            continue;
        }

        // Native widgets behind the styled rows stay hidden and take no space
        for (const w of backing) {
            if (!w.hidden || w.computeSize?.(400)?.[1] >= 0) fail(`${t}: backing widget '${w.name}' is visible`);
        }

        for (const row of styled) {
            const input = node.inputs?.find((i) => i.widget?.name === row._hadesBackingWidget.name);
            if (!input) continue;
            // A link dropped on a row goes to that row's input, not to the first input of its type
            if (node.getSlotFromWidget(row) !== input) fail(`${t}: dropping on row '${row.name}' does not target '${input.name}'`);
            // The input socket sits on its row (hidden widgets are skipped by the layout)
            if (mode === "classic" && row.y != null && row._hadesBackingWidget.hidden && !row.hidden && row.computeSize(400)[1] > 0 && Math.abs(input.pos?.[1] - (row.y + 14)) > 2) {
                fail(`${t}: socket of '${input.name}' at y=${input.pos?.[1]}, its row is at y=${row.y}`);
            }
        }

        // Vanilla view: the native widgets come back with a real height
        widgetsModule.setNodeClassicUI(node, true, true);
        for (const w of backing) {
            const h = w.computeSize ? w.computeSize(400)[1] : LiteGraph.NODE_WIDGET_HEIGHT;
            if (w.hidden || h <= 0) fail(`${t}: '${w.name}' is missing in the vanilla view`);
        }
        widgetsModule.setNodeClassicUI(node, false, true);

        if (mode === "vue") {
            const el = document.querySelector(`[data-node-id="${node.id}"]`);
            if (!el) fail(`${t}: no Vue node element`);
            const shown = styled.filter((w) => !w.options?.advanced).length;
            if (el && el.querySelectorAll("canvas").length < shown) fail(`${t}: Vue node renders ${el.querySelectorAll("canvas").length} widget canvases for ${shown} styled rows`);
        }
    }

    // Dropdowns open ComfyUI's searchable menu ("Filter list"). ComfyUI adds the box only to lists of more than 4
    // entries, so this uses the sampler list (a fresh install has no model files to fill the loader lists).
    // The row needs to be drawn once to know its bounds.
    app.graph.clear();
    const sampler = LiteGraph.createNode("HaDeSAnimaKSampler");
    app.graph.add(sampler);
    sampler.pos = [50, 50];
    app.canvas.ds.offset = [0, 0];
    app.canvas.ds.scale = 1;
    app.canvas.setDirty(true, true);
    app.canvas.draw(true, true);
    await tick(mode === "vue" ? 1500 : 100);
    const combo = sampler.widgets.find((w) => w.name === "hades_combo_sampler_name");
    if (combo?._bounds) {
        app.canvas.current_node = sampler;
        const b = combo._bounds;
        combo.mouse(new PointerEvent("pointerdown", { clientX: 200, clientY: 200 }), [b.x + 40, b.y + 5], sampler);
        await tick(300);
        const menu = document.querySelector(".litecontextmenu");
        if (!menu?.querySelector(".comfy-context-menu-filter")) fail("sampler dropdown has no filter box");
        menu?.remove();
    } else {
        fail("KSampler sampler dropdown row was not drawn");
    }

    // Tooltips: the suite's own on a row, away from the pointer; a press closes it and it stays closed on that row
    const hover = (row, dx) => {
        const b = row._rowBounds;
        let target = app.canvas.canvas, x, y;
        if (mode === "vue") {
            target = [...document.querySelectorAll("canvas")].find((c) => c._hadesWidget === row);
            const r = target.getBoundingClientRect();
            [x, y] = [r.left + r.width / 2 + dx, r.top + r.height / 2];
        } else {
            const r = target.getBoundingClientRect();
            [x, y] = [r.left + sampler.pos[0] + b.x + b.w / 2 + dx, r.top + sampler.pos[1] + b.y + b.h / 2];
        }
        target.dispatchEvent(new PointerEvent("pointermove", { clientX: x, clientY: y, bubbles: true }));
        return [x, y];
    };
    const tip = () => document.getElementById("hades-floating-tooltip");
    const visible = () => tip() && tip().style.display !== "none" && tip().style.opacity !== "0";
    for (const row of sampler.widgets.filter((w) => w._hadesTag && w.tooltip)) fail(`${row.name} also has ComfyUI's tooltip`);
    const row = sampler.widgets.find((w) => w.name === "hades_slider_flow_shift");
    const [px, py] = hover(row, 0);
    await tick(200);
    if (!visible()) fail("no tooltip on the shift row");
    const box = tip()?.getBoundingClientRect();
    if (box && px >= box.left && px <= box.right && py >= box.top && py <= box.bottom) fail("the tooltip is under the pointer");
    window.dispatchEvent(new PointerEvent("pointerdown"));
    hover(row, 6);
    await tick(200);
    if (visible()) fail("the tooltip comes back over a row just pressed");

    // Nodes 2.0: a value set from code repaints every row, the last one (drawn lower down in the node) included
    if (mode === "vue") {
        const el = [...document.querySelectorAll("canvas")].find((c) => c._hadesWidget === row);
        const inked = () => el.getContext("2d").getImageData(0, 0, el.width, el.height).data.some((v) => v);
        row._repaintCanvases(sampler);
        if (!inked()) fail("the shift row is blank after a repaint");
    }

    // Sliders: a click on the number opens the text box, and the rail reaches the whole shift range
    const shift = sampler.widgets.find((w) => w.name === "hades_slider_flow_shift");
    if (shift?._zones?.rail) {
        const { rail, numBox, rowY } = shift._zones;
        const send = (type, x) => shift.mouse(new PointerEvent(type, { clientX: 200, clientY: 200 }), [x, rowY + 5], sampler);
        send("pointerdown", rail.x + rail.w);
        send("pointerup", rail.x + rail.w);
        const top = shift._hadesBackingWidget.value;
        if (top !== 10) fail(`shift slider ends at ${top}, not 10`);
        send("pointerdown", numBox.x + numBox.w / 2);
        send("pointermove", numBox.x + numBox.w / 2 + 5);
        send("pointerup", numBox.x + numBox.w / 2 + 5);
        const dialog = document.querySelector(".graphdialog");
        if (!dialog) fail("a click on a slider's number does not open the text box");
        dialog?.close();
    } else {
        fail("KSampler shift row was not drawn");
    }

    // An Anima Latent saved before it had a seed keeps its values, and its seed starts at 0 / fixed
    const latent = LiteGraph.createNode("HaDeSAnimaLatentPipelineGuard");
    app.graph.add(latent);
    const old = latent.serialize();
    delete old.widgets_values_named;  // saved by newer frontends only, and preferred over the positional values
    const values = ["Custom (Auto-Snap to 32px Grid)", 1152, 1536, 2, true];
    latent.configure({ ...old, widgets_values: values, outputs: old.outputs.slice(0, 4) });
    const names = ["resolution_preset", "custom_width", "custom_height", "batch_size", "prevent_29b_white_bg_bias", "seed", "control_after_generate"];
    const loaded = names.map((n) => latent.widgets.find((w) => w.name === n)?.value);
    if (JSON.stringify(loaded) !== JSON.stringify([...values, 0, "fixed"])) fail(`Anima Latent from an older workflow loads as ${JSON.stringify(loaded)}`);
    if (latent.outputs.at(-1)?.name !== "seed") fail("Anima Latent from an older workflow has no seed output");

    // Prompt Board: linked, the Prompt Studio hides its own texts and shrinks; a folded box survives save and load
    const studio = LiteGraph.createNode("HaDeSAnimaPromptStudio");
    const board = LiteGraph.createNode("HaDeSAnimaPromptBoard");
    app.graph.add(studio);
    app.graph.add(board);
    const texts = ["positive_prompt", "negative_prompt"].map((n) => studio.widgets.find((w) => w.name === n));
    const openHeight = studio.size[1];
    const slot = studio.inputs.findIndex((i) => i.name === "board");
    board.connect(0, studio, slot);
    if (texts.some((w) => !w.hidden)) fail("Prompt Studio shows its text boxes with a Prompt Board linked");
    if (studio.size[1] >= openHeight - 150) fail(`Prompt Studio stays ${studio.size[1]} px high with a Prompt Board linked (${openHeight} without)`);
    studio.disconnectInput(slot);
    if (texts.some((w) => w.hidden)) fail("Prompt Studio does not bring its text boxes back without the Prompt Board");
    if (studio.size[1] !== openHeight) fail(`Prompt Studio is ${studio.size[1]} px high after unlinking the Prompt Board, was ${openHeight}`);

    // A board saved before the quality box keeps each text in its place
    const oldBoard = LiteGraph.createNode("HaDeSAnimaPromptBoard");
    app.graph.add(oldBoard);
    const boardText = (node, name) => node.widgets.find((w) => w.name === name).value;
    const savedBoard = oldBoard.serialize();
    delete savedBoard.widgets_values_named;
    const oldOutput = savedBoard.outputs.slice(0, 1);
    oldBoard.configure({ ...savedBoard, outputs: oldOutput, widgets_values: ["pos", "neg", "char", "art"] });
    if (["quality", "positive", "negative", "character", "artist"].map((name) => boardText(oldBoard, name)).join() !== ",pos,neg,char,art") fail("a Prompt Board from an older workflow loads its texts in the wrong boxes");
    if (oldBoard.outputs.map((o) => o.name).join() !== "board,quality,positive,negative,character,artist") fail(`an older Prompt Board loads with the outputs ${oldBoard.outputs.map((o) => o.name)}`);
    oldBoard.widgets.find((w) => w.name === "quality").value = "best quality";
    const newBoard = LiteGraph.createNode("HaDeSAnimaPromptBoard");
    app.graph.add(newBoard);
    newBoard.configure({ ...JSON.parse(JSON.stringify(oldBoard.serialize())), id: newBoard.id });
    if (["quality", "positive", "artist"].map((name) => boardText(newBoard, name)).join() !== "best quality,pos,art") fail("a Prompt Board with quality tags changes when saved and loaded");

    const negative = board.widgets.find((w) => w.name === "negative");
    negative.value = "blurry";
    board.widgets.find((w) => w.name === "hades_box_negative").mouse(new PointerEvent("pointerdown"), [60, 60], board);
    const copy = LiteGraph.createNode("HaDeSAnimaPromptBoard");
    app.graph.add(copy);
    copy.configure({ ...board.serialize(), id: copy.id });
    const loadedBox = copy.widgets.find((w) => w.name === "negative");
    if (!negative.hidden || !loadedBox.hidden || loadedBox.value !== "blurry") fail("a folded Prompt Board box does not load folded with its text");

    // Anima Loader: a model file that includes the text encoder and / or the VAE turns those rows off
    const loader = LiteGraph.createNode("HaDeSAnimaLoader");
    app.graph.add(loader);
    const spec = LiteGraph.registered_node_types.HaDeSAnimaLoader.nodeData.input.required.model_name[1];
    const saved = spec.included;
    spec.included = { "aio.safetensors": ["clip", "vae"], "no_vae.safetensors": ["clip"] };
    const modelWidget = loader.widgets.find((w) => w.name === "model_name");
    const drawnText = (name) => {
        const texts = [];
        const ctx = document.createElement("canvas").getContext("2d");
        ctx.fillText = (text) => texts.push(text);
        loader.widgets.find((w) => w.name === `hades_combo_${name}`).draw(ctx, loader, 420, 0);
        return texts.join("|");
    };
    for (const [file, off] of [["aio.safetensors", ["clip_name", "vae_name"]], ["no_vae.safetensors", ["clip_name"]], ["model.safetensors", []]]) {
        modelWidget.value = file;
        for (const name of ["model_name", "clip_name", "vae_name"]) {
            if (drawnText(name).includes("included in the model") !== off.includes(name)) fail(`Anima Loader with ${file}: row ${name} draws '${drawnText(name)}'`);
        }
    }
    spec.included = saved;

    // Anima Multi-LoRA: rows come from the saved list, and the node grows and shrinks with them
    const stack = LiteGraph.createNode("HaDeSAnimaMultiLora");
    app.graph.add(stack);
    const emptyHeight = stack.size[1];
    const listText = stack.widgets.find((w) => w.name === "loras");
    const loraRows = [{ name: "a.safetensors", on: true, strength: 1 }, { name: "b.safetensors", on: true, strength: 0.5 }];
    stack.configure({ ...stack.serialize(), widgets_values_named: undefined, widgets_values: [true, JSON.stringify(loraRows), true] });
    if (stack.size[1] < emptyHeight + 52) fail(`Multi-LoRA with 2 rows is ${stack.size[1]} px high, ${emptyHeight} when empty`);
    const listRow = stack.widgets.find((w) => w.name === "hades_lora_list");
    const press = (kind, i) => {
        listRow.draw(document.createElement("canvas").getContext("2d"), stack, 420, 0);
        const z = listRow._pillBounds.find((b) => b.kind === kind && b.i === i);
        listRow.mouse(new PointerEvent("pointerdown", { clientX: 200, clientY: 200 }), [z.x + z.w / 2, z.y + z.h / 2], stack);
    };
    press("toggle", 0);
    press("plus", 1);
    press("weights", 1);
    if (stack.size[1] !== emptyHeight + 102) fail(`Multi-LoRA with its block weights open is ${stack.size[1]} px high, ${emptyHeight} when empty`);
    if (mode === "vue") {
        await tick(500);
        const listCanvas = () => [...document.querySelectorAll(`[data-node-id="${stack.id}"] canvas`)].find((c) => c._hadesWidget?.name === "hades_lora_list");
        const before = listCanvas()?.offsetHeight;
        press("weights", 0);
        await tick(100);
        if (Math.abs(listCanvas()?.offsetHeight - before - 42) > 2) fail(`Multi-LoRA list canvas goes from ${before} to ${listCanvas()?.offsetHeight} px when 42 px are added`);
        press("weights", 0);
    }
    let saved2 = JSON.parse(listText.value);
    if (saved2[0].on !== false || saved2[1].strength !== 0.55) fail(`Multi-LoRA rows saved ${listText.value}`);
    press("remove", 0);
    saved2 = JSON.parse(listText.value);
    if (saved2.length !== 1 || saved2[0].name !== "b.safetensors") fail(`Multi-LoRA after removing a row: ${listText.value}`);

    // Anima Turbo LoRA: the KSampler shows the settings of the LoRA on its turbo input, dimmed, until it is off
    const turbo = LiteGraph.createNode("HaDeSAnimaTurbo");
    const turboSampler = LiteGraph.createNode("HaDeSAnimaKSampler");
    app.graph.add(turbo);
    app.graph.add(turboSampler);
    const loraOptions = LiteGraph.registered_node_types.HaDeSAnimaTurbo.nodeData.input.required.lora_name[1];
    const savedRecipes = loraOptions.recipes;
    loraOptions.recipes = { "t.safetensors": { steps: 8, cfg: 3.5, shift: 9, sampler: "euler", scheduler: "simple" } };
    turbo.widgets.find((w) => w.name === "lora_name").value = "t.safetensors";
    const samplerRow = (name) => {
        const texts = [];
        const ctx = document.createElement("canvas").getContext("2d");
        ctx.fillText = (text) => texts.push(text);
        turboSampler.widgets.find((w) => w.name === name).draw(ctx, turboSampler, 420, 0);
        return texts;
    };
    const expectSettings = (when, steps, cfg, shiftText, samplerName, isHeld) => {
        const shown = { hades_slider_steps: steps, hades_slider_cfg: cfg, hades_slider_flow_shift: shiftText, hades_combo_sampler_name: samplerName };
        for (const [row, text] of Object.entries(shown)) {
            if (!samplerRow(row).includes(text)) fail(`KSampler ${when}: ${row} draws ${samplerRow(row)}, expected ${text}`);
        }
        if (Boolean(turboSampler.widgets.find((w) => w.name === "steps").disabled) !== isHeld) fail(`KSampler ${when}: native steps widget disabled is not ${isHeld}`);
    };
    expectSettings("alone", "32", "4.50", "INHERIT", "er_sde", false);
    turbo.connect(0, turboSampler, "turbo");
    expectSettings("with a turbo", "8", "3.50", "9.00", "euler", true);
    // The bars end where the values do
    for (const [row, max] of [["steps", 50], ["cfg", 20], ["flow_shift", 10]]) {
        const slider = turbo.widgets.find((w) => w.name === `hades_slider_${row}`);
        const backing = turbo.widgets.find((w) => w.name === row);
        turbo.showAdvanced = true;
        slider.draw(document.createElement("canvas").getContext("2d"), turbo, 420, 0);
        const { rail, rowY } = slider._zones;
        slider.mouse({ type: "pointerdown" }, [rail.x + rail.w, rowY + 5], turbo);
        slider.mouse({ type: "pointerup" }, [rail.x + rail.w, rowY + 5], turbo);
        if (backing.value !== max) fail(`Turbo LoRA: the ${row} bar ends at ${backing.value}, not ${max}`);
        widgetsModule.setWidgetValue(backing, 0, turbo);
    }
    // At 0 the row shows the file's 8 steps: the buttons go on from there, down as well as up
    const turboSteps = turbo.widgets.find((w) => w.name === "steps");
    const stepsRow = turbo.widgets.find((w) => w.name === "hades_slider_steps");
    turbo.showAdvanced = true;
    stepsRow.draw(document.createElement("canvas").getContext("2d"), turbo, 420, 0);
    for (const [button, expected] of [["dec", 7], ["inc", 9]]) {
        const zone = stepsRow._zones[button];
        widgetsModule.setWidgetValue(turboSteps, 0, turbo);
        stepsRow.mouse({ type: "pointerdown" }, [zone.x + zone.w / 2, stepsRow._zones.rowY + 5], turbo);
        if (turboSteps.value !== expected) fail(`Turbo LoRA: ${button} from the file's 8 steps gives ${turboSteps.value}`);
    }
    widgetsModule.setWidgetValue(turbo.widgets.find((w) => w.name === "steps"), 6, turbo);
    expectSettings("with 6 steps set on the turbo", "6", "3.50", "9.00", "euler", true);
    widgetsModule.setWidgetValue(turbo.widgets.find((w) => w.name === "enabled"), false, turbo);
    expectSettings("with the turbo off", "32", "4.50", "INHERIT", "er_sde", false);

    // Dual / Triple-Pass: a turbo per pass; only the first one takes the file's shift, all take one set by hand
    const turboShift = turbo.widgets.find((w) => w.name === "flow_shift");
    const turboShiftRow = () => {
        const texts = [];
        const ctx = document.createElement("canvas").getContext("2d");
        ctx.fillText = (text) => texts.push(text);
        turbo.widgets.find((w) => w.name === "hades_slider_flow_shift").draw(ctx, turbo, 420, 0);
        return texts;
    };
    turbo.disconnectOutput(0);
    widgetsModule.setWidgetValue(turbo.widgets.find((w) => w.name === "enabled"), true, turbo);
    for (const [type, suffix, count] of [["HaDeSAnimaDualPassKSampler", "pass", 2], ["HaDeSAnimaTriplePassKSampler", "stage", 3]]) {
        const passSampler = LiteGraph.createNode(type);
        app.graph.add(passSampler);
        const drawnRow = (name) => {
            const texts = [];
            const ctx = document.createElement("canvas").getContext("2d");
            ctx.fillText = (text) => texts.push(text);
            passSampler.widgets.find((w) => w.name === name).draw(ctx, passSampler, 460, 0);
            return texts;
        };
        const native = (name) => passSampler.widgets.find((w) => w.name === name);
        for (let pass = 1; pass <= count; pass++) {
            const steps = `steps_${suffix}${pass}`;
            const shift = `shift_${suffix}${pass}`;
            turbo.connect(0, passSampler, `turbo_pass${pass}`);
            if (!drawnRow(`hades_slider_${steps}`).includes("6") || !native(steps).disabled) fail(`${type}: turbo_pass${pass} does not set the steps, draws ${drawnRow(`hades_slider_${steps}`)}`);
            if (drawnRow(`hades_slider_${shift}`).includes("9.00") !== (pass === 1) || Boolean(native(shift).disabled) !== (pass === 1)) fail(`${type}: wrong shift in pass ${pass}`);
            if (!turboShiftRow().includes(pass === 1 ? "9 FILE" : "KSAMPLER")) fail(`Turbo LoRA in ${type} pass ${pass}: shift draws ${turboShiftRow()}`);
            widgetsModule.setWidgetValue(turboShift, 5, turbo);
            if (!drawnRow(`hades_slider_${shift}`).includes("5.00") || !native(shift).disabled) fail(`${type}: a shift set on the turbo does not rule pass ${pass}`);
            widgetsModule.setWidgetValue(turboShift, 0, turbo);
            for (let other = 1; other <= count; other++) {
                if (other !== pass && native(`steps_${suffix}${other}`).disabled) fail(`${type}: turbo_pass${pass} holds pass ${other} too`);
            }
            passSampler.disconnectInput(passSampler.inputs.findIndex((i) => i.name === `turbo_pass${pass}`));
            if (native(steps).disabled) fail(`${type}: pass ${pass} stays held without its turbo`);
        }
        app.graph.remove(passSampler);
    }
    // The vanilla view of every sampler: the inputs a turbo replaces are greyed out there too, and come back
    for (const [type, name, input] of [["HaDeSAnimaKSampler", "steps", "turbo"], ["HaDeSAnimaDualPassKSampler", "steps_pass2", "turbo_pass2"], ["HaDeSAnimaTriplePassKSampler", "steps_stage3", "turbo_pass3"]]) {
        const vanilla = LiteGraph.createNode(type);
        app.graph.add(vanilla);
        widgetsModule.setNodeClassicUI(vanilla, true, true);
        const steps = vanilla.widgets.find((w) => w.name === name);
        turbo.connect(0, vanilla, input);
        if (steps.hidden || !steps.disabled) fail(`${type}: the vanilla view does not grey out ${name} with a turbo`);
        vanilla.disconnectInput(vanilla.inputs.findIndex((i) => i.name === input));
        if (steps.hidden || steps.disabled) fail(`${type}: the vanilla view keeps ${name} greyed out without the turbo`);
        const copy = LiteGraph.createNode(type);
        app.graph.add(copy);
        copy.configure({ ...vanilla.serialize(), id: copy.id });
        if (copy.widgets.find((w) => w.name === name).value !== steps.value) fail(`${type}: ${name} changes when the vanilla view is saved and loaded`);
        app.graph.remove(copy);
        app.graph.remove(vanilla);
    }
    loraOptions.recipes = savedRecipes;

    // Prompt Preview: Changes colours the words, Final and the vanilla view show the text alone, the choice is saved
    const preview = LiteGraph.createNode("HaDeSAnimaPromptPreview");
    app.graph.add(preview);
    const previewBox = preview.widgets.find((w) => w.name === "hades_prompt_preview").element;
    const spans = () => previewBox.querySelectorAll("span").length;
    preview.onExecuted({ text: ["a red cat, sitting"], original: ["a blue cat"], parts: [[["same", "a "], ["removed", "blue "], ["added", "red "], ["same", "cat, "], ["added", "sitting"]]], words: [2, 1], pieces: [6, 450] });
    if (spans() !== 3 || !previewBox.textContent.includes("blue")) fail("Prompt Preview: Changes does not mark the words");
    widgetsModule.setNodeClassicUI(preview, true, false, true);
    if (spans() || !previewBox.textContent.includes("a red cat, sitting") || !previewBox.textContent.includes("6 of 512")) fail("Prompt Preview: the vanilla view does not show the plain text and its summary");
    if (preview.widgets.find((w) => w.element === previewBox).hidden) fail("Prompt Preview: the text is hidden in the vanilla view");
    widgetsModule.setNodeClassicUI(preview, false, false, true);
    preview.properties.hades_preview = "final";
    const previewCopy = LiteGraph.createNode("HaDeSAnimaPromptPreview");
    app.graph.add(previewCopy);
    previewCopy.configure({ ...preview.serialize(), id: previewCopy.id });
    previewCopy.onExecuted({ text: ["<b>x</b>"], original: ["y"], parts: [[["removed", "y "], ["added", "<b>x</b>"]]], words: [1, 1], pieces: [600, 450] });
    const copyBox = previewCopy.widgets.find((w) => w.name === "hades_prompt_preview").element;
    if (copyBox.textContent !== "<b>x</b>") fail(`Prompt Preview: Final shows '${copyBox.textContent}'`);

    // Image Compare: a stop at each change, a blind vote that hides the names until it is cast, and a viewer that stays in the vanilla view
    const compare = LiteGraph.createNode("HaDeSAnimaImageCompare");
    app.graph.add(compare);
    const viewer = compare.widgets.find((w) => w.name === "hades_image_compare");
    compare.widgets.find((w) => w.name === "names").value = "before, after";
    const dot = (color) => {
        const c = Object.assign(document.createElement("canvas"), { width: 64, height: 96 });
        c.getContext("2d").fillStyle = color;
        c.getContext("2d").fillRect(0, 0, 64, 96);
        return c.toDataURL();
    };
    const realImage = window.Image;
    window.Image = function () {
        const img = new realImage();
        const { set } = Object.getOwnPropertyDescriptor(HTMLImageElement.prototype, "src");
        Object.defineProperty(img, "src", { set: () => set.call(img, dot("#888")) });
        return img;
    };
    compare.onExecuted({ letters: ["A", "B"], pictures: [{ images: [{ filename: "a.png", type: "temp" }, { filename: "b.png", type: "temp" }], changes: { "01": [[0.1, 0.1, 0.2, 0.2], [0.8, 0.8, 0.9, 0.9]], all: [[0.1, 0.1, 0.2, 0.2], [0.8, 0.8, 0.9, 0.9]] } }] });
    window.Image = realImage;
    await tick(100);
    const drawnCompare = () => {
        const words = [];
        const ctx = document.createElement("canvas").getContext("2d");
        ctx.fillText = (text) => words.push(text);
        ctx.drawImage = () => {};
        viewer.draw(ctx, compare, 440, 0);
        return words;
    };
    const pressCompare = (text) => {
        drawnCompare();
        const order = { SLIDER: 0, "SIDE BY SIDE": 1, BLIND: 2, "◀": 3, "▶": 4 };
        const zone = text in order ? viewer.zones()[order[text]] : viewer.zones().filter((z) => !z.view)[5 + Number(text)];
        viewer.mouse(new PointerEvent("pointerdown"), [zone.x + zone.w / 2, zone.y + zone.h / 2], compare);
    };
    if (!drawnCompare().includes("2 CHANGES") || !drawnCompare().includes("after")) fail(`Image Compare draws ${drawnCompare()}`);
    pressCompare("▶");
    if (!drawnCompare().includes("CHANGE 1 OF 2") || !(viewer.state.view?.side < 0.3)) fail("Image Compare: the arrow does not go to the first change");
    pressCompare("SIDE BY SIDE");
    drawnCompare();
    if (viewer.zones().filter((z) => z.view).length !== 2) fail("Image Compare: side by side does not show both images");
    pressCompare("BLIND");
    if (drawnCompare().includes("before") || drawnCompare().includes("after")) fail("Image Compare: Blind shows the names before the vote");
    pressCompare("0");
    const chosen = ["before", "after"][viewer.state.rounds[0].order[0]];
    if (!drawnCompare().includes(`YOU CHOSE: ${chosen}`) || Object.values(compare.properties.hades_votes).join() !== "1") fail(`Image Compare: the vote draws ${drawnCompare()}`);
    widgetsModule.setNodeClassicUI(compare, true, false, true);
    if (viewer.hidden || !drawnCompare().includes("SLIDER")) fail("Image Compare: the viewer is missing in the vanilla view");
    widgetsModule.setNodeClassicUI(compare, false, false, true);

    // The image follows the size of the node, both ways, and a new run leaves that size alone
    app.canvas.centerOnNode(compare);
    const widths = [];
    for (const size of [[500, 700], [900, 1200], [500, 700]]) {
        compare.setSize(size);
        await tick(300);
        app.canvas.draw(true, true);
        widths.push(Math.round(viewer.zones().filter((z) => z.view)[0].w));
    }
    if (!(widths[1] > widths[0] * 1.5) || widths[2] !== widths[0]) fail(`Image Compare: resizing the node gives images ${widths} wide`);
    compare.onExecuted({ letters: viewer.state.letters, pictures: viewer.state.pictures });
    await tick(100);
    if (compare.size[0] !== 500 || compare.size[1] !== 700) fail(`Image Compare: a new run resizes the node to ${[...compare.size]}`);

    // 9B Interpreter: the thinking row says when it has no effect, a folded request keeps its text, the native inputs keep their order
    const interpreter = LiteGraph.createNode("HaDeSAnimaPromptInterpreter");
    app.graph.add(interpreter);
    const own = (name) => interpreter.widgets.find((w) => w.name === name);
    interpreter.showAdvanced = true;
    const thinkingRow = () => {
        const texts = [];
        const ctx = document.createElement("canvas").getContext("2d");
        ctx.fillText = (text) => texts.push(text);
        own("hades_slider_thinking").draw(ctx, interpreter, 440, 0);
        return texts.join("|");
    };
    for (const [modeName, words, used] of [["caption", 10, true], ["caption", 80, false], ["detailed", 10, false], ["detailed", 80, true]]) {
        own("mode").value = modeName;
        own("prompt").value = "word ".repeat(words);
        if (thinkingRow().includes("NOT USED") === used) fail(`9B Interpreter, ${modeName} with ${words} words: the thinking row draws '${thinkingRow()}'`);
    }
    interpreter.showAdvanced = false;
    own("hades_box_prompt").mouse(new PointerEvent("pointerdown"), [60, 60], interpreter);
    if (!own("prompt").hidden) fail("9B Interpreter: the request box does not fold");
    const interpreterCopy = LiteGraph.createNode("HaDeSAnimaPromptInterpreter");
    app.graph.add(interpreterCopy);
    interpreterCopy.configure({ ...interpreter.serialize(), id: interpreterCopy.id });
    for (const name of ["prompt", "mode", "fixed_words", "seed", "thinking", "adapter", "adapter_amount", "negative_from_anima"]) {
        if (interpreterCopy.widgets.find((w) => w.name === name).value !== own(name).value) fail(`9B Interpreter: ${name} changes when saved and loaded`);
    }

    // Diffusion Model Loader: the shift row shows only in a workflow saved with a value of its own
    const oldLoader = LiteGraph.createNode("HaDeSAnimaModelLoader");
    app.graph.add(oldLoader);
    const shiftRow = oldLoader.widgets.find((w) => w.name === "hades_slider_flow_shift");
    const loaderData = oldLoader.serialize();
    delete loaderData.widgets_values_named;
    const shiftIndex = loaderData.widgets_values.indexOf(3);
    for (const [value, hidden] of [[3, true], [5, false]]) {
        loaderData.widgets_values[shiftIndex] = value;
        oldLoader.configure(loaderData);
        const kept = oldLoader.widgets.find((w) => w.name === "flow_shift").value;
        if (kept !== value || shiftRow.hidden !== hidden) fail(`Model Loader saved with shift ${value}: keeps ${kept}, row hidden ${shiftRow.hidden}`);
    }

    // Anima Model Saver: a connected text encoder or VAE makes the file an all-in-one, whose layout is fixed
    const saver = LiteGraph.createNode("HaDeSAnimaModelSaver");
    app.graph.add(saver);
    const formatRow = () => {
        const texts = [];
        const ctx = document.createElement("canvas").getContext("2d");
        ctx.fillText = (text) => texts.push(text);
        saver.widgets.find((w) => w.name === "hades_combo_save_format").draw(ctx, saver, 420, 0);
        return texts.join("|");
    };
    if (formatRow().includes("all-in-one")) fail("Model Saver: the format row is off with nothing connected");
    const saverData = saver.serialize();  // a workflow saved before the rounding row
    saverData.widgets_values = saverData.widgets_values.slice(0, 7);
    saver.configure(saverData);
    const rounding = saver.widgets.find((w) => w.name === "rounding").value;
    if (rounding !== "nearest") fail(`Model Saver from an older workflow rounds with '${rounding}'`);
    loader.connect(1, saver, "clip");
    if (!formatRow().includes("all-in-one")) fail(`Model Saver: with a text encoder the format row draws '${formatRow()}'`);

    // Advanced rows: folded until asked for
    const advanced = studio.widgets.filter((w) => w.options?.advanced && !w._isHadesBacking);
    if (advanced.length !== 4) fail(`Prompt Studio has ${advanced.length} advanced rows, not 4`);
    if (advanced.some((w) => w.computeSize(400)[1] > 0)) fail("Prompt Studio's advanced rows are open by default");
    studio.showAdvanced = true;
    if (advanced.some((w) => w.computeSize(400)[1] <= 0)) fail("Prompt Studio's advanced rows do not open");

    // A row whose input is linked is still drawn: the frontend skips custom widgets it marks as suppressed by the connection
    const seedRow = sampler.widgets.find((w) => w.name === "hades_text_seed");
    let drawn = 0;
    const drawSeedRow = seedRow.draw;
    seedRow.draw = function () {
        drawn++;
        return drawSeedRow.apply(this, arguments);
    };
    latent.connect(4, sampler, sampler.inputs.indexOf(sampler.getSlotFromWidget(seedRow)));
    drawn = 0;
    if (mode === "vue") seedRow.triggerDraw?.();
    else app.canvas.draw(true, true);
    if (!drawn || seedRow.connectionSuppressed) fail("a row with a linked input is not drawn");

    // ComfyUI's side panel paints the same rows narrower on its own canvas: the node keeps its width and its own click areas
    const cfgRow = sampler.widgets.find((w) => w.name === "hades_slider_cfg");
    const cfg = sampler.widgets.find((w) => w.name === "cfg");
    const canvases = [440, 240].map((width) => {
        const el = Object.assign(document.createElement("canvas"), { width, height: 40 });
        cfgRow.draw(el.getContext("2d"), sampler, width, 0, 32);
        cfgRow.width = width;
        return el;
    });
    if (cfgRow.width) fail(`the side panel leaves its width (${cfgRow.width}) on the node's rows`);
    for (const el of canvases) {
        const before = cfg.value;
        cfgRow.mouse({ type: "pointerdown", target: el }, [el.width - 22, 14], sampler);
        cfgRow.mouse({ type: "pointerup", target: el }, [el.width - 22, 14], sampler);
        if (cfg.value <= before) fail(`a click on + does nothing on a ${el.width} px row while another canvas shows it too`);
        const clicked = cfg.value;
        cfgRow.mouse({ type: "pointerdown", button: 2, target: el }, [el.width - 22, 14], sampler);
        if (cfg.value !== clicked) fail("a right click changes a row's value");
    }

    // A 9B Interpreter saved before image_use keeps its prompt, and so does a new one
    const savedWriter = LiteGraph.createNode("HaDeSAnimaPromptInterpreter").serialize();
    delete savedWriter.widgets_values_named;
    for (const [use, values] of [["change it", []], ["use its style", ["use its style"]]]) {
        const writer = LiteGraph.createNode("HaDeSAnimaPromptInterpreter");
        app.graph.add(writer);
        writer.configure({ ...savedWriter, id: writer.id, widgets_values: [...savedWriter.widgets_values.slice(0, 9), ...values, "my prompt"] });
        const got = ["image_use", "prompt", "negative_from_anima"].map((name) => writer.widgets.find((w) => w.name === name).value);
        if (got.join() !== `${use},my prompt,true`) fail(`9B Interpreter loads saved values as '${got}'`);
    }

    const imageSaver = LiteGraph.createNode("HaDeSAnimaImageSaver");
    app.graph.add(imageSaver);
    const saverBanner = () => {
        const texts = [];
        const ctx = document.createElement("canvas").getContext("2d");
        ctx.fillText = (text) => texts.push(text);
        imageSaver.widgets.find((w) => w.name.startsWith("hades_banner")).draw(ctx, imageSaver, 390, 0);
        return texts.join("|");
    };
    for (const [output, text] of [[undefined, "PROMPT + SETTINGS"], [{ steps: 8, cfg: 3.5, sampler: "euler", seed: 1, loras: 2 }, "8 STEPS  |  CFG 3.5  |  euler  |  2 LORAS"], [null, "NO ANIMA KSAMPLER"]]) {
        if (output !== undefined) imageSaver.onExecuted({ generation: [output] });
        if (!saverBanner().includes(text)) fail(`Image Saver banner draws '${saverBanner()}', expected '${text}'`);
    }

    app.graph.clear();
    return failures;
}
