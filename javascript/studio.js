// Browser side of the Studio layout. The lists stay normal radio and checkbox groups, this only adds the pictures.

function studio_samples_path(file) {
    return document.querySelector("meta[name='samples-path']").getAttribute("content").replace("fooocus_v2.jpg", file);
}

function add_card_image(label, name, file) {
    // sorting and searching reuse the same elements for other entries, so compare the name every time
    if (label.dataset.cardName === name) return;
    label.dataset.cardName = name;

    let image = label.querySelector("img.card_image");
    if (!image) {
        image = document.createElement("img");
        image.className = "card_image";
        image.alt = "";
        image.loading = "lazy";
        image.addEventListener("error", () => { image.style.visibility = "hidden"; });
        label.prepend(image);
    }
    image.style.visibility = "";
    image.src = studio_samples_path(file);
}

function label_name(label) {
    const span = label.querySelector("span");
    return span ? span.getAttribute("data-original-text") || span.textContent.trim() : "";
}

function update_studio_cards() {
    document.querySelectorAll(".style_selections label").forEach((label) => {
        const name = label_name(label);
        if (name) add_card_image(label, name, name.toLowerCase().replaceAll(" ", "_") + ".jpg");
    });

    const samples = JSON.parse(document.getElementById("studio_header")?.dataset.lookSamples || "{}");
    document.querySelectorAll("#look label").forEach((label) => {
        const name = label_name(label);
        if (samples[name]) add_card_image(label, name, samples[name]);
    });

    // a small outline with the real proportions in front of "Wide 16:9"
    document.querySelectorAll("#size_preset label").forEach((label) => {
        const ratio = label_name(label).match(/(\d+):(\d+)/);
        if (!ratio || label.querySelector(".shape")) return;
        const [width, height] = [Number(ratio[1]), Number(ratio[2])];
        const shape = document.createElement("i");
        shape.className = "shape";
        shape.style.width = `${Math.round(24 * width / Math.max(width, height))}px`;
        shape.style.height = `${Math.round(24 * height / Math.max(width, height))}px`;
        const box = document.createElement("i");
        box.className = "shape_box";
        box.append(shape);
        label.prepend(box);
    });

    const notes = JSON.parse(document.getElementById("studio_header")?.dataset.modelNotes || "{}");
    document.querySelectorAll("#model_cards label, #engine label").forEach((label) => {
        const text = notes[label_name(label)] || "Your model";
        let note = label.querySelector("small");
        if (note?.textContent === text) return;
        if (!note) label.append(note = document.createElement("small"));
        note.textContent = text;
    });
}

onAfterUiUpdate(update_studio_cards);

// The place to paint on gets the shape of its picture. A canvas wider than its column would be cut off, and the zoom
// script would move it at the first touch, which costs the first stroke.
document.addEventListener("load", (event) => {
    const box = event.target.tagName === "IMG" && event.target.closest("#inpaint_canvas");
    if (box) box.style.setProperty("--shape", event.target.naturalWidth / event.target.naturalHeight);
}, true);

// ---- the three columns: on smaller screens one part at a time ----
function studio_show(view) {
    if (view === "picture" && window.innerWidth >= 760) return;  // the picture is always there
    document.body.dataset.view = view;
    document.querySelectorAll("#view_switch button").forEach((button) => button.setAttribute("aria-pressed", button.dataset.view === view));
    window.dispatchEvent(new Event("resize"));  // places to paint on measure themselves again
}

// A page that opens with the pictures of an earlier run stays on the words.
let studio_used = false;
for (const type of ["pointerdown", "keydown"]) document.addEventListener(type, () => { studio_used = true; }, {capture: true, once: true});

function studio_run_started() {
    if (studio_used) studio_show("picture");
}

function studio_tools(tab) {
    [...document.querySelectorAll("#tool_tabs > .tab-nav button")].find((button) => button.textContent.trim() === tab)?.click();
    studio_show("tools");
}

function studio_all_looks(button) {
    const all = button.getAttribute("aria-expanded") !== "true";  // the button keeps it, Gradio rewrites the classes of the looks
    button.setAttribute("aria-expanded", all);
    button.textContent = all ? "Fewer looks" : `All ${document.querySelectorAll("#look label").length} looks`;
}

// What opens must be seen, or the button seems to do nothing. The last one named wins when not all of it fits.
function studio_into_view(...parts) {
    for (const part of parts) if (part?.offsetParent) part.scrollIntoView({block: "nearest"});
}

function studio_more(button) {
    button.setAttribute("aria-expanded", button.getAttribute("aria-expanded") !== "true");
    studio_into_view(document.getElementById("result_section"), button);
}

// ---- the tools on the right: one group is open at a time ----
let studio_keep_group = false;

function studio_open_group(key) {
    const groups = document.getElementById("tool_groups");
    groups.dataset.open = key;
    groups.querySelectorAll(".group").forEach((button) => button.setAttribute("aria-expanded", button.dataset.group === key));
}

// The server also chooses tools, for example after "Use my sketch". Then the group that has it opens.
function studio_group_of(action) {
    if (studio_keep_group) return void (studio_keep_group = false);
    const groups = JSON.parse(document.getElementById("studio_header").dataset.groups);
    studio_open_group(Object.keys(groups).find((key) => groups[key].includes(action)));
}

function studio_group_clicked(key) {
    const open = document.getElementById("tool_groups").dataset.open === key ? "" : key;
    const actions = JSON.parse(document.getElementById("studio_header").dataset.groups)[open] || [];
    const chosen = label_name(document.querySelector("#image_action label.selected"));
    studio_open_group(open);
    if (open) studio_into_view(...["tool_form", "new_tools", "cut_tools", `group_${open}`].map((id) => document.getElementById(id)));
    if (actions.includes(chosen)) return;
    if (!actions.length && !STUDIO_PAINTS.includes(chosen)) return;
    studio_keep_group = true;  // a closed group and "Cut out" have no action of their own, but the place to paint on has to close
    const next = actions[0] || "Change it with words";
    [...document.querySelectorAll("#image_action label")].find((label) => label_name(label) === next).querySelector("input").click();
}

onUiLoaded(() => studio_open_group("change"));

// ---- saved words, ideas, examples and more stay closed until they are asked for ----
function studio_fold(folded) {
    document.getElementById("word_tabs").classList.toggle("folded", folded);
}

document.addEventListener("click", (event) => {
    const button = event.target.closest?.("#word_tabs > .tab-nav button");
    if (!button) return;
    const open = button.classList.contains("selected") && !button.closest(".folded");
    studio_fold(open);
}, true);

// ---- a problem stays next to the pressed button until the next click ----
let studio_pressed = null;

document.addEventListener("click", (event) => {
    const button = event.target.closest?.("button");
    if (!button || button.closest(".toast-wrap")) return;
    document.getElementById("studio_problem")?.remove();
    studio_pressed = button;
}, true);

onUiUpdate(() => {
    for (const toast of document.querySelectorAll(".toast-body.error:not([data-seen])")) {
        toast.dataset.seen = "yes";
        const text = toast.querySelector(".toast-text")?.textContent.trim();
        if (!text || !studio_pressed?.offsetParent) continue;
        document.getElementById("studio_problem")?.remove();
        const problem = document.createElement("p");
        problem.id = "studio_problem";
        problem.textContent = text;
        const bar = studio_pressed.closest(".bar, #generate_bar");
        if (bar) bar.prepend(problem);
        else if (studio_pressed.id === "tool_go") studio_pressed.before(problem);  // the button stays at the bottom of the screen
        else (studio_pressed.closest("#change_bar, .tools") || studio_pressed).after(problem);
        studio_pressed.scrollIntoView({block: "nearest"});
    }
});

// ---- big photos are made smaller before they travel ----
// A phone photo has 12 megapixels. The models work with 1 to 4, and on a home connection it takes a minute each time.
const STUDIO_LONGEST = 2048, STUDIO_PAINTS = ["Edit part of it", "Erase something"];

async function studio_smaller(file) {
    if (!/^image\/(jpeg|png|webp)$/.test(file.type)) return file;
    try {
        const image = await createImageBitmap(file);
        const scale = Math.min(1, STUDIO_LONGEST / Math.max(image.width, image.height));
        if (scale === 1 && file.size < 2000000) return file;
        const canvas = document.createElement("canvas");
        canvas.width = Math.round(image.width * scale);
        canvas.height = Math.round(image.height * scale);
        const context = canvas.getContext("2d");
        context.imageSmoothingQuality = "high";
        context.drawImage(image, 0, 0, canvas.width, canvas.height);
        const type = file.type === "image/jpeg" ? file.type : "image/webp";  // keeps what is see-through
        const smaller = await new Promise((resolve) => canvas.toBlob(resolve, type, 0.93));
        return smaller && (scale < 1 || smaller.size < file.size) ? new File([smaller], file.name, {type: smaller.type}) : file;
    } catch (error) {
        return file;  // the server says what is wrong with it
    }
}

function studio_catch_photo(event) {
    const field = event.target.closest?.('[data-testid="image"], #batch_files, #add_files');
    const files = event.type === "drop" ? event.dataTransfer?.files : event.target.files;
    if (event.studio_done || !field || field.closest("#editor_image, #layer_image") || !files?.length) return;  // the photo editor works on the original
    event.stopImmediatePropagation();
    event.preventDefault();
    const target = event.target;
    Promise.all([...files].map(studio_smaller)).then((smaller) => {
        const data = new DataTransfer();
        smaller.forEach((file) => data.items.add(file));
        if (event.type === "change") target.files = data.files;
        const again = event.type === "drop" ? new DragEvent("drop", {bubbles: true, cancelable: true, dataTransfer: data}) : new Event("change", {bubbles: true});
        again.studio_done = true;
        target.dispatchEvent(again);
    });
}

for (const type of ["change", "drop"]) document.addEventListener(type, studio_catch_photo, true);

// Leaves out the pictures the pressed button does not use, see light() in webui.py.
function studio_light(values, at) {
    const old = at.old.some((i) => values[i]), paints = STUDIO_PAINTS.includes(values[at.action]);
    for (const i of at.pictures) {
        if (!old && !(paints && i === at.paint)) values[i] = null;
    }
    if (values[at.on] === "The chosen picture") values[at.own] = null;
    return values;
}

// Puts words into the field, or adds them to what is there.
function studio_words(text, add = false) {
    const box = studio_box("positive_prompt"), before = add ? box.value.trim() : "";
    box.value = before ? `${before}${/[.!?,;:]$/.test(before) ? "" : ","} ${text}` : text;
    updateInput(box);
    studio_show("words");
    box.focus();
}

// Start page: choose a look and, for the ideas, a prompt.
function studio_pick(look, prompt) {
    studio_show("words");
    const label = [...document.querySelectorAll("#look label")].find((x) => label_name(x) === look);
    label?.querySelector("input").click();
    label?.scrollIntoView({block: "nearest", inline: "center"});

    const textarea = document.querySelector("#positive_prompt textarea");
    if (prompt) {
        textarea.value = prompt;
        updateInput(textarea);
    }
    textarea.focus();
}

function studio_theme(theme) {
    const dark = theme ? theme === "dark" : !document.body.classList.contains("dark");
    document.body.classList.toggle("dark", dark);
    localStorage.setItem("studio_theme", dark ? "dark" : "light");
}

onUiLoaded(function() {
    const chosen = localStorage.getItem("studio_theme");
    if (chosen && !new URLSearchParams(window.location.search).has("__theme")) studio_theme(chosen);

    document.getElementById("studio_note").setAttribute("aria-live", "polite");

    // One listener for every control of the photo editor. Waits until a slider rests before asking for a new preview.
    let timer = null;
    const refresh = (event) => {
        if (event.target.type === "file" || event.target.closest(".no_refresh")) return;
        clearTimeout(timer);
        timer = setTimeout(() => document.getElementById("editor_refresh").click(), 250);
    };
    // turned or with another shape, the dragged box no longer fits
    for (const kind of ["input", "change"]) {
        document.getElementById("editor_shape").addEventListener(kind, () => studio_write("editor_crop", ""));
    }
    for (const id of ["editor_panel", "editor_original"]) {
        document.getElementById(id).addEventListener("input", refresh);
        document.getElementById(id).addEventListener("change", refresh);
    }
});

// Gradio ignores painting on an image that was loaded while the canvas was hidden. Wait until the paint area is
// visible and the panel has finished widening.
async function wait_for_paint_area(action, on, path, image) {
    if (!STUDIO_PAINTS.includes(action)) return [action, on, path, null];  // the picture need not travel
    if (on === "The chosen picture" ? path : image) {
        studio_show("picture");
        const pause = () => new Promise((resolve) => setTimeout(resolve, 150));
        for (let attempts = 0; attempts < 20 && !document.querySelector("#inpaint_canvas")?.offsetParent; attempts++) {
            await pause();
        }
        document.getElementById("paint_area").scrollIntoView({block: "center"});
        await pause();
    }
    return [action, on, path, image];
}

// ---- buttons inside HTML parts: they write to a hidden text box, and Gradio sends its value to the server ----
let studio_sent = 0;

function studio_box(id) {
    return document.querySelector(`#${id} textarea, #${id} input`);
}

function studio_write(id, value) {
    const box = studio_box(id);
    if (box.value === value) return;
    box.value = value;
    updateInput(box);
}

function studio_send(id, value) {
    studio_write(id, `${value}:${++studio_sent}`);  // the number makes the same button work twice
}

function studio_mention(name) {
    const box = document.querySelector("#positive_prompt textarea");
    const before = box.value.slice(0, box.selectionStart), after = box.value.slice(box.selectionEnd);
    const text = (/\S$/.test(before) ? " " : "") + "@" + name + (/^[\s,.!?]/.test(after) ? "" : " ");
    box.setRangeText(text, box.selectionStart, box.selectionEnd, "end");
    updateInput(box);
    box.focus();
}

function studio_note(text) {
    const note = document.createElement("p");
    note.className = "note";
    note.textContent = text;
    document.getElementById("studio_note").append(note);
    setTimeout(() => note.remove(), 3500);
}

// ---- speaking a prompt ----
let studio_listening = null;

function studio_speak() {
    const Recognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    const code = JSON.parse(document.getElementById("studio_header").dataset.speech)[document.querySelector("#language input").value];
    if (studio_listening) return studio_listening.stop();
    if (!Recognition) return studio_note("This browser cannot listen. Chrome and Edge can.");
    if (!code) return studio_note("Choose your language first.");

    const button = document.getElementById("speak"), before = studio_box("foreign").value.trim();
    studio_listening = new Recognition();
    studio_listening.lang = code;
    studio_listening.continuous = studio_listening.interimResults = true;
    studio_listening.onresult = (event) => {
        const words = [...event.results].map((result) => result[0].transcript.trim()).join(" ");
        studio_write("foreign", `${before} ${words}`.trim());
    };
    studio_listening.onerror = (event) => studio_note(event.error === "not-allowed" ? "Allow the microphone for this page first."
        : event.error === "no-speech" ? "Nothing was heard." : "The speech service of your browser did not answer.");
    studio_listening.onend = () => {
        studio_listening = null;
        button.textContent = "Speak";
        button.classList.remove("listening");
    };
    studio_listening.start();
    button.textContent = "Stop listening";
    button.classList.add("listening");
}

// ---- the Generate button rests until its work was taken ----
// Gradio drops a click while the one before is still on its way, so that work would be lost without a word.
let studio_resting = null;

document.addEventListener("click", (event) => {
    const button = event.target.closest?.("#generate_button");
    if (!button) return;
    const focused = document.activeElement === button;
    button.disabled = true;
    clearTimeout(studio_resting?.timer);
    studio_resting = {focused, timer: setTimeout(studio_taken, 30000)};
});

function studio_taken() {
    const button = document.getElementById("generate_button");
    button.disabled = false;
    if (studio_resting?.focused && document.activeElement === document.body) button.focus();
    clearTimeout(studio_resting?.timer);
    studio_resting = null;
}

function studio_generate() {
    const button = document.getElementById("generate_button");
    if (button.disabled) setTimeout(studio_generate, 100);
    else button.click();
}

// ---- a run ends, or the connection was lost ----
function studio_ask_change(tries = 40) {
    studio_tools("Tools");
    const box = studio_box("change_text");
    if (!box?.offsetParent && tries > 0) return void setTimeout(() => studio_ask_change(tries - 1), 200);  // the server shows the box first
    box?.scrollIntoView({block: "center"});
    box?.focus({preventScroll: true});
}

let studio_was_running = false;

onUiUpdate(() => {  // not onAfterUiUpdate: that waits for a quiet moment, and a fast run has none
    const stop = document.getElementById("stop_button");
    if (stop && !stop.classList.contains("hidden")) studio_was_running = true;
});

// After a run the first picture is the chosen one, also when another one was open before.
function studio_first_picture() {
    const first = document.querySelector("#final_gallery .thumbnails button, #final_gallery .grid-container button");
    if (first && !first.matches(".thumbnails .selected")) first.click();
}

function studio_finished() {
    refresh_grid_delayed();
    studio_first_picture();
    if (document.body.classList.contains("connection_lost")) return;  // the run goes on without this page
    if (!studio_was_running) return;  // the page was opened after the run had ended
    studio_was_running = false;
    playNotification();
    if (!document.hidden) return;

    const title = document.title;
    document.title = `Ready - ${title}`;
    document.addEventListener("visibilitychange", () => { document.title = title; }, {once: true});
    if (localStorage.getItem("studio_alerts") === "on" && window.Notification?.permission === "granted") {
        try {
            const alert = new Notification("Your images are ready");
            alert.onclick = () => { window.focus(); alert.close(); };
        } catch (error) {
            // Android only allows this from a service worker; the sound and the title still tell
        }
    }
}

function studio_reconnected() {
    document.body.classList.remove("connection_lost");  // set by script.js
}

document.addEventListener("visibilitychange", () => {
    if (document.hidden) return;
    setTimeout(() => {  // a phone that slept has lost the connection, the images were made anyway
        if (document.body.classList.contains("connection_lost")) document.getElementById("reset_button").click();
    }, 800);
});

// ---- shortcuts and alerts ----
const STUDIO_SHORTCUTS = [
    ["Ctrl + Enter", "Create, or add to the queue"], ["Alt + S", "Stop"], ["Alt + K", "Skip this one"], ["Alt + 1 to 5", "Go to a page"],
    ["Arrow keys", "Photo editor: move the chosen layer or crop box"], ["+ and -", "Photo editor: size of the layer"], ["Delete", "Photo editor: remove the layer"],
    ["?", "Show this list"],
];

function studio_help() {
    let dialog = document.getElementById("studio_dialog");
    if (!dialog) {
        dialog = document.createElement("dialog");
        dialog.id = "studio_dialog";
        dialog.setAttribute("aria-labelledby", "studio_dialog_title");
        const rows = STUDIO_SHORTCUTS.map(([keys, text]) => `<dt><kbd>${keys}</kbd></dt><dd>${text}</dd>`).join("");
        dialog.innerHTML = `<h2 id="studio_dialog_title">Shortcuts and alerts</h2><dl>${rows}</dl>
            <label><input type="checkbox" id="studio_alerts"><span>Tell me when my images are ready and I am on another page</span></label>
            <form method="dialog"><button>Close</button></form>`;
        (document.querySelector(".gradio-container") || document.body).append(dialog);
        dialog.addEventListener("click", (event) => { if (event.target === dialog) dialog.close(); });
        document.getElementById("studio_alerts").addEventListener("change", studio_alerts);
    }
    document.getElementById("studio_alerts").checked = localStorage.getItem("studio_alerts") === "on" && window.Notification?.permission === "granted";
    if (!dialog.open) dialog.showModal();
}

async function studio_alerts(event) {
    const box = event.target;
    if (box.checked && (!window.Notification || await Notification.requestPermission() !== "granted")) {
        box.checked = false;
        studio_note("Your browser does not allow messages from this page.");
    }
    localStorage.setItem("studio_alerts", box.checked ? "on" : "off");
}

document.addEventListener("keydown", (event) => {
    const typing = event.target.closest?.("input, textarea, select, [contenteditable]");
    if (event.altKey && !event.ctrlKey && !event.metaKey) {
        const page = /^Digit([1-5])$/.exec(event.code);
        const button = page ? document.querySelectorAll("#workspace > .tab-nav button")[page[1] - 1]
            : document.querySelector({KeyS: "#stop_button:not(.hidden)", KeyK: "#skip_button:not(.hidden)"}[event.code] || "#none");
        if (page || ["KeyS", "KeyK"].includes(event.code)) event.preventDefault();
        button?.click();
    } else if (event.key === "?" && !typing) {
        event.preventDefault();
        studio_help();
    }
});

// ---- history: choosing several pictures ----
function history_marks() {
    return new Set((studio_box("history_marked")?.value || "").split(",").filter(Boolean));
}

function show_history_marks() {
    const marks = history_marks(), count = document.getElementById("marked_count");
    document.querySelectorAll("#history_gallery .grid-container > button").forEach((tile, index) => {
        const marked = marks.has(String(index)) && document.body.classList.contains("selecting");
        if (tile.classList.contains("marked") !== marked) tile.classList.toggle("marked", marked);
    });
    const text = marks.size ? `${marks.size} chosen` : "Click the pictures you want";
    if (count && count.textContent !== text) count.textContent = text;
}

onAfterUiUpdate(show_history_marks);

function history_selecting() {
    const on = document.body.classList.toggle("selecting"), button = document.getElementById("history_select");
    button.setAttribute("aria-pressed", on);
    button.textContent = on ? "Done" : "Select";
    studio_write("history_marked", "");
    show_history_marks();
}

document.addEventListener("click", (event) => {
    const tile = event.target.closest?.("#history_gallery .grid-container > button");
    if (!tile || !document.body.classList.contains("selecting")) return;
    event.stopPropagation();
    event.preventDefault();
    const marks = history_marks(), index = String([...tile.parentElement.children].indexOf(tile));
    if (!marks.delete(index)) marks.add(index);
    studio_write("history_marked", [...marks].join(","));
    show_history_marks();
}, true);

// ---- photo editor: crop box and layers on the picture ----
// The server draws the picture and every layer. Here they are moved, and the new values go back as text.
let layer_chosen = null, layers_shown = null, stage_drag = null, stage_focus = null;

const within = (value, low, high) => Math.min(Math.max(value, low), high);
const round2 = (value) => Math.round(value * 100) / 100;

function layers_read() {
    try {
        return JSON.parse(studio_box("editor_layers").value || "[]");
    } catch (error) {
        return [];
    }
}

function layers_write(layers) {
    studio_write("editor_layers", layers.length ? JSON.stringify(layers) : "");
    show_layers();
}

function layer_change(id, values) {
    layers_write(layers_read().map((layer) => layer.id === id ? {...layer, ...values} : layer));
}

function layer_choose(id) {
    layer_chosen = id;
    show_layers();
}

function layer_add(values) {
    if (!document.querySelector("#editor_preview .stage")) studio_note("Add an image to see your layers on it.");
    const layer = {x: 50, y: 50, color: "#ffffff", ...values, id: Math.random().toString(36).slice(2, 10)};
    layer_chosen = layer.id;
    layers_write([...layers_read(), layer]);
}

function layer_command(id, action) {
    const layers = layers_read(), at = layers.findIndex((layer) => layer.id === id);
    if (at < 0) return;
    const [layer] = layers.splice(at, 1);
    if (action === "up" || action === "down") layers.splice(within(at + (action === "up" ? 1 : -1), 0, layers.length), 0, layer);
    if (action === "copy") {
        const copy = {...layer, id: Math.random().toString(36).slice(2, 10), x: layer.x + 4, y: layer.y + 4};
        layers.splice(at, 0, layer, copy);
        layer_chosen = copy.id;
    }
    if (action === "remove" && layer_chosen === id) layer_chosen = null;
    layers_write(layers);
}

function layer_title(layer) {
    return layer.kind === "text" ? (layer.text || "").trim() || "Empty text" : layer.kind === "shape" ? layer.shape || "Shape" : "Picture";
}

function show_layers() {
    const list = document.getElementById("layer_list"), text = studio_box("editor_layers")?.value;
    if (!list || text === undefined) return;
    const layers = layers_read(), chosen = layers.find((layer) => layer.id === layer_chosen);
    if (!chosen) layer_chosen = null;

    document.querySelectorAll("#editor_preview .layer").forEach((element) => {
        const on = element.dataset.id === layer_chosen;
        if (on === element.classList.contains("chosen")) return;
        element.classList.toggle("chosen", on);
        element.querySelectorAll("i").forEach((handle) => handle.remove());
        if (on) for (const name of ["nw", "ne", "se", "sw", "turn"]) {
            const handle = document.createElement("i");
            handle.dataset.do = name === "turn" ? "turn" : "size";
            handle.className = name;
            element.append(handle);
        }
    });
    if (stage_focus && document.activeElement === document.body && !stage_drag) document.querySelector(stage_focus)?.focus({preventScroll: true});

    if (layers_shown === text + layer_chosen) return;
    layers_shown = text + layer_chosen;
    list.replaceChildren(...[...layers].reverse().map((layer) => {
        const row = document.createElement("li");
        row.classList.toggle("selected", layer.id === layer_chosen);
        for (const [action, label] of [["pick", layer_title(layer)], ["up", "Bring forward"], ["down", "Send back"], ["copy", "Copy"], ["remove", "Remove"]]) {
            const button = document.createElement("button");
            button.type = "button";
            button.className = action;
            if (action === "pick") button.textContent = label;
            else button.title = label;
            button.setAttribute("aria-label", action === "pick" ? `Choose ${label}` : `${label}: ${layer_title(layer)}`);
            button.onclick = () => action === "pick" ? layer_choose(layer.id) : layer_command(layer.id, action);
            row.append(button);
        }
        return row;
    }));

    const form = document.getElementById("layer_form"), defaults = {size: 30, width: 90, stretch: 100, corner: 0, angle: 0, opacity: 100, align: "center"};
    form.hidden = !chosen;
    document.getElementById("layer_hint").hidden = !layers.length;
    if (!chosen) return;
    form.querySelectorAll("[data-for]").forEach((field) => { field.hidden = !field.dataset.for.split(" ").includes(chosen.kind); });
    form.querySelectorAll("[data-key]").forEach((input) => {
        const key = input.dataset.key;
        if (input === document.activeElement && input.type !== "range") return;
        if (key === "back_on") input.checked = Boolean(chosen.back);
        else if (input.type === "checkbox") input.checked = Boolean(chosen[key]);
        else if (key === "back") input.value = chosen.back || "#000000";
        else input.value = chosen[key] ?? defaults[key] ?? input.options?.[0].value ?? "";
    });
}

onAfterUiUpdate(show_layers);

onUiLoaded(() => {
    document.querySelector("#album_name input").placeholder = "New or existing album";  // Gradio's list has no placeholder of its own
    const form = document.getElementById("layer_form");
    form.addEventListener("input", (event) => {
        const input = event.target, key = input.dataset.key;
        if (!key || !layer_chosen) return;
        if (key === "back_on" || key === "back") {
            const on = key === "back" || input.checked;
            layer_change(layer_chosen, {back: on ? form.querySelector("[data-key=back]").value : ""});
        } else {
            layer_change(layer_chosen, {[key]: input.type === "checkbox" ? input.checked : input.type === "range" ? Number(input.value) : input.value});
        }
    });
    form.addEventListener("click", (event) => {
        const place = event.target.dataset.place, element = document.querySelector("#editor_preview .layer.chosen");
        if (!place || !element) return;
        const [column, row] = place.split(","), stage = element.closest(".stage");
        const [width, height] = [stage.clientWidth, stage.clientHeight], margin = Math.min(width, height) * 0.04;
        const at = (length, own, index) => 100 * [margin + own / 2, length / 2, length - margin - own / 2][index] / length;
        layer_change(layer_chosen, {x: round2(at(width, element.offsetWidth, column)), y: round2(at(height, element.offsetHeight, row))});
    });
});

function crop_read(box) {
    const [l, t, w, h] = ["left", "top", "width", "height"].map((name) => parseFloat(box.style[name]));
    return {l, t, w, h};
}

// Everything in percent of the picture. `side` is the edge or corner that is pulled, empty to move the whole box.
function crop_pulled({l, t, w, h}, side, dx, dy, ratio) {
    if (!side) return {l: within(l + dx, 0, 100 - w), t: within(t + dy, 0, 100 - h), w, h};
    const [north, east, south, west] = [..."nesw"].map((x) => side.includes(x)), least = 3;
    // how far the box can grow from the edge or corner that stays in place
    const room_x = west ? l + w : east ? 100 - l : 2 * Math.min(l + w / 2, 100 - l - w / 2);
    const room_y = north ? t + h : south ? 100 - t : 2 * Math.min(t + h / 2, 100 - t - h / 2);
    let width = w + (east ? dx : west ? -dx : 0), height = h + (south ? dy : north ? -dy : 0);
    if (ratio) {
        if (!east && !west) width = height * ratio;
        else if (north || south) width = Math.max(width, height * ratio);
        const most = Math.min(room_x, room_y * ratio);
        width = within(width, Math.min(most, Math.max(least, least * ratio)), most);
        height = width / ratio;
    } else {
        width = within(width, Math.min(least, room_x), room_x);
        height = within(height, Math.min(least, room_y), room_y);
    }
    return {l: west ? l + w - width : east ? l : l + (w - width) / 2, t: north ? t + h - height : south ? t : t + (h - height) / 2, w: width, h: height};
}

function crop_show(box, {l, t, w, h}) {
    Object.assign(box.style, {left: `${l}%`, top: `${t}%`, width: `${w}%`, height: `${h}%`});
}

function crop_write({l, t, w, h}, ratio) {
    const whole = !ratio && w > 99.8 && h > 99.8;
    studio_write("editor_crop", whole ? "" : [l, t, l + w, t + h].map((x) => x.toFixed(3)).join(","));
}

document.addEventListener("pointerdown", (event) => {
    stage_focus = null;
    const stage = event.target.closest?.("#editor_preview .stage");
    if (!stage || event.button) return;
    const area = stage.getBoundingClientRect(), box = event.target.closest(".crop_box"), element = event.target.closest(".layer");
    if (box) {
        stage_drag = {area, x: event.clientX, y: event.clientY, crop: crop_read(box), side: event.target.dataset.side || "", ratio: parseFloat(box.dataset.ratio) || 0};
    } else if (element) {
        const layer = layers_read().find((x) => x.id === element.dataset.id);
        if (!layer) return;
        layer_choose(layer.id);
        stage_drag = {area, x: event.clientX, y: event.clientY, layer, action: event.target.dataset.do || "move", width: parseFloat(element.style.width),
                      middle: [area.left + layer.x * area.width / 100, area.top + layer.y * area.height / 100]};
    } else {
        layer_choose(null);
        return;
    }
    event.preventDefault();
    (box || element).focus({preventScroll: true});
});

document.addEventListener("pointermove", (event) => {
    if (!stage_drag) return;
    const drag = stage_drag, dx = 100 * (event.clientX - drag.x) / drag.area.width, dy = 100 * (event.clientY - drag.y) / drag.area.height;
    const stage = document.querySelector("#editor_preview .stage");
    if (drag.crop) {
        const box = stage?.querySelector(".crop_box");
        drag.result = crop_pulled(drag.crop, drag.side, dx, dy, drag.ratio);
        if (box) crop_show(box, drag.result);
        return;
    }
    const layer = drag.layer, element = stage?.querySelector(`.layer[data-id="${layer.id}"]`);
    if (drag.action === "move") {
        const middle = (value) => Math.abs(value - 50) < 1 ? 50 : round2(within(value, -20, 120));
        drag.result = {x: middle(layer.x + dx), y: middle(layer.y + dy)};
        stage?.classList.toggle("middle_x", drag.result.x === 50);
        stage?.classList.toggle("middle_y", drag.result.y === 50);
        if (element) Object.assign(element.style, {left: `${drag.result.x}%`, top: `${drag.result.y}%`});
    } else if (drag.action === "size") {
        const distance = (x, y) => Math.hypot(x - drag.middle[0], y - drag.middle[1]);
        const size = within((layer.size ?? 30) * distance(event.clientX, event.clientY) / Math.max(1, distance(drag.x, drag.y)), 1, 200);
        drag.result = {size: round2(size)};
        if (element) element.style.width = `${drag.width * size / (layer.size ?? 30)}%`;
    } else {
        let angle = Math.atan2(event.clientY - drag.middle[1], event.clientX - drag.middle[0]) * 180 / Math.PI + 90;
        const straight = Math.round(angle / 45) * 45;
        if (Math.abs(angle - straight) < 4) angle = straight;
        drag.result = {angle: round2(angle > 180 ? angle - 360 : angle)};
        if (element) element.style.transform = `translate(-50%,-50%) rotate(${angle}deg)`;
    }
});

for (const kind of ["pointerup", "pointercancel"]) {
    document.addEventListener(kind, () => {
        const drag = stage_drag;
        stage_drag = null;
        document.querySelector("#editor_preview .stage")?.classList.remove("middle_x", "middle_y");
        if (!drag?.result) return;
        if (drag.crop) crop_write(drag.result, drag.ratio);
        else layer_change(drag.layer.id, drag.result);
    });
}

document.addEventListener("keydown", (event) => {
    const box = event.target.closest?.("#editor_preview .crop_box"), element = event.target.closest?.("#editor_preview .layer");
    if ((!box && !element) || event.ctrlKey || event.altKey || event.metaKey) return;
    const [dx, dy] = {ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1]}[event.key] || [0, 0];
    if (box && (dx || dy)) {
        const ratio = parseFloat(box.dataset.ratio) || 0;
        const result = crop_pulled(crop_read(box), event.shiftKey ? (dx ? "e" : "s") : "", dx, dy, ratio);
        crop_show(box, result);
        crop_write(result, ratio);
        stage_focus = "#editor_preview .crop_box";
    } else if (element) {
        const id = element.dataset.id, layer = layers_read().find((x) => x.id === id), step = event.shiftKey ? 5 : 1;
        if (!layer) return;
        stage_focus = `#editor_preview .layer[data-id="${id}"]`;
        if (dx || dy) {
            const place = {x: round2(within(layer.x + dx * step, -20, 120)), y: round2(within(layer.y + dy * step, -20, 120))};
            Object.assign(element.style, {left: `${place.x}%`, top: `${place.y}%`});
            layer_change(id, place);
        } else if (["+", "=", "-"].includes(event.key)) {
            layer_change(id, {size: round2(within((layer.size ?? 30) * (event.key === "-" ? 1 / 1.05 : 1.05), 1, 200))});
        } else if (["Delete", "Backspace"].includes(event.key)) {
            layer_command(id, "remove");
        } else if (["Enter", " "].includes(event.key)) {
            layer_choose(id);
        } else {
            return;
        }
    } else {
        return;
    }
    event.preventDefault();
});
