import { app } from "../../scripts/app.js";

const PRESET_CARDS = [
    {
        label: "⚡ Fast 10-Step",
        sub: "10st · FastWan Auto ON",
        steps: 10,
        cfg: 1.0,
        sampler: "euler",
        scheduler: "simple",
        shift: 5.0,
        nag: 4.0,
        fastLoraOn: true,
        nagMode: 0,
        optAMode: 4,
        optBMode: 4,
        activeBg: "#1d6fd6",
        border: "#66b2ff",
        nodeColor: "#1a5fb4",
        nodeBg: "#102845",
    },
    {
        label: "💎 High Quality",
        sub: "20st · No LoRA · Opt A ON",
        steps: 20,
        cfg: 5.0,
        sampler: "uni_pc",
        scheduler: "simple",
        shift: 5.0,
        nag: 0.0,
        fastLoraOn: false,
        nagMode: 4,
        optAMode: 0,
        optBMode: 4,
        activeBg: "#1a9c5b",
        border: "#5ce09e",
        nodeColor: "#1b7a4a",
        nodeBg: "#0f3321",
    },
    {
        label: "🎞️ Long 6s+",
        sub: "10st · Shift 6 · RifleX ON",
        steps: 10,
        cfg: 1.0,
        sampler: "euler",
        scheduler: "simple",
        shift: 6.0,
        nag: 4.0,
        fastLoraOn: true,
        nagMode: 0,
        optAMode: 4,
        optBMode: 0,
        activeBg: "#d48806",
        border: "#ffd666",
        nodeColor: "#b57600",
        nodeBg: "#3b2800",
    },
    {
        label: "🔧 Custom",
        sub: "Manual Sliders",
        steps: null,
        cfg: null,
        sampler: null,
        scheduler: null,
        shift: null,
        nag: null,
        fastLoraOn: null,
        nagMode: null,
        optAMode: null,
        optBMode: null,
        activeBg: "#8842c8",
        border: "#d3adf7",
        nodeColor: "#6e32a8",
        nodeBg: "#28143d",
    },
];

const AUDIO_CARDS = [
    {
        label: "🔇 Silent",
        sub: "Off · Default (0s)",
        activeBg: "#3b4757",
        border: "#94a3b8",
        nodeColor: "#2d3748",
        nodeBg: "#1a202c",
    },
    {
        label: "🎵 AI BGM",
        sub: "ACE-Step 1.5 Auto ON",
        activeBg: "#1d6fd6",
        border: "#66b2ff",
        nodeColor: "#1a5fb4",
        nodeBg: "#102845",
    },
    {
        label: "📂 My Audio",
        sub: "MP3 / WAV Auto ON",
        activeBg: "#1a9c5b",
        border: "#5ce09e",
        nodeColor: "#1b7a4a",
        nodeBg: "#0f3321",
    },
    {
        label: "🎥 Source Audio",
        sub: "Mode 2 Video Audio",
        activeBg: "#d48806",
        border: "#ffd666",
        nodeColor: "#b57600",
        nodeBg: "#3b2800",
    },
];

const FLF_CARDS = [
    {
        label: "🖼️ Standard",
        sub: "1 Image -> Video",
        loopToStart: false,
        endNodeMode: 4,
        activeBg: "#1d6fd6",
        border: "#66b2ff",
        nodeColor: "#1a5fb4",
        nodeBg: "#102845",
    },
    {
        label: "🔁 1-Click Loop",
        sub: "End = Start Auto Link",
        loopToStart: true,
        endNodeMode: 4,
        activeBg: "#1a9c5b",
        border: "#5ce09e",
        nodeColor: "#1b7a4a",
        nodeBg: "#0f3321",
    },
    {
        label: "🔀 Start->End",
        sub: "[M1-4] End Image Auto ON",
        loopToStart: false,
        endNodeMode: 0,
        activeBg: "#8842c8",
        border: "#d3adf7",
        nodeColor: "#6e32a8",
        nodeBg: "#28143d",
    },
];

const LOOP_CARDS = [
    { label: "Off", value: "Off", activeBg: "#3b4757", border: "#94a3b8" },
    { label: "Smooth Loop", value: "Crossfade Seam", activeBg: "#1a9c5b", border: "#5ce09e" },
    { label: "Ping-Pong", value: "Ping-Pong Smooth", activeBg: "#1d6fd6", border: "#66b2ff" },
];

const OPTION_FALLBACK_TYPES = {
    A: ["EasyCache", "CFGZeroStarAndInit"],
    B: ["ApplyRifleXRoPE_WanVideo"],
    C: ["WanVideoEnhanceAVideoKJ"],
    D: ["ReActorFaceSwap", "Wan22StudioSmartFaceBlend"],
    E: ["BlockSparseAttention"],
    F: ["OpticalFlowLoader", "VideoDeflicker"],
    G: [
        "ModelSamplingAuraFlow",
        "TextEncodeAceStepAudio1.5",
        "EmptyAceStep1.5LatentAudio",
        "VAEDecodeAudio",
        "LoadAudio",
    ],
};

function drawRoundRect(ctx, x, y, w, h, r) {
    ctx.beginPath();
    if (typeof ctx.roundRect === "function") {
        ctx.roundRect(x, y, w, h, r);
    } else {
        ctx.moveTo(x + r, y);
        ctx.lineTo(x + w - r, y);
        ctx.quadraticCurveTo(x + w, y, x + w, y + r);
        ctx.lineTo(x + w, y + h - r);
        ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
        ctx.lineTo(x + r, y + h);
        ctx.quadraticCurveTo(x, y + h, x, y + h - r);
        ctx.lineTo(x, y + r);
        ctx.quadraticCurveTo(x, y, x + r, y);
    }
    ctx.closePath();
}

function getIndexByPrefix(widget, maxNum = 4) {
    if (!widget) return 0;
    const values = widget.options?.values || [];
    const idx = values.indexOf(widget.value);
    if (idx >= 0) return idx;
    const m = String(widget.value || "").match(/^([1-9])\s*:/);
    if (!m) return 0;
    return Math.min(maxNum - 1, Math.max(0, Number(m[1]) - 1));
}

function insertWidgetAfter(node, anchorWidget, newWidget) {
    const idx = node.widgets.indexOf(anchorWidget);
    if (idx >= 0 && idx < node.widgets.length - 1) {
        node.widgets.splice(idx + 1, 0, newWidget);
    } else {
        node.widgets.push(newWidget);
    }
}

function setWidgetValue(node, name, value) {
    if (!node?.widgets || value == null) return;
    const w = node.widgets.find((item) => item?.name === name);
    if (!w) return;
    w.value = value;
    w.callback?.(w.value);
    node.setDirtyCanvas?.(true, true);
}

function setWidgetVisible(node, widgetName, visible) {
    const w = node?.widgets?.find((item) => item?.name === widgetName);
    if (!w) return;
    if (w._wan22OrigType === undefined) {
        w._wan22OrigType = w.type;
        w._wan22OrigComputeSize = w.computeSize;
    }
    if (visible) {
        w.type = w._wan22OrigType;
        w.computeSize = w._wan22OrigComputeSize;
    } else {
        w.type = "hidden";
        w.computeSize = () => [0, -4];
    }
}

function getOptionGroupNodes(graph, letter, fallbackTypes = null) {
    if (!graph || !Array.isArray(graph._nodes)) return [];
    const seen = new Set();
    const matched = [];
    const re = new RegExp(`\\[[^\\]]*\\s${letter}\\]`, "i");

    if (Array.isArray(graph._groups)) {
        for (const grp of graph._groups) {
            const gt = String(grp?.title || "");
            if (!re.test(gt)) continue;
            const b = grp._bounding || grp.bounding || [0, 0, 0, 0];
            const [gx, gy, gw, gh] = b;
            for (const n of graph._nodes) {
                if (!n?.pos || seen.has(n.id)) continue;
                const [nx, ny] = n.pos;
                if (nx >= gx - 2 && nx <= gx + gw + 2 && ny >= gy - 2 && ny <= gy + gh + 2) {
                    seen.add(n.id);
                    matched.push(n);
                }
            }
        }
    }

    const types = fallbackTypes || OPTION_FALLBACK_TYPES[letter] || [];
    if (types.length) {
        for (const n of graph._nodes) {
            if (!n || seen.has(n.id)) continue;
            if (types.includes(n.type)) {
                seen.add(n.id);
                matched.push(n);
            }
        }
    }
    return matched;
}

function setOptionGroupMode(graph, letter, mode) {
    for (const n of getOptionGroupNodes(graph, letter)) {
        if (n.type === "MarkdownNote") continue;
        if (n.mode !== mode) {
            n.mode = mode;
            n.setDirtyCanvas?.(true, true);
        }
    }
}

function toggleFastWanLora(graph, enabled) {
    if (!graph || !Array.isArray(graph._nodes) || enabled == null) return;
    for (const n of graph._nodes) {
        if (n?.type !== "Power Lora Loader (rgthree)" || !Array.isArray(n.widgets)) continue;
        for (const w of n.widgets) {
            const val = w?.value;
            if (val && typeof val === "object" && typeof val.lora === "string" && val.lora.toLowerCase().includes("fastwan")) {
                val.on = Boolean(enabled);
                w.callback?.(val);
                n.setDirtyCanvas?.(true, true);
            }
        }
    }
}

function syncPresetState(node, presetWidget) {
    const idx = getIndexByPrefix(presetWidget, PRESET_CARDS.length);
    const cfg = PRESET_CARDS[idx] || PRESET_CARDS[0];
    node.color = cfg.nodeColor;
    node.bgcolor = cfg.nodeBg;

    const isCustom = idx === 3;
    for (const name of ["manual_steps", "manual_cfg", "manual_shift", "manual_nag"]) {
        setWidgetVisible(node, name, isCustom);
    }

    const g = node?.graph || app.graph;
    if (!g || !Array.isArray(g._nodes)) return;
    if (cfg.steps == null) return;

    for (const n of g._nodes) {
        if (!n) continue;
        const title = String(n.title || "");
        if (n.type === "KSampler" && (title.includes("[2-13]") || title.includes("Master Sampler"))) {
            setWidgetValue(n, "steps", cfg.steps);
            setWidgetValue(n, "cfg", cfg.cfg);
            setWidgetValue(n, "sampler_name", cfg.sampler);
            setWidgetValue(n, "scheduler", cfg.scheduler);
        } else if (n.type === "ModelSamplingSD3" && cfg.shift != null) {
            setWidgetValue(n, "shift", cfg.shift);
        } else if (n.type === "WanVideoNAG") {
            if (cfg.nagMode != null) {
                n.mode = cfg.nagMode;
            }
            if (cfg.nag != null && cfg.nag > 0) {
                setWidgetValue(n, "nag_scale", cfg.nag);
            }
            n.setDirtyCanvas?.(true, true);
        }
    }

    toggleFastWanLora(g, cfg.fastLoraOn);
    if (cfg.optAMode != null) setOptionGroupMode(g, "A", cfg.optAMode);
    if (cfg.optBMode != null) setOptionGroupMode(g, "B", cfg.optBMode);
    g.setDirtyCanvas?.(true, true);
}

function notifyStudio(detail, severity = "warn") {
    try {
        if (app.extensionManager?.toast?.add) {
            app.extensionManager.toast.add({
                severity,
                summary: "Wan 2.2 Studio",
                detail,
                life: 4500,
            });
            return;
        }
    } catch (_) {
        // Fallback below
    }
    console.warn("[Wan22Studio]", detail);
}

function isMode2Active(graph) {
    const g = graph || app.graph;
    if (!g || !Array.isArray(g._nodes)) return false;
    const loadVideo = g._nodes.find((n) => n?.type === "VHS_LoadVideo");
    if (loadVideo) return loadVideo.mode === 0;
    const funControl = g._nodes.find((n) => n?.type === "Wan22FunControlToVideo");
    if (funControl) return funControl.mode === 0;
    return false;
}

function enforceModeSafetyGuards(graph, notify = true) {
    const g = graph || app.graph;
    if (!g || !Array.isArray(g._nodes)) return;

    const mode2On = isMode2Active(g);
    if (mode2On) {
        const optCNodes = getOptionGroupNodes(g, "C").filter((n) => n && n.type !== "MarkdownNote");
        let bypassedAny = false;
        for (const n of optCNodes) {
            if (n.mode === 0) {
                n.mode = 4;
                n.setDirtyCanvas?.(true, true);
                bypassedAny = true;
            }
        }
        if (bypassedAny && notify) {
            notifyStudio("Mode 2 (FunControl) detected: Mode 1-only [Option C: FETA] was auto-bypassed.");
        }
    } else {
        for (const n of g._nodes) {
            if (n?.type !== "Wan22StudioAudioRouter") continue;
            const modeW = n.widgets?.find((w) => w.name === "audio_mode");
            if (!modeW) continue;
            const idx = getIndexByPrefix(modeW, AUDIO_CARDS.length);
            if (idx === 3) {
                const values = modeW.options?.values || [];
                if (values[0] !== undefined) {
                    modeW.value = values[0];
                }
                syncAudioState(n, modeW, notify);
                n.setDirtyCanvas?.(true, true);
            }
        }
    }
    g.setDirtyCanvas?.(true, true);
}

function syncAudioState(node, modeWidget, notifyOnFallback = true) {
    let idx = getIndexByPrefix(modeWidget, AUDIO_CARDS.length);
    const g = node?.graph || app.graph;

    if (idx === 3 && !isMode2Active(g)) {
        const values = modeWidget.options?.values || [];
        if (values[0] !== undefined) {
            modeWidget.value = values[0];
        }
        idx = 0;
        if (notifyOnFallback) {
            notifyStudio("Source Audio requires [Mode 2: FunControl] active. Auto-reverted to Silent.");
        }
    }

    const cfg = AUDIO_CARDS[idx] || AUDIO_CARDS[0];
    node.color = cfg.nodeColor;
    node.bgcolor = cfg.nodeBg;

    const showControls = idx !== 0;
    setWidgetVisible(node, "volume_db", showControls);
    setWidgetVisible(node, "fade_out_sec", showControls);

    if (!g || !Array.isArray(g._nodes)) return;

    const optGNodes = getOptionGroupNodes(g, "G");
    for (const n of optGNodes) {
        if (n.type === "MarkdownNote") continue;
        if (n.type === "LoadAudio") {
            n.mode = idx === 2 ? 0 : 4;
        } else {
            n.mode = idx === 1 ? 0 : 4;
        }
        n.setDirtyCanvas?.(true, true);
    }
    g.setDirtyCanvas?.(true, true);
}

function getLinkedOriginNode(node, inputName) {
    const g = node?.graph || app.graph;
    if (!g || !node?.inputs) return null;
    const inp = node.inputs.find((i) => i?.name === inputName);
    if (!inp || inp.link == null) return null;
    const lk = g.links?.[inp.link];
    if (!lk) return null;
    return g.getNodeById?.(lk.origin_id) || null;
}

function getFlfActiveIndex(node) {
    const loopW = node?.widgets?.find((w) => w.name === "loop_to_start");
    const endNode = getLinkedOriginNode(node, "end_image");
    if (endNode && endNode.mode === 0) return 2;
    if (loopW && Boolean(loopW.value)) return 1;
    return 0;
}

function applyFlfMode(node, idx) {
    const cfg = FLF_CARDS[idx] || FLF_CARDS[0];
    const loopW = node?.widgets?.find((w) => w.name === "loop_to_start");
    if (loopW) {
        loopW.value = cfg.loopToStart;
        loopW.callback?.(loopW.value);
    }
    const endNode = getLinkedOriginNode(node, "end_image");
    if (endNode) {
        endNode.mode = cfg.endNodeMode;
        endNode.setDirtyCanvas?.(true, true);
    }
    node.color = cfg.nodeColor;
    node.bgcolor = cfg.nodeBg;
    node.setDirtyCanvas?.(true, true);
    node.graph?.setDirtyCanvas?.(true, true);
}

function createLedCardRowWidget(name, cards, getActiveIdxFn, onSelectFn, heightPx = 62, getCardMetaFn = null) {
    return {
        type: "custom_wan22_led_cards",
        name,
        serialize: false,
        _rects: [],
        computeSize(width) {
            return [width, heightPx];
        },
        draw(ctx, targetNode, widgetWidth, y) {
            if (y > 5 && this.width !== undefined) {
                this.width = undefined;
            }
            const effWidth = y > 5 && targetNode?.size?.[0] ? targetNode.size[0] : widgetWidth;
            const padX = 12;
            const gapX = 8;
            const count = cards.length;
            const btnW = Math.max(66, (effWidth - padX * 2 - gapX * (count - 1)) / count);
            const btnH = heightPx - 12;
            const activeIdx = getActiveIdxFn(targetNode);

            this._rects = [];
            ctx.save();
            for (let i = 0; i < count; i++) {
                const cfg = cards[i];
                const meta = getCardMetaFn ? getCardMetaFn(targetNode, i, cfg) : null;
                const dimmed = Boolean(meta?.dimmed);
                const subText = meta?.sub !== undefined ? meta.sub : cfg.sub;
                const bx = padX + i * (btnW + gapX);
                const by = y + 5;
                const isActive = i === activeIdx;
                this._rects.push({ idx: i, x: bx, y: by, w: btnW, h: btnH });

                ctx.save();
                if (dimmed) {
                    ctx.globalAlpha = 0.55;
                }
                drawRoundRect(ctx, bx, by, btnW, btnH, 8);
                ctx.fillStyle = isActive ? cfg.activeBg : "#1d232b";
                ctx.fill();
                ctx.lineWidth = isActive ? 2.5 : 1;
                ctx.strokeStyle = isActive ? cfg.border : "#3a4452";
                ctx.stroke();

                ctx.beginPath();
                ctx.arc(bx + 12, by + (subText ? 17 : btnH / 2), isActive ? 4 : 3, 0, Math.PI * 2);
                ctx.fillStyle = isActive ? "#ffffff" : "#556070";
                ctx.fill();

                ctx.textBaseline = "middle";
                ctx.textAlign = "left";
                ctx.font = isActive ? "bold 12px sans-serif" : "600 11px sans-serif";
                ctx.fillStyle = isActive ? "#ffffff" : "#b0bccd";
                ctx.fillText(cfg.label, bx + 22, by + (subText ? 17 : btnH / 2));

                if (subText) {
                    ctx.font = "10px sans-serif";
                    ctx.fillStyle = isActive ? "rgba(255,255,255,0.9)" : "#788597";
                    ctx.fillText(subText, bx + 11, by + 37);
                }
                ctx.restore();
            }
            ctx.restore();
        },
        mouse(event, pos, targetNode) {
            if (event.type !== "pointerdown" && event.type !== "mousedown") {
                return false;
            }
            const [mx, my] = pos;
            for (const rect of this._rects) {
                if (mx >= rect.x && mx <= rect.x + rect.w && my >= rect.y && my <= rect.y + rect.h) {
                    onSelectFn(targetNode, rect.idx);
                    return true;
                }
            }
            return false;
        },
    };
}

function createStatusPillWidget(name, getBadgeFn) {
    return {
        type: "custom_wan22_status_pill",
        name,
        serialize: false,
        computeSize(width) {
            return [width, 28];
        },
        draw(ctx, targetNode, widgetWidth, y) {
            if (y > 5 && this.width !== undefined) {
                this.width = undefined;
            }
            const effWidth = y > 5 && targetNode?.size?.[0] ? targetNode.size[0] : widgetWidth;
            const badge = getBadgeFn(targetNode) || { text: "IDLE", bg: "#1d232b", border: "#3a4452", dot: "#7c8899" };
            const padX = 12;
            const pillW = Math.max(120, effWidth - padX * 2);
            const pillH = 21;
            const py = y + 3;

            ctx.save();
            drawRoundRect(ctx, padX, py, pillW, pillH, 6);
            ctx.fillStyle = badge.bg;
            ctx.fill();
            ctx.lineWidth = 1.25;
            ctx.strokeStyle = badge.border;
            ctx.stroke();

            ctx.beginPath();
            ctx.arc(padX + 12, py + pillH / 2, 4, 0, Math.PI * 2);
            ctx.fillStyle = badge.dot;
            ctx.fill();

            ctx.textBaseline = "middle";
            ctx.textAlign = "left";
            ctx.font = "bold 11px sans-serif";
            ctx.fillStyle = "#f2f5fa";
            ctx.fillText(badge.text, padX + 23, py + pillH / 2 + 0.5);
            ctx.restore();
        },
    };
}

function injectScrollbookSupport() {
    if (!document.getElementById("wan22-studio-scrollbook-style")) {
        const style = document.createElement("style");
        style.id = "wan22-studio-scrollbook-style";
        style.textContent = `
            .comfy-markdown-content,
            .comfy-markdown .tiptap,
            .comfy-markdown > textarea,
            .widget-markdown textarea {
                font-size: 15px !important;
                line-height: 1.55 !important;
                padding: 10px 14px !important;
                overflow-y: auto !important;
            }
            .comfy-markdown-content h2,
            .comfy-markdown .tiptap h2 {
                font-size: 17px !important;
                font-weight: 800 !important;
                border-bottom: 1px solid rgba(255, 224, 102, 0.3) !important;
                padding-bottom: 4px !important;
            }
            .comfy-markdown-content code,
            .comfy-markdown .tiptap code {
                background: rgba(255, 224, 102, 0.16) !important;
                padding: 1px 5px !important;
                border-radius: 4px !important;
                font-size: 13px !important;
            }
        `;
        document.head.appendChild(style);
    }

    if (!window.__wan22StudioScrollbookWheelAttached) {
        window.__wan22StudioScrollbookWheelAttached = true;
        document.addEventListener(
            "wheel",
            (e) => {
                const container = e.target?.closest?.(
                    ".comfy-markdown-content, .comfy-markdown > textarea, .widget-markdown textarea, .comfy-markdown, .widget-markdown"
                );
                if (!container) return;
                const scrollable =
                    container.scrollHeight > container.clientHeight
                        ? container
                        : container.querySelector?.(".comfy-markdown-content, textarea");
                if (scrollable && scrollable.scrollHeight > scrollable.clientHeight) {
                    e.stopPropagation();
                }
            },
            { capture: true, passive: true }
        );
    }
}

app.registerExtension({
    name: "Wan22Studio.CockpitUI",
    setup() {
        injectScrollbookSupport();
        if (typeof app.queuePrompt === "function" && !app.__wan22QueuePromptGuarded) {
            app.__wan22QueuePromptGuarded = true;
            const origQueuePrompt = app.queuePrompt.bind(app);
            app.queuePrompt = function () {
                try {
                    enforceModeSafetyGuards(app.graph, true);
                } catch (err) {
                    console.warn("[Wan22Studio] Safety guard error before queuePrompt:", err);
                }
                return origQueuePrompt.apply(this, arguments);
            };
        }
        if (!window.__wan22SafetyEventHooked) {
            window.__wan22SafetyEventHooked = true;
            let guardTimer = null;
            const scheduleGuard = () => {
                if (guardTimer) clearTimeout(guardTimer);
                guardTimer = setTimeout(() => {
                    guardTimer = null;
                    try {
                        enforceModeSafetyGuards(app.graph, true);
                    } catch (err) {
                        console.warn("[Wan22Studio] Safety guard error on event:", err);
                    }
                }, 60);
            };
            document.addEventListener("pointerup", scheduleGuard, { capture: true, passive: true });
            document.addEventListener(
                "keyup",
                (e) => {
                    if (e.key === "m" || e.key === "M" || e.key === "b" || e.key === "B") {
                        scheduleGuard();
                    }
                },
                { capture: true, passive: true }
            );
        }
    },
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name === "Wan22StudioPresetDeck") {
            const origOnNodeCreated = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function () {
                const res = origOnNodeCreated ? origOnNodeCreated.apply(this, arguments) : undefined;
                const node = this;
                const presetWidget = node.widgets?.find((w) => w.name === "preset");
                if (!presetWidget) return res;

                const origCallback = presetWidget.callback;
                presetWidget.callback = function () {
                    const r = origCallback ? origCallback.apply(this, arguments) : undefined;
                    syncPresetState(node, presetWidget);
                    return r;
                };

                const deckWidget = createLedCardRowWidget(
                    "wan22_preset_led_deck",
                    PRESET_CARDS,
                    () => getIndexByPrefix(presetWidget, PRESET_CARDS.length),
                    (targetNode, idx) => {
                        const values = presetWidget.options?.values || [];
                        if (values[idx] !== undefined) {
                            presetWidget.value = values[idx];
                            presetWidget.callback?.(presetWidget.value);
                            targetNode.setDirtyCanvas(true, true);
                        }
                    },
                    64
                );
                insertWidgetAfter(node, presetWidget, deckWidget);

                const origOnConfigure = node.onConfigure;
                node.onConfigure = function () {
                    const r = origOnConfigure ? origOnConfigure.apply(this, arguments) : undefined;
                    const idx = getIndexByPrefix(presetWidget, PRESET_CARDS.length);
                    const cfg = PRESET_CARDS[idx] || PRESET_CARDS[0];
                    node.color = cfg.nodeColor;
                    node.bgcolor = cfg.nodeBg;
                    const isCustom = idx === 3;
                    for (const name of ["manual_steps", "manual_cfg", "manual_shift", "manual_nag"]) {
                        setWidgetVisible(node, name, isCustom);
                    }
                    return r;
                };
                return res;
            };
            return;
        }

        if (nodeData?.name === "Wan22StudioAudioRouter") {
            const origOnNodeCreated = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function () {
                const res = origOnNodeCreated ? origOnNodeCreated.apply(this, arguments) : undefined;
                const node = this;
                const modeWidget = node.widgets?.find((w) => w.name === "audio_mode");
                if (!modeWidget) return res;

                const origCallback = modeWidget.callback;
                modeWidget.callback = function () {
                    const r = origCallback ? origCallback.apply(this, arguments) : undefined;
                    syncAudioState(node, modeWidget);
                    return r;
                };

                const audioDeck = createLedCardRowWidget(
                    "wan22_audio_led_deck",
                    AUDIO_CARDS,
                    () => getIndexByPrefix(modeWidget, AUDIO_CARDS.length),
                    (targetNode, idx) => {
                        if (idx === 3 && !isMode2Active(targetNode?.graph || app.graph)) {
                            const values = modeWidget.options?.values || [];
                            if (values[0] !== undefined) {
                                modeWidget.value = values[0];
                            }
                            syncAudioState(targetNode, modeWidget, true);
                            targetNode.setDirtyCanvas(true, true);
                            return;
                        }
                        const values = modeWidget.options?.values || [];
                        if (values[idx] !== undefined) {
                            modeWidget.value = values[idx];
                            modeWidget.callback?.(modeWidget.value);
                            targetNode.setDirtyCanvas(true, true);
                        }
                    },
                    64,
                    (targetNode, idx) => {
                        if (idx === 3 && !isMode2Active(targetNode?.graph || app.graph)) {
                            return { dimmed: true, sub: "Mode 2 Only (OFF)" };
                        }
                        return null;
                    }
                );
                insertWidgetAfter(node, modeWidget, audioDeck);

                const origOnConfigure = node.onConfigure;
                node.onConfigure = function () {
                    const r = origOnConfigure ? origOnConfigure.apply(this, arguments) : undefined;
                    const idx = getIndexByPrefix(modeWidget, AUDIO_CARDS.length);
                    const cfg = AUDIO_CARDS[idx] || AUDIO_CARDS[0];
                    node.color = cfg.nodeColor;
                    node.bgcolor = cfg.nodeBg;
                    setWidgetVisible(node, "volume_db", idx !== 0);
                    setWidgetVisible(node, "fade_out_sec", idx !== 0);
                    return r;
                };
                return res;
            };
            return;
        }

        if (nodeData?.name === "Wan22StudioFirstLastFrameLatent") {
            const origOnNodeCreated = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function () {
                const res = origOnNodeCreated ? origOnNodeCreated.apply(this, arguments) : undefined;
                const node = this;
                const flfCards = createLedCardRowWidget(
                    "wan22_flf_led_deck",
                    FLF_CARDS,
                    (targetNode) => getFlfActiveIndex(targetNode),
                    (targetNode, idx) => applyFlfMode(targetNode, idx),
                    60
                );
                node.widgets = node.widgets || [];
                node.widgets.unshift(flfCards);
                return res;
            };
            return;
        }

        if (nodeData?.name === "Wan22StudioLoopSeamMaster") {
            const origOnNodeCreated = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function () {
                const res = origOnNodeCreated ? origOnNodeCreated.apply(this, arguments) : undefined;
                const node = this;
                const modeW = node.widgets?.find((w) => w.name === "loop_mode");
                if (!modeW) return res;

                const loopStrip = createLedCardRowWidget(
                    "wan22_loop_led_strip",
                    LOOP_CARDS,
                    () => {
                        const v = String(modeW.value || "Off");
                        const i = LOOP_CARDS.findIndex((c) => c.value === v);
                        return i >= 0 ? i : 0;
                    },
                    (targetNode, idx) => {
                        modeW.value = LOOP_CARDS[idx].value;
                        modeW.callback?.(modeW.value);
                        targetNode.setDirtyCanvas(true, true);
                    },
                    42
                );
                insertWidgetAfter(node, modeW, loopStrip);

                const pill = createStatusPillWidget("wan22_loop_status", (targetNode) => {
                    const ctaW = targetNode?.widgets?.find((w) => w.name === "end_card_mode");
                    const ctaTxt = String(targetNode?.widgets?.find((w) => w.name === "end_card_text")?.value || "").trim();
                    const lm = String(modeW?.value || "Off");
                    const ctaOn = String(ctaW?.value || "Off") !== "Off" && ctaTxt.length > 0;
                    if (lm === "Off" && !ctaOn) {
                        return { text: "Pass-Through (Loop OFF · CTA OFF)", bg: "#1d232b", border: "#3a4452", dot: "#6e7a8a" };
                    }
                    const modeTag =
                        lm === "Crossfade Seam"
                            ? "Smooth Loop"
                            : lm === "Ping-Pong Smooth"
                            ? "Ping-Pong (2x Length)"
                            : "OFF";
                    return {
                        text: `Loop: ${modeTag}  |  CTA: ${ctaOn ? "ON" : "OFF"}`,
                        bg: "#0f3321",
                        border: "#5ce09e",
                        dot: "#4ade80",
                    };
                });
                node.widgets.push(pill);
                return res;
            };
            return;
        }

        if (nodeData?.name === "Wan22StudioSmartFaceBlend") {
            const origOnNodeCreated = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function () {
                const res = origOnNodeCreated ? origOnNodeCreated.apply(this, arguments) : undefined;
                const node = this;
                const pill = createStatusPillWidget("wan22_face_blend_status", (targetNode) => {
                    const enW = targetNode?.widgets?.find((w) => w.name === "enabled");
                    const on = enW ? Boolean(enW.value) : true;
                    if (on && targetNode.mode === 0) {
                        return { text: "Anti-Ghosting Face Blend: ACTIVE", bg: "#0f3321", border: "#5ce09e", dot: "#4ade80" };
                    }
                    return { text: "Anti-Ghosting Face Blend: OFF", bg: "#1d232b", border: "#3a4452", dot: "#6e7a8a" };
                });
                node.widgets = node.widgets || [];
                node.widgets.push(pill);
                return res;
            };
        }
    },
});
