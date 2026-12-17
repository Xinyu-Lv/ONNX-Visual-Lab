import React, { useCallback, useEffect, useRef, useState } from "react";
import { api } from "./api/client";
import type {
  CatalogOperator,
  CategorySummary,
  CoverageSummary,
  GraphPayload,
  GraphViewMode,
  ModelSummary,
  NodeDetailDTO,
  NodeSearchHit,
  SampleModelItem,
  SimulationResult,
  TeachingAdaptationDTO,
  TensorData,
  TensorDetailDTO,
} from "./types/onnx";
import type { NetronDisplayOptions, NetronShortcutEvent } from "./adapters/netron/NetronAdapter";
import { TopBar } from "./components/TopBar";
import { LeftSidebar } from "./components/LeftSidebar";
import { LearningFlowCanvas } from "./components/LearningFlowCanvas";
import { ModelGraphCanvas } from "./components/ModelGraphCanvas";
import { OperatorLabPanel } from "./components/OperatorLabPanel";
import { GlobalSearchModal } from "./components/GlobalSearchModal";
import { useI18n } from "./i18n";
import {
  LOOP_END_DWELL_MS,
  STORAGE_LOOP_KEY,
  STORAGE_SPEED_KEY,
  getAnimDurationMs,
  getStepIntervalMs,
  loadSavedLoop,
  loadSavedSpeed,
  stepSpeedDown,
  stepSpeedUp,
} from "./utils/playback";

interface LoadingState {
  fileName: string;
  stage: "upload" | "parse" | "layout";
  pct: number;
}

export const App: React.FC = () => {
  const { lang, t } = useI18n();
  const [theme, setTheme] = useState<"light" | "dark">(() => {
    const saved = localStorage.getItem("oxlab_theme");
    return saved === "dark" ? "dark" : "light";
  });
  const [mode, setMode] = useState<"learn" | "model">("learn");
  const [leftTab, setLeftTab] = useState<"catalog" | "model">("catalog");

  // Catalog state
  const [operators, setOperators] = useState<CatalogOperator[]>([]);
  const [categories, setCategories] = useState<CategorySummary[]>([]);
  const [coverageSummary, setCoverageSummary] = useState<CoverageSummary | null>(null);
  const [samples, setSamples] = useState<SampleModelItem[]>([]);
  const [selectedOpType, setSelectedOpType] = useState<string>("DepthToSpace");
  const [favorites, setFavorites] = useState<string[]>(() => {
    try {
      return JSON.parse(localStorage.getItem("oxlab_favs") || "[\"DepthToSpace\", \"Conv\", \"ConvTranspose\"]");
    } catch {
      return ["DepthToSpace", "Conv", "ConvTranspose"];
    }
  });
  const [recents, setRecents] = useState<string[]>(() => {
    try {
      return JSON.parse(localStorage.getItem("oxlab_recents") || "[\"DepthToSpace\"]");
    } catch {
      return ["DepthToSpace"];
    }
  });

  // Lab simulation & playback state (shared across learn & model modes)
  const [simulation, setSimulation] = useState<SimulationResult | null>(null);
  const [docOperator, setDocOperator] = useState<CatalogOperator | null>(null);
  const [currentStep, setCurrentStep] = useState<number>(0);
  const [playing, setPlaying] = useState<boolean>(false);
  const [speed, setSpeed] = useState<number>(() => loadSavedSpeed());
  const [loopEnabled, setLoopEnabled] = useState<boolean>(() => loadSavedLoop());
  const [loopTick, setLoopTick] = useState<number>(0);

  // Canvas & Right Panel layout
  const [learnZoom, setLearnZoom] = useState<number>(1);
  const [modelActionTick, setModelActionTick] = useState<{ type: "zoom_in" | "zoom_out" | "fit" | "reset_zoom" | null; seq: number }>({
    type: null,
    seq: 0,
  });
  const [labWidth, setLabWidth] = useState<number>(520);
  const [labCollapsed, setLabCollapsed] = useState<boolean>(false);
  const [labFullscreen, setLabFullscreen] = useState<boolean>(false);
  const [searchOpen, setSearchOpen] = useState<boolean>(false);

  // Model Inspector state
  const [modelSummary, setModelSummary] = useState<ModelSummary | null>(null);
  const [graphPayload, setGraphPayload] = useState<GraphPayload | null>(null);
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);
  const [nodeDetail, setNodeDetail] = useState<NodeDetailDTO | null>(null);
  const [teachingAdaptation, setTeachingAdaptation] = useState<TeachingAdaptationDTO | null>(null);
  const [hideConstants, setHideConstants] = useState<boolean>(false);
  const [graphViewMode, setGraphViewMode] = useState<GraphViewMode>("full");
  const [hops, setHops] = useState<number>(3);
  const [focusNodeTick, setFocusNodeTick] = useState<number>(0);
  const [selectedTensor, setSelectedTensor] = useState<TensorDetailDTO | null>(null);
  const [netronPrefs, setNetronPrefs] = useState<Omit<NetronDisplayOptions, "theme">>({
    weights: true,
    attributes: false,
    names: false,
    showShapes: true,
    showMinimap: true,
  });
  const [modelSearchQuery, setModelSearchQuery] = useState<string>("");
  const [modelSearchHits, setModelSearchHits] = useState<NodeSearchHit[]>([]);
  const [activeHitIdx, setActiveHitIdx] = useState<number>(0);

  // Global error / drag-drop / loading modal
  const [appError, setAppError] = useState<string | null>(null);
  const [draggingFile, setDraggingFile] = useState<boolean>(false);
  const [loadingState, setLoadingState] = useState<LoadingState | null>(null);
  const [openPickerSeq, setOpenPickerSeq] = useState<number>(0);
  const dragDepthRef = useRef<number>(0);
  const uploadAbortRef = useRef<AbortController | null>(null);
  const resizingRef = useRef<boolean>(false);

  // Refs for lossless language switching without resetting playback/selection/inputs
  const prevLangRef = useRef<string>(lang);
  const simulationRef = useRef<SimulationResult | null>(simulation);
  const docOperatorRef = useRef<CatalogOperator | null>(docOperator);
  const modelSummaryRef = useRef<ModelSummary | null>(modelSummary);
  const selectedNodeIdRef = useRef<string | null>(selectedNodeId);
  const hopsRef = useRef<number>(hops);
  const hideConstantsRef = useRef<boolean>(hideConstants);
  const graphViewModeRef = useRef<GraphViewMode>(graphViewMode);
  const playingRef = useRef<boolean>(playing);
  const loopEnabledRef = useRef<boolean>(loopEnabled);
  const searchOpenRef = useRef<boolean>(searchOpen);
  const selectedTensorRef = useRef<TensorDetailDTO | null>(selectedTensor);
  const opRequestSeqRef = useRef<number>(0);
  simulationRef.current = simulation;
  docOperatorRef.current = docOperator;
  modelSummaryRef.current = modelSummary;
  selectedNodeIdRef.current = selectedNodeId;
  hopsRef.current = hops;
  hideConstantsRef.current = hideConstants;
  graphViewModeRef.current = graphViewMode;
  playingRef.current = playing;
  loopEnabledRef.current = loopEnabled;
  searchOpenRef.current = searchOpen;
  selectedTensorRef.current = selectedTensor;

  // Persist speed & sync CSS transition duration
  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_SPEED_KEY, String(speed));
    } catch {
      // ignore
    }
    document.documentElement.style.setProperty("--anim-duration", `${getAnimDurationMs(speed)}ms`);
  }, [speed]);

  // Persist loop preference
  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_LOOP_KEY, String(loopEnabled));
    } catch {
      // ignore
    }
  }, [loopEnabled]);

  // Apply theme
  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("oxlab_theme", theme);
  }, [theme]);

  const recordRecent = useCallback((opType: string) => {
    setRecents((prev) => {
      const next = [opType, ...prev.filter((x) => x !== opType)].slice(0, 12);
      localStorage.setItem("oxlab_recents", JSON.stringify(next));
      return next;
    });
  }, []);

  const loadLearnOperator = useCallback(
    async (opType: string, presetId?: string, statusHint?: string) => {
      const reqId = ++opRequestSeqRef.current;
      const shouldAutoResume = playingRef.current && loopEnabledRef.current;
      setAppError(null);
      setSelectedOpType(opType);
      recordRecent(opType);
      setPlaying(false);
      setCurrentStep(0);

      if (statusHint === "doc_only") {
        setSimulation(null);
        try {
          const detail = await api.getOperatorSchema(opType);
          if (opRequestSeqRef.current !== reqId) return;
          setDocOperator(detail);
        } catch (err) {
          if (opRequestSeqRef.current !== reqId) return;
          setAppError(err instanceof Error ? err.message : String(err));
        }
        return;
      }

      try {
        const sim = await api.getDefaultSimulation(opType, presetId);
        if (opRequestSeqRef.current !== reqId) return;
        setSimulation(sim);
        setDocOperator(null);
        if (shouldAutoResume && sim.valid && sim.steps.length > 0) {
          setCurrentStep(0);
          setLoopTick((k) => k + 1);
          setPlaying(true);
        }
      } catch {
        if (opRequestSeqRef.current !== reqId) return;
        setSimulation(null);
        try {
          const detail = await api.getOperatorSchema(opType);
          if (opRequestSeqRef.current !== reqId) return;
          setDocOperator(detail);
        } catch (err) {
          if (opRequestSeqRef.current !== reqId) return;
          setAppError(err instanceof Error ? err.message : String(err));
        }
      }
    },
    [recordRecent]
  );

  // Initial boot: catalog, samples, default DepthToSpace, optional ?open_model=...
  useEffect(() => {
    api
      .getCatalog({ lang })
      .then((res) => {
        setOperators(res.operators);
        setCategories(res.categories);
        if (res.coverage_summary) setCoverageSummary(res.coverage_summary);
      })
      .catch((err) => setAppError(err instanceof Error ? err.message : String(err)));

    api
      .listSamples()
      .then((res) => setSamples(res.samples))
      .catch(() => {});

    loadLearnOperator("DepthToSpace", "dcr_4x2x2", "demo");

    const params = new URLSearchParams(window.location.search);
    const openModelPath = params.get("open_model");
    if (openModelPath) {
      const controller = new AbortController();
      uploadAbortRef.current = controller;
      setLoadingState({ fileName: openModelPath.split(/[/\\]/).pop() || openModelPath, stage: "parse", pct: 60 });
      api
        .openLocalModelPath(openModelPath, lang, controller.signal)
        .then(async (summary) => {
          setLoadingState((st) => (st ? { ...st, stage: "layout", pct: 90 } : st));
          await activateModel(summary);
        })
        .catch((err) => {
          if (err instanceof DOMException && err.name === "AbortError") {
            setAppError(t("errLoadCancelled"));
          } else {
            setAppError(err instanceof Error ? err.message : String(err));
          }
        })
        .finally(() => {
          uploadAbortRef.current = null;
          setLoadingState(null);
        });
    }
  }, []);

  // Re-localize all loaded data smoothly on language switch without losing model, node, inputs, or step
  useEffect(() => {
    if (prevLangRef.current === lang) return;
    prevLangRef.current = lang;

    api
      .getCatalog({ lang })
      .then((res) => {
        setOperators(res.operators);
        setCategories(res.categories);
        if (res.coverage_summary) setCoverageSummary(res.coverage_summary);
      })
      .catch(() => {});

    const curSim = simulationRef.current;
    const curDoc = docOperatorRef.current;
    if (curSim) {
      api
        .simulateOperator(
          {
            op_type: curSim.op_type,
            preset_id: curSim.preset_id,
            opset: curSim.opset,
            attrs: curSim.attrs,
            inputs: curSim.inputs,
          },
          lang
        )
        .then((nextSim) => setSimulation(nextSim))
        .catch(() => {});
    } else if (curDoc) {
      api
        .getOperatorSchema(curDoc.op_type, curDoc.domain, curDoc.since_version, lang)
        .then((detail) => setDocOperator(detail))
        .catch(() => {});
    }

    const curModel = modelSummaryRef.current;
    const curNodeId = selectedNodeIdRef.current;
    if (curModel) {
      api
        .getModelSummary(curModel.model_id, lang)
        .then((sum) => setModelSummary(sum))
        .catch(() => {});
      api
        .getModelGraph(curModel.model_id, {
          center_node_id: curNodeId || undefined,
          hops: hopsRef.current,
          hide_constants: hideConstantsRef.current,
          view_mode: graphViewModeRef.current,
          lang,
        })
        .then((gp) => setGraphPayload(gp))
        .catch(() => {});
      if (curNodeId) {
        api
          .teachModelNode(curModel.model_id, curNodeId, lang)
          .then((res) => {
            setNodeDetail(res.node_detail);
            setTeachingAdaptation(res.teaching);
          })
          .catch(() => {});
      }
      if (selectedTensorRef.current) {
        api
          .getTensorDetail(curModel.model_id, selectedTensorRef.current.name, lang)
          .then((td) => setSelectedTensor(td))
          .catch(() => {});
      }
    }
  }, [lang]);

  const selectModelNode = useCallback(
    async (modelId: string, nodeId: string, recenterInNeighborhood = false, panToNode = true) => {
      const reqId = ++opRequestSeqRef.current;
      const shouldAutoResume = playingRef.current && loopEnabledRef.current;
      setSelectedNodeId(nodeId);
      setSelectedTensor(null);
      if (panToNode) {
        setFocusNodeTick((n) => n + 1);
      }
      setPlaying(false);
      setCurrentStep(0);
      try {
        if (recenterInNeighborhood && graphViewModeRef.current === "neighborhood") {
          const gp = await api.getModelGraph(modelId, {
            center_node_id: nodeId,
            hops,
            hide_constants: hideConstants,
            view_mode: "neighborhood",
          });
          if (opRequestSeqRef.current !== reqId) return;
          setGraphPayload(gp);
        }
        const res = await api.teachModelNode(modelId, nodeId);
        if (opRequestSeqRef.current !== reqId) return;
        setNodeDetail(res.node_detail);
        setTeachingAdaptation(res.teaching);
        if (res.teaching.simulation) {
          const sim = res.teaching.simulation;
          setSimulation(sim);
          setDocOperator(null);
          if (shouldAutoResume && sim.valid && sim.steps.length > 0) {
            setCurrentStep(0);
            setLoopTick((k) => k + 1);
            setPlaying(true);
          }
        } else {
          setSimulation(null);
          try {
            const detail = await api.getOperatorSchema(res.node_detail.op_type, res.node_detail.domain, res.node_detail.opset);
            if (opRequestSeqRef.current !== reqId) return;
            setDocOperator(detail);
          } catch {
            if (opRequestSeqRef.current !== reqId) return;
            setDocOperator(null);
          }
        }
      } catch (err) {
        if (opRequestSeqRef.current !== reqId) return;
        setAppError(err instanceof Error ? err.message : String(err));
      }
    },
    [hops, hideConstants]
  );

  const activateModel = useCallback(
    async (summary: ModelSummary) => {
      const prev = modelSummaryRef.current;
      if (prev && prev.model_id !== summary.model_id) {
        api.closeModel(prev.model_id);
      }
      setAppError(null);
      setSelectedTensor(null);
      setModelSummary(summary);
      setMode("model");
      setLeftTab("model");
      setModelSearchQuery("");
      setModelSearchHits([]);
      setActiveHitIdx(0);
      try {
        const gp = await api.getModelGraph(summary.model_id, {
          hops,
          hide_constants: hideConstants,
          view_mode: graphViewModeRef.current,
        });
        setGraphPayload(gp);
        const firstCompute = gp.nodes.find((n) => !n.is_io);
        if (firstCompute) {
          // Do not scroll away from model input on initial load; Netron centers on inputs automatically
          await selectModelNode(summary.model_id, firstCompute.node_id, false, false);
        } else {
          setSelectedNodeId(null);
          setNodeDetail(null);
          setTeachingAdaptation(null);
        }
      } catch (err) {
        setAppError(err instanceof Error ? err.message : String(err));
      }
    },
    [hops, hideConstants, selectModelNode]
  );

  // Refresh graph when view mode, hideConstants, or hops change (preserving selectedNodeId & teaching panel)
  useEffect(() => {
    if (!modelSummary) return;
    api
      .getModelGraph(modelSummary.model_id, {
        center_node_id: selectedNodeId || undefined,
        hops,
        hide_constants: hideConstants,
        view_mode: graphViewMode,
      })
      .then((gp) => setGraphPayload(gp))
      .catch(() => {});
  }, [graphViewMode, hideConstants, hops]);

  // Model search effect: highlight & focus match without cropping Full Graph
  useEffect(() => {
    if (!modelSummary) return;
    const q = modelSearchQuery.trim();
    if (!q) {
      setModelSearchHits([]);
      setActiveHitIdx(0);
      return;
    }
    const timer = setTimeout(() => {
      api
        .searchModelNodes(modelSummary.model_id, q)
        .then((res) => {
          setModelSearchHits(res.hits);
          setActiveHitIdx(0);
          if (res.hits.length > 0) {
            const firstId = res.hits[0].node_id;
            const visible = graphPayload?.nodes.some((n) => n.node_id === firstId);
            selectModelNode(modelSummary.model_id, firstId, graphViewModeRef.current === "neighborhood" && !visible);
          }
        })
        .catch(() => {});
    }, 150);
    return () => clearTimeout(timer);
  }, [modelSearchQuery, modelSummary]);

  const handleStepHit = (delta: number) => {
    if (!modelSummary || modelSearchHits.length === 0) return;
    const nextIdx = (activeHitIdx + delta + modelSearchHits.length) % modelSearchHits.length;
    setActiveHitIdx(nextIdx);
    const targetId = modelSearchHits[nextIdx].node_id;
    const visible = graphPayload?.nodes.some((n) => n.node_id === targetId);
    selectModelNode(modelSummary.model_id, targetId, graphViewMode === "neighborhood" && !visible);
  };

  // Unified single-timeout playback scheduler (loop dwell + real-time speed updates + clean cleanup)
  useEffect(() => {
    if (!playing || !simulation?.valid || simulation.steps.length === 0) return;

    const total = simulation.steps.length;
    if (currentStep >= total - 1) {
      if (!loopEnabled) {
        setPlaying(false);
        return;
      }
      const dwellTimer = window.setTimeout(() => {
        setCurrentStep(0);
        setLoopTick((k) => k + 1);
      }, LOOP_END_DWELL_MS);
      return () => window.clearTimeout(dwellTimer);
    }

    const stepTimer = window.setTimeout(() => {
      setCurrentStep((prev) => Math.min(total - 1, prev + 1));
    }, getStepIntervalMs(speed));
    return () => window.clearTimeout(stepTimer);
  }, [playing, currentStep, loopTick, speed, loopEnabled, simulation]);

  const dispatchShortcut = useCallback(
    (e: { key: string; code: string; ctrlKey: boolean; metaKey: boolean; altKey: boolean; preventDefault?: () => void }) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault?.();
        setSearchOpen((v) => !v);
        return;
      }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "o") {
        e.preventDefault?.();
        setOpenPickerSeq((n) => n + 1);
        return;
      }
      if (searchOpenRef.current) return;
      if (e.ctrlKey || e.metaKey || e.altKey) return;

      if (e.code === "Space" && simulation?.valid && simulation.steps.length > 0) {
        e.preventDefault?.();
        if (playing) {
          setPlaying(false);
        } else {
          if (currentStep >= simulation.steps.length - 1) {
            setCurrentStep(0);
            setLoopTick((k) => k + 1);
          }
          setPlaying(true);
        }
      } else if (e.key === "ArrowRight" && simulation?.valid && simulation.steps.length > 0) {
        e.preventDefault?.();
        setPlaying(false);
        setCurrentStep((s) => Math.min(simulation.steps.length - 1, s + 1));
      } else if (e.key === "ArrowLeft" && simulation?.valid && simulation.steps.length > 0) {
        e.preventDefault?.();
        setPlaying(false);
        setCurrentStep((s) => Math.max(0, s - 1));
      } else if (e.key === "ArrowUp") {
        e.preventDefault?.();
        setSpeed((s) => stepSpeedUp(s));
      } else if (e.key === "ArrowDown") {
        e.preventDefault?.();
        setSpeed((s) => stepSpeedDown(s));
      } else if (e.key.toLowerCase() === "r" && simulation?.valid && simulation.steps.length > 0) {
        e.preventDefault?.();
        setCurrentStep(0);
        setLoopTick((k) => k + 1);
        setPlaying(true);
      } else if (e.key.toLowerCase() === "l") {
        e.preventDefault?.();
        setLoopEnabled((v) => !v);
      }
    },
    [simulation, currentStep, playing]
  );

  // Global keyboard shortcuts
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && (e.key.toLowerCase() === "k" || e.key.toLowerCase() === "o")) {
        dispatchShortcut(e);
        return;
      }
      const el = e.target as HTMLElement | null;
      const tag = el?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || el?.isContentEditable) return;
      dispatchShortcut(e);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [dispatchShortcut]);

  // Drag-resize right sidebar
  useEffect(() => {
    const onMove = (e: MouseEvent) => {
      if (!resizingRef.current) return;
      const w = Math.min(Math.max(window.innerWidth - e.clientX, 340), Math.floor(window.innerWidth * 0.72));
      setLabWidth(w);
    };
    const onUp = () => {
      resizingRef.current = false;
    };
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
    return () => {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    };
  }, []);

  const handleUploadFiles = useCallback(
    async (files: FileList | File[]) => {
      const list = Array.from(files);
      if (list.length === 0) return;
      const onnxFile = list.find((f) => f.name.toLowerCase().endsWith(".onnx"));
      if (!onnxFile) {
        setAppError(t("errNoOnnxInDrop"));
        return;
      }
      uploadAbortRef.current?.abort();
      const controller = new AbortController();
      uploadAbortRef.current = controller;
      setAppError(null);
      setLoadingState({ fileName: onnxFile.name, stage: "upload", pct: 0 });
      try {
        const summary = await api.uploadModelWithProgress(list, {
          lang,
          signal: controller.signal,
          onProgress: (pct) => {
            setLoadingState((st) => (st ? { ...st, pct } : st));
          },
          onServerParsing: () => {
            setLoadingState((st) => (st ? { ...st, stage: "parse", pct: 100 } : st));
          },
        });
        setLoadingState((st) => (st ? { ...st, stage: "layout", pct: 100 } : st));
        await activateModel(summary);
      } catch (err) {
        if (err instanceof DOMException && err.name === "AbortError") {
          setAppError(t("errLoadCancelled"));
        } else {
          setAppError(err instanceof Error ? err.message : String(err));
        }
      } finally {
        if (uploadAbortRef.current === controller) {
          uploadAbortRef.current = null;
        }
        setLoadingState(null);
      }
    },
    [activateModel, lang, t]
  );

  // Whole-window file drag-and-drop listeners (Netron-style)
  useEffect(() => {
    const hasFiles = (e: DragEvent) =>
      Boolean(e.dataTransfer && Array.from(e.dataTransfer.types || []).includes("Files"));

    const onDragEnter = (e: DragEvent) => {
      if (!hasFiles(e)) return;
      e.preventDefault();
      dragDepthRef.current += 1;
      setDraggingFile(true);
    };
    const onDragOver = (e: DragEvent) => {
      if (!hasFiles(e)) return;
      e.preventDefault();
      if (e.dataTransfer) e.dataTransfer.dropEffect = "copy";
    };
    const onDragLeave = (e: DragEvent) => {
      if (!hasFiles(e)) return;
      e.preventDefault();
      dragDepthRef.current = Math.max(0, dragDepthRef.current - 1);
      if (dragDepthRef.current === 0) {
        setDraggingFile(false);
      }
    };
    const onDrop = (e: DragEvent) => {
      if (!hasFiles(e)) return;
      e.preventDefault();
      dragDepthRef.current = 0;
      setDraggingFile(false);
      if (e.dataTransfer?.files && e.dataTransfer.files.length > 0) {
        handleUploadFiles(e.dataTransfer.files);
      }
    };

    window.addEventListener("dragenter", onDragEnter);
    window.addEventListener("dragover", onDragOver);
    window.addEventListener("dragleave", onDragLeave);
    window.addEventListener("drop", onDrop);
    return () => {
      window.removeEventListener("dragenter", onDragEnter);
      window.removeEventListener("dragover", onDragOver);
      window.removeEventListener("dragleave", onDragLeave);
      window.removeEventListener("drop", onDrop);
    };
  }, [handleUploadFiles]);

  const handleOpenSample = async (name: string) => {
    setAppError(null);
    try {
      const summary = await api.openSampleModel(name);
      await activateModel(summary);
    } catch (err) {
      setAppError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleSimulate = async (payload: {
    op_type: string;
    preset_id?: string | null;
    opset?: number;
    attrs: Record<string, unknown>;
    inputs: TensorData[];
  }) => {
    setPlaying(false);
    setCurrentStep(0);
    try {
      const res = await api.simulateOperator(payload);
      setSimulation(res);
    } catch (err) {
      setAppError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleInferShapes = async (overrides: Record<string, number[]>) => {
    if (!modelSummary) return;
    try {
      const res = await api.inferModelShapes(modelSummary.model_id, overrides);
      setModelSummary(res.summary);
      const gp = await api.getModelGraph(modelSummary.model_id, {
        center_node_id: selectedNodeId || undefined,
        hops,
        hide_constants: hideConstants,
        view_mode: graphViewMode,
      });
      setGraphPayload(gp);
      if (selectedNodeId) {
        await selectModelNode(modelSummary.model_id, selectedNodeId, false);
      }
      if (!res.ok) setAppError(res.message_zh);
    } catch (err) {
      setAppError(err instanceof Error ? err.message : String(err));
    }
  };

  const toggleFavorite = (opType: string) => {
    setFavorites((prev) => {
      const next = prev.includes(opType) ? prev.filter((x) => x !== opType) : [...prev, opType];
      localStorage.setItem("oxlab_favs", JSON.stringify(next));
      return next;
    });
  };

  return (
    <div className="app-shell">
      <TopBar
        mode={mode}
        onModeChange={(m) => {
          setMode(m);
          setLeftTab(m === "model" ? "model" : "catalog");
          if (m === "learn" && !simulation) {
            loadLearnOperator(selectedOpType, undefined, "demo");
          }
        }}
        hasModel={Boolean(modelSummary)}
        samples={samples}
        openPickerSeq={openPickerSeq}
        onUploadFiles={handleUploadFiles}
        onOpenSample={handleOpenSample}
        onOpenGlobalSearch={() => setSearchOpen(true)}
        onZoomIn={() => {
          if (mode === "learn") setLearnZoom((z) => Math.min(1.6, Number((z + 0.1).toFixed(2))));
          else setModelActionTick((t) => ({ type: "zoom_in", seq: t.seq + 1 }));
        }}
        onZoomOut={() => {
          if (mode === "learn") setLearnZoom((z) => Math.max(0.6, Number((z - 0.1).toFixed(2))));
          else setModelActionTick((t) => ({ type: "zoom_out", seq: t.seq + 1 }));
        }}
        onFitView={() => {
          if (mode === "learn") setLearnZoom(1);
          else setModelActionTick((t) => ({ type: "fit", seq: t.seq + 1 }));
        }}
        onResetAll={() => {
          if (mode === "learn") {
            setLearnZoom(1);
            loadLearnOperator(selectedOpType);
          } else if (modelSummary && selectedNodeId) {
            if (graphViewMode === "full") {
              setModelActionTick((t) => ({ type: "fit", seq: t.seq + 1 }));
            } else {
              selectModelNode(modelSummary.model_id, selectedNodeId, true);
            }
          }
        }}
        theme={theme}
        onToggleTheme={() => setTheme((t) => (t === "light" ? "dark" : "light"))}
      />

      {appError && (
        <div className="error-banner" style={{ margin: "6px 12px 0", display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <span>{appError}</span>
          <button className="btn" style={{ height: 22, fontSize: 11 }} onClick={() => setAppError(null)}>
            {t("closeBtn")}
          </button>
        </div>
      )}

      <div className="workspace">
        <LeftSidebar
          activeTab={leftTab}
          onTabChange={setLeftTab}
          operators={operators}
          categories={categories}
          coverageSummary={coverageSummary}
          selectedOpType={selectedOpType}
          onSelectOperator={(op) => {
            setMode("learn");
            loadLearnOperator(op.op_type, undefined, op.support_status);
          }}
          favorites={favorites}
          onToggleFavorite={toggleFavorite}
          recents={recents}
          modelSummary={modelSummary}
          onFilterModelOpType={(opType) => {
            setMode("model");
            setModelSearchQuery(opType);
          }}
          modelHits={modelSearchHits}
          selectedNodeId={selectedNodeId}
          onSelectModelNode={(nid) => {
            if (!modelSummary) return;
            setMode("model");
            const visible = graphPayload?.nodes.some((n) => n.node_id === nid);
            selectModelNode(modelSummary.model_id, nid, graphViewMode === "neighborhood" && !visible);
          }}
        />

        {mode === "learn" ? (
          <LearningFlowCanvas
            simulation={simulation}
            docOperator={docOperator}
            zoom={learnZoom}
            currentStepIdx={currentStep}
          />
        ) : (
          <ModelGraphCanvas
            graph={graphPayload}
            filename={modelSummary?.filename || "model.onnx"}
            graphViewMode={graphViewMode}
            onChangeGraphViewMode={setGraphViewMode}
            selectedNodeId={selectedNodeId}
            focusNodeTick={focusNodeTick}
            onSelectNode={(nid, fromViewerClick = false) => {
              if (!modelSummary) return;
              // Clicking a node in Full Graph highlights without jumping viewport;
              // clicking outside/sidebar/search pans cleanly.
              selectModelNode(
                modelSummary.model_id,
                nid,
                graphViewMode === "neighborhood" && !fromViewerClick,
                !fromViewerClick
              );
            }}
            onSelectTensor={(tensorName) => {
              if (!modelSummary) return;
              api
                .getTensorDetail(modelSummary.model_id, tensorName, lang)
                .then((td) => setSelectedTensor(td))
                .catch(() => {});
            }}
            selectedTensor={selectedTensor}
            onClearSelectedTensor={() => setSelectedTensor(null)}
            searchQuery={modelSearchQuery}
            onSearchQueryChange={setModelSearchQuery}
            searchHits={modelSearchHits}
            activeHitIndex={activeHitIdx}
            onStepHit={handleStepHit}
            hideConstants={hideConstants}
            onToggleHideConstants={() => setHideConstants((v) => !v)}
            hops={hops}
            onChangeHops={setHops}
            onResetGraphCenter={() => {
              if (!modelSummary) return;
              api.getModelGraph(modelSummary.model_id, { hops, hide_constants: hideConstants, view_mode: graphViewMode }).then(setGraphPayload);
            }}
            displayOptions={{ ...netronPrefs, theme }}
            onChangeDisplayOptions={(patch) => setNetronPrefs((p) => ({ ...p, ...patch }))}
            externalActionTick={modelActionTick}
            onViewerShortcut={(ev: NetronShortcutEvent) => dispatchShortcut(ev)}
            onViewerError={(msg) => setAppError(msg)}
          />
        )}

        {!labCollapsed && !labFullscreen && (
          <div
            className="right-resizer"
            title={t("resizeLabTip")}
            onMouseDown={() => {
              resizingRef.current = true;
            }}
          />
        )}

        <OperatorLabPanel
          mode={mode}
          width={labWidth}
          collapsed={labCollapsed}
          fullscreen={labFullscreen}
          onToggleCollapse={() => setLabCollapsed((c) => !c)}
          onToggleFullscreen={() => setLabFullscreen((f) => !f)}
          simulation={simulation}
          docOperator={docOperator}
          nodeDetail={mode === "model" ? nodeDetail : null}
          teachingAdaptation={mode === "model" ? teachingAdaptation : null}
          modelSummary={modelSummary}
          currentStep={currentStep}
          playing={playing}
          speed={speed}
          loopEnabled={loopEnabled}
          loopTick={loopTick}
          onTogglePlay={() => {
            if (!simulation?.valid || simulation.steps.length === 0) return;
            if (!playing && currentStep >= simulation.steps.length - 1) {
              setCurrentStep(0);
              setLoopTick((k) => k + 1);
            }
            setPlaying((p) => !p);
          }}
          onToggleLoop={() => setLoopEnabled((v) => !v)}
          onPrev={() => {
            setPlaying(false);
            setCurrentStep((s) => Math.max(0, s - 1));
          }}
          onNext={() => {
            if (!simulation) return;
            setPlaying(false);
            setCurrentStep((s) => Math.min(simulation.steps.length - 1, s + 1));
          }}
          onScrub={(idx) => {
            setPlaying(false);
            setCurrentStep(idx);
          }}
          onReplay={() => {
            setCurrentStep(0);
            setLoopTick((k) => k + 1);
            setPlaying(true);
          }}
          onChangeSpeed={setSpeed}
          onSimulate={handleSimulate}
          onSelectPreset={(presetId) => loadLearnOperator(simulation?.op_type || selectedOpType, presetId)}
          onResetDefault={() => loadLearnOperator(simulation?.op_type || selectedOpType)}
          onResetNodeTeaching={() => {
            if (modelSummary && selectedNodeId) {
              selectModelNode(modelSummary.model_id, selectedNodeId, false);
            }
          }}
          onInferShapes={handleInferShapes}
          onJumpToNode={(nid) => {
            if (!modelSummary) return;
            const visible = graphPayload?.nodes.some((n) => n.node_id === nid);
            selectModelNode(modelSummary.model_id, nid, graphViewMode === "neighborhood" && !visible);
          }}
        />
      </div>

      <GlobalSearchModal
        open={searchOpen}
        onClose={() => setSearchOpen(false)}
        categories={categories}
        onSelectOperator={(op) => {
          setMode("learn");
          setLeftTab("catalog");
          loadLearnOperator(op.op_type, undefined, op.support_status);
        }}
      />

      {draggingFile && (
        <div className="drop-overlay" data-testid="drop-overlay">
          <div className="drop-card" style={{ textAlign: "center" }}>
            <div style={{ fontSize: 16, fontWeight: 700, marginBottom: 6 }}>{t("dropTitle")}</div>
            <div style={{ fontSize: 12.5, fontWeight: 400, color: "var(--text-secondary)" }}>
              {t("dropSubtitle")}
            </div>
          </div>
        </div>
      )}

      {loadingState && (
        <div
          data-testid="loading-model-modal"
          style={{
            position: "fixed",
            inset: 0,
            background: "rgba(15, 23, 42, 0.35)",
            zIndex: 90,
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
          }}
        >
          <div className="card" style={{ width: 380, maxWidth: "90vw", padding: 18, display: "flex", flexDirection: "column", gap: 10 }}>
            <div style={{ fontWeight: 700, fontSize: 14 }}>{t("loadingModelTitle")}</div>
            <div className="mono" style={{ fontSize: 12, color: "var(--text-secondary)", wordBreak: "break-all" }}>
              {loadingState.fileName}
            </div>
            <div style={{ height: 8, background: "var(--bg-subtle)", borderRadius: 4, overflow: "hidden", border: "1px solid var(--border-hairline)" }}>
              <div
                style={{
                  width: `${loadingState.pct}%`,
                  height: "100%",
                  background: "var(--accent)",
                  transition: "width 120ms ease",
                }}
              />
            </div>
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", fontSize: 12 }}>
              <span style={{ color: "var(--text-secondary)" }}>
                {loadingState.stage === "upload"
                  ? t("loadingStageUpload", { pct: loadingState.pct })
                  : loadingState.stage === "parse"
                  ? t("loadingStageParse")
                  : t("loadingStageLayout")}
              </span>
              <button
                className="btn"
                style={{ height: 26, fontSize: 11.5 }}
                onClick={() => uploadAbortRef.current?.abort()}
              >
                {t("cancelLoad")}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

export default App;
