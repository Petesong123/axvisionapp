"use strict";

const statusBanner = document.querySelector("#app-status");
const fileInput = document.querySelector("#image-file");
const sampleSelect = document.querySelector("#sample-select");
const preview = document.querySelector("#image-preview");
const emptyPreview = document.querySelector("#empty-preview");
const predictButton = document.querySelector("#predict-button");
const inspectionError = document.querySelector("#inspection-error");
const resultPanel = document.querySelector("#result-panel");
const cameraBox = document.querySelector("#camera-box");
const video = document.querySelector("#camera-video");
const cameraOpen = document.querySelector("#camera-open");
const cameraClose = document.querySelector("#camera-close");
const cameraCapture = document.querySelector("#camera-capture");
const productName = document.querySelector("#product-name");
const productNote = document.querySelector("#product-note");
const geminiKey = document.querySelector("#gemini-key");
const createDraftButton = document.querySelector("#create-draft");
const clearKeyButton = document.querySelector("#clear-key");
const draftText = document.querySelector("#draft-text");
const draftStatus = document.querySelector("#draft-status");
const reportError = document.querySelector("#report-error");
const reviewConfirmation = document.querySelector("#review-confirmation");
const downloadDocxButton = document.querySelector("#download-docx");

let mediaStream = null;
let selectedFile = null;
let capturedBlob = null;
let currentResult = null;
let reportSource = null;
let previewObjectUrl = null;
let cameraRequestId = 0;
let pageIsLeaving = false;

function showError(element, message) {
  element.textContent = message;
  element.hidden = false;
}

function clearError(element) {
  element.textContent = "";
  element.hidden = true;
}

function setPreview(url) {
  if (previewObjectUrl) {
    URL.revokeObjectURL(previewObjectUrl);
    previewObjectUrl = null;
  }
  if (url.startsWith("blob:")) {
    previewObjectUrl = url;
  }
  preview.src = url;
  preview.hidden = false;
  emptyPreview.hidden = true;
}

function clearCurrentResult() {
  currentResult = null;
  resultPanel.hidden = true;
  createDraftButton.disabled = true;
  draftText.value = "";
  draftText.disabled = true;
  reviewConfirmation.checked = false;
  reviewConfirmation.disabled = true;
  downloadDocxButton.disabled = true;
  reportSource = null;
  draftStatus.textContent = "";
  clearError(reportError);
}

function refreshPredictButton() {
  predictButton.disabled = !sampleSelect.value && !selectedFile && !capturedBlob;
}

async function responseJson(response) {
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(payload.detail || `요청에 실패했습니다 (${response.status}).`);
  }
  return payload;
}

async function loadStatus() {
  try {
    const response = await fetch("/api/health");
    const payload = await responseJson(response);
    if (payload.ready) {
      statusBanner.textContent = `모델 준비 완료 · ${payload.model_version}`;
      statusBanner.classList.add("ready");
    } else {
      statusBanner.textContent = `모델 준비 필요 · ${payload.message || "학습 모델을 찾을 수 없습니다."}`;
      statusBanner.classList.add("not-ready");
    }
  } catch (error) {
    statusBanner.textContent = `서버 연결 실패 · ${error.message}`;
    statusBanner.classList.add("not-ready");
  }
}

async function loadSamples() {
  try {
    const response = await fetch("/api/samples");
    const payload = await responseJson(response);
    for (const sample of payload.samples) {
      const option = document.createElement("option");
      option.value = sample.id;
      option.textContent = sample.name;
      sampleSelect.append(option);
    }
  } catch (error) {
    showError(inspectionError, `시험 샘플을 불러오지 못했습니다: ${error.message}`);
  }
}

function stopCamera() {
  cameraRequestId += 1;
  if (mediaStream) {
    for (const track of mediaStream.getTracks()) {
      track.stop();
    }
    mediaStream = null;
  }
  video.srcObject = null;
  cameraBox.hidden = true;
  cameraOpen.disabled = false;
  cameraClose.disabled = true;
}

async function openCamera() {
  clearError(inspectionError);
  if (!navigator.mediaDevices?.getUserMedia) {
    showError(inspectionError, "이 브라우저에서는 카메라를 사용할 수 없습니다. HTTPS 또는 localhost인지 확인하세요.");
    return;
  }
  stopCamera();
  const requestId = ++cameraRequestId;
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: "environment" } },
      audio: false,
    });
    if (requestId !== cameraRequestId || pageIsLeaving) {
      for (const track of stream.getTracks()) {
        track.stop();
      }
      return;
    }
    mediaStream = stream;
    for (const track of stream.getTracks()) {
      track.addEventListener("ended", () => {
        if (mediaStream === stream) {
          stopCamera();
        }
      });
    }
    video.srcObject = stream;
    await video.play();
    if (requestId !== cameraRequestId || pageIsLeaving) {
      stopCamera();
      return;
    }
    cameraBox.hidden = false;
    cameraOpen.disabled = true;
    cameraClose.disabled = false;
  } catch (error) {
    if (requestId !== cameraRequestId || pageIsLeaving) {
      return;
    }
    stopCamera();
    showError(inspectionError, `카메라를 열지 못했습니다: ${error.message}`);
  }
}

function selectSample(sampleId) {
  selectedFile = null;
  capturedBlob = null;
  fileInput.value = "";
  clearCurrentResult();
  clearError(inspectionError);
  if (sampleId) {
    setPreview(`/api/samples/${encodeURIComponent(sampleId)}/image`);
  } else {
    preview.removeAttribute("src");
    preview.hidden = true;
    emptyPreview.hidden = false;
  }
  refreshPredictButton();
}

async function runPrediction(blob = null) {
  clearError(inspectionError);
  clearCurrentResult();
  const form = new FormData();
  if (sampleSelect.value && !blob) {
    form.append("sample_id", sampleSelect.value);
  } else {
    const image = blob || selectedFile || capturedBlob;
    if (!image) {
      showError(inspectionError, "먼저 사진을 선택하세요.");
      return;
    }
    form.append("file", image, "inspection.jpg");
  }

  predictButton.disabled = true;
  predictButton.textContent = "검사 중…";
  try {
    const response = await fetch("/api/predict", { method: "POST", body: form });
    const payload = await responseJson(response);
    currentResult = payload;
    const label = document.querySelector("#result-label");
    label.textContent = payload.label_text;
    label.className = `result-label ${payload.predicted_label === 1 ? "defect" : "normal"}`;
    document.querySelector("#defect-score").textContent = Number(payload.defect_score).toFixed(4);
    document.querySelector("#decision-threshold").textContent = Number(payload.threshold).toFixed(4);
    document.querySelector("#model-version").textContent = payload.model_version;
    const reference = document.querySelector("#sample-reference");
    if (payload.sample_reference_label === 0 || payload.sample_reference_label === 1) {
      const referenceText = payload.sample_reference_label === 1 ? "불량(1)" : "정상(0)";
      reference.textContent = `시험 샘플 기준 정답: ${referenceText}`;
      reference.hidden = false;
    } else {
      reference.hidden = true;
      reference.textContent = "";
    }
    resultPanel.hidden = false;
    createDraftButton.disabled = false;
    if (blob) {
      setPreview(URL.createObjectURL(blob));
    }
  } catch (error) {
    showError(inspectionError, error.message);
  } finally {
    predictButton.textContent = "사진 검사";
    refreshPredictButton();
  }
}

fileInput.addEventListener("change", () => {
  const file = fileInput.files?.[0] || null;
  selectedFile = file;
  capturedBlob = null;
  sampleSelect.value = "";
  clearCurrentResult();
  clearError(inspectionError);
  if (file) {
    setPreview(URL.createObjectURL(file));
  }
  refreshPredictButton();
});

sampleSelect.addEventListener("change", () => selectSample(sampleSelect.value));
cameraOpen.addEventListener("click", openCamera);
cameraClose.addEventListener("click", stopCamera);
cameraCapture.addEventListener("click", async () => {
  if (!video.videoWidth || !video.videoHeight) {
    showError(inspectionError, "카메라 영상이 아직 준비되지 않았습니다.");
    return;
  }
  const canvas = document.createElement("canvas");
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext("2d").drawImage(video, 0, 0);
  stopCamera();
  canvas.toBlob(async (blob) => {
    if (!blob) {
      showError(inspectionError, "촬영 이미지를 만들지 못했습니다.");
      return;
    }
    selectedFile = null;
    capturedBlob = blob;
    sampleSelect.value = "";
    await runPrediction(blob);
  }, "image/jpeg", 0.92);
});

predictButton.addEventListener("click", () => runPrediction());
function releaseCameraOnExit() {
  pageIsLeaving = true;
  stopCamera();
}

window.addEventListener("pagehide", releaseCameraOnExit);
window.addEventListener("beforeunload", releaseCameraOnExit);
window.addEventListener("pageshow", () => {
  pageIsLeaving = false;
});

createDraftButton.addEventListener("click", async () => {
  if (!currentResult) {
    showError(reportError, "먼저 사진 검사를 완료하세요.");
    return;
  }
  clearError(reportError);
  draftStatus.textContent = "초안을 만드는 중입니다…";
  createDraftButton.disabled = true;
  const keyForRequest = geminiKey.value.trim();
  const headers = { "Content-Type": "application/json" };
  if (keyForRequest) {
    headers["X-Gemini-API-Key"] = keyForRequest;
  }
  try {
    const response = await fetch("/api/report/draft", {
      method: "POST",
      headers,
      body: JSON.stringify({
        result: {
          predicted_label: currentResult.predicted_label,
          defect_score: currentResult.defect_score,
          threshold: currentResult.threshold,
        },
        product_name: productName.value,
        note: productNote.value,
      }),
    });
    const payload = await responseJson(response);
    reportSource = payload.source;
    draftText.value = payload.draft_text;
    draftText.disabled = false;
    reviewConfirmation.checked = false;
    reviewConfirmation.disabled = false;
    downloadDocxButton.disabled = true;
    draftStatus.textContent = payload.source === "gemini"
      ? `Gemini 생성 결과 · ${payload.model_name} · 초안을 직접 수정·검토하세요.`
      : "로컬 연습 초안 · Gemini AI가 생성한 내용이 아닙니다. 직접 수정·검토하세요.";
  } catch (error) {
    showError(reportError, `초안 생성 실패: ${error.message}`);
    draftStatus.textContent = "실패한 요청을 연습 초안으로 대체하지 않았습니다.";
  } finally {
    geminiKey.value = "";
    createDraftButton.disabled = !currentResult;
  }
});

clearKeyButton.addEventListener("click", () => {
  geminiKey.value = "";
  geminiKey.blur();
});

reviewConfirmation.addEventListener("change", () => {
  downloadDocxButton.disabled = !reviewConfirmation.checked || !draftText.value.trim();
});

draftText.addEventListener("input", () => {
  downloadDocxButton.disabled = !reviewConfirmation.checked || !draftText.value.trim();
});

downloadDocxButton.addEventListener("click", async () => {
  if (!currentResult || !reportSource || !reviewConfirmation.checked) {
    showError(reportError, "검사 결과와 검토 완료 확인이 필요합니다.");
    return;
  }
  clearError(reportError);
  downloadDocxButton.disabled = true;
  try {
    const response = await fetch("/api/report/docx", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        result: {
          predicted_label: currentResult.predicted_label,
          defect_score: currentResult.defect_score,
          threshold: currentResult.threshold,
        },
        product_name: productName.value,
        note: productNote.value,
        draft_text: draftText.value,
        source: reportSource,
        reviewed: reviewConfirmation.checked,
      }),
    });
    if (!response.ok) {
      const payload = await response.json().catch(() => ({}));
      throw new Error(payload.detail || `다운로드에 실패했습니다 (${response.status}).`);
    }
    const file = await response.blob();
    const url = URL.createObjectURL(file);
    const link = document.createElement("a");
    link.href = url;
    link.download = "inspection-report.docx";
    link.click();
    URL.revokeObjectURL(url);
  } catch (error) {
    showError(reportError, error.message);
  } finally {
    downloadDocxButton.disabled = !reviewConfirmation.checked || !draftText.value.trim();
  }
});

loadStatus();
loadSamples();
refreshPredictButton();
