"use strict";

const byId = (id) => document.getElementById(id);
const result = byId("result");
const empty = byId("empty");
const cameraStatus = byId("camera-status");
const cameraToggle = byId("camera-toggle");
const video = byId("video");
const canvas = document.createElement("canvas");
const context = canvas.getContext("2d");
let camera = null;

const percent = new Intl.NumberFormat("id-ID", {
  style: "percent", minimumFractionDigits: 2, maximumFractionDigits: 2,
});

function clearResult(message) {
  result.hidden = true;
  empty.textContent = message;
  empty.hidden = false;
}

function showResult(data) {
  byId("letter").textContent = data.prediksi[0].huruf;
  byId("crop").src = "data:image/png;base64," + data.masukan;
  const items = data.prediksi.map(({huruf, skor}) => {
    const item = document.createElement("li");
    const label = document.createElement("strong");
    const bar = document.createElement("progress");
    const score = document.createElement("span");
    label.textContent = huruf;
    bar.max = 1;
    bar.value = skor;
    bar.setAttribute("aria-label", "Skor huruf " + huruf);
    score.className = "score";
    score.textContent = percent.format(skor);
    item.append(label, bar, score);
    return item;
  });
  byId("scores").replaceChildren(...items);
  empty.hidden = true;
  result.hidden = false;
}

async function predictFrame(blob, signal) {
  const res = await fetch("/prediksi-webcam", {
    method: "POST", body: blob, signal,
    headers: {"Content-Type": blob.type || "application/octet-stream"},
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.pesan || "Gambar gagal diproses.");
  return data;
}

function stopCamera() {
  if (camera) {
    clearTimeout(camera.timer);
    camera.abort.abort();
    camera.stream.getTracks().forEach(track => track.stop());
    camera = null;
  }
  video.srcObject = null;
  video.hidden = true;
  byId("camera-placeholder").hidden = false;
  cameraToggle.textContent = "Nyalakan webcam";
  cameraStatus.textContent = "";
  clearResult("Hasil muncul saat tangan terdeteksi.");
}

async function nextFrame(session) {
  if (camera !== session) return;
  try {
    if (video.readyState >= 2 && video.videoWidth) {
      const scale = Math.min(1, 720 / Math.max(video.videoWidth, video.videoHeight));
      canvas.width = Math.round(video.videoWidth * scale);
      canvas.height = Math.round(video.videoHeight * scale);
      context.drawImage(video, 0, 0, canvas.width, canvas.height);
      const blob = await new Promise(resolve => canvas.toBlob(resolve, "image/jpeg", 0.9));
      if (camera !== session) return;
      if (!blob) throw new Error("Gambar dari webcam tidak dapat dibaca.");
      const data = await predictFrame(blob, session.abort.signal);
      if (camera !== session) return;
      if (data.landmark_terdeteksi) {
        showResult(data);
        cameraStatus.textContent = "Webcam aktif.";
      } else {
        clearResult("Arahkan satu tangan ke webcam.");
        cameraStatus.textContent = "Tangan belum terdeteksi.";
      }
    }
  } catch {
    if (camera === session) {
      clearResult("Prediksi webcam terhenti.");
      cameraStatus.textContent = "Gagal memproses gambar. Pastikan server lokal masih berjalan.";
    }
  } finally {
    if (camera === session) session.timer = setTimeout(() => nextFrame(session), 550);
  }
}

async function startCamera() {
  if (!navigator.mediaDevices?.getUserMedia) {
    cameraStatus.textContent = "Buka demo lewat alamat lokal di Chrome atau Edge untuk memakai webcam.";
    return;
  }
  cameraToggle.disabled = true;
  cameraStatus.textContent = "Izinkan akses kamera saat browser memintanya.";
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } }, audio: false,
    });
    const session = {stream, abort: new AbortController()};
    camera = session;
    video.srcObject = stream;
    video.hidden = false;
    await video.play();
    if (camera !== session) return;
    byId("camera-placeholder").hidden = true;
    cameraToggle.textContent = "Matikan webcam";
    cameraStatus.textContent = "Webcam aktif.";
    for (const track of stream.getVideoTracks()) {
      track.addEventListener("ended", () => {
        if (camera === session) {
          stopCamera();
          cameraStatus.textContent = "Kamera terputus. Nyalakan kembali untuk melanjutkan.";
        }
      });
    }
    nextFrame(session);
  } catch (error) {
    stopCamera();
    cameraStatus.textContent = error.name === "NotAllowedError"
      ? "Akses kamera belum diizinkan. Aktifkan izin kamera di browser."
      : "Kamera tidak dapat dibuka. Periksa perangkat atau aplikasi lain yang memakai webcam.";
  } finally {
    cameraToggle.disabled = false;
  }
}

cameraToggle.addEventListener("click", () => camera ? stopCamera() : startCamera());
window.addEventListener("pagehide", stopCamera);
