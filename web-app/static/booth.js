"use strict";

const byId = (id) => document.getElementById(id);
const video = byId("video");
const photo = byId("photo");
const action = byId("action");
const cancel = byId("cancel");
const count = byId("count");
const indicator = byId("camera-status");
const nextRound = byId("next");
let snapshot = null;
let attempt = 0;

function showStatus(title, detail, label, handler) {
  byId("status-title").textContent = title;
  byId("status-detail").textContent = detail;
  action.textContent = label;
  action.disabled = !handler;
  action.onclick = handler;
}

function stopCamera() {
  for (const track of video.srcObject?.getTracks() ?? []) {
    track.onended = null;
    track.stop();
  }
  video.srcObject = null;
  video.hidden = true;
  indicator.classList.remove("live");
}

function resetBooth() {
  attempt++;
  stopCamera();
  snapshot = null;
  photo.width = photo.height = 0;
  photo.hidden = count.hidden = cancel.hidden = nextRound.hidden = true;
  byId("stamp").hidden = true;
  byId("camera-art").hidden = false;
  action.hidden = false;
  indicator.textContent = "Camera off";
  showStatus("Ready when you are.", "Enable your camera to line up your shot.", "Enable camera", openCamera);
}

function cameraError(detail) {
  resetBooth();
  showStatus("Camera unavailable", detail, "Try camera again", openCamera);
}

async function openCamera() {
  resetBooth();
  const current = attempt;
  if (!navigator.mediaDevices?.getUserMedia) {
    cameraError("Use a browser with camera support, on localhost or HTTPS.");
    return;
  }

  cancel.textContent = "Cancel";
  cancel.onclick = resetBooth;
  cancel.hidden = false;
  showStatus("Opening camera…", "Allow camera access in your browser.", "Opening…", null);
  try {
    const media = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: "user", width: { ideal: 960 }, height: { ideal: 540 } },
    });
    if (current !== attempt) {
      media.getTracks().forEach((track) => track.stop());
      return;
    }
    video.srcObject = media;
    media.getVideoTracks()[0].onended = () => cameraError("Your camera disconnected. Reconnect it and try again.");
    video.hidden = false;
    await video.play();
    if (current !== attempt) return;
    indicator.textContent = "Live";
    indicator.classList.add("live");
    byId("camera-art").hidden = true;
    cancel.textContent = "Turn off";
    showStatus("Line up your shot.", "Look at the card, then start the three-second timer.", "Start countdown", takePhoto);
  } catch (error) {
    if (current !== attempt) return;
    const tips = {
      NotAllowedError: "Allow camera access in your browser settings, then try again.",
      NotFoundError: "Connect a camera and try again.",
      NotReadableError: "Close any app using your camera and try again.",
    };
    cameraError(tips[error.name] || "We couldn't start the video. Check your camera and try again.");
  }
}

async function takePhoto() {
  const current = attempt;
  cancel.textContent = "Cancel";
  count.hidden = false;
  for (let seconds = 3; seconds > 0; seconds--) {
    count.textContent = seconds;
    showStatus("Hold that expression!", `Taking your photo in ${seconds}…`, "Counting…", null);
    await new Promise((resolve) => setTimeout(resolve, 1000));
    if (current !== attempt) return;
  }

  count.hidden = true;
  try {
    if (!video.videoWidth || !video.videoHeight) throw new Error("No camera frame");
    const scale = Math.min(1, 960 / Math.max(video.videoWidth, video.videoHeight));
    photo.width = Math.round(video.videoWidth * scale);
    photo.height = Math.round(video.videoHeight * scale);
    photo.getContext("2d").drawImage(video, 0, 0, photo.width, photo.height);
    stopCamera();
    photo.hidden = false;
    indicator.textContent = "Snapshot";
    const jpeg = await new Promise((resolve) => photo.toBlob(resolve, "image/jpeg", 0.85));
    if (current !== attempt) return;
    if (!jpeg) throw new Error("No photo captured");
    snapshot = jpeg;
  } catch {
    if (current === attempt) cameraError("We couldn't capture a frame. Turn the camera on to retake it.");
    return;
  }
  await checkPhoto();
}

function offerRetry(reason) {
  showStatus("Photo captured", reason + " Your photo is still in this tab.", "Retry check", checkPhoto);
  cancel.textContent = "Retake";
  cancel.onclick = openCamera;
  cancel.hidden = false;
}

async function checkPhoto() {
  const current = attempt;
  cancel.hidden = true;
  showStatus("Checking your expression…", "Your snapshot is ready. Waiting for recognition.", "Checking…", null);
  try {
    const response = await fetch(byId("booth").dataset.checkUrl, {
      method: "POST",
      headers: { "Content-Type": "image/jpeg" },
      body: snapshot,
      signal: AbortSignal.timeout(18000),
    });
    const result = await response.json();
    if (current !== attempt) return;
    if (result.error === "no_face" || result.error === "invalid_photo") {
      const noFace = result.error === "no_face";
      showStatus(noFace ? "No face found" : "Photo unreadable",
        noFace ? "Face the camera in good light, then try again." : "Take a new photo and try again.",
        "Retake photo", openCamera);
      return;
    }
    if (!response.ok || typeof result.success !== "boolean") {
      offerRetry(result.error === "database_unavailable"
        ? "Game history is unavailable."
        : "Expression recognition is unavailable.");
      return;
    }
    showStatus(result.success ? "It's a match!" : "Not quite this time.",
      `Your card: ${result.target}. Detected: ${result.detected}.`, "", null);
    action.hidden = true;
    const stamp = byId("stamp");
    stamp.textContent = result.success ? "Match!" : "Miss";
    stamp.className = result.success ? "match" : "miss";
    stamp.hidden = false;
    nextRound.hidden = false;
    nextRound.focus();
  } catch {
    if (current === attempt) offerRetry("Couldn't reach the game server.");
  }
}

window.addEventListener("pagehide", resetBooth);
resetBooth();
