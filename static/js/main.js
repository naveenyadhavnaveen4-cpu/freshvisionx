/**
 * FreshVision AI — Interactive Client Script
 * Handles drag-and-drop image upload, live preview, validation,
 * replace/remove controls, loading state, mobile navigation, and lightbox.
 */

(function () {
  "use strict";

  const MAX_BYTES = 10 * 1024 * 1024; // 10 MB
  const ALLOWED_EXTS = new Set(["jpg", "jpeg", "png"]);

  function formatBytes(bytes) {
    if (bytes < 1024) return bytes + " B";
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KB";
    return (bytes / (1024 * 1024)).toFixed(2) + " MB";
  }

  // Mobile nav toggle
  const navToggle = document.getElementById("navToggle");
  const navLinks = document.getElementById("navLinks");
  if (navToggle && navLinks) {
    navToggle.addEventListener("click", () => {
      const open = navLinks.classList.toggle("open");
      navToggle.setAttribute("aria-expanded", String(open));
    });
  }

  // Lightbox modal for inspecting Grad-CAM and evaluation graphs
  const lightbox = document.getElementById("lightbox");
  const lightboxImg = document.getElementById("lightboxImg");
  const lightboxCaption = document.getElementById("lightboxCaption");
  const lightboxClose = document.getElementById("lightboxClose");

  function closeLightbox() {
    if (!lightbox) return;
    lightbox.classList.remove("open");
    lightbox.setAttribute("aria-hidden", "true");
    if (lightboxImg) lightboxImg.src = "";
  }

  if (lightbox) {
    document.querySelectorAll("[data-lightbox]").forEach((img) => {
      img.addEventListener("click", () => {
        if (!lightboxImg) return;
        lightboxImg.src = img.currentSrc || img.src;
        if (lightboxCaption) {
          lightboxCaption.textContent = img.dataset.caption || img.alt || "";
        }
        lightbox.classList.add("open");
        lightbox.setAttribute("aria-hidden", "false");
      });
    });

    if (lightboxClose) lightboxClose.addEventListener("click", closeLightbox);
    lightbox.addEventListener("click", (e) => {
      if (e.target === lightbox) closeLightbox();
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") closeLightbox();
    });
  }

  // Upload & Preview Studio
  const form = document.getElementById("inspectForm");
  const imageInput = document.getElementById("imageInput");
  const dropZone = document.getElementById("dropZone");
  const dropPlaceholder = document.getElementById("dropPlaceholder");
  const previewWrap = document.getElementById("previewWrap");
  const previewImage = document.getElementById("previewImage");
  const previewName = document.getElementById("previewName");
  const previewSize = document.getElementById("previewSize");
  const replaceBtn = document.getElementById("replaceBtn");
  const removeBtn = document.getElementById("removeBtn");
  const analyseBtn = document.getElementById("analyseBtn");
  const analyseBtnText = document.getElementById("analyseBtnText");
  const clientError = document.getElementById("clientError");
  const analyzingOverlay = document.getElementById("analyzingOverlay");

  if (!form || !imageInput || !dropZone) return;

  let currentObjectUrl = null;

  function showError(msg) {
    if (!clientError) return;
    clientError.textContent = msg;
    clientError.classList.remove("hidden");
  }

  function clearError() {
    if (!clientError) return;
    clientError.textContent = "";
    clientError.classList.add("hidden");
  }

  function resetSelection() {
    imageInput.value = "";
    if (currentObjectUrl) {
      URL.revokeObjectURL(currentObjectUrl);
      currentObjectUrl = null;
    }
    if (previewImage) previewImage.src = "";
    if (previewWrap) previewWrap.classList.add("hidden");
    if (dropPlaceholder) dropPlaceholder.classList.remove("hidden");
    if (analyseBtn) analyseBtn.disabled = true;
    clearError();
  }

  function validateFile(file) {
    if (!file) return "Please select an image file.";
    const parts = file.name.split(".");
    const ext = parts.length > 1 ? parts.pop().toLowerCase() : "";
    if (!ALLOWED_EXTS.has(ext)) {
      return "Unsupported file format. Please upload a JPG, JPEG, or PNG image.";
    }
    if (file.size === 0) {
      return "The selected file is empty.";
    }
    if (file.size > MAX_BYTES) {
      return "File exceeds the 10 MB upload limit. Please choose a smaller image.";
    }
    return null;
  }

  function showPreview(file) {
    const err = validateFile(file);
    if (err) {
      resetSelection();
      showError(err);
      return;
    }
    clearError();
    if (currentObjectUrl) URL.revokeObjectURL(currentObjectUrl);
    currentObjectUrl = URL.createObjectURL(file);

    if (previewImage) previewImage.src = currentObjectUrl;
    if (previewName) previewName.textContent = file.name;
    if (previewSize) previewSize.textContent = formatBytes(file.size);
    if (dropPlaceholder) dropPlaceholder.classList.add("hidden");
    if (previewWrap) previewWrap.classList.remove("hidden");
    if (analyseBtn) analyseBtn.disabled = false;
  }

  dropZone.addEventListener("click", (e) => {
    if (e.target.closest("#removeBtn") || e.target.closest("#replaceBtn")) return;
    if (previewWrap && !previewWrap.classList.contains("hidden")) return;
    imageInput.click();
  });

  dropZone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      imageInput.click();
    }
  });

  if (replaceBtn) {
    replaceBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      imageInput.click();
    });
  }

  if (removeBtn) {
    removeBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      resetSelection();
    });
  }

  imageInput.addEventListener("change", () => {
    if (imageInput.files && imageInput.files.length > 0) {
      showPreview(imageInput.files[0]);
    }
  });

  ["dragenter", "dragover"].forEach((evt) => {
    dropZone.addEventListener(evt, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropZone.classList.add("drag-over");
    });
  });

  ["dragleave", "drop"].forEach((evt) => {
    dropZone.addEventListener(evt, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropZone.classList.remove("drag-over");
    });
  });

  dropZone.addEventListener("drop", (e) => {
    const dt = e.dataTransfer;
    if (!dt || !dt.files || dt.files.length === 0) return;
    const file = dt.files[0];
    const err = validateFile(file);
    if (err) {
      resetSelection();
      showError(err);
      return;
    }
    const transfer = new DataTransfer();
    transfer.items.add(file);
    imageInput.files = transfer.files;
    showPreview(file);
  });

  form.addEventListener("submit", (e) => {
    if (!imageInput.files || imageInput.files.length === 0) {
      e.preventDefault();
      showError("Please select a JPG, JPEG, or PNG image before clicking Analyse Image.");
      return;
    }
    const err = validateFile(imageInput.files[0]);
    if (err) {
      e.preventDefault();
      showError(err);
      return;
    }
    if (analyseBtn) analyseBtn.disabled = true;
    if (analyseBtnText) analyseBtnText.textContent = "Analysing...";
    if (analyzingOverlay) analyzingOverlay.classList.remove("hidden");
  });
})();

/* ==========================================================================
   Redesigned Results Page Interactions
   (Animated gauge, progress bars, Grad-CAM toggle, dark/light theme switch)
   ========================================================================== */
(function () {
  "use strict";

  const root = document.getElementById("fvResultsRoot");
  if (!root) return;

  const prefersReduced =
    window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  // Theme preference (persisted in localStorage)
  const THEME_KEY = "freshvision-theme";
  const themeToggle = document.getElementById("fvThemeToggle");
  try {
    const savedTheme = localStorage.getItem(THEME_KEY);
    if (savedTheme === "dark" || savedTheme === "light") {
      document.documentElement.setAttribute("data-theme", savedTheme);
    }
  } catch (_e) {
    // Ignore storage errors in restricted browsing contexts
  }

  if (themeToggle) {
    themeToggle.addEventListener("click", () => {
      const current = document.documentElement.getAttribute("data-theme");
      const systemDark =
        window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
      const isDarkNow = current ? current === "dark" : systemDark;
      const next = isDarkNow ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      try {
        localStorage.setItem(THEME_KEY, next);
      } catch (_e) {
        // Ignore storage errors
      }
    });
  }

  // Animated circular confidence gauge + numeric count-up (2 decimals, e.g. 99.97%)
  const gauge = root.querySelector(".fv-gauge");
  const arc = root.querySelector(".fv-gauge-arc");
  const valueEl = document.getElementById("fvGaugeValue");

  if (gauge && arc) {
    const targetPct = parseFloat(gauge.dataset.confidence || "0");
    const targetOffset = parseFloat(arc.dataset.targetOffset || "0");

    if (prefersReduced) {
      arc.style.strokeDashoffset = String(targetOffset);
      if (valueEl) valueEl.textContent = targetPct.toFixed(2) + "%";
    } else {
      requestAnimationFrame(() => {
        requestAnimationFrame(() => {
          arc.style.strokeDashoffset = String(targetOffset);
        });
      });

      if (valueEl) {
        const duration = 1050;
        const start = performance.now();
        function tick(now) {
          const t = Math.min(1, (now - start) / duration);
          const eased = 1 - Math.pow(1 - t, 3);
          valueEl.textContent = (targetPct * eased).toFixed(2) + "%";
          if (t < 1) requestAnimationFrame(tick);
        }
        requestAnimationFrame(tick);
      }
    }
  }

  // Hero uploaded image card integrated Grad-CAM toggle (Original / Grad-CAM / Heatmap)
  const heroImg = document.getElementById("fvHeroImg");
  const heroViewBtns = root.querySelectorAll("[data-hero-view]");
  if (heroImg && heroViewBtns.length) {
    heroViewBtns.forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        const mode = btn.dataset.heroView;
        const map = {
          original: { src: heroImg.dataset.originalSrc, caption: "Original Uploaded Image" },
          overlay: { src: heroImg.dataset.overlaySrc, caption: "Grad-CAM Overlay Heatmap" },
          heatmap: { src: heroImg.dataset.heatmapSrc, caption: "Grad-CAM Raw Heatmap" },
        };
        const chosen = map[mode];
        if (!chosen || !chosen.src) return;
        heroImg.style.opacity = "0.55";
        setTimeout(() => {
          heroImg.src = chosen.src;
          heroImg.dataset.caption = chosen.caption;
          heroImg.style.opacity = "1";
        }, 90);
        heroViewBtns.forEach((b) => {
          const active = b === btn;
          b.classList.toggle("is-active", active);
          b.setAttribute("aria-selected", String(active));
        });
      });
    });
  }

  // Animate Freshness Score & Top 3 Prediction bars from 0 -> target width
  const bars = root.querySelectorAll("[data-target-width]");
  if (!prefersReduced && bars.length) {
    bars.forEach((bar) => {
      bar.style.width = "0%";
    });
    requestAnimationFrame(() => {
      requestAnimationFrame(() => {
        bars.forEach((bar) => {
          bar.style.width = bar.dataset.targetWidth + "%";
        });
      });
    });
  }

  // Grad-CAM side-by-side / Original / Heatmap segmented toggle
  const camStage = document.getElementById("fvCamStage");
  const segBtns = root.querySelectorAll("[data-cam-mode]");
  if (camStage && segBtns.length) {
    segBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        const mode = btn.dataset.camMode;
        camStage.classList.remove("mode-both", "mode-original", "mode-heatmap");
        camStage.classList.add("mode-" + mode);
        segBtns.forEach((b) => {
          const active = b === btn;
          b.classList.toggle("is-active", active);
          b.setAttribute("aria-selected", String(active));
        });
      });
    });
  }

  // Optional Overlay <-> Raw Heatmap chip inside the Heatmap tile
  const blendToggle = document.getElementById("fvBlendToggle");
  const heatmapImg = document.getElementById("fvCamHeatmapImg");
  const camSubLabel = document.getElementById("fvCamSubLabel");

  if (blendToggle && heatmapImg) {
    blendToggle.addEventListener("click", (e) => {
      e.stopPropagation();
      const overlaySrc = heatmapImg.dataset.overlaySrc;
      const rawSrc = heatmapImg.dataset.rawSrc;
      if (!overlaySrc || !rawSrc) return;

      const showingOverlay = blendToggle.dataset.state === "overlay";
      if (showingOverlay) {
        heatmapImg.src = rawSrc;
        heatmapImg.dataset.caption = "Grad-CAM Raw Activation Heatmap";
        blendToggle.dataset.state = "raw";
        blendToggle.textContent = "Raw Map";
        if (camSubLabel) camSubLabel.textContent = "Raw JET activation map";
      } else {
        heatmapImg.src = overlaySrc;
        heatmapImg.dataset.caption = "Grad-CAM Overlay on Original Image";
        blendToggle.dataset.state = "overlay";
        blendToggle.textContent = "Overlay";
        if (camSubLabel) camSubLabel.textContent = "Blended Grad-CAM focus";
      }
    });
  }
})();
